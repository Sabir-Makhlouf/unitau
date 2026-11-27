"""Unified Matthiessen's rule relaxation time engine combining ADP, POP, and IMP scattering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from unitau.constants import BOLTZMANN_CONSTANT, ELEMENTARY_CHARGE
from unitau.physics.adp import adp_scattering_rate
from unitau.physics.imp import imp_scattering_rate, inverse_screening_length_sq
from unitau.physics.pop import pop_scattering_rate


@dataclass(frozen=True)
class ScatteringParameters:
    """Physical material parameters for energy-dependent relaxation time calculation."""

    deformation_potential_ev: float
    elastic_modulus_gpa: float
    eps_0: float
    eps_inf: float
    effective_mass_m0: float
    freq_lo_thz: float | None = None
    debye_temperature_k: float | None = None
    omega_lo_rad_s: float | None = None
    impurity_charge_state: float = 1.0
    impurity_conc_m3: float | None = None
    pop_mode: Literal["mrta", "serta"] = "mrta"


@dataclass(frozen=True)
class ScatteringBreakdown:
    """Energy-resolved scattering rates [s^-1] and relaxation times [s]."""

    energy_ev: NDArray[np.float64]
    rate_adp_s_inv: NDArray[np.float64]
    rate_pop_s_inv: NDArray[np.float64]
    rate_imp_s_inv: NDArray[np.float64]
    rate_total_s_inv: NDArray[np.float64]
    tau_adp_s: NDArray[np.float64]
    tau_pop_s: NDArray[np.float64]
    tau_imp_s: NDArray[np.float64]
    tau_total_s: NDArray[np.float64]
    beta2_m2: float


def combine_matthiessen_rates(
    rate_adp_s_inv: ArrayLike,
    rate_pop_s_inv: ArrayLike,
    rate_imp_s_inv: ArrayLike,
    *,
    min_rate_s_inv: float = 0.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Combine scattering rates via Matthiessen's rule: 1/tau_tot = sum_i 1/tau_i.

    Returns
    -------
    (rate_total_s_inv, tau_total_s)
        Where tau_total_s is 0.0 wherever rate_total_s_inv <= 0.0 (e.g. inside band gap).
    """
    r_adp = np.maximum(np.asarray(rate_adp_s_inv, dtype=np.float64), 0.0)
    r_pop = np.maximum(np.asarray(rate_pop_s_inv, dtype=np.float64), 0.0)
    r_imp = np.maximum(np.asarray(rate_imp_s_inv, dtype=np.float64), 0.0)
    r_tot = r_adp + r_pop + r_imp
    if min_rate_s_inv > 0.0:
        r_tot = np.where(r_tot > 0.0, np.maximum(r_tot, min_rate_s_inv), 0.0)

    tau_tot = np.zeros_like(r_tot, dtype=np.float64)
    nonzero = r_tot > 0.0
    tau_tot[nonzero] = 1.0 / r_tot[nonzero]
    return r_tot, tau_tot


def _rate_to_tau(rate: NDArray[np.float64], active_mask: NDArray[np.bool_] | None = None) -> NDArray[np.float64]:
    """Convert rate [s^-1] to lifetime [s], yielding 0 inside gaps and inf if rate == 0 in bands."""
    out = np.zeros_like(rate, dtype=np.float64)
    if active_mask is None:
        out.fill(np.inf)
        pos = rate > 0.0
        out[pos] = 1.0 / rate[pos]
        return out
    out[active_mask & (rate == 0.0)] = np.inf
    pos = active_mask & (rate > 0.0)
    out[pos] = 1.0 / rate[pos]
    return out


def compute_scattering_breakdown(
    energy_ev: ArrayLike,
    dos_total_si: ArrayLike,
    dos_spin_si: ArrayLike,
    vbm_ev: float,
    cbm_ev: float,
    temperature_k: float,
    carrier_conc_m3: float,
    chemical_potential_ev: float,
    params: ScatteringParameters,
) -> ScatteringBreakdown:
    """Compute energy-resolved ADP + POP + IMP scattering rates and Matthiessen total tau(E, T, n).

    Sign convention for carrier_conc_m3 does not affect |n| in screening, while band-edge kinetic
    energy is measured outward from CBM (for E >= midgap) and downward from VBM (for E < midgap),
    and states strictly inside (vbm_ev, cbm_ev) have zero active DOS and tau_total = 0.
    """
    e_ev = np.asarray(energy_ev, dtype=np.float64)
    d_tot = np.asarray(dos_total_si, dtype=np.float64)
    d_spin = np.asarray(dos_spin_si, dtype=np.float64)

    midgap = 0.5 * (float(vbm_ev) + float(cbm_ev))
    is_cb = e_ev >= midgap
    in_band = (e_ev >= float(cbm_ev)) | (e_ev <= float(vbm_ev))

    # Kinetic energy away from nearest band extremum [J]
    eps_ev = np.where(is_cb, np.maximum(e_ev - float(cbm_ev), 0.0), np.maximum(float(vbm_ev) - e_ev, 0.0))
    eps_j = eps_ev * ELEMENTARY_CHARGE

    # 1. ADP rate using DFT DOS per spin
    r_adp = adp_scattering_rate(
        dos_spin_si=d_spin,
        temperature_k=temperature_k,
        deformation_potential_ev=params.deformation_potential_ev,
        elastic_modulus_gpa=params.elastic_modulus_gpa,
    )
    r_adp = np.where(in_band, r_adp, 0.0)

    # 2. POP rate with Pauli blocking occupancies at E +/- hbar * omega_LO
    if np.isclose(params.eps_0, params.eps_inf, rtol=1e-12, atol=1e-12):
        r_pop = np.zeros_like(e_ev, dtype=np.float64)
    else:
        from unitau.physics.pop import resolve_lo_angular_frequency
        from unitau.constants import REDUCED_PLANCK

        omega_lo = resolve_lo_angular_frequency(
            omega_lo_rad_s=params.omega_lo_rad_s,
            freq_lo_thz=params.freq_lo_thz,
            debye_temperature_k=params.debye_temperature_k,
        )
        hw_ev = (REDUCED_PLANCK * omega_lo) / ELEMENTARY_CHARGE
        if temperature_k > 0.0:
            kbt_ev = (BOLTZMANN_CONSTANT * float(temperature_k)) / ELEMENTARY_CHARGE
            def _fermi(ev: NDArray[np.float64]) -> NDArray[np.float64]:
                return 1.0 / (np.exp(np.clip((ev - chemical_potential_ev) / kbt_ev, -500.0, 500.0)) + 1.0)
            f_abs = np.where(is_cb, _fermi(e_ev + hw_ev), 1.0 - _fermi(e_ev - hw_ev))
            f_emi = np.where(is_cb, _fermi(e_ev - hw_ev), 1.0 - _fermi(e_ev + hw_ev))
        else:
            f_abs = np.where(e_ev + hw_ev < chemical_potential_ev, 1.0, 0.0)
            f_emi = np.where(e_ev - hw_ev < chemical_potential_ev, 1.0, 0.0)

        r_pop = pop_scattering_rate(
            kinetic_energy_j=eps_j,
            temperature_k=temperature_k,
            eps_0=params.eps_0,
            eps_inf=params.eps_inf,
            effective_mass_m0=params.effective_mass_m0,
            omega_lo_rad_s=params.omega_lo_rad_s,
            freq_lo_thz=params.freq_lo_thz,
            debye_temperature_k=params.debye_temperature_k,
            f_occ_abs=f_abs,
            f_occ_emi=f_emi,
            mode=params.pop_mode,
        )
        r_pop = np.where(in_band, r_pop, 0.0)

    # 3. IMP Brooks-Herring rate using self-consistent screening over DFT DOS
    beta2 = inverse_screening_length_sq(
        temperature_k=temperature_k,
        eps_0=params.eps_0,
        carrier_conc_m3=carrier_conc_m3,
        dos_total_si=d_tot,
        energy_ev=e_ev,
        chemical_potential_ev=chemical_potential_ev,
    )
    r_imp = imp_scattering_rate(
        kinetic_energy_j=eps_j,
        beta2_m2=beta2,
        eps_0=params.eps_0,
        effective_mass_m0=params.effective_mass_m0,
        carrier_conc_m3=carrier_conc_m3,
        charge_state=params.impurity_charge_state,
        impurity_conc_m3=params.impurity_conc_m3,
    )
    r_imp = np.where(in_band, r_imp, 0.0)

    # Zero out rates strictly inside band gap; apply Matthiessen's rule in active bands
    r_tot_raw, _ = combine_matthiessen_rates(r_adp, r_pop, r_imp)
    r_tot = np.where(in_band, r_tot_raw, 0.0)
    tau_tot = np.zeros_like(r_tot, dtype=np.float64)
    active = in_band & (r_tot > 0.0)
    tau_tot[active] = 1.0 / r_tot[active]

    return ScatteringBreakdown(
        energy_ev=e_ev,
        rate_adp_s_inv=r_adp,
        rate_pop_s_inv=r_pop,
        rate_imp_s_inv=r_imp,
        rate_total_s_inv=r_tot,
        tau_adp_s=_rate_to_tau(r_adp, in_band),
        tau_pop_s=_rate_to_tau(r_pop, in_band),
        tau_imp_s=_rate_to_tau(r_imp, in_band),
        tau_total_s=tau_tot,
        beta2_m2=beta2,
    )
