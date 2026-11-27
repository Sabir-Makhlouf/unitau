"""Brooks-Herring ionized impurity (IMP) scattering rate in strict SI units.

Uses self-consistent screening length L_D = 1 / beta bridging the non-degenerate
Debye-Huckel and degenerate Thomas-Fermi limits via the DFT electronic DOS D_total(E).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from unitau.constants import (
    BOLTZMANN_CONSTANT,
    ELECTRON_MASS,
    ELEMENTARY_CHARGE,
    REDUCED_PLANCK,
    VACUUM_PERMITTIVITY,
)


def inverse_screening_length_sq(
    temperature_k: float,
    eps_0: float,
    *,
    carrier_conc_m3: float | None = None,
    dos_total_si: ArrayLike | None = None,
    energy_ev: ArrayLike | None = None,
    chemical_potential_ev: float | None = None,
) -> float:
    """Compute squared inverse screening wavevector beta^2 [m^-2].

    When ``dos_total_si``, ``energy_ev``, and ``chemical_potential_ev`` are provided,
    computes the exact generalized screening integral over the DFT DOS:
        beta^2 = e^2 / (eps_vac * eps_0 * k_B * T) * int D_tot(E) f0(E)(1 - f0(E)) dE
    which smoothly bridges Debye-Huckel (non-degenerate) and Thomas-Fermi (degenerate).

    Otherwise falls back to the Debye-Huckel limit:
        beta_DH^2 = n * e^2 / (eps_vac * eps_0 * k_B * T)
    using ``carrier_conc_m3``.
    """
    if eps_0 <= 0.0:
        raise ValueError(f"Static permittivity eps_0 must be positive; got {eps_0}.")
    if temperature_k <= 0.0:
        if dos_total_si is None or energy_ev is None or chemical_potential_ev is None:
            raise ValueError("Positive temperature_k is required for Debye-Huckel screening.")

    if dos_total_si is not None and energy_ev is not None and chemical_potential_ev is not None:
        e_arr = np.asarray(energy_ev, dtype=np.float64)
        d_arr = np.asarray(dos_total_si, dtype=np.float64)
        if e_arr.ndim != 1 or d_arr.shape != e_arr.shape:
            raise ValueError("energy_ev and dos_total_si must be 1D arrays of matching shape.")
        if temperature_k <= 0.0:
            # T -> 0 Thomas-Fermi limit: e^2 * D(mu) / (eps_vac * eps_0)
            d_ef = float(np.interp(float(chemical_potential_ev), e_arr, d_arr))
            return float((ELEMENTARY_CHARGE**2 * max(d_ef, 0.0)) / (VACUUM_PERMITTIVITY * float(eps_0)))

        kbt_ev = (BOLTZMANN_CONSTANT * float(temperature_k)) / ELEMENTARY_CHARGE
        x = np.clip((e_arr - float(chemical_potential_ev)) / kbt_ev, -500.0, 500.0)
        f0 = 1.0 / (np.exp(x) + 1.0)
        integrand_si = d_arr * f0 * (1.0 - f0)
        # Trapezoidal integration in Joules: dE_J = dE_eV * e
        e_j = e_arr * ELEMENTARY_CHARGE
        integral = float(np.trapezoid(integrand_si, e_j))
        beta2 = (ELEMENTARY_CHARGE**2 / (VACUUM_PERMITTIVITY * float(eps_0) * BOLTZMANN_CONSTANT * float(temperature_k))) * integral
        return max(float(beta2), 0.0)

    if carrier_conc_m3 is None:
        raise ValueError("Provide either (dos_total_si, energy_ev, chemical_potential_ev) or carrier_conc_m3.")
    n_abs = abs(float(carrier_conc_m3))
    return float((n_abs * ELEMENTARY_CHARGE**2) / (VACUUM_PERMITTIVITY * float(eps_0) * BOLTZMANN_CONSTANT * float(temperature_k)))


def brooks_herring_g_factor(b: ArrayLike) -> NDArray[np.float64]:
    """Compute Brooks-Herring factor G(b) = ln(1 + b) - b / (1 + b) safely for small b."""
    b_arr = np.maximum(np.asarray(b, dtype=np.float64), 0.0)
    exact = np.log1p(b_arr) - b_arr / (1.0 + b_arr)
    taylor = 0.5 * b_arr**2 - (2.0 / 3.0) * b_arr**3 + 0.75 * b_arr**4
    return np.asarray(np.where(b_arr < 1e-4, taylor, exact), dtype=np.float64)


def imp_scattering_rate(
    kinetic_energy_j: ArrayLike,
    beta2_m2: float,
    eps_0: float,
    effective_mass_m0: float,
    carrier_conc_m3: float,
    *,
    charge_state: float = 1.0,
    impurity_conc_m3: float | None = None,
) -> NDArray[np.float64]:
    """Compute Brooks-Herring ionized impurity scattering rate 1 / tau_IMP [s^-1].

    Formula:
        b(eps) = 8 * m_eff * eps / (hbar^2 * beta^2)
        G(b)   = ln(1 + b) - b / (1 + b)
        1/tau  = (n_ii * Z^2 * e^4 * G(b)) / (16 * pi * sqrt(2 * m_eff) * (eps_vac * eps_0)^2 * eps^(3/2))

    Parameters
    ----------
    kinetic_energy_j:
        Carrier kinetic energy epsilon = |E - E_edge| [J].
    beta2_m2:
        Squared inverse screening wavevector beta^2 [m^-2].
    eps_0:
        Static relative dielectric permittivity.
    effective_mass_m0:
        Carrier effective mass in units of m_0.
    carrier_conc_m3:
        Free carrier concentration |n| [m^-3]; sets default n_ii = |n| / Z if impurity_conc_m3 is None.
    charge_state:
        Ion charge number Z_I (default 1.0).
    impurity_conc_m3:
        Explicit ionized impurity density n_ii [m^-3] (useful for compensated samples).
    """
    eps_j = np.asarray(kinetic_energy_j, dtype=np.float64)
    if eps_0 <= 0.0:
        raise ValueError(f"Static permittivity eps_0 must be positive; got {eps_0}.")
    if effective_mass_m0 <= 0.0:
        raise ValueError(f"Effective mass must be positive; got {effective_mass_m0} m0.")

    n_abs = abs(float(carrier_conc_m3))
    z = abs(float(charge_state))
    n_ii = (n_abs / z) if (impurity_conc_m3 is None and z > 0.0) else float(impurity_conc_m3 or 0.0)
    if n_ii <= 0.0 or z <= 0.0:
        return np.zeros(eps_j.shape, dtype=np.float64)

    m_eff = float(effective_mass_m0) * ELECTRON_MASS
    beta2_safe = max(float(beta2_m2), 1e-10)
    eps_pos = np.maximum(eps_j, 0.0)
    b = (8.0 * m_eff * eps_pos) / (REDUCED_PLANCK**2 * beta2_safe)

    # Evaluate G(b) / eps^(3/2) without 0/0 singularity as eps -> 0:
    # For small b, G(b)/eps^(3/2) ~ 0.5 * (8*m_eff/(hbar^2*beta2))^2 * sqrt(eps) -> 0.
    b_scale = (8.0 * m_eff) / (REDUCED_PLANCK**2 * beta2_safe)
    pref = (n_ii * z**2 * ELEMENTARY_CHARGE**4) / (
        16.0 * np.pi * np.sqrt(2.0 * m_eff) * (VACUUM_PERMITTIVITY * float(eps_0)) ** 2
    )

    small = b < 1e-4
    g_over_eps32 = np.empty_like(eps_pos, dtype=np.float64)
    g_over_eps32[small] = (
        0.5 * b_scale**2 * np.sqrt(eps_pos[small])
        - (2.0 / 3.0) * b_scale**3 * eps_pos[small] ** 1.5
    )
    large = ~small
    g_over_eps32[large] = brooks_herring_g_factor(b[large]) / (eps_pos[large] ** 1.5)

    rate = pref * g_over_eps32
    return np.asarray(np.where(eps_j > 0.0, rate, 0.0), dtype=np.float64)
