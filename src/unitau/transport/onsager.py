"""Onsager transport integrals L_n(mu, T) with CRTA or unitau energy-dependent tau(E, T, n)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq

from unitau.constants import (
    BOLTZMANN_CONSTANT,
    CRTA_DEFAULT_TAU_S,
    ELECTRON_MASS,
    ELEMENTARY_CHARGE,
)
from unitau.physics.matthiessen import (
    ScatteringBreakdown,
    ScatteringParameters,
    compute_scattering_breakdown,
)
from unitau.transport.interpolator import TransportGrid


@dataclass(frozen=True)
class TransportResult:
    """Complete thermoelectric transport state at a given (T, n) in SI units (plus S in uV/K)."""

    temperature_k: float
    carrier_conc_m3: float  # signed: negative for electrons (n-type), positive for holes (p-type)
    chemical_potential_ev: float
    sigma_tensor_s_m: NDArray[np.float64]  # (3, 3) [S/m]
    seebeck_tensor_v_k: NDArray[np.float64]  # (3, 3) [V/K]
    kappa_e_tensor_w_mk: NDArray[np.float64]  # (3, 3) [W/(m*K)]
    sigma_s_m: float
    seebeck_uv_k: float
    kappa_e_w_mk: float
    power_factor_w_mk2: float
    mobility_cm2_vs: float
    avg_tau_s: float
    effective_mass_dft_m0: float
    zt: float | None = None
    kappa_l_w_mk: float | None = None
    breakdown: ScatteringBreakdown | None = None


def _fermi_dirac(energy_ev: NDArray[np.float64], mu_ev: float, temperature_k: float) -> NDArray[np.float64]:
    kbt_ev = (BOLTZMANN_CONSTANT * temperature_k) / ELEMENTARY_CHARGE
    x = np.clip((energy_ev - mu_ev) / kbt_ev, -500.0, 500.0)
    return 1.0 / (np.exp(x) + 1.0)


def solve_chemical_potential(
    grid: TransportGrid,
    temperature_k: float,
    signed_carrier_conc_m3: float,
) -> float:
    """Solve mu [eV] satisfying (n_cb - p_vb) == -signed_carrier_conc_m3.

    Convention: ``signed_carrier_conc_m3 < 0`` denotes n-type electron doping
    (so excess electron density n_cb - p_vb > 0); ``> 0`` denotes p-type hole doping.
    """
    if temperature_k <= 0.0:
        raise ValueError(f"temperature_k must be positive; got {temperature_k} K.")

    e_grid = grid.energy_ev
    de_j = float(e_grid[1] - e_grid[0]) * ELEMENTARY_CHARGE
    midgap = 0.5 * (grid.vbm_ev + grid.cbm_ev)
    mask_cb = e_grid >= midgap
    mask_vb = e_grid < midgap
    kbt_ev = (BOLTZMANN_CONSTANT * temperature_k) / ELEMENTARY_CHARGE
    target_excess = -float(signed_carrier_conc_m3)

    def net_electron_excess(mu_ev: float) -> float:
        f_cb = 1.0 / (np.exp(np.clip((e_grid[mask_cb] - mu_ev) / kbt_ev, -500.0, 500.0)) + 1.0)
        h_vb = 1.0 / (np.exp(np.clip(-(e_grid[mask_vb] - mu_ev) / kbt_ev, -500.0, 500.0)) + 1.0)
        return float((np.sum(grid.dos_total_si[mask_cb] * f_cb) - np.sum(grid.dos_total_si[mask_vb] * h_vb)) * de_j)

    lo = float(e_grid.min()) + 0.05
    hi = float(e_grid.max()) - 0.05
    return float(brentq(lambda m: net_electron_excess(m) - target_excess, lo, hi, xtol=1e-11, maxiter=200))


def _reduce_tensor(
    mat: NDArray[np.float64],
    axes: Sequence[int] | None,
) -> float:
    if axes is None:
        return float(np.trace(mat) / 3.0)
    return float(np.mean([mat[int(i), int(i)] for i in axes]))


def integrate_onsager(
    grid: TransportGrid,
    temperature_k: float,
    signed_carrier_conc_m3: float,
    tau_s: ArrayLike,
    *,
    mu_ev: float | None = None,
    axes: Sequence[int] | None = None,
    kappa_l_w_mk: float | None = None,
    breakdown: ScatteringBreakdown | None = None,
) -> TransportResult:
    """Evaluate Onsager transport integrals L_n(mu, T) with Sigma(E) = v^2(E) D(E) tau(E, T).

    Uses charge-free moments K_n = int v_a v_b D(E) tau(E) (E - mu)^n (-df/dE) dE in SI:
        sigma   = e^2 * K_0                        [S / m]
        S       = - (1 / (e * T)) * K_0^-1 K_1     [V / K]
        kappa_e = (1 / T) * (K_2 - K_1 K_0^-1 K_1) [W / (m * K)]
        PF      = S^2 * sigma                      [W / (m * K^2)]
    """
    if mu_ev is None:
        mu_ev = solve_chemical_potential(grid, temperature_k, signed_carrier_conc_m3)

    tau_arr = np.asarray(tau_s, dtype=np.float64)
    if tau_arr.shape != grid.energy_ev.shape:
        raise ValueError(f"tau_s shape {tau_arr.shape} != energy grid shape {grid.energy_ev.shape}.")

    # Guard against 0.0 * inf = NaN when individual single-channel lifetimes are evaluated
    # on band-gap or threshold bins where rate == 0 and vv_dos_si == 0.
    active = (grid.dos_total_si > 0.0) & np.isfinite(tau_arr) & (tau_arr > 0.0)
    tau_safe = np.where(active, tau_arr, 0.0)

    de_j = float(grid.energy_ev[1] - grid.energy_ev[0]) * ELEMENTARY_CHARGE
    f0 = _fermi_dirac(grid.energy_ev, mu_ev, temperature_k)
    dfde_neg = (f0 * (1.0 - f0)) / (BOLTZMANN_CONSTANT * temperature_k)
    e_minus_mu_j = (grid.energy_ev - mu_ev) * ELEMENTARY_CHARGE

    kernel0 = grid.vv_dos_si * (tau_safe * dfde_neg)[None, None, :]
    k0 = np.sum(kernel0, axis=2) * de_j
    k1 = np.sum(kernel0 * e_minus_mu_j[None, None, :], axis=2) * de_j
    k2 = np.sum(kernel0 * (e_minus_mu_j**2)[None, None, :], axis=2) * de_j

    sigma_tens = (ELEMENTARY_CHARGE**2) * k0

    # Regularize K0 only if an axis is identically 0 (e.g., pure 2D sheet normal)
    diag = np.diag(k0)
    k0_reg = k0.copy()
    tiny = max(float(np.max(np.abs(diag))) * 1e-18, 1e-30)
    for i in range(3):
        if abs(k0_reg[i, i]) < tiny:
            k0_reg[i, i] = tiny

    k0_inv_k1 = np.linalg.solve(k0_reg, k1)
    seebeck_tens = -(1.0 / (ELEMENTARY_CHARGE * temperature_k)) * k0_inv_k1
    kappa_e_tens = (1.0 / temperature_k) * (k2 - k1 @ k0_inv_k1)

    sigma_val = _reduce_tensor(sigma_tens, axes)
    seebeck_vk = _reduce_tensor(seebeck_tens, axes)
    kappa_e_val = max(_reduce_tensor(kappa_e_tens, axes), 0.0)

    n_abs = max(abs(float(signed_carrier_conc_m3)), 1e-30)
    mob_cm2 = (sigma_val / (n_abs * ELEMENTARY_CHARGE)) * 1e4
    pf = (seebeck_vk**2) * sigma_val

    # Transport-weighted average relaxation time <tau> = int sigma_E tau dfde / int sigma_E dfde
    vv_trace = np.trace(grid.vv_dos_si, axis1=0, axis2=1) / 3.0 if axes is None else np.mean(
        [grid.vv_dos_si[int(i), int(i)] for i in axes], axis=0
    )
    weight = vv_trace * dfde_neg
    w_sum = float(np.sum(weight))
    avg_tau = float(np.sum(weight * tau_safe) / w_sum) if w_sum > 0.0 else 0.0

    # Conductive effective mass inferred directly from DFT Drude relation sigma = n * e^2 * <tau> / m*
    m_eff_dft = (n_abs * (ELEMENTARY_CHARGE**2) * max(avg_tau, 1e-30) / max(sigma_val, 1e-30)) / ELECTRON_MASS

    zt_val = None
    if kappa_l_w_mk is not None and (kappa_l_w_mk + kappa_e_val) > 0.0:
        zt_val = float((pf * temperature_k) / (float(kappa_l_w_mk) + kappa_e_val))

    return TransportResult(
        temperature_k=float(temperature_k),
        carrier_conc_m3=float(signed_carrier_conc_m3),
        chemical_potential_ev=float(mu_ev),
        sigma_tensor_s_m=sigma_tens,
        seebeck_tensor_v_k=seebeck_tens,
        kappa_e_tensor_w_mk=kappa_e_tens,
        sigma_s_m=sigma_val,
        seebeck_uv_k=seebeck_vk * 1e6,
        kappa_e_w_mk=kappa_e_val,
        power_factor_w_mk2=pf,
        mobility_cm2_vs=mob_cm2,
        avg_tau_s=avg_tau,
        effective_mass_dft_m0=float(m_eff_dft),
        zt=zt_val,
        kappa_l_w_mk=kappa_l_w_mk,
        breakdown=breakdown,
    )


def compute_dft_conductivity_mass(
    grid: TransportGrid,
    temperature_k: float,
    signed_carrier_conc_m3: float,
    *,
    axes: Sequence[int] | None = None,
) -> float:
    """Compute DFT transport conductivity effective mass m*_cond [m_0] via CRTA L0."""
    crta = run_crta(
        grid,
        temperature_k,
        signed_carrier_conc_m3,
        tau_0_s=CRTA_DEFAULT_TAU_S,
        axes=axes,
    )
    return crta.effective_mass_dft_m0


def run_crta(
    grid: TransportGrid,
    temperature_k: float,
    signed_carrier_conc_m3: float,
    *,
    tau_0_s: float = CRTA_DEFAULT_TAU_S,
    axes: Sequence[int] | None = None,
    kappa_l_w_mk: float | None = None,
) -> TransportResult:
    """Evaluate standard Constant Relaxation Time Approximation (CRTA) transport."""
    in_band = (grid.energy_ev >= grid.cbm_ev) | (grid.energy_ev <= grid.vbm_ev)
    tau = np.where(in_band, float(tau_0_s), 0.0)
    return integrate_onsager(
        grid,
        temperature_k,
        signed_carrier_conc_m3,
        tau,
        axes=axes,
        kappa_l_w_mk=kappa_l_w_mk,
    )


def run_unitau(
    grid: TransportGrid,
    temperature_k: float,
    signed_carrier_conc_m3: float,
    params: ScatteringParameters,
    *,
    axes: Sequence[int] | None = None,
    kappa_l_w_mk: float | None = None,
) -> TransportResult:
    """Evaluate unified energy-dependent unitau (ADP + POP + IMP) transport."""
    mu_ev = solve_chemical_potential(grid, temperature_k, signed_carrier_conc_m3)
    sb = compute_scattering_breakdown(
        energy_ev=grid.energy_ev,
        dos_total_si=grid.dos_total_si,
        dos_spin_si=grid.dos_spin_si,
        vbm_ev=grid.vbm_ev,
        cbm_ev=grid.cbm_ev,
        temperature_k=temperature_k,
        carrier_conc_m3=abs(float(signed_carrier_conc_m3)),
        chemical_potential_ev=mu_ev,
        params=params,
    )
    return integrate_onsager(
        grid,
        temperature_k,
        signed_carrier_conc_m3,
        sb.tau_total_s,
        mu_ev=mu_ev,
        axes=axes,
        kappa_l_w_mk=kappa_l_w_mk,
        breakdown=sb,
    )


def run_crta_and_unitau_sweep(
    grid: TransportGrid,
    temperatures_k: Sequence[float],
    carrier_conc_m3: float | Sequence[float],
    params: ScatteringParameters,
    *,
    tau_0_s: float = CRTA_DEFAULT_TAU_S,
    axes: Sequence[int] | None = None,
    kappa_l_series: Sequence[float | None] | None = None,
    use_dft_effective_mass: bool = True,
) -> tuple[list[TransportResult], list[TransportResult]]:
    """Run paired CRTA and unitau evaluations across a temperature grid."""
    temps = [float(t) for t in temperatures_k]
    n_list = (
        [float(carrier_conc_m3)] * len(temps)
        if np.ndim(carrier_conc_m3) == 0
        else [float(x) for x in carrier_conc_m3]
    )
    kl_list = [None] * len(temps) if kappa_l_series is None else list(kappa_l_series)

    crta_results: list[TransportResult] = []
    unitau_results: list[TransportResult] = []

    for T, n_val, kl in zip(temps, n_list, kl_list):
        c_res = run_crta(grid, T, n_val, tau_0_s=tau_0_s, axes=axes, kappa_l_w_mk=kl)
        crta_results.append(c_res)

        eff_params = params
        if use_dft_effective_mass:
            eff_params = ScatteringParameters(
                deformation_potential_ev=params.deformation_potential_ev,
                elastic_modulus_gpa=params.elastic_modulus_gpa,
                eps_0=params.eps_0,
                eps_inf=params.eps_inf,
                effective_mass_m0=c_res.effective_mass_dft_m0,
                freq_lo_thz=params.freq_lo_thz,
                debye_temperature_k=params.debye_temperature_k,
                omega_lo_rad_s=params.omega_lo_rad_s,
                impurity_charge_state=params.impurity_charge_state,
                impurity_conc_m3=params.impurity_conc_m3,
                pop_mode=params.pop_mode,
            )

        u_res = run_unitau(grid, T, n_val, eff_params, axes=axes, kappa_l_w_mk=kl)
        unitau_results.append(u_res)

    return crta_results, unitau_results
