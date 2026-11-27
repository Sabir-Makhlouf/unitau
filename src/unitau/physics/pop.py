"""Polar Optical Phonon (Frohlich POP) scattering rate in strict SI units.

Includes both SERTA and exact closed-form Momentum Relaxation Time Approximation (MRTA)
angular weighting for LO phonon absorption and emission with Bose-Einstein occupancy,
optional Pauli blocking at arbitrary carrier degeneracy, automatic Debye-temperature fallback
(hbar * omega_LO ≈ k_B * Theta_D), and strict vanishing when eps_0 == eps_inf.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from unitau.constants import (
    BOLTZMANN_CONSTANT,
    ELECTRON_MASS,
    ELEMENTARY_CHARGE,
    REDUCED_PLANCK,
    THZ_TO_RAD_S,
    VACUUM_PERMITTIVITY,
)


def resolve_lo_angular_frequency(
    omega_lo_rad_s: float | None = None,
    *,
    freq_lo_thz: float | None = None,
    debye_temperature_k: float | None = None,
) -> float:
    """Resolve LO phonon angular frequency omega_LO [rad/s] with Theta_D fallback.

    Priority:
        1. Explicit ``omega_lo_rad_s`` [rad/s]
        2. Explicit ``freq_lo_thz`` [THz] -> 2 * pi * 1e12 * freq_lo_thz
        3. Fallback ``hbar * omega_LO ≈ k_B * Theta_D`` -> k_B * debye_temperature_k / hbar
    """
    if omega_lo_rad_s is not None and omega_lo_rad_s > 0.0:
        return float(omega_lo_rad_s)
    if freq_lo_thz is not None and freq_lo_thz > 0.0:
        return float(freq_lo_thz) * THZ_TO_RAD_S
    if debye_temperature_k is not None and debye_temperature_k > 0.0:
        return (BOLTZMANN_CONSTANT * float(debye_temperature_k)) / REDUCED_PLANCK
    raise ValueError(
        "Cannot resolve omega_LO: provide positive omega_lo_rad_s, freq_lo_thz, "
        "or debye_temperature_k fallback."
    )


def pop_mrta_angular_kernels(xp: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Exact closed-form MRTA angular-weighted Frohlich integrals K_abs(xp), K_emi(xp).

    For xp = epsilon / (hbar * omega_LO):
        K_abs(xp) = int_{-1}^{1} ... d(cos theta) [momentum transfer weight (1 - k'/k cos theta)]
                  = [2 k k_+ - (k_+ - k)^2 ln((k_+ + k)/(k_+ - k))] / (4 xp k_+), k=sqrt(xp), k_+=sqrt(xp+1)
        K_emi(xp) = same with k_- = sqrt(xp - 1) for xp > 1, else 0.
    Uses smooth small-xp asymptote 1 - (2/3) * sqrt(xp) for xp < 1e-4.
    """
    xp_arr = np.asarray(xp, dtype=np.float64)
    k = np.sqrt(np.maximum(xp_arr, 0.0))
    kp = np.sqrt(xp_arr + 1.0)

    safe_xp = np.maximum(xp_arr, 1e-12)
    safe_diff_abs = np.maximum(kp - k, 1e-30)
    exact_abs = (
        2.0 * k * kp - (kp - k) ** 2 * np.log((kp + k) / safe_diff_abs)
    ) / (4.0 * safe_xp * kp)
    k_abs = np.where(xp_arr < 1e-4, 1.0 - (2.0 / 3.0) * k, exact_abs)

    km = np.sqrt(np.maximum(xp_arr - 1.0, 0.0))
    safe_km = np.maximum(km, 1e-12)
    safe_diff_emi = np.maximum(k - km, 1e-30)
    exact_emi = (
        2.0 * k * safe_km - (k - safe_km) ** 2 * np.log((k + safe_km) / safe_diff_emi)
    ) / (4.0 * safe_xp * safe_km)
    k_emi = np.where(xp_arr > 1.0 + 1e-6, exact_emi, 0.0)
    return np.maximum(k_abs, 0.0), np.maximum(k_emi, 0.0)


def pop_serta_angular_kernels(xp: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Standard SERTA Frohlich kernels arcsinh(sqrt(xp))/sqrt(xp) and arcsinh(sqrt(xp-1))/sqrt(xp)."""
    xp_arr = np.asarray(xp, dtype=np.float64)
    k = np.sqrt(np.maximum(xp_arr, 0.0))
    safe_k = np.maximum(k, 1e-12)
    k_abs = np.where(xp_arr < 1e-8, 1.0 - xp_arr / 6.0, np.arcsinh(k) / safe_k)
    km = np.sqrt(np.maximum(xp_arr - 1.0, 0.0))
    k_emi = np.where(xp_arr > 1.0 + 1e-9, np.arcsinh(km) / safe_k, 0.0)
    return np.maximum(k_abs, 0.0), np.maximum(k_emi, 0.0)


def pop_scattering_rate(
    kinetic_energy_j: ArrayLike,
    temperature_k: float,
    eps_0: float,
    eps_inf: float,
    effective_mass_m0: float,
    *,
    omega_lo_rad_s: float | None = None,
    freq_lo_thz: float | None = None,
    debye_temperature_k: float | None = None,
    f_occ_abs: ArrayLike | None = None,
    f_occ_emi: ArrayLike | None = None,
    mode: Literal["mrta", "serta"] = "mrta",
) -> NDArray[np.float64]:
    """Compute Frohlich Polar Optical Phonon (POP) scattering rate 1 / tau_POP [s^-1].

    Rigorously returns exact zeros when ``eps_0 == eps_inf`` (within machine tolerance)
    or when ``temperature_k == 0`` with ``xp <= 1``.

    Parameters
    ----------
    kinetic_energy_j:
        Carrier kinetic energy measured from band extremum, epsilon = |E - E_edge| [J].
    temperature_k:
        Temperature T [K].
    eps_0:
        Low-frequency (static) relative dielectric permittivity.
    eps_inf:
        High-frequency (electronic) relative dielectric permittivity.
    effective_mass_m0:
        Conductivity/density effective mass in units of free electron mass m_0.
    omega_lo_rad_s, freq_lo_thz, debye_temperature_k:
        LO phonon angular frequency [rad/s], frequency [THz], or Debye temperature [K]
        fallback using hbar * omega_LO = k_B * Theta_D.
    f_occ_abs:
        Optional final-state carrier occupancy for LO absorption (in [0, 1]).
        Defaults to 0 (dilute carrier limit: weight = N_LO).
    f_occ_emi:
        Optional final-state carrier occupancy for LO emission (in [0, 1]).
        Note: rate scales with (N_LO + 1 - f_occ_emi), matching electron emission
        f(E - hw) and hole emission h(E + hw) = 1 - f(E + hw). Defaults to 0.
    mode:
        ``"mrta"`` (momentum relaxation time weighting, recommended) or ``"serta"``.
    """
    eps_j = np.asarray(kinetic_energy_j, dtype=np.float64)
    shape = eps_j.shape
    if temperature_k < 0.0:
        raise ValueError(f"Temperature must be non-negative; got {temperature_k} K.")
    if eps_0 <= 0.0 or eps_inf <= 0.0:
        raise ValueError(f"Dielectric constants must be positive; got eps_0={eps_0}, eps_inf={eps_inf}.")
    if eps_0 < eps_inf - 1e-12:
        raise ValueError(f"Unphysical permittivities: eps_0 ({eps_0}) < eps_inf ({eps_inf}).")
    if effective_mass_m0 <= 0.0:
        raise ValueError(f"Effective mass must be positive; got {effective_mass_m0} m0.")

    # Exact non-polar limit: vanishes identically when eps_0 == eps_inf
    if np.isclose(eps_0, eps_inf, rtol=1e-12, atol=1e-12):
        return np.zeros(shape, dtype=np.float64)

    omega_lo = resolve_lo_angular_frequency(
        omega_lo_rad_s=omega_lo_rad_s,
        freq_lo_thz=freq_lo_thz,
        debye_temperature_k=debye_temperature_k,
    )
    hw_j = REDUCED_PLANCK * omega_lo
    m_eff = float(effective_mass_m0) * ELECTRON_MASS

    w0 = (
        (ELEMENTARY_CHARGE**2 * omega_lo)
        / (4.0 * np.pi * VACUUM_PERMITTIVITY * REDUCED_PLANCK)
        * np.sqrt((2.0 * m_eff) / hw_j)
        * (1.0 / float(eps_inf) - 1.0 / float(eps_0))
    )

    if temperature_k == 0.0:
        n_lo = 0.0
    else:
        ratio = hw_j / (BOLTZMANN_CONSTANT * float(temperature_k))
        if ratio > 700.0:
            n_lo = 0.0
        else:
            n_lo = 1.0 / np.expm1(ratio)

    xp = np.maximum(eps_j, 0.0) / hw_j
    if mode == "mrta":
        k_abs, k_emi = pop_mrta_angular_kernels(xp)
    elif mode == "serta":
        k_abs, k_emi = pop_serta_angular_kernels(xp)
    else:
        raise ValueError(f"Unsupported POP mode '{mode}'; choose 'mrta' or 'serta'.")

    w_abs = n_lo + (0.0 if f_occ_abs is None else np.asarray(f_occ_abs, dtype=np.float64))
    w_emi = (n_lo + 1.0) - (0.0 if f_occ_emi is None else np.asarray(f_occ_emi, dtype=np.float64))
    w_abs = np.clip(w_abs, 0.0, None)
    w_emi = np.clip(w_emi, 0.0, None)

    rate = w0 * (w_abs * k_abs + w_emi * k_emi)
    return np.asarray(np.where(eps_j >= 0.0, rate, 0.0), dtype=np.float64)
