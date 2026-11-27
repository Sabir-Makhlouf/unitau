"""DOS-weighted Acoustic Deformation Potential (ADP) scattering in strict SI units.

Implements:
    1 / tau_ADP(E, T) = (2 * pi * k_B * T * E_d^2) / (hbar * C_eff) * D_spin(E)

where D_spin(E) is the first-principles DFT electronic density of states per unit volume,
per unit energy [states / J / m^3], per spin channel (capturing multi-valley and non-parabolic
band features without single-parabolic-band assumptions).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from unitau.constants import BOLTZMANN_CONSTANT, EV_TO_J, GPA_TO_PA, REDUCED_PLANCK


def voigt_elastic_modulus(
    c11: float,
    c22: float,
    c33: float,
    c44: float,
    c55: float,
    c66: float,
    c12: float,
    c13: float,
    c23: float,
) -> float:
    """Compute polycrystalline Voigt longitudinal effective elastic constant C_eff.

    Works identically in GPa (input GPa -> output GPa) or Pa (input Pa -> output Pa).
    Formula:
        C_eff = (C11 + C22 + C33) / 5 + 2 * (C12 + C13 + C23) / 15 + 4 * (C44 + C55 + C66) / 15
    """
    c_eff = (c11 + c22 + c33) / 5.0 + 2.0 * (c12 + c13 + c23) / 15.0 + 4.0 * (c44 + c55 + c66) / 15.0
    if c_eff <= 0.0:
        raise ValueError(f"Effective elastic modulus must be positive; got {c_eff}.")
    return float(c_eff)


def spherical_deformation_potential(d1: float, d2: float, d3: float) -> float:
    """Directional spherical RMS average of a diagonal deformation potential tensor diag(d1, d2, d3).

    Computes sqrt(<(n^T D n)^2>_{S^2}) = sqrt((3*(d1^2 + d2^2 + d3^2) + 2*(d1*d2 + d1*d3 + d2*d3)) / 15).
    Reduces identically to |d| when d1 == d2 == d3 == d.
    """
    mean_sq = (3.0 * (d1**2 + d2**2 + d3**2) + 2.0 * (d1 * d2 + d1 * d3 + d2 * d3)) / 15.0
    return float(np.sqrt(max(mean_sq, 0.0)))


def adp_scattering_rate(
    dos_spin_si: ArrayLike,
    temperature_k: float,
    deformation_potential_ev: float,
    elastic_modulus_gpa: float | None = None,
    *,
    elastic_modulus_pa: float | None = None,
) -> NDArray[np.float64]:
    """Compute DOS-weighted acoustic deformation potential scattering rate 1 / tau_ADP [s^-1].

    Parameters
    ----------
    dos_spin_si:
        Electronic density of states per spin channel in SI units [states / J / m^3].
        Note: For spin-unpolarized DFT (dosweight = 2), D_spin(E) = D_total(E) / 2.
        For SOC / non-collinear DFT (dosweight = 1), each Kohn-Sham band is already spin-resolved.
    temperature_k:
        Lattice temperature T in Kelvin [K]. Must be >= 0.
    deformation_potential_ev:
        Acoustic deformation potential E_d in eV. Converted internally to Joules.
    elastic_modulus_gpa:
        Effective longitudinal elastic constant C_eff in GPa. Mutually exclusive with elastic_modulus_pa.
    elastic_modulus_pa:
        Effective longitudinal elastic constant C_eff in Pa [J/m^3].

    Returns
    -------
    NDArray[np.float64]
        Scattering rate 1 / tau_ADP(E, T) in s^-1.
    """
    if temperature_k < 0.0:
        raise ValueError(f"Temperature must be non-negative; got {temperature_k} K.")

    if elastic_modulus_pa is None:
        if elastic_modulus_gpa is None:
            raise ValueError("Provide either elastic_modulus_gpa or elastic_modulus_pa.")
        c_eff_pa = float(elastic_modulus_gpa) * GPA_TO_PA
    else:
        c_eff_pa = float(elastic_modulus_pa)

    if c_eff_pa <= 0.0:
        raise ValueError(f"Elastic modulus C_eff must be positive; got {c_eff_pa} Pa.")

    dos_arr = np.asarray(dos_spin_si, dtype=np.float64)
    if np.any(dos_arr < 0.0):
        dos_arr = np.maximum(dos_arr, 0.0)

    ed_j = float(deformation_potential_ev) * EV_TO_J
    prefactor = (2.0 * np.pi * BOLTZMANN_CONSTANT * float(temperature_k) * ed_j**2) / (
        REDUCED_PLANCK * c_eff_pa
    )
    return np.asarray(prefactor * dos_arr, dtype=np.float64)
