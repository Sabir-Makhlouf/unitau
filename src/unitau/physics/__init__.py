"""Core SI-verified analytical scattering physics modules for unitau."""

from unitau.physics.adp import (
    adp_scattering_rate,
    spherical_deformation_potential,
    voigt_elastic_modulus,
)
from unitau.physics.imp import (
    brooks_herring_g_factor,
    imp_scattering_rate,
    inverse_screening_length_sq,
)
from unitau.physics.matthiessen import (
    ScatteringBreakdown,
    ScatteringParameters,
    combine_matthiessen_rates,
    compute_scattering_breakdown,
)
from unitau.physics.pop import (
    pop_mrta_angular_kernels,
    pop_scattering_rate,
    pop_serta_angular_kernels,
    resolve_lo_angular_frequency,
)

__all__ = [
    "ScatteringBreakdown",
    "ScatteringParameters",
    "adp_scattering_rate",
    "brooks_herring_g_factor",
    "combine_matthiessen_rates",
    "compute_scattering_breakdown",
    "imp_scattering_rate",
    "inverse_screening_length_sq",
    "pop_mrta_angular_kernels",
    "pop_scattering_rate",
    "pop_serta_angular_kernels",
    "resolve_lo_angular_frequency",
    "spherical_deformation_potential",
    "voigt_elastic_modulus",
]
