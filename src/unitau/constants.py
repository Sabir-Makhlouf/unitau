"""Physical constants and unit conversion factors in strict SI units (CODATA 2018/2022)."""

from __future__ import annotations

# Exact SI defining constants
ELEMENTARY_CHARGE: float = 1.602176634e-19  # C (also 1 eV in J)
BOLTZMANN_CONSTANT: float = 1.380649e-23  # J / K
PLANCK_CONSTANT: float = 6.62607015e-34  # J * s
REDUCED_PLANCK: float = 1.0545718176461565e-34  # h / (2 * pi) [J * s]

# Fundamental measured SI constants (CODATA 2018/2022)
VACUUM_PERMITTIVITY: float = 8.8541878128e-12  # F / m = C^2 / (N * m^2)
ELECTRON_MASS: float = 9.1093837015e-31  # kg

# Unit conversions to SI
EV_TO_J: float = ELEMENTARY_CHARGE  # 1 eV -> J
J_TO_EV: float = 1.0 / ELEMENTARY_CHARGE  # 1 J -> eV
ANGSTROM_TO_M: float = 1e-10  # 1 A -> m
BOHR_TO_M: float = 5.29177210903e-11  # 1 a0 -> m
BOHR_TO_ANGSTROM: float = 0.529177210903  # 1 a0 -> A
HARTREE_TO_EV: float = 27.211386245988  # 1 Ha -> eV
RYDBERG_TO_EV: float = 13.605693122994  # 1 Ry -> eV
GPA_TO_PA: float = 1e9  # 1 GPa -> Pa (N/m^2 = J/m^3)
THZ_TO_RAD_S: float = 2.0 * 3.141592653589793 * 1e12  # nu [THz] -> omega [rad/s]
INV_CM_TO_RAD_S: float = 2.0 * 3.141592653589793 * 2.99792458e10  # nu~ [cm^-1] -> omega [rad/s]

# Default BoltzTraP2 Constant Relaxation Time Approximation (CRTA) value
CRTA_DEFAULT_TAU_S: float = 1e-14  # s
