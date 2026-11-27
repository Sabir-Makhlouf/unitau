"""Common data structures for parsed DFT electronic structures and densities of states."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from unitau.constants import ANGSTROM_TO_M, ELEMENTARY_CHARGE


@dataclass(frozen=True)
class ElectronicStructure:
    """Unified full-Brillouin-zone DFT electronic structure container."""

    formula: str
    lattice_vectors_a: NDArray[np.float64]  # shape (3, 3), row vectors in Angstrom
    fractional_coords: NDArray[np.float64]  # shape (N_atoms, 3)
    species: list[str]
    volume_a3: float
    nelect: float
    dosweight: float  # 2.0 (spin-degenerate) or 1.0 (spin-polarized / non-collinear SOC)
    is_noncollinear: bool
    n_occ_bands: int
    kpoints_frac: NDArray[np.float64]  # shape (N_k, 3)
    energies_ev: NDArray[np.float64]  # shape (N_k, N_bands)
    fermi_ev: float | None = None
    source_format: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def volume_m3(self) -> float:
        """Unit cell volume in cubic meters [m^3]."""
        return float(self.volume_a3) * (ANGSTROM_TO_M**3)


@dataclass(frozen=True)
class DosData:
    """Unified electronic Density of States (DOS) container in strict SI + eV coordinates."""

    energy_ev: NDArray[np.float64]  # Energy grid [eV]
    dos_total_per_ev_cell: NDArray[np.float64]  # States / eV / unit cell (both spins if unpolarized)
    volume_a3: float
    dosweight: float = 2.0  # 2.0 if spin-degenerate, 1.0 if spin-resolved
    fermi_ev: float = 0.0
    vbm_ev: float | None = None
    cbm_ev: float | None = None
    source_format: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def volume_m3(self) -> float:
        """Unit cell volume in [m^3]."""
        return float(self.volume_a3) * (ANGSTROM_TO_M**3)

    @property
    def dos_total_si(self) -> NDArray[np.float64]:
        """Total electronic DOS in SI units [states / J / m^3]."""
        return np.asarray(
            self.dos_total_per_ev_cell / (self.volume_m3 * ELEMENTARY_CHARGE),
            dtype=np.float64,
        )

    @property
    def dos_spin_si(self) -> NDArray[np.float64]:
        """Electronic DOS per spin channel in SI units [states / J / m^3]."""
        tot = self.dos_total_si
        return tot / 2.0 if self.dosweight >= 1.5 else tot
