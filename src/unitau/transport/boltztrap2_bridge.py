"""Optional native BoltzTraP2 integration bridge + pure-Python .bt2 writer."""

from __future__ import annotations

import json
import lzma
from pathlib import Path
from typing import Any

import numpy as np

from unitau.constants import ELEMENTARY_CHARGE, HARTREE_TO_EV
from unitau.parsers.base import ElectronicStructure
from unitau.transport.interpolator import InterpolatedBands, TransportGrid


def has_boltztrap2() -> bool:
    """Return True if the upstream Cython-backed BoltzTraP2 package is importable."""
    try:
        import BoltzTraP2.bandlib  # type: ignore  # noqa: F401
        return True
    except ImportError:
        return False


def compute_bt2_sdos(
    eband_ha: np.ndarray,
    vvband_au: np.ndarray,
    npts: int = 3000,
    dosweight: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute BoltzTraP2 BTPDOS and transport distribution when BoltzTraP2 is installed."""
    if not has_boltztrap2():
        raise ImportError(
            "Upstream BoltzTraP2 package is not installed; use unitau's built-in "
            "pure-Python SPKA interpolator (unitau.transport.interpolator) instead."
        )
    import BoltzTraP2.bandlib as BL  # type: ignore

    epsilon, dos, vvdos, _ = BL.BTPDOS(eband_ha, vvband_au, npts=npts, dosweight=dosweight)
    return np.asarray(epsilon) * HARTREE_TO_EV, np.asarray(dos), np.asarray(vvdos)


def save_bt2(
    path: str | Path,
    structure: ElectronicStructure,
    bands: InterpolatedBands,
    *,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Serialize an ElectronicStructure + Fourier-star fit to BoltzTraP2-compatible ``.bt2`` format."""
    p = Path(path)

    def _encode_array(arr: np.ndarray) -> dict[str, Any]:
        if np.iscomplexobj(arr):
            return {
                "BoltzTraP2_type": "Array",
                "array_type": "Complex",
                "real": arr.real.tolist(),
                "imag": arr.imag.tolist(),
            }
        return {
            "BoltzTraP2_type": "Array",
            "array_type": f"NumPy/{arr.dtype.name}",
            "data": arr.tolist(),
        }

    cart_pos = structure.fractional_coords @ structure.lattice_vectors_a
    ebands_ha = (structure.energies_ev.T / HARTREE_TO_EV)
    fermi_ha = (structure.fermi_ev / HARTREE_TO_EV) if structure.fermi_ev is not None else 0.0

    dft_dict = {
        "BoltzTraP2_type": "DFTData",
        "atoms": {
            "BoltzTraP2_type": "Atoms",
            "cell": _encode_array(structure.lattice_vectors_a),
            "positions": _encode_array(cart_pos),
            "symbols": list(structure.species),
            "pbc": [True, True, True],
        },
        "dosweight": float(structure.dosweight),
        "kpoints": _encode_array(structure.kpoints_frac),
        "fermi": float(fermi_ha),
        "ebands": _encode_array(ebands_ha),
        "mommat": None,
        "nelect": float(structure.nelect),
        "magmom": None,
    }
    eq_encoded = [_encode_array(np.asarray(eq)) for eq in bands.equivalences]
    coeffs_encoded = _encode_array(bands.coeffs / HARTREE_TO_EV)
    meta = {
        "format_version": 2,
        "source": "unitau",
        "formula": structure.formula,
        **(metadata or {}),
    }

    p.parent.mkdir(parents=True, exist_ok=True)
    with lzma.open(p, "wt", encoding="utf-8", preset=0) as f:
        json.dump([dft_dict, eq_encoded, coeffs_encoded, meta], f)
    return p


def transport_grid_from_bt2_arrays(
    energy_ev: np.ndarray,
    dos_per_ha: np.ndarray,
    vvdos_au: np.ndarray,
    volume_m3: float,
    vbm_ev: float,
    cbm_ev: float,
    dosweight: float = 2.0,
    formula: str = "Unknown",
) -> TransportGrid:
    """Convert BoltzTraP2 BTPDOS outputs (atomic units) into a SI ``TransportGrid``."""
    from unitau.constants import BOHR_TO_M, HARTREE_TO_EV, REDUCED_PLANCK

    e_h_j = HARTREE_TO_EV * ELEMENTARY_CHARGE
    vel_au_to_si = (e_h_j * BOHR_TO_M) / REDUCED_PLANCK
    d_tot_si = np.maximum(np.asarray(dos_per_ha, dtype=np.float64), 0.0) / (float(volume_m3) * e_h_j)
    d_spin_si = d_tot_si / 2.0 if dosweight >= 1.5 else d_tot_si
    vv_dos_si = (np.asarray(vvdos_au, dtype=np.float64) * (vel_au_to_si**2)) / (float(volume_m3) * e_h_j)

    return TransportGrid(
        energy_ev=np.asarray(energy_ev, dtype=np.float64),
        dos_total_si=d_tot_si,
        dos_spin_si=d_spin_si,
        vv_dos_si=vv_dos_si,
        vbm_ev=float(vbm_ev),
        cbm_ev=float(cbm_ev),
        volume_m3=float(volume_m3),
        dosweight=float(dosweight),
        fit_max_err_ev=0.0,
        mesh_dims=(0, 0, 0),
        formula=formula,
    )
