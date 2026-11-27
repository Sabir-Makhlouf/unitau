"""Generic CSV and JSON parsers for DOS and full electronic band-structure datasets."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from unitau.parsers.base import DosData, ElectronicStructure


def parse_generic_csv(
    path: str | Path,
    *,
    volume_a3: float | None = None,
    dosweight: float = 2.0,
    fermi_ev: float = 0.0,
    vbm_ev: float | None = None,
    cbm_ev: float | None = None,
    energy_shift_ev: float = 0.0,
) -> DosData:
    """Parse a generic 2-column (or multi-column) CSV/whitespace-delimited DOS file.

    Header comment lines starting with ``#`` are scanned for optional metadata such as
    ``# volume_A3 = 40.0`` or ``# fermi_eV = 5.2`` when explicit overrides are not given.
    """
    p = Path(path)
    meta_vol = volume_a3
    meta_fermi = fermi_ev
    meta_dw = dosweight
    rows: list[list[float]] = []

    text = p.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#") or s.startswith("!"):
            if meta_vol is None:
                m = re.search(r"volume_A3\s*[:=]\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", s, re.I)
                if m:
                    meta_vol = float(m.group(1))
            m_f = re.search(r"fermi_eV\s*[:=]\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", s, re.I)
            if m_f and fermi_ev == 0.0:
                meta_fermi = float(m_f.group(1))
            m_d = re.search(r"dosweight\s*[:=]\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", s, re.I)
            if m_d and dosweight == 2.0:
                meta_dw = float(m_d.group(1))
            continue
        # Skip column header row if non-numeric
        parts = [tok.strip() for tok in next(csv.reader([s]))] if "," in s else s.split()
        try:
            vals = [float(x) for x in parts[:2]]
            rows.append(vals)
        except ValueError:
            continue

    if meta_vol is None or meta_vol <= 0.0:
        raise ValueError(
            f"Unit cell volume_a3 is required for SI DOS conversion in {p.name} "
            "(pass volume_a3=... or add `# volume_A3 = <val>` header)."
        )
    if len(rows) < 2:
        raise ValueError(f"Expected at least 2 numeric DOS rows in {p.name}, got {len(rows)}.")

    arr = np.asarray(rows, dtype=np.float64)
    order = np.argsort(arr[:, 0])
    e_ev = arr[order, 0] + energy_shift_ev
    dos_val = np.maximum(arr[order, 1], 0.0)
    return DosData(
        energy_ev=e_ev,
        dos_total_per_ev_cell=dos_val,
        volume_a3=float(meta_vol),
        dosweight=float(meta_dw),
        fermi_ev=float(meta_fermi) + energy_shift_ev,
        vbm_ev=vbm_ev,
        cbm_ev=cbm_ev,
        source_format="csv",
        metadata={"path": str(p)},
    )


def parse_generic_json(path: str | Path) -> DosData | ElectronicStructure:
    """Parse a unitau generic JSON file containing either DOS or full k-resolved band data."""
    p = Path(path)
    payload = json.loads(p.read_text(encoding="utf-8"))

    if "energies_eV" in payload and "kpoints_frac" in payload:
        basis = np.asarray(payload["lattice_vectors_A"], dtype=np.float64)
        vol = float(payload.get("volume_A3", abs(np.linalg.det(basis))))
        is_nc = bool(payload.get("is_noncollinear", False))
        dw = float(payload.get("dosweight", 1.0 if is_nc else 2.0))
        nelect = float(payload["nelect"])
        n_occ = int(payload.get("n_occ_bands", round(nelect if is_nc else nelect / 2.0)))
        return ElectronicStructure(
            formula=str(payload.get("formula", "Unknown")),
            lattice_vectors_a=basis,
            fractional_coords=np.asarray(payload["fractional_coords"], dtype=np.float64),
            species=[str(s) for s in payload["species"]],
            volume_a3=vol,
            nelect=nelect,
            dosweight=dw,
            is_noncollinear=is_nc,
            n_occ_bands=n_occ,
            kpoints_frac=np.asarray(payload["kpoints_frac"], dtype=np.float64),
            energies_ev=np.asarray(payload["energies_eV"], dtype=np.float64),
            fermi_ev=payload.get("fermi_eV"),
            source_format="json",
            metadata={"path": str(p)},
        )

    if "energy_eV" in payload and "dos_per_eV" in payload:
        return DosData(
            energy_ev=np.asarray(payload["energy_eV"], dtype=np.float64),
            dos_total_per_ev_cell=np.maximum(np.asarray(payload["dos_per_eV"], dtype=np.float64), 0.0),
            volume_a3=float(payload["volume_A3"]),
            dosweight=float(payload.get("dosweight", 2.0)),
            fermi_ev=float(payload.get("fermi_eV", 0.0)),
            vbm_ev=payload.get("vbm_eV"),
            cbm_ev=payload.get("cbm_eV"),
            source_format="json",
            metadata={"path": str(p)},
        )

    raise ValueError(
        f"Unrecognized JSON schema in {p.name}: expected ('energy_eV', 'dos_per_eV', 'volume_A3') "
        "or ('lattice_vectors_A', 'kpoints_frac', 'energies_eV', 'nelect')."
    )
