"""Quantum ESPRESSO parsers for QEXSD XML band outputs and dos.x DOS files."""

from __future__ import annotations

import re
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from unitau.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV
from unitau.parsers.base import DosData, ElectronicStructure


def _unpack_qe_element(name: str) -> str:
    """Strip numeric/underscore tags from QE atomic species label (e.g. 'Fe_1' -> 'Fe')."""
    base = re.split(r"[_\d]", name.strip(), maxsplit=1)[0]
    return base or name.strip()


def _formula_from_species(species: list[str]) -> str:
    counts: dict[str, int] = {}
    for s in species:
        counts[s] = counts.get(s, 0) + 1
    return "".join(f"{k}{v if v > 1 else ''}" for k, v in counts.items())


def _parse_vec(text: str | None) -> list[float]:
    return [float(x) for x in (text or "").split()]


def _extract_volume_from_qe_xml(xml_path: Path) -> float | None:
    try:
        root = ET.parse(xml_path).getroot()
        cell = root.find("./input/atomic_structure/cell")
        if cell is None:
            return None
        basis_a = np.array([_parse_vec(el.text) for el in cell], dtype=np.float64) * BOHR_TO_ANGSTROM
        return abs(float(np.linalg.det(basis_a)))
    except Exception:
        return None


def parse_qe_xml(path: str | Path, *, spin: int = 1) -> ElectronicStructure:
    """Parse Quantum ESPRESSO QEXSD XML file (e.g. ``data-file-schema.xml`` or ``<prefix>.xml``)."""
    p = Path(path)
    root = ET.parse(p).getroot()

    xml_struct = root.find("./input/atomic_structure")
    if xml_struct is None:
        xml_struct = root.find("./output/atomic_structure")
    if xml_struct is None:
        raise ValueError(f"Missing <atomic_structure> in QE XML: {p}")

    xml_cell = xml_struct.find("./cell")
    if xml_cell is None:
        raise ValueError(f"Missing <cell> in QE XML: {p}")
    # Cell vectors are in Bohr -> convert to Angstrom
    basis_a = np.array([_parse_vec(line.text) for line in xml_cell], dtype=np.float64) * BOHR_TO_ANGSTROM
    vol_a3 = abs(float(np.linalg.det(basis_a)))

    species: list[str] = []
    cart_pos_a: list[list[float]] = []
    xml_pos = xml_struct.find("./atomic_positions")
    if xml_pos is not None:
        for atom_el in xml_pos:
            species.append(_unpack_qe_element(atom_el.attrib.get("name", "X")))
            cart_pos_a.append([v * BOHR_TO_ANGSTROM for v in _parse_vec(atom_el.text)])

    if cart_pos_a:
        frac_coords = np.linalg.solve(basis_a.T, np.array(cart_pos_a, dtype=np.float64).T).T % 1.0
    else:
        frac_coords = np.zeros((0, 3), dtype=np.float64)

    xml_rlatt = root.find("./output/basis_set/reciprocal_lattice")
    if xml_rlatt is None:
        # Compute directly from real-space lattice vectors (2*pi cancels if normalized consistently,
        # but QEXSD k_points are in Cartesian 2*pi/a_0; rlatt columns use same convention).
        rlatt = np.linalg.inv(basis_a / BOHR_TO_ANGSTROM)
    else:
        rlatt = np.column_stack([_parse_vec(line.text) for line in xml_rlatt])

    xml_bands = root.find("./output/band_structure")
    if xml_bands is None:
        raise ValueError(f"Missing ./output/band_structure in QE XML: {p}")

    nelect_el = xml_bands.find("./nelec")
    nelect = float(nelect_el.text) if (nelect_el is not None and nelect_el.text) else float(len(species))

    fermi_el = xml_bands.find("./fermi_energy")
    if fermi_el is not None and fermi_el.text:
        fermi_ha = float(fermi_el.text)
    else:
        homo_el = xml_bands.find("./highestOccupiedLevel")
        lumo_el = xml_bands.find("./lowestUnoccupiedLevel")
        if homo_el is not None and lumo_el is not None and homo_el.text and lumo_el.text:
            fermi_ha = 0.5 * (float(homo_el.text) + float(lumo_el.text))
        else:
            fermi_ha = None

    noncol_el = xml_bands.find("./noncolin")
    is_noncol = noncol_el is not None and (noncol_el.text or "").strip().lower() == "true"
    lsda_el = xml_bands.find("./lsda")
    is_lsda = lsda_el is not None and (lsda_el.text or "").strip().lower() == "true"

    dosweight = 1.0 if (is_noncol or is_lsda) else 2.0
    n_occ = int(round(nelect)) if is_noncol else int(round(nelect / 2.0))

    kpoints: list[list[float]] = []
    bands: list[list[float]] = []
    nbnd_up = int(xml_bands.findtext("./nbnd_up") or 0)
    for kp_el in xml_bands.iter("ks_energies"):
        k_cart = np.array(_parse_vec(kp_el.findtext("k_point")), dtype=np.float64)
        k_frac = np.linalg.solve(rlatt, k_cart)
        k_frac -= np.round(k_frac)
        eig_vals = _parse_vec(kp_el.findtext("eigenvalues"))
        if is_lsda and nbnd_up > 0 and len(eig_vals) >= 2 * nbnd_up:
            eig_vals = eig_vals[:nbnd_up] if spin == 1 else eig_vals[nbnd_up : 2 * nbnd_up]
        kpoints.append(k_frac.tolist())
        bands.append(eig_vals)

    energies_ev = np.array(bands, dtype=np.float64) * HARTREE_TO_EV
    fermi_ev = fermi_ha * HARTREE_TO_EV if fermi_ha is not None else None

    return ElectronicStructure(
        formula=_formula_from_species(species),
        lattice_vectors_a=basis_a,
        fractional_coords=frac_coords,
        species=species,
        volume_a3=vol_a3,
        nelect=nelect,
        dosweight=dosweight,
        is_noncollinear=is_noncol,
        n_occ_bands=n_occ,
        kpoints_frac=np.array(kpoints, dtype=np.float64),
        energies_ev=energies_ev,
        fermi_ev=fermi_ev,
        source_format="qe_xml",
        metadata={"path": str(p), "lsda": is_lsda},
    )


def parse_qe_dos(
    path: str | Path,
    *,
    volume_a3: float | None = None,
    xml_path: str | Path | None = None,
) -> DosData:
    """Parse Quantum ESPRESSO ``dos.x`` output file (``dos.dat`` / ``*.dos``).

    Supports both unpolarized 3-column (E, dos, int_dos) and spin-polarized 4-column
    (E, dos_up, dos_dn, int_dos) outputs. Infers E_Fermi from the header if present.
    """
    p = Path(path)
    fermi_ev = 0.0
    rows: list[list[float]] = []

    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            m = re.search(r"EFermi\s*=\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", s, re.I)
            if m:
                fermi_ev = float(m.group(1))
            continue
        parts = s.split()
        try:
            rows.append([float(x) for x in parts])
        except ValueError:
            continue

    if len(rows) < 2:
        raise ValueError(f"Expected >= 2 DOS rows in QE DOS file {p.name}, found {len(rows)}.")

    arr = np.array(rows, dtype=np.float64)
    energies = arr[:, 0]
    if arr.shape[1] >= 4:
        dos_tot = np.maximum(arr[:, 1], 0.0) + np.maximum(arr[:, 2], 0.0)
    else:
        dos_tot = np.maximum(arr[:, 1], 0.0)

    vol = volume_a3
    if vol is None and xml_path is not None:
        vol = _extract_volume_from_qe_xml(Path(xml_path))
    if vol is None:
        for cand in sorted(p.parent.glob("*.xml")) + sorted((p.parent / "out").glob("*.xml")):
            vol = _extract_volume_from_qe_xml(cand)
            if vol is not None:
                break
    if vol is None:
        raise ValueError(
            f"Unit cell volume_a3 is required for SI conversion of {p.name}; pass volume_a3=... or xml_path=..."
        )

    return DosData(
        energy_ev=energies,
        dos_total_per_ev_cell=dos_tot,
        volume_a3=float(vol),
        dosweight=2.0,
        fermi_ev=fermi_ev,
        source_format="qe_dos",
        metadata={"path": str(p)},
    )
