"""VASP parsers for vasprun.xml (.xml / .xml.gz) and DOSCAR."""

from __future__ import annotations

import gzip
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from numpy.typing import NDArray

from unitau.parsers.base import DosData, ElectronicStructure


def _find_vasp_structure(root: ET.Element) -> ET.Element:
    for xpath in (
        ".//structure[@name='finalpos']",
        ".//calculation/structure",
        ".//structure",
    ):
        el = root.find(xpath)
        if el is not None:
            return el
    raise ValueError("Could not locate <structure> block in vasprun XML.")


def _chemical_formula(species: list[str]) -> str:
    counts: dict[str, int] = {}
    for s in species:
        counts[s] = counts.get(s, 0) + 1
    return "".join(f"{el}{cnt if cnt > 1 else ''}" for el, cnt in counts.items())


def parse_vasprun(
    path: str | Path | None = None,
    *,
    xml_bytes: bytes | None = None,
    spin: int = 1,
) -> ElectronicStructure:
    """Parse VASP ``vasprun.xml`` or ``vasprun.xml.gz`` into an ``ElectronicStructure``.

    Automatically selects zero-weight NSCF k-points when a hybrid/dense k-mesh calculation
    mixes weighted SCF points with unweighted band/mesh points.
    """
    if xml_bytes is None:
        if path is None:
            raise ValueError("Provide either path or xml_bytes.")
        p = Path(path)
        raw = p.read_bytes()
        if p.suffix.lower() == ".gz" or raw[:2] == b"\x1f\x8b":
            raw = gzip.decompress(raw)
        src_name = str(p)
    else:
        raw = gzip.decompress(xml_bytes) if xml_bytes[:2] == b"\x1f\x8b" else xml_bytes
        src_name = "<memory>"

    root = ET.fromstring(raw)
    struct = _find_vasp_structure(root)
    basis = np.array(
        [[float(x) for x in v.text.split()] for v in struct.findall("./crystal/varray[@name='basis']/v")],
        dtype=np.float64,
    )
    positions = np.array(
        [[float(x) for x in v.text.split()] for v in struct.findall("./varray[@name='positions']/v")],
        dtype=np.float64,
    )
    species = [c.text.strip() for c in root.findall(".//atominfo/array[@name='atoms']/set/rc/c[1]")]
    vol = abs(float(np.linalg.det(basis)))

    nelect_el = root.find(".//parameters/separator[@name='electronic']/i[@name='NELECT']")
    nelect = float(nelect_el.text) if nelect_el is not None else float(len(species))

    kpts = np.array(
        [[float(x) for x in v.text.split()] for v in root.findall(".//kpoints/varray[@name='kpointlist']/v")],
        dtype=np.float64,
    )
    wt_nodes = root.findall(".//kpoints/varray[@name='weights']/v")
    wts = np.array([float(v.text.strip()) for v in wt_nodes], dtype=np.float64) if wt_nodes else None

    spin_comment = f"spin {spin}"
    spin_block = root.find(f".//calculation/eigenvalues/array/set/set[@comment='{spin_comment}']")
    if spin_block is None:
        spin_block = root.find(".//calculation/eigenvalues/array/set/set")
    if spin_block is None:
        raise ValueError("Could not locate <eigenvalues> block in vasprun XML.")
    eigs = np.array(
        [[float(r.text.split()[0]) for r in kset.findall("r")] for kset in spin_block.findall("set")],
        dtype=np.float64,
    )

    if wts is not None and len(wts) == len(kpts) and np.any(wts == 0.0) and np.any(wts > 0.0):
        mask = wts == 0.0
        kpts = kpts[mask]
        eigs = eigs[mask]

    lnoncol_el = root.find(
        ".//parameters/separator[@name='electronic']/separator[@name='electronic spin']/i[@name='LNONCOLLINEAR']"
    )
    ispin_el = root.find(
        ".//parameters/separator[@name='electronic']/separator[@name='electronic spin']/i[@name='ISPIN']"
    )
    is_noncol = lnoncol_el is not None and "T" in (lnoncol_el.text or "")
    ispin = int(float(ispin_el.text)) if (ispin_el is not None and ispin_el.text) else 1
    dosweight = 1.0 if (is_noncol or ispin == 2) else 2.0
    n_occ = int(round(nelect)) if is_noncol else int(round(nelect / 2.0))

    efermi_el = root.find(".//calculation/dos/i[@name='efermi']")
    fermi_ev = float(efermi_el.text) if (efermi_el is not None and efermi_el.text) else None

    return ElectronicStructure(
        formula=_chemical_formula(species),
        lattice_vectors_a=basis,
        fractional_coords=positions,
        species=species,
        volume_a3=vol,
        nelect=nelect,
        dosweight=dosweight,
        is_noncollinear=is_noncol,
        n_occ_bands=n_occ,
        kpoints_frac=kpts,
        energies_ev=eigs,
        fermi_ev=fermi_ev,
        source_format="vasprun",
        metadata={"path": src_name, "ispin": ispin},
    )


def _volume_from_poscar(poscar_path: Path) -> float:
    lines = poscar_path.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 5:
        raise ValueError(f"Invalid POSCAR file: {poscar_path}")
    scale = float(lines[1].split()[0])
    mat = np.array([[float(x) for x in lines[i].split()[:3]] for i in range(2, 5)], dtype=np.float64)
    vol = abs(float(np.linalg.det(mat)))
    if scale < 0.0:
        return abs(scale)
    return vol * (scale**3)


def parse_doscar(
    path: str | Path,
    *,
    volume_a3: float | None = None,
    poscar_path: str | Path | None = None,
) -> DosData:
    """Parse VASP ``DOSCAR`` (3-column non-magnetic or 5-column spin-polarized) into ``DosData``.

    If ``volume_a3`` is not specified, attempts to infer it from ``poscar_path`` or a
    sibling ``POSCAR`` / ``CONTCAR`` in the same directory.
    """
    p = Path(path)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 8:
        raise ValueError(f"DOSCAR too short: {p}")

    # First line often holds ion count, 4th word or 5th line has metadata; line index 5 is header
    header_parts = lines[5].split()
    if len(header_parts) < 4:
        raise ValueError(f"Malformed DOSCAR energy header on line 6: {lines[5]!r}")
    nedos = int(round(float(header_parts[2])))
    efermi = float(header_parts[3])

    data_lines = lines[6 : 6 + nedos]
    if len(data_lines) < 2:
        raise ValueError(f"Expected {nedos} DOS rows in {p.name}, found {len(data_lines)}.")
    arr = np.array([[float(x) for x in ln.split()] for ln in data_lines], dtype=np.float64)
    energies = arr[:, 0]
    if arr.shape[1] >= 5:
        # Spin-polarized: E, DOS(up), DOS(down), intDOS(up), intDOS(down)
        dos_tot = np.maximum(arr[:, 1], 0.0) + np.maximum(arr[:, 2], 0.0)
        dosweight = 2.0  # sum of both spin channels per cell
    else:
        # Unpolarized (ISPIN=1): VASP DOSCAR col 1 is total states / eV / cell (already summed? check norm)
        dos_tot = np.maximum(arr[:, 1], 0.0)
        dosweight = 2.0

    vol = volume_a3
    if vol is None:
        candidates = [Path(poscar_path)] if poscar_path else [p.parent / "POSCAR", p.parent / "CONTCAR"]
        for cand in candidates:
            if cand.is_file():
                vol = _volume_from_poscar(cand)
                break
    if vol is None:
        # Check line 2 in DOSCAR header (sometimes contains VASP volume/atom in col 1 * natoms, but unsafe)
        raise ValueError(
            f"Unit cell volume_a3 could not be inferred for {p.name}; pass volume_a3=... or poscar_path=..."
        )

    # Estimate VBM / CBM if Fermi lies in a zero-DOS gap
    vbm, cbm = _estimate_gap_edges(energies, dos_tot, efermi)
    return DosData(
        energy_ev=energies,
        dos_total_per_ev_cell=dos_tot,
        volume_a3=float(vol),
        dosweight=dosweight,
        fermi_ev=efermi,
        vbm_ev=vbm,
        cbm_ev=cbm,
        source_format="doscar",
        metadata={"path": str(p)},
    )


def _estimate_gap_edges(
    energy_ev: NDArray[np.float64], dos: NDArray[np.float64], fermi_ev: float
) -> tuple[float | None, float | None]:
    """Infer VBM and CBM around fermi_ev when a clear zero-DOS gap surrounds Fermi."""
    idx_f = int(np.searchsorted(energy_ev, fermi_ev))
    if 0 < idx_f < len(dos) and dos[idx_f] <= 1e-6:
        below = np.where((np.arange(len(dos)) <= idx_f) & (dos > 1e-6))[0]
        above = np.where((np.arange(len(dos)) >= idx_f) & (dos > 1e-6))[0]
        if len(below) > 0 and len(above) > 0:
            return float(energy_ev[below[-1]]), float(energy_ev[above[0]])
    return None, None
