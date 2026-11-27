"""WIEN2k and BoltzTraP2 (.bt2) parsers (.dos1ev, .struct, .scf, .energy/.energyso, .bt2)."""

from __future__ import annotations

import json
import lzma
from pathlib import Path
import re

import numpy as np
from numpy.typing import NDArray

from unitau.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV, RYDBERG_TO_EV
from unitau.parsers.base import DosData, ElectronicStructure

# Transformation matrices mapping conventional row vectors A_conv to primitive row vectors A_prim:
#   A_prim = C2P[latt] @ A_conv
# Following BoltzTraP2 / WIEN2k crystallography conventions.
_WIEN2K_C2P: dict[str, NDArray[np.float64]] = {
    "P": np.eye(3, dtype=np.float64),
    "H": np.eye(3, dtype=np.float64),
    "F": np.array([[0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]], dtype=np.float64),
    "B": np.array([[-0.5, 0.5, 0.5], [0.5, -0.5, 0.5], [0.5, 0.5, -0.5]], dtype=np.float64),
    "CXY": np.array([[0.5, 0.5, 0.0], [-0.5, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64),
    "CXZ": np.array([[0.5, 0.0, 0.5], [0.0, 1.0, 0.0], [-0.5, 0.0, 0.5]], dtype=np.float64),
    "CYZ": np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, -0.5, 0.5]], dtype=np.float64),
    # Rhombohedral in hexagonal cell: primitive lattice vectors matching Bi2Te3.outputtrans P2C_DIR^T
    "R": np.array(
        [
            [2.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [-1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [-1.0 / 3.0, -2.0 / 3.0, 1.0 / 3.0],
        ],
        dtype=np.float64,
    ),
}


def _cellpar_to_vectors(a: float, b: float, c: float, alpha_d: float, beta_d: float, gamma_d: float) -> NDArray[np.float64]:
    alpha, beta, gamma = np.deg2rad([alpha_d, beta_d, gamma_d])
    ca, cb, cg = np.cos(alpha), np.cos(beta), np.cos(gamma)
    sg = max(np.sin(gamma), 1e-12)
    v1 = [a, 0.0, 0.0]
    v2 = [b * cg, b * sg, 0.0]
    c_x = c * cb
    c_y = c * (ca - cb * cg) / sg
    c_z = float(np.sqrt(max(c**2 - c_x**2 - c_y**2, 0.0)))
    v3 = [c_x, c_y, c_z]
    return np.array([v1, v2, v3], dtype=np.float64)


def parse_wien2k_struct(path: str | Path) -> tuple[str, NDArray[np.float64], NDArray[np.float64], list[str], float]:
    """Parse WIEN2k ``.struct`` into primitive (lattice_A, frac_coords, species, volume_A3)."""
    p = Path(path)
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    if len(lines) < 5:
        raise ValueError(f"Invalid WIEN2k .struct file: {p}")

    latt = lines[1][:4].strip().split()[0].upper()
    if latt not in _WIEN2K_C2P:
        raise ValueError(f"Unsupported WIEN2k lattice type '{latt}' in {p.name}.")

    m_ineq = re.search(r"ATOMS\s*:?\s*(\d+)", lines[1], re.I)
    n_ineq = int(m_ineq.group(1)) if m_ineq else 1

    # Lattice parameters on line 4 are always in fixed 10-char columns (Bohr, degrees)
    l4 = lines[3]
    vals = [float(l4[10 * i : 10 * (i + 1)]) for i in range(6)]
    a, b, c = vals[0] * BOHR_TO_ANGSTROM, vals[1] * BOHR_TO_ANGSTROM, vals[2] * BOHR_TO_ANGSTROM
    alpha, beta, gamma = vals[3], vals[4], vals[5]
    # Note WIEN2k often prints 0 or 90 for orthogonal angles; clamp default 90 if zero
    alpha = alpha if alpha > 0.0 else 90.0
    beta = beta if beta > 0.0 else 90.0
    gamma = gamma if gamma > 0.0 else (120.0 if latt in ("H", "R") else 90.0)

    conv_basis = _cellpar_to_vectors(a, b, c, alpha, beta, gamma)
    c2p = _WIEN2K_C2P[latt]
    prim_basis = c2p @ conv_basis
    prim_vol = abs(float(np.linalg.det(prim_basis)))

    coords_conv: list[list[float]] = []
    species: list[str] = []
    idx = 4
    for _ in range(n_ineq):
        while idx < len(lines) and "X=" not in lines[idx]:
            idx += 1
        if idx >= len(lines):
            break
        atom_coords: list[list[float]] = []
        # First position
        m0 = re.search(r"X=\s*([+-]?\d*\.?\d+)\s+Y=\s*([+-]?\d*\.?\d+)\s+Z=\s*([+-]?\d*\.?\d+)", lines[idx])
        if m0:
            atom_coords.append([float(m0.group(1)), float(m0.group(2)), float(m0.group(3))])
        idx += 1
        # MULT line
        mult = 1
        if idx < len(lines) and "MULT=" in lines[idx]:
            mm = re.search(r"MULT=\s*(\d+)", lines[idx])
            if mm:
                mult = int(mm.group(1))
            idx += 1
        while len(atom_coords) < mult and idx < len(lines) and "X=" in lines[idx]:
            mc = re.search(r"X=\s*([+-]?\d*\.?\d+)\s+Y=\s*([+-]?\d*\.?\d+)\s+Z=\s*([+-]?\d*\.?\d+)", lines[idx])
            if mc:
                atom_coords.append([float(mc.group(1)), float(mc.group(2)), float(mc.group(3))])
            idx += 1
        el_name = "X"
        if idx < len(lines):
            tok = lines[idx][:10].strip()
            el_match = re.match(r"([A-Za-z]+)", tok)
            if el_match:
                el_name = el_match.group(1)
        # Skip element line + 3 LOCAL ROT MATRIX lines
        idx += 4
        # For centered lattices (F, B, C*), WIEN2k includes conventional multiples -> fold into prim cell
        if latt == "R":
            # In WIEN2k R lattice, coordinates in .struct are already rhombohedral primitive;
            # map into hexagonal if needed, here retain unique folded into [0, 1)
            for cr in atom_coords:
                coords_conv.append([v % 1.0 for v in cr])
                species.append(el_name)
        else:
            seen_prim: list[NDArray[np.float64]] = []
            inv_c2p_T = np.linalg.inv(c2p).T
            for cr in atom_coords:
                p_frac = (np.array(cr, dtype=np.float64) @ inv_c2p_T) % 1.0
                if not any(np.all(np.abs(((p_frac - s + 0.5) % 1.0) - 0.5) < 1e-4) for s in seen_prim):
                    seen_prim.append(p_frac)
                    coords_conv.append(p_frac.tolist())
                    species.append(el_name)

    return latt, prim_basis, np.array(coords_conv, dtype=np.float64), species, prim_vol


def parse_wien2k_scf_fermi(path: str | Path) -> float | None:
    """Extract Fermi energy [eV] from WIEN2k ``.scf`` (``:FER`` line in Ry)."""
    p = Path(path)
    fermi_ry = None
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith(":FER"):
            m = re.search(r"=\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", line)
            if m:
                fermi_ry = float(m.group(1))
            else:
                fermi_ry = float(line[38:53])
    return fermi_ry * RYDBERG_TO_EV if fermi_ry is not None else None


def parse_wien2k_energy(
    energy_path: str | Path,
    *,
    struct_path: str | Path | None = None,
    scf_path: str | Path | None = None,
    nelect: float | None = None,
) -> ElectronicStructure:
    """Parse WIEN2k ``.energy`` / ``.energyso`` + ``.struct`` (+ optional ``.scf``) into ``ElectronicStructure``."""
    ep = Path(energy_path)
    sp = Path(struct_path) if struct_path else ep.with_suffix(".struct")
    if not sp.is_file():
        # Handle prefix like Si_kp25.energy paired with Si.struct
        cands = sorted(ep.parent.glob("*.struct"))
        if not cands:
            raise FileNotFoundError(f"Could not locate .struct file for {ep}")
        sp = cands[0]

    latt, prim_basis, frac_coords, species, prim_vol = parse_wien2k_struct(sp)

    fermi_ev: float | None = None
    scfp = Path(scf_path) if scf_path else sp.with_suffix(".scf")
    if scfp.is_file():
        fermi_ev = parse_wien2k_scf_fermi(scfp)

    lines = ep.read_text(encoding="ascii", errors="replace").splitlines()
    ln = 0
    while ln < len(lines):
        row = lines[ln]
        try:
            _ = (float(row[:19]), float(row[19:38]), float(row[38:57]), int(row[73:79]))
            break
        except Exception:
            ln += 1

    raw_kpts: list[list[float]] = []
    raw_ebands: list[list[float]] = []
    min_band = 10**9
    while ln < len(lines):
        row = lines[ln]
        try:
            k0, k1, k2 = float(row[:19]), float(row[19:38]), float(row[38:57])
            nband = int(row[73:79])
        except Exception:
            break
        ln += 1
        eb_k: list[float] = []
        for _ in range(nband):
            if ln >= len(lines):
                break
            val_str = lines[ln].split()[1].replace("D", "E").replace("d", "e")
            eb_k.append(float(val_str))
            ln += 1
        if len(eb_k) < nband:
            break
        min_band = min(min_band, nband)
        raw_kpts.append([k0, k1, k2])
        raw_ebands.append(eb_k)

    if not raw_kpts:
        raise ValueError(f"No k-points parsed from WIEN2k energy file: {ep}")

    # Convert .energy k-points (in conventional reciprocal coords unless latt == 'R') -> primitive fractional
    c2p = np.eye(3, dtype=np.float64) if latt == "R" else _WIEN2K_C2P[latt]
    kpts_frac = np.array(raw_kpts, dtype=np.float64) @ c2p
    energies_ev = np.array([b[:min_band] for b in raw_ebands], dtype=np.float64) * RYDBERG_TO_EV

    is_so = ep.suffix.lower().endswith("so")
    dosweight = 1.0 if is_so else 2.0

    # Determine occupied band count from Fermi energy if nelect not passed
    if nelect is not None:
        n_occ = int(round(nelect if is_so else nelect / 2.0))
        ne_val = float(nelect)
    elif fermi_ev is not None:
        occ_per_k = np.sum(energies_ev <= fermi_ev + 1e-6, axis=1)
        n_occ = int(np.min(occ_per_k))
        ne_val = float(n_occ * dosweight)
    else:
        n_occ = min_band // 2
        ne_val = float(n_occ * dosweight)

    counts: dict[str, int] = {}
    for s in species:
        counts[s] = counts.get(s, 0) + 1
    formula = "".join(f"{k}{v if v > 1 else ''}" for k, v in counts.items())

    return ElectronicStructure(
        formula=formula,
        lattice_vectors_a=prim_basis,
        fractional_coords=frac_coords,
        species=species,
        volume_a3=prim_vol,
        nelect=ne_val,
        dosweight=dosweight,
        is_noncollinear=is_so,
        n_occ_bands=n_occ,
        kpoints_frac=kpts_frac,
        energies_ev=energies_ev,
        fermi_ev=fermi_ev,
        source_format="wien2k_energy",
        metadata={"energy_path": str(ep), "struct_path": str(sp), "lattice_type": latt},
    )


def parse_wien2k_dos(
    path: str | Path,
    *,
    volume_a3: float | None = None,
    struct_path: str | Path | None = None,
    dosweight: float = 2.0,
) -> DosData:
    """Parse WIEN2k ``.dos1ev`` (or ``.dos1evup``/``dn``) text table into ``DosData``.

    If ``volume_a3`` is omitted, searches for ``struct_path`` or a sibling ``*.struct`` file.
    """
    p = Path(path)
    fermi_ev = 0.0
    rows: list[list[float]] = []

    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith("#"):
            m = re.search(r"#?\s*EF\s*=\s*([+-]?\d*\.?\d+(?:[eE][+-]?\d+)?)", s, re.I)
            if m:
                fermi_ev = float(m.group(1))
            continue
        parts = s.split()
        try:
            rows.append([float(parts[0]), float(parts[1])])
        except (ValueError, IndexError):
            continue

    if len(rows) < 2:
        raise ValueError(f"Expected >= 2 data rows in WIEN2k DOS file {p.name}.")

    vol = volume_a3
    if vol is None:
        sp = Path(struct_path) if struct_path else p.with_suffix(".struct")
        if not sp.is_file():
            cands = sorted(p.parent.glob("*.struct"))
            if cands:
                sp = cands[0]
        if sp.is_file():
            _, _, _, _, vol = parse_wien2k_struct(sp)
    if vol is None:
        raise ValueError(f"Unit cell volume_a3 could not be inferred for {p.name}; pass volume_a3=... or struct_path=...")

    arr = np.array(rows, dtype=np.float64)
    return DosData(
        energy_ev=arr[:, 0],
        dos_total_per_ev_cell=np.maximum(arr[:, 1], 0.0),
        volume_a3=float(vol),
        dosweight=float(dosweight),
        fermi_ev=fermi_ev,
        source_format="wien2k_dos1ev",
        metadata={"path": str(p)},
    )


def _bt2_object_hook(d: dict) -> object:
    if d.get("BoltzTraP2_type") == "Array":
        if d.get("array_type") == "Complex":
            return np.array(d["real"]) + 1j * np.array(d["imag"])
        return np.array(d["data"])
    return d


def parse_bt2(path: str | Path) -> tuple[ElectronicStructure, dict]:
    """Load a BoltzTraP2 ``.bt2`` archive (lzma-compressed JSON) without requiring C extensions.

    Returns ``(ElectronicStructure, extra_dict)`` where ``extra_dict`` preserves the raw
    ``equivalences``, ``coeffs``, and ``metadata`` stored inside the ``.bt2`` archive.
    """
    p = Path(path)
    with lzma.open(p, "rt", encoding="utf-8") as f:
        loaded = json.load(f, object_hook=_bt2_object_hook)

    dft_dict, equivalences, coeffs, metadata = loaded[0], loaded[1], loaded[2], loaded[3]
    atoms_dict = dft_dict["atoms"]
    cell = np.asarray(atoms_dict["cell"], dtype=np.float64)
    positions_cart = np.asarray(atoms_dict["positions"], dtype=np.float64)
    frac_coords = np.linalg.solve(cell.T, positions_cart.T).T % 1.0
    species = list(atoms_dict.get("symbols", []))
    if not species and "numbers" in atoms_dict:
        species = [str(n) for n in atoms_dict["numbers"]]
    vol = abs(float(np.linalg.det(cell)))

    ebands_ha = np.asarray(dft_dict["ebands"], dtype=np.float64)
    # BoltzTraP2 stores ebands with shape (nbands, nkpoints) -> transpose to (nkpoints, nbands)
    energies_ev = ebands_ha.T * HARTREE_TO_EV
    kpts = np.asarray(dft_dict["kpoints"], dtype=np.float64)
    dw = float(dft_dict.get("dosweight", 2.0))
    nelect = float(dft_dict.get("nelect", 0.0))
    fermi_ha = dft_dict.get("fermi")
    fermi_ev = float(fermi_ha) * HARTREE_TO_EV if fermi_ha is not None else None
    is_nc = dw < 1.5
    if nelect > 0.0:
        n_occ = int(round(nelect if is_nc else nelect / 2.0))
    elif fermi_ev is not None:
        n_occ = int(np.min(np.sum(energies_ev <= fermi_ev + 1e-6, axis=1)))
        nelect = n_occ * dw
    else:
        n_occ = energies_ev.shape[1] // 2

    counts: dict[str, int] = {}
    for s in species:
        counts[s] = counts.get(s, 0) + 1
    formula = "".join(f"{k}{v if v > 1 else ''}" for k, v in counts.items())

    es = ElectronicStructure(
        formula=formula or "Unknown",
        lattice_vectors_a=cell,
        fractional_coords=frac_coords,
        species=species,
        volume_a3=vol,
        nelect=nelect,
        dosweight=dw,
        is_noncollinear=is_nc,
        n_occ_bands=n_occ,
        kpoints_frac=kpts,
        energies_ev=energies_ev,
        fermi_ev=fermi_ev,
        source_format="bt2",
        metadata={"path": str(p), "bt2_metadata": metadata},
    )
    return es, {"equivalences": [np.array(eq) for eq in equivalences], "coeffs": np.array(coeffs), "metadata": metadata}
