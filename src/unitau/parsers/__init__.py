"""Multi-DFT parsers for WIEN2k, VASP, Quantum ESPRESSO, BoltzTraP2 (.bt2), CSV, and JSON."""

from __future__ import annotations

from pathlib import Path

from unitau.parsers.base import DosData, ElectronicStructure
from unitau.parsers.generic import parse_generic_csv, parse_generic_json
from unitau.parsers.qe import parse_qe_dos, parse_qe_xml
from unitau.parsers.vasp import parse_doscar, parse_vasprun
from unitau.parsers.wien2k import (
    parse_bt2,
    parse_wien2k_dos,
    parse_wien2k_energy,
    parse_wien2k_scf_fermi,
    parse_wien2k_struct,
)


def auto_parse(
    path: str | Path,
    *,
    volume_a3: float | None = None,
    struct_path: str | Path | None = None,
) -> ElectronicStructure | DosData:
    """Automatically detect DFT file format and parse into ``ElectronicStructure`` or ``DosData``."""
    p = Path(path)
    name_low = p.name.lower()
    suf_low = p.suffix.lower()

    if name_low == "doscar" or name_low.endswith(".doscar"):
        return parse_doscar(p, volume_a3=volume_a3)
    if name_low.endswith("vasprun.xml") or name_low.endswith("vasprun.xml.gz"):
        return parse_vasprun(p)
    if suf_low == ".bt2":
        es, _ = parse_bt2(p)
        return es
    if ".dos1ev" in name_low:
        return parse_wien2k_dos(p, volume_a3=volume_a3, struct_path=struct_path)
    if suf_low in (".energy", ".energyso"):
        return parse_wien2k_energy(p, struct_path=struct_path)
    if suf_low == ".xml":
        # Distinguish VASP vasprun vs QE QEXSD XML by checking root/prefix
        head = p.read_text(encoding="utf-8", errors="ignore")[:1000]
        if "<modeling" in head or "vasp" in head.lower():
            return parse_vasprun(p)
        return parse_qe_xml(p)
    if name_low.endswith(".xml.gz"):
        return parse_vasprun(p)
    if "dos" in name_low and suf_low in (".dat", ".dos"):
        return parse_qe_dos(p, volume_a3=volume_a3)
    if suf_low == ".json":
        return parse_generic_json(p)
    if suf_low in (".csv", ".tsv", ".dat"):
        return parse_generic_csv(p, volume_a3=volume_a3)

    raise ValueError(f"Could not auto-detect DFT format for '{p.name}'.")


__all__ = [
    "DosData",
    "ElectronicStructure",
    "auto_parse",
    "parse_bt2",
    "parse_doscar",
    "parse_generic_csv",
    "parse_generic_json",
    "parse_qe_dos",
    "parse_qe_xml",
    "parse_vasprun",
    "parse_wien2k_dos",
    "parse_wien2k_energy",
    "parse_wien2k_scf_fermi",
    "parse_wien2k_struct",
]
