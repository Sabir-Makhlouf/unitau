"""Unit and real-archive integration tests for multi-DFT parsers (VASP, WIEN2k, QE, CSV, JSON, bt2)."""

from __future__ import annotations

import json
from pathlib import Path
import tarfile
import zipfile

import numpy as np
import pytest

from unitau.constants import BOHR_TO_ANGSTROM, HARTREE_TO_EV, RYDBERG_TO_EV
from unitau.parsers import (
    DosData,
    ElectronicStructure,
    auto_parse,
    parse_bt2,
    parse_doscar,
    parse_generic_csv,
    parse_generic_json,
    parse_qe_dos,
    parse_qe_xml,
    parse_vasprun,
    parse_wien2k_dos,
    parse_wien2k_energy,
    parse_wien2k_struct,
)
from unitau.transport import InterpolatedBands, save_bt2


def test_generic_csv_and_json_roundtrip(tmp_path: Path):
    csv_file = tmp_path / "dos.csv"
    csv_file.write_text(
        "# volume_A3 = 40.5\n# fermi_eV = 0.5\nenergy_eV,dos\n-0.5,1.2\n0.0,0.0\n0.5,0.0\n1.0,0.8\n",
        encoding="utf-8",
    )
    dos_csv = auto_parse(csv_file)
    assert isinstance(dos_csv, DosData)
    assert dos_csv.volume_a3 == pytest.approx(40.5)
    assert dos_csv.dos_spin_si.shape == (4,)
    np.testing.assert_allclose(dos_csv.dos_spin_si, dos_csv.dos_total_si / 2.0)

    json_dos_file = tmp_path / "dos.json"
    json_dos_file.write_text(
        json.dumps({"energy_eV": [-1.0, 0.0, 1.0], "dos_per_eV": [2.0, 0.0, 1.5], "volume_A3": 50.0, "dosweight": 1.0}),
        encoding="utf-8",
    )
    dos_js = parse_generic_json(json_dos_file)
    assert isinstance(dos_js, DosData)
    np.testing.assert_allclose(dos_js.dos_spin_si, dos_js.dos_total_si)

    band_json = tmp_path / "bands.json"
    band_json.write_text(
        json.dumps(
            {
                "formula": "TestSi",
                "lattice_vectors_A": [[0, 2.7, 2.7], [2.7, 0, 2.7], [2.7, 2.7, 0]],
                "fractional_coords": [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
                "species": ["Si", "Si"],
                "nelect": 8,
                "kpoints_frac": [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]],
                "energies_eV": [[-5.0, 0.0, 1.2], [-4.0, -0.5, 1.8]],
            }
        ),
        encoding="utf-8",
    )
    es = parse_generic_json(band_json)
    assert isinstance(es, ElectronicStructure)
    assert es.formula == "TestSi"
    assert es.n_occ_bands == 4


def test_vasp_doscar_3col_and_5col(tmp_path: Path):
    poscar = tmp_path / "POSCAR"
    poscar.write_text("Si\n1.0\n0 2.7 2.7\n2.7 0 2.7\n2.7 2.7 0\nSi\n2\nDirect\n0 0 0\n0.25 0.25 0.25\n", encoding="utf-8")
    doscar = tmp_path / "DOSCAR"
    doscar.write_text(
        "2 2 1 0\n10.0 1 1 1 0\n0.0\nCAR\nSi\n 2.0  -1.0   4   0.5   1.0\n"
        "-1.0 1.0 1.0 0.0 0.0\n0.0 0.0 0.0 1.0 1.0\n0.8 0.0 0.0 1.0 1.0\n1.5 2.0 1.0 1.0 1.0\n",
        encoding="utf-8",
    )
    d = parse_doscar(doscar)
    assert d.volume_a3 == pytest.approx(2.0 * (2.7**3), rel=1e-6)
    assert d.fermi_ev == pytest.approx(0.5)
    assert d.dos_total_per_ev_cell[3] == pytest.approx(3.0)
    assert d.vbm_ev is not None and d.cbm_ev is not None


def test_qe_synthetic_dos_and_xml(tmp_path: Path):
    qe_dos = tmp_path / "si_dos.dat"
    qe_dos.write_text("#  E (eV)   dos(E)   Int dos(E) EFermi = 6.123 eV\n5.0  1.5  0.1\n6.1  0.0  8.0\n7.2  0.9  8.5\n", encoding="utf-8")
    d = parse_qe_dos(qe_dos, volume_a3=40.0)
    assert d.fermi_ev == pytest.approx(6.123)
    assert d.dos_total_per_ev_cell[0] == pytest.approx(1.5)

    # Check bt2 round-trip
    es = ElectronicStructure(
        formula="Si2",
        lattice_vectors_a=np.array([[0, 2.7, 2.7], [2.7, 0, 2.7], [2.7, 2.7, 0]], dtype=float),
        fractional_coords=np.array([[0, 0, 0], [0.25, 0.25, 0.25]], dtype=float),
        species=["Si", "Si"],
        volume_a3=abs(np.linalg.det([[0, 2.7, 2.7], [2.7, 0, 2.7], [2.7, 2.7, 0]])),
        nelect=8.0,
        dosweight=2.0,
        is_noncollinear=False,
        n_occ_bands=4,
        kpoints_frac=np.array([[0.0, 0.0, 0.0]]),
        energies_ev=np.array([[-5.0, -1.0, -0.5, 0.0, 1.2, 2.5]]),
        fermi_ev=0.1,
    )
    dummy_bands = InterpolatedBands(
        energies_ev=es.energies_ev.T,
        vv_tensor_si=np.zeros((6, 3, 3, 1)),
        vbm_ev=0.0,
        cbm_ev=1.2,
        n_occ_sub=4,
        volume_m3=es.volume_m3,
        dosweight=2.0,
        fit_max_err_ev=0.0,
        mesh_dims=(1, 1, 1),
        equivalences=[np.array([[0, 0, 0]])],
        coeffs=np.zeros((6, 1), dtype=np.complex128),
    )
    bt2_path = save_bt2(tmp_path / "si.bt2", es, dummy_bands)
    es_loaded, extra = parse_bt2(bt2_path)
    assert es_loaded.formula == "Si2"
    np.testing.assert_allclose(es_loaded.energies_ev, es.energies_ev, atol=1e-10)
    assert extra["metadata"]["formula"] == "Si2"


def test_real_downloaded_wien2k_qe_and_vasp_files(tmp_path: Path):
    """Verify real downloaded DFT outputs from BoltzTraP2 & AMSET open-access archives if present."""
    root = Path(__file__).resolve().parents[1]
    bt2_tar = root / "benchmarks" / "downloads" / "boltztrap2_data.tar.xz"
    amset_zip = root / "benchmarks" / "downloads" / "amset-supporting-data-v1.0.2.zip"

    if amset_zip.is_file():
        with zipfile.ZipFile(amset_zip) as zf:
            es_pbte = parse_vasprun(xml_bytes=zf.read("amset-supporting-data-v1.0.2/vaspruns/PbTe_soc/vasprun.xml.gz"))
            assert es_pbte.is_noncollinear is True
            assert es_pbte.dosweight == 1.0
            assert es_pbte.n_occ_bands == int(round(es_pbte.nelect))

    if bt2_tar.is_file():
        with tarfile.open(bt2_tar, "r:xz") as tf:
            for member_name, target_name in [
                ("data/Si/Si.struct", "Si.struct"),
                ("data/Si/Si.scf", "Si.scf"),
                ("data/Si/Si_kp25.energy", "Si_kp25.energy"),
                ("data/Si/Si_kp25.dos1ev", "Si_kp25.dos1ev"),
                ("data/Si.ESPRESSO/out/silicon.xml", "silicon.xml"),
            ]:
                (tmp_path / target_name).write_bytes(tf.extractfile(member_name).read())

        latt, prim, coords, species, vol_si = parse_wien2k_struct(tmp_path / "Si.struct")
        assert latt == "F"
        assert len(species) == 2
        expected_prim_vol = ((10.30 * BOHR_TO_ANGSTROM) ** 3) / 4.0
        assert vol_si == pytest.approx(expected_prim_vol, rel=1e-5)

        dos_w2k = parse_wien2k_dos(tmp_path / "Si_kp25.dos1ev")
        assert dos_w2k.volume_a3 == pytest.approx(expected_prim_vol, rel=1e-5)
        assert len(dos_w2k.energy_ev) == 1000

        es_w2k = parse_wien2k_energy(tmp_path / "Si_kp25.energy", struct_path=tmp_path / "Si.struct", scf_path=tmp_path / "Si.scf")
        assert es_w2k.fermi_ev == pytest.approx(0.3766817831 * RYDBERG_TO_EV, rel=1e-5)
        assert es_w2k.n_occ_bands == 4

        es_qe = parse_qe_xml(tmp_path / "silicon.xml")
        assert es_qe.formula == "Si2"
        assert es_qe.n_occ_bands == 4
        assert es_qe.energies_ev.shape[1] == 8
