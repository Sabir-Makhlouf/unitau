"""Unit and real-DFT integration tests for SPKA band interpolation and Onsager transport."""

from __future__ import annotations

from pathlib import Path
import zipfile

import numpy as np
import pytest

from unitau.constants import BOLTZMANN_CONSTANT, ELEMENTARY_CHARGE
from unitau.parsers import ElectronicStructure, parse_vasprun
from unitau.physics import ScatteringParameters, spherical_deformation_potential
from unitau.transport import (
    build_transport_grid,
    integrate_onsager,
    interpolate_band_structure,
    run_crta,
    run_unitau,
)
from unitau.transport.interpolator import TransportGrid


def _make_cosine_band_structure(nk: int = 8) -> ElectronicStructure:
    """Create a synthetic cubic tight-binding semiconductor with exact Fourier bands."""
    a = 5.4  # Angstrom
    basis = np.diag([a, a, a])
    grid_1d = np.linspace(0.0, 1.0, nk, endpoint=False)
    kx, ky, kz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    kpts = np.stack([kx, ky, kz], axis=-1).reshape(-1, 3)

    # Valence band peaking at Gamma (-3 + sum cos(2*pi*ki)), conduction band minimum at Gamma (+1.5 + ...)
    c_sum = np.cos(2.0 * np.pi * kpts[:, 0]) + np.cos(2.0 * np.pi * kpts[:, 1]) + np.cos(2.0 * np.pi * kpts[:, 2])
    ev = -3.0 + c_sum  # VBM = 0.0 eV
    ec = 4.2 - c_sum   # CBM = 1.2 eV
    eigs = np.column_stack([ev, ec])
    return ElectronicStructure(
        formula="TestSC",
        lattice_vectors_a=basis,
        fractional_coords=np.array([[0.0, 0.0, 0.0]]),
        species=["Si"],
        volume_a3=a**3,
        nelect=2.0,
        dosweight=2.0,
        is_noncollinear=False,
        n_occ_bands=1,
        kpoints_frac=kpts,
        energies_ev=eigs,
    )


def test_interpolator_and_onsager_physical_signs_and_wiedemann_franz():
    es = _make_cosine_band_structure(nk=10)
    bands = interpolate_band_structure(es, band_gap_ev=1.5, target_multiplier=4, band_window=1)
    assert bands.fit_max_err_ev < 1e-10
    assert (bands.cbm_ev - bands.vbm_ev) == pytest.approx(1.5, rel=1e-4)

    grid = build_transport_grid(bands, n_energy_bins=2500, dos_smearing_ev=0.008)
    assert grid.cbm_ev - grid.vbm_ev == pytest.approx(1.5, rel=1e-4)

    # Sign consistency: n-type -> S < 0; p-type -> S > 0
    res_n = run_crta(grid, 300.0, -1e24)
    res_p = run_crta(grid, 300.0, +1e24)
    assert res_n.seebeck_uv_k < 0.0
    assert res_p.seebeck_uv_k > 0.0
    assert res_n.sigma_s_m > 0.0
    assert res_n.kappa_e_w_mk > 0.0

    # Degenerate Sommerfeld Lorenz number check: L -> (pi^2 / 3) * (k_B / e)^2 at low T, high n
    l_sommerfeld = (np.pi**2 / 3.0) * (BOLTZMANN_CONSTANT / ELEMENTARY_CHARGE) ** 2
    res_deg = run_crta(grid, 100.0, -5e26)
    l_num = res_deg.kappa_e_w_mk / (res_deg.sigma_s_m * 100.0)
    assert l_num == pytest.approx(l_sommerfeld, rel=0.08)


def test_real_silicon_crta_vs_unitau_mobility():
    amset_zip = Path(__file__).resolve().parents[1] / "benchmarks" / "downloads" / "amset-supporting-data-v1.0.2.zip"
    if not amset_zip.is_file():
        pytest.skip("AMSET archive not present in benchmarks/downloads/")

    with zipfile.ZipFile(amset_zip) as zf:
        es = parse_vasprun(xml_bytes=zf.read("amset-supporting-data-v1.0.2/vaspruns/Si/vasprun.xml.gz"))
    bands = interpolate_band_structure(es, band_gap_ev=1.14, target_multiplier=6, band_window=4)
    assert bands.fit_max_err_ev < 1e-8
    grid = build_transport_grid(bands)

    crta = run_crta(grid, 300.0, -1.99e20)
    params = ScatteringParameters(
        deformation_potential_ev=spherical_deformation_potential(8.1, 0.5, 0.5),
        elastic_modulus_gpa=167.6,
        eps_0=13.0,
        eps_inf=13.0,
        effective_mass_m0=crta.effective_mass_dft_m0,
        debye_temperature_k=632.5,
    )
    uni = run_unitau(grid, 300.0, -1.99e20, params)
    assert uni.breakdown is not None
    assert np.all(uni.breakdown.rate_pop_s_inv == 0.0)  # Silicon is non-polar
    assert crta.mobility_cm2_vs < 100.0  # CRTA underestimates dilute Si by ~20x
    assert 1100.0 < uni.mobility_cm2_vs < 2000.0  # Experimental n-Si is ~1416 cm^2/Vs
