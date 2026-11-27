"""Pure-Python SPKA Fourier-star band interpolator and transport-DOS builder."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
import scipy.linalg
from scipy.ndimage import gaussian_filter1d
import spglib

from unitau.constants import ANGSTROM_TO_M, ELEMENTARY_CHARGE, REDUCED_PLANCK
from unitau.parsers.base import ElectronicStructure


@dataclass(frozen=True)
class TransportGrid:
    """Energy-resolved electronic DOS and group-velocity-squared tensor for Onsager transport."""

    energy_ev: NDArray[np.float64]  # shape (N_E,)
    dos_total_si: NDArray[np.float64]  # shape (N_E,) [states / J / m^3]
    dos_spin_si: NDArray[np.float64]  # shape (N_E,) [states / J / m^3 / spin]
    vv_dos_si: NDArray[np.float64]  # shape (3, 3, N_E) [m^2/s^2 * states / J / m^3]
    vbm_ev: float
    cbm_ev: float
    volume_m3: float
    dosweight: float
    fit_max_err_ev: float
    mesh_dims: tuple[int, int, int]
    formula: str = "Unknown"


@dataclass(frozen=True)
class InterpolatedBands:
    """Dense Fourier-interpolated band energies and outer-product velocity tensors."""

    energies_ev: NDArray[np.float64]  # shape (n_bands_sub, n_k_dense)
    vv_tensor_si: NDArray[np.float64]  # shape (n_bands_sub, 3, 3, n_k_dense) [m^2/s^2]
    vbm_ev: float
    cbm_ev: float
    n_occ_sub: int
    volume_m3: float
    dosweight: float
    fit_max_err_ev: float
    mesh_dims: tuple[int, int, int]
    equivalences: list[NDArray[np.int64]]
    coeffs: NDArray[np.complex128]


def _atomic_numbers_from_species(species: list[str]) -> list[int]:
    """Map distinct element labels deterministically to unique integer species IDs for spglib."""
    uniq = {s: i + 1 for i, s in enumerate(sorted(set(species)))}
    return [uniq[s] for s in species]


def interpolate_band_structure(
    structure: ElectronicStructure,
    *,
    band_gap_ev: float | None = None,
    target_multiplier: int = 8,
    band_window: int = 4,
    symprec: float = 1e-3,
    roughness_c1: float = 0.75,
    roughness_c2: float = 0.75,
) -> InterpolatedBands:
    """Perform Shankland-Koelling-Wood Fourier-star interpolation on a DFT band structure.

    Augments crystal point-group operations with spatial inversion (-R) when time-reversal
    symmetry applies (non-SOC calculations) so star phase sums remain strictly real.
    Applies optional scissor shift so the interpolated CBM - VBM matches ``band_gap_ev``.
    """
    n_occ = structure.n_occ_bands
    total_bands = structure.energies_ev.shape[1]
    b0 = max(0, n_occ - band_window)
    b1 = min(total_bands, n_occ + band_window)
    e_sub = np.asarray(structure.energies_ev[:, b0:b1], dtype=np.float64)
    n_occ_sub = n_occ - b0
    if n_occ_sub <= 0 or n_occ_sub >= e_sub.shape[1]:
        raise ValueError(
            f"Band subset around n_occ={n_occ} does not straddle gap (b0={b0}, b1={b1})."
        )

    types = _atomic_numbers_from_species(structure.species)
    if len(types) > 0:
        sym = spglib.get_symmetry(
            (structure.lattice_vectors_a, structure.fractional_coords, types),
            symprec=symprec,
        )
        rots = np.unique(sym["rotations"], axis=0)
    else:
        rots = np.eye(3, dtype=int)[None, :, :]

    # Time-reversal symmetry implies E(k) = E(-k) in reciprocal space for non-magnetic
    # non-SOC DFT, making non-centrosymmetric crystals effectively centrosymmetric in BZ.
    if not structure.is_noncollinear:
        rots = np.unique(np.concatenate([rots, -rots], axis=0), axis=0)

    vol_a3 = structure.volume_a3
    n_target_pts = len(structure.kpoints_frac) * len(rots) * int(target_multiplier)
    radius = (3.0 / (4.0 * np.pi) * n_target_pts * vol_a3) ** (1.0 / 3.0)

    lattvec = structure.lattice_vectors_a.T
    inv_metric = np.linalg.inv(lattvec.T @ lattvec)
    bounds = [max(1, int(np.ceil(radius * np.sqrt(inv_metric[i, i])))) for i in range(3)]
    g1, g2, g3 = [np.arange(-b, b + 1) for b in bounds]
    grid = np.stack(np.meshgrid(g1, g2, g3, indexing="ij"), axis=-1).reshape(-1, 3)
    norms_a = np.linalg.norm(grid @ structure.lattice_vectors_a, axis=1)
    sphere_pts = grid[norms_a <= radius]
    sphere_pts = sphere_pts[np.argsort(norms_a[norms_a <= radius])]

    stars: list[NDArray[np.int64]] = []
    seen: set[tuple[int, int, int]] = set()
    for pt in sphere_pts:
        t = (int(pt[0]), int(pt[1]), int(pt[2]))
        if t in seen:
            continue
        orbit = np.einsum("rij,j->ri", rots, pt)
        uniq: list[tuple[int, int, int]] = []
        for o in orbit:
            ot = (int(o[0]), int(o[1]), int(o[2]))
            if ot not in seen:
                seen.add(ot)
                uniq.append(ot)
        stars.append(np.array(uniq, dtype=np.int64))

    if len(stars) < 2:
        raise ValueError("Fourier star sphere contains too few stars; increase target_multiplier.")

    nstars = len(stars)
    nk = len(structure.kpoints_frac)
    r_norms = np.array([np.linalg.norm(s[0] @ structure.lattice_vectors_a) for s in stars], dtype=np.float64)
    x2 = (r_norms / max(r_norms[1], 1e-12)) ** 2
    rhoi = 1.0 / ((1.0 - roughness_c1 * x2) ** 2 + roughness_c2 * x2**3)
    rhoi[0] = 0.0

    all_l = np.vstack(stars)
    star_lens = np.array([len(s) for s in stars], dtype=np.int64)
    star_idx = np.repeat(np.arange(nstars), star_lens)

    phase_all = np.exp(2j * np.pi * (structure.kpoints_frac @ all_l.T))
    phase = np.empty((nk, nstars), dtype=np.complex128)
    for k_i in range(nk):
        re_sum = np.bincount(star_idx, weights=phase_all[k_i].real, minlength=nstars)
        im_sum = np.bincount(star_idx, weights=phase_all[k_i].imag, minlength=nstars)
        phase[k_i] = (re_sum + 1j * im_sum) / star_lens

    if nk > 1:
        d_e = e_sub[:-1, :] - e_sub[-1:, :]
        p_red = phase[:-1, 1:] - phase[-1:, 1:]
        gram = (p_red @ (p_red * rhoi[1:]).conj().T).real
        lam = scipy.linalg.lstsq(gram, d_e, cond=1e-12)[0]
        coeffs = np.zeros((e_sub.shape[1], nstars), dtype=np.complex128)
        coeffs[:, 1:] = rhoi[1:] * (lam.T @ p_red)
        coeffs[:, 0] = e_sub[-1, :] - (coeffs[:, 1:] @ phase[-1, 1:])
        max_err = float(np.max(np.abs((coeffs @ phase.T).real.T - e_sub)))
    else:
        coeffs = np.zeros((e_sub.shape[1], nstars), dtype=np.complex128)
        coeffs[:, 0] = e_sub[0, :]
        max_err = 0.0

    dims_arr = 2 * np.max(np.abs(all_l), axis=0) + 1
    dims = (int(dims_arr[0]), int(dims_arr[1]), int(dims_arr[2]))
    n_dense = int(np.prod(dims))
    all_l_cart_a = all_l @ structure.lattice_vectors_a
    ix = all_l[:, 0] % dims[0]
    iy = all_l[:, 1] % dims[1]
    iz = all_l[:, 2] % dims[2]

    vbm_raw = float(e_sub[:, n_occ_sub - 1].max())
    cbm_raw = float(e_sub[:, n_occ_sub].min())
    scissor = (float(band_gap_ev) - (cbm_raw - vbm_raw)) if band_gap_ev is not None else 0.0

    eband = np.empty((coeffs.shape[0], n_dense), dtype=np.float64)
    vvband = np.empty((coeffs.shape[0], 3, 3, n_dense), dtype=np.float64)
    vel_scale = (ELEMENTARY_CHARGE * ANGSTROM_TO_M) / REDUCED_PLANCK

    for ib in range(coeffs.shape[0]):
        c_all = (coeffs[ib] / star_lens)[star_idx]
        grid_c = np.zeros(dims, dtype=np.complex128)
        grid_c[ix, iy, iz] = c_all
        e_k = np.fft.ifftn(grid_c).real * n_dense
        if ib >= n_occ_sub:
            e_k = e_k + scissor
        eband[ib] = e_k.ravel()

        v_comp = np.empty((3, n_dense), dtype=np.float64)
        for alpha in range(3):
            grid_v = np.zeros(dims, dtype=np.complex128)
            grid_v[ix, iy, iz] = 1j * all_l_cart_a[:, alpha] * c_all
            v_comp[alpha] = (np.fft.ifftn(grid_v).real * n_dense).ravel() * vel_scale
        for a in range(3):
            for b in range(a, 3):
                vv = v_comp[a] * v_comp[b]
                vvband[ib, a, b] = vv
                if b != a:
                    vvband[ib, b, a] = vv

    vbm = float(eband[:n_occ_sub].max())
    cbm = float(eband[n_occ_sub:].min())

    return InterpolatedBands(
        energies_ev=eband,
        vv_tensor_si=vvband,
        vbm_ev=vbm,
        cbm_ev=cbm,
        n_occ_sub=n_occ_sub,
        volume_m3=structure.volume_m3,
        dosweight=structure.dosweight,
        fit_max_err_ev=max_err,
        mesh_dims=dims,
        equivalences=stars,
        coeffs=coeffs,
    )


def build_transport_grid(
    bands: InterpolatedBands,
    *,
    n_energy_bins: int = 3000,
    window_ev: float = 2.0,
    dos_smearing_ev: float = 0.006,
    formula: str = "Unknown",
) -> TransportGrid:
    """Histogram interpolated bands onto a uniform energy grid with separate VB/CB broadening.

    Gaussian smoothing of ``D(E)`` is applied separately to valence and conduction bands and
    strictly zeroed inside the band gap ``(vbm_ev, cbm_ev)`` while conserving total integrated
    state counts. This eliminates finite-grid histogram spikes near band edges without closing
    or smearing the band gap.
    """
    e_min = max(float(bands.energies_ev.min()), bands.vbm_ev - window_ev)
    e_max = min(float(bands.energies_ev.max()), bands.cbm_ev + window_ev)
    edges = np.linspace(e_min, e_max, n_energy_bins + 1)
    e_grid = 0.5 * (edges[:-1] + edges[1:])
    de_ev = float(e_grid[1] - e_grid[0])
    de_j = de_ev * ELEMENTARY_CHARGE
    nk_dense = bands.energies_ev.shape[1]

    dos_vb = np.zeros(n_energy_bins, dtype=np.float64)
    dos_cb = np.zeros(n_energy_bins, dtype=np.float64)
    vvdos = np.zeros((3, 3, n_energy_bins), dtype=np.float64)

    for ib in range(bands.energies_ev.shape[0]):
        e_b = bands.energies_ev[ib]
        h, _ = np.histogram(e_b, bins=edges)
        if ib < bands.n_occ_sub:
            dos_vb += h
        else:
            dos_cb += h
        for a in range(3):
            for b in range(a, 3):
                vh, _ = np.histogram(e_b, bins=edges, weights=bands.vv_tensor_si[ib, a, b])
                vvdos[a, b] += vh
                if b != a:
                    vvdos[b, a] += vh

    if dos_smearing_ev > 0.0:
        sig_bins = dos_smearing_ev / de_ev
        dos_vb_s = gaussian_filter1d(dos_vb, sig_bins)
        dos_cb_s = gaussian_filter1d(dos_cb, sig_bins)
        dos_vb_s[e_grid > bands.vbm_ev] = 0.0
        dos_cb_s[e_grid < bands.cbm_ev] = 0.0
        if dos_vb_s.sum() > 0.0:
            dos_vb_s *= dos_vb.sum() / dos_vb_s.sum()
        if dos_cb_s.sum() > 0.0:
            dos_cb_s *= dos_cb.sum() / dos_cb_s.sum()
    else:
        dos_vb_s, dos_cb_s = dos_vb, dos_cb

    norm = bands.dosweight / (nk_dense * bands.volume_m3 * de_j)
    d_tot_si = (dos_vb_s + dos_cb_s) * norm
    d_spin_si = d_tot_si / 2.0 if bands.dosweight >= 1.5 else d_tot_si
    vv_dos_si = vvdos * norm

    return TransportGrid(
        energy_ev=e_grid,
        dos_total_si=d_tot_si,
        dos_spin_si=d_spin_si,
        vv_dos_si=vv_dos_si,
        vbm_ev=bands.vbm_ev,
        cbm_ev=bands.cbm_ev,
        volume_m3=bands.volume_m3,
        dosweight=bands.dosweight,
        fit_max_err_ev=bands.fit_max_err_ev,
        mesh_dims=bands.mesh_dims,
        formula=formula,
    )
