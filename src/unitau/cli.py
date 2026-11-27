"""Command-line interface for unitau with mandatory scientific attribution banner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import numpy as np

from unitau import __author__, __copyright__, __email__, __license__, __version__
from unitau.constants import CRTA_DEFAULT_TAU_S, ELEMENTARY_CHARGE
from unitau.parsers import DosData, ElectronicStructure, auto_parse
from unitau.physics import (
    ScatteringParameters,
    adp_scattering_rate,
    combine_matthiessen_rates,
    imp_scattering_rate,
    inverse_screening_length_sq,
    pop_scattering_rate,
)
from unitau.transport import (
    TransportGrid,
    build_transport_grid,
    has_boltztrap2,
    interpolate_band_structure,
    run_crta_and_unitau_sweep,
)

CITATION_BANNER = f"""================================================================================
  unitau v{__version__} — Unified Energy-Dependent Relaxation Time Engine
  Author   : {__author__} <{__email__}>
  License  : {__license__} ({__copyright__})
  Physics  : Matthiessen(ADP[DFT-DOS] + Frohlich-POP + Brooks-Herring-IMP)
  Citation : If used in publications, please cite {__author__} (CITATION.cff)
================================================================================"""


def print_banner(stream=None, *, quiet: bool = False) -> None:
    """Print the unitau attribution and citation banner."""
    if not quiet:
        print(CITATION_BANNER, file=stream or sys.stdout)


def _load_params_from_args(args: argparse.Namespace) -> tuple[ScatteringParameters, dict]:
    cfg: dict = {}
    if getattr(args, "config", None):
        cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))

    def pick(attr: str, key: str, default=None):
        val = getattr(args, attr, None)
        return val if val is not None else cfg.get(key, default)

    params = ScatteringParameters(
        deformation_potential_ev=float(pick("ed", "deformation_potential_ev")),
        elastic_modulus_gpa=float(pick("ceff", "elastic_modulus_gpa")),
        eps_0=float(pick("eps0", "eps_0")),
        eps_inf=float(pick("eps_inf", "eps_inf")),
        effective_mass_m0=float(pick("meff", "effective_mass_m0", 1.0)),
        freq_lo_thz=pick("wlo_thz", "freq_lo_thz"),
        debye_temperature_k=pick("theta_d", "debye_temperature_k"),
        pop_mode=str(pick("pop_mode", "pop_mode", "mrta")).lower(),  # type: ignore[arg-type]
    )
    return params, cfg


def _cmd_info(args: argparse.Namespace) -> int:
    print(f"Package          : unitau v{__version__}")
    print(f"Author           : {__author__} ({__email__})")
    print(f"License          : {__license__}")
    print(f"CRTA Default tau : {CRTA_DEFAULT_TAU_S:.2e} s")
    print(f"BoltzTraP2 C-ext : {'available' if has_boltztrap2() else 'not installed (using pure-Python SPKA)'}")
    return 0


def _cmd_parse(args: argparse.Namespace) -> int:
    obj = auto_parse(args.input, volume_a3=args.volume)
    if isinstance(obj, ElectronicStructure):
        vbm = float(obj.energies_ev[:, obj.n_occ_bands - 1].max())
        cbm = float(obj.energies_ev[:, obj.n_occ_bands].min())
        print(f"Format           : {obj.source_format}")
        print(f"Formula          : {obj.formula}")
        print(f"Cell Volume      : {obj.volume_a3:.3f} A^3 ({obj.volume_m3:.4e} m^3)")
        print(f"NELECT / occ     : {obj.nelect:.2f} / {obj.n_occ_bands} bands (dosweight={obj.dosweight})")
        print(f"k-points / bands : {len(obj.kpoints_frac)} x {obj.energies_ev.shape[1]}")
        print(f"Raw DFT Gap      : {cbm - vbm:.4f} eV (VBM={vbm:.4f}, CBM={cbm:.4f} eV)")
    else:
        print(f"Format           : {obj.source_format}")
        print(f"Cell Volume      : {obj.volume_a3:.3f} A^3")
        print(f"Energy Grid      : {len(obj.energy_ev)} pts [{obj.energy_ev.min():.3f}, {obj.energy_ev.max():.3f}] eV")
        print(f"Fermi Level      : {obj.fermi_ev:.4f} eV")
        if obj.vbm_ev is not None and obj.cbm_ev is not None:
            print(f"Estimated Gap    : {obj.cbm_ev - obj.vbm_ev:.4f} eV")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    obj = auto_parse(args.input, volume_a3=args.volume)
    params, cfg = _load_params_from_args(args)
    temps = [float(t) for t in (args.temps.split(",") if args.temps else cfg.get("temperatures_k", [300.0, 500.0, 700.0]))]
    conc_cm3 = float(args.conc if args.conc is not None else cfg.get("carrier_conc_cm3", -1e19))
    conc_m3 = conc_cm3 * 1e6

    if isinstance(obj, ElectronicStructure):
        eg = args.band_gap if args.band_gap is not None else cfg.get("band_gap_ev")
        bands = interpolate_band_structure(
            obj,
            band_gap_ev=eg,
            target_multiplier=args.mesh_mult,
            band_window=args.band_window,
        )
        grid: TransportGrid = build_transport_grid(bands, formula=obj.formula)
        kl = args.kappa_l if args.kappa_l is not None else cfg.get("kappa_l_w_mk")
        kl_list = [kl] * len(temps) if (kl is None or np.ndim(kl) == 0) else kl
        crta_res, unitau_res = run_crta_and_unitau_sweep(
            grid,
            temps,
            conc_m3,
            params,
            kappa_l_series=kl_list,
            use_dft_effective_mass=not args.fixed_mass,
        )

        print(f"\nMaterial: {obj.formula} | n = {conc_cm3:.3e} cm^-3 | E_g = {grid.cbm_ev - grid.vbm_ev:.3f} eV")
        print(f"{'T[K]':>6s} | {'CRT_sig':>10s} {'CRT_S':>8s} {'CRT_ZT':>7s} | {'uni_sig':>10s} {'uni_S':>8s} {'<tau>[fs]':>10s} {'uni_ZT':>7s}")
        print("-" * 82)
        rows = []
        for c, u in zip(crta_res, unitau_res):
            cz = f"{c.zt:7.3f}" if c.zt is not None else "    N/A"
            uz = f"{u.zt:7.3f}" if u.zt is not None else "    N/A"
            print(
                f"{u.temperature_k:6.1f} | {c.sigma_s_m:10.1f} {c.seebeck_uv_k:8.1f} {cz} | "
                f"{u.sigma_s_m:10.1f} {u.seebeck_uv_k:8.1f} {u.avg_tau_s * 1e15:10.2f} {uz}"
            )
            rows.append(
                {
                    "T_K": u.temperature_k,
                    "crta": {"sigma_S_m": c.sigma_s_m, "S_uV_K": c.seebeck_uv_k, "kappa_e_W_mK": c.kappa_e_w_mk, "PF_W_mK2": c.power_factor_w_mk2, "ZT": c.zt, "mobility_cm2_Vs": c.mobility_cm2_vs},
                    "unitau": {"sigma_S_m": u.sigma_s_m, "S_uV_K": u.seebeck_uv_k, "kappa_e_W_mK": u.kappa_e_w_mk, "PF_W_mK2": u.power_factor_w_mk2, "ZT": u.zt, "mobility_cm2_Vs": u.mobility_cm2_vs, "avg_tau_s": u.avg_tau_s, "m_cond_dft_m0": u.effective_mass_dft_m0},
                }
            )
        if args.out:
            Path(args.out).write_text(json.dumps({"formula": obj.formula, "carrier_conc_cm3": conc_cm3, "results": rows}, indent=2), encoding="utf-8")
    else:
        assert isinstance(obj, DosData)
        T = temps[0]
        r_adp = adp_scattering_rate(obj.dos_spin_si, T, params.deformation_potential_ev, params.elastic_modulus_gpa)
        eps_j = np.abs(obj.energy_ev - obj.fermi_ev) * ELEMENTARY_CHARGE
        r_pop = pop_scattering_rate(
            eps_j, T, params.eps_0, params.eps_inf, params.effective_mass_m0,
            freq_lo_thz=params.freq_lo_thz, debye_temperature_k=params.debye_temperature_k, mode=params.pop_mode
        )
        beta2 = inverse_screening_length_sq(T, params.eps_0, carrier_conc_m3=abs(conc_m3))
        r_imp = imp_scattering_rate(eps_j, beta2, params.eps_0, params.effective_mass_m0, abs(conc_m3))
        r_tot, tau_tot = combine_matthiessen_rates(r_adp, r_pop, r_imp)
        near_f = int(np.argmin(np.abs(obj.energy_ev - obj.fermi_ev)))
        print(f"DOS-only scattering evaluated at T={T:.1f} K: tau_total(E_F) = {tau_tot[near_f]:.3e} s")
        if args.out:
            Path(args.out).write_text(
                json.dumps(
                    {
                        "temperature_k": T,
                        "energy_eV": obj.energy_ev.tolist(),
                        "tau_total_s": tau_tot.tolist(),
                        "rate_adp_s_inv": r_adp.tolist(),
                        "rate_pop_s_inv": r_pop.tolist(),
                        "rate_imp_s_inv": r_imp.tolist(),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
    return 0


def _cmd_scatter(args: argparse.Namespace) -> int:
    eps_ev = np.linspace(0.001, args.emax, args.npts)
    eps_j = eps_ev * ELEMENTARY_CHARGE
    beta2 = inverse_screening_length_sq(args.temp, args.eps0, carrier_conc_m3=abs(args.conc) * 1e6)
    r_pop = pop_scattering_rate(
        eps_j, args.temp, args.eps0, args.eps_inf, args.meff,
        freq_lo_thz=args.wlo_thz, debye_temperature_k=args.theta_d, mode=args.pop_mode
    )
    r_imp = imp_scattering_rate(eps_j, beta2, args.eps0, args.meff, abs(args.conc) * 1e6)
    print(f"T={args.temp:.1f} K | beta^2={beta2:.3e} m^-2 | E_kin in [0.001, {args.emax:.2f}] eV")
    print(f"{'E_kin[eV]':>10s} | {'rate_POP[1/s]':>14s} | {'rate_IMP[1/s]':>14s}")
    for i in range(0, len(eps_ev), max(1, len(eps_ev) // 8)):
        print(f"{eps_ev[i]:10.4f} | {r_pop[i]:14.4e} | {r_imp[i]:14.4e}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="unitau",
        description="Unified Energy-Dependent Relaxation Time Engine for Thermoelectric Transport",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress the citation banner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show version, attribution, and environment info")
    p_info.set_defaults(func=_cmd_info)

    p_parse = sub.add_parser("parse", help="Inspect a DFT band structure or DOS file")
    p_parse.add_argument("input", help="Path to DFT file (vasprun.xml[.gz], DOSCAR, .dos1ev, .energy, .bt2, QE xml/dos, CSV, JSON)")
    p_parse.add_argument("--volume", type=float, default=None, help="Cell volume in A^3 (if omitted in DOS-only file)")
    p_parse.set_defaults(func=_cmd_parse)

    p_run = sub.add_parser("run", help="Run CRTA and unitau scattering + Onsager transport")
    p_run.add_argument("input", help="Path to DFT input file")
    p_run.add_argument("--config", help="Optional JSON parameter config file")
    p_run.add_argument("--ed", type=float, help="Deformation potential E_d [eV]")
    p_run.add_argument("--ceff", type=float, help="Effective elastic modulus C_eff [GPa]")
    p_run.add_argument("--eps0", type=float, help="Static relative permittivity")
    p_run.add_argument("--eps-inf", dest="eps_inf", type=float, help="High-frequency relative permittivity")
    p_run.add_argument("--meff", type=float, help="Effective mass in m_0")
    p_run.add_argument("--wlo-thz", dest="wlo_thz", type=float, help="LO phonon frequency [THz]")
    p_run.add_argument("--theta-d", dest="theta_d", type=float, help="Debye temperature fallback [K]")
    p_run.add_argument("--conc", type=float, help="Signed carrier concentration [cm^-3] (negative=n-type, positive=p-type)")
    p_run.add_argument("--temps", help="Comma-separated temperatures [K], e.g. 300,500,700")
    p_run.add_argument("--band-gap", dest="band_gap", type=float, help="Target scissor-corrected band gap [eV]")
    p_run.add_argument("--kappa-l", dest="kappa_l", type=float, help="Lattice thermal conductivity [W/(m*K)]")
    p_run.add_argument("--pop-mode", dest="pop_mode", choices=["mrta", "serta"], default=None)
    p_run.add_argument("--mesh-mult", dest="mesh_mult", type=int, default=8)
    p_run.add_argument("--band-window", dest="band_window", type=int, default=4)
    p_run.add_argument("--fixed-mass", dest="fixed_mass", action="store_true", help="Use input --meff instead of DFT m*_cond")
    p_run.add_argument("--volume", type=float, default=None)
    p_run.add_argument("--out", help="Output JSON path")
    p_run.set_defaults(func=_cmd_run)

    p_scat = sub.add_parser("scatter", help="Quick analytical POP + IMP scattering rate diagnostic")
    p_scat.add_argument("--temp", type=float, default=300.0)
    p_scat.add_argument("--eps0", type=float, required=True)
    p_scat.add_argument("--eps-inf", dest="eps_inf", type=float, required=True)
    p_scat.add_argument("--meff", type=float, default=0.25)
    p_scat.add_argument("--wlo-thz", dest="wlo_thz", type=float, default=None)
    p_scat.add_argument("--theta-d", dest="theta_d", type=float, default=300.0)
    p_scat.add_argument("--conc", type=float, default=1e18)
    p_scat.add_argument("--emax", type=float, default=0.3)
    p_scat.add_argument("--npts", type=int, default=50)
    p_scat.add_argument("--pop-mode", dest="pop_mode", choices=["mrta", "serta"], default="mrta")
    p_scat.set_defaults(func=_cmd_scatter)
    return parser


def _normalize_negative_scientific(argv: Sequence[str]) -> list[str]:
    """Bind negative scientific-notation values (e.g. ``--conc -1e19`` -> ``--conc=-1e19``) so argparse does not mistake them for flags."""
    import re

    sci_neg = re.compile(r"^-(?:\d+\.?\d*|\.\d+)[eE][+-]?\d+$")
    tokens = list(argv)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--conc" and i + 1 < len(tokens) and sci_neg.match(tokens[i + 1]):
            out.append(f"--conc={tokens[i + 1]}")
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    raw_argv = sys.argv[1:] if argv is None else argv
    parser = build_parser()
    args = parser.parse_args(_normalize_negative_scientific(raw_argv))
    print_banner(quiet=args.quiet)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
