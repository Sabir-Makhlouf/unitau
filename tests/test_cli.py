"""Tests for unitau CLI attribution banner and subcommands."""

from __future__ import annotations

import json
from pathlib import Path

from unitau.cli import main


def test_cli_info_prints_author_banner(capsys):
    rc = main(["info"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Dr. Sabir Makhlouf" in out
    assert "sabir.makhlouf@gmail.com" in out
    assert "MIT" in out


def test_cli_scatter_and_parse_and_run(tmp_path: Path, capsys):
    dos_json = tmp_path / "sample_dos.json"
    dos_json.write_text(
        json.dumps(
            {
                "energy_eV": [-0.5, -0.1, 0.0, 0.1, 0.5],
                "dos_per_eV": [2.0, 1.0, 0.0, 1.2, 2.4],
                "volume_A3": 42.0,
                "fermi_eV": 0.0,
            }
        ),
        encoding="utf-8",
    )
    out_json = tmp_path / "dos_out.json"
    assert main(["parse", str(dos_json)]) == 0
    assert (
        main(
            [
                "run",
                str(dos_json),
                "--ed",
                "4.0",
                "--ceff",
                "150.0",
                "--eps0",
                "20.0",
                "--eps-inf",
                "10.0",
                "--meff",
                "0.3",
                "--theta-d",
                "300.0",
                "--temps",
                "300",
                "--conc",
                "-1e19",
                "--out",
                str(out_json),
            ]
        )
        == 0
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "tau_total_s" in data
    assert main(["--quiet", "scatter", "--eps0", "30", "--eps-inf", "10", "--conc", "1e18"]) == 0
    _ = capsys.readouterr()
