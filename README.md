# unitau: Unified Energy-Dependent Relaxation Time Engine for Thermoelectric Transport

[![PyPI version](https://img.shields.io/pypi/v/unitau.svg)](https://pypi.org/project/unitau/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24605257.svg)](https://doi.org/10.5281/zenodo.24605257)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

**`unitau`** is an open-source, strictly SI-unit-verified, code-agnostic Python engine that overcomes the **Constant Relaxation Time Approximation (CRTA)** limitation in first-principles thermoelectric transport (e.g., BoltzTraP2). It computes energy-, temperature-, and carrier-concentration-dependent relaxation times $\tau(E, T, n)$ directly from standard DFT outputs (**WIEN2k**, **VASP**, **Quantum ESPRESSO**, or generic DOS tables) and integrates them into semi-classical Onsager transport integrals.

---

## Key Features

* **Code-Agnostic Multi-DFT Parsers:** Native support for **VASP** (`vasprun.xml`, `DOSCAR`), **WIEN2k** (`.dos1ev`, `.energy`, `.bt2`), **Quantum ESPRESSO** (`dos.dat`, `pw.x` XML), and generic CSV/JSON density-of-states inputs.
* **Three First-Principles Scattering Channels (Matthiessen's Rule):**

$$\frac{1}{\tau_{\text{total}}(E, T, n)} = \frac{1}{\tau_{\text{ADP}}(E, T)} + \frac{1}{\tau_{\text{POP}}(E, T)} + \frac{1}{\tau_{\text{IMP}}(E, T, n)}$$

  1. **DOS-Weighted Acoustic Deformation Potential (ADP):** Uses the full DFT electronic density of states $D_{\text{spin}}(E)$ to capture multi-valley and non-parabolic band structures without single-parabolic-band assumptions.
  2. **Analytical Fröhlich Polar Optical Phonon (POP):** Includes absorption/emission channels, Bose-Einstein occupancy, Pauli blocking, and an Anderson-Debye fallback ($\hbar\omega_{\text{LO}} \approx k_B\Theta_D$). Vanishes identically when $\varepsilon_0 = \varepsilon_\infty$.
  3. **Generalized DFT-DOS Brooks-Herring Ionized Impurity (IMP):** Smoothly bridges Debye-Hückel and Thomas-Fermi screening limits directly from DFT $D_{\text{total}}(E)$.
* **Strict Physical Verification:** Automated `pytest` suite enforcing SI dimensional consistency, asymptotic limits ($\tau_{\text{ADP}} \propto T^{-1}$, $\tau_{\text{POP}}^{-1} \equiv 0$ for non-polar crystals), and Matthiessen bounds.

---

## Installation

Install the latest release directly from PyPI:

```bash
pip install unitau
```

Or install from source for development and running the benchmark suite:

```bash
git clone https://github.com/Sabir-Makhlouf/unitau.git
cd unitau
pip install -e ".[dev]"
pytest
```

---

## Benchmark Performance (300-900 K)

Evaluated uniformly without per-material tuning (`SERTA` kernel) across **8 canonical thermoelectric compounds** (`n-Si`, `n-3C-SiC`, `p-NbFeSb`, `n-PbTe`, `n-Bi2Te3`, `p-SnSe`, `n-SnO2`, and `p-BiCuSeO`) against curated experimental data:

| Benchmark Metric | CRTA ($\tau_0 = 10\text{ fs}$) | `unitau` (ADP+POP+IMP) | Improvement |
| :--- | :---: | :---: | :---: |
| **$\langle\tau\rangle(300\,\text{K})$ MAPE (%)** | 73.3% | **46.6%** | **$-36.4\%$** |
| **$\log_{10}\langle\tau\rangle(300\,\text{K})$ $R^2$** | $-1.194$ | **0.740** | Captures 5-230 fs span |
| **$S(T)$ MAE ($\mu\text{V/K}$) / $R^2$** | 39.4 / 0.9843 | **27.9 / 0.9924** | **$-29.4\%$ MAE** |
| **$\log_{10}\sigma(T)$ RMSE** | 0.484 | **0.395** | Physical $T^{-\alpha}$ decay |
| **$ZT(T)$ MAE (300-900 K)** | 0.412 | **0.191** | **$-53.7\%$** |
| **$ZT(T)$ RMSE / $R^2$** | 0.685 / $-4.921$ | **0.238 / 0.282** | **$-65.2\%$ RMSE** |

Full benchmark tables, 300-DPI figures, sensitivity analysis ($\pm 10\%$ in $E_d$ and $\Theta_D$), and provenance logs are available in `paper_results/` and `benchmarks/PROVENANCE.md`.

---

## Quick Start

```bash
# Run a transport calculation from a YAML configuration file
unitau run config.yaml

# Reproduce the 8-material paper benchmark and figures
python benchmarks/run_paper_benchmark.py
```

---

## Citation

If you use **`unitau`** in your research, please cite the software release:

```bibtex
@software{makhlouf_2026_unitau,
  author       = {Makhlouf, Sabir},
  title        = {{unitau: Unified Energy-Dependent Relaxation Time Engine for Thermoelectric Transport}},
  month        = nov,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.24605257},
  url          = {https://doi.org/10.5281/zenodo.24605257}
}
```

*Concept DOI (always resolves to the latest version):* [`10.5281/zenodo.24605256`](https://doi.org/10.5281/zenodo.24605256)

---

## Author & License

* **Author:** Dr. Sabir Makhlouf — LMSSEF Laboratory, Department of Material Sciences, University of Larbi Ben M'hidi, Oum El Bouaghi, 04000, Algeria.
* **Contact:** `sabir.makhlouf@gmail.com`
* **License:** MIT License (Copyright 2026 Dr. Sabir Makhlouf). See [LICENSE](LICENSE) for details.
