# `unitau`: Unified Energy-Dependent Relaxation Time Engine for Thermoelectric Transport

**Author:** Dr. Sabir Makhlouf (`sabir.makhlouf@gmail.com`)  
**License:** MIT License (Copyright © 2026 Dr. Sabir Makhlouf)

`unitau` replaces the ubiquitous Constant Relaxation Time Approximation ($\tau = 10^{-14}\,\text{s}$) in first-principles thermoelectric transport workflows with a rigorously SI-unit-verified, energy-, temperature-, and carrier-concentration-dependent scattering engine built directly on DFT electronic densities of states and Fourier-interpolated band velocities.

---

## Key Physics & Formulation

`unitau` combines three dominant carrier-scattering channels via **Matthiessen's rule**:

$$\frac{1}{\tau_{\text{total}}(E, T, n)} = \frac{1}{\tau_{\text{ADP}}(E, T)} + \frac{1}{\tau_{\text{POP}}(E, T)} + \frac{1}{\tau_{\text{IMP}}(E, T, n)}$$

1. **DOS-Weighted Acoustic Deformation Potential (ADP):**
   $$\frac{1}{\tau_{\text{ADP}}(E, T)} = \frac{2\pi k_B T E_d^2}{\hbar C_{\text{eff}}} D_{\text{spin}}(E)$$
   Uses the actual first-principles DFT spin-resolved density of states $D_{\text{spin}}(E)$ ($\text{states}\cdot\text{J}^{-1}\cdot\text{m}^{-3}$), naturally capturing multi-valley degeneracies, band convergence, and non-parabolicity without single-parabolic-band (SPB) approximations.

2. **Polar Optical Phonon (Fröhlich POP):**
   Computes absorption and emission scattering weighted by Bose–Einstein phonon occupancies $N_{\text{LO}}$ and Fermi–Dirac final-state occupancies in either **MRTA** (exact closed-form momentum-transfer angular integral) or **SERTA**, using $\varepsilon_0$, $\varepsilon_\infty$, $m_{\text{eff}}$, and $\omega_{\text{LO}}$ (with automatic Debye fallback $\hbar\omega_{\text{LO}} \approx k_B \Theta_D$ when phonon dispersion is unavailable). Rigorously vanishes when $\varepsilon_0 = \varepsilon_\infty$.

3. **Ionized Impurity Scattering (Brooks–Herring IMP):**
   Computes screened Coulomb scattering with generalized inverse screening length $\beta^2(T, \mu) = \frac{e^2}{\varepsilon_{\text{vac}} \varepsilon_0 k_B T} \int D_{\text{total}}(E) f_0(1 - f_0)\,dE$, seamlessly bridging non-degenerate Debye–Hückel and degenerate Thomas–Fermi screening.

4. **Onsager Transport Integration & BoltzTraP2 Compatibility:**
   Injects $\Sigma(E) = v^2(E) D(E) \tau(E, T, n)$ into the exact Onsager integrals $\mathcal{K}_0, \mathcal{K}_1, \mathcal{K}_2$ to compute $\sigma(T)$, $S(T)$, $\kappa_e(T)$, $\text{PF}(T) = S^2\sigma$, and $ZT(T) = \frac{S^2\sigma T}{\kappa_e + \kappa_L}$ under both CRTA ($\tau_0 = 10^{-14}\,\text{s}$) and `unitau`. Includes a pure-Python SPKA Fourier-star interpolator, `.bt2` reader/writer, and an optional bridge to Cython `BoltzTraP2` when installed.

---

## Supported DFT Parsers (`unitau.parsers`)

| Code / Format | File Types | Output Object |
| :--- | :--- | :--- |
| **VASP** | `vasprun.xml`, `vasprun.xml.gz`, `DOSCAR` | `ElectronicStructure`, `DosData` |
| **WIEN2k** | `.energy`/`.energyso` + `.struct` + `.scf`, `.dos1ev`, `.bt2` | `ElectronicStructure`, `DosData` |
| **Quantum ESPRESSO** | QEXSD `.xml`, `dos.x` (`dos.dat`) | `ElectronicStructure`, `DosData` |
| **Generic** | `.csv`, `.json` | `ElectronicStructure`, `DosData` |

---

## Installation

```bash
pip install -e .
# With pytest & spreadsheet benchmark tools:
pip install -e ".[dev]"
```

---

## Quick Start

### CLI Usage
```bash
unitau info
unitau parse path/to/vasprun.xml.gz
unitau run path/to/vasprun.xml.gz --ed 3.2 --ceff 78.4 --eps0 380 --eps-inf 26.2 --wlo-thz 3.2 --conc -1.69e19 --temps 325,525,725 --kappa-l 1.5 --band-gap 0.31
unitau scatter --temp 300 --eps0 380 --eps-inf 26.2 --wlo-thz 3.2 --conc 1e18
```

### Reproducing the 8-Material Manuscript Validation
```bash
pytest
python benchmarks/run_paper_benchmark.py
```
Outputs manuscript-ready tables (`paper_results/tables/`), 300-DPI figures (`paper_results/figures/`), provenance records (`benchmarks/PROVENANCE.md`), and the structured statistical validation report (`paper_results/PAPER_VALIDATION_REPORT.md`).

---

## Citation

If you use `unitau` in published work, please cite the software metadata in [`CITATION.cff`](CITATION.cff):

```bibtex
@software{makhlouf_unitau_2026,
  author       = {Makhlouf, Sabir},
  title        = {unitau: Unified Energy-Dependent Relaxation Time Engine for Thermoelectric Transport},
  year         = {2026},
  version      = {0.1.0},
  license      = {MIT}
}
```
