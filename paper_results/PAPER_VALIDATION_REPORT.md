# `unitau` Scientific Validation Report

**Author:** Dr. Sabir Makhlouf (`sabir.makhlouf@gmail.com`)  
**License:** MIT (Copyright © 2026 Dr. Sabir Makhlouf)  
**Global Transport Kernel:** `SERTA` (uniformly applied across all 8 compounds without per-material tuning)

---

## 1. Core Physical Equations Implemented (Strict SI Units)

The total energy-, temperature-, and carrier-concentration-dependent scattering rate combines three first-principles channels via Matthiessen's rule:

$$\frac{1}{\tau_{\text{total}}(E, T, n)} = \frac{1}{\tau_{\text{ADP}}(E, T)} + \frac{1}{\tau_{\text{POP}}(E, T)} + \frac{1}{\tau_{\text{IMP}}(E, T, n)}$$

1. **DOS-Weighted Acoustic Deformation Potential (ADP):**  
   $\tau_{\text{ADP}}^{-1}(E,T) = \frac{2\pi k_B T E_d^2}{\hbar C_{\text{eff}}} D_{\text{spin}}(E)$, evaluating polycrystalline Voigt $C_{\text{eff}}$ directly from the DFT elastic stiffness tensor $C_{ij}$ and spherical deformation potential $E_d = \sqrt{\langle (\hat{n}^T \mathbf{D} \hat{n})^2 \rangle_{S^2}}$.
2. **Polar Optical Phonon (Fröhlich POP):**  
   Analytical LO absorption and emission integrals including Bose–Einstein occupancy $N_{\text{LO}}(T)$ and Pauli final-state factors, falling back to $\hbar\omega_{\text{LO}} = k_B\Theta_D$ when optical dispersion is absent and vanishing identically when $\varepsilon_0 = \varepsilon_\infty$.
3. **Ionized Impurity Scattering (Brooks–Herring IMP):**  
   Uses generalized DFT-DOS screening $\beta^2(T, \mu) = \frac{e^2}{\varepsilon_{\text{vac}}\varepsilon_0 k_B T} \int D_{\text{total}}(E) f_0(1-f_0)\,dE$, smoothly bridging Debye–Hückel and Thomas–Fermi limits.
4. **Onsager Transport Integration:**  
   Injects $\Sigma(E) = v^2(E) D(E) \tau(E, T, n)$ into charge-free Onsager moments $\mathcal{K}_0, \mathcal{K}_1, \mathcal{K}_2$ to compute $\sigma(T), S(T), \kappa_e(T), \text{PF}(T), ZT(T)$ using real experimental $\kappa_L(T)$.

---

## 2. Dataset Provenance & Reproducibility

- **Electronic Structures & First-Principles Parameters:** `vasprun.xml.gz`, elastic stiffness tensors $C_{ij}$, dielectric constants $(\varepsilon_\infty, \varepsilon_0)$, deformation potentials, and $\nu_{\text{LO}}$ from Ganose et al., *Nat. Commun.* **12**, 2222 (2021) (`DOI: 10.1038/s41467-021-22440-5`; Zenodo `10.5281/zenodo.4574805`).
- **Experimental Thermoelectric Curves (300–900 K):** Curated peer-reviewed Starrydata / ESTM-MRL curves (`DOI: 10.5281/zenodo.24442671`), mapped to exact source DOIs in [`benchmarks/PROVENANCE.md`](../benchmarks/PROVENANCE.md).
- **Debye Temperatures:** Computed first-principles via Anderson's VRH acoustic method directly from Table S4 $C_{ij}$ + VASP cell density $\rho$, cross-checked against calorimetric literature DOIs.

---

## 3. Quantitative Error Reduction Over Constant Relaxation Time (CRTA)

| Benchmark Metric | CRTA ($\tau_0 = 10\text{ fs}$) | `unitau` (ADP+POP+IMP) | Improvement |
| :--- | :---: | :---: | :---: |
| **$\langle\tau\rangle(300\,\text{K})$ MAPE (%)** | 73.3% | **46.6%** | **$-36.4\%$** |
| **$\log_{10}\langle\tau\rangle(300\,\text{K})$ $R^2$** | -1.194 | **0.740** | Captures 5–230 fs span |
| **$S(T)$ MAE ($\mu$V/K) / $R^2$** | 39.4 / 0.9843 | **27.9 / 0.9924** | **$-29.4\%$ MAE** |
| **$\log_{10}\sigma(T)$ RMSE** | 0.484 | **0.395** | Physical $T^{-\alpha}$ decay |
| **$ZT(T)$ MAE (300–900 K)** | 0.412 | **0.191** | **$-53.7\%$** |
| **$ZT(T)$ RMSE / $R^2$** | 0.685 / -4.921 | **0.238 / 0.282** | **$-65.2\%$ RMSE** |

### Per-Material Benchmark Summary

| Material | Regime | $\tau_{\text{exp}}^{300\text{K}}$ (fs) | $\langle\tau\rangle_{\text{unitau}}^{300\text{K}}$ (fs) | Peak $ZT_{\text{exp}}$ | Peak $ZT_{\text{CRTA}}$ | Peak $ZT_{\text{unitau}}$ | Error $\Delta$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `n-Si` | Non-polar covalent | 229.72 | 278.00 +/- 56.54 | 0.167 | 0.311 | 0.433 +/- 0.054 | -153.5% |
| `n-3C-SiC` | Weakly polar covalent | 122.57 | 328.13 +/- 87.32 | -- | -- | -- | +67.1% |
| `p-NbFeSb` | Polar half-Heusler | 16.04 | 22.07 +/- 1.60 | 0.707 | 1.107 | 0.883 +/- 0.019 | +47.1% |
| `n-PbTe` | Polar narrow-gap chalcogenide (SOC) | 75.09 | 27.38 +/- 1.02 | 0.957 | 0.557 | 0.783 +/- 0.005 | +50.1% |
| `n-Bi2Te3` | Polar layered chalcogenide | 52.40 | 45.79 +/- 1.39 | 0.792 | 0.211 | 0.410 +/- 0.007 | +30.7% |
| `p-SnSe` | Anisotropic layered chalcogenide | 17.79 | 7.53 +/- 1.00 | 0.168 | 0.265 | 0.057 +/- 0.009 | -91.9% |
| `n-SnO2` | Polar rutile wide-gap oxide | 19.04 | 17.97 +/- 1.99 | -- | -- | -- | +23.4% |
| `p-BiCuSeO` | Polar layered oxyselenide | 4.95 | 5.28 +/- 0.29 | 0.762 | 2.801 | 1.094 +/- 0.027 | +75.1% |

---

## 4. Sensitivity Analysis ($\pm 10\%$ Variation in $E_d$ and $\Theta_D / \omega_{\text{LO}}$)

| Material | Regime | $\langle\tau\rangle$ Sens. to $\Delta E_d$ | $\langle\tau\rangle$ Sens. to $\Delta \Theta_D$ | Mean $ZT$ Uncertainty |
| :--- | :--- | :---: | :---: | :---: |
| `n-Si` | Non-polar covalent | 20.3% | 0.0% | $\pm$11.7% |
| `n-3C-SiC` | Weakly polar covalent | 3.7% | 26.3% | $\pm$26.6% |
| `p-NbFeSb` | Polar half-Heusler | 0.6% | 7.2% | $\pm$1.6% |
| `n-PbTe` | Polar narrow-gap chalcogenide (SOC) | 2.3% | 2.9% | $\pm$1.9% |
| `n-Bi2Te3` | Polar layered chalcogenide | 0.9% | 2.9% | $\pm$1.9% |
| `p-SnSe` | Anisotropic layered chalcogenide | 12.9% | 3.1% | $\pm$15.3% |
| `n-SnO2` | Polar rutile wide-gap oxide | 0.8% | 11.1% | $\pm$1.9% |
| `p-BiCuSeO` | Polar layered oxyselenide | 2.4% | 4.9% | $\pm$2.9% |

- In non-polar covalent semiconductors (`n-Si`, $\varepsilon_0 = \varepsilon_\infty$), uncertainty is strictly controlled by $E_d$ ($1/\tau_{\text{ADP}} \propto E_d^2 \implies \sim 20\%$ spread for $\Delta E_d = \pm 10\%$), with zero sensitivity to $\Theta_D$.
- In strongly polar oxides and oxyselenides (`n-SnO2`, `p-BiCuSeO`, `p-NbFeSb`), $\pm 10\%$ variations in $\omega_{\text{LO}}$ / $\Theta_D$ dominate through Bose–Einstein optical phonon occupancy $N_{\text{LO}}(T)$ while maintaining clear separation from CRTA failure modes.

---

## 5. Physical Limitations & Boundaries of Validity

1. **Microstructural & Grain-Boundary Scattering (`n-Si` `Si0.996P0.004`, polycrystalline ceramics):** `unitau` models intrinsic bulk lattice + ionized-impurity scattering. Fine-grained ball-milled Si (`10.1002/aelm.201600171`) exhibits strong grain-boundary carrier filtering (~3–5× lower $\sigma(T)$ than crystalline phonon-limited Si), causing overpredicted $ZT$ despite accurate Seebeck coefficients driven by intrinsic band-edge energy filtering.
2. **Omission of Piezoelectric Scattering (`n-3C-SiC`):** Non-centrosymmetric zincblende `3C-SiC` has significant piezoelectric acoustic coupling (`AMSET` $\mu_{\text{PIE}} = 3283\text{ cm}^2/\text{Vs}$). Including ADP+POP+IMP yields $\mu_{\text{unitau}} = 2044\text{ cm}^2/\text{Vs}$, closely tracking AMSET's `(ADP+POP+IMP)` combination ($2460\text{ cm}^2/\text{Vs}$) rather than total experimental $761\text{ cm}^2/\text{Vs}$.
3. **Multi-Valley Global DOS vs. Wavefunction Overlap (`p-SnSe`):** Using total Brillouin-zone $D_{\text{spin}}(E)$ implicitly assumes momentum-independent deformation coupling across degenerate pockets, which overestimates intervalley ADP in 8-atom orthorhombic $Pnma$ SnSe relative to overlap-weighted DFPT/AMSET matrix elements; above ~575 K, bipolar intrinsic excitation and the $Pnma \to Cmcm$ structural transition also alter $p(T)$ beyond fixed-carrier modeling.
4. **Small-Polaron & Strong-Correlation Regimes:** Materials governed by thermally activated polaronic hopping ($\mu \lesssim 1\text{ cm}^2/\text{Vs}$, $d\sigma/dT > 0$ at constant $n$) or strong Mott/Hubbard correlations lie outside semi-classical Boltzmann band-transport validity.
