# Exact Spectral and Variational Bounds for Kerr Black-Hole Magnetospheres, Blandford--Znajek Energy Extraction, Wald Charge, and Photon-Ring Polarimetry

**Zenodo Preprint:** DOI [10.5281/zenodo.25730543](https://doi.org/10.5281/zenodo.25730543) — [Zenodo Record 25730543](https://zenodo.org/record/25730543)

**Author:** Yitzchak Shmalo

## Overview

This repository contains the complete LaTeX source, compiled PDF, independent 110-digit ARB interval arithmetic and numerical verification suite, machine-readable verification data, and twelve vector PDF figures for the paper *Exact Spectral and Variational Bounds for Kerr Black-Hole Magnetospheres, Blandford--Znajek Energy Extraction, Wald Charge, and Photon-Ring Polarimetry*.

### Five Main Theorems

1. **Theorem 2.1 (Horizon Killing Contractions, Meissner--Wald Flux Law, and Christodoulou Ceiling):** Proves exact horizon Killing nullity ($\chi_H\cdot\xi \equiv 0$, $\chi_H\cdot\psi \equiv 0$, $\chi_H\cdot\chi_H \equiv 0$), Wald equilibrium charge $Q_W = 2B_0 J$, exact Bi\v{c}\'ak--Jani\v{s} Meissner flux expulsion at $Q = 0$ and spin-independent flux restoration $\Phi_B \equiv 4\pi B_0 M^2$ at $Q = Q_W$ (verified to $1.83\times 10^{-108}$ in ARB and $8.46\times 10^{-11}$ by surface quadrature), alongside the Kerr--Newman extractable-energy envelope.
2. **Theorem 3.1 (Blandford--Znajek Pareto Front, Trigonometric $\Omega_H$, and Exact Spin-Down Ceiling):** Proves the exact second-law dissipation identity $T_H\dot{S}_H/P_{\mathrm{BZ}} = (1-w_F)/w_F$ and Pareto front $P_{\mathrm{BZ}}/P_{\mathrm{BZ}}^{\max} = 4\eta_{\mathrm{rev}}(1-\eta_{\mathrm{rev}})$, the exact trigonometric identity $M\Omega_H = \frac{1}{2}\tan(\frac{1}{2}\arcsin\chi)$ ($4\times$ extremal amplification), and the exact closed-form constant-$w_F$ BZ spin-down solution giving the impedance-matched extremal ceiling $f_{\mathrm{BZ}}^{\max}|_{w_F=1/2} = 1 - e^{1/4}/\sqrt{2} \approx 9.2057\%$ (verified against direct DOP853 ODE integration to $3.61\times 10^{-15}$).
3. **Theorem 4.1 (Trigonometric Photon Orbits, Spin-Invariant Shadow Height, and D-Shape Squeeze):** Derives exact trigonometric equatorial and polar spherical photon orbits, proves exact spin-invariance of the edge-on Kerr shadow vertical height $H_{\mathrm{sh}}(\chi) \equiv 6\sqrt{3}\,M$ (attained universally at $r = 3M$ for every $\chi \in [0, 1]$), and proves horizontal contraction $W_{\mathrm{sh}} \in [9M, 6\sqrt{3}\,M]$ (extremal aspect ratio $\sqrt{3}/2$, NHEK edge $\alpha = -2M$, $|\beta| \le \sqrt{3}\,M$) and centroid shift $0 \to 2.5M$.
4. **Theorem 5.1 and Remark 5.2 (Exact Kerr Photon-Ring Lyapunov Bounds and Large-$n$ Polarimetry):** Proves the equatorial identity $\xi^2 - a^2 \equiv 3r_{\mathrm{ph}}^2$ implying universal equatorial polar exponent $\gamma_\theta^\pm \equiv \pi$, derives the polar-orbit elliptic-integral exponent with extremal algebraic value $\gamma_\theta(1) = \frac{\sqrt{8+4\sqrt{2}}}{1+\sqrt{2}}K(\frac{3-2\sqrt{2}}{4}) \approx 2.4309$ (verified by direct quadrature to $1.83\times 10^{-16}$), verifies azimuthal exponents by direct DOP853 null-geodesic ray-tracing ($2.29\times 10^{-4}$), and states the large-$n$ Walker--Penrose $\beta_2$ phase-conjugation remark for equatorial-symmetric magnetic fields.
5. **Theorem 6.1 and Proposition 6.2 (Leading-Order CGS Jet Power and EHT Confrontation):** Derives the leading-order ($O(\Omega_H^2)$) Gaussian CGS split-monopole power $P_{\mathrm{BZ}}^{(2)}(1/2) = \frac{2}{3}c r_g^2 B_0^2(M\Omega_H)^2$ (verified in 110-digit ARB to $8.65\times 10^{-110}$, alongside the high-spin numerical fit $f(\Omega_H)$ of Tchekhovskoy et al.), face-on and edge-on angular shadow envelopes, and horizon Wald EMF $\Delta\Phi_H = \chi r_g c B_0$, confronting EHT M87* (face-on $36.88\text{--}39.69\,\mu\mathrm{as}$, edge-on $34.37\text{--}39.69\,\mu\mathrm{as}$, jet power $1.63\times 10^{42}\text{--}1.13\times 10^{44}\,\mathrm{erg/s}$ for $B_0 = 30\text{--}250\,\mathrm{G}$ at $\chi=0.90$) and Sgr~A* ($43.60\text{--}50.35\,\mu\mathrm{as}$).

## Repository Structure

- `tex/main.tex` — Complete LaTeX manuscript with 62 external Crossref/OpenAlex-verified references + 3 Math Brain references and a linked Table of Notation.
- [`tex/main.pdf`](tex/main.pdf) — Compiled PDF manuscript.
- `tex/figures/fig01_*.pdf` through `fig12_*.pdf` — Twelve publication-grade vector PDF figures.
- `code/verify_and_plot.py` — Standalone Python verification and figure-generation script (`python-flint`, `numpy`, `scipy`, `matplotlib`).
- `data/verification_summary.json` — Machine-readable summary of all 110-digit ARB and numerical verification checks.
- `data/verified_refs.json` — Live Crossref/OpenAlex-verified metadata for all 62 external references.

## Reproducibility

```bash
python3 code/verify_and_plot.py
cd tex && pdflatex main.tex && pdflatex main.tex && pdflatex main.tex
```

## License

Released under CC BY 4.0 (manuscript and figures) and MIT (verification code).
