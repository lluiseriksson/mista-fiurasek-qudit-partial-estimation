# Exact Spectral Theory, Spectral Gap Crossover, Quantitative Stability, and Complete Achievable Region for N-Copy Qudit Partial Estimation

Author: **Lluis Eriksson**  
License: **MIT**  
Release tag: **`v1.1.0`**

## Overview

This repository accompanies the paper *"Exact Spectral Theory, Spectral Gap Crossover, Quantitative Stability, and Complete Achievable Region for $N$-Copy Qudit Partial Estimation"*, studying minimal-disturbance partial measurements on $N \ge 1$ identical copies of an unknown Haar-random pure $d$-level quantum state ($d \ge 2$) as formulated by Mista and Fiurasek (Phys. Rev. A 74, 022316, 2006).

While the upper Mista-Fiurasek Pareto trade-off frontier was recently established in a public Lean 4 formalization (`the-omega-institute/trureturing`, PR #18777, merged October 18, 2026), this work provides an independent analytic occupation-difference spectral decomposition delivering:

1. **Complete exact spectrum and multiplicities** of $R_p^{(d)}$ across all $dD(N,d)$ dimensions for all $N \ge 1$, $d \ge 2$, and $p \in [0, 1]$ (including explicit endpoint spectra at $p \in \{0, 1\}$ and a rational-similarity integer representation);
2. **Exact second-largest eigenvalue, strict spectral gap $\Delta(N,d,p) > 0$, exact branch crossover** at $p_*(N,d) = 2/(2N+d)$ ($N \ge 2$), **sharp quantitative stability** certifying robust uniqueness of the normalized covariant generator, and endpoint uniqueness via eigenspace compression;
3. **Complete two-dimensional achievable fidelity region $\mathcal{R}(N,d)$** (anti-estimation arc, disturbance-free plateau $F_{\max}=1$, Pareto frontier, and floor $F_{\min} = 1/(N+d)$), with explicit Borel covariant reduction for mixed estimates and finite-outcome realization via complex projective designs;
4. **Exact squared disturbance formula** and uniform large-$N$ and large-$d$ asymptotic scaling laws.

## Four-Layer Verification Architecture

| Layer | Command | Scope |
|---|---|---|
| Layer 1 (Zero-Float Exact $\mathbb{Q}$) | `python3 verify/verify_zero_float.py` | AST audit `(0,0,0)`; 24 exact $\mathbb{Q}[\lambda]$ full-space characteristic polynomials up to dim 45 (14 interior + 10 endpoint weights); 4,950 exact rational gap/crossover checks; all 110 cells of Table 1 |
| Layer 2 (60-Digit High-Precision) | `python3 verify/hp_check.py` | 60-digit `mpmath`; 8 full Hermitian diagonalizations (max error $1.56 \times 10^{-60}$); all 77 cells of Table 2; matrix-level mixed/coherent stability saturation check (error $1.37 \times 10^{-60}$); endpoint check at $(1,2,1)$ |
| Layer 3 (Adversarial & Design Tests) | `pytest -v -W error` | 15 tests: exact block spectrum, floating-point 2-/3-design integrations, explicit finite-design covariant instrument realization ($K$-invariance, trace preservation, state-independent $(G,F)$), and 4 adversarial negative controls |
| Layer 4 (Pure-Init Lean 4.36.0) | `cd lean && lake build MistaFiurasek && lake env lean -DwarningAsError=true AuditAxioms.lean` | 19 supporting universal arithmetic and combinatorial lemmas over $\mathbb{N}$ and $\mathbb{Z}$; zero `sorry`, zero `Classical.choice`, all axioms $\subseteq \{\mathrm{propext}, \mathrm{Quot.sound}\}$ |

## Reproducibility

```bash
python3 verify/verify_zero_float.py
python3 verify/hp_check.py
pytest -v -W error
python3 scripts/make_figures.py
python3 scripts/check_tex_parity.py
cd lean && lake build MistaFiurasek
lake env lean -DwarningAsError=true AuditAxioms.lean
```
