# Proof of the Mista-Fiurasek Conjecture on Optimal Partial Estimation of N Pure Qudits

**Author:** Lluis Eriksson  
**License:** MIT

This repository contains the manuscript, exact rational verification suite, 60-digit `mpmath` benchmark suite, adversarial `pytest` test suite, figure-generation pipeline, and pure-`Init` Lean 4.36.0 formalization resolving the 2006 conjecture of L. Mista, Jr. and J. Fiurasek (*Phys. Rev. A* **74**, 022316, 2006) on the optimal information-disturbance fidelity trade-off for partial measurements on $N \ge 1$ identical copies of an unknown Haar-random pure $d$-level quantum state ($d \ge 2$).

## Main Results

1. **Direct Covariant Reduction (Proposition 1):** Exact equivalence between all discrete or measurable continuous quantum instruments (with pure or mixed state guesses) and trace-normalized PSD operators $\chi \ge 0$, $\mathrm{Tr}[\chi] = D(N,d)$ on $\mathcal{H}_{+,N}^{(d)} \otimes \mathcal{H}^{(d)}$, plus finite-outcome realization via complex projective $(N+1)$-designs.
2. **Exact Occupation-Difference Spectral Decomposition (Theorem 1):** Conservation of $\mathbf{c} = \mathbf{n} - \mathbf{e}_k \in \mathbb{Z}^d$ ($\sum c_i = N-1$) orthogonally block-diagonalizes $T_p = (N+1)D(N+1,d)R_p^{(d)}$ into 1D boundary blocks and $d$-dimensional identity-plus-rank-two interior blocks, yielding every eigenvalue and exact multiplicity for all $N \ge 1$, $d \ge 2$, and $p \in [0,1]$.
3. **Strict Spectral Gap, Crossover Law, and Quantitative Stability (Theorem 2):** Strict simplicity of the top eigenvalue for all $p \in (0,1)$, exact second-eigenvalue crossover at $p_*(N,d) = 2/(2N+d)$ ($N \ge 2$), and sharp stability bound $1 - \langle \hat{\chi}^*(p) | \hat{\chi} | \hat{\chi}^*(p) \rangle \le (N+d)\varepsilon / \Delta(N,d,p)$.
4. **Proof of the Mista-Fiurasek Conjecture and Full 2D Achievable Region (Theorem 3):** Complete closed-form characterization of $\mathcal{R}(N,d) \subset [0,1]^2$ (optimal Pareto frontier, disturbance-free plateau $F_{\max}=1$, anti-estimation arc, and floor $F_{\min} = 1/(N+d)$).
5. **Exact Large-$N$ and Large-$d$ Asymptotic Scaling Laws (Corollary 1):** Uniform large-$N$ collapse $1 - F_{\max}(x) = \frac{d-1}{N}(1 - \sqrt{1-x})^2 + O(N^{-2})$ and large-$d$ convergence $1 - F_{\max}(x) = x - 2\sqrt{Nx(1-x)/d} + O(d^{-1})$.

## Verification Layers

| Layer | Command | Scope |
|---|---|---|
| Layer 1 (Zero-Float Exact Q) | `python3 verify/verify_zero_float.py` | AST `(0,0,0)`; 14 full-space characteristic polynomials in `Q[lambda]` up to dim 45; 4,950 exact rational gap/crossover checks; Table 1 parity |
| Layer 2 (60-digit `mpmath`) | `python3 verify/hp_check.py` | 8 full Hermitian diagonalizations (max error `1.56e-60`); Table 2 benchmarks; asymptotics; stability tightness (`9.72e-63`) |
| Layer 3 (Adversarial `pytest`) | `pytest -v -W error` | 14 tests including exact 2-design/3-design integrations and 4 adversarial negative controls |
| Layer 4 (Lean 4.36.0 `Init`) | `cd lean && lake build MistaFiurasek && lake env lean -DwarningAsError=true AuditAxioms.lean` | 19 universal theorems over `Nat`/`Int`; `-DwarningAsError=true`; axioms subset of `{propext, Quot.sound}`; zero `sorry`/`Classical.choice`/`native_decide` |
| TeX Parity & Dash Audit | `python3 scripts/check_tex_parity.py` | Parses all 187 cells of Tables 1 and 2 in `paper/main.tex` against verified JSON outputs and confirms zero forbidden dashes |