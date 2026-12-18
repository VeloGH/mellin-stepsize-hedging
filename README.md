# A Mellin-Transform Theory of Stepsize Hedging for Monotone Operators, Extragradient, and Fixed-Point Iterations

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(20%20pages)-123466?style=flat-square)](paper/main.pdf)
[![Lean 4](https://img.shields.io/badge/Lean%204-v4.37.1%20%7C%2013%20Theorems%20%7C%200%20sorry-14643c?style=flat-square)](lean/MellinHedging.lean)
[![Verification](https://img.shields.io/badge/Verification-140%2B%20Checks%20Passing-2563eb?style=flat-square)](src/verify_all.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-gray?style=flat-square)](LICENSE)

> **Paper:** [paper/main.pdf](paper/main.pdf) ([LaTeX source](paper/main.tex) | [BibTeX](paper/references.bib) | [Markdown monograph](paper/report.md))  
> **Lean 4 Formal Proofs:** [lean/MellinHedging.lean](lean/MellinHedging.lean) (zero external dependencies, zero `sorryAx`, strictly `[propext, Classical.choice, Quot.sound]`)  
> **One-Command Audit:** `python src/verify_all.py`

---

## Overview

Stepsize hedging—accelerating memoryless first-order iterations purely through time-varying, non-monotonic stepsize schedules—transformed smooth convex minimization via the Silver Stepsize Schedule. This repository develops a **Mellin-Transform Theory of Stepsize Hedging** for monotone operators, variational inequalities (VIs), minimax games, Runge–Kutta integrators, and fixed-point iterations, with matching upper/lower bounds, machine-checked Lean 4 proofs, and reproducible benchmarks.

### Main Results

1. **Universal Mellin-Transform Master Theorem (Theorem 1):**
   For any memoryless explicit iteration $z_{t+1} = P(h_t A) z_t$ ($P(0) = 1$, $h_t > 0$) with squared spectral factor $Q(x) = |P(i\sqrt{x})|^2 = \prod_{k=1}^d (1 - x/z_k)$ vanishing to order $m$ at $x = 0$, the exact minimax optimal convergence rate over all schedules $(h_0, \dots, h_{T-1}) \in \mathbb{R}_{>0}^T$ is $\Theta(T^{-1/q^*(Q)})$, where $q^*(Q) \in (0, m)$ is the unique zero (crossing from positive to negative) of:
   $$\Phi_Q(q) := \int_0^\infty \log|Q(x)|\, x^{-1-q}\, dx = \frac{\pi}{q\sin(\pi q)} \sum_{k=1}^d |z_k|^{-q} \cos\!\big((\pi - |\arg z_k|) q\big) = 0.$$
   This single equation unifies Chebyshev Gradient Descent ($q^* = \frac{1}{2} \Rightarrow \Theta(T^{-2})$), Fixed-Ratio Extragradient, 3-stage Extragradient $P(z)=1-z+z^2-z^3$ ($q^* = \frac{2}{3} \Rightarrow \Theta(T^{-3/2})$, **$87.3\times$ gain** at $T=4096$), and classical Runge–Kutta integrators **RK3** and **RK4** (both jumping to $\Theta(T^{-2/3})$, an **$11.3\times$ gain** for RK4 at $T=4096$).

2. **Exact Closed-Form Scaling Law for Fixed-Ratio Extragradient (Theorem 2):**
   For Extragradient $z_{t+1/2} = z_t - \alpha_t F(z_t),\; z_{t+1} = z_t - r\alpha_t F(z_{t+1/2})$ with $r \in (0, 2)$ over the full normal monotone $L$-Lipschitz half-disk $\mathcal{H}_L = \{s \in \mathbb{C} : \operatorname{Re}(s) \ge 0,\; |s| \le L\}$, the minimax optimal rate is $\Theta(T^{-p^*(r)})$ with
   $$p^*(r) = 2 - \frac{4}{\pi}\arcsin\!\left(\frac{\sqrt{r}}{2}\right).$$
   - **Classical Equal-Stepsize EG ($r = 1$):** Breaks the 50-year $O(1/T)$ barrier to exact **$\Theta(T^{-4/3})$** (and **$\Theta(\kappa^{3/2}\log(1/\epsilon))$** on conditioned bilinear games—a **$19.65\times$ speedup** at $\kappa = 2000$ over constant EG's $\Theta(\kappa^2)$) with zero anchoring and zero momentum.
   - **Zero-Log Matching Bounds:** Analytic dual-measure lower bound $M \ge 0.43415\, T^{-4/3}$ (vs. global LP optimum $1.42060\, T^{-4/3}$) and a 3-line closed-form discrete quantile schedule achieving $T^{4/3} V_{\mathcal{H}_1}(T) \le 2.19$ uniformly from $T = 32$ through $T = 32{,}768$.
   - **Sharp Phase Transition at $r = 2$ (Heun's RK2, Lean 4 verified):** $p^*(2) = 1$, where $|1 - 2\alpha(i\omega) + 2\alpha^2(i\omega)^2|^2 = 1 + 4\alpha^4\omega^4 \ge 1$.

3. **Hurwitz Spectral Reflection — Strictly Positive Unanchored $O(1/T^2)$ Extragradient (Theorem 3, Lean 4 verified):**
   Reflecting every left-half-plane root $r_k \mapsto -\bar{r}_k$ of any real polynomial $P(s)$ ($P(0) = 1$) yields a Hurwitz polynomial factoring into strictly positive memoryless Extragradient steps $(\alpha_t > 0, \beta_t > 0)$ satisfying $|\widetilde{P}(s)| \le |P(s)|$ pointwise on $\operatorname{Re}(s) \ge 0$. Applied to Yoon & Ryu's Anchored Extragradient (EAG), this produces a zero-memory, zero-anchoring $O(1/T^2)$ schedule ($T^2 V_{\mathcal{H}_1} \le 15.79$ for reflected EAG-C($0.5$)) that beats Anchored EAG-V by **$3{,}343\times$** on 200D strictly monotone QP saddle points.

4. **Exact Impossibility for Krasnosel'skii–Mann / Cocoercive Iterations (Theorem 4, Lean 4 verified):**
   For $x_{t+1} = (1 - \alpha_t) x_t + \alpha_t T(x_t)$ on nonexpansive operators $T$ (encompassing ADMM, Douglas–Rachford splitting, and PDHG), **no real stepsize sequence** $(\alpha_0, \dots, \alpha_{T-1}) \in \mathbb{R}^T$—even allowing $\alpha_t > 1$ or $\alpha_t < 0$—can beat constant $\alpha_t \equiv \frac{1}{2}$, proving that symmetry of $\nabla f$ is strictly necessary for single-step hedging.

5. **IEEE-754 Float64 Stability & The Nonlinear Frontier:**
   - **Suffix Amplification Fix:** On dense 400D matrices, ascending step order amplifies $10^{-16}$ rounding errors to $6.93 \times 10^{45}$ despite unit prefix norms. Ordering steps via **Lebedev–Finogenov bit-reversal** bounds both prefixes and suffixes ($\max_t \|z_t\|/\|z_0\| = 1.000$) at full float64 precision.
   - **Nonlinear Frontier:** Exact dual PEP SDPs ($T = 1\dots 6$) and 4D primal Burer–Monteiro search reveal a $2.5\times$ nonlinear mode-coupling gap on long steps in pairwise PEP, while on explicit globally monotone $1$-Lipschitz nonlinear games Mellin $r=1$ EG remains bounded and outperforms both Constant EG and Anchored EAG-V.

---

### Scope & Verification Transparency

> **Exact Mathematical & Verification Scope:**
> - **Linear Normal Monotone Operators ($\mathcal{H}_L$):** Theorems 1, 2, and 3 are proved for the full class of normal linear monotone $L$-Lipschitz operators (bilinear matrix games, convex-concave QPs, linear saddle-point systems).
> - **General Nonexpansive / Cocoercive Impossibility:** Theorem 4 holds for *all* nonexpansive (and $\frac{1}{L}$-cocoercive) operators, linear or nonlinear.
> - **Lean 4 vs. Analytic/Numerical Verification:** [lean/MellinHedging.lean](lean/MellinHedging.lean) formally machine-checks all **five core algebraic and spectral inequalities (13 theorems)**—Right Half-Plane Dominance (`r=1` and all `r>=1`), Heun RK2 phase transition (`r=2`), single-step floor (`>= 3/4`), Krasnosel'skii–Mann impossibility over arbitrary real schedules, and Hurwitz Spectral Reflection over arbitrary root lists. The Mellin contour integral, zero-log lower bound, continuous potential stability, and finite-horizon LP/PEP/benchmark results are proved analytically in [paper/main.pdf](paper/main.pdf) and numerically verified by [src/verify_all.py](src/verify_all.py).
> - **Nonlinear Monotone Operators:** General nonlinear worst-case rates remain an open problem (Section 8 of the paper): pairwise PEP shows a $2.5\times$ 4D mode-coupling gap on linear-tuned long steps, while explicit globally monotone nonlinear games still exhibit strong acceleration under Mellin $r=1$ EG.

---

### Operator Taxonomy

| Operator Class & Method | Spectrum | Constant Rate | Optimal Hedged Rate | Mechanism / Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **1-Step KM / Cocoercive** | $\|z\| \le 1$ | $\Theta(T^{-1})$ | **$\Theta(T^{-1})$** | **Impossible** (Thm. 4, Lean 4) |
| **1-Step Smooth Convex GD** | $[0, L]$ | $\Theta(T^{-1})$ | $\Theta(T^{-2})$ lin. / $T^{-1.272}$ NL | Mellin $\theta=0 \Rightarrow q^* = \frac{1}{2}$ |
| **2-Step Equal EG ($r=1$)** | $\mathcal{H}_L$ | $\Theta(T^{-1})$ | **$\Theta(T^{-4/3})$** (lin.) | Mellin $\theta=\frac{\pi}{3} \Rightarrow q^* = \frac{3}{4}$ (Thm. 2) |
| **2-Step Fixed-Ratio EG ($r \in (0,2)$)** | $\mathcal{H}_L$ | $\Theta(T^{-1})$ | **$\Theta(T^{-p^*(r)})$** (lin.) | $p^*(r) = 2 - \frac{4}{\pi}\arcsin(\sqrt{r}/2)$ |
| **2-Step Heun RK2 ($r=2$)** | $\mathcal{H}_L$ | Diverges on $i\mathbb{R}$ | **$p^*(2) = 1$** | Phase transition (Cor. 1, Lean 4) |
| **2-Step Unanchored EG ($\alpha_t, \beta_t > 0$)** | $\mathcal{H}_L$ | $\Theta(T^{-1})$ | **$\Theta(T^{-2})$** (lin.) | **Hurwitz Reflection** (Thm. 3, Lean 4) |
| **3-Stage EG** ($1-z+z^2-z^3$) | $i[-L, L]$ | $\Theta(T^{-1})$ | **$\Theta(T^{-3/2})$** | Double root $u=1 \Rightarrow q^* = \frac{2}{3}$ |
| **Classical RK3** | $i[-L, L]$ | $\Theta(T^{-1/2})$ | **$\Theta(T^{-2/3})$** | Strip $(0,2)$, $q^* = \frac{3}{2}$ |
| **Classical RK4** | $i[-L, L]$ | $\Theta(T^{-1/3})$ | **$\Theta(T^{-2/3})$** | Strip $(0,3)$, $q^* = \frac{3}{2}$ ($11.3\times$) |

---

### Visual Summary

#### 1. Universal Mellin Scaling Law & Minimax Rates on $\mathcal{H}_1$
![Universal Mellin Scaling Law and Minimax Rates](paper/figures/fig1_mellin_scaling_law.png)

#### 2. Spectral Equioscillation & Self-Similar $h^{-3/2}$ Stepsize Tail
![Spectral Equioscillation and Stepsize Tail](paper/figures/fig2_spectral_and_stepsize_structure.png)

#### 3. 400D Bilinear Games, 200D QPs & IEEE-754 Float64 Stability
![Benchmarks and Numerical Stability](paper/figures/fig3_benchmarks_and_stability.png)

#### 4. The Nonlinear Frontier: 4D Mode-Coupling PEP & Global Nonlinear Games
![Nonlinear Frontier](paper/figures/fig4_nonlinear_frontier.png)

| Explicit Global Nonlinear Game ($T = 512$) | Constant EG ($h=1/\sqrt{2}$) | Mellin $r=1$ EG ($T^{-4/3}$) | Hurwitz-Ref EG ($T^{-2}$) | Anchored EAG-V ($T^{-2}$) |
| :--- | :---: | :---: | :---: | :---: |
| **80D Proj-Rot ($R=0.10$, non-smooth kink)** | $3.568 \times 10^{-5}$ | **$1.393 \times 10^{-5}$** | $1.281 \times 10^{2}$ *(div.)* | $2.411 \times 10^{-5}$ |
| **80D Proj-Rot ($R=10.0$, linear regime)** | $8.606 \times 10^{-5}$ | $4.938 \times 10^{-5}$ | **$1.420 \times 10^{-5}$** | $2.775 \times 10^{-5}$ |
| **200D Pseudo-Huber Minimax ($\epsilon=0.05$)** | $1.195 \times 10^{-17}$ | **$1.037 \times 10^{-21}$** | $6.233 \times 10^{-7}$ | $3.188 \times 10^{-4}$ |
| **200D Log-Cosh Minimax ($\epsilon=0.05$)** | $1.700 \times 10^{-17}$ | **$1.318 \times 10^{-21}$** | $8.627 \times 10^{-7}$ | $4.981 \times 10^{-4}$ |
| **4D Global Mode-Coupled Cocoercive** | $1.771 \times 10^{-169}$ | **$3.500 \times 10^{-174}$** | $3.155 \times 10^{-26}$ | $1.563 \times 10^{-6}$ |

---

### Minimal 3-Line Mellin $r = 1$ Extragradient Schedule

```python
import numpy as np

def mellin_eg_r1_schedule(T, L=1.0, h0=0.80, h_min=2.4, lam=0.032):
    n_long = int(lam * T)
    long_steps = h_min * (1.0 - (np.arange(n_long) + 0.5) / (n_long + 1.0)) ** (-2.0 / 3.0)
    steps = np.sort(np.concatenate([np.full(T - n_long, h0), long_steps])) / L
    # Apply van der Corput / Lebedev-Finogenov bit-reversal permutation for float64 stability
    bits = max(1, (T - 1).bit_length())
    order = np.argsort([int(f"{i:0{bits}b}"[::-1], 2) for i in range(T)])
    return steps[order]
```

---

### Quickstart & Full Reproduction

```bash
# 1. Install Python dependencies
pip install -r requirements.txt

# 2. Run the full 140+ assertion verification suite (includes Lean 4 compile & axiom audit)
python src/verify_all.py

# 3. Verify Lean 4 formal proofs standalone (requires Lean 4 v4.37.1)
cd lean && lean MellinHedging.lean
```

To regenerate every JSON dataset, figure, and the compiled PDF from scratch:

```bash
python src/mellin_theory.py
python src/unanchored_eg_t2.py
python src/nonlinear_pep_analysis.py
python src/benchmarks.py
python src/make_figures.py

# Rebuild paper/main.pdf (works with either tectonic or standard pdflatex + bibtex)
cd paper && tectonic main.tex
# or: cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

---

### Repository Structure

```text
mellin-stepsize-hedging/
├── paper/
│   ├── main.pdf                      # Compiled 20-page publication-grade PDF
│   ├── main.tex                      # Self-contained LaTeX source (Tectonic & pdflatex compatible)
│   ├── references.bib                # Verified BibTeX bibliography
│   ├── report.md                     # Self-contained Markdown monograph
│   └── figures/                      # 300-DPI figures embedded in main.pdf
├── lean/
│   ├── lean-toolchain                # leanprover/lean4:v4.37.1
│   └── MellinHedging.lean            # 13 machine-checked theorems (zero sorry, standard axioms)
├── src/
│   ├── mellin_theory.py              # Mellin integrals, global LPs, zero-log LBs, discrete schedules, RK3/RK4
│   ├── unanchored_eg_t2.py           # Sparse eigenvalue EAG roots, Hurwitz Reflection, bit-reversal ordering
│   ├── nonlinear_pep_analysis.py     # Dual PEP SDPs, 4D mode-coupling adversary, explicit global nonlinear games
│   ├── benchmarks.py                 # 400D bilinear games, 200D QPs, float64 stability, smooth nonlinear minimax
│   ├── make_figures.py               # Generates all 4 publication figures from results/*.json
│   └── verify_all.py                 # Single-command end-to-end verification (140+ assertions + Lean audit)
├── results/                          # Precomputed JSON outputs and 300-DPI figures
├── requirements.txt
└── LICENSE
```

---

### Citation & Feedback

If you find this work useful—or if any component overlaps with earlier literature in numerical linear algebra, polynomial acceleration, or variational inequality optimization—please open an issue or PR with citations and feedback!

```bibtex
@misc{mellin_stepsize_hedging_2026,
  title  = {A Mellin-Transform Theory of Stepsize Hedging: Exact Critical Exponents, Unanchored Acceleration of Extragradient, Hurwitz Spectral Reflection, and Impossibility Thresholds for Monotone Operators},
  author = {VeloGH},
  year   = {2026},
  url    = {https://github.com/VeloGH/mellin-stepsize-hedging}
}
```
