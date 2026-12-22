# A Mellin-Transform Theory of Stepsize Hedging for Monotone Operators, Extragradient, and Fixed-Point Iterations

[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(31%20pages)-123466?style=flat-square)](paper/main.pdf)
[![Lean 4](https://img.shields.io/badge/Lean%204-v4.37.1%20%7C%2024%20Theorems%20%7C%200%20sorry-14643c?style=flat-square)](lean/MellinHedging.lean)
[![Verification](https://img.shields.io/badge/Verification-207%20Checks%20Passing-2563eb?style=flat-square)](src/verify_all.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-gray?style=flat-square)](LICENSE)

> **Paper:** [paper/main.pdf](paper/main.pdf) ([LaTeX source](paper/main.tex) | [BibTeX](paper/references.bib))  
> **Lean 4 Formal Proofs:** [lean/MellinHedging.lean](lean/MellinHedging.lean) (zero external dependencies, zero `sorryAx`, strictly `[propext, Classical.choice, Quot.sound]`)  
> **One-Command Audit:** `python src/verify_all.py`

---

## Overview

Stepsize hedging—accelerating memoryless first-order iterations purely through time-varying, non-monotonic stepsize schedules—transformed smooth convex minimization via the Silver Stepsize Schedule (Altschuler & Parrilo, 2023) and was recently extended to unconstrained biaffine min-max games via power-law Extragradient schedules achieving $O(T^{-4/3+2\varepsilon})$ (equal steps) and $O(T^{-2+2\varepsilon})$ (unequal steps) squared-norm rates (Wu, Zheng, Cai, & Luo, NeurIPS 2026). This repository develops a **Mellin-Transform Theory of Stepsize Hedging** establishing exact zero-log matching rates across all linear monotone operators (including non-normal convex-concave QPs via Crouzeix–Palencia, 2017), multi-stage/Runge–Kutta integrators, exact fixed-point impossibility, machine-checked Lean 4 algebraic/spectral cores, and reproducible nonlinear benchmarks.

### Main Results

1. **Universal Mellin-Transform Master Theorem (Theorem 1):**
   For any real polynomial factor $`Q(x) = \prod_{k=1}^d (1 - x/z_k)`$ with $`Q(0) = 1`$ and $`1 - Q(x)`$ (equivalently $`\log|Q(x)|`$) vanishing to order $`m \ge 1`$ at $`x = 0`$, the Mellin characteristic integral admits the exact closed form:

   ```math
   \Phi_Q(q) := \int_0^\infty \log|Q(x)|\, x^{-1-q}\, dx = \frac{\pi}{q\sin(\pi q)} \sum_{k=1}^d |z_k|^{-q} \cos\!\big((\pi - |\arg z_k|) q\big).
   ```

   Whenever $`Q`$ ($`d \ge 2`$) crosses $`1`$ once on $`(0,\infty)`$, $`\Phi_Q`$ has a unique simple zero $`q^*(Q) \in (0, m)`$ yielding a matching $`\Omega(T^{-1/q^*(Q)})`$ lower bound (even with positive real roots via a smoothed boundary measure) and a matching constructive $`O(T^{-1/q^*(Q)})`$ discrete quantile upper bound when $`Q(x) > 0`$ on $`\mathbb{R}_{\ge 0}`$. This unifies Chebyshev Gradient Descent ($`q^* = \frac{1}{2}`$), Fixed-Ratio Extragradient, 3-stage Extragradient $`P(z)=1-z+z^2-z^3`$ ($`q^* = \frac{2}{3} \Rightarrow \Theta(T^{-3/2})`$, **87.3× gain** at $`T=4096`$), and classical Runge–Kutta integrators **RK3** and **RK4** (both symbolically proved to satisfy $`q^* = \frac{3}{2} \Rightarrow \Theta(T^{-2/3})`$ via Routh–Hurwitz + Newton's power-sum identity $`\sum w_k^{-3} = 0`$, an **11.3× gain** for RK4 at $`T=4096`$).

2. **Exact Closed-Form Scaling Law for Fixed-Ratio Extragradient (Theorem 2 & Proposition 3):**
   For Extragradient $`z_{t+1/2} = z_t - \alpha_t F(z_t),\; z_{t+1} = z_t - r\alpha_t F(z_{t+1/2})`$ with $`r \in (0, 2)`$ over all linear monotone $`L`$-Lipschitz operators (exact spectral constant $`1`$ on normal operators via $`\mathcal{H}_L = \{s \in \mathbb{C} : \operatorname{Re}(s) \ge 0,\; |s| \le L\}`$, and extending to all *non-normal* linear monotone operators including general convex-concave QPs up to $`(1+\sqrt{2})^2 = 3+2\sqrt{2} \approx 5.83`$ via Crouzeix–Palencia, 2017), the exact zero-log minimax rate is $`\Theta(T^{-p^*(r)})`$ with

   ```math
   p^*(r) = 2 - \frac{4}{\pi}\arcsin\!\left(\tfrac{1}{2}\sqrt{r}\right).
   ```

   - **Classical Equal-Stepsize EG ($`r = 1`$):** Removes the $`+\varepsilon`$ to exact zero-log **$`\Theta(T^{-4/3})`$** (and **$`\Theta(\kappa^{3/2}\log(1/\epsilon))`$** vs. exact $`(1+o(1))\kappa^2\log(1/\epsilon)`$ squared-norm complexity on conditioned bilinear games—a **19.50× speedup** at $`\kappa = 2000`$) with zero anchoring and zero momentum.
   - **Tightened Zero-Log Matching Bounds (Proposition 3):** A three-part analytic dual measure with lower-endpoint atom $`\alpha_{\max} = \frac{1}{1-q^*} = 4`$ ($`\inf_{y\in(0,1)} L_{3.98}(y)/y = +0.0200 > 0`$) lifts the $`r=1`$ lower bound by 2.33× from $`0.43416`$ to **$`1.01034\,T^{-4/3}`$** (narrowing the analytic-to-LP gap vs. $`1.42060\,T^{-4/3}`$ from 3.27× down to **1.41×**, and 1.40× in the endpoint limit), paired with a 3-line closed-form discrete quantile schedule ($`\sup_{u\in(0,1]} F(u)/u = -0.05837 < 0`$, proved via a non-asymptotic shifted-integral bound + explicit circular-arc stability certification $`F_{\mathrm{arc}}(\phi) < 0`$ for $`r < 1`$) achieving $`T^{4/3} V_{\mathcal{H}_1}(T) \le 2.19`$ uniformly from $`T = 32`$ through $`T = 32{,}768`$.
   - **Sharp Phase Transition at $`r = 2`$ (Heun's RK2, Corollary 1):** $`\lim_{r\to 2^-} p^*(r) = 1`$, while at $`r = 2`$ itself $`|1 - 2\alpha(i\omega) + 2\alpha^2(i\omega)^2|^2 = 1 + 4\alpha^4\omega^4 \ge 1`$, causing a jump discontinuity to $`\Theta(1)`$ (no skew-symmetric contraction).

3. **Hurwitz Spectral Reflection — Strictly Positive Unanchored $`O(1/T^2)`$ Extragradient (Theorem 3):**
   Reflecting every left-half-plane root $`r_k \mapsto -\bar{r}_k`$ of any real polynomial $`P(s)`$ ($`P(0) = 1`$, $`\operatorname{Re}(r_k)\ne 0`$) yields a right-half-plane polynomial factoring into strictly positive memoryless Extragradient steps $`(\alpha_t > 0, \beta_t > 0)`$ satisfying $`|\widetilde{P}(s)| \le |P(s)|`$ pointwise on $`\operatorname{Re}(s) \ge 0`$. Applied to Yoon & Ryu's Anchored Extragradient (EAG), this produces a zero-memory, zero-log $`O(1/T^2)`$ schedule across all linear monotone operators ($`T^2 V_{\mathcal{H}_1} \le 15.79`$ for reflected EAG-C(0.50), tightened to **4.465** at $`T=512`$ via tuned EAG-C(0.94) and to **1.596** at $`T=16`$ via direct Arnoldi-minimax reflection, vs. unconstrained positive LP 1.385). On 200D strictly monotone QPs, removing anchor drag beats EAG-V by **3,343×** (while Constant EG and Mellin $`r=1`$ remain faster there due to Hurwitz's large $`\alpha_{\max} = 4491.5`$).

4. **Exact Impossibility for Krasnosel'skii–Mann / Cocoercive Iterations (Theorem 4):**
   For $`x_{t+1} = (1 - \alpha_t) x_t + \alpha_t \mathcal{T}(x_t)`$ on any fixed nonexpansive operator $`\mathcal{T}`$ (relaxation schedules for ADMM, Douglas–Rachford splitting, and PDHG), **no real relaxation sequence** $`(\alpha_0, \dots, \alpha_{T-1}) \in \mathbb{R}^T`$—even allowing $`\alpha_t > 1`$ or $`\alpha_t < 0`$—can beat constant $`\alpha_t \equiv \frac{1}{2}`$, matching the global nonlinear Hilbert-space upper bound of Gu & Yang (2020) and proving that symmetry of $`\nabla f`$ is strictly necessary for single-step hedging.

5. **Practical Scheduling, Non-Smooth Stabilization, & The Nonlinear Frontier:**
   - **Suffix Amplification Fix & Anytime Doubling-Trick Mellin EG (Algorithm 3):** Ordering steps via **Lebedev–Finogenov bit-reversal** eliminates $`10^{45}`$ float64 suffix blowup ($`\max_t \|z_t\|/\|z_0\| = 1.000`$). Running doubling quantile blocks ($`B_0=32, \gamma=2`$, bit-reversal inside each block) removes the known-horizon $`T`$ requirement with uniform $`t^{4/3} V_{\mathcal{H}_1}(t) \le 3.232`$ ($`t \le 8192`$), exact unit prefix norm 1.000, 400D bilinear slope **1.340** (matching fixed-$`T`$ bit-reversal's $`\max\|z_t\| = 1.000`$), and $`2.321\times 10^{-5}`$ on 80D non-smooth projection-rotation ($`R=0.10`$, beating both Constant EG and EAG-V).
   - **Non-Smooth Divergence Characterization & Stabilization:** On 80D projection-rotation ($`R=0.10`$), Hurwitz-Reflected EG exhibits a sharp stability cliff above $`\alpha_{\max} \approx 20`$. At the $`\alpha_{\max} = 20`$ Pareto sweet spot ($`T=512`$), **$`\alpha_{\max}`$-constrained positive LP** achieves $`T^2 V_{\mathrm{LP}} = 16.02`$ ($`T^2 V_{\mathrm{Disc}} = 16.68`$) and **$`4.565 \times 10^{-6}`$** on $`R=0.10`$ (3.05× better than Mellin $`r=1`$ and 5.28× better than EAG-V), while a **budget-matched safeguarded hybrid fallback** ($`2T+1 = 1025`$ oracle calls) eliminates the 128.1 blowup down to $`3.995 \times 10^{-5}`$ with only 3 fallbacks (and 0 fallbacks on 400D bilinear games).
   - **Nonlinear Frontier & 4D Mode-Coupling Scaling:** Extending 4D primal Burer–Monteiro search to $`T \in \{16,\dots,128\}`$ proves that unclipped $`h^{-3/2}`$ tails suffer *growing* 4D mode-coupling blowup in pairwise monotone 1-Lipschitz PEP (reaching **5.42× at $`T=32`$**, **3.43× at $`T=64`$**, and **10.28× at $`T=96`$**), while clipping at $`h_{\max} \le 2.0`$ suppresses mode coupling completely ($`T\cdot \mathrm{NL}_4 = 0.501`$ at $`T=64`$, beating Constant EG 0.742) at the cost of reverting asymptotically to $`O(1/T)`$. Strictly PSD-certified Dual PEP SDPs ($`T = 1, 2, 4`$) show only a 4.1% constant-factor gain over constant steps at $`T=4`$; general nonlinear $`o(1/T)`$ rates remain open.

---

### Scope & Verification Transparency

> **Exact Mathematical & Verification Scope:**
> - **All Linear Monotone Operators (Normal & Non-Normal):** Theorems 1, 2, 3, and Proposition 3 hold with exact constant $1$ on normal linear monotone $L$-Lipschitz operators ($\mathcal{H}_L$, e.g. bilinear matrix games) and extend rigorously to *all* non-normal linear monotone $L$-Lipschitz operators (including general convex-concave QPs and linear saddle-point PDEs) up to $(1+\sqrt{2})^2 = 3+2\sqrt{2} \approx 5.83$ via Crouzeix–Palencia (2017).
> - **General Nonexpansive / Cocoercive Impossibility:** Theorem 4 holds for *all* linear and nonlinear nonexpansive (and $\frac{1}{L}$-cocoercive) operators in Hilbert space by combining our 2D rotation lower bound with Gu & Yang's (2020) matching upper bound at $\alpha_t \equiv \frac{1}{2}$ (ruling out varying relaxation weights for a fixed operator $\mathcal{T}$, not varying proximal/penalty steps that change $\mathcal{T}_t$).
> - **Lean 4 vs. Analytic/Numerical Verification:** [lean/MellinHedging.lean](lean/MellinHedging.lean) formally machine-checks **24 algebraic and spectral core theorems across 9 lemma families** over our standalone `OrderedCommRing` class instantiated on `Int` (zero `sorryAx`, 23 with `[propext, Classical.choice, Quot.sound]` + 1 zero-axiom integer parameter certificate `quantile_r1_params_valid`)—including Right Half-Plane Dominance (`r=1` and `r>=1`), Heun RK2 phase transition (`r=2`), single-step floor (`>= 3/4`), KM fixed-$`u`$ product lower bound, Hurwitz Reflection cleared-denominator norm dominance, Sign Lemma preconditions for $`Q_r(x)`$, division-free quantile stability equivalences, root-damping $`\alpha_{\max}`$ cap, 3-part dual weight lower bound, RK3/RK4 Newton power-sum zero (`rk3_rk4_newton_p3_zero`), and Corollary 2 optimal balance (`eg_const_opt_balance`). Links to $`\mathbb{R}/\mathbb{C}`$ and Hilbert-space operator norms, transcendental/analytic proofs (Mellin contour integral, shifted-integral discretization, circular-arc stability, $`L_\alpha(y) \ge 0`$), and finite-horizon LP/PEP/benchmark validations are proved in [paper/main.pdf](paper/main.pdf) and audited by [src/verify_all.py](src/verify_all.py).
> - **Nonlinear Monotone Operators:** General nonlinear $`o(1/T)`$ worst-case rates remain open (Section 8 of the paper): we make no claim of $`o(1/T)`$ general nonlinear rates, explicitly documenting both the growing 4D pairwise-PEP mode-coupling blowup on unclipped long steps (10.28× at $`T=96`$) and the empirical acceleration of fixed-$`T`$ and anytime Mellin $`r=1`$ EG on explicit globally monotone nonlinear games.

---

### Operator Taxonomy (Squared Operator Norm $`\|F(z_T)\|^2`$)

| Operator Class & Method | Spectrum | Constant Rate | Optimal Hedged Rate | Mechanism / Verdict |
| :--- | :---: | :---: | :---: | :--- |
| **1-Step KM / Cocoercive** | $`\lVert z\rVert \le 1`$ | $`\Theta(T^{-1})`$ | **$`\Theta(T^{-1})`$** | **Impossible** (Thm. 4 + Gu & Yang 2020) |
| **1-Step Smooth Convex GD** | $`[0, L]`$ | $`\Theta(T^{-2})`$ ($`T^{-1}`$ val.) | $`\Theta(T^{-4})`$ lin. / $`T^{-2.543}`$ NL | Mellin $`\theta=0 \Rightarrow q^* = \frac{1}{2}`$ ($`T^{-1.272}`$ val.) |
| **2-Step Equal EG ($`r=1`$)** | $`\mathcal{H}_L`$ | $`\Theta(T^{-1})`$ | **$`\Theta(T^{-4/3})`$** (lin.) | Mellin $`\theta=\frac{\pi}{3} \Rightarrow q^* = \frac{3}{4}`$ (Thm. 2) |
| **2-Step Fixed-Ratio EG ($`r \in (0,2)`$)** | $`\mathcal{H}_L`$ | $`\Theta(T^{-1})`$ | **$`\Theta(T^{-p^*(r)})`$** (lin.) | $`p^*(r) = 2 - \frac{4}{\pi}\arcsin(\frac{1}{2}\sqrt{r})`$ |
| **2-Step Heun RK2 ($`r=2`$)** | $`\mathcal{H}_L`$ | Diverges on $`i\mathbb{R}`$ | **$`\Theta(1)`$** (no contr.) | Jump disc. ($`\lim_{r\to 2^-} p^* = 1`$; Cor. 1) |
| **2-Step Unanchored EG ($`\alpha_t, \beta_t > 0`$)** | $`\mathcal{H}_L`$ | $`\Theta(T^{-1})`$ | **$`\Theta(T^{-2})`$** (lin.) | **Hurwitz Reflection** (Thm. 3) |
| **3-Stage EG** ($`1-z+z^2-z^3`$) | $`i[-L, L]`$ | $`\Theta(T^{-1})`$ | **$`\Theta(T^{-3/2})`$** | Double root $`u=1 \Rightarrow q^* = \frac{2}{3}`$ |
| **Classical RK3** | $`i[-L, L]`$ | $`\Theta(T^{-1/2})`$ | **$`\Theta(T^{-2/3})`$** | Strip $`(0,2)`$, Newton $`\Rightarrow q^* = \frac{3}{2}`$ |
| **Classical RK4** | $`i[-L, L]`$ | $`\Theta(T^{-1/3})`$ | **$`\Theta(T^{-2/3})`$** | Strip $`(0,3)`$, Newton $`\Rightarrow q^* = \frac{3}{2}`$ (11.3×) |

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

#### 5. Non-Smooth Step-Capping Cliff & Theoretical Tightening
![Non-Smooth Trade-Off and Tightening](paper/figures/fig5_nonsmooth_and_tightening.png)

#### 6. 4D Mode-Coupling Scaling, Tail Clipping & Anytime Mellin EG
![4D Mode-Coupling Scaling and Anytime Mellin](paper/figures/fig6_nonlinear_scaling_and_anytime.png)

| Explicit Global Nonlinear Game ($T = 512$) | Constant EG ($h=1/\sqrt{2}$) | Mellin $r=1$ EG ($T^{-4/3}$) | Hurwitz-Ref EG ($T^{-2}$) | Anchored EAG-V ($T^{-2}$) |
| :--- | :---: | :---: | :---: | :---: |
| **80D Proj-Rot ($R=0.10$, non-smooth kink)** | $3.568 \times 10^{-5}$ | **$1.393 \times 10^{-5}$** | $1.281 \times 10^{2}$ *(div.)* | $2.411 \times 10^{-5}$ |
| **80D Proj-Rot ($R=10.0$, linear regime)** | $8.606 \times 10^{-5}$ | $4.938 \times 10^{-5}$ | **$1.420 \times 10^{-5}$** | $2.775 \times 10^{-5}$ |
| **200D Pseudo-Huber Minimax ($\epsilon=0.05$)** | $1.195 \times 10^{-17}$ | **$1.037 \times 10^{-21}$** | $6.233 \times 10^{-7}$ | $3.188 \times 10^{-4}$ |
| **200D Log-Cosh Minimax ($\epsilon=0.05$)** | $1.700 \times 10^{-17}$ | **$1.318 \times 10^{-21}$** | $8.627 \times 10^{-7}$ | $4.981 \times 10^{-4}$ |
| **4D Permanently Coupled Cocoercive ($`\lVert z_0\rVert=4.95`$)** | $1.107 \times 10^{-3}$ | **$8.248 \times 10^{-4}$** | $5.328 \times 10^{0}$ *(div.)* | $1.080 \times 10^{-3}$ |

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

# 2. Run the full 207-check verification suite (includes Lean 4 compile & axiom audit)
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
python src/gap1_nonsmooth_stability.py
python src/gap2_nonlinear_frontier.py
python src/gap3_tight_bounds.py
python src/gap4_anytime_mellin.py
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
│   ├── main.pdf                      # Compiled 31-page publication-grade PDF
│   ├── main.tex                      # Self-contained LaTeX source (Tectonic & pdflatex compatible)
│   ├── references.bib                # Verified BibTeX bibliography (26 references)
│   └── figures/                      # 6 300-DPI figures embedded in main.pdf
├── lean/
│   ├── lean-toolchain                # leanprover/lean4:v4.37.1
│   └── MellinHedging.lean            # 24 machine-checked theorems (zero sorry, standard axioms)
├── src/
│   ├── mellin_theory.py              # Mellin integrals, global LPs, zero-log LBs, discrete schedules, RK3/RK4
│   ├── unanchored_eg_t2.py           # Sparse eigenvalue EAG roots, Hurwitz Reflection, bit-reversal ordering
│   ├── nonlinear_pep_analysis.py     # Dual PEP SDPs, 4D mode-coupling adversary, explicit global nonlinear games
│   ├── benchmarks.py                 # 400D bilinear games, 200D QPs, float64 stability, smooth nonlinear minimax
│   ├── gap1_nonsmooth_stability.py   # Non-smooth alpha_max Pareto trade-off, constrained LP, safeguarded fallback
│   ├── gap2_nonlinear_frontier.py    # 4D mode-coupling scaling (T=16..128), T=64 h_cap sweep, certified Dual PEP
│   ├── gap3_tight_bounds.py          # 3-part analytic dual LB, Arnoldi-minimax Hurwitz LP, tuned EAG-C(alpha)
│   ├── gap4_anytime_mellin.py        # Anytime doubling-trick Mellin r=1 EG spectral & empirical benchmarks
│   ├── make_figures.py               # Generates all 6 publication figures from results/*.json
│   └── verify_all.py                 # Single-command end-to-end verification (207 assertions + Lean audit)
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
