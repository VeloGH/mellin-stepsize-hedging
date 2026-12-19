"""
Generate 4 publication-quality 300-DPI figures summarizing the Mellin-Transform
Theory of Stepsize Hedging, saving to both `results/` and `paper/figures/`.
"""
import json
import math
import os
import shutil
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mellin_theory import build_discrete_quantile_r1

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
PAPER_FIGURES_DIR = os.path.join(ROOT, "paper", "figures")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "legend.fontsize": 9.2,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def load_json(name):
    with open(os.path.join(RESULTS_DIR, name), "r") as f:
        return json.load(f)


def save_fig(fig, filename):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(PAPER_FIGURES_DIR, exist_ok=True)
    p1 = os.path.join(RESULTS_DIR, filename)
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    shutil.copy2(p1, os.path.join(PAPER_FIGURES_DIR, filename))
    plt.close(fig)
    print(f"Saved {filename} -> {p1} and paper/figures/")


# ---------------------------------------------------------------------------
# Figure 1: Master Scaling Law p*(r) + Worst-Case Convergence Rates on H_1
# ---------------------------------------------------------------------------
def make_fig1(mellin_data, t2_data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))

    # Left panel: Master curve p*(r) = 2 - (4/pi) arcsin(sqrt(r)/2)
    r_dense = np.linspace(0.001, 2.0, 400)
    p_dense = 2.0 - (4.0 / math.pi) * np.arcsin(np.sqrt(r_dense) / 2.0)
    ax1.plot(r_dense, p_dense, color="#1D4ED8", lw=2.6, label=r"Theory: $p^*(r) = 2 - \frac{4}{\pi}\arcsin(\sqrt{r}/2)$")

    # Empirical LP points on full H_1
    ratio_lp = mellin_data["lp_analysis"]["ratio_lp_H1"]
    rs_emp = [row["r"] for row in ratio_lp]
    ps_emp = [row["emp_H1"] for row in ratio_lp]
    ax1.scatter(rs_emp, ps_emp, color="#DC2626", s=58, zorder=5, edgecolor="white", lw=0.8,
                label=r"Empirical Global LP on $\mathcal{H}_1$")

    # Highlight landmark points
    ax1.scatter([0.0], [2.0], color="#059669", marker="D", s=65, zorder=6)
    ax1.annotate(r"GD / Chebyshev ($r\to 0$, $p^*=2$)", xy=(0.02, 1.99), xytext=(0.22, 1.94),
                 fontsize=8.8, arrowprops=dict(arrowstyle="->", color="#059669", lw=1.0), color="#065F46")

    ax1.scatter([1.0], [4.0 / 3.0], color="#7C3AED", marker="*", s=160, zorder=7)
    ax1.annotate(r"Equal-Stepsize EG ($r=1$, $p^*=\mathbf{4/3}$)", xy=(1.0, 4.0 / 3.0), xytext=(0.82, 1.56),
                 fontsize=9.2, fontweight="bold", arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.2), color="#5B21B6")

    ax1.scatter([2.0], [1.0], color="#D97706", marker="X", s=85, zorder=6)
    ax1.annotate(r"Heun RK2 Phase Transition ($r=2$, $p^*=1$)", xy=(2.0, 1.0), xytext=(0.82, 1.09),
                 fontsize=8.8, arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.0), color="#92400E")

    # Reference lines for 3-stage EG and RK3/RK4 in inset note
    ax1.axhline(1.0, color="#6B7280", ls=":", lw=1.2, label=r"Constant EG / KM Barrier ($p=1$)")
    ax1.set_xlim(-0.06, 2.08)
    ax1.set_ylim(0.92, 2.08)
    ax1.set_xlabel(r"Update-to-Extrapolation Ratio $r = \beta_t / \alpha_t$")
    ax1.set_ylabel(r"Exact Minimax Convergence Exponent $p^*$")
    ax1.set_title("(a) Universal Mellin Scaling Law on Monotone Half-Disk")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.94)

    # Right panel: Worst-case residual ||F(z_T)||^2 on H_1 vs T
    r1_lp = mellin_data["lp_analysis"]["r1_series"]
    Ts_lp = np.array([x["T"] for x in r1_lp if x["T"] >= 32])
    V_const = np.array([x["const_val"] for x in r1_lp if x["T"] >= 32])
    V_lp_r1 = np.array([x["val"] for x in r1_lp if x["T"] >= 32])

    q_r1 = mellin_data["discrete_schedules"]["quantile_r1"]
    Ts_q1 = np.array([x["T"] for x in q_r1 if x["T"] <= 16384])
    V_q1 = np.array([x["val_H1"] for x in q_r1 if x["T"] <= 16384])

    q_r05 = mellin_data["discrete_schedules"]["quantile_r05"]
    Ts_q05 = np.array([x["T"] for x in q_r05])
    V_q05 = np.array([x["val_H1"] for x in q_r05])

    ref_c05 = t2_data["eag_hurwitz_reflection"]["EAG-C (alpha=0.5)"]
    Ts_ref = np.array([x["T"] for x in ref_c05 if x["T"] >= 16])
    V_ref = np.array([x["val_H1_reflected"] for x in ref_c05 if x["T"] >= 16])

    pos_lp = t2_data["unconstrained_lp"]
    Ts_plp = np.array([x["T"] for x in pos_lp if x["T"] >= 16])
    V_plp = np.array([x["val"] for x in pos_lp if x["T"] >= 16])

    ax2.loglog(Ts_lp, V_const, "o-", color="#6B7280", lw=2.0, ms=4.5, label=r"Constant EG: $\Theta(T^{-1})$")
    ax2.loglog(Ts_q1, V_q1, "s-", color="#7C3AED", lw=2.2, ms=4.5, label=r"Discrete Mellin EG ($r=1$): $\leq 2.19\,T^{-4/3}$")
    ax2.loglog(Ts_lp, V_lp_r1, "--", color="#4C1D95", lw=1.6, label=r"LP Optimal ($r=1$): $1.421\,T^{-4/3}$")
    ax2.loglog(Ts_q05, V_q05, "^-", color="#0D9488", lw=2.0, ms=4.5, label=r"Discrete Mellin EG ($r=0.5$): $O(T^{-1.54})$")
    ax2.loglog(Ts_ref, V_ref, "D-", color="#DC2626", lw=2.2, ms=4.8, label=r"Hurwitz-Reflected EAG ($\alpha_t,\beta_t>0$): $O(T^{-2})$")
    ax2.loglog(Ts_plp, V_plp, ":", color="#991B1B", lw=1.8, label=r"Positive Unconstrained LP: $\approx 1.38\,T^{-2}$")

    # Tightened 3-part analytic zero-log lower bound curve 1.010 * T^{-4/3}
    ax2.loglog(Ts_lp, 1.01034 * (Ts_lp ** (-4.0 / 3.0)), "-.", color="#111827", lw=1.3,
               label=r"3-Part Zero-Log Lower Bound ($r=1$): $1.010\,T^{-4/3}$")

    ax2.set_xlabel(r"Iterations $T$")
    ax2.set_ylabel(r"Worst-Case $\sup_{s\in\mathcal{H}_1} |s P_T(s)|^2$")
    ax2.set_title(r"(b) Minimax Worst-Case Residual on $\mathcal{H}_1$")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.3)

    fig.tight_layout()
    save_fig(fig, "fig1_mellin_scaling_law.png")


# ---------------------------------------------------------------------------
# Figure 2: Spectral Equioscillation Envelope & Optimal Stepsize Power Law
# ---------------------------------------------------------------------------
def make_fig2(mellin_data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9))

    # Left: Spectral envelope u * prod |1 - h^2 u + h^4 u^2| at T = 1024
    T = 1024
    u = np.geomspace(1e-6, 1.0, 2000)
    # Constant h = 1/sqrt(2) and optimal constant h = 0.99
    env_c707 = u * ((1.0 - 0.5 * u + 0.25 * u * u) ** T)
    # Optimal constant for T=1024 is c ~ 0.99
    c_opt = 0.985
    env_copt = u * ((1.0 - c_opt * u + (c_opt * u) ** 2) ** T)
    # Discrete quantile Mellin r=1
    hs_q = build_discrete_quantile_r1(T)
    log_q = np.log(u)
    for h in hs_q:
        x = (h * h) * u
        log_q = log_q + np.log(1.0 - x + x * x)
    env_q = np.exp(log_q)

    # LP optimal continuous measure at T=1024
    lp_1024 = [row for row in mellin_data["lp_analysis"]["r1_series"] if row["T"] == 1024][0]
    log_lp = np.log(u)
    for h_val, w_val in lp_1024["primal_support"]:
        x = (h_val * h_val) * u
        log_lp = log_lp + (T * w_val) * np.log(1.0 - x + x * x)
    env_lp = np.exp(log_lp)

    ax1.loglog(u, env_c707, color="#9CA3AF", lw=2.0, ls="--", label=r"Constant EG ($h=1/\sqrt{2}$): peak $7.2\times 10^{-4}$")
    ax1.loglog(u, env_copt, color="#4B5563", lw=2.0, label=r"Best Constant EG ($h=0.992$): peak $3.6\times 10^{-4}$")
    ax1.loglog(u, env_q, color="#7C3AED", lw=2.2, label=r"Discrete Mellin EG ($r=1$): peak $2.0\times 10^{-4}$")
    ax1.loglog(u, env_lp, color="#DC2626", lw=1.8, ls="-.", label=r"LP Optimal Equioscillation: peak $1.38\times 10^{-4}$")
    ax1.set_ylim(1e-7, 3e-3)
    ax1.set_xlim(1e-6, 1.1)
    ax1.set_xlabel(r"Squared Eigenvalue Frequency $u = \omega^2 \in (0, 1]$")
    ax1.set_ylabel(r"Spectral Residual $u \prod_{t=0}^{T-1}(1 - h_t^2 u + h_t^4 u^2)$")
    ax1.set_title(r"(a) Spectral Hedging Equioscillation at $T = 1024$")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.5)

    # Right: Optimal multi-scale stepsize distribution at T=4096 & T=16384 confirming h^{-3/2} power law
    lp_16384 = [row for row in mellin_data["lp_analysis"]["r1_series"] if row["T"] == 16384][0]
    supp = lp_16384["primal_support"]
    # Group nearby grid atoms into clean clusters for visual clarity
    h_long = [h for h, w in supp if h > 1.5]
    w_long = [w * 16384 for h, w in supp if h > 1.5]
    # Also plot discrete quantile schedule stepsizes at T=16384
    hs_16k = [h for h in build_discrete_quantile_r1(16384) if h > 1.5]
    # Empirical complementary CDF P(H >= h) * T = rank!
    hs_sorted = np.sort(hs_16k)[::-1]
    ranks = np.arange(1, len(hs_sorted) + 1)

    # LP CCDF for long steps
    supp_long = sorted([(h, w * 16384) for h, w in supp if h > 1.5], reverse=True)
    lp_h = np.array([x[0] for x in supp_long])
    lp_ccdf = np.cumsum([x[1] for x in supp_long])

    ax2.loglog(hs_sorted, ranks, color="#7C3AED", lw=2.4, label=r"Discrete Quantile Tail Count $N(H \geq h)$")
    ax2.loglog(lp_h, lp_ccdf, "o-", color="#DC2626", ms=4.5, lw=1.8, label=r"Global LP Tail Count ($T=16384$)")
    h_ref = np.geomspace(2.5, 130.0, 100)
    ax2.loglog(h_ref, 1950.0 * (h_ref ** (-1.5)), "--", color="#111827", lw=1.6,
               label=r"Exact Mellin Tail Law $\propto h^{-2q^*} = h^{-3/2}$")
    ax2.set_xlabel(r"Long Stepsize $h_t > 1/L$")
    ax2.set_ylabel(r"Number of Steps with $H \geq h$ (at $T = 16384$)")
    ax2.set_title(r"(b) Self-Similar $h^{-3/2}$ Power-Law Stepsize Tail")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.8)

    fig.tight_layout()
    save_fig(fig, "fig2_spectral_and_stepsize_structure.png")


# ---------------------------------------------------------------------------
# Figure 3: Benchmarks (400D Bilinear Game, 200D QP, & Float64 Stability)
# ---------------------------------------------------------------------------
def make_fig3(bench_data):
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.7))

    # Panel (a): 400D Bilinear Game kappa = 10000
    rows_b = bench_data["bilinear_games"]["10000"]["rows"]
    slopes_b = bench_data["bilinear_games"]["10000"]["slopes"]
    Ts = np.array([r["T"] for r in rows_b])
    axes[0].loglog(Ts, [r["const_0707"] for r in rows_b], "o-", color="#6B7280", lw=2.0, ms=4.5,
                   label=f"Const EG (slope {slopes_b['const_0707']:.2f})")
    axes[0].loglog(Ts, [r["mellin_r1"] for r in rows_b], "s-", color="#7C3AED", lw=2.2, ms=4.5,
                   label=f"Mellin $r=1$ (slope {slopes_b['mellin_r1']:.2f})")
    axes[0].loglog(Ts, [r["mellin_r05"] for r in rows_b], "^-", color="#0D9488", lw=2.0, ms=4.5,
                   label=f"Mellin $r=0.5$ (slope {slopes_b['mellin_r05']:.2f})")
    Ts_ref = np.array([r["T"] for r in rows_b if r["hurwitz_ref_EAG_C05"] is not None])
    axes[0].loglog(Ts_ref, [r["hurwitz_ref_EAG_C05"] for r in rows_b if r["hurwitz_ref_EAG_C05"] is not None],
                   "D-", color="#DC2626", lw=2.2, ms=5.0,
                   label=f"Hurwitz-Ref EG (slope {slopes_b['hurwitz_ref_EAG_C05']:.2f})")
    axes[0].loglog(Ts, [r["anchored_EAG_V"] for r in rows_b], "x--", color="#2563EB", lw=1.8, ms=5.5,
                   label=f"Anchored EAG-V (slope {slopes_b['anchored_EAG_V']:.2f})")
    axes[0].set_xlabel(r"Iterations $T$")
    axes[0].set_ylabel(r"Last-Iterate $\|F(z_T)\|^2$")
    axes[0].set_title(r"(a) 400D Bilinear Game ($\kappa=10^4$)")
    axes[0].legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92)

    # Panel (b): 200D Strictly Monotone QP Saddle Point (Hurwitz Reflection vs Anchored EAG!)
    rows_qp = bench_data["qp_saddle_point"]["strictly_monotone_H1"]
    Ts_qp = np.array([r["T"] for r in rows_qp])
    axes[1].semilogy(Ts_qp, [r["anchored_EAG_V"] for r in rows_qp], "x--", color="#2563EB", lw=2.0, ms=6.0,
                     label=r"Anchored EAG-V (capped at $O(T^{-2})$)")
    axes[1].semilogy(Ts_qp, [r["hurwitz_ref_EAG_C05"] for r in rows_qp], "D-", color="#DC2626", lw=2.2, ms=5.2,
                     label=r"Hurwitz-Ref EG (3340$\times$ better at $T=512$)")
    axes[1].semilogy(Ts_qp, [r["const_0707"] for r in rows_qp], "o-", color="#6B7280", lw=1.8, ms=4.5,
                     label="Const EG ($h=1/\\sqrt{2}$)")
    axes[1].semilogy(Ts_qp, [r["mellin_r1"] for r in rows_qp], "s-", color="#7C3AED", lw=2.2, ms=4.8,
                     label=r"Mellin $r=1$ ($3500\times$ over Const)")
    axes[1].set_xlabel(r"Iterations $T$")
    axes[1].set_ylabel(r"Last-Iterate $\|F(z_T)\|^2$")
    axes[1].set_title(r"(b) 200D Strictly Monotone QP on $\mathcal{H}_1$")
    axes[1].legend(loc="lower left", fontsize=8.0, frameon=True, framealpha=0.92)

    # Panel (c): Numerical stability trajectory at T=1024
    stab = bench_data["numerical_stability"]
    t_ax = np.arange(1025)
    for key, lbl, col, ls in [
        ("reversed", "Reversed (long first: $10^{39}$ blowup)", "#DC2626", "-"),
        ("ascending", "Ascending (long last: suffix $10^{23}$)", "#F59E0B", "--"),
        ("random", "Random permutation ($\\max=1.15$)", "#0D9488", "-."),
        ("balanced", "Balanced van der Corput ($\\max=5.68$)", "#7C3AED", "-"),
        ("leja", "Greedy Leja ($\\max=1.00$)", "#1D4ED8", ":"),
    ]:
        tr = np.array([x if (x is not None and x > 0) else np.nan for x in stab[key]["traj"]], dtype=float)
        axes[2].plot(t_ax, np.log10(np.maximum(tr, 1e-16)), color=col, ls=ls, lw=2.0, label=lbl)
    axes[2].set_ylim(-2.5, 42)
    axes[2].set_xlabel(r"Iteration $t$ (at $T = 1024$)")
    axes[2].set_ylabel(r"$\log_{10}(\|z_t - z^*\| / \|z_0 - z^*\|)$")
    axes[2].set_title(r"(c) Float64 Stability vs Step Permutation")
    axes[2].legend(loc="upper left", fontsize=7.9, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig3_benchmarks_and_stability.png")


# ---------------------------------------------------------------------------
# Figure 4: Nonlinear Frontier (4D Mode-Coupling PEP & Global Nonlinear Games)
# ---------------------------------------------------------------------------
def make_fig4(nl_data, bench_data):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9))

    # Left: 4D Pairwise PEP Mode-Coupling Trajectory (T=16, 1-long hl=2.0 at t=7)
    demo = nl_data["primal_mode_coupling"]["traj_4d_demo"]
    ts = np.arange(len(demo["norms_z"]))
    ax1.plot(ts, demo["norms_z"], "o-", color="#1D4ED8", lw=2.2, ms=5.0, label=r"Iterate distance $\|z_t - z^*\|$")
    ax1.plot(ts, demo["norms_g"], "s-", color="#DC2626", lw=2.2, ms=5.0, label=r"Operator residual $\|F(z_t)\|$")
    ax1.plot(ts, demo["ratios_gz"], "^--", color="#059669", lw=2.0, ms=5.0, label=r"Effective frequency $\|F(z_t)\|/\|z_t\|$")
    ax1.axvline(demo["long_step_t"], color="#7C3AED", ls=":", lw=2.0, label=r"Long step $h_7 = 2.0$ (4D mode transfer)")
    ax1.axvspan(6.8, 8.2, color="#EDE9FE", alpha=0.6)
    ax1.set_xlabel(r"Iteration $t$")
    ax1.set_ylabel("Magnitude / Effective Frequency")
    ax1.set_title(r"(a) 4D Pairwise-PEP Nonlinear Mode Coupling ($h_7=2.0$)")
    ax1.legend(loc="upper right", fontsize=8.5, frameon=True, framealpha=0.92)

    # Right: Explicit Globally Monotone 1-Lipschitz Nonlinear Benchmarks (80D Proj-Rot & 200D Pseudo-Huber)
    pr_rows = [r for r in nl_data["explicit_global_nonlinear"]["projection_rotation"] if abs(r["R_ball"] - 0.10) < 1e-6]
    Ts_pr = np.array([r["T"] for r in pr_rows])
    ax2.loglog(Ts_pr, [r["const_EG"] for r in pr_rows], "o--", color="#6B7280", lw=2.0, ms=5.5,
               label="Proj-Rot 80D ($R=0.10$): Const EG")
    ax2.loglog(Ts_pr, [r["mellin_EG"] for r in pr_rows], "s-", color="#7C3AED", lw=2.4, ms=5.8,
               label="Proj-Rot 80D ($R=0.10$): Mellin $r=1$ EG")
    ax2.loglog(Ts_pr, [r["anchored_EAG_V"] for r in pr_rows], "x:", color="#2563EB", lw=2.0, ms=6.0,
               label="Proj-Rot 80D ($R=0.10$): Anchored EAG-V")

    ph_rows = bench_data["nonlinear_minimax"]["eps_0.05"]
    Ts_ph = np.array([r["T"] for r in ph_rows])
    ax2.loglog(Ts_ph, [r["const_0707"] for r in ph_rows], "^--", color="#D97706", lw=1.8, ms=5.0,
               label=r"Pseudo-Huber 200D ($\epsilon=0.05$): Const EG")
    ax2.loglog(Ts_ph, [r["mellin_r1"] for r in ph_rows], "D-", color="#059669", lw=2.2, ms=5.2,
               label=r"Pseudo-Huber 200D ($\epsilon=0.05$): Mellin $r=1$ EG")

    ax2.set_xlabel(r"Iterations $T$")
    ax2.set_ylabel(r"Last-Iterate $\|F(z_T)\|^2$")
    ax2.set_title("(b) Explicit Global Nonlinear Monotone 1-Lipschitz Games")
    ax2.legend(loc="lower left", fontsize=7.9, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig4_nonlinear_frontier.png")


# ---------------------------------------------------------------------------
# Figure 5: Non-Smooth alpha_max Trade-Off (Gap 1) & Tighter Bounds (Gap 3)
# ---------------------------------------------------------------------------
def make_fig5(gap1_data, gap3_data, t2_data):
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # Panel (a): Gap 1 alpha_max Pareto trade-off at T = 512
    ax1 = axes[0]
    d512 = gap1_data["damped_hurwitz_pareto"]["512"]
    lp512 = gap1_data["constrained_positive_lp"]["512"]

    caps_d = np.array([r["actual_alpha_max"] for r in d512])
    t2v_d = np.array([r["T2_V_H1"] for r in d512])
    pr10_d = np.array([r["pr10_grad_sq"] for r in d512])

    caps_lp = np.array([r["actual_alpha_max"] for r in lp512 if r["alpha_cap"] is not None])
    t2v_lp = np.array([r["T2_V_lp_H1"] for r in lp512 if r["alpha_cap"] is not None])
    pr10_lp = np.array([r["pr10_grad_sq"] for r in lp512 if r["alpha_cap"] is not None])

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)

    l1, = ax1.loglog(caps_d, t2v_d, "o-", color="#1D4ED8", lw=2.0, ms=4.5, label=r"Damped Hurwitz $T^2 V_{\mathcal{H}_1}$")
    l2, = ax1.loglog(caps_lp, t2v_lp, "s--", color="#0D9488", lw=2.0, ms=4.5, label=r"Constr. Pos. LP $T^2 V_{\mathcal{H}_1}$")
    l3, = ax1_r.loglog(caps_d, pr10_d, "D-", color="#DC2626", lw=2.0, ms=4.5, label=r"Damped: 80D PR($0.10$) $\|F\|^2$")
    l4, = ax1_r.loglog(caps_lp, pr10_lp, "^:", color="#D97706", lw=2.0, ms=5.0, label=r"Constr. LP: 80D PR($0.10$) $\|F\|^2$")
    ax1_r.axhline(1.393e-5, color="#7C3AED", ls="-.", lw=1.3, alpha=0.85)
    ax1.axvline(20.0, color="#DC2626", ls=":", lw=1.6, alpha=0.8)
    ax1.axvspan(20.0, 6000.0, color="#FEE2E2", alpha=0.35)
    ax1.annotate(r"Cliff $\alpha_{\max}\approx 20$", xy=(20.0, 260.0), xytext=(55.0, 950.0),
                 fontsize=8.3, fontweight="bold", color="#991B1B",
                 arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.0))

    ax1.set_ylim(0.15, 6000.0)
    ax1_r.set_ylim(1e-7, 1e5)
    ax1.set_xlabel(r"Step Cap $\alpha_{\max}$ (at $T = 512$)")
    ax1.set_ylabel(r"Linear Minimax Constant $T^2 V_{\mathcal{H}_1}$", color="#1D4ED8")
    ax1_r.set_ylabel(r"80D Non-Smooth PR($0.10$) $\|F(z_T)\|^2$", color="#DC2626")
    ax1.set_title(r"(a) Non-Smooth Cliff vs. Linear Rate ($T=512$)")
    lines = [l1, l2, l3, l4]
    ax1_r.legend(lines, [l.get_label() for l in lines], loc="lower right", fontsize=7.4, frameon=True, framealpha=0.96)

    # Panel (b): Gap 3a Three-Part vs Two-Part Analytic Zero-Log Lower Bound across r
    ax2 = axes[1]
    tp = gap3_data["analytic_lower_bound_tightening"]["three_part_by_r"]
    rs = np.array([r["r"] for r in tp])
    c2 = np.array([r["C_lb_2part"] for r in tp])
    c3 = np.array([r["C_lb_3part"] for r in tp])

    ax2.semilogy(rs, c2, "o--", color="#6B7280", lw=2.0, ms=5.0, label=r"2-Part Dual Measure $C_{\mathrm{lb}}^{(2)}(r)$")
    ax2.semilogy(rs, c3, "s-", color="#7C3AED", lw=2.4, ms=5.5, label=r"3-Part Dual Measure $C_{\mathrm{lb}}^{(3)}(r)$ (New)")
    ax2.scatter([1.0], [1.42060], color="#DC2626", marker="*", s=150, zorder=6, label=r"LP Optimum $C^*(1) = 1.421$")
    ax2.annotate(r"$r=1$: $0.434 \to 1.010$" "\n" r"($3.27\times \to 1.41\times$ gap)",
                 xy=(1.0, 1.010), xytext=(0.33, 2.35),
                 fontsize=8.3, fontweight="bold", color="#5B21B6",
                 arrowprops=dict(arrowstyle="->", color="#7C3AED", lw=1.1))
    ax2.set_xlabel(r"Update-to-Extrapolation Ratio $r = \beta_t / \alpha_t$")
    ax2.set_ylabel(r"Analytic Lower Bound Constant $C_{\mathrm{lb}}(r)$")
    ax2.set_title(r"(b) Three-Part Analytic Dual Tightening")
    ax2.legend(loc="lower right", fontsize=8.0, frameon=True, framealpha=0.94)

    # Panel (c): Gap 3b Narrowing the Hurwitz Extremal Gap on H_1
    ax3 = axes[2]
    dm = gap3_data["tight_hurwitz_polynomials"]["direct_minimax_hurwitz"]
    tuned = gap3_data["tight_hurwitz_polynomials"]["tuned_hurwitz_eag_c"]
    pos_lp = t2_data["unconstrained_lp"]

    ax3.semilogx([r["T"] for r in tuned["alpha_0.50"]], [r["T2_V_H1"] for r in tuned["alpha_0.50"]],
                 "o-", color="#9CA3AF", lw=2.0, ms=4.5, label=r"Refl. EAG-C($0.50$): $15.79$")
    ax3.semilogx([r["T"] for r in tuned["alpha_0.75"]], [r["T2_V_H1"] for r in tuned["alpha_0.75"]],
                 "^-", color="#D97706", lw=1.9, ms=4.5, label=r"Refl. EAG-C($0.75$): $7.02$")
    ax3.semilogx([r["T"] for r in tuned["alpha_0.94"]], [r["T2_V_H1"] for r in tuned["alpha_0.94"]],
                 "D-", color="#DC2626", lw=2.3, ms=5.0, label=r"Tuned EAG-C($0.94$): $4.47$ ($3.5\times$)")
    ax3.semilogx([r["T"] for r in dm], [r["T2_V_ref"] for r in dm],
                 "s-", color="#7C3AED", lw=2.4, ms=5.5, label=r"Arnoldi-Minimax Hurwitz ($1.60$ @ $T{=}16$)")
    ax3.semilogx([r["T"] for r in pos_lp if r["T"] >= 4], [r["T2_val"] for r in pos_lp if r["T"] >= 4],
                 ":", color="#111827", lw=2.0, label=r"Unconstrained Pos. LP ($1.385$)")
    ax3.set_xlabel(r"Iterations $T$")
    ax3.set_ylabel(r"Normalized Constant $T^2 V_{\mathcal{H}_1}(T)$")
    ax3.set_title(r"(c) Narrowing Hurwitz $O(T^{-2})$ Constant on $\mathcal{H}_1$")
    ax3.set_ylim(0.0, 17.5)
    ax3.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig5_nonsmooth_and_tightening.png")


# ---------------------------------------------------------------------------
# Figure 6: 4D Mode-Coupling Scaling & Clipping (Gap 2) + Anytime Mellin (Gap 4)
# ---------------------------------------------------------------------------
def make_fig6(gap2_data, gap4_data):
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8))

    # Panel (a): Gap 2 Horizon scaling of T * NL4 across T = 16..128
    ax1 = axes[0]
    ser = gap2_data["horizon_scaling"]["series"]
    for key, lbl, col, mk, ls in [
        ("mellin_unclipped", r"Mellin $r=1$ Unclipped (up to $10.3\times$)", "#DC2626", "D", "-"),
        ("const_0707", r"Constant EG ($h=1/\sqrt{2}$)", "#6B7280", "o", "--"),
        ("mellin_cap_2.5", r"Mellin Clipped ($h_{\max}=2.5$)", "#D97706", "^", "-."),
        ("mellin_cap_1.5", r"Mellin Clipped ($h_{\max}=1.5$)", "#059669", "s", "-"),
    ]:
        rows = ser[key]
        ts = np.array([r["T"] for r in rows])
        tnl = np.array([r["T_times_nl_d4"] for r in rows])
        ax1.plot(ts, tnl, marker=mk, ls=ls, color=col, lw=2.1, ms=5.2, label=lbl)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([16, 32, 64, 128])
    ax1.get_xaxis().set_major_formatter(plt.ScalarFormatter())
    ax1.set_ylim(0.2, 4.7)
    ax1.set_xlabel(r"Iterations $T$")
    ax1.set_ylabel(r"Normalized 4D Pairwise-PEP $T \cdot \mathrm{NL}_4(T)$")
    ax1.set_title(r"(a) 4D Mode-Coupling Horizon Scaling")
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.93)

    # Panel (b): Gap 2 T=64 h_cap trade-off sweep (V_lin vs NL4)
    ax2 = axes[1]
    sw = gap2_data["hcap_sweep_T64"]
    caps = np.array([r["actual_h_max"] for r in sw])
    vlin = np.array([r["lin_worst"] * 64.0 for r in sw])
    vnl4 = np.array([r["T_times_nl_d4"] for r in sw])

    ax2.plot(caps, vlin, "o--", color="#1D4ED8", lw=2.2, ms=5.2, label=r"Linear Worst-Case $T \cdot V_{\mathrm{lin}}$")
    ax2.plot(caps, vnl4, "s-", color="#DC2626", lw=2.4, ms=5.5, label=r"4D Pairwise-PEP $T \cdot \mathrm{NL}_4$")
    ax2.axhline(0.7417, color="#6B7280", ls=":", lw=1.5, label=r"Constant EG ($h=1/\sqrt{2}$): $0.742$")
    ax2.axvline(2.0, color="#059669", ls="-.", lw=1.4, alpha=0.85)
    ax2.annotate("Clipped sweet spot\n" + r"$h_{\max}\approx 1.75\mathrm{-}2.0$",
                 xy=(2.0, 0.501), xytext=(0.92, 0.66),
                 fontsize=8.2, fontweight="bold", color="#065F46",
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1))
    ax2.set_xlabel(r"Stepsize Cap $h_{\max}$ (at $T = 64$)")
    ax2.set_ylabel(r"Normalized Worst-Case $64 \cdot V(64)$")
    ax2.set_title(r"(b) Tail-Clipping Threshold at $T = 64$")
    ax2.legend(loc="lower left", fontsize=7.8, frameon=True, framealpha=0.93)

    # Panel (c): Gap 4 Anytime Doubling-Trick Mellin vs Fixed-T Mellin vs Constant EG
    ax3 = axes[2]
    b400 = gap4_data["benchmarks"]["bilinear_400d"]["rows"]
    sl400 = gap4_data["benchmarks"]["bilinear_400d"]["slopes"]
    ts_b = np.array([r["t"] for r in b400])
    ax3.loglog(ts_b, [r["const_EG"] for r in b400], "o--", color="#6B7280", lw=1.9, ms=4.5,
               label=f"400D Bilin: Const EG (slope {sl400['const_EG']:.2f})")
    ax3.loglog(ts_b, [r["anytime_doubling"] for r in b400], "D-", color="#DC2626", lw=2.3, ms=5.0,
               label=f"400D Bilin: Anytime Mellin ({sl400['anytime_doubling']:.2f})")
    ax3.loglog(ts_b, [r["fixed_mellin_r1"] for r in b400], "s-", color="#7C3AED", lw=2.0, ms=4.5,
               label=f"400D Bilin: Fixed-$T$ Mellin ({sl400['fixed_mellin_r1']:.2f})")

    pr10 = gap4_data["benchmarks"]["proj_rot_80d"]["R_0.10"]
    ts_pr = np.array([r["t"] for r in pr10])
    ax3.loglog(ts_pr, [r["const_EG"] for r in pr10], "^:", color="#9CA3AF", lw=1.7, ms=4.8,
               label=r"80D PR($0.10$): Const EG")
    ax3.loglog(ts_pr, [r["anytime_doubling"] for r in pr10], "v-", color="#059669", lw=2.1, ms=5.0,
               label=r"80D PR($0.10$): Anytime Mellin")
    ax3.loglog(ts_pr, [r["fixed_mellin_r1"] for r in pr10], "x-.", color="#0D9488", lw=1.7, ms=5.2,
               label=r"80D PR($0.10$): Fixed-$T$ Mellin")

    ax3.set_xlabel(r"Iterations $t$ (Unknown Horizon)")
    ax3.set_ylabel(r"Last-Iterate $\|F(z_t)\|^2$")
    ax3.set_title(r"(c) Anytime Doubling-Trick Mellin ($r=1$)")
    ax3.legend(loc="lower left", fontsize=7.3, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig6_nonlinear_scaling_and_anytime.png")


if __name__ == "__main__":
    mellin_data = load_json("mellin_theory_results.json")
    t2_data = load_json("unanchored_t2_results.json")
    nl_data = load_json("nonlinear_pep_results.json")
    bench_data = load_json("benchmarks_results.json")
    gap1_data = load_json("gap1_nonsmooth_results.json")
    gap2_data = load_json("gap2_nonlinear_results.json")
    gap3_data = load_json("gap3_tight_bounds_results.json")
    gap4_data = load_json("gap4_anytime_results.json")

    make_fig1(mellin_data, t2_data)
    make_fig2(mellin_data)
    make_fig3(bench_data)
    make_fig4(nl_data, bench_data)
    make_fig5(gap1_data, gap3_data, t2_data)
    make_fig6(gap2_data, gap4_data)
    print("All 6 publication-quality figures generated successfully.")
