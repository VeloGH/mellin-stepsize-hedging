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

    # Analytic zero-log lower bound curve 0.434 * T^{-4/3}
    ax2.loglog(Ts_lp, 0.43415 * (Ts_lp ** (-4.0 / 3.0)), "-.", color="#111827", lw=1.3,
               label=r"Zero-Log Lower Bound ($r=1$): $0.434\,T^{-4/3}$")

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


if __name__ == "__main__":
    mellin_data = load_json("mellin_theory_results.json")
    t2_data = load_json("unanchored_t2_results.json")
    nl_data = load_json("nonlinear_pep_results.json")
    bench_data = load_json("benchmarks_results.json")

    make_fig1(mellin_data, t2_data)
    make_fig2(mellin_data)
    make_fig3(bench_data)
    make_fig4(nl_data, bench_data)
    print("All 4 publication-quality figures generated successfully.")
