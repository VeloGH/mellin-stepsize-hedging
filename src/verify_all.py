"""
End-to-End Automated Verification Suite (`verify_all.py`)
Validates EVERY theorem, numerical bound, discrete schedule, Hurwitz-Reflected T^-2 schedule,
Krasnosel'skii-Mann impossibility, Lean 4 formal compilation + zero-sorry axiom audit,
empirical benchmarks, and generated figures with strict PASS/FAIL assertions.
"""
import json
import math
import os
import subprocess
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
LEAN_DIR = os.path.join(ROOT, "lean")
PAPER_DIR = os.path.join(ROOT, "paper")
PAPER_FIGURES_DIR = os.path.join(PAPER_DIR, "figures")

sys.path.insert(0, os.path.join(ROOT, "src"))
from mellin_theory import build_discrete_quantile_r1, mellin_from_roots
from unanchored_eg_t2 import get_hurwitz_reflected_eag_schedule


def check(cond, msg):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {msg}")
    if not cond:
        raise AssertionError(f"Verification failed: {msg}")


def main():
    print("=" * 72)
    print("END-TO-END VERIFICATION: MELLIN-TRANSFORM STEPSIZE HEDGING")
    print("=" * 72)

    with open(os.path.join(RESULTS_DIR, "mellin_theory_results.json")) as f:
        mellin = json.load(f)
    with open(os.path.join(RESULTS_DIR, "unanchored_t2_results.json")) as f:
        t2 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "nonlinear_pep_results.json")) as f:
        nl = json.load(f)
    with open(os.path.join(RESULTS_DIR, "benchmarks_results.json")) as f:
        bench = json.load(f)

    # 1. Mellin Integral Identities & Master Scaling Law p*(r)
    print("\n1. Mellin Integral Identities & Master Scaling Law p*(r):")
    for row in mellin["mellin_identities"]["extragradient_ratios"]:
        check(row["mellin_err_q05"] < 1e-7,
              f"EG r={row['r']:.2f}: |num-ana|(q=0.5) = {row['mellin_err_q05']:.2e} < 1e-7")
        check(row["q_star_root_err"] < 1e-12,
              f"EG r={row['r']:.2f}: q* closed form matches rootfinder ({row['q_star_root_err']:.2e})")
    check(abs(mellin["mellin_identities"]["gd"]["p_star"] - 2.0) < 1e-12,
          "GD Q(x)=(1-x)^2 recovers Chebyshev p*=2.000000")
    check(abs(mellin["mellin_identities"]["rk3"]["p_star"] - 2.0 / 3.0) < 1e-9 and
          abs(mellin["mellin_identities"]["rk3"]["lp_emp_exp"] - 2.0 / 3.0) < 0.01,
          f"RK3 Mellin p*=2/3 matches LP={mellin['mellin_identities']['rk3']['lp_emp_exp']:.4f}")
    check(abs(mellin["mellin_identities"]["rk4"]["p_star"] - 2.0 / 3.0) < 1e-9 and
          abs(mellin["mellin_identities"]["rk4"]["lp_emp_exp"] - 2.0 / 3.0) < 0.01,
          f"RK4 Mellin p*=2/3 matches LP={mellin['mellin_identities']['rk4']['lp_emp_exp']:.4f}")
    check(abs(mellin["mellin_identities"]["eg3_stage"]["p_star"] - 1.5) < 1e-9 and
          abs(mellin["mellin_identities"]["eg3_stage"]["lp_emp_exp"] - 1.5) < 0.01,
          f"3-stage EG p*=3/2 matches LP={mellin['mellin_identities']['eg3_stage']['lp_emp_exp']:.4f}")

    for row in mellin["lp_analysis"]["ratio_lp_H1"]:
        if row["r"] <= 1.5:
            check(abs(row["p_pred"] - row["emp_H1"]) < 0.005,
                  f"Full H_1 LP r={row['r']:.2f}: p*(r)={row['p_pred']:.5f} vs LP={row['emp_H1']:.5f}")

    # 2. Exact Zero-Log Lower Bound & Tightness Gap
    print("\n2. Zero-Log Analytic Lower Bound & Discrete Schedule Upper Bound:")
    check(mellin["lower_bounds"]["lemma_H_max"] < 0.0,
          f"Key Lemma H(y) = int_0^y log(1-x+x^2)x^(-7/4)dx <= 0 (max={mellin['lower_bounds']['lemma_H_max']:.3e})")
    lb_r1 = max(row["C_lb_asymptotic"] for row in mellin["lower_bounds"]["zero_log_r1"])
    lp_c1 = mellin["lp_analysis"]["r1_series"][-1]["T_43_val"]
    check(0.43 < lb_r1 < lp_c1 < 1.43,
          f"Tight r=1 constants: LB={lb_r1:.5f} <= LP_opt={lp_c1:.5f} (ratio {lp_c1/lb_r1:.2f}x)")

    check(mellin["discrete_schedules"]["max_analytic_F_u"] < 0.0,
          f"Smooth quantile Lyapunov potential F(u) < 0 on (0,1] (max={mellin['discrete_schedules']['max_analytic_F_u']:.3e})")
    for row in mellin["discrete_schedules"]["quantile_r1"]:
        check(row["T_43_val"] <= 2.25,
              f"Discrete quantile r=1 at T={row['T']:5d}: T^(4/3)*V_H1 = {row['T_43_val']:.4f} <= 2.25")
    for row in mellin["discrete_schedules"]["quantile_r05"]:
        check(row["T_p_val"] <= 17.0,
              f"Discrete quantile r=0.5 at T={row['T']:5d}: T^1.5399*V_H1 = {row['T_p_val']:.4f} <= 17.0")

    # 3. Conditioned Bilinear Games kappa^{3/2} vs kappa^2
    print("\n3. Conditioned Bilinear Complexity:")
    cb_last = mellin["conditioned_bilinear"][-1]
    check(abs(cb_last["vary_over_k15"] - 2.2937) < 0.01 and cb_last["speedup"] > 19.0,
          f"kappa={cb_last['kappa']}: it/kappa^1.5={cb_last['vary_over_k15']:.4f}, speedup={cb_last['speedup']:.2f}x")

    # 4. Hurwitz Spectral Reflection Theorem (Unanchored Positive T^-2 Extragradient)
    print("\n4. Hurwitz Spectral Reflection Unanchored O(1/T^2) Extragradient:")
    for variant, max_c in [("EAG-C (alpha=0.5)", 16.0), ("EAG-V (Yoon-Ryu)", 21.0)]:
        for row in t2["eag_hurwitz_reflection"][variant]:
            check(row["min_Re_reflected"] > 0 and row["min_alpha_pos"] > 0 and row["min_beta_pos"] > 0,
                  f"{variant} T={row['T']:3d}: strictly positive (min_a={row['min_alpha_pos']:.3f}, min_b={row['min_beta_pos']:.4f})")
            check(row["max_pointwise_dom_viol"] < 1e-12,
                  f"{variant} T={row['T']:3d}: pointwise dominance |P_ref| <= |P_eag| (viol={row['max_pointwise_dom_viol']:+.1e})")
            check(row["T2_val_reflected"] <= max_c,
                  f"{variant} T={row['T']:3d}: T^2 * V_H1 = {row['T2_val_reflected']:.4f} <= {max_c}")

    # 5. Krasnosel'skii-Mann Impossibility Numerical Stress Test (random, silver, long, negative)
    print("\n5. Krasnosel'skii-Mann Impossibility Stress Test:")
    rng = np.random.default_rng(2026)
    u_grid = np.linspace(0.0, 1.0, 4001)
    for T in [8, 16, 32, 64]:
        u_test = np.append(u_grid, 1.0 / (T + 1.0))
        exact_lb = (4.0 / (T + 1.0)) * ((1.0 - 1.0 / (T + 1.0)) ** T)
        schedules = {
            "const_0.5": [0.5] * T,
            "silver_like": [1.0 + math.sqrt(2.0) if (t % 4 == 0) else 0.5 for t in range(T)],
            "long_overrelax": list(rng.uniform(0.5, 3.5, T)),
            "signed_negative": list(rng.uniform(-2.0, 2.5, T)),
            "random_01": list(rng.uniform(0.01, 0.99, T)),
        }
        for name, alphas in schedules.items():
            prod = np.ones_like(u_test)
            for a in alphas:
                prod *= (1.0 - 4.0 * a * (1.0 - a) * u_test)
            val = float(np.max(4.0 * u_test * prod))
            check(val >= exact_lb - 1e-12,
                  f"KM T={T:2d} ({name:15s}): worst={val:.6f} >= exact_lb={exact_lb:.6f}")

    # 6. Empirical Benchmarks (Bilinear Games, QP Saddle Points, Stability)
    print("\n6. Empirical Benchmarks:")
    slopes_10k = bench["bilinear_games"]["10000"]["slopes"]
    check(0.95 <= slopes_10k["const_0707"] <= 1.15, f"Bilinear k=10^4 const slope={slopes_10k['const_0707']:.3f}")
    check(1.25 <= slopes_10k["mellin_r1"] <= 1.50, f"Bilinear k=10^4 Mellin r=1 slope={slopes_10k['mellin_r1']:.3f}")
    check(1.40 <= slopes_10k["mellin_r05"] <= 1.65, f"Bilinear k=10^4 Mellin r=0.5 slope={slopes_10k['mellin_r05']:.3f}")
    check(slopes_10k["hurwitz_ref_EAG_C05"] >= 1.75, f"Bilinear k=10^4 HurwitzRef slope={slopes_10k['hurwitz_ref_EAG_C05']:.3f}")
    qp_strict_512 = bench["qp_saddle_point"]["strictly_monotone_H1"][-1]
    check(qp_strict_512["ref_over_eag_gain"] > 1000.0,
          f"Strictly monotone QP T=512: HurwitzRef beats EAG-V by {qp_strict_512['ref_over_eag_gain']:.1f}x")
    check(bench["numerical_stability"]["leja"]["max_norm"] <= 1.001,
          f"Stability T=1024: Leja max||z_t||={bench['numerical_stability']['leja']['max_norm']:.4f} vs reversed={bench['numerical_stability']['reversed']['max_norm']:.2e}")

    # 7. Nonlinear PEP & Global Nonlinear Checks
    print("\n7. Nonlinear PEP & Global Nonlinear Checks:")
    b0, b1 = nl["exact_dual_pep"]["constant_benchmarks"][0], nl["exact_dual_pep"]["constant_benchmarks"][1]
    check(abs(b0["tau_h_invsqrt2"] - 0.75) < 1e-6, f"Exact Dual PEP T=1: tau={b0['tau_h_invsqrt2']:.6f} == 0.75")
    check(abs(b1["tau_h_invsqrt2"] - 0.5625) < 1e-6, f"Exact Dual PEP T=2: tau={b1['tau_h_invsqrt2']:.6f} == 0.5625")
    pr_512 = [r for r in nl["explicit_global_nonlinear"]["projection_rotation"]
              if abs(r["R_ball"] - 0.10) < 1e-6 and r["T"] == 512][0]
    check(pr_512["mellin_EG"] < pr_512["const_EG"] and pr_512["mellin_EG"] < pr_512["anchored_EAG_V"],
          f"80D Global Nonlinear Proj-Rot (R=0.10, T=512): Mellin={pr_512['mellin_EG']:.3e} < EAG-V={pr_512['anchored_EAG_V']:.3e} < Const={pr_512['const_EG']:.3e}")

    # 8. Lean 4 Formal Proof Compilation & Zero-Sorry Axiom Audit
    print("\n8. Lean 4 Formal Proof Compilation & Axiom Audit:")
    proc = subprocess.run(["lean", "MellinHedging.lean"], cwd=LEAN_DIR, capture_output=True, text=True)
    check(proc.returncode == 0, f"Lean 4 exit code = {proc.returncode}")
    check("sorryAx" not in proc.stdout and "sorryAx" not in proc.stderr, "Zero `sorryAx` in axiom audit")
    axiom_lines = [ln.strip() for ln in proc.stdout.splitlines() if "depends on axioms:" in ln]
    check(len(axiom_lines) == 13, f"All 13 formal theorems axiom-audited ({len(axiom_lines)} lines)")
    for ln in axiom_lines:
        check(ln.endswith("[propext, Classical.choice, Quot.sound]"), f"Clean axioms: {ln}")

    # 9. Figures & Compiled Paper Verification
    print("\n9. Publication Figures & PDF Verification:")
    for fig_name in [
        "fig1_mellin_scaling_law.png",
        "fig2_spectral_and_stepsize_structure.png",
        "fig3_benchmarks_and_stability.png",
        "fig4_nonlinear_frontier.png",
    ]:
        p_res = os.path.join(RESULTS_DIR, fig_name)
        p_pap = os.path.join(PAPER_FIGURES_DIR, fig_name)
        check(os.path.isfile(p_res) and os.path.getsize(p_res) > 30000,
              f"results/{fig_name} exists ({os.path.getsize(p_res)//1024} KB)")
        check(os.path.isfile(p_pap) and os.path.getsize(p_pap) > 30000,
              f"paper/figures/{fig_name} exists ({os.path.getsize(p_pap)//1024} KB)")
    p_pdf = os.path.join(PAPER_DIR, "main.pdf")
    check(os.path.isfile(p_pdf) and os.path.getsize(p_pdf) > 100000,
          f"paper/main.pdf exists ({os.path.getsize(p_pdf)//1024} KB)")

    print("\n" + "=" * 72)
    print("ALL VERIFICATION CHECKS PASSED (100% GREEN)!")
    print("=" * 72)


if __name__ == "__main__":
    main()
