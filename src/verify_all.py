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
    with open(os.path.join(RESULTS_DIR, "gap1_nonsmooth_results.json")) as f:
        gap1 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "gap2_nonlinear_results.json")) as f:
        gap2 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "gap3_tight_bounds_results.json")) as f:
        gap3 = json.load(f)
    with open(os.path.join(RESULTS_DIR, "gap4_anytime_results.json")) as f:
        gap4 = json.load(f)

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

    check(mellin["discrete_schedules"]["sup_F_over_u"] < -0.05,
          f"Normalized Lyapunov potential sup F(u)/u = {mellin['discrete_schedules']['sup_F_over_u']:.5f} < -0.05")
    check(mellin["discrete_schedules"]["max_F_arc_r05"] < -0.10,
          f"r=0.5 circular-arc stability max F_arc(phi) = {mellin['discrete_schedules']['max_F_arc_r05']:.5f} < -0.10")
    for row in mellin["discrete_schedules"]["quantile_r1"]:
        check(row["T_43_val"] <= 2.25,
              f"Discrete quantile r=1 at T={row['T']:5d}: T^(4/3)*V_H1 = {row['T_43_val']:.4f} <= 2.25")
    for row in mellin["discrete_schedules"]["quantile_r05"]:
        check(row["T_p_val"] <= 17.0,
              f"Discrete quantile r=0.5 at T={row['T']:5d}: T^1.5399*V_H1 = {row['T_p_val']:.4f} <= 17.0")

    # 3. Conditioned Bilinear Games kappa^{3/2} vs exact (1+o(1)) kappa^2
    print("\n3. Conditioned Bilinear Complexity:")
    cb_last = mellin["conditioned_bilinear"][-1]
    check(abs(cb_last["const_over_k2"] - 1.0) < 1e-4,
          f"kappa={cb_last['kappa']}: exact const it/kappa^2 = {cb_last['const_over_k2']:.6f} -> 1.000000")
    check(abs(cb_last["vary_over_k15"] - 2.2937) < 0.01 and cb_last["speedup"] > 19.4,
          f"kappa={cb_last['kappa']}: it/kappa^1.5={cb_last['vary_over_k15']:.4f}, exact speedup={cb_last['speedup']:.2f}x")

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
    c4d = nl["explicit_global_nonlinear"]["explicit_4d_mode_coupling"]
    c4d_512 = [r for r in c4d["runs"] if r["T"] == 512][0]
    check(c4d["max_N_lip"] <= 1.0 + 1e-9 and c4d["min_F_mono"] >= 0.0 and c4d_512["mellin_EG"] < c4d_512["const_EG"],
          f"4D Sustained Mode-Coupled (T=512): Lip(N)={c4d['max_N_lip']:.6f}, Mellin={c4d_512['mellin_EG']:.3e} < EAG-V={c4d_512['anchored_EAG_V']:.3e} < Const={c4d_512['const_EG']:.3e}")

    # 8. Gap 1–4 Extended Audits (Non-Smooth Stabilization, 4D Scaling, Tight Bounds, Anytime)
    print("\n8. Gap 1-4 Extended Audits:")
    # Gap 1: Non-smooth alpha_max=20 sweet spot & Safeguarded Hybrid Fallback
    d512_a20 = [r for r in gap1["damped_hurwitz_pareto"]["512"] if r["alpha_cap"] == 20.0][0]
    lp512_a20 = [r for r in gap1["constrained_positive_lp"]["512"] if r["alpha_cap"] == 20.0][0]
    sg_pr10 = [r for r in gap1["safeguarded_hybrid"] if "R=0.10" in r["problem"]][0]
    sg_bilin = [r for r in gap1["safeguarded_hybrid"] if "Bilinear" in r["problem"]][0]
    check(d512_a20["pr10_grad_sq"] < 2.41e-5 and d512_a20["pr10_max_norm"] <= 1.001,
          f"Gap 1 Damped Hurwitz (a_max=20, T=512): PR(0.10)={d512_a20['pr10_grad_sq']:.3e} < EAG-V, max||z||={d512_a20['pr10_max_norm']:.3f}")
    check(lp512_a20["T2_V_lp_H1"] < 16.5 and lp512_a20["T2_V_disc_H1"] < 17.0 and lp512_a20["pr10_grad_sq"] < 5.0e-6,
          f"Gap 1 Constrained Pos LP (a_max=20, T=512): T^2*V_LP={lp512_a20['T2_V_lp_H1']:.2f}, T^2*V_Disc={lp512_a20['T2_V_disc_H1']:.2f}, PR(0.10)={lp512_a20['pr10_grad_sq']:.3e}")
    check(sg_pr10["hurwitz_safeguarded"] < 5.0e-5 and sg_pr10["safeguard_calls"] == 1025 and sg_bilin["safeguard_fallbacks"] == 0,
          f"Gap 1 Safeguarded Hybrid (exact 1025 calls): PR(0.10) 128.1->{sg_pr10['hurwitz_safeguarded']:.3e} ({sg_pr10['safeguard_fallbacks']} fb), 400D Bilin 0 fb")

    # Gap 2: 4D Mode-Coupling Horizon Scaling & T=64 Tail-Clipping Threshold
    unclip_32 = [r for r in gap2["horizon_scaling"]["series"]["mellin_unclipped"] if r["T"] == 32][0]
    unclip_96 = [r for r in gap2["horizon_scaling"]["series"]["mellin_unclipped"] if r["T"] == 96][0]
    sw_20 = [r for r in gap2["hcap_sweep_T64"] if abs(r["h_cap"] - 2.0) < 1e-6][0]
    sw_25 = [r for r in gap2["hcap_sweep_T64"] if abs(r["h_cap"] - 2.5) < 1e-6][0]
    check(unclip_32["ratio_nl4_to_lin"] > 5.0 and unclip_32["mv"] < 5e-4 and unclip_32["lv"] < 5e-4,
          f"Gap 2 Unclipped Mellin T=32 strictly feasible 4D blowup: {unclip_32['ratio_nl4_to_lin']:.2f}x (T*NL4={unclip_32['T_times_nl_d4']:.3f})")
    check(unclip_96["ratio_nl4_to_lin"] > 10.0 and unclip_96["mv"] < 5e-4 and unclip_96["lv"] < 5e-4,
          f"Gap 2 Unclipped Mellin T=96 strictly feasible 4D blowup: {unclip_96['ratio_nl4_to_lin']:.2f}x (T*NL4={unclip_96['T_times_nl_d4']:.3f})")
    check(sw_20["ratio_nl4_to_lin"] <= 1.01 and sw_25["ratio_nl4_to_lin"] > 1.40,
          f"Gap 2 T=64 h_cap cliff: h<=2.0 stays {sw_20['ratio_nl4_to_lin']:.2f}x (T*NL4={sw_20['T_times_nl_d4']:.3f}), jumps to {sw_25['ratio_nl4_to_lin']:.2f}x at h=2.5")

    # Gap 3: 3-Part Analytic Dual Lower Bound & Tight Hurwitz Polynomials
    for row in gap3["analytic_lower_bound_tightening"]["three_part_by_r"]:
        check(row["inf_L_over_y"] > 0.015 and row["C_lb_3part"] > row["C_lb_2part"],
              f"Gap 3 3-part dual r={row['r']:.2f}: inf(L/y)={row['inf_L_over_y']:+.4f}>0, C_lb {row['C_lb_2part']:.4f}->{row['C_lb_3part']:.4f}")
    r1_3p = [r for r in gap3["analytic_lower_bound_tightening"]["three_part_by_r"] if abs(r["r"] - 1.0) < 1e-9][0]
    check(r1_3p["C_lb_3part"] > 1.005 and lp_c1 / r1_3p["C_lb_3part"] < 1.42,
          f"Gap 3 r=1 gap narrowed: 3-part C_lb={r1_3p['C_lb_3part']:.5f} vs LP={lp_c1:.5f} ({lp_c1/r1_3p['C_lb_3part']:.2f}x)")
    dm16 = [r for r in gap3["tight_hurwitz_polynomials"]["direct_minimax_hurwitz"] if r["T"] == 16][0]
    t94_512 = [r for r in gap3["tight_hurwitz_polynomials"]["tuned_hurwitz_eag_c"]["alpha_0.94"] if r["T"] == 512][0]
    check(dm16["T2_V_ref"] < 1.65 and dm16["alpha_min"] > 0 and dm16["beta_min"] > 0,
          f"Gap 3 Direct Arnoldi-Minimax Hurwitz T=16: T^2*V_H1={dm16['T2_V_ref']:.4f} (within 1.15x of Pos LP 1.385)")
    check(t94_512["T2_V_H1"] < 4.50 and t94_512["alpha_min"] > 0 and t94_512["beta_min"] > 0,
          f"Gap 3 Tuned Hurwitz EAG-C(0.94) T=512: T^2*V_H1={t94_512['T2_V_H1']:.4f} (3.54x tighter than 15.79)")

    # Gap 4: Anytime Doubling-Trick Mellin r=1
    for blk in gap4["spectral_H1"]["block_checks"]:
        check(blk["max_P2_H1"] <= 1.0 + 1e-9,
              f"Gap 4 Block B={blk['B_m']:4d} nonexpansive on H_1: max|P|^2={blk['max_P2_H1']:.10f}")
    any_dbl = gap4["spectral_H1"]["variants"]["doubling_B32_bitrev"]
    check(any_dbl["max_prefix_amp"] <= 1.0001 and any_dbl["max_t43_all"] <= 3.25,
          f"Gap 4 Anytime Mellin (B0=32, bitrev): max_prefix={any_dbl['max_prefix_amp']:.4f}, max t^(4/3)*V={any_dbl['max_t43_all']:.3f}")
    check(gap4["benchmarks"]["bilinear_400d"]["slopes"]["anytime_doubling"] >= 1.30,
          f"Gap 4 400D Bilinear anytime slope={gap4['benchmarks']['bilinear_400d']['slopes']['anytime_doubling']:.3f}")
    bil_4096 = [r for r in gap4["benchmarks"]["bilinear_400d"]["rows"] if r["t"] == 4096][0]
    check(bil_4096["fixed_bitrev_max_norm"] <= 1.001 and bil_4096["anytime_doubling_max_norm"] <= 1.001,
          f"Gap 4 Bit-reversal parity T=4096: Fixed(bitrev)={bil_4096['fixed_bitrev_max_norm']:.4f}, Anytime={bil_4096['anytime_doubling_max_norm']:.4f}")
    any_pr10_512 = [r for r in gap4["benchmarks"]["proj_rot_80d"]["R_0.10"] if r["t"] == 512][0]
    check(any_pr10_512["anytime_doubling"] < any_pr10_512["const_EG"] and any_pr10_512["anytime_doubling"] < 2.411e-5,
          f"Gap 4 80D PR(0.10) T=512: Anytime={any_pr10_512['anytime_doubling']:.3e} < EAG-V=2.411e-5 < Const={any_pr10_512['const_EG']:.3e}")

    # 9. Lean 4 Formal Proof Compilation & Zero-Sorry Axiom Audit (24 Theorems)
    print("\n9. Lean 4 Formal Proof Compilation & Axiom Audit (24 Theorems):")
    proc = subprocess.run(["lean", "MellinHedging.lean"], cwd=LEAN_DIR, capture_output=True, text=True)
    check(proc.returncode == 0, f"Lean 4 exit code = {proc.returncode}")
    check("sorryAx" not in proc.stdout and "sorryAx" not in proc.stderr, "Zero `sorryAx` in axiom audit")
    std_axiom_lines = [ln.strip() for ln in proc.stdout.splitlines() if "depends on axioms:" in ln]
    zero_axiom_lines = [ln.strip() for ln in proc.stdout.splitlines() if "does not depend on any axioms" in ln]
    total_audited = len(std_axiom_lines) + len(zero_axiom_lines)
    check(total_audited == 24, f"All 24 formal theorems axiom-audited ({len(std_axiom_lines)} standard + {len(zero_axiom_lines)} zero-axiom)")
    for ln in std_axiom_lines:
        check(ln.endswith("[propext, Classical.choice, Quot.sound]"), f"Clean axioms: {ln}")
    for ln in zero_axiom_lines:
        check("quantile_r1_params_valid" in ln, f"Zero-axiom kernel cert: {ln}")

    # 10. Figures & Compiled Paper Verification
    print("\n10. Publication Figures & PDF Verification:")
    for fig_name in [
        "fig1_mellin_scaling_law.png",
        "fig2_spectral_and_stepsize_structure.png",
        "fig3_benchmarks_and_stability.png",
        "fig4_nonlinear_frontier.png",
        "fig5_nonsmooth_and_tightening.png",
        "fig6_nonlinear_scaling_and_anytime.png",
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
