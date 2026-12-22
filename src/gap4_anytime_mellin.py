"""
Gap 4 Investigation: Practical Anytime / Unknown-Horizon Mellin Extragradient
-----------------------------------------------------------------------------
Designs, theoretically analyzes, and benchmarks a restartless Doubling-Trick Anytime
Mellin r=1 Extragradient schedule (Algorithm 3) that requires NO prior knowledge of horizon T:
  - Executes consecutive dyadic epochs of lengths B_m = B_0 * 2^m (m = 0, 1, 2, ...),
    each internally using the 3-line Mellin r=1 discrete quantile schedule ordered via
    Lebedev-Finogenov bit-reversal / balanced interleaving, with ZERO iterate resets.
  - Also compares geometric growth factor gamma = 1.5 vs gamma = 2.0.
  - Verifies:
      1. Per-block spectral non-expansiveness max_{s in H_1} |P_{B_m}(s)|^2 <= 1,
         yielding the rigorous anytime guarantee t^{4/3} V_{H_1}(t) <= C_any uniformly
         at BOTH epoch boundaries AND arbitrary mid-epoch steps up to t = 8192.
      2. Direct benchmarks vs Fixed-T Mellin r=1 EG and Constant EG (h = 1/sqrt(2)) on:
         (a) 400D ill-conditioned bilinear game (kappa = 10^4, t = 64..4096) + float64 stability,
         (b) 80D non-smooth projection-rotation (R = 0.10 and R = 0.25, t = 64..512),
         (c) 200D smooth Pseudo-Huber minimax (eps = 0.05, t = 64..512).
"""
import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mellin_theory import build_discrete_quantile_r1
from unanchored_eg_t2 import balanced_interleave_equal, lebedev_bitrev_order

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def build_anytime_mellin_r1_prefix(t_max, B0=32, gamma=2.0, ordering="bitrev",
                                   h0=0.80, h_min=2.4, lam=0.032):
    """
    Generate the first `t_max` steps of the horizon-free Anytime Mellin r=1 EG schedule.
    Notice: the first `t` steps are IDENTICAL for every t <= t_max (truly anytime!).
    """
    hs_all = []
    epoch_ends = []
    m = 0
    while len(hs_all) < t_max:
        Bm = int(round(B0 * (gamma ** m)))
        block = build_discrete_quantile_r1(Bm, h0=h0, h_min_long=h_min, frac_long=lam)
        if ordering == "bitrev":
            ab = lebedev_bitrev_order([(h, h) for h in block])
            block = [a for a, _ in ab]
        else:
            block = balanced_interleave_equal(block)
        hs_all.extend(block)
        epoch_ends.append(len(hs_all))
        m += 1
    return hs_all[:t_max], epoch_ends


def verify_anytime_spectral_H1():
    print("=== 1. SPECTRAL H_1 ANALYSIS OF ANYTIME DOUBLING-TRICK MELLIN r=1 EG ===")
    y_im = np.concatenate([np.geomspace(1e-7, 1e-2, 450), np.geomspace(1e-2, 1.0, 350)])
    th_arc = np.linspace(0.0, math.pi / 2.0, 200)
    S_H1 = np.concatenate([1j * y_im, np.exp(1j * th_arc)])
    log_s2 = 2.0 * np.log(np.abs(S_H1))

    # Check per-block non-expansiveness max_{s in H_1} |P_{B_m}(s)|^2!
    block_checks = []
    for Bm in [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]:
        blk = build_discrete_quantile_r1(Bm)
        logP = np.zeros(len(S_H1), dtype=np.float64)
        for h in blk:
            logP += 2.0 * np.log(np.maximum(np.abs(1.0 - h * S_H1 + (h * h) * (S_H1 * S_H1)), 1e-300))
        max_P2 = float(np.exp(np.max(logP)))
        v_block = float(np.exp(np.max(log_s2 + logP)))
        block_checks.append({
            "B_m": Bm, "max_P2_H1": max_P2, "V_H1": v_block, "B_43_V": v_block * (Bm ** (4.0 / 3.0))
        })
        print(f"  Block B={Bm:4d}: max|P_B(s)|^2 on H_1 = {max_P2:.6f} | B^(4/3)*V = {v_block*(Bm**(4/3)):.4f}")

    # Evaluate anytime prefix at BOTH epoch boundaries AND dyadic powers of 2 up to t = 8192!
    variants = {}
    for label, B0, gamma, ordering in [
        ("doubling_B32_bitrev", 32, 2.0, "bitrev"),
        ("doubling_B32_balanced", 32, 2.0, "balanced"),
        ("geom15_B32_bitrev", 32, 1.5, "bitrev"),
    ]:
        t_max = 8192
        hs_any, epoch_ends = build_anytime_mellin_r1_prefix(t_max, B0=B0, gamma=gamma, ordering=ordering)
        probe_ts = sorted(set([32, 64, 96, 128, 192, 224, 256, 384, 480, 512, 768, 992, 1024,
                               1536, 2016, 2048, 3072, 4064, 4096, 6144, 8160, 8192]
                              + [e for e in epoch_ends if e <= t_max]))
        probe_set = set(probe_ts)

        logP = np.zeros(len(S_H1), dtype=np.float64)
        max_prefix_amp = 1.0
        rows = []
        for t in range(1, t_max + 1):
            h = hs_any[t - 1]
            logP += 2.0 * np.log(np.maximum(np.abs(1.0 - h * S_H1 + (h * h) * (S_H1 * S_H1)), 1e-300))
            cur_amp = float(np.exp(0.5 * np.max(logP)))
            if cur_amp > max_prefix_amp:
                max_prefix_amp = cur_amp
            if t in probe_set:
                v_any = float(np.exp(np.max(log_s2 + logP)))
                rows.append({
                    "t": t,
                    "is_epoch_end": t in epoch_ends,
                    "V_H1_anytime": v_any,
                    "t_43_V_anytime": v_any * (t ** (4.0 / 3.0)),
                })

        # Compare against fixed-T Mellin and Constant EG at powers of 2
        pow2_rows = []
        for t in [64, 128, 256, 512, 1024, 2048, 4096, 8192]:
            r_any = [r for r in rows if r["t"] == t][0]
            hs_fix = build_discrete_quantile_r1(t)
            logP_f = np.zeros(len(S_H1), dtype=np.float64)
            for h in hs_fix:
                logP_f += 2.0 * np.log(np.maximum(np.abs(1.0 - h * S_H1 + (h * h) * (S_H1 * S_H1)), 1e-300))
            v_fix = float(np.exp(np.max(log_s2 + logP_f)))
            # Constant EG h = 1/sqrt(2)
            h_c = 1.0 / math.sqrt(2.0)
            v_const = float(np.exp(np.max(log_s2 + 2.0 * t * np.log(np.abs(1.0 - h_c * S_H1 + (h_c ** 2) * (S_H1 ** 2))))))
            pow2_rows.append({
                "t": t,
                "V_const": v_const,
                "V_fixed_mellin": v_fix,
                "V_anytime": r_any["V_H1_anytime"],
                "t43_fixed": v_fix * (t ** (4.0 / 3.0)),
                "t43_anytime": r_any["t_43_V_anytime"],
                "overhead_vs_fixed": r_any["V_H1_anytime"] / v_fix,
                "speedup_vs_const": v_const / r_any["V_H1_anytime"],
            })

        max_c43_all = max(r["t_43_V_anytime"] for r in rows)
        max_c43_ep = max(r["t_43_V_anytime"] for r in rows if r["is_epoch_end"])
        print(f"\n  --- Variant: {label} (max prefix |P| = {max_prefix_amp:.4f}, "
              f"max t^(4/3)V all={max_c43_all:.3f}, epoch_ends={max_c43_ep:.3f}) ---")
        for pr in pow2_rows:
            print(f"    t={pr['t']:4d}: Const={pr['V_const']:.3e} | Fixed={pr['V_fixed_mellin']:.3e} ({pr['t43_fixed']:.2f}) | "
                  f"Anytime={pr['V_anytime']:.3e} ({pr['t43_anytime']:.2f}) | "
                  f"ratio_to_fixed={pr['overhead_vs_fixed']:.2f}x | vs_const={pr['speedup_vs_const']:.2f}x")
        variants[label] = {
            "B0": B0, "gamma": gamma, "ordering": ordering,
            "max_prefix_amp": max_prefix_amp,
            "max_t43_all": max_c43_all,
            "max_t43_epoch_ends": max_c43_ep,
            "all_probes": rows,
            "pow2_comparison": pow2_rows,
        }
    return {"block_checks": block_checks, "variants": variants}


def benchmark_anytime_problems():
    print("\n=== 2. EMPIRICAL BENCHMARKS: ANYTIME vs FIXED-T MELLIN vs CONSTANT EG ===")
    from gap1_nonsmooth_stability import make_bilinear_400d, make_proj_rot_80d, make_pseudo_huber_200d

    def run_traj(F, z0, hs, checkpoints):
        z = z0.copy()
        max_norm = float(np.linalg.norm(z))
        out = {}
        cp_set = set(checkpoints)
        for t, h in enumerate(hs, start=1):
            g = F(z)
            zh = z - h * g
            gh = F(zh)
            z = z - h * gh
            nrm = float(np.linalg.norm(z))
            if nrm > max_norm:
                max_norm = nrm
            if t in cp_set:
                ge = F(z)
                out[t] = {"grad_sq": float(np.dot(ge, ge)), "max_norm": max_norm}
        return out

    # (A) 400D Bilinear Game kappa = 10^4 (t = 64..4096)
    F_bil, z0_bil = make_bilinear_400d(10000)
    cps_bil = [64, 128, 256, 512, 1024, 2048, 4096]
    hs_const_bil = [1.0 / math.sqrt(2.0)] * 4096
    hs_any2_bil, _ = build_anytime_mellin_r1_prefix(4096, B0=32, gamma=2.0, ordering="bitrev")
    hs_any15_bil, _ = build_anytime_mellin_r1_prefix(4096, B0=32, gamma=1.5, ordering="bitrev")

    res_const_bil = run_traj(F_bil, z0_bil, hs_const_bil, cps_bil)
    res_any2_bil = run_traj(F_bil, z0_bil, hs_any2_bil, cps_bil)
    res_any15_bil = run_traj(F_bil, z0_bil, hs_any15_bil, cps_bil)
    bil_rows = []
    print("\n  --- 400D Bilinear Game (kappa = 10^4) ---")
    for t in cps_bil:
        hs_fix = balanced_interleave_equal(build_discrete_quantile_r1(t))
        r_fix = run_traj(F_bil, z0_bil, hs_fix, [t])[t]
        hs_fix_br = [p[0] for p in lebedev_bitrev_order([(h, h) for h in build_discrete_quantile_r1(t)])]
        r_fix_br = run_traj(F_bil, z0_bil, hs_fix_br, [t])[t]
        row = {
            "t": t,
            "const_EG": res_const_bil[t]["grad_sq"],
            "fixed_mellin_r1": r_fix["grad_sq"],
            "fixed_max_norm": r_fix["max_norm"],
            "fixed_bitrev_mellin_r1": r_fix_br["grad_sq"],
            "fixed_bitrev_max_norm": r_fix_br["max_norm"],
            "anytime_doubling": res_any2_bil[t]["grad_sq"],
            "anytime_doubling_max_norm": res_any2_bil[t]["max_norm"],
            "anytime_geom15": res_any15_bil[t]["grad_sq"],
            "anytime_geom15_max_norm": res_any15_bil[t]["max_norm"],
        }
        bil_rows.append(row)
        print(f"    t={t:4d}: Const={row['const_EG']:.3e} | Fixed={row['fixed_mellin_r1']:.3e} | "
              f"Any(2x)={row['anytime_doubling']:.3e} (max||z||={row['anytime_doubling_max_norm']:.2f}) | "
              f"Any(1.5x)={row['anytime_geom15']:.3e} (max||z||={row['anytime_geom15_max_norm']:.2f})")

    # Fit log-log slopes on t in [256, 4096]
    ts_fit = np.array([r["t"] for r in bil_rows if r["t"] >= 256], dtype=float)
    bil_slopes = {}
    for k in ["const_EG", "fixed_mellin_r1", "anytime_doubling", "anytime_geom15"]:
        ys = np.array([r[k] for r in bil_rows if r["t"] >= 256], dtype=float)
        bil_slopes[k] = float(-np.polyfit(np.log(ts_fit), np.log(ys), 1)[0])
    print("    Slopes [256..4096]: " + ", ".join(f"{k}={v:.3f}" for k, v in bil_slopes.items()))

    # (B) 80D Non-Smooth Projection-Rotation (R = 0.10 and R = 0.25)
    cps_nl = [64, 128, 256, 512]
    hs_const_nl = [1.0 / math.sqrt(2.0)] * 512
    hs_any2_nl, _ = build_anytime_mellin_r1_prefix(512, B0=32, gamma=2.0, ordering="bitrev")
    hs_any15_nl, _ = build_anytime_mellin_r1_prefix(512, B0=32, gamma=1.5, ordering="bitrev")

    pr_out = {}
    for R_ball in [0.10, 0.25]:
        F_pr, z0_pr = make_proj_rot_80d(R_ball)
        rc = run_traj(F_pr, z0_pr, hs_const_nl, cps_nl)
        ra2 = run_traj(F_pr, z0_pr, hs_any2_nl, cps_nl)
        ra15 = run_traj(F_pr, z0_pr, hs_any15_nl, cps_nl)
        rows = []
        print(f"\n  --- 80D Non-Smooth Proj-Rot (R = {R_ball:.2f}) ---")
        for t in cps_nl:
            hs_fix = balanced_interleave_equal(build_discrete_quantile_r1(t))
            rf = run_traj(F_pr, z0_pr, hs_fix, [t])[t]
            row = {
                "t": t,
                "const_EG": rc[t]["grad_sq"],
                "fixed_mellin_r1": rf["grad_sq"],
                "anytime_doubling": ra2[t]["grad_sq"],
                "anytime_doubling_max_norm": ra2[t]["max_norm"],
                "anytime_geom15": ra15[t]["grad_sq"],
                "anytime_geom15_max_norm": ra15[t]["max_norm"],
            }
            rows.append(row)
            print(f"    t={t:3d}: Const={row['const_EG']:.3e} | Fixed={row['fixed_mellin_r1']:.3e} | "
                  f"Any(2x)={row['anytime_doubling']:.3e} (max||z||={row['anytime_doubling_max_norm']:.2f}) | "
                  f"Any(1.5x)={row['anytime_geom15']:.3e}")
        pr_out[f"R_{R_ball:.2f}"] = rows

    # (C) 200D Smooth Pseudo-Huber Minimax (eps = 0.05)
    F_ph, z0_ph = make_pseudo_huber_200d(0.05)
    rc_ph = run_traj(F_ph, z0_ph, hs_const_nl, cps_nl)
    ra2_ph = run_traj(F_ph, z0_ph, hs_any2_nl, cps_nl)
    ra15_ph = run_traj(F_ph, z0_ph, hs_any15_nl, cps_nl)
    ph_rows = []
    print("\n  --- 200D Smooth Pseudo-Huber Minimax (eps = 0.05) ---")
    for t in cps_nl:
        hs_fix = balanced_interleave_equal(build_discrete_quantile_r1(t))
        rf = run_traj(F_ph, z0_ph, hs_fix, [t])[t]
        row = {
            "t": t,
            "const_EG": rc_ph[t]["grad_sq"],
            "fixed_mellin_r1": rf["grad_sq"],
            "anytime_doubling": ra2_ph[t]["grad_sq"],
            "anytime_geom15": ra15_ph[t]["grad_sq"],
        }
        ph_rows.append(row)
        print(f"    t={t:3d}: Const={row['const_EG']:.3e} | Fixed={row['fixed_mellin_r1']:.3e} | "
              f"Any(2x)={row['anytime_doubling']:.3e} | Any(1.5x)={row['anytime_geom15']:.3e}")

    return {
        "bilinear_400d": {"rows": bil_rows, "slopes": bil_slopes},
        "proj_rot_80d": pr_out,
        "pseudo_huber_200d": ph_rows,
    }


if __name__ == "__main__":
    res = {
        "spectral_H1": verify_anytime_spectral_H1(),
        "benchmarks": benchmark_anytime_problems(),
    }
    out_path = os.path.join(RESULTS_DIR, "gap4_anytime_results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved Gap 4 anytime results to {out_path}")
