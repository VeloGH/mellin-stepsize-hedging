"""
Comprehensive Empirical Benchmarks for Mellin-Transform Stepsize Hedging:
  1. Large-scale ill-conditioned zero-sum bilinear matrix games (400D, kappa = 10^2, 10^3, 10^4)
  2. Convex-concave QP saddle-point problems (full monotone half-disk H_1 spectrum)
  3. Float64 numerical stability trajectory study (reversed vs random vs balanced vs Leja)
  4. Nonlinear smooth convex-concave minimax games (bilinear + Huber/log-cosh & regularized games)
"""
import json
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mellin_theory import build_discrete_quantile_r1, build_discrete_quantile_general_r
from unanchored_eg_t2 import (
    balanced_interleave_equal,
    balanced_interleave_pairs,
    eag_alphas_v,
    get_hurwitz_reflected_eag_schedule,
    greedy_leja_order,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_eg(F, z0, ab_pairs, record_traj=False):
    z = z0.copy()
    traj = [float(np.linalg.norm(z))] if record_traj else None
    max_norm = float(np.linalg.norm(z))
    for a, b in ab_pairs:
        g = F(z)
        zh = z - a * g
        gh = F(zh)
        z = z - b * gh
        nrm = float(np.linalg.norm(z))
        if nrm > max_norm:
            max_norm = nrm
        if record_traj:
            traj.append(nrm)
        if not np.isfinite(nrm) or nrm > 1e150:
            if record_traj:
                traj.extend([float("inf")] * (len(ab_pairs) + 1 - len(traj)))
            return float("inf"), float("inf"), traj
    g_end = F(z)
    return float(np.dot(g_end, g_end)), max_norm, traj


def run_eag_v(F, z0, T, record_traj=False):
    alphas = eag_alphas_v(T)
    z = z0.copy()
    traj = [float(np.linalg.norm(z))] if record_traj else None
    max_norm = float(np.linalg.norm(z))
    for k, ak in enumerate(alphas):
        bk = 1.0 / (k + 2.0)
        g = F(z)
        zh = z + bk * (z0 - z) - ak * g
        gh = F(zh)
        z = z + bk * (z0 - z) - ak * gh
        nrm = float(np.linalg.norm(z))
        if nrm > max_norm:
            max_norm = nrm
        if record_traj:
            traj.append(nrm)
    g_end = F(z)
    return float(np.dot(g_end, g_end)), max_norm, traj


def benchmark_1_bilinear_games():
    print("=== BENCHMARK 1: ILL-CONDITIONED ZERO-SUM BILINEAR MATRIX GAMES (400D) ===")
    n = 200
    rng = np.random.default_rng(12345)
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    z0_raw = rng.normal(size=2 * n)
    z0 = z0_raw / np.linalg.norm(z0_raw)

    # Precompute Hurwitz-Reflected schedules once for T <= 512
    ref_c05_cache = {}
    ref_v_cache = {}
    for T in [64, 128, 256, 512]:
        ref_c05_cache[T] = get_hurwitz_reflected_eag_schedule(T, variant="EAG-C05", leja=True)
        ref_v_cache[T] = get_hurwitz_reflected_eag_schedule(T, variant="EAG-V", leja=True)

    results = {}
    for kappa in [100, 1000, 10000]:
        sigmas = np.geomspace(1.0 / kappa, 1.0, n)
        A = (U * sigmas) @ V.T
        AT = A.T
        # F(x, y) = (A y, -A^T x), exact L = 1, z* = 0, ||z0 - z*|| = 1
        def F(z, A=A, AT=AT):
            return np.concatenate([A @ z[n:], -(AT @ z[:n])])

        print(f"\n  --- Bilinear Game kappa = {kappa} ---")
        rows = []
        for T in [64, 128, 256, 512, 1024, 2048, 4096]:
            ab_c707 = [(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))] * T
            ab_c09 = [(0.9, 0.9)] * T
            hs_m1 = balanced_interleave_equal(build_discrete_quantile_r1(T))
            ab_m1 = [(h, h) for h in hs_m1]
            a_m05 = build_discrete_quantile_general_r(T, r=0.5, a0=0.65, a_min_long=2.0, frac_long=0.028)
            ab_m05 = balanced_interleave_pairs([(a, 0.5 * a) for a in a_m05])

            v_c707, _, _ = run_eg(F, z0, ab_c707)
            v_c09, _, _ = run_eg(F, z0, ab_c09)
            v_m1, nm_m1, _ = run_eg(F, z0, ab_m1)
            v_m05, nm_m05, _ = run_eg(F, z0, ab_m05)
            v_eagv, _, _ = run_eag_v(F, z0, T)

            v_ref_c05 = None
            v_ref_v = None
            if T in ref_c05_cache:
                v_ref_c05, _, _ = run_eg(F, z0, ref_c05_cache[T])
                v_ref_v, _, _ = run_eg(F, z0, ref_v_cache[T])

            row = {
                "T": T, "const_0707": v_c707, "const_090": v_c09,
                "mellin_r1": v_m1, "mellin_r05": v_m05,
                "hurwitz_ref_EAG_C05": v_ref_c05, "hurwitz_ref_EAG_V": v_ref_v,
                "anchored_EAG_V": v_eagv,
                "mellin_r1_max_norm": nm_m1, "mellin_r05_max_norm": nm_m05
            }
            rows.append(row)
            ref_s = f"{v_ref_c05:.3e}" if v_ref_c05 is not None else "    ---  "
            print(f"    T={T:4d}: const(.71)={v_c707:.3e} | Mellin(r=1)={v_m1:.3e} | "
                  f"Mellin(r=.5)={v_m05:.3e} | HurwitzRef={ref_s} | EAG-V={v_eagv:.3e}")

        # Fit empirical log-log slopes on T in [256, 4096] (and [64, 512] for HurwitzRef)
        Ts_big = np.array([r["T"] for r in rows if r["T"] >= 256], dtype=float)
        slopes = {}
        for key in ["const_0707", "mellin_r1", "mellin_r05", "anchored_EAG_V"]:
            ys = np.array([r[key] for r in rows if r["T"] >= 256], dtype=float)
            slopes[key] = float(-np.polyfit(np.log(Ts_big), np.log(ys), 1)[0])
        Ts_ref = np.array([r["T"] for r in rows if r["T"] <= 512], dtype=float)
        ys_ref = np.array([r["hurwitz_ref_EAG_C05"] for r in rows if r["T"] <= 512], dtype=float)
        slopes["hurwitz_ref_EAG_C05"] = float(-np.polyfit(np.log(Ts_ref), np.log(ys_ref), 1)[0])
        print(f"    Empirical slopes (-d log||F||^2 / d log T): " +
              ", ".join(f"{k}={v:.3f}" for k, v in slopes.items()))
        results[str(kappa)] = {"rows": rows, "slopes": slopes}
    return results


def benchmark_2_qp_saddle_point():
    print("\n=== BENCHMARK 2: CONVEX-CONCAVE QP SADDLE POINT (FULL H_1 SPECTRUM, 200D) ===")
    # min_x max_y 0.5 x^T P x + x^T A y - 0.5 y^T Q y
    # Operator M = [[P, A], [-A^T, Q]], normalized so ||M||_2 = 1.
    # Contains BOTH pure-bilinear small eigenvalues AND strictly monotone components (Re(s) > 0)!
    n = 100
    rng = np.random.default_rng(777)
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    sig_A = np.geomspace(1e-3, 1.0, n)
    A = (U * sig_A) @ V.T
    # Add strictly monotone PSD P and Q with eigenvalues in [0, 0.5]
    eig_P = np.concatenate([np.zeros(n // 2), np.geomspace(1e-2, 0.5, n // 2)])
    eig_Q = np.concatenate([np.zeros(n // 2), np.geomspace(1e-2, 0.5, n // 2)])
    P = (U * eig_P) @ U.T
    Q = (V * eig_Q) @ V.T
    M = np.block([[P, A], [-A.T, Q]])
    L_norm = float(np.linalg.norm(M, 2))
    M = M / L_norm

    # Also test a STRICTLY MONOTONE QP (all eigenvalues Re(s) >= 0.05) to showcase Hurwitz Reflection beating EAG-V!
    eig_P2 = np.geomspace(0.05, 0.6, n)
    eig_Q2 = np.geomspace(0.05, 0.6, n)
    M_strict = np.block([[(U * eig_P2) @ U.T, A], [-A.T, (V * eig_Q2) @ V.T]])
    M_strict = M_strict / float(np.linalg.norm(M_strict, 2))

    z0 = rng.normal(size=2 * n); z0 /= np.linalg.norm(z0)
    out = {}
    for label, Mat in [("mixed_H1", M), ("strictly_monotone_H1", M_strict)]:
        F = lambda z, Mat=Mat: Mat @ z
        print(f"\n  --- QP Saddle Point ({label}) ---")
        rows = []
        for T in [64, 128, 256, 512]:
            ab_c = [(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))] * T
            ab_m1 = [(h, h) for h in balanced_interleave_equal(build_discrete_quantile_r1(T))]
            ab_ref = get_hurwitz_reflected_eag_schedule(T, variant="EAG-C05", leja=True)
            ab_ref_v = get_hurwitz_reflected_eag_schedule(T, variant="EAG-V", leja=True)
            v_c, _, _ = run_eg(F, z0, ab_c)
            v_m1, _, _ = run_eg(F, z0, ab_m1)
            v_ref, _, _ = run_eg(F, z0, ab_ref)
            v_refv, _, _ = run_eg(F, z0, ab_ref_v)
            v_eag, _, _ = run_eag_v(F, z0, T)
            rows.append({
                "T": T, "const_0707": v_c, "mellin_r1": v_m1,
                "hurwitz_ref_EAG_C05": v_ref, "hurwitz_ref_EAG_V": v_refv,
                "anchored_EAG_V": v_eag,
                "ref_over_eag_gain": v_eag / max(v_ref, 1e-300)
            })
            print(f"    T={T:3d}: const={v_c:.3e} | Mellin(r=1)={v_m1:.3e} | "
                  f"HurwitzRef={v_ref:.3e} | EAG-V={v_eag:.3e} | Ref-vs-EAG={v_eag/max(v_ref,1e-300):.2e}x")
        out[label] = rows
    return out


def benchmark_3_numerical_stability():
    print("\n=== BENCHMARK 3: FLOAT64 NUMERICAL STABILITY TRAJECTORIES (T=1024) ===")
    # Worst-case bilinear game kappa = 1000, n = 100
    n = 100
    rng = np.random.default_rng(55)
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A = (U * np.geomspace(1e-3, 1.0, n)) @ V.T
    AT = A.T
    F = lambda z: np.concatenate([A @ z[n:], -(AT @ z[:n])])
    z0 = rng.normal(size=2 * n); z0 /= np.linalg.norm(z0)

    T = 1024
    hs = build_discrete_quantile_r1(T)
    ab_asc = [(h, h) for h in sorted(hs)]
    ab_rev = [(h, h) for h in sorted(hs, reverse=True)]
    ab_rand = [(hs[i], hs[i]) for i in rng.permutation(T)]
    ab_bal = [(h, h) for h in balanced_interleave_equal(hs)]
    ab_leja = greedy_leja_order(ab_asc)

    out = {}
    for name, ab in [("ascending", ab_asc), ("reversed", ab_rev), ("random", ab_rand),
                     ("balanced", ab_bal), ("leja", ab_leja)]:
        v, max_n, traj = run_eg(F, z0, ab, record_traj=True)
        out[name] = {
            "final_grad_sq": v, "max_norm": max_n,
            "max_log10_norm": math.log10(max_n) if np.isfinite(max_n) and max_n > 0 else float("inf"),
            "traj": [float(x) if np.isfinite(x) else None for x in traj]
        }
        print(f"  {name:10s}: final ||F(z_T)||^2 = {v:.4e} | max ||z_t|| = {max_n:.3e} (log10={out[name]['max_log10_norm']:.2f})")
    return out


def benchmark_4_nonlinear_minimax():
    print("\n=== BENCHMARK 4: NONLINEAR SMOOTH CONVEX-CONCAVE MINIMAX (200D) ===")
    # f(x, y) = (1 - eps) x^T A y + eps * (sum (sqrt(x_i^2 + 1) - 1) - sum (sqrt(y_i^2 + 1) - 1))
    # Pseudo-Huber regularizer: grad is u / sqrt(u^2 + 1), strictly 1-Lipschitz and strictly monotone!
    n = 100
    rng = np.random.default_rng(999)
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A = (U * np.geomspace(1e-3, 1.0, n)) @ V.T
    AT = A.T
    z0 = rng.normal(size=2 * n); z0 = z0 / np.linalg.norm(z0) * 4.0

    out = {}
    for eps in [0.05, 0.25]:
        def F(z, ep=eps):
            x, y = z[:n], z[n:]
            gx = (1.0 - ep) * (A @ y) + ep * (x / np.sqrt(x * x + 1.0))
            gy = -(1.0 - ep) * (AT @ x) + ep * (y / np.sqrt(y * y + 1.0))
            return np.concatenate([gx, gy])
        print(f"\n  --- Nonlinear Pseudo-Huber Minimax (eps={eps}) ---")
        rows = []
        for T in [64, 128, 256, 512]:
            ab_c = [(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))] * T
            ab_m1 = [(h, h) for h in balanced_interleave_equal(build_discrete_quantile_r1(T))]
            ab_ref = get_hurwitz_reflected_eag_schedule(T, variant="EAG-C05", leja=True)
            v_c, _, _ = run_eg(F, z0, ab_c)
            v_m1, _, _ = run_eg(F, z0, ab_m1)
            v_ref, _, _ = run_eg(F, z0, ab_ref)
            v_eag, _, _ = run_eag_v(F, z0, T)
            rows.append({
                "T": T, "const_0707": v_c, "mellin_r1": v_m1,
                "hurwitz_ref_EAG_C05": v_ref, "anchored_EAG_V": v_eag
            })
            print(f"    T={T:3d}: const={v_c:.3e} | Mellin(r=1)={v_m1:.3e} | "
                  f"HurwitzRef={v_ref:.3e} | EAG-V={v_eag:.3e}")
        out[f"eps_{eps}"] = rows
    return out


if __name__ == "__main__":
    all_res = {
        "bilinear_games": benchmark_1_bilinear_games(),
        "qp_saddle_point": benchmark_2_qp_saddle_point(),
        "numerical_stability": benchmark_3_numerical_stability(),
        "nonlinear_minimax": benchmark_4_nonlinear_minimax(),
    }
    out_path = os.path.join(RESULTS_DIR, "benchmarks_results.json")
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"\nSaved all benchmark results to {out_path}")
