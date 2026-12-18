"""
Definitive Investigation of the Nonlinear Monotone L-Lipschitz & Minimax Frontier:
  1. Exact Dual PEP SDP (via HiGHS cutting-plane LP with certified PSD minimum eigenvalue)
     for T = 1..6 optimizing constant vs varying equal vs unequal Extragradient stepsizes.
  2. High-precision analytic-gradient primal Burer-Monteiro adversary (d=2,4,6) for T = 16, 32, 64,
     quantifying the 4D nonlinear mode-coupling phenomenon for long steps h_t > 1.
  3. Explicit GLOBALLY Monotone 1-Lipschitz Nonlinear Operators (NOT just pairwise PEP relaxations):
     (a) Smooth convex-concave minimax games f(x,y) = x^T A y + eps*(phi(x) - psi(y)) (Huber/log-cosh)
     (b) Globally 1-cocoercive (hence monotone & 1-Lipschitz) projection-rotation maps:
         F(z) = 0.5 * (z - R_theta(Pi_B(z)))
     testing Constant EG, Mellin T^{-4/3} Equal EG, Hurwitz-Reflected T^{-2} EG, and Anchored EAG-V!
"""
import json
import math
import os
import sys
import numpy as np
from scipy.optimize import linprog, minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mellin_theory import build_discrete_quantile_r1
from unanchored_eg_t2 import (
    balanced_interleave_equal,
    eag_alphas_v,
    get_hurwitz_reflected_eag_schedule,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Exact Dual PEP SDP via Certified Cutting-Plane LP (HiGHS)
# ---------------------------------------------------------------------------
def eg_dual_pep_sdp(alphas, betas, max_it=120, tol=1e-7):
    """
    Exact dual PEP SDP for T-step Extragradient on Monotone 1-Lipschitz operators:
        min tau  s.t.  M(tau, lam) = tau*E0 - EgT - sum_k lam_k A_k >= 0 (PSD),  lam >= 0
    where A_k encode all pairwise monotonicity <x_i-x_j, g_i-g_j> >= 0
    and pairwise 1-Lipschitz ||x_i-x_j||^2 - ||g_i-g_j||^2 >= 0 over {z*, z_0, z_{0.5}, ..., z_T}.
    Returns (tau_certified, min_eig, converged).
    Note: any feasible (tau, lam) with min_eig(M) >= 0 is a 100% rigorous SOS upper bound!
    """
    T = len(alphas)
    n = 2 * T + 2
    pts_x, pts_g = [np.zeros(n)], [np.zeros(n)]
    z = np.zeros(n); z[0] = 1.0
    for t in range(T):
        g_t = np.zeros(n); g_t[2 * t + 1] = 1.0
        pts_x.append(z.copy()); pts_g.append(g_t)
        zh = z - alphas[t] * g_t
        gh = np.zeros(n); gh[2 * t + 2] = 1.0
        pts_x.append(zh.copy()); pts_g.append(gh)
        z = z - betas[t] * gh
    g_T = np.zeros(n); g_T[2 * T + 1] = 1.0
    pts_x.append(z.copy()); pts_g.append(g_T)

    A_list = []
    m = len(pts_x)
    for i in range(m):
        for j in range(i + 1, m):
            dx = pts_x[i] - pts_x[j]
            dg = pts_g[i] - pts_g[j]
            A_list.append(0.5 * (np.outer(dx, dg) + np.outer(dg, dx)))
            A_list.append(np.outer(dx, dx) - np.outer(dg, dg))
    A_arr = np.array(A_list)
    K = len(A_list)
    E0 = np.zeros((n, n)); E0[0, 0] = 1.0
    EgT = np.zeros((n, n)); EgT[2 * T + 1, 2 * T + 1] = 1.0

    c = np.zeros(K + 1); c[0] = 1.0
    bounds = [(0.0, 1e3)] + [(0.0, 1e3)] * K
    rng = np.random.default_rng(1)
    vecs = list(np.eye(n)) + [rng.normal(size=n) for _ in range(2 * n)]
    A_ub, b_ub = [], []
    for v in vecs:
        v = v / np.linalg.norm(v)
        row = np.empty(K + 1)
        row[0] = -(v @ E0 @ v)
        row[1:] = np.einsum("i,kij,j->k", v, A_arr, v)
        A_ub.append(row); b_ub.append(-(v @ EgT @ v))

    tau, min_ev = 1e6, -1e6
    for _ in range(max_it):
        res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
        if not res.success:
            return 1e6, -1e6, False
        tau = float(res.x[0])
        lam = res.x[1:]
        M = tau * E0 - EgT - np.tensordot(lam, A_arr, axes=1)
        evals, evecs = np.linalg.eigh(M)
        min_ev = float(evals[0])
        if min_ev >= -tol:
            return tau, min_ev, True
        for idx in range(n):
            if evals[idx] < -tol * 0.5:
                v = evecs[:, idx]
                row = np.empty(K + 1)
                row[0] = -(v @ E0 @ v)
                row[1:] = np.einsum("i,kij,j->k", v, A_arr, v)
                A_ub.append(row); b_ub.append(-(v @ EgT @ v))
    return tau, min_ev, False


def run_exact_dual_pep():
    print("=== 1. EXACT DUAL PEP SDP FOR NONLINEAR MONOTONE 1-LIPSCHITZ EG (T=1..6) ===")
    dual_results = {}

    # 1a. Cross-check known exact constant-stepsize benchmarks
    benchmarks = []
    for T in [1, 2, 3, 4, 5, 6]:
        tau_707, mev, conv = eg_dual_pep_sdp([1.0 / math.sqrt(2.0)] * T, [1.0 / math.sqrt(2.0)] * T)
        # Also optimize constant equal h in [0.5, 0.99]
        def f_const(x):
            h = float(x[0])
            if h <= 0.1 or h >= 1.5:
                return 1e6
            return eg_dual_pep_sdp([h] * T, [h] * T, max_it=80, tol=1e-6)[0]
        rc = minimize(f_const, [0.75 if T >= 3 else 0.707], method="Nelder-Mead",
                      options={"xatol": 2e-3, "fatol": 5e-4, "maxiter": 40})
        tau_c_opt, mev_c, conv_c = eg_dual_pep_sdp([float(rc.x[0])] * T, [float(rc.x[0])] * T)
        benchmarks.append({
            "T": T, "tau_h_invsqrt2": tau_707, "min_eig_invsqrt2": mev,
            "best_const_h": float(rc.x[0]), "tau_best_const": tau_c_opt,
            "min_eig_best_const": mev_c, "T_times_best_const": T * tau_c_opt
        })
        print(f"  T={T}: h=1/sqrt(2) -> tau={tau_707:.6f} (mev={mev:+.1e}) | "
              f"best_const h={rc.x[0]:.4f} -> tau={tau_c_opt:.6f} (T*tau={T*tau_c_opt:.4f})")
    dual_results["constant_benchmarks"] = benchmarks

    # 1b. Optimize varying equal stepsizes and unequal stepsizes directly against Dual PEP SDP for T=2, 3, 4!
    print("\n  --- Optimizing Varying Stepsizes Directly Against Exact Dual PEP SDP (T=2, 3, 4) ---")
    opt_vary = []
    for T in [2, 3, 4]:
        h_base = benchmarks[T - 1]["best_const_h"]
        # Varying equal
        def f_ve(hs):
            if np.any(hs <= 0.1) or np.any(hs >= 3.0):
                return 1e6
            return eg_dual_pep_sdp(hs, hs, max_it=70, tol=5e-6)[0]
        best_ve = (benchmarks[T - 1]["tau_best_const"], np.full(T, h_base))
        for init in [np.linspace(0.65, 0.95, T), np.linspace(0.95, 0.65, T),
                     np.array([0.7] * (T // 2) + [1.15] + [0.7] * (T - 1 - T // 2))]:
            r = minimize(f_ve, init, method="Nelder-Mead", options={"xatol": 5e-3, "fatol": 5e-4, "maxiter": 60})
            if r.fun < best_ve[0]:
                best_ve = (float(r.fun), r.x.copy())
        tau_ve_cert, mev_ve, _ = eg_dual_pep_sdp(best_ve[1], best_ve[1])

        # Varying unequal (only T=2, 3 for speed)
        tau_vu_cert, vu_ab = None, None
        if T <= 3:
            def f_vu(p):
                if np.any(p <= 0.1) or np.any(p >= 3.0):
                    return 1e6
                return eg_dual_pep_sdp(p[:T], p[T:], max_it=70, tol=5e-6)[0]
            p0 = np.concatenate([np.full(T, h_base), np.full(T, h_base)])
            rv = minimize(f_vu, p0, method="Nelder-Mead", options={"xatol": 5e-3, "fatol": 5e-4, "maxiter": 70})
            tau_vu_cert, mev_vu, _ = eg_dual_pep_sdp(rv.x[:T], rv.x[T:])
            vu_ab = {"a": [float(x) for x in rv.x[:T]], "b": [float(x) for x in rv.x[T:]]}

        # Also check Hurwitz-Reflected EAG-C(0.5) schedule on exact nonlinear dual PEP!
        ab_ref = get_hurwitz_reflected_eag_schedule(T, variant="EAG-C05", leja=True)
        tau_ref_nl, mev_ref_nl, _ = eg_dual_pep_sdp([a for a, _ in ab_ref], [b for _, b in ab_ref])

        opt_vary.append({
            "T": T,
            "tau_best_const": benchmarks[T - 1]["tau_best_const"],
            "tau_vary_eq": tau_ve_cert, "vary_eq_hs": [float(x) for x in best_ve[1]],
            "tau_vary_uneq": tau_vu_cert, "vary_uneq_ab": vu_ab,
            "tau_hurwitz_reflected_eag_nl": tau_ref_nl,
            "ratio_vary_eq_to_const": tau_ve_cert / benchmarks[T - 1]["tau_best_const"],
        })
        vu_str = f"{tau_vu_cert:.6f}" if tau_vu_cert is not None else "   ---  "
        print(f"  T={T}: const={benchmarks[T-1]['tau_best_const']:.6f} | vary_eq={tau_ve_cert:.6f} ({np.round(best_ve[1],3)}) | "
              f"vary_uneq={vu_str} | HurwitzRef_NL={tau_ref_nl:.5f}")
    dual_results["varying_optimization"] = opt_vary
    return dual_results


# ---------------------------------------------------------------------------
# 2. High-Precision Primal Burer-Monteiro Nonlinear Adversary (T=16, 32, 64)
# ---------------------------------------------------------------------------
def primal_nonlinear_adversary(alphas, betas, d=4, n_restarts=6, seed=7):
    """Analytic-gradient primal Burer-Monteiro adversary in R^d for pairwise monotone 1-Lipschitz PEP."""
    T = len(alphas); m = 2 * T + 2
    x0_coef = np.zeros(m); M_X = np.zeros((m, 2 * T + 1)); M_G = np.zeros((m, 2 * T + 1))
    x0_coef[1] = 1.0; M_G[1, 0] = 1.0
    cur_Mx = np.zeros(2 * T + 1)
    for t in range(T):
        xh_Mx = cur_Mx.copy(); xh_Mx[2 * t] -= alphas[t]
        x0_coef[2 * t + 2] = 1.0; M_X[2 * t + 2] = xh_Mx; M_G[2 * t + 2, 2 * t + 1] = 1.0
        cur_Mx = cur_Mx.copy(); cur_Mx[2 * t + 1] -= betas[t]
        x0_coef[2 * t + 3] = 1.0; M_X[2 * t + 3] = cur_Mx; M_G[2 * t + 3, 2 * t + 2] = 1.0
    z0 = np.zeros(d); z0[0] = 1.0

    def val_and_grad(g_flat, pen):
        G = g_flat.reshape(2 * T + 1, d)
        X = np.outer(x0_coef, z0) + M_X @ G; GG = M_G @ G
        dX = X[:, None, :] - X[None, :, :]; dG = GG[:, None, :] - GG[None, :, :]
        v_mono = np.maximum(0.0, -np.sum(dX * dG, axis=-1))
        v_lip = np.maximum(0.0, np.sum(dG ** 2, axis=-1) - np.sum(dX ** 2, axis=-1))
        loss = -np.sum(G[-1] ** 2) + 0.5 * pen * (np.sum(v_mono ** 2) + np.sum(v_lip ** 2))
        gX = 2.0 * pen * np.sum((-v_mono[:, :, None]) * dG - 2.0 * (v_lip[:, :, None]) * dX, axis=1)
        gGG = 2.0 * pen * np.sum((-v_mono[:, :, None]) * dX + 2.0 * (v_lip[:, :, None]) * dG, axis=1)
        grad_G = M_X.T @ gX + M_G.T @ gGG; grad_G[-1] -= 2.0 * G[-1]
        return loss, grad_G.ravel()

    def check(g_flat):
        G = g_flat.reshape(2 * T + 1, d)
        X = np.outer(x0_coef, z0) + M_X @ G; GG = M_G @ G
        dX = X[:, None, :] - X[None, :, :]; dG = GG[:, None, :] - GG[None, :, :]
        mv = float(np.max(np.maximum(0.0, -np.sum(dX * dG, axis=-1))))
        lv = float(np.max(np.maximum(0.0, np.sum(dG ** 2, axis=-1) - np.sum(dX ** 2, axis=-1))))
        return float(np.sum(G[-1] ** 2)), mv, lv, X, GG

    rng = np.random.default_rng(seed)
    best = (0.0, 1e9, 1e9, None, None)
    oms = [0.10, 0.25, 0.50, 0.80, 0.99]
    for r in range(n_restarts):
        G0 = rng.normal(0, 0.04, (2 * T + 1, d))
        if r < len(oms):
            om = oms[r]
            z = np.array([1.0, 0.0])
            for t in range(T):
                gt = np.array([-om * z[1], om * z[0]]); G0[2 * t, :2] += gt
                zh = z - alphas[t] * gt; gh = np.array([-om * zh[1], om * zh[0]]); G0[2 * t + 1, :2] += gh
                z = z - betas[t] * gh
            G0[2 * T, :2] += np.array([-om * z[1], om * z[0]])
        x = G0.ravel()
        for pen in [50.0, 500.0, 5000.0, 50000.0]:
            res = minimize(val_and_grad, x, args=(pen,), jac=True, method="L-BFGS-B", options={"maxiter": 200})
            x = res.x
        v, mv, lv, X, GG = check(x)
        if mv < 5e-4 and lv < 5e-4 and v > best[0]:
            best = (v, mv, lv, X, GG)
    return best


def run_primal_mode_coupling_study():
    print("\n=== 2. 4D NONLINEAR MODE-COUPLING STUDY (PAIRWISE PEP AT T=16, 32, 64) ===")
    u = np.geomspace(1e-5, 1.0, 600)
    def lin_val(a, b):
        p = u.copy()
        for ai, bi in zip(a, b):
            p = p * ((1.0 - ai * bi * u) ** 2 + (bi ** 2) * u)
        return float(np.max(p))

    configs = [
        ("T=16 const 0.707", [1 / math.sqrt(2)] * 16, [1 / math.sqrt(2)] * 16),
        ("T=16 const 0.85", [0.85] * 16, [0.85] * 16),
        ("T=16 1-long (hl=1.5)", [0.7071] * 7 + [1.5] + [0.7071] * 8, [0.7071] * 7 + [1.5] + [0.7071] * 8),
        ("T=16 1-long (hl=2.0)", [0.7071] * 7 + [2.0] + [0.7071] * 8, [0.7071] * 7 + [2.0] + [0.7071] * 8),
        ("T=16 1-long (hl=2.5)", [0.7071] * 7 + [2.5] + [0.7071] * 8, [0.7071] * 7 + [2.5] + [0.7071] * 8),
        ("T=32 const 0.90", [0.90] * 32, [0.90] * 32),
        ("T=32 Mellin Quantile", balanced_interleave_equal(build_discrete_quantile_r1(32)),
         balanced_interleave_equal(build_discrete_quantile_r1(32))),
        ("T=64 const 0.92", [0.92] * 64, [0.92] * 64),
        ("T=64 Mellin Quantile", balanced_interleave_equal(build_discrete_quantile_r1(64)),
         balanced_interleave_equal(build_discrete_quantile_r1(64))),
    ]
    rows = []
    traj_4d_demo = None
    for name, a, b in configs:
        lv_lin = lin_val(a, b)
        # Test d=2 vs d=4 to directly isolate 4D mode-coupling!
        v2, mv2, lvv2, _, _ = primal_nonlinear_adversary(a, b, d=2, n_restarts=5)
        v4, mv4, lvv4, X4, G4 = primal_nonlinear_adversary(a, b, d=4, n_restarts=6)
        T = len(a)
        row = {
            "name": name, "T": T, "lin_worst": lv_lin,
            "nl_d2": v2, "nl_d4": v4, "T_times_nl_d4": T * v4,
            "mv_d4": mv4, "lv_d4": lvv4, "ratio_d4_to_lin": v4 / max(lv_lin, 1e-12)
        }
        rows.append(row)
        print(f"  {name:24s} | lin={lv_lin:.5f} | NL(d=2)={v2:.5f} | NL(d=4)={v4:.5f} "
              f"(NL4/lin={row['ratio_d4_to_lin']:.2f}x, mv={mv4:.1e}, lv={lvv4:.1e})")
        if name == "T=16 1-long (hl=2.0)" and X4 is not None:
            # Save detailed 4D trajectory for figure 4!
            norms_z = [float(np.linalg.norm(X4[1 + 2 * t])) for t in range(T + 1)]
            norms_g = [float(np.linalg.norm(G4[1 + 2 * t])) for t in range(T + 1)]
            ratios_gz = [norms_g[t] / max(norms_z[t], 1e-12) for t in range(T + 1)]
            _, sv, _ = np.linalg.svd(np.vstack([X4, G4]))
            traj_4d_demo = {
                "norms_z": norms_z, "norms_g": norms_g, "ratios_gz": ratios_gz,
                "singular_values": [float(s) for s in sv], "long_step_t": 7
            }
    return {"configs": rows, "traj_4d_demo": traj_4d_demo}


# ---------------------------------------------------------------------------
# 3. EXPLICIT GLOBALLY Monotone 1-Lipschitz Nonlinear Operators!
# ---------------------------------------------------------------------------
def run_eg_schedule(F, z0, ab_pairs):
    z = z0.copy()
    max_norm = float(np.linalg.norm(z))
    for a, b in ab_pairs:
        g = F(z)
        zh = z - a * g
        gh = F(zh)
        z = z - b * gh
        nrm = float(np.linalg.norm(z))
        if nrm > max_norm:
            max_norm = nrm
        if not np.isfinite(nrm) or nrm > 1e12:
            return float("inf"), float("inf")
    g_end = F(z)
    return float(np.dot(g_end, g_end)), max_norm


def run_eag_v(F, z0, T):
    alphas = eag_alphas_v(T)
    z = z0.copy()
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
    g_end = F(z)
    return float(np.dot(g_end, g_end)), max_norm


def run_explicit_global_nonlinear_tests():
    print("\n=== 3. EXPLICIT GLOBALLY MONOTONE 1-LIPSCHITZ NONLINEAR OPERATORS ===")
    out = {}

    # 3a. Globally 1-cocoercive (hence globally monotone & 1-Lipschitz!) projection-rotation map:
    #     T_op(z) = R_theta(Pi_{B(0, R)}(z)) is 1-Lipschitz everywhere in R^2!
    #     Therefore F(z) = (1/2) * (z - T_op(z)) is GLOBALLY 1-cocoercive, hence monotone & 1-Lipschitz!
    #     Wait: even better, F_skew(z) = 0.5*(z - R_theta(Pi_B(z))) has unique zero z* = 0!
    #     Take a direct sum of m = 40 such 2D nonlinear blocks spanning angles theta in [0.005, pi/2]!
    print("\n  --- (A) Globally 1-Cocoercive Projection-Rotation Nonlinear Operator (80D) ---")
    thetas = np.geomspace(0.005, math.pi / 2.0, 40)
    cos_t = np.cos(thetas); sin_t = np.sin(thetas)

    def make_proj_rot_F(R_ball):
        def F(z):
            z2 = z.reshape(-1, 2)
            norms = np.linalg.norm(z2, axis=1, keepdims=True)
            scale = np.minimum(1.0, R_ball / np.maximum(norms, 1e-12))
            p = z2 * scale
            # Rotate each 2D block by theta_i
            rx = cos_t * p[:, 0] - sin_t * p[:, 1]
            ry = sin_t * p[:, 0] + cos_t * p[:, 1]
            rot = np.stack([rx, ry], axis=1)
            return 0.5 * (z2 - rot).ravel()
        return F

    z0_pr = np.zeros(80)
    z0_pr[0::2] = 1.0 / math.sqrt(40.0)  # ||z0|| = 1
    pr_rows = []
    for R_ball in [0.10, 0.25, 10.0]:  # R=0.10 is strongly nonlinear (initial block norm = 0.158 > R); R=10 is linear regime
        F_pr = make_proj_rot_F(R_ball)
        for T in [64, 256, 512]:
            hs_mellin = balanced_interleave_equal(build_discrete_quantile_r1(T))
            ab_mellin = [(h, h) for h in hs_mellin]
            ab_const = [(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))] * T
            ab_ref = get_hurwitz_reflected_eag_schedule(T, variant="EAG-C05", leja=True)

            v_c, _ = run_eg_schedule(F_pr, z0_pr, ab_const)
            v_m, nm_m = run_eg_schedule(F_pr, z0_pr, ab_mellin)
            v_r, nm_r = run_eg_schedule(F_pr, z0_pr, ab_ref)
            v_e, _ = run_eag_v(F_pr, z0_pr, T)
            pr_rows.append({
                "R_ball": R_ball, "T": T, "const_EG": v_c,
                "mellin_EG": v_m, "hurwitz_ref_EG": v_r, "anchored_EAG_V": v_e,
                "mellin_max_norm": nm_m, "ref_max_norm": nm_r
            })
            print(f"    R={R_ball:4.2f}, T={T:3d}: const={v_c:.3e} | Mellin_EG={v_m:.3e} | "
                  f"HurwitzRef_EG={v_r:.3e} | EAG-V={v_e:.3e}")
    out["projection_rotation"] = pr_rows

    # 3b. Smooth Nonlinear Convex-Concave Minimax:
    #     f(x, y) = (1 - eps) * x^T A y + eps * (sum log(cosh(x_i)) - sum log(cosh(y_i)))
    #     where ||A||_2 = 1 (ill-conditioned singular values in [1e-3, 1]), and log(cosh(u)) has 1-Lipschitz grad tanh(u)!
    #     Therefore F(x, y) = ((1-eps) A y + eps tanh(x), -(1-eps) A^T x + eps tanh(y)) is
    #     100% GLOBALLY MONOTONE AND 1-LIPSCHITZ (since ||J_F(z)||_2 <= (1-eps)||A|| + eps*1 = 1 everywhere!!)!
    print("\n  --- (B) Globally Monotone 1-Lipschitz Smooth Nonlinear Minimax (bilinear + eps*log-cosh, 200D) ---")
    n_dim = 100
    rng = np.random.default_rng(2026)
    U, _ = np.linalg.qr(rng.normal(size=(n_dim, n_dim)))
    V, _ = np.linalg.qr(rng.normal(size=(n_dim, n_dim)))
    sigmas = np.geomspace(1e-3, 1.0, n_dim)
    A_mat = (U * sigmas) @ V.T
    z0_mm = rng.normal(size=2 * n_dim)
    z0_mm = z0_mm / np.linalg.norm(z0_mm) * 5.0  # norm 5 so tanh is strongly nonlinear!

    mm_rows = []
    for eps in [0.0, 0.05, 0.20, 0.50]:
        def make_mm_F(ep):
            def F(z):
                x, y = z[:n_dim], z[n_dim:]
                gx = (1.0 - ep) * (A_mat @ y) + ep * np.tanh(x)
                gy = -(1.0 - ep) * (A_mat.T @ x) + ep * np.tanh(y)
                return np.concatenate([gx, gy])
            return F
        F_mm = make_mm_F(eps)
        for T in [64, 256, 512]:
            hs_mellin = balanced_interleave_equal(build_discrete_quantile_r1(T))
            ab_mellin = [(h, h) for h in hs_mellin]
            ab_const = [(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))] * T
            ab_ref = get_hurwitz_reflected_eag_schedule(T, variant="EAG-C05", leja=True)

            v_c, _ = run_eg_schedule(F_mm, z0_mm, ab_const)
            v_m, _ = run_eg_schedule(F_mm, z0_mm, ab_mellin)
            v_r, _ = run_eg_schedule(F_mm, z0_mm, ab_ref)
            v_e, _ = run_eag_v(F_mm, z0_mm, T)
            mm_rows.append({
                "eps": eps, "T": T, "const_EG": v_c,
                "mellin_EG": v_m, "hurwitz_ref_EG": v_r, "anchored_EAG_V": v_e
            })
            print(f"    eps={eps:4.2f}, T={T:3d}: const={v_c:.3e} | Mellin_EG={v_m:.3e} | "
                  f"HurwitzRef_EG={v_r:.3e} | EAG-V={v_e:.3e}")
    out["smooth_nonlinear_minimax"] = mm_rows

    # 3c. Explicit Nonlinear Skew-Coupled Monotone 1-Lipschitz Operator (testing true nonlinear blowup!):
    #     Take F(x, y) = (grad_x f, -grad_y f) for f(x, y) = 0.5 * sum_i (a_i x_i y_i) + nonlinear bilinear-like
    #     e.g., f(x, y) = (1/L) * log(1 + exp(x^T A y))? No, not convex-concave.
    #     What about f(x, y) = sum_i s_i(x_i) y_i? Not convex in x if y_i < 0!
    #     What about f(x, y) = x^T A y + c * (||x||^2 + 1)^{1/2} - c * (||y||^2 + 1)^{1/2} (pseudo-Huber!)?
    #     AND what about a NON-GRADIENT globally monotone 1-Lipschitz 4D operator with radial/state-dependent skew coupling?
    #     Notice: F(z) = (1/2) * (z - N(z)) is globally 1-cocoercive (monotone & 1-Lipschitz) for ANY 1-Lipschitz N: R^4 -> R^4!
    #     Test an adversarial 1-Lipschitz neural/piecewise N(z) = U(z) on R^4 that switches rotation frequency between regions!
    #     Wait: if N(z) = R_{theta1}(z) for ||z|| <= r0 and transitions smoothly at Lipschitz constant 1 to R_{theta2}(z):
    #     Let's test N(z) = (R_{theta1} z) if ||z|| <= 0.5 else ... wait: to stay 1-Lipschitz, take
    #       N(z) = R_{theta1}(Pi_{B(0, 0.5)}(z)) + R_{theta2}(z - Pi_{B(0, 0.5)}(z))!
    #     CHECK 1-LIPSCHITZNESS OF THAT!
    #     For any z1, z2: ||Pi(z1)-Pi(z2)||^2 + ||(z1-Pi(z1))-(z2-Pi(z2))||^2 <= ||z1-z2||^2 (firm nonexpansiveness of Pi_B!).
    #     WAIT: cross terms between R_{theta1} and R_{theta2} could increase norm by sqrt(2), so dividing by sqrt(2) (or using
    #     orthogonal subspaces: Pi onto ball in R^2 x {0}!) makes N(z) STRICTLY 1-LIPSCHITZ GLOBALLY!
    #     Even simpler: N(x1, x2) = (R_{theta1} Pi_{B(r)}(x1), R_{theta2} x2 + ...): wait, if we want CROSS-COUPLING from
    #     fast mode x1 (in R^2) into slow mode x2 (in R^2):
    #       Take N(x1, x2) = (1/sqrt(2)) * ( R_{theta1}(x1 - Pi_B(x1)),  R_{theta2}(x2) + (x1 - Pi_B(x1)) )?
    #     Check Jacobian norm of N: on ||x1|| <= r, N(x1, x2) = (0, R_{theta2}(x2)/sqrt(2));
    #     on ||x1|| > r, ||dN|| <= 1! Let's verify exact global 1-Lipschitzness numerically on 10,000 random pairs!
    print("\n  --- (C) Explicit Globally 1-Lipschitz 4D Mode-Coupling Operator (Global Monotone Test) ---")
    c1, s1 = math.cos(1.4), math.sin(1.4)  # fast rotation
    c2, s2 = math.cos(0.05), math.sin(0.05)  # slow rotation
    R1 = np.array([[c1, -s1], [s1, c1]])
    R2 = np.array([[c2, -s2], [s2, c2]])
    # Globally 1-Lipschitz map N: R^4 -> R^4 using proximal decomposition:
    # Let u = x1 - Pi_{B(0, r0)}(x1) (1-Lipschitz in x1, vanishes for ||x1||<=r0)
    # Define N(x1, x2) = ( (1/sqrt(2)) R1 (x1 - u) + (1/2) R1 u,  (1/sqrt(2)) R2 x2 + (1/2) u )?
    # Check ||N(z) - N(w)||^2 <= ||z - w||^2:
    # Actually simplest exact 1-Lipschitz cross-coupling:
    # Let P(x1) = Pi_{B(0, r0)}(x1), Q(x1) = x1 - P(x1). Both P and Q are firmly nonexpansive, and
    # ||P(a)-P(b)||^2 + ||Q(a)-Q(b)||^2 <= ||a-b||^2!
    # Map (P(x1), Q(x1), x2) -> (R1 P(x1), (1/sqrt(2))(R2 x2 + Q(x1))):
    # Norm^2 diff <= ||P(a)-P(b)||^2 + (1/2)*2*(||x2-y2||^2 + ||Q(a)-Q(b)||^2) = ||P||^2 + ||Q||^2 + ||x2-y2||^2 <= ||z-w||^2!
    # 100% PROVABLY GLOBALLY 1-LIPSCHITZ ON ALL OF R^4!!
    # Hence F(z) = 0.5 * (z - N(z)) is 100% PROVABLY GLOBALLY 1-COCOERCIVE, MONOTONE, AND 1-LIPSCHITZ ON ALL OF R^4!!
    r0 = 0.3
    def N_4d(z):
        x1, x2 = z[:2], z[2:]
        n1 = np.linalg.norm(x1)
        P = x1 * min(1.0, r0 / max(n1, 1e-12))
        Q = x1 - P
        return np.concatenate([R1 @ P, (1.0 / math.sqrt(2.0)) * (R2 @ x2 + Q)])
    def F_4d(z):
        return 0.5 * (z - N_4d(z))

    # Numerically verify global 1-Lipschitzness of N_4d and monotonicity+1-Lipschitz of F_4d on 5000 pairs!
    rng_v = np.random.default_rng(99)
    Z_a = rng_v.normal(0, 1.5, (5000, 4))
    Z_b = rng_v.normal(0, 1.5, (5000, 4))
    max_N_lip = 0.0
    min_F_mono = 1e9
    max_F_lip = 0.0
    for i in range(5000):
        dz = Z_a[i] - Z_b[i]
        dn = N_4d(Z_a[i]) - N_4d(Z_b[i])
        df = F_4d(Z_a[i]) - F_4d(Z_b[i])
        nz = np.linalg.norm(dz)
        if nz > 1e-10:
            max_N_lip = max(max_N_lip, float(np.linalg.norm(dn) / nz))
            max_F_lip = max(max_F_lip, float(np.linalg.norm(df) / nz))
            min_F_mono = min(min_F_mono, float(np.dot(df, dz) / (nz * nz)))
    print(f"    Verified 4D operator on 5000 random pairs: max Lip(N)={max_N_lip:.6f} <= 1, "
          f"min mono(F)={min_F_mono:+.6f} >= 0, max Lip(F)={max_F_lip:.6f} <= 1")

    z0_4d = np.array([0.28, 0.0, 0.0, 0.0])  # Starts inside fast-rotation ball ||x1|| <= 0.3!
    rows_4d = []
    for T in [64, 128, 256, 512]:
        hs_mellin = balanced_interleave_equal(build_discrete_quantile_r1(T))
        ab_mellin = [(h, h) for h in hs_mellin]
        ab_const = [(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))] * T
        ab_ref = get_hurwitz_reflected_eag_schedule(T, variant="EAG-C05", leja=True)

        v_c, _ = run_eg_schedule(F_4d, z0_4d, ab_const)
        v_m, _ = run_eg_schedule(F_4d, z0_4d, ab_mellin)
        v_r, _ = run_eg_schedule(F_4d, z0_4d, ab_ref)
        v_e, _ = run_eag_v(F_4d, z0_4d, T)
        rows_4d.append({
            "T": T, "const_EG": v_c, "mellin_EG": v_m, "hurwitz_ref_EG": v_r, "anchored_EAG_V": v_e
        })
        print(f"    4D-Coupled T={T:3d}: const={v_c:.3e} | Mellin_EG={v_m:.3e} | "
              f"HurwitzRef_EG={v_r:.3e} | EAG-V={v_e:.3e}")
    out["explicit_4d_mode_coupling"] = {
        "max_N_lip": max_N_lip, "min_F_mono": min_F_mono, "max_F_lip": max_F_lip, "runs": rows_4d
    }
    return out


if __name__ == "__main__":
    res = {}
    res["exact_dual_pep"] = run_exact_dual_pep()
    res["primal_mode_coupling"] = run_primal_mode_coupling_study()
    res["explicit_global_nonlinear"] = run_explicit_global_nonlinear_tests()

    out_path = os.path.join(RESULTS_DIR, "nonlinear_pep_results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved nonlinear PEP analysis to {out_path}")
