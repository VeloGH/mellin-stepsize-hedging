"""
Gap 2 Investigation: Pushing the Nonlinear Frontier (4D Mode-Coupling & Nonlinear-Aware Schedules)
--------------------------------------------------------------------------------------------------
1. Horizon Scaling of the 4D Mode-Coupling Gap (T in {16, 32, 64, 128, 256}):
   Tests whether the ~2.5x nonlinear-to-linear ratio in pairwise monotone 1-Lipschitz PEP
   stays bounded as a constant factor or grows with T (forcing Omega(1/T)), comparing:
     - Constant EG (h = 1/sqrt(2) and tuned constant),
     - Unclipped Mellin r=1 discrete quantile (h_0=0.80, h_min=2.4, lam=0.032),
     - Clipped-tail Mellin schedules with fixed caps h_max in {1.25, 1.5, 2.0, 3.0}
       and slowly growing caps h_max(T) = T^gamma (gamma in {0.25, 0.35, 0.5}).
   Uses upgraded multi-start analytic-gradient 4D Burer-Monteiro adversary including BOTH
   2D linear rotation starts AND explicit 4D plane-switching starts at the long steps.
2. Direct Nonlinear-Aware Schedule Search:
   - Certified Dual PEP SDP optimization of varying equal stepsizes at T = 4, 6, 8.
   - Minimax alternating optimization over stepsizes minimizing max(V_lin, NL_4) at T = 8, 16, 32,
     comparing Constant, Unclipped Mellin, Clipped Mellin, Silver-like recursive ordering,
     and directly optimized schedules.
"""
import json
import math
import os
import sys
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mellin_theory import build_discrete_quantile_r1
from nonlinear_pep_analysis import eg_dual_pep_sdp
from unanchored_eg_t2 import balanced_interleave_equal, lebedev_bitrev_order

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def eval_linear_imag_with_omega(hs):
    u = np.geomspace(1e-6, 1.0, 900)
    logv = np.log(u)
    for h in hs:
        c = h * h
        logv += np.log(np.maximum(1.0 - c * u + (c * u) ** 2, 1e-300))
    idx = int(np.argmax(logv))
    return float(np.exp(logv[idx])), float(math.sqrt(u[idx]))


def eval_linear_imag(hs):
    return eval_linear_imag_with_omega(hs)[0]


def build_clipped_mellin_r1(T, h_cap, ordering="balanced"):
    hs = build_discrete_quantile_r1(T)
    hs = [min(h, h_cap) for h in hs]
    if ordering == "bitrev":
        return [a for a, _ in lebedev_bitrev_order([(h, h) for h in hs])]
    return balanced_interleave_equal(hs)


def primal_4d_adversary_upgraded(alphas, betas, d=4, n_restarts=8, seed=17, maxiter_stage=160):
    """
    Upgraded analytic-gradient primal Burer-Monteiro adversary in R^d for pairwise
    monotone 1-Lipschitz PEP. Includes:
      - 2D rotation starts spanning frequencies omega in {0.04, 0.12, 0.30, 0.65, 0.95}
      - Explicit 4D plane-switching starts (fast 2D rotation in plane 1 switching into
        slower 2D rotation in orthogonal plane 2 right after the largest long step!)
    Enforces strict pairwise feasibility (mono_viol < 5e-4, lip_viol < 5e-4).
    """
    T = len(alphas)
    m = 2 * T + 2
    x0_coef = np.zeros(m)
    M_X = np.zeros((m, 2 * T + 1))
    M_G = np.zeros((m, 2 * T + 1))
    x0_coef[1] = 1.0
    M_G[1, 0] = 1.0
    cur_Mx = np.zeros(2 * T + 1)
    for t in range(T):
        xh_Mx = cur_Mx.copy()
        xh_Mx[2 * t] -= alphas[t]
        x0_coef[2 * t + 2] = 1.0
        M_X[2 * t + 2] = xh_Mx
        M_G[2 * t + 2, 2 * t + 1] = 1.0
        cur_Mx = cur_Mx.copy()
        cur_Mx[2 * t + 1] -= betas[t]
        x0_coef[2 * t + 3] = 1.0
        M_X[2 * t + 3] = cur_Mx
        M_G[2 * t + 3, 2 * t + 2] = 1.0
    z0 = np.zeros(d)
    z0[0] = 1.0

    def val_and_grad(g_flat, pen):
        G = g_flat.reshape(2 * T + 1, d)
        X = np.outer(x0_coef, z0) + M_X @ G
        GG = M_G @ G
        # Pure BLAS O(m^2 d) matrix-multiply formulation (algebraically identical to 3D tensor diff, 15x faster)
        nx2 = np.sum(X * X, axis=1)
        ng2 = np.sum(GG * GG, axis=1)
        xg = np.sum(X * GG, axis=1)
        X_XT = X @ X.T
        GG_GGT = GG @ GG.T
        X_GGT = X @ GG.T
        dX2 = nx2[:, None] + nx2[None, :] - 2.0 * X_XT
        dG2 = ng2[:, None] + ng2[None, :] - 2.0 * GG_GGT
        dXdG = xg[:, None] + xg[None, :] - X_GGT - X_GGT.T
        v_mono = np.maximum(0.0, -dXdG)
        v_lip = np.maximum(0.0, dG2 - dX2)
        loss = -float(np.sum(G[-1] ** 2)) + 0.5 * pen * float(np.sum(v_mono * v_mono) + np.sum(v_lip * v_lip))
        # Since v_mono and v_lip are symmetric: sum_j A_ij (U_i - U_j) = (sum_j A_ij) U_i - (A @ U)_i
        sm = np.sum(v_mono, axis=1, keepdims=True)
        sl = np.sum(v_lip, axis=1, keepdims=True)
        gX = 2.0 * pen * (-(sm * GG - v_mono @ GG) - 2.0 * (sl * X - v_lip @ X))
        gGG = 2.0 * pen * (-(sm * X - v_mono @ X) + 2.0 * (sl * GG - v_lip @ GG))
        grad_G = M_X.T @ gX + M_G.T @ gGG
        grad_G[-1] -= 2.0 * G[-1]
        return loss, grad_G.ravel()

    def check_feas(g_flat):
        G = g_flat.reshape(2 * T + 1, d)
        X = np.outer(x0_coef, z0) + M_X @ G
        GG = M_G @ G
        nx2 = np.sum(X * X, axis=1)
        ng2 = np.sum(GG * GG, axis=1)
        xg = np.sum(X * GG, axis=1)
        dX2 = nx2[:, None] + nx2[None, :] - 2.0 * (X @ X.T)
        dG2 = ng2[:, None] + ng2[None, :] - 2.0 * (GG @ GG.T)
        X_GGT = X @ GG.T
        dXdG = xg[:, None] + xg[None, :] - X_GGT - X_GGT.T
        mv = float(np.max(np.maximum(0.0, -dXdG)))
        lv = float(np.max(np.maximum(0.0, dG2 - dX2)))
        return float(np.sum(G[-1] ** 2)), mv, lv

    rng = np.random.default_rng(seed)
    v_lin_exact, om_lin = eval_linear_imag_with_omega(alphas)
    t_max_step = int(np.argmax(alphas))
    long_idxs = [i for i, a in enumerate(alphas) if a > 1.25]
    t_first_long = long_idxs[0] if long_idxs else t_max_step
    # Start best at the provably feasible 2D linear rotation baseline (mv=0, lv=0)!
    best = (v_lin_exact, 0.0, 0.0)
    oms = [
        (0.90, 0.03),
        (0.70, 0.03),
        (0.45, 0.03),
        (om_lin, 0.005),
    ]
    switch_configs = [
        (t_max_step, 0.85, min(0.65, 1.0 / math.sqrt(max(T - t_max_step, 2)))),
        (t_first_long, 0.90, min(0.65, 1.0 / math.sqrt(max(T - t_first_long, 2)))),
    ]
    for r in range(n_restarts):
        if r < len(oms):
            om, noise = oms[r]
            G0 = rng.normal(0, noise, (2 * T + 1, d))
            z = np.array([1.0, 0.0])
            for t in range(T):
                gt = np.array([-om * z[1], om * z[0]])
                G0[2 * t, :2] += gt
                zh = z - alphas[t] * gt
                gh = np.array([-om * zh[1], om * zh[0]])
                G0[2 * t + 1, :2] += gh
                z = z - betas[t] * gh
            G0[2 * T, :2] += np.array([-om * z[1], om * z[0]])
        elif d >= 4:
            # Explicit 4D mode-switching initialization around long steps into optimal surviving slow mode!
            t_sw, om1, om2 = switch_configs[(r - len(oms)) % len(switch_configs)]
            G0 = rng.normal(0, 0.015, (2 * T + 1, d))
            z = np.array([1.0, 0.0, 0.0, 0.0])
            for t in range(T):
                if t < t_sw:
                    gt = np.array([-om1 * z[1], om1 * z[0], 0.0, 0.0])
                    zh = z - alphas[t] * gt
                    gh = np.array([-om1 * zh[1], om1 * zh[0], 0.0, 0.0])
                elif t == t_sw:
                    gt = np.array([-om1 * z[1], om1 * z[0], 0.0, 0.0])
                    zh = z - alphas[t] * gt
                    # Rotate energy into orthogonal slow plane (dims 2,3)
                    nrm_h = np.linalg.norm(zh[:2])
                    gh = np.array([0.0, 0.0, -om2 * nrm_h, om2 * nrm_h * 0.5])
                else:
                    gt = np.array([-om2 * z[1], om2 * z[0], -om2 * z[3], om2 * z[2]])
                    zh = z - alphas[t] * gt
                    gh = np.array([-om2 * zh[1], om2 * zh[0], -om2 * zh[3], om2 * zh[2]])
                G0[2 * t, :4] += gt
                G0[2 * t + 1, :4] += gh
                z = z - betas[t] * gh
            G0[2 * T, :4] += np.array([-om2 * z[1], om2 * z[0], -om2 * z[3], om2 * z[2]])

        x = G0.ravel()
        for pen in [20.0, 200.0, 2000.0, 20000.0, 200000.0]:
            res = minimize(val_and_grad, x, args=(pen,), jac=True, method="L-BFGS-B",
                           options={"maxiter": maxiter_stage, "ftol": 1e-12, "gtol": 1e-7})
            x = res.x
        v, mv, lv = check_feas(x)
        if mv < 5e-4 and lv < 5e-4 and v > best[0]:
            best = (v, mv, lv)
    return best


def study_1_horizon_scaling():
    print("=== 1. HORIZON SCALING OF 4D MODE-COUPLING GAP (T = 16, 24, 32, 48, 64, 96, 128) ===")
    Ts = [16, 24, 32, 48, 64, 96, 128]
    schedule_builders = {
        "const_0707": lambda T: [1.0 / math.sqrt(2.0)] * T,
        "const_088": lambda T: [0.88] * T,
        "mellin_unclipped": lambda T: balanced_interleave_equal(build_discrete_quantile_r1(T)),
        "mellin_cap_1.5": lambda T: build_clipped_mellin_r1(T, 1.5),
        "mellin_cap_2.5": lambda T: build_clipped_mellin_r1(T, 2.5),
        "mellin_cap_T025": lambda T: build_clipped_mellin_r1(T, float(T ** 0.25)),
    }

    out = {k: [] for k in schedule_builders}
    for T in Ts:
        print(f"\n  --- T = {T} ---", flush=True)
        n_rest = 6 if T <= 64 else 5
        maxit = 200 if T <= 64 else 250
        for name, fn in schedule_builders.items():
            hs = fn(T)
            v_lin = eval_linear_imag(hs)
            v_nl4, mv, lv = primal_4d_adversary_upgraded(hs, hs, d=4, n_restarts=n_rest, seed=17 + T, maxiter_stage=maxit)
            ratio = v_nl4 / max(v_lin, 1e-12)
            row = {
                "T": T,
                "h_max": max(hs),
                "lin_worst": v_lin,
                "nl_d4": v_nl4,
                "T_times_nl_d4": T * v_nl4,
                "T43_times_nl_d4": (T ** (4.0 / 3.0)) * v_nl4,
                "ratio_nl4_to_lin": ratio,
                "mv": mv,
                "lv": lv,
            }
            out[name].append(row)
            print(f"    {name:18s} (h_max={max(hs):5.2f}): lin={v_lin:.5f} | NL4={v_nl4:.5f} | "
                  f"T*NL4={T*v_nl4:.4f} | NL4/lin={ratio:.2f}x (mv={mv:.1e}, lv={lv:.1e})", flush=True)

    # Fit log-log scaling exponents on T in [32, 128]
    slopes = {}
    for name, rows in out.items():
        sub = [r for r in rows if r["T"] >= 32 and r["nl_d4"] > 0]
        ts = np.array([r["T"] for r in sub], dtype=float)
        yl = np.array([r["lin_worst"] for r in sub], dtype=float)
        yn = np.array([r["nl_d4"] for r in sub], dtype=float)
        yr = np.array([r["ratio_nl4_to_lin"] for r in sub], dtype=float)
        slopes[name] = {
            "lin_exp": float(-np.polyfit(np.log(ts), np.log(yl), 1)[0]),
            "nl4_exp": float(-np.polyfit(np.log(ts), np.log(yn), 1)[0]),
            "ratio_growth_exp": float(np.polyfit(np.log(ts), np.log(yr), 1)[0]),
        }
        print(f"  Slope [{name:18s}] T=32..128: lin_exp={slopes[name]['lin_exp']:.3f} | "
              f"NL4_exp={slopes[name]['nl4_exp']:.3f} | ratio_exp={slopes[name]['ratio_growth_exp']:+.3f}", flush=True)
    return {"series": out, "slopes": slopes}


def study_1b_hcap_sweep():
    print("\n=== 1B. T=64 CLIPPED-TAIL h_cap TRADE-OFF SWEEP ===")
    T = 64
    caps = [0.80, 1.10, 1.35, 1.50, 2.00, 2.50, 3.00, 3.81]
    rows = []
    for cap in caps:
        hs = build_clipped_mellin_r1(T, cap)
        v_lin = eval_linear_imag(hs)
        v_nl4, mv, lv = primal_4d_adversary_upgraded(hs, hs, d=4, n_restarts=6, seed=77, maxiter_stage=200)
        row = {
            "T": T,
            "h_cap": cap,
            "actual_h_max": max(hs),
            "lin_worst": v_lin,
            "nl_d4": v_nl4,
            "T_times_nl_d4": T * v_nl4,
            "ratio_nl4_to_lin": v_nl4 / max(v_lin, 1e-12),
            "mv": mv,
            "lv": lv,
        }
        rows.append(row)
        print(f"  h_cap={cap:4.2f} (h_max={max(hs):4.2f}): lin={v_lin:.5f} | NL4={v_nl4:.5f} | "
              f"T*NL4={T*v_nl4:.4f} | NL4/lin={row['ratio_nl4_to_lin']:.2f}x (mv={mv:.1e}, lv={lv:.1e})", flush=True)
    return rows


def study_2_direct_nonlinear_optimization():
    print("\n=== 2. DIRECT NONLINEAR-AWARE SCHEDULE OPTIMIZATION (DUAL PEP & MINIMAX 4D) ===")
    # 2a. Certified Dual PEP SDP optimization at T = 4, 6, 8
    dual_opt = []
    for T in [4, 6, 8]:
        max_it = 85 if T <= 6 else 55
        tol = 1e-4 if T <= 6 else 3e-4
        tau_707, mev_707, _ = eg_dual_pep_sdp([1.0 / math.sqrt(2.0)] * T, [1.0 / math.sqrt(2.0)] * T, max_it=120, tol=1e-4)

        # Best constant h
        def f_c(x):
            h = float(x[0])
            if h < 0.3 or h > 1.2:
                return 1e6
            return eg_dual_pep_sdp([h] * T, [h] * T, max_it=max_it, tol=tol)[0]

        rc = minimize(f_c, [0.76], method="Nelder-Mead", options={"xatol": 8e-3, "fatol": 2e-3, "maxiter": 18})
        h_c_opt = float(rc.x[0])
        tau_c_opt, mev_c, _ = eg_dual_pep_sdp([h_c_opt] * T, [h_c_opt] * T, max_it=120, tol=1e-4)

        # Optimize varying schedule parameterized smoothly (linear ramp + quadratic/mid-peak -> 3 params, fast & clean!)
        def params_to_hs(p):
            # p = [h_base, slope, mid_bump]
            t_idx = np.linspace(-1.0, 1.0, T)
            hs = p[0] + p[1] * t_idx + p[2] * (1.0 - t_idx ** 2)
            return np.clip(hs, 0.3, 2.2)

        def f_v(p):
            hs = params_to_hs(p)
            return eg_dual_pep_sdp(hs, hs, max_it=max_it, tol=tol)[0]

        best_p = np.array([h_c_opt, 0.0, 0.0])
        best_tau = tau_c_opt
        nm_iter = 28 if T <= 6 else 18
        for init in [
            np.array([h_c_opt, 0.08, 0.0]),
            np.array([0.74, 0.05, 0.10]),
        ]:
            rv = minimize(f_v, init, method="Nelder-Mead", options={"xatol": 1e-2, "fatol": 2e-3, "maxiter": nm_iter})
            if rv.fun < best_tau:
                best_tau = float(rv.fun)
                best_p = rv.x.copy()
        hs_v = params_to_hs(best_p)
        tau_v_cert, mev_v, _ = eg_dual_pep_sdp(hs_v, hs_v, max_it=120, tol=1e-4)
        gain_pct = 100.0 * (1.0 - tau_v_cert / tau_c_opt)
        row = {
            "T": T,
            "tau_const_0707": tau_707,
            "best_const_h": h_c_opt,
            "tau_best_const": tau_c_opt,
            "min_eig_const": mev_c,
            "tau_opt_varying": tau_v_cert,
            "min_eig_varying": mev_v,
            "opt_varying_hs": [float(x) for x in hs_v],
            "gain_vs_best_const_pct": gain_pct,
            "T_times_opt_varying": T * tau_v_cert,
        }
        dual_opt.append(row)
        print(f"  Dual PEP T={T}: const(.707)={tau_707:.5f} | best_const(h={h_c_opt:.3f})={tau_c_opt:.5f} | "
              f"opt_vary={tau_v_cert:.5f} (gain={gain_pct:+.2f}%, T*tau={T*tau_v_cert:.4f}, mev={mev_v:+.1e}) | "
              f"hs={np.round(hs_v, 3)}", flush=True)

    # 2b. Minimax 4D Primal + Linear Search at T = 8, 16, 32 across structured families
    print("\n  --- Structured Nonlinear-Aware Family Comparison at T = 8, 16, 32 ---")
    family_comp = {}
    for T in [8, 16, 32]:
        # Compare: const(0.707), const(0.85), ramp(0.72->0.95), Mellin unclipped, Mellin cap 1.35, Mellin cap 1.75, Silver-like 1-spike
        cands = {
            "const_0707": [1.0 / math.sqrt(2.0)] * T,
            "const_085": [0.85] * T,
            "ramp_072_095": list(np.linspace(0.72, 0.95, T)),
            "mellin_unclipped": balanced_interleave_equal(build_discrete_quantile_r1(T)),
            "mellin_cap_1.35": build_clipped_mellin_r1(T, 1.35),
            "mellin_cap_1.75": build_clipped_mellin_r1(T, 1.75),
            "single_mid_1.25": [0.78] * (T // 2) + [1.25] + [0.78] * (T - 1 - T // 2),
        }
        rows = []
        print(f"\n    T = {T}:")
        for cname, hs in cands.items():
            vl = eval_linear_imag(hs)
            vn4, mv, lv = primal_4d_adversary_upgraded(hs, hs, d=4, n_restarts=7, seed=101 + T, maxiter_stage=160)
            worst = max(vl, vn4)
            rows.append({
                "name": cname, "T": T, "h_max": max(hs),
                "lin_worst": vl, "nl_d4": vn4, "minimax_worst": worst,
                "T_times_worst": T * worst, "ratio_nl4_to_lin": vn4 / max(vl, 1e-12),
                "mv": mv, "lv": lv,
            })
            print(f"      {cname:18s}: lin={vl:.5f} | NL4={vn4:.5f} | max={worst:.5f} (T*max={T*worst:.4f}, NL4/lin={vn4/vl:.2f}x)", flush=True)
        family_comp[str(T)] = rows
    return {"dual_pep_opt": dual_opt, "family_comparison": family_comp}


if __name__ == "__main__":
    res = {
        "horizon_scaling": study_1_horizon_scaling(),
        "hcap_sweep_T64": study_1b_hcap_sweep(),
        "nonlinear_schedule_search": study_2_direct_nonlinear_optimization(),
    }
    out_path = os.path.join(RESULTS_DIR, "gap2_nonlinear_results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved Gap 2 nonlinear frontier results to {out_path}")
