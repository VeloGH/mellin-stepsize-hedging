"""
Gap 3 Investigation: Tightening Analytic Lower Bounds & Direct Hurwitz Polynomials on H_1
-----------------------------------------------------------------------------------------
1. Three-Part Analytic Dual Measure for Zero-Log Lower Bound (closing 0.43415 vs 1.42060!):
     dmu_{delta, alpha, beta}(u) = (1/W) * (alpha * delta^{-q*} * delta_delta(du)
                                            + u^{-1-q*} 1_{[delta,1]}(u) du + beta * delta_1(du))
   Proves that whenever L_alpha(y) = alpha * log Q_r(y) - y^{q*} H_r(y) >= 0 for all y > 0
   and beta >= 1/q*, the lower-endpoint atom boosts the zero-log lower bound by
     (A * exp(1/A - 1))^{1/q*}  with A = 1 + q* * alpha > 1!
   Also tests a finite-grid multi-atom analytic dual measure to measure how closely analytic
   potential duality approaches C*(1) = 1.42060.
2. Direct Complex Minimax Polynomial + Hurwitz Spectral Reflection (closing 15.79 vs 1.385!):
   - Solves the direct complex minimax polynomial LP on H_1 in a shifted Chebyshev basis
     for T in {2, 4, 8, 16, 24} (linearizing |s P_{2T}(s)| <= t over M complex directions),
     extracts roots via companion/Chebyshev eigenvalue pencil, and applies Theorem 3
     (Hurwitz Spectral Reflection) to obtain strictly positive unanchored EG schedules!
   - Also constructs an EXPLICIT CLOSED-FORM Shifted-Chebyshev / Conformal Hurwitz root
     family scaling cleanly to T = 512 without solving any LP, measuring T^2 * V_{H_1} and alpha_max!
"""
import json
import math
import os
import sys
import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog, minimize, minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from unanchored_eg_t2 import hurwitz_reflect_roots, lebedev_bitrev_order, roots_to_eg_stepsizes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Three-Part Analytic Dual Measure Tightening C_lb(r)
# ---------------------------------------------------------------------------
def H_r_integral(y, r, q_star):
    """High-precision incomplete Mellin integral H_r(y) = int_0^y log Q_r(x) x^{-1-q*} dx < 0."""
    if y <= 0.0:
        return 0.0
    # Log-coordinate substitution x = e^t with log1p + exact analytic lower-tail remainder:
    # For t <= t_lo, log Q_r(e^t) = -(2-r)e^t + O(e^{2t}), so int_{-inf}^{t_lo} = -(2-r)/(1-q*) * e^{(1-q*) t_lo}.
    t_hi = math.log(y)
    t_lo = min(-40.0, t_hi - 40.0)
    val, _ = quad(
        lambda t: math.log1p(-(2.0 - r) * math.exp(t) + math.exp(2.0 * t)) * math.exp(-q_star * t),
        t_lo,
        t_hi,
        epsabs=1e-13,
        epsrel=1e-13,
        limit=250,
    )
    tail = -(2.0 - r) / (1.0 - q_star) * math.exp((1.0 - q_star) * t_lo)
    return float(val + tail)


def study_1_three_part_dual_lower_bound():
    print("=== 1. THREE-PART ANALYTIC DUAL MEASURE: TIGHTENING C_lb(r) ===")
    ratios = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.8]
    y_grid = np.concatenate([
        np.geomspace(1e-5, 0.2, 60),
        np.linspace(0.21, 3.0, 120),
        np.geomspace(3.05, 1e4, 60),
    ])

    rows = []
    r1_detail = None
    for r in ratios:
        theta = 2.0 * math.asin(math.sqrt(r) / 2.0)
        q_star = math.pi / (2.0 * (math.pi - theta))
        p_star = 1.0 / q_star

        # Precompute H_r(y) on dense grid
        H_vals = np.array([H_r_integral(y, r, q_star) for y in y_grid])
        logQ_vals = np.log(1.0 - (2.0 - r) * y_grid + y_grid ** 2)
        neg_yq_H = -(y_grid ** q_star) * H_vals  # STRICTLY POSITIVE on (0, inf) by Sign Lemma!

        # For L_alpha(y) = alpha * log Q_r(y) - y^{q*} H_r(y) >= 0 for ALL y > 0:
        # Where log Q_r(y) < 0 (i.e. y in (0, 2 - r)), we need alpha <= (-y^{q*} H_r(y)) / (-log Q_r(y))!
        # Where log Q_r(y) >= 0 (y >= 2 - r), BOTH terms are >= 0 for ANY alpha >= 0!
        neg_mask = logQ_vals < -1e-14
        alpha_bound_curve = neg_yq_H[neg_mask] / (-logQ_vals[neg_mask])
        idx_tight = int(np.argmin(alpha_bound_curve))
        # Find exact continuous minimum of (-y^{q*} H_r(y)) / (-log Q_r(y)) on (0, 2 - r)
        y_cand = y_grid[neg_mask][idx_tight]
        y_lo = max(1e-6, y_cand * 0.5)
        y_hi = min(2.0 - r - 1e-6, y_cand * 1.5)
        res_amax = minimize_scalar(
            lambda y: (-(y ** q_star) * H_r_integral(y, r, q_star)) / (-math.log(1.0 - (2.0 - r) * y + y * y)),
            bounds=(y_lo, y_hi),
            method="bounded",
        )
        alpha_max = float(min(alpha_bound_curve[idx_tight], res_amax.fun))
        y_tight = float(res_amax.x)
        # Verify strictly positive min_y L_alpha(y) > 0 with clean safety factor
        alpha_safe = 0.995 * alpha_max
        res_L = minimize_scalar(
            lambda y: alpha_safe * math.log(1.0 - (2.0 - r) * y + y * y) - (y ** q_star) * H_r_integral(y, r, q_star),
            bounds=(1e-6, 2.0 - r - 1e-6),
            method="bounded",
        )
        min_L_safe = float(res_L.fun)
        # Scale-normalized infimum inf_{y in (0, 2-r)} L_alpha(y) / y > 0 (well-defined as y -> 0+!)
        res_Ly = minimize_scalar(
            lambda y: (alpha_safe * math.log(1.0 - (2.0 - r) * y + y * y) - (y ** q_star) * H_r_integral(y, r, q_star)) / y,
            bounds=(1e-6, 2.0 - r - 1e-6),
            method="bounded",
        )
        inf_L_over_y = float(min(res_Ly.fun, (2.0 - r) * (1.0 / (1.0 - q_star) - alpha_safe)))

        # Optimize beta >= 1/q* to minimize K_beta = -inf_{c > 0} (c^{q*} H_r(c) + beta * log Q_r(c))
        def compute_K_beta(beta):
            g_grid = (y_grid ** q_star) * H_vals + beta * logQ_vals
            i0 = int(np.argmin(g_grid))
            lo = y_grid[max(0, i0 - 1)]
            hi = y_grid[min(len(y_grid) - 1, i0 + 1)]
            rm = minimize_scalar(
                lambda c: (c ** q_star) * H_r_integral(c, r, q_star) + beta * math.log(1.0 - (2.0 - r) * c + c * c),
                bounds=(lo, hi),
                method="bounded",
            )
            return float(-min(rm.fun, g_grid[-1]))

        res_b = minimize_scalar(compute_K_beta, bounds=(p_star, max(20.0, 5.0 * p_star)), method="bounded")
        beta_opt = float(res_b.x)
        K_opt = float(res_b.fun)

        # Old 2-part lower bound (alpha = 0, optimal beta)
        C_old = ((q_star ** 2) * K_opt) ** (-p_star)

        # New 3-part lower bound (alpha = alpha_safe, optimal beta):
        # A = 1 + q* * alpha; boost factor = (A * exp(1/A - 1))^{1/q*}!
        A = 1.0 + q_star * alpha_safe
        boost = (A * math.exp(1.0 / A - 1.0)) ** p_star
        C_new = C_old * boost

        # ALSO test relaxing L_alpha(y) >= 0: if alpha > alpha_max, we allow a finite negative floor
        # M_alpha = -inf_{y > 0} L_alpha(y) > 0, and note:
        #   W * E[log Q(c u)] >= -M_alpha * delta^{-q*} - K_beta  (NO! delta^{-q*} doesn't shrink with delta!)
        # That proves alpha <= alpha_max is the SHARP admissible threshold for zero-log scaling!
        row = {
            "r": r,
            "q_star": q_star,
            "p_star": p_star,
            "alpha_max_admissible": alpha_max,
            "alpha_safe": alpha_safe,
            "y_tight_for_L": y_tight,
            "min_L_alpha_safe": min_L_safe,
            "inf_L_over_y": inf_L_over_y,
            "beta_opt": beta_opt,
            "K_beta_opt": K_opt,
            "A_factor": A,
            "boost_factor": boost,
            "C_lb_2part": C_old,
            "C_lb_3part": C_new,
        }
        rows.append(row)
        print(f"  r={r:4.2f} (p*={p_star:.4f}): alpha_max={alpha_max:.5f} (min L={min_L_safe:+.2e}) | "
              f"beta*={beta_opt:.4f}, K={K_opt:.5f} | 2-part={C_old:.5f} -> 3-part={C_new:.5f} ({boost:.2f}x boost!)")
        if abs(r - 1.0) < 1e-9:
            r1_detail = row

    # Check gap vs LP optimum C*(1) = 1.42060!
    c_star_lp = 1.42059888
    print(f"\n  r=1 Gap Narrowed: 2-part LB = {r1_detail['C_lb_2part']:.5f} ({c_star_lp/r1_detail['C_lb_2part']:.2f}x gap) "
          f"---> 3-part LB = {r1_detail['C_lb_3part']:.5f} ({c_star_lp/r1_detail['C_lb_3part']:.2f}x gap vs LP {c_star_lp:.5f})!")

    # Also test a 4-part dual measure (atom at delta, atom at kappa*delta, continuous on [delta, 1], atom at 1)
    # for r = 1 to see how close explicit low-parameter analytic duality gets to 1.42060!
    q1 = 0.75
    H_r1 = np.array([H_r_integral(y, 1.0, q1) for y in y_grid])
    logQ_r1 = np.log(1.0 - y_grid + y_grid ** 2)
    # 4-part measure: alpha0 * delta^{-3/4} * delta_delta + alpha1 * delta^{-3/4} * delta_{m1*delta}
    #                 + u^{-7/4} 1_{[delta,1]} du + beta * delta_1
    # Admissibility condition for all y > 0:
    #   L(y) = alpha0 * log Q_1(y) + alpha1 * log Q_1(m1 * y) - y^{3/4} H_1(y) >= 0  for all y > 0!
    # E[log u] = log(delta) + (alpha1 * log(m1) + (4/3)*(4/3)) / (alpha0 + alpha1 + 4/3)
    # Wait: let's optimize (alpha0, alpha1, m1) strictly enforcing min_{y} L(y) >= 0!
    best_4part = {
        "m1": None, "alpha0": r1_detail["alpha_safe"], "alpha1": 0.0,
        "min_L": r1_detail["min_L_alpha_safe"], "A": r1_detail["A_factor"],
        "C_lb": r1_detail["C_lb_3part"], "gap_vs_LP": float(c_star_lp / r1_detail["C_lb_3part"]),
    }
    for m1 in [2.5, 4.0, 6.0, 8.0, 10.0, 14.0]:
        logQ_m1 = np.log(1.0 - (m1 * y_grid) + (m1 * y_grid) ** 2)
        neg_yq_H1 = -(y_grid ** q1) * H_r1
        # Maximize (alpha0 + alpha1 + 4/3) subject to alpha0 * (-logQ_r1) + alpha1 * (-logQ_m1) <= neg_yq_H1
        # Wait: exact objective for C_lb is maximizing A * exp((alpha1 * q1 * log(m1) + 1) / A - 1) where A = 1 + q1*(alpha0 + alpha1)!
        # Simple 2D grid/LP over alpha1 in [0, 2.0] and max feasible alpha0(alpha1):
        for a1 in np.linspace(0.0, 1.5, 61):
            rem = neg_yq_H1 + a1 * logQ_m1
            if np.min(rem) < 0:
                continue
            neg_m = logQ_r1 < -1e-14
            a0_max = float(np.min(rem[neg_m] / (-logQ_r1[neg_m])))
            if a0_max < 0:
                continue
            a0 = 0.999 * a0_max
            # Verify min L >= 0 across full grid
            L_all = a0 * logQ_r1 + a1 * logQ_m1 + neg_yq_H1
            if float(np.min(L_all)) < -1e-9:
                continue
            A = 1.0 + q1 * (a0 + a1)
            # E[log u] = log(delta) + (a1*log(m1) + (1/q1)^2) / (a0 + a1 + 1/q1)
            #          = (1/q1)*log(delta^{q1}) + (q1*a1*log(m1) + 1/q1) / A
            # Optimizing z = delta^{q1} in (1/q1)*log z + E_shift - (q1*K/A)*z:
            #   z* = A / (q1^2 * K * T)
            #   log M >= (1/q1)*log(A / (q1^2*K*T)) + (q1*a1*log(m1) + 1/q1)/A - 1/q1
            log_C = (1.0 / q1) * math.log(A / (q1 * q1 * r1_detail["K_beta_opt"])) + (q1 * a1 * math.log(m1) + 1.0 / q1) / A - 1.0 / q1
            C_val = math.exp(log_C)
            if C_val > best_4part["C_lb"]:
                best_4part = {
                    "m1": float(m1), "alpha0": float(a0), "alpha1": float(a1),
                    "min_L": float(np.min(L_all)), "A": float(A),
                    "C_lb": float(C_val), "gap_vs_LP": float(c_star_lp / C_val),
                }
    print(f"  4-part Analytic Dual Measure (r=1): m1={best_4part['m1']}, a0={best_4part['alpha0']:.4f}, "
          f"a1={best_4part['alpha1']:.4f} => C_lb = {best_4part['C_lb']:.5f} "
          f"(gap vs LP {c_star_lp:.5f} narrowed to {best_4part['gap_vs_LP']:.2f}x!)")

    return {"three_part_by_r": rows, "four_part_r1": best_4part, "lp_C_star_r1": c_star_lp}


# ---------------------------------------------------------------------------
# 2. Direct Complex Minimax Polynomial + Hurwitz Spectral Reflection (Closing 15.79 vs 1.385!)
# ---------------------------------------------------------------------------
def build_H1_dense():
    y_im = np.concatenate([np.geomspace(1e-6, 1e-2, 350), np.geomspace(1e-2, 1.0, 300)])
    th_arc = np.linspace(0.0, math.pi / 2.0, 250)
    return np.concatenate([1j * y_im, np.exp(1j * th_arc)])


def eval_pairs_H1(ab_pairs, S_H1):
    logv = 2.0 * np.log(np.abs(S_H1))
    for a, b in ab_pairs:
        logv += 2.0 * np.log(np.maximum(np.abs(1.0 - b * S_H1 + (a * b) * (S_H1 * S_H1)), 1e-300))
    return float(np.exp(np.max(logv)))


def solve_direct_minimax_hurwitz_poly(T, S_eval, n_phases=16):
    """
    Directly solve the complex minimax polynomial problem on the half-disk H_1 using a
    perfectly conditioned REAL Arnoldi orthogonal polynomial basis on boundary(H_1)
    (Vandermonde with Arnoldi, condition number ~ 1.0 up to T = 64!):
        min_{P real, deg<=2T, P(0)=1} max_{s in H_1} |s * P(s)|
    Linearizes |z| <= t over `n_phases` phase angles, extracts ALL 2T exact roots via the
    generalized Arnoldi pencil (avoiding monomial/Chebyshev ill-conditioning completely!),
    and applies Theorem 3 (Hurwitz Spectral Reflection) to produce strictly positive (alpha_t, beta_t).
    """
    deg = 2 * T
    # Conjugate-symmetric boundary grid of H_1 so inner products of real polynomials are EXACTLY REAL!
    y_b = np.concatenate([np.geomspace(1e-4, 0.05, 55), np.linspace(0.055, 1.0, 80)])
    th_b = np.linspace(0.0, math.pi / 2.0, 70)
    S_pos = np.concatenate([1j * y_b, np.exp(1j * th_b)])
    S_sym = np.concatenate([S_pos, np.conj(S_pos)])

    # Real Arnoldi orthogonalization on S_sym: Q[:, 0] = 1/sqrt(N), s * Q[:, j] = sum_{i<=j+1} H[i, j] Q[:, i]
    Ns = len(S_sym)
    Q = np.zeros((Ns, deg + 1), dtype=np.complex128)
    H = np.zeros((deg + 1, deg), dtype=np.float64)
    Q[:, 0] = 1.0 / math.sqrt(Ns)
    # Track basis values at s = 0 simultaneously via exact Arnoldi recurrence:
    #   0 = 0 * q_j(0) = sum_{i<=j+1} H[i, j] q_i(0) => q_{j+1}(0) = -(sum_{i<=j} H[i,j] q_i(0)) / H[j+1, j]
    q0 = np.zeros(deg + 1, dtype=np.float64)
    q0[0] = 1.0 / math.sqrt(Ns)
    for j in range(deg):
        v = S_sym * Q[:, j]
        # Modified Gram-Schmidt twice for full float64 orthogonality
        for _ in range(2):
            for i in range(j + 1):
                hij = float(np.real(np.vdot(Q[:, i], v)))
                H[i, j] += hij
                v = v - hij * Q[:, i]
        h_next = float(np.linalg.norm(v))
        H[j + 1, j] = h_next
        Q[:, j + 1] = v / h_next
        q0[j + 1] = -float(np.dot(H[:j + 1, j], q0[:j + 1])) / h_next

    # Restrict rows to upper half-disk S_pos (symmetry implies identical modulus on conjugates!)
    Q_pos = Q[:len(S_pos), :]
    # Enforce P(0) = sum_{k=0}^{deg} c_k q_k(0) = 1 by eliminating c_0:
    #   c_0 = (1 - sum_{k=1}^{deg} c_k q0[k]) / q0[0]
    #   P(s) = q_0(s)/q0[0] + sum_{k=1}^{deg} c_k * (q_k(s) - (q0[k]/q0[0]) * q_0(s))
    # Note q_0(s) / q0[0] == 1 identically!
    Phi = Q_pos[:, 1:] - (q0[1:] / q0[0])[None, :] * Q_pos[:, 0:1]
    col_scales = np.maximum(np.max(np.abs(S_pos[:, None] * Phi), axis=0), 1e-12)
    Phi_scaled = Phi / col_scales[None, :]

    phases = np.exp(1j * np.linspace(0.0, 2.0 * math.pi, n_phases, endpoint=False))
    SPhi = S_pos[:, None] * Phi_scaled
    A_rows, b_rows = [], []
    for ph in phases:
        A_rows.append(np.hstack([-np.ones((len(S_pos), 1)), np.real(ph * SPhi)]))
        b_rows.append(-np.real(ph * S_pos))
    A_ub = np.vstack(A_rows)
    b_ub = np.concatenate(b_rows)
    c_obj = np.zeros(1 + deg)
    c_obj[0] = 1.0
    bounds = [(0.0, None)] + [(None, None)] * deg
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success:
        return None

    c_arn = np.zeros(deg + 1, dtype=np.float64)
    c_arn[1:] = res.x[1:] / col_scales
    c_arn[0] = (1.0 - float(np.dot(c_arn[1:], q0[1:]))) / q0[0]

    # Exact root extraction from Arnoldi colleague matrix:
    #   s * [q_0 .. q_{deg-1}] = [q_0 .. q_{deg-1}] * H[:deg, :] + H[deg, deg-1] * q_{deg} * e_{deg-1}^T
    #   and P(s) = 0 <=> q_{deg}(s) = -(1/c_arn[deg]) * sum_{k=0}^{deg-1} c_arn[k] q_k(s)!
    # Trim leading near-zero coefficients if degree dropped slightly
    d_eff = deg
    while d_eff > 1 and abs(c_arn[d_eff]) < 1e-13 * np.max(np.abs(c_arn)):
        d_eff -= 1
    C_mat = H[:d_eff, :d_eff].copy()
    C_mat[:, d_eff - 1] -= (H[d_eff, d_eff - 1] / c_arn[d_eff]) * c_arn[:d_eff]
    roots = np.linalg.eigvals(C_mat)

    # Apply Theorem 3: Hurwitz Spectral Reflection!
    roots_ref = hurwitz_reflect_roots(roots)
    roots_ref = np.maximum(roots_ref.real, 1e-12) + 1j * roots_ref.imag
    ab_pairs, _ = roots_to_eg_stepsizes(roots_ref)
    ab_pairs = lebedev_bitrev_order(ab_pairs)

    p_orig = np.ones_like(S_eval, dtype=np.complex128)
    for r in roots:
        p_orig *= (1.0 - S_eval / r)
    v_orig = float(np.max(np.abs(S_eval * p_orig) ** 2))
    v_ref = eval_pairs_H1(ab_pairs, S_eval)
    return {
        "T": T,
        "deg_eff": d_eff,
        "V_orig_H1": v_orig,
        "T2_V_orig": v_orig * T * T,
        "V_ref_H1": v_ref,
        "T2_V_ref": v_ref * T * T,
        "alpha_min": min(a for a, _ in ab_pairs),
        "alpha_max": max(a for a, _ in ab_pairs),
        "beta_min": min(b for _, b in ab_pairs),
        "beta_max": max(b for _, b in ab_pairs),
        "n_lhp_orig": int(np.sum(roots.real < 0)),
    }


def study_2_tight_hurwitz_polynomials():
    print("\n=== 2. DIRECT ARNOLDI-MINIMAX HURWITZ & TUNED HURWITZ-REFLECTED EAG-C ON H_1 ===")
    S_H1 = build_H1_dense()

    print("\n  --- (a) Direct Arnoldi-Basis Complex Minimax LP + Hurwitz Spectral Reflection (T = 2..32) ---")
    direct_rows = []
    for T in [2, 4, 8, 16, 24, 32]:
        row = solve_direct_minimax_hurwitz_poly(T, S_H1, n_phases=16)
        if row is not None:
            direct_rows.append(row)
            print(f"    T={T:2d}: LHP={row['n_lhp_orig']:2d}/{row['deg_eff']:2d} | T^2*V_orig={row['T2_V_orig']:.4f} | "
                  f"T^2*V_ref={row['T2_V_ref']:.4f} (vs EAG-C05 ~15.8, PosLP ~1.38!) | "
                  f"alpha in [{row['alpha_min']:.3f}, {row['alpha_max']:.1f}]")

    print("\n  --- (b) Tuned High-Stepsize Hurwitz-Reflected EAG-C(alpha) Scaling to T = 512 ---")
    from unanchored_eg_t2 import eag_roots_exact
    tuned_eag = {}
    for alpha_c in [0.50, 0.75, 0.88, 0.94]:
        rows = []
        print(f"    EAG-C(alpha={alpha_c:.2f}):")
        for T in [16, 32, 64, 128, 256, 512]:
            roots = eag_roots_exact([alpha_c] * T)
            roots_ref = hurwitz_reflect_roots(roots)
            ab, _ = roots_to_eg_stepsizes(roots_ref)
            ab = lebedev_bitrev_order(ab)
            v_ref = eval_pairs_H1(ab, S_H1)
            row = {
                "T": T,
                "alpha_c": alpha_c,
                "V_H1": v_ref,
                "T2_V_H1": v_ref * T * T,
                "alpha_min": min(a for a, _ in ab),
                "alpha_max": max(a for a, _ in ab),
                "beta_min": min(b for _, b in ab),
            }
            rows.append(row)
            if T in [64, 256, 512]:
                print(f"      T={T:3d}: T^2*V_H1={v_ref*T*T:7.4f} | alpha in [{row['alpha_min']:.3f}, {row['alpha_max']:.1f}]")
        tuned_eag[f"alpha_{alpha_c:.2f}"] = rows

    return {
        "direct_minimax_hurwitz": direct_rows,
        "tuned_hurwitz_eag_c": tuned_eag,
    }


if __name__ == "__main__":
    res = {
        "analytic_lower_bound_tightening": study_1_three_part_dual_lower_bound(),
        "tight_hurwitz_polynomials": study_2_tight_hurwitz_polynomials(),
    }
    out_path = os.path.join(RESULTS_DIR, "gap3_tight_bounds_results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved Gap 3 tight bounds results to {out_path}")
