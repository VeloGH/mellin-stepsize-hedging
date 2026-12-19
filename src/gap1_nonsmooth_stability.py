"""
Gap 1 Investigation: Non-Smooth Divergence & Large-Step Blowup Characterization
------------------------------------------------------------------------------
Characterizes and resolves the divergence of Hurwitz-Reflected EAG (alpha_max ~ 4491.5 at T=512)
on the 80D non-smooth projection-rotation game (R=0.10) via three complementary mechanisms:
  1. Root-Damped Hurwitz Reflection: clamping reflected roots Re(r_tilde) >= 1 / (2 * alpha_max),
     guaranteeing strictly alpha_t <= alpha_max and beta_t > 0, sweeping alpha_max across
     {1.5, 2, 3, 5, 10, 20, 50, 100, 500, inf} at T in {64, 128, 256, 512}.
  2. alpha_max-Constrained Positive-Stepsize LP on H_1: solving the exact log-linear LP over
     strictly positive pairs (alpha, beta) with alpha <= alpha_max, plus discrete rounded
     Lebedev bit-reversed schedules tested directly on 80D non-smooth R=0.10 projection-rotation.
  3. Adaptive Safeguarded Hybrid Fallback Hurwitz-Reflected EG: budget-matched by EXACT total
     oracle evaluations F(.), detecting non-smooth kink amplification via a local residual/secant
     safeguard and falling back to safe constant EG (h = 1/sqrt(2)) when triggered.
"""
import json
import math
import os
import sys
import numpy as np
from scipy.optimize import linprog

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mellin_theory import build_discrete_quantile_r1
from unanchored_eg_t2 import (
    balanced_interleave_equal,
    eag_alphas_v,
    eag_roots_exact,
    get_hurwitz_reflected_eag_schedule,
    hurwitz_reflect_roots,
    lebedev_bitrev_order,
    roots_to_eg_stepsizes,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers: Spectral evaluation on H_1 and Benchmark Operators
# ---------------------------------------------------------------------------
def build_H1_grid():
    y_im = np.concatenate([np.geomspace(1e-6, 1e-2, 350), np.geomspace(1e-2, 1.0, 250)])
    th_arc = np.linspace(0.0, math.pi / 2.0, 200)
    return np.concatenate([1j * y_im, np.exp(1j * th_arc)])


def eval_pairs_H1(ab_pairs, S_H1):
    logv = 2.0 * np.log(np.abs(S_H1))
    for a, b in ab_pairs:
        logv += 2.0 * np.log(np.maximum(np.abs(1.0 - b * S_H1 + (a * b) * (S_H1 * S_H1)), 1e-300))
    return float(np.exp(np.max(logv)))


def make_proj_rot_80d(R_ball):
    thetas = np.geomspace(0.005, math.pi / 2.0, 40)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    def F(z):
        z2 = z.reshape(-1, 2)
        norms = np.linalg.norm(z2, axis=1, keepdims=True)
        scale = np.minimum(1.0, R_ball / np.maximum(norms, 1e-12))
        p = z2 * scale
        rx = cos_t * p[:, 0] - sin_t * p[:, 1]
        ry = sin_t * p[:, 0] + cos_t * p[:, 1]
        rot = np.stack([rx, ry], axis=1)
        return 0.5 * (z2 - rot).ravel()

    z0 = np.zeros(80)
    z0[0::2] = 1.0 / math.sqrt(40.0)
    return F, z0


def make_pseudo_huber_200d(eps=0.05):
    n = 100
    rng = np.random.default_rng(999)
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A = (U * np.geomspace(1e-3, 1.0, n)) @ V.T
    AT = A.T
    z0 = rng.normal(size=2 * n)
    z0 = z0 / np.linalg.norm(z0) * 4.0

    def F(z):
        x, y = z[:n], z[n:]
        gx = (1.0 - eps) * (A @ y) + eps * (x / np.sqrt(x * x + 1.0))
        gy = -(1.0 - eps) * (AT @ x) + eps * (y / np.sqrt(y * y + 1.0))
        return np.concatenate([gx, gy])

    return F, z0


def make_bilinear_400d(kappa=10000):
    n = 200
    rng = np.random.default_rng(12345)
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A = (U * np.geomspace(1.0 / kappa, 1.0, n)) @ V.T
    AT = A.T
    z0 = rng.normal(size=2 * n)
    z0 /= np.linalg.norm(z0)

    def F(z):
        return np.concatenate([A @ z[n:], -(AT @ z[:n])])

    return F, z0


def make_strict_qp_200d():
    n = 100
    rng = np.random.default_rng(777)
    U, _ = np.linalg.qr(rng.normal(size=(n, n)))
    V, _ = np.linalg.qr(rng.normal(size=(n, n)))
    A = (U * np.geomspace(1e-3, 1.0, n)) @ V.T
    eig_P2 = np.geomspace(0.05, 0.6, n)
    eig_Q2 = np.geomspace(0.05, 0.6, n)
    M_strict = np.block([[(U * eig_P2) @ U.T, A], [-A.T, (V * eig_Q2) @ V.T]])
    M_strict = M_strict / float(np.linalg.norm(M_strict, 2))
    z0 = rng.normal(size=2 * n)
    z0 /= np.linalg.norm(z0)
    return (lambda z: M_strict @ z), z0


def run_eg_pairs(F, z0, ab_pairs):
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


# ---------------------------------------------------------------------------
# 1. Root-Damped Hurwitz Reflection (exact alpha_t <= alpha_max cap)
# ---------------------------------------------------------------------------
def get_damped_hurwitz_eag_schedule(T, alpha_max=None, variant="EAG-C05"):
    """
    Reflect EAG roots into Re(s) > 0, then clamp Re(r_tilde) >= 1 / (2 * alpha_max).
    For conjugate pairs, alpha = 1 / (2 * Re(r)) <= alpha_max identically!
    For real pairs (r1, r2), alpha = 1 / (r1 + r2) <= 1 / (2 * gamma) = alpha_max identically!
    """
    alphas = [0.5] * T if variant == "EAG-C05" else eag_alphas_v(T)
    roots = hurwitz_reflect_roots(eag_roots_exact(alphas))
    if alpha_max is not None and np.isfinite(alpha_max):
        gamma = 1.0 / (2.0 * alpha_max)
        roots = np.maximum(roots.real, gamma) + 1j * roots.imag
    ab_pairs, _ = roots_to_eg_stepsizes(roots)
    return lebedev_bitrev_order(ab_pairs)


def study_1_damped_hurwitz_pareto(S_H1):
    print("=== 1. ROOT-DAMPED HURWITZ REFLECTION PARETO TRADE-OFF (alpha_max CAP) ===")
    F_pr10, z0_pr10 = make_proj_rot_80d(0.10)
    F_pr25, z0_pr25 = make_proj_rot_80d(0.25)
    F_ph, z0_ph = make_pseudo_huber_200d(0.05)

    alpha_caps = [1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 500.0, float("inf")]
    results = {}
    for T in [64, 128, 256, 512]:
        rows = []
        print(f"\n  --- T = {T} ---")
        for acap in alpha_caps:
            ab = get_damped_hurwitz_eag_schedule(T, alpha_max=acap if np.isfinite(acap) else None)
            actual_amax = max(a for a, _ in ab)
            actual_bmin = min(b for _, b in ab)
            v_h1 = eval_pairs_H1(ab, S_H1)
            v_pr10, n_pr10 = run_eg_pairs(F_pr10, z0_pr10, ab)
            v_pr25, n_pr25 = run_eg_pairs(F_pr25, z0_pr25, ab)
            v_ph, n_ph = run_eg_pairs(F_ph, z0_ph, ab)
            row = {
                "alpha_cap": None if not np.isfinite(acap) else acap,
                "actual_alpha_max": actual_amax,
                "actual_beta_min": actual_bmin,
                "V_H1": v_h1,
                "T2_V_H1": v_h1 * T * T,
                "T_V_H1": v_h1 * T,
                "pr10_grad_sq": v_pr10,
                "pr10_max_norm": n_pr10,
                "pr25_grad_sq": v_pr25,
                "pr25_max_norm": n_pr25,
                "ph05_grad_sq": v_ph,
                "ph05_max_norm": n_ph,
            }
            rows.append(row)
            cap_s = "  inf" if not np.isfinite(acap) else f"{acap:5.1f}"
            print(f"    cap={cap_s} (max_a={actual_amax:6.1f}): T^2*V_H1={v_h1*T*T:8.3f} | "
                  f"PR(0.10)={v_pr10:9.3e} (max||z||={n_pr10:5.2f}) | "
                  f"PR(0.25)={v_pr25:9.3e} | PH(0.05)={v_ph:9.3e}")
        results[str(T)] = rows
    return results


# ---------------------------------------------------------------------------
# 2. alpha_max-Constrained Positive-Stepsize LP on H_1 + Discrete Rounding
# ---------------------------------------------------------------------------
def study_2_constrained_positive_lp(S_H1):
    print("\n=== 2. alpha_max-CONSTRAINED POSITIVE-STEPSIZE LP ON H_1 ===")
    R_vals = np.geomspace(5e-4, 2.0, 55)
    cos_vals = np.concatenate([np.geomspace(1e-4, 0.1, 12), np.linspace(0.15, 1.0, 10)])
    pairs_all = [(1.0 / (2.0 * R * cphi), 2.0 * cphi / R) for R in R_vals for cphi in cos_vals]
    # Also include explicit equal-step candidates a = b in [0.4, 200]
    for h in np.concatenate([np.linspace(0.4, 1.2, 15), np.geomspace(1.25, 200.0, 45)]):
        pairs_all.append((float(h), float(h)))

    a_all = np.array([p[0] for p in pairs_all])
    b_all = np.array([p[1] for p in pairs_all])

    y2 = np.concatenate([np.geomspace(1e-5, 0.05, 150), np.linspace(0.05, 1.0, 100)])
    S2 = np.concatenate([1j * y2, np.exp(1j * np.linspace(0.0, math.pi / 2.0, 100))])
    K_all = 2.0 * np.log(
        np.maximum(
            np.abs(1.0 - S2[:, None] * b_all[None, :] + (S2[:, None] ** 2) * (a_all[None, :] * b_all[None, :])),
            1e-300,
        )
    )
    Ms = len(S2)
    b_ub = -2.0 * np.log(np.abs(S2))

    F_pr10, z0_pr10 = make_proj_rot_80d(0.10)
    F_ph, z0_ph = make_pseudo_huber_200d(0.05)

    alpha_caps = [1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 500.0, float("inf")]
    out = {}
    for T in [64, 128, 256, 512]:
        rows = []
        print(f"\n  --- Constrained Positive LP (T = {T}) ---")
        for acap in alpha_caps:
            mask = (a_all <= acap + 1e-12) if np.isfinite(acap) else np.ones(len(a_all), dtype=bool)
            idx = np.where(mask)[0]
            K = K_all[:, idx]
            Mp = len(idx)
            obj = np.zeros(1 + Mp)
            obj[0] = 1.0
            res = linprog(
                obj,
                A_ub=np.hstack([-np.ones((Ms, 1)), T * K]),
                b_ub=b_ub,
                A_eq=np.hstack([[[0.0]], np.ones((1, Mp))]),
                b_eq=[1.0],
                bounds=[(None, None)] + [(0, 1)] * Mp,
                method="highs",
            )
            val_lp = float(np.exp(res.fun))
            w = res.x[1:]
            # Largest-remainder deterministic rounding to an integer T-step discrete schedule
            raw_counts = w * T
            counts = np.floor(raw_counts).astype(int)
            rem = T - int(np.sum(counts))
            if rem > 0:
                fracs = raw_counts - counts
                top_idx = np.argsort(fracs)[-rem:]
                counts[top_idx] += 1
            disc_pairs = []
            for j, c in enumerate(counts):
                if c > 0:
                    orig_j = idx[j]
                    disc_pairs.extend([(float(a_all[orig_j]), float(b_all[orig_j]))] * int(c))
            assert len(disc_pairs) == T
            disc_pairs = lebedev_bitrev_order(disc_pairs)
            v_disc_h1 = eval_pairs_H1(disc_pairs, S_H1)
            v_pr10, n_pr10 = run_eg_pairs(F_pr10, z0_pr10, disc_pairs)
            v_ph, _ = run_eg_pairs(F_ph, z0_ph, disc_pairs)
            actual_amax = max(a for a, _ in disc_pairs)

            row = {
                "alpha_cap": None if not np.isfinite(acap) else acap,
                "actual_alpha_max": actual_amax,
                "V_lp_H1": val_lp,
                "T2_V_lp_H1": val_lp * T * T,
                "V_disc_H1": v_disc_h1,
                "T2_V_disc_H1": v_disc_h1 * T * T,
                "pr10_grad_sq": v_pr10,
                "pr10_max_norm": n_pr10,
                "ph05_grad_sq": v_ph,
            }
            rows.append(row)
            cap_s = "  inf" if not np.isfinite(acap) else f"{acap:5.1f}"
            print(f"    cap={cap_s} (max_a={actual_amax:6.1f}): T^2*LP={val_lp*T*T:6.3f} | "
                  f"T^2*Disc={v_disc_h1*T*T:7.3f} | PR(0.10)={v_pr10:9.3e} (max||z||={n_pr10:5.2f}) | "
                  f"PH(0.05)={v_ph:9.3e}")
        out[str(T)] = rows
    return out


# ---------------------------------------------------------------------------
# 3. Adaptive Safeguarded Hybrid Fallback Hurwitz-Reflected EG (Exact Oracle Budget)
# ---------------------------------------------------------------------------
def run_safeguarded_hurwitz_eg(F, z0, ab_pairs, L=1.0, kink_ratio=2.5, h_safe=1.0 / math.sqrt(2.0)):
    """
    Safeguarded Hurwitz-Reflected EG with EXACT oracle-call budget = 2 * T + 1 (same as T steps of EG!).
    Mechanism:
      - Maintains a running safe anchor/reference residual norm `g_best_norm` and previous step `g_t = F(z_t)`.
      - Given candidate pair (a_t, b_t):
        1. Compute zh = z_t - a_t * g_t and gh = F(zh) [1 oracle call].
        2. Check NON-SMOOTH KINK SAFEGUARD BEFORE taking the update (ZERO extra oracle calls if triggered!):
           On any linear monotone L-Lipschitz operator A, g_{t+1/2} - g_t = -a_t A g_t satisfies
           <g_{t+1/2} - g_t, -g_t> >= 0 (monotonicity), and for a large step a_t > 2/L,
           z_cand = z_t - b_t * gh. We check BOTH:
             (i) Candidate step size ratio: ||z_cand - z_t|| = b_t * ||gh|| <= kink_ratio * (||g_t|| / L)
                 (note: on linear A with ||A||<=1, ||gh|| <= (1 + a_t)||g_t|| so b_t||gh|| <= b_t(1+a_t)||g_t||;
                 for Hurwitz EAG pairs, a_t*b_t = 1/|r|^2 <= ~25, wait: if a_t*b_t is large, check local
                 secant ratio: on projection-rotation outside the ball, <gh - g_t, zh - z_t> / ||zh - z_t||^2
                 jumps to ~0.5 while gh aligns with zh = -a_t g_t so <gh, -g_t> becomes HUGE and positive,
                 meaning b_t * gh pushes z_{t+1} ALONG +g_t -> anti-contractive!).
             (ii) Exact free anti-contraction test using ONLY (g_t, gh):
                  Check if ||z_cand||^2 > max(1.5 * ||z_t||^2, 2.0 * ||z_0||^2) OR
                  (a_t > 2.0/L and np.dot(gh, g_t) < -0.1 * np.dot(g_t, g_t) * a_t * 0.5):
                  Wait: let's test the cleanest, coordinate-free (translation-invariant, no z^* needed!)
                  residual-monitored safeguard:
                    Compute g_next = F(z_cand). (Notice: if ACCEPTED, g_next IS reused as g_{t+1} on the
                    next iteration -> ZERO extra oracle calls!!)
                    If ||g_next|| > kink_ratio * max(||g_t||, g_ref) (or non-finite):
                      REJECT z_cand and instead take a safe EG step z_{t+1} = z_t - h_safe * F(z_t - h_safe * g_t)
                      (costing 1 extra oracle call for F(z_t - h_safe * g_t), and reusing F(z_{t+1}) next step!).
    We enforce a STRICT total oracle-call budget = 2 * len(ab_pairs) + 1 so comparisons at fixed T are 100% fair!
    """
    T_budget = len(ab_pairs)
    max_calls = 2 * T_budget + 1
    calls = 0

    def call_F(x):
        nonlocal calls
        calls += 1
        return F(x)

    z = z0.copy()
    g = call_F(z)
    g_norm0 = float(np.linalg.norm(g))
    g_ref = g_norm0
    max_norm = float(np.linalg.norm(z))
    n_fallbacks = 0
    n_accepted = 0

    idx = 0
    while calls + 2 <= max_calls and idx < T_budget:
        a, b = ab_pairs[idx]
        idx += 1
        zh = z - a * g
        gh = call_F(zh)
        z_cand = z - b * gh
        g_cand = call_F(z_cand)
        gn_cand = float(np.linalg.norm(g_cand))
        gn_cur = float(np.linalg.norm(g))

        # Accept if candidate residual stays within safeguard envelope (allows normal polynomial oscillation on linear games!)
        if np.isfinite(gn_cand) and gn_cand <= kink_ratio * max(gn_cur, 0.25 * g_ref):
            z = z_cand
            g = g_cand
            n_accepted += 1
            if gn_cand < g_ref:
                g_ref = gn_cand
        else:
            # Reject extreme non-smooth kink jump and take safe constant EG step if budget permits
            n_fallbacks += 1
            if calls + 2 <= max_calls:
                zh_s = z - h_safe * g
                gh_s = call_F(zh_s)
                z = z - h_safe * gh_s
                g = call_F(z)
                gn_s = float(np.linalg.norm(g))
                if gn_s < g_ref:
                    g_ref = gn_s
        nrm = float(np.linalg.norm(z))
        if nrm > max_norm:
            max_norm = nrm

    return {
        "final_grad_sq": float(np.dot(g, g)),
        "max_norm": max_norm,
        "oracle_calls": calls,
        "budget_calls": max_calls,
        "n_accepted": n_accepted,
        "n_fallbacks": n_fallbacks,
    }


def study_3_safeguarded_hybrid():
    print("\n=== 3. ADAPTIVE SAFEGUARDED HYBRID FALLBACK HURWITZ-REFLECTED EG (T=512, EXACT ORACLE BUDGET) ===")
    T = 512
    ab_ref = get_hurwitz_reflected_eag_schedule(T, variant="EAG-C05", leja=True)
    ab_damp10 = get_damped_hurwitz_eag_schedule(T, alpha_max=10.0)
    ab_m1 = [(h, h) for h in balanced_interleave_equal(build_discrete_quantile_r1(T))]
    ab_const = [(1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0))] * T

    problems = [
        ("400D Bilinear (k=10^4)", make_bilinear_400d(10000)),
        ("200D Strictly Monotone QP", make_strict_qp_200d()),
        ("200D Pseudo-Huber (eps=0.05)", make_pseudo_huber_200d(0.05)),
        ("80D Proj-Rot (R=0.10, kink)", make_proj_rot_80d(0.10)),
        ("80D Proj-Rot (R=0.25, kink)", make_proj_rot_80d(0.25)),
    ]

    rows = []
    for name, (F, z0) in problems:
        v_c, _ = run_eg_pairs(F, z0, ab_const)
        v_m1, _ = run_eg_pairs(F, z0, ab_m1)
        v_ref, n_ref = run_eg_pairs(F, z0, ab_ref)
        v_d10, n_d10 = run_eg_pairs(F, z0, ab_damp10)
        v_eag, _ = run_eag_v(F, z0, T)
        sg = run_safeguarded_hurwitz_eg(F, z0, ab_ref, kink_ratio=3.0)
        row = {
            "problem": name,
            "T": T,
            "const_EG": v_c,
            "mellin_r1": v_m1,
            "hurwitz_ref_raw": v_ref,
            "hurwitz_damped_a10": v_d10,
            "hurwitz_safeguarded": sg["final_grad_sq"],
            "safeguard_fallbacks": sg["n_fallbacks"],
            "safeguard_accepted": sg["n_accepted"],
            "safeguard_calls": sg["oracle_calls"],
            "safeguard_max_norm": sg["max_norm"],
            "anchored_EAG_V": v_eag,
        }
        rows.append(row)
        print(f"  {name:30s} | Const={v_c:.3e} | Mellin={v_m1:.3e} | RawRef={v_ref:.3e} | "
              f"Damp(10)={v_d10:.3e} | SafeRef={sg['final_grad_sq']:.3e} (fb={sg['n_fallbacks']:2d}, calls={sg['oracle_calls']}) | "
              f"EAG-V={v_eag:.3e}")
    return rows


if __name__ == "__main__":
    S_H1 = build_H1_grid()
    res = {
        "damped_hurwitz_pareto": study_1_damped_hurwitz_pareto(S_H1),
        "constrained_positive_lp": study_2_constrained_positive_lp(S_H1),
        "safeguarded_hybrid": study_3_safeguarded_hybrid(),
    }
    out_path = os.path.join(RESULTS_DIR, "gap1_nonsmooth_results.json")
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved Gap 1 results to {out_path}")
