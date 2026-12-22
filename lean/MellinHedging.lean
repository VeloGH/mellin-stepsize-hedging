/-!
# Formal Machine-Checked Proofs for Mellin-Transform Stepsize Hedging

Self-contained Lean 4 formalization (zero external dependencies, zero `sorry`, zero custom axioms)
of all nine core algebraic and spectral theorem families (24 audited theorems total:
23 polymorphic `OrderedCommRing` theorems + 1 zero-axiom `Int` parameter certificate):

  * Theorem A (`eg_rhp_dominance`, `eg_general_rhp_identity`):
      Right Half-Plane Dominance for Equal-Stepsize Extragradient ($r = 1$)
      and Generalized Dominance for all $r \ge 1$.
  * Theorem B (`km_rotation_identity`, `km_factor_ge`, `km_prod_lower_bound`,
               `km_impossibility_bound`):
      Exact Impossibility of Stepsize Hedging for Krasnosel'skii-Mann / Cocoercive Iterations.
  * Theorem C (`eg_ratio_imag_identity`, `eg_heun_phase_transition`, `eg_rhp_dominance_ge_one`):
      General Ratio $r = \beta/\alpha$ Spectral Identity & Phase Transition at $r = 2$ (Heun's RK2).
  * Theorem D (`eg_single_step_floor_id`, `eg_single_step_floor`):
      Single-Step Floor $4(1 - h^2 + h^4) = 3 + (2h^2 - 1)^2 \ge 3$ (i.e. $\ge 3/4$).
  * Theorem E (`hurwitz_reflection_factor_identity`, `hurwitz_reflection_factor_le`,
               `hurwitz_reflection_prod_le`):
      Hurwitz Spectral Reflection Theorem: reflecting left-half-plane roots across the imaginary axis
      pointwise dominates the original polynomial on the entire right half-plane $\mathrm{Re}(s) \ge 0$.
  * Theorem F (`qr_sub_one_identity`, `qr_le_one_on_interval`, `qr_ge_one_above`):
      Sign Lemma algebraic preconditions for $Q_r(x) = 1 - (2-r)x + x^2$.
  * Theorem G (`quantile_stability_r1_iff`, `quantile_stability_general_iff`,
               `quantile_r1_params_valid`):
      Discrete quantile small-$u$ stability equivalences & concrete `Int` certificate.
  * Theorem H (`hurwitz_quad_factor_identity`, `damped_hurwitz_alpha_cap`,
               `three_part_dual_weight_ge`):
      Root-damped Hurwitz step capping & three-part dual weight bound.
  * Theorem I (`rk3_rk4_newton_p3_zero`, `eg_const_opt_balance`):
      Exact Newton power-sum cancellation $\sum w_k^{-3} = 0$ for RK3/RK4 ($\Phi_{Q_p}(3/2) = 0$)
      and optimal constant-EG balance $Q_1(c\mu^2) = Q_1(c)$ at $c(1+\mu^2) = 1$ (Corollary 2).
-/

namespace MellinHedging

open Lean.Grind

/-- Linearly ordered commutative ring extending Lean 4 core's `Lean.Grind.CommRing` and `LE`.
    Satisfied by `ℤ`, `ℚ`, and `ℝ`. -/
class OrderedCommRing (R : Type) extends CommRing R, LE R where
  le_refl : ∀ a : R, a ≤ a
  le_trans : ∀ {a b c : R}, a ≤ b → b ≤ c → a ≤ c
  le_antisymm : ∀ {a b : R}, a ≤ b → b ≤ a → a = b
  add_le_add_left : ∀ {a b : R} (c : R), a ≤ b → c + a ≤ c + b
  mul_nonneg : ∀ {a b : R}, (0 : R) ≤ a → (0 : R) ≤ b → (0 : R) ≤ a * b
  zero_le_one : (0 : R) ≤ (1 : R)
  le_total : ∀ a b : R, a ≤ b ∨ b ≤ a

section OrderLemmas

variable {R : Type} [OCR : OrderedCommRing R]

theorem add_le_add_right {a b : R} (h : a ≤ b) (c : R) : a + c ≤ b + c := by
  have hc1 : a + c = c + a := by grind
  have hc2 : b + c = c + b := by grind
  rw [hc1, hc2]
  exact OCR.add_le_add_left c h

theorem add_le_add {a b c d : R} (h1 : a ≤ b) (h2 : c ≤ d) : a + c ≤ b + d :=
  OCR.le_trans (add_le_add_right h1 c) (OCR.add_le_add_left b h2)

theorem add_nonneg {a b : R} (ha : (0 : R) ≤ a) (hb : (0 : R) ≤ b) : (0 : R) ≤ a + b := by
  have h := add_le_add ha hb
  have hz : (0 : R) + 0 = 0 := by grind
  rw [hz] at h
  exact h

theorem le_add_of_nonneg_right {a b : R} (hb : (0 : R) ≤ b) : a ≤ a + b := by
  have h := OCR.add_le_add_left a hb
  have hz : a + 0 = a := by grind
  rw [hz] at h
  exact h

theorem sub_nonneg_of_le {a b : R} (h : a ≤ b) : (0 : R) ≤ b - a := by
  have h1 := add_le_add_right h (-a)
  have h2 : a + -a = 0 := by grind
  have h3 : b + -a = b - a := by grind
  rw [h2, h3] at h1
  exact h1

theorem le_of_sub_nonneg {a b : R} (h : (0 : R) ≤ b - a) : a ≤ b := by
  have h1 := add_le_add_right h a
  have h2 : (0 : R) + a = a := by grind
  have h3 : (b - a) + a = b := by grind
  rw [h2, h3] at h1
  exact h1

theorem le_of_add_eq_of_nonneg {a b d : R} (heq : a + d = b) (hd : (0 : R) ≤ d) : a ≤ b := by
  rw [← heq]
  exact le_add_of_nonneg_right hd

theorem sq_nonneg (a : R) : (0 : R) ≤ a ^ 2 := by
  have hsq : a ^ 2 = a * a := by grind
  rw [hsq]
  rcases OCR.le_total 0 a with h | h
  · exact OCR.mul_nonneg h h
  · have hn : (0 : R) ≤ -a := by
      have h1 := sub_nonneg_of_le h
      have h2 : (0 : R) - a = -a := by grind
      rw [h2] at h1
      exact h1
    have hmul := OCR.mul_nonneg hn hn
    have hnn : (-a) * (-a) = a * a := by grind
    rw [hnn] at hmul
    exact hmul

theorem mul_le_mul_of_nonneg_left {a b c : R} (hab : a ≤ b) (hc : (0 : R) ≤ c) :
    c * a ≤ c * b := by
  apply le_of_sub_nonneg
  have h := OCR.mul_nonneg hc (sub_nonneg_of_le hab)
  have heq : c * (b - a) = c * b - c * a := by grind
  rw [heq] at h
  exact h

theorem mul_le_mul_of_nonneg_right {a b c : R} (hab : a ≤ b) (hc : (0 : R) ≤ c) :
    a * c ≤ b * c := by
  have h1 : a * c = c * a := by grind
  have h2 : b * c = c * b := by grind
  rw [h1, h2]
  exact mul_le_mul_of_nonneg_left hab hc

theorem mul_le_mul {a b c d : R} (hab : a ≤ b) (hcd : c ≤ d) (hc : (0 : R) ≤ c) (hb : (0 : R) ≤ b) :
    a * c ≤ b * d :=
  OCR.le_trans (mul_le_mul_of_nonneg_right hab hc) (mul_le_mul_of_nonneg_left hcd hb)

theorem two_nonneg : (0 : R) ≤ (2 : R) := by
  have h : (2 : R) = (1 : R) + 1 := by grind
  rw [h]
  exact add_nonneg OCR.zero_le_one OCR.zero_le_one

theorem four_nonneg : (0 : R) ≤ (4 : R) := by
  have h : (4 : R) = (2 : R) * (2 : R) := by grind
  rw [h]
  exact OCR.mul_nonneg two_nonneg two_nonneg

-- ============================================================================
-- THEOREM A & GENERALIZED THEOREM C: Right Half-Plane Dominance for Extragradient
-- ============================================================================

/-- Unified sum-of-squares algebraic identity for general-ratio Extragradient (`β = r α`)
    at any complex point `s = a + i b` with `|s|^2 = a^2 + b^2 = ρ^2`:
      `|1 - r α s + r α^2 s^2|^2 + 2 r α a ((1 - α ρ)^2 + (r - 1) α^2 ρ^2 + 2 α (ρ - a))
        = 1 - r(2 - r) α^2 ρ^2 + r^2 α^4 ρ^4`. -/
theorem eg_general_rhp_identity (α r a b ρ : R) (hrho : a ^ 2 + b ^ 2 = ρ ^ 2) :
    ((1 - r * α * a + r * α ^ 2 * (a ^ 2 - b ^ 2)) ^ 2 +
      (-(r * α * b) + 2 * r * α ^ 2 * a * b) ^ 2) +
    2 * r * α * a * ((1 - α * ρ) ^ 2 + (r - 1) * α ^ 2 * ρ ^ 2 + 2 * α * (ρ - a))
    = 1 - r * (2 - r) * α ^ 2 * ρ ^ 2 + r ^ 2 * α ^ 4 * ρ ^ 4 := by
  grind

/-- Theorem A (Right Half-Plane Dominance for Equal-Stepsize Extragradient, `r = 1`):
    For ALL `h ≥ 0` and ALL `s = a + i b` in the right half-plane (`0 ≤ a ≤ ρ`, `a^2 + b^2 = ρ^2`),
      `|1 - h s + h^2 s^2|^2 ≤ 1 - h^2 |s|^2 + h^4 |s|^4`. -/
theorem eg_rhp_dominance {h a b ρ : R} (hh : (0 : R) ≤ h) (ha : (0 : R) ≤ a) (har : a ≤ ρ)
    (hrho : a ^ 2 + b ^ 2 = ρ ^ 2) :
    (1 - h * a + h ^ 2 * (a ^ 2 - b ^ 2)) ^ 2 + (-(h * b) + 2 * h ^ 2 * a * b) ^ 2
    ≤ 1 - h ^ 2 * ρ ^ 2 + h ^ 4 * ρ ^ 4 := by
  have hid : ((1 - h * a + h ^ 2 * (a ^ 2 - b ^ 2)) ^ 2 + (-(h * b) + 2 * h ^ 2 * a * b) ^ 2) +
      2 * h * a * ((1 - h * ρ) ^ 2 + 2 * h * (ρ - a)) = 1 - h ^ 2 * ρ ^ 2 + h ^ 4 * ρ ^ 4 := by
    grind
  apply le_of_add_eq_of_nonneg hid
  exact OCR.mul_nonneg (OCR.mul_nonneg (OCR.mul_nonneg two_nonneg hh) ha)
    (add_nonneg (sq_nonneg _) (OCR.mul_nonneg (OCR.mul_nonneg two_nonneg hh) (sub_nonneg_of_le har)))

/-- Generalized Theorem C (Right Half-Plane Dominance for ALL ratios `r ≥ 1`):
    For ALL `α ≥ 0`, `r ≥ 1`, and `s = a + i b` with `0 ≤ a ≤ ρ`, `a^2 + b^2 = ρ^2`,
      `|1 - r α s + r α^2 s^2|^2 ≤ 1 - r(2 - r) α^2 ρ^2 + r^2 α^4 ρ^4`. -/
theorem eg_rhp_dominance_ge_one {α r a b ρ : R} (hα : (0 : R) ≤ α) (hr : (1 : R) ≤ r)
    (ha : (0 : R) ≤ a) (har : a ≤ ρ) (hrho : a ^ 2 + b ^ 2 = ρ ^ 2) :
    (1 - r * α * a + r * α ^ 2 * (a ^ 2 - b ^ 2)) ^ 2 + (-(r * α * b) + 2 * r * α ^ 2 * a * b) ^ 2
    ≤ 1 - r * (2 - r) * α ^ 2 * ρ ^ 2 + r ^ 2 * α ^ 4 * ρ ^ 4 := by
  apply le_of_add_eq_of_nonneg (eg_general_rhp_identity α r a b ρ hrho)
  have hr0 : (0 : R) ≤ r := OCR.le_trans OCR.zero_le_one hr
  exact OCR.mul_nonneg (OCR.mul_nonneg (OCR.mul_nonneg (OCR.mul_nonneg two_nonneg hr0) hα) ha)
    (add_nonneg
      (add_nonneg (sq_nonneg _)
        (OCR.mul_nonneg (OCR.mul_nonneg (sub_nonneg_of_le hr) (sq_nonneg α)) (sq_nonneg ρ)))
      (OCR.mul_nonneg (OCR.mul_nonneg two_nonneg hα) (sub_nonneg_of_le har)))

-- ============================================================================
-- THEOREM C: General-Ratio Imaginary-Axis Identity & Heun Phase Transition (r = 2)
-- ============================================================================

/-- Exact spectral identity on the imaginary axis `s = i ω` for ratio `r = β / α`:
      `|(1 - r α^2 ω^2) - i (r α ω)|^2 = 1 - r (2 - r) α^2 ω^2 + r^2 α^4 ω^4`. -/
theorem eg_ratio_imag_identity (α r ω : R) :
    (1 - r * α ^ 2 * ω ^ 2) ^ 2 + (r * α * ω) ^ 2 =
      1 - r * (2 - r) * α ^ 2 * ω ^ 2 + r ^ 2 * α ^ 4 * ω ^ 4 := by
  grind

/-- Theorem C (Heun's RK2 Phase Transition at `r = 2`):
    At `r = 2`, `|1 - 2 α (i ω) + 2 α^2 (i ω)^2|^2 = 1 + (2 α^2 ω^2)^2 ≥ 1` for ALL `α, ω ∈ R`. -/
theorem eg_heun_phase_transition (α ω : R) :
    (1 : R) ≤ (1 - 2 * α ^ 2 * ω ^ 2) ^ 2 + (2 * α * ω) ^ 2 := by
  have hid : (1 : R) + (2 * α ^ 2 * ω ^ 2) ^ 2 = (1 - 2 * α ^ 2 * ω ^ 2) ^ 2 + (2 * α * ω) ^ 2 := by
    grind
  exact le_of_add_eq_of_nonneg hid (sq_nonneg _)

-- ============================================================================
-- THEOREM D: Single-Step Floor for Equal-Stepsize Extragradient
-- ============================================================================

/-- Exact sum-of-squares identity `4 (1 - h^2 + h^4) = 3 + (2 h^2 - 1)^2` (division-free). -/
theorem eg_single_step_floor_id (h : R) :
    3 + (2 * h ^ 2 - 1) ^ 2 = 4 * (1 - h ^ 2 + h ^ 4) := by
  grind

/-- Theorem D: For ALL `h ∈ R`, `4 (1 - h^2 + h^4) ≥ 3` (i.e. `1 - h^2 + h^4 ≥ 3/4`). -/
theorem eg_single_step_floor (h : R) :
    (3 : R) ≤ 4 * (1 - h ^ 2 + h ^ 4) :=
  le_of_add_eq_of_nonneg (eg_single_step_floor_id h) (sq_nonneg _)

-- ============================================================================
-- THEOREM B: Exact Impossibility of Stepsize Hedging for Krasnosel'skii-Mann
-- ============================================================================

/-- Exact algebraic identity on 2D orthogonal rotations `R_theta` (`c^2 + s^2 = 1`, `1 - c = 2 u`):
    `((1 - α) + α c)^2 + (α s)^2 = 1 - 4 α (1 - α) u`. -/
theorem km_rotation_identity (α c s u : R) (hcs : c ^ 2 + s ^ 2 = 1) (hu : 1 - c = 2 * u) :
    ((1 - α) + α * c) ^ 2 + (α * s) ^ 2 = 1 - 4 * α * (1 - α) * u := by
  grind

/-- Pointwise dominance of a single KM step: for ALL `α ∈ R` (including `α > 1`, `α < 0`) and `u ≥ 0`,
    `1 - 4 α (1 - α) u ≥ 1 - u`. -/
theorem km_factor_ge (α u : R) (hu : (0 : R) ≤ u) :
    1 - u ≤ 1 - 4 * α * (1 - α) * u := by
  have hid : (1 - u) + (2 * α - 1) ^ 2 * u = 1 - 4 * α * (1 - α) * u := by grind
  exact le_of_add_eq_of_nonneg hid (OCR.mul_nonneg (sq_nonneg _) hu)

/-- Product of KM spectral amplification factors over any real stepsize schedule `alphas : List R`. -/
def kmProd (u : R) : List R → R
  | [] => 1
  | α :: αs => (1 - 4 * α * (1 - α) * u) * kmProd u αs

theorem one_sub_pow_nonneg {u : R} (hu1 : u ≤ 1) : ∀ n : Nat, (0 : R) ≤ (1 - u) ^ n
  | 0 => by
      have h : (1 - u) ^ 0 = (1 : R) := by grind
      rw [h]; exact OCR.zero_le_one
  | n + 1 => by
      have h : (1 - u) ^ (n + 1) = (1 - u) ^ n * (1 - u) := by grind
      rw [h]
      exact OCR.mul_nonneg (one_sub_pow_nonneg hu1 n) (sub_nonneg_of_le hu1)

/-- Theorem B (Main): For EVERY horizon `T` and EVERY real stepsize schedule `alphas : List R`
    (allowing arbitrary long steps `α > 1` and negative steps `α < 0`),
    `kmProd u alphas ≥ (1 - u)^T` pointwise for all `u ∈ [0, 1]`. -/
theorem km_prod_lower_bound {u : R} (hu0 : (0 : R) ≤ u) (hu1 : u ≤ 1) :
    ∀ alphas : List R, (1 - u) ^ alphas.length ≤ kmProd u alphas
  | [] => by
      have h : (1 - u) ^ (0 : Nat) = (1 : R) := by grind
      simp only [kmProd, List.length_nil]
      rw [h]; exact OCR.le_refl 1
  | α :: αs => by
      simp only [kmProd, List.length_cons]
      have hpow : (1 - u) ^ (αs.length + 1) = (1 - u) * (1 - u) ^ αs.length := by grind
      rw [hpow]
      have hstep : 1 - u ≤ 1 - 4 * α * (1 - α) * u := km_factor_ge α u hu0
      have ih : (1 - u) ^ αs.length ≤ kmProd u αs := km_prod_lower_bound hu0 hu1 αs
      have hpow_nn : (0 : R) ≤ (1 - u) ^ αs.length := one_sub_pow_nonneg hu1 αs.length
      have hfac_nn : (0 : R) ≤ 1 - 4 * α * (1 - α) * u :=
        OCR.le_trans (sub_nonneg_of_le hu1) hstep
      exact mul_le_mul hstep ih hpow_nn hfac_nn

/-- Corollary (KM Impossibility Bound): For EVERY `u ∈ [0, 1]` and EVERY real schedule `alphas : List R`:
    `4 u * kmProd u alphas ≥ 4 u * (1 - u)^T`.
    Evaluating at `u = 1 / (T + 1)` gives the exact optimal rate lower bound `4/(T+1) * (1 - 1/(T+1))^T`. -/
theorem km_impossibility_bound {u : R} (hu0 : (0 : R) ≤ u) (hu1 : u ≤ 1) (alphas : List R) :
    4 * u * (1 - u) ^ alphas.length ≤ 4 * u * kmProd u alphas :=
  mul_le_mul_of_nonneg_left (km_prod_lower_bound hu0 hu1 alphas) (OCR.mul_nonneg four_nonneg hu0)

-- ============================================================================
-- THEOREM E: Hurwitz Spectral Reflection Theorem
-- ============================================================================

/-- Exact algebraic identity behind the Hurwitz Spectral Reflection Theorem:
    for `s = x + i y` and root `r = -a + i b` reflected to `r_tilde = a + i b`,
      `((x - a)^2 + (y - b)^2) + 4 a x = (x + a)^2 + (y - b)^2`. -/
theorem hurwitz_reflection_factor_identity (x y a b : R) :
    ((x - a) ^ 2 + (y - b) ^ 2) + 4 * a * x = (x + a) ^ 2 + (y - b) ^ 2 := by
  grind

/-- Pointwise dominance of a single reflected linear factor on the right half-plane `x ≥ 0`. -/
theorem hurwitz_reflection_factor_le {x y a b : R} (hx : (0 : R) ≤ x) (ha : (0 : R) ≤ a) :
    (x - a) ^ 2 + (y - b) ^ 2 ≤ (x + a) ^ 2 + (y - b) ^ 2 :=
  le_of_add_eq_of_nonneg (hurwitz_reflection_factor_identity x y a b)
    (OCR.mul_nonneg (OCR.mul_nonneg four_nonneg ha) hx)

/-- Product of squared distances from `s = x + i y` to a list of complex roots `(a_k, b_k)`. -/
def polyNormSq (x y : R) : List (R × R) → R
  | [] => 1
  | (a, b) :: rs => ((x - a) ^ 2 + (y - b) ^ 2) * polyNormSq x y rs

theorem polyNormSq_nonneg (x y : R) : ∀ rs : List (R × R), (0 : R) ≤ polyNormSq x y rs
  | [] => OCR.zero_le_one
  | (_, _) :: rs =>
      OCR.mul_nonneg (add_nonneg (sq_nonneg _) (sq_nonneg _)) (polyNormSq_nonneg x y rs)

/-- Relational specification of Hurwitz reflection: every root `(a_orig, b)` is either kept
    with `a_orig ≥ 0`, or reflected `(-a, b) ↦ (a, b)` with `a ≥ 0`. -/
inductive HurwitzReflected : List (R × R) → List (R × R) → Prop
  | nil : HurwitzReflected [] []
  | keep {a b : R} {rs1 rs2 : List (R × R)} :
      (0 : R) ≤ a → HurwitzReflected rs1 rs2 → HurwitzReflected ((a, b) :: rs1) ((a, b) :: rs2)
  | flip {a b : R} {rs1 rs2 : List (R × R)} :
      (0 : R) ≤ a → HurwitzReflected rs1 rs2 → HurwitzReflected ((-a, b) :: rs1) ((a, b) :: rs2)

/-- Theorem E (General Hurwitz Spectral Reflection over Arbitrary Finite Root Lists):
    Reflecting every left-half-plane root across the imaginary axis produces a Hurwitz polynomial
    that pointwise dominates the original polynomial on the entire right half-plane `x ≥ 0`. -/
theorem hurwitz_reflection_prod_le {x y : R} (hx : (0 : R) ≤ x)
    {rs_orig rs_refl : List (R × R)} (href : HurwitzReflected rs_orig rs_refl) :
    polyNormSq x y rs_refl ≤ polyNormSq x y rs_orig := by
  induction href with
  | nil => exact OCR.le_refl 1
  | @keep a b rs1 rs2 _ _ ih =>
      simp only [polyNormSq]
      exact mul_le_mul_of_nonneg_left ih (add_nonneg (sq_nonneg (x - a)) (sq_nonneg (y - b)))
  | @flip a b rs1 rs2 ha _ ih =>
      simp only [polyNormSq]
      have hsub : x - -a = x + a := by grind
      rw [hsub]
      exact mul_le_mul (hurwitz_reflection_factor_le (y := y) (b := b) hx ha) ih
        (polyNormSq_nonneg x y rs2) (add_nonneg (sq_nonneg (x + a)) (sq_nonneg (y - b)))

-- ============================================================================
-- THEOREM F: Sign Lemma Algebraic Preconditions for Q_r(x) = 1 - (2-r)x + x^2
-- ============================================================================

/-- Exact algebraic decomposition of `Q_r(x) = 1 - (2 - r) x + x^2` around `1`:
      `Q_r(x) + x * ((2 - r) - x) = 1`. -/
theorem qr_sub_one_identity (r x : R) :
    (1 - (2 - r) * x + x ^ 2) + x * ((2 - r) - x) = 1 := by
  grind

/-- Sign Lemma Precondition 1: `Q_r(x) ≤ 1` for all `0 ≤ x ≤ 2 - r`,
    yielding `log Q_r(x) ≤ 0` on `(0, 2 - r]` (and hence `H_r(y) ≤ 0` on `(0, 2 - r]`). -/
theorem qr_le_one_on_interval {r x : R} (hx0 : (0 : R) ≤ x) (hxr : x ≤ 2 - r) :
    1 - (2 - r) * x + x ^ 2 ≤ 1 :=
  le_of_add_eq_of_nonneg (qr_sub_one_identity r x)
    (OCR.mul_nonneg hx0 (sub_nonneg_of_le hxr))

/-- Sign Lemma Precondition 2: `1 ≤ Q_r(x)` for all `x ≥ max(0, 2 - r)`,
    yielding `log Q_r(x) ≥ 0` on `[2 - r, ∞)` (and hence `H_r(y) = -∫_y^∞ ≤ 0` for `y > 2 - r`). -/
theorem qr_ge_one_above {r x : R} (hx0 : (0 : R) ≤ x) (hxr : 2 - r ≤ x) :
    (1 : R) ≤ 1 - (2 - r) * x + x ^ 2 := by
  have hid : (1 : R) + x * (x - (2 - r)) = 1 - (2 - r) * x + x ^ 2 := by grind
  exact le_of_add_eq_of_nonneg hid (OCR.mul_nonneg hx0 (sub_nonneg_of_le hxr))

-- ============================================================================
-- THEOREM G: Discrete Quantile Stability Condition (Division-Free Equivalence)
-- ============================================================================

/-- Division-free equivalence for the equal-stepsize (`r = 1`, `q* = 3/4`) discrete quantile
    small-`u` stability condition: `3 λ c_min ≤ (1 - λ) c_0 ↔ λ (c_0 + 3 c_min) ≤ c_0`. -/
theorem quantile_stability_r1_iff (lam c0 cmin : R) :
    3 * lam * cmin ≤ (1 - lam) * c0 ↔ lam * (c0 + 3 * cmin) ≤ c0 := by
  constructor
  · intro h
    have h1 := add_le_add_right h (lam * c0)
    have hl : 3 * lam * cmin + lam * c0 = lam * (c0 + 3 * cmin) := by grind
    have hr : (1 - lam) * c0 + lam * c0 = c0 := by grind
    rw [hl, hr] at h1
    exact h1
  · intro h
    have h1 := add_le_add_right h (-(lam * c0))
    have hl : lam * (c0 + 3 * cmin) + -(lam * c0) = 3 * lam * cmin := by grind
    have hr : c0 + -(lam * c0) = (1 - lam) * c0 := by grind
    rw [hl, hr] at h1
    exact h1

/-- General-ratio division-free equivalence with rational critical exponent `q* = p / q`
    (clearing denominators `(q - p) > 0`):
      `p λ c_min ≤ (q - p) (1 - λ) c_0 ↔ λ ((q - p) c_0 + p c_min) ≤ (q - p) c_0`. -/
theorem quantile_stability_general_iff (p q lam c0 cmin : R) :
    p * lam * cmin ≤ (q - p) * (1 - lam) * c0 ↔
    lam * ((q - p) * c0 + p * cmin) ≤ (q - p) * c0 := by
  constructor
  · intro h
    have h1 := add_le_add_right h (lam * ((q - p) * c0))
    have hl : p * lam * cmin + lam * ((q - p) * c0) = lam * ((q - p) * c0 + p * cmin) := by grind
    have hr : (q - p) * (1 - lam) * c0 + lam * ((q - p) * c0) = (q - p) * c0 := by grind
    rw [hl, hr] at h1
    exact h1
  · intro h
    have h1 := add_le_add_right h (-(lam * ((q - p) * c0)))
    have hl : lam * ((q - p) * c0 + p * cmin) + -(lam * ((q - p) * c0)) = p * lam * cmin := by grind
    have hr : (q - p) * c0 + -(lam * ((q - p) * c0)) = (q - p) * (1 - lam) * c0 := by grind
    rw [hl, hr] at h1
    exact h1

-- ============================================================================
-- THEOREM H: Root-Damped Hurwitz Factorization & Three-Part Dual Weight Bound
-- ============================================================================

/-- Exact scaled quadratic factorization identity for a conjugate root pair `r = a ± i b`:
      `(a^2 + b^2) - 2 a s + s^2 = (a - s)^2 + b^2`.
    Dividing by `a^2 + b^2 > 0` gives `1 - β s + α β s^2` with `β = 2a/(a^2+b^2) > 0`, `α = 1/(2a) > 0`. -/
theorem hurwitz_quad_factor_identity (a b s : R) :
    (a ^ 2 + b ^ 2) - 2 * a * s + s ^ 2 = (a - s) ^ 2 + b ^ 2 := by
  grind

/-- Exact division-free equivalence for root-damped Hurwitz step capping (`α = 1/(2a) ≤ α_max`):
    if `0 ≤ γ` and `2 γ α_max = 1`, then clamping `γ ≤ a` guarantees `1 ≤ 2 a α_max`. -/
theorem damped_hurwitz_alpha_cap {a gamma amax : R} (hamax : (0 : R) ≤ amax)
    (hga : gamma ≤ a) (hdef : 2 * gamma * amax = 1) :
    (1 : R) ≤ 2 * a * amax := by
  have h1 : 2 * gamma ≤ 2 * a := mul_le_mul_of_nonneg_left hga two_nonneg
  have h2 : (2 * gamma) * amax ≤ (2 * a) * amax := mul_le_mul_of_nonneg_right h1 hamax
  have heq : 2 * gamma * amax = (2 * gamma) * amax := by grind
  rw [← hdef, heq]
  exact h2

/-- Normalization lower bound for the 3-part zero-log dual measure:
      `W = (α + p*) δ^{-q*} + (β - p*) ≥ (α + p*) δ^{-q*}` whenever `p* ≤ β`. -/
theorem three_part_dual_weight_ge {alpha pstar dpow beta : R} (hbeta : pstar ≤ beta) :
    (alpha + pstar) * dpow ≤ (alpha + pstar) * dpow + (beta - pstar) :=
  le_add_of_nonneg_right (sub_nonneg_of_le hbeta)

-- ============================================================================
-- THEOREM I: RK3/RK4 Exact Newton Power-Sum Zero & Corollary 2 Balance Identity
-- ============================================================================

/-- Exact division-free Newton power-sum identity for classical RK3 and RK4 stability polynomials
    `P_p(s) = 1 - s + s^2/2 - s^3/6 + ...` (`e1 = 1`, `2 e2 = 1`, `6 e3 = 1`):
      `6 * (e1^3 - 3 e1 e2 + 3 e3) = 0`, proving `∑ w_k^{-3} = 0` and hence `Φ_{Q_p}(3/2) = 0`. -/
theorem rk3_rk4_newton_p3_zero (e1 e2 e3 : R) (h1 : e1 = 1) (h2 : 2 * e2 = 1) (h3 : 6 * e3 = 1) :
    6 * (e1 ^ 3 - 3 * e1 * e2 + 3 * e3) = 0 := by
  grind

/-- Exact optimal constant-EG balance identity for conditioned skew-symmetric games (Corollary 2):
    whenever `c * (1 + mu2) = 1` (i.e. `h_opt^2 = 1 / (1 + κ^{-2})`), the low-frequency and
    high-frequency amplification factors balance identically: `Q_1(c * mu2) = Q_1(c)`. -/
theorem eg_const_opt_balance (c mu2 : R) (hbal : c * (1 + mu2) = 1) :
    1 - c * mu2 + c ^ 2 * mu2 ^ 2 = 1 - c + c ^ 2 := by
  grind

end OrderLemmas

-- Concrete consistency witness: `Int` satisfies `OrderedCommRing`!
instance : OrderedCommRing Int where
  le_refl := Int.le_refl
  le_trans := Int.le_trans
  le_antisymm := Int.le_antisymm
  add_le_add_left := fun c h => Int.add_le_add_left h c
  mul_nonneg := Int.mul_nonneg
  zero_le_one := by decide
  le_total := Int.le_total

/-- Concrete arithmetic certificate for the published `r = 1` discrete quantile parameters
    (`h0 = 4/5 => c0 = 16/25`, `h_min = 12/5 => c_min = 144/25`, `λ = 4/125 = 0.032`):
    clearing denominators (`25 * 125`), `3 * 4 * 144 = 1728 ≤ 1936 = 121 * 16`. -/
theorem quantile_r1_params_valid : (3 : Int) * 4 * 144 ≤ (125 - 4) * 16 := by
  decide

end MellinHedging

-- Axiom audit: MUST print ONLY standard Lean axioms (zero `sorryAx`, zero custom axioms!)
#print axioms MellinHedging.eg_general_rhp_identity
#print axioms MellinHedging.eg_rhp_dominance
#print axioms MellinHedging.eg_rhp_dominance_ge_one
#print axioms MellinHedging.eg_ratio_imag_identity
#print axioms MellinHedging.eg_heun_phase_transition
#print axioms MellinHedging.eg_single_step_floor
#print axioms MellinHedging.km_rotation_identity
#print axioms MellinHedging.km_factor_ge
#print axioms MellinHedging.km_prod_lower_bound
#print axioms MellinHedging.km_impossibility_bound
#print axioms MellinHedging.hurwitz_reflection_factor_identity
#print axioms MellinHedging.hurwitz_reflection_factor_le
#print axioms MellinHedging.hurwitz_reflection_prod_le
#print axioms MellinHedging.qr_sub_one_identity
#print axioms MellinHedging.qr_le_one_on_interval
#print axioms MellinHedging.qr_ge_one_above
#print axioms MellinHedging.quantile_stability_r1_iff
#print axioms MellinHedging.quantile_stability_general_iff
#print axioms MellinHedging.hurwitz_quad_factor_identity
#print axioms MellinHedging.damped_hurwitz_alpha_cap
#print axioms MellinHedging.three_part_dual_weight_ge
#print axioms MellinHedging.rk3_rk4_newton_p3_zero
#print axioms MellinHedging.eg_const_opt_balance
#print axioms MellinHedging.quantile_r1_params_valid
