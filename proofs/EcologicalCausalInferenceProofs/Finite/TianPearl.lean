import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.Field.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Rat.Defs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# EcologicalCausalInferenceProofs.Finite.TianPearl

Formal Lean 4.30 verification of Tian & Pearl's (2000; Pearl 2009, Ch. 9, Theorems 9.2.10,
9.2.14, 9.2.15) sharp bounds and monotonicity point-identification theorems for the three
counterfactual Probabilities of Causation (`PNS`, `PN`, `PS`) over `ℚ`:

* Counterfactual unit state space `CFWorld := Bool × Bool × Bool` encoding `(X, Y_0, Y_1)`
  with consistency `Y = if X then Y_1 else Y_0` and marginal response-type probabilities
  `p_{ij} = P(Y_0 = i, Y_1 = j)`.
* `tianPearl_pns_lower_le_pns` and `pns_le_tianPearl_pns_upper`: sharp four-term lower and
  upper bounds on `PNS = P(Y_0 = 0, Y_1 = 1)`.
* `tianPearl_pn_bounds` and `tianPearl_ps_bounds`: sharp bounds on `PN = P(Y_0 = 0 | X = 1, Y = 1)`
  and `PS = P(Y_1 = 1 | X = 0, Y = 0)` under positivity `P(X=1, Y=1) > 0` and `P(X=0, Y=0) > 0`.
* `tianPearl_pns_exact_under_monotonicity`, `tianPearl_pn_exact_under_monotonicity`, and
  `tianPearl_ps_exact_under_monotonicity`: under monotonicity `p_{10} = P(Y_0 = 1, Y_1 = 0) = 0`,
  all three probabilities of causation collapse to exact point-identified rational formulas.
* `tianPearl_bounds_consistent`: every consistent observational + experimental table yields
  non-empty intervals inside `[0, 1]`.
-/

set_option autoImplicit false

namespace EcologicalCausalInferenceProofs

open Finset

/-- Atomic binary counterfactual unit `(x, y0, y1) ∈ {0, 1}^3` with consistency `Y = Y_X`. -/
abbrev CFWorld : Type := Bool × Bool × Bool

def CFWorld.x (w : CFWorld) : Bool := w.1
def CFWorld.y0 (w : CFWorld) : Bool := w.2.1
def CFWorld.y1 (w : CFWorld) : Bool := w.2.2

/-- Factual outcome realized under consistency `Y = if X then Y_1 else Y_0`. -/
def CFWorld.obsY (w : CFWorld) : Bool := if w.x then w.y1 else w.y0

/-- Probability distribution over the 8 atomic counterfactual worlds. -/
def IsCFDist (q : CFWorld → ℚ) : Prop :=
  (∀ w : CFWorld, 0 ≤ q w) ∧ (∑ w : CFWorld, q w = 1)

/-- Marginal response-type probability `p_{ij} = P(Y_0 = i, Y_1 = j)`. -/
def respProb (q : CFWorld → ℚ) (i j : Bool) : ℚ :=
  ∑ w : CFWorld, if w.y0 = i ∧ w.y1 = j then q w else 0

/-- Observational joint probability `P(X = x, Y = y)` under consistency. -/
def cfObsJoint (q : CFWorld → ℚ) (x y : Bool) : ℚ :=
  ∑ w : CFWorld, if w.x = x ∧ w.obsY = y then q w else 0

/-- Experimental marginal `P(Y = 1 | do(X = 1)) = P(Y_1 = 1)`. -/
def cfDoX1 (q : CFWorld → ℚ) : ℚ :=
  ∑ w : CFWorld, if w.y1 = true then q w else 0

/-- Experimental marginal `P(Y = 1 | do(X = 0)) = P(Y_0 = 1)`. -/
def cfDoX0 (q : CFWorld → ℚ) : ℚ :=
  ∑ w : CFWorld, if w.y0 = true then q w else 0

/-- Probability of Necessity and Sufficiency `PNS = P(Y_0 = 0, Y_1 = 1) = p_{01}`. -/
def pns (q : CFWorld → ℚ) : ℚ :=
  respProb q false true

/-- Probability of Necessity `PN = P(Y_0 = 0 | X = 1, Y = 1)`. -/
def pn (q : CFWorld → ℚ) : ℚ :=
  (∑ w : CFWorld, if w.x = true ∧ w.y0 = false ∧ w.y1 = true then q w else 0) /
    cfObsJoint q true true

/-- Probability of Sufficiency `PS = P(Y_1 = 1 | X = 0, Y = 0)`. -/
def ps (q : CFWorld → ℚ) : ℚ :=
  (∑ w : CFWorld, if w.x = false ∧ w.y0 = false ∧ w.y1 = true then q w else 0) /
    cfObsJoint q false false

/-- Monotonicity (`Y_1 ≥ Y_0` almost surely): `p_{10} = P(Y_0 = 1, Y_1 = 0) = 0`. -/
def IsMonotonic (q : CFWorld → ℚ) : Prop :=
  respProb q true false = 0

/-- Combined observational joint and experimental marginal table for Tian–Pearl attribution. -/
structure TPTable where
  p00 : ℚ
  p01 : ℚ
  p10 : ℚ
  p11 : ℚ
  pY1DoX1 : ℚ
  pY1DoX0 : ℚ
  deriving DecidableEq, Repr

/-- Observational marginal `P(Y = 1) = P(X=0, Y=1) + P(X=1, Y=1)`. -/
def TPTable.pY1 (t : TPTable) : ℚ := t.p01 + t.p11

/-- Consistency conditions between the observational joint and experimental marginals. -/
def TPTable.Consistent (t : TPTable) : Prop :=
  0 ≤ t.p00 ∧ 0 ≤ t.p01 ∧ 0 ≤ t.p10 ∧ 0 ≤ t.p11 ∧
  t.p00 + t.p01 + t.p10 + t.p11 = 1 ∧
  t.p11 ≤ t.pY1DoX1 ∧ t.pY1DoX1 ≤ 1 - t.p10 ∧
  t.p01 ≤ t.pY1DoX0 ∧ t.pY1DoX0 ≤ 1 - t.p00

instance (t : TPTable) : Decidable t.Consistent := by
  unfold TPTable.Consistent; infer_instance

/-- Monotonicity feasibility inequality `P(y_1 | do(x_0)) ≤ P(Y = 1) ≤ P(y_1 | do(x_1))`. -/
def TPTable.MonotonicConsistent (t : TPTable) : Prop :=
  t.pY1DoX0 ≤ t.pY1 ∧ t.pY1 ≤ t.pY1DoX1

instance (t : TPTable) : Decidable t.MonotonicConsistent := by
  unfold TPTable.MonotonicConsistent; infer_instance

/-- Compatibility of a counterfactual distribution `q` with a combined table `t`. -/
def TPCompatible (q : CFWorld → ℚ) (t : TPTable) : Prop :=
  IsCFDist q ∧
  cfObsJoint q false false = t.p00 ∧
  cfObsJoint q false true  = t.p01 ∧
  cfObsJoint q true  false = t.p10 ∧
  cfObsJoint q true  true  = t.p11 ∧
  cfDoX1 q = t.pY1DoX1 ∧
  cfDoX0 q = t.pY1DoX0

/-- Tian & Pearl (2000) sharp lower bound on `PNS`. -/
def tpPNSLower (t : TPTable) : ℚ :=
  max 0 (max (t.pY1DoX1 - t.pY1DoX0) (max (t.pY1 - t.pY1DoX0) (t.pY1DoX1 - t.pY1)))

/-- Tian & Pearl (2000) sharp upper bound on `PNS`. -/
def tpPNSUpper (t : TPTable) : ℚ :=
  min t.pY1DoX1
    (min (1 - t.pY1DoX0) (min (t.p11 + t.p00) (t.pY1DoX1 - t.pY1DoX0 + t.p10 + t.p01)))

/-- Tian & Pearl (2000) sharp lower bound on `PN` (assuming `0 < t.p11`). -/
def tpPNLower (t : TPTable) : ℚ :=
  max 0 ((t.pY1 - t.pY1DoX0) / t.p11)

/-- Tian & Pearl (2000) sharp upper bound on `PN` (assuming `0 < t.p11`). -/
def tpPNUpper (t : TPTable) : ℚ :=
  min 1 ((1 - t.pY1DoX0 - t.p00) / t.p11)

/-- Tian & Pearl (2000) sharp lower bound on `PS` (assuming `0 < t.p00`). -/
def tpPSLower (t : TPTable) : ℚ :=
  max 0 ((t.pY1DoX1 - t.pY1) / t.p00)

/-- Tian & Pearl (2000) sharp upper bound on `PS` (assuming `0 < t.p00`). -/
def tpPSUpper (t : TPTable) : ℚ :=
  min 1 ((t.pY1DoX1 - t.p11) / t.p00)

private lemma sum_cf_expand (f : CFWorld → ℚ) :
    ∑ w : CFWorld, f w =
      f (true, true, true) + f (true, true, false) +
      f (true, false, true) + f (true, false, false) +
      f (false, true, true) + f (false, true, false) +
      f (false, false, true) + f (false, false, false) := by
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  ring

/-- Every compatible counterfactual distribution induces a consistent `TPTable`. -/
theorem tpCompatible_implies_consistent {q : CFWorld → ℚ} {t : TPTable}
    (hc : TPCompatible q t) : t.Consistent := by
  rcases hc with ⟨⟨hnn, hsum⟩, h00, h01, h10, h11, hd1, hd0⟩
  have h000 := hnn (false, false, false)
  have h001 := hnn (false, false, true)
  have h010 := hnn (false, true, false)
  have h011 := hnn (false, true, true)
  have h100 := hnn (true, false, false)
  have h101 := hnn (true, false, true)
  have h110 := hnn (true, true, false)
  have h111 := hnn (true, true, true)
  simp only [cfObsJoint, cfDoX1, cfDoX0, sum_cf_expand, CFWorld.obsY, CFWorld.x, CFWorld.y0,
    CFWorld.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hsum h00 h01 h10 h11 hd1 hd0
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> linarith

/-- Tian–Pearl sharp lower bound on `PNS`: `tpPNSLower t ≤ pns q`. -/
theorem tianPearl_pns_lower_le_pns {q : CFWorld → ℚ} {t : TPTable}
    (hc : TPCompatible q t) : tpPNSLower t ≤ pns q := by
  rcases hc with ⟨⟨hnn, hsum⟩, h00, h01, h10, h11, hd1, hd0⟩
  have h000 := hnn (false, false, false)
  have h001 := hnn (false, false, true)
  have h010 := hnn (false, true, false)
  have h011 := hnn (false, true, true)
  have h100 := hnn (true, false, false)
  have h101 := hnn (true, false, true)
  have h110 := hnn (true, true, false)
  have h111 := hnn (true, true, true)
  unfold pns respProb tpPNSLower TPTable.pY1
  simp only [cfObsJoint, cfDoX1, cfDoX0, sum_cf_expand, CFWorld.obsY, CFWorld.x, CFWorld.y0,
    CFWorld.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hsum h00 h01 h10 h11 hd1 hd0 ⊢
  simp only [max_le_iff]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> linarith

/-- Tian–Pearl sharp upper bound on `PNS`: `pns q ≤ tpPNSUpper t`. -/
theorem pns_le_tianPearl_pns_upper {q : CFWorld → ℚ} {t : TPTable}
    (hc : TPCompatible q t) : pns q ≤ tpPNSUpper t := by
  rcases hc with ⟨⟨hnn, hsum⟩, h00, h01, h10, h11, hd1, hd0⟩
  have h000 := hnn (false, false, false)
  have h001 := hnn (false, false, true)
  have h010 := hnn (false, true, false)
  have h011 := hnn (false, true, true)
  have h100 := hnn (true, false, false)
  have h101 := hnn (true, false, true)
  have h110 := hnn (true, true, false)
  have h111 := hnn (true, true, true)
  unfold pns respProb tpPNSUpper
  simp only [cfObsJoint, cfDoX1, cfDoX0, sum_cf_expand, CFWorld.obsY, CFWorld.x, CFWorld.y0,
    CFWorld.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hsum h00 h01 h10 h11 hd1 hd0 ⊢
  simp only [le_min_iff]
  refine ⟨?_, ?_, ?_, ?_⟩ <;> linarith

/-- Tian–Pearl sharp bounds on Probability of Necessity `PN` under positivity `P(X=1, Y=1) > 0`. -/
theorem tianPearl_pn_bounds {q : CFWorld → ℚ} {t : TPTable}
    (hc : TPCompatible q t) (hp11 : 0 < t.p11) :
    tpPNLower t ≤ pn q ∧ pn q ≤ tpPNUpper t := by
  rcases hc with ⟨⟨hnn, hsum⟩, h00, h01, h10, h11, hd1, hd0⟩
  have h000 := hnn (false, false, false)
  have h001 := hnn (false, false, true)
  have h010 := hnn (false, true, false)
  have h011 := hnn (false, true, true)
  have h100 := hnn (true, false, false)
  have h101 := hnn (true, false, true)
  have h110 := hnn (true, true, false)
  have h111 := hnn (true, true, true)
  unfold pn tpPNLower tpPNUpper TPTable.pY1
  rw [h11]
  simp only [cfObsJoint, cfDoX1, cfDoX0, sum_cf_expand, CFWorld.obsY, CFWorld.x, CFWorld.y0,
    CFWorld.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hsum h00 h01 h10 h11 hd1 hd0 ⊢
  simp only [max_le_iff, le_min_iff]
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · exact div_nonneg h101 (le_of_lt hp11)
  · exact div_le_div_of_nonneg_right (by linarith) (le_of_lt hp11)
  · rw [div_le_one hp11]; linarith
  · exact div_le_div_of_nonneg_right (by linarith) (le_of_lt hp11)

/-- Tian–Pearl sharp bounds on Probability of Sufficiency `PS` under positivity `P(X=0, Y=0) > 0`. -/
theorem tianPearl_ps_bounds {q : CFWorld → ℚ} {t : TPTable}
    (hc : TPCompatible q t) (hp00 : 0 < t.p00) :
    tpPSLower t ≤ ps q ∧ ps q ≤ tpPSUpper t := by
  rcases hc with ⟨⟨hnn, hsum⟩, h00, h01, h10, h11, hd1, hd0⟩
  have h000 := hnn (false, false, false)
  have h001 := hnn (false, false, true)
  have h010 := hnn (false, true, false)
  have h011 := hnn (false, true, true)
  have h100 := hnn (true, false, false)
  have h101 := hnn (true, false, true)
  have h110 := hnn (true, true, false)
  have h111 := hnn (true, true, true)
  unfold ps tpPSLower tpPSUpper TPTable.pY1
  rw [h00]
  simp only [cfObsJoint, cfDoX1, cfDoX0, sum_cf_expand, CFWorld.obsY, CFWorld.x, CFWorld.y0,
    CFWorld.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hsum h00 h01 h10 h11 hd1 hd0 ⊢
  simp only [max_le_iff, le_min_iff]
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
  · exact div_nonneg h001 (le_of_lt hp00)
  · exact div_le_div_of_nonneg_right (by linarith) (le_of_lt hp00)
  · rw [div_le_one hp00]; linarith
  · exact div_le_div_of_nonneg_right (by linarith) (le_of_lt hp00)

/-- Under monotonicity (`p_{10} = 0`), `PNS = P(y_1 | do(x_1)) - P(y_1 | do(x_0))` exactly
(Pearl 2009, Theorem 9.2.15). -/
theorem tianPearl_pns_exact_under_monotonicity {q : CFWorld → ℚ} {t : TPTable}
    (hc : TPCompatible q t) (hm : IsMonotonic q) :
    pns q = t.pY1DoX1 - t.pY1DoX0 := by
  rcases hc with ⟨⟨_, _⟩, _, _, _, _, hd1, hd0⟩
  unfold IsMonotonic respProb at hm
  unfold pns respProb
  simp only [cfDoX1, cfDoX0, sum_cf_expand, CFWorld.y0, CFWorld.y1, ite_true, ite_false,
    Bool.false_eq_true, Bool.true_eq_false, and_self, and_false, false_and,
    add_zero, zero_add] at hm hd1 hd0 ⊢
  linarith

/-- Under monotonicity (`p_{10} = 0`) and positivity `P(X=1, Y=1) > 0`,
`PN = (P(Y=1) - P(y_1 | do(x_0))) / P(X=1, Y=1)` exactly. -/
theorem tianPearl_pn_exact_under_monotonicity {q : CFWorld → ℚ} {t : TPTable}
    (hc : TPCompatible q t) (hm : IsMonotonic q) :
    pn q = (t.pY1 - t.pY1DoX0) / t.p11 := by
  rcases hc with ⟨⟨hnn, _⟩, _, h01, _, h11, _, hd0⟩
  have h010 := hnn (false, true, false)
  have h110 := hnn (true, true, false)
  unfold IsMonotonic respProb at hm
  unfold pn TPTable.pY1
  rw [h11]
  simp only [cfObsJoint, cfDoX0, sum_cf_expand, CFWorld.obsY, CFWorld.x, CFWorld.y0, CFWorld.y1,
    ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hm h01 h11 hd0 ⊢
  congr 1
  linarith

/-- Under monotonicity (`p_{10} = 0`) and positivity `P(X=0, Y=0) > 0`,
`PS = (P(y_1 | do(x_1)) - P(Y=1)) / P(X=0, Y=0)` exactly. -/
theorem tianPearl_ps_exact_under_monotonicity {q : CFWorld → ℚ} {t : TPTable}
    (hc : TPCompatible q t) (hm : IsMonotonic q) :
    ps q = (t.pY1DoX1 - t.pY1) / t.p00 := by
  rcases hc with ⟨⟨hnn, _⟩, h00, h01, _, h11, hd1, _⟩
  have h010 := hnn (false, true, false)
  have h110 := hnn (true, true, false)
  unfold IsMonotonic respProb at hm
  unfold ps TPTable.pY1
  rw [h00]
  simp only [cfObsJoint, cfDoX1, sum_cf_expand, CFWorld.obsY, CFWorld.x, CFWorld.y0, CFWorld.y1,
    ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hm h00 h01 h11 hd1 ⊢
  congr 1
  linarith

/-- Every consistent `TPTable` with positive `p11` and `p00` produces non-empty Tian–Pearl
intervals inside `[0, 1]`. -/
theorem tianPearl_bounds_consistent {t : TPTable} (hc : t.Consistent)
    (hp11 : 0 < t.p11) (hp00 : 0 < t.p00) :
    (0 ≤ tpPNSLower t ∧ tpPNSLower t ≤ tpPNSUpper t ∧ tpPNSUpper t ≤ 1) ∧
    (0 ≤ tpPNLower t ∧ tpPNLower t ≤ tpPNUpper t ∧ tpPNUpper t ≤ 1) ∧
    (0 ≤ tpPSLower t ∧ tpPSLower t ≤ tpPSUpper t ∧ tpPSUpper t ≤ 1) := by
  rcases hc with ⟨h00, h01, h10, h11, hsum, hd1_lo, hd1_hi, hd0_lo, hd0_hi⟩
  have hpns_0 : 0 ≤ tpPNSLower t := le_max_left _ _
  have hpns_1 : tpPNSUpper t ≤ 1 := by
    have : tpPNSUpper t ≤ t.pY1DoX1 := min_le_left _ _
    linarith
  have hpns_lu : tpPNSLower t ≤ tpPNSUpper t := by
    unfold tpPNSLower tpPNSUpper TPTable.pY1
    simp only [max_le_iff, le_min_iff]
    repeat (first | refine ⟨?_, ?_⟩ | linarith)
  have hpn_0 : 0 ≤ tpPNLower t := le_max_left _ _
  have hpn_1 : tpPNUpper t ≤ 1 := min_le_left _ _
  have hpn_lu : tpPNLower t ≤ tpPNUpper t := by
    unfold tpPNLower tpPNUpper TPTable.pY1
    simp only [max_le_iff, le_min_iff]
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
    · linarith
    · rw [div_le_one hp11]; linarith
    · apply div_nonneg
      · linarith
      · exact le_of_lt hp11
    · apply div_le_div_of_nonneg_right
      · linarith
      · exact le_of_lt hp11
  have hps_0 : 0 ≤ tpPSLower t := le_max_left _ _
  have hps_1 : tpPSUpper t ≤ 1 := min_le_left _ _
  have hps_lu : tpPSLower t ≤ tpPSUpper t := by
    unfold tpPSLower tpPSUpper TPTable.pY1
    simp only [max_le_iff, le_min_iff]
    refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩⟩
    · linarith
    · rw [div_le_one hp00]; linarith
    · apply div_nonneg
      · linarith
      · exact le_of_lt hp00
    · apply div_le_div_of_nonneg_right
      · linarith
      · exact le_of_lt hp00
  exact ⟨⟨hpns_0, hpns_lu, hpns_1⟩, ⟨hpn_0, hpn_lu, hpn_1⟩, ⟨hps_0, hps_lu, hps_1⟩⟩

/-- Under consistency and monotonicity feasibility, the monotonic point-identified values
of `PNS`, `PN`, and `PS` all lie in `[0, 1]`. -/
theorem tianPearl_monotonic_in_unit_interval {t : TPTable} (hc : t.Consistent)
    (hm : t.MonotonicConsistent) (hp11 : 0 < t.p11) (hp00 : 0 < t.p00) :
    (0 ≤ t.pY1DoX1 - t.pY1DoX0 ∧ t.pY1DoX1 - t.pY1DoX0 ≤ 1) ∧
    (0 ≤ (t.pY1 - t.pY1DoX0) / t.p11 ∧ (t.pY1 - t.pY1DoX0) / t.p11 ≤ 1) ∧
    (0 ≤ (t.pY1DoX1 - t.pY1) / t.p00 ∧ (t.pY1DoX1 - t.pY1) / t.p00 ≤ 1) := by
  rcases hc with ⟨h00, h01, h10, h11, hsum, hd1_lo, hd1_hi, hd0_lo, hd0_hi⟩
  rcases hm with ⟨hm0, hm1⟩
  unfold TPTable.pY1 at hm0 hm1 ⊢
  refine ⟨⟨by linarith, by linarith⟩,
          ⟨div_nonneg (by linarith) (le_of_lt hp11), (div_le_one hp11).2 (by linarith)⟩,
          ⟨div_nonneg (by linarith) (le_of_lt hp00), (div_le_one hp00).2 (by linarith)⟩⟩

end EcologicalCausalInferenceProofs
