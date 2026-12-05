import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Fintype.Prod
import Mathlib.Data.Rat.Defs
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Ring

/-!
# EcologicalCausalInferenceProofs.Finite.BalkePearl

Formal Lean 4.30 verification of the binary instrumental-variable canonical-partition model,
Pearl's (1995; 2009, Ch. 8.4) testable IV inequalities, and Balke & Pearl's (1997; Pearl
2009, Ch. 8.2, Eqs. 8.13–8.17) sharp nonparametric partial-identification bounds over `ℚ`:

* Canonical response types `RespType := Bool × Bool × Bool × Bool` encoding `(X_0, X_1, Y_0, Y_1)`.
* `compatible_implies_valid` and `compatible_implies_iv`: every response-type distribution `q`
  compatible with an observational conditional table `t` satisfies simplex normalisation and all
  four Pearl IV inequalities.
* `balkePearl_lower_le_ate` and `ate_le_balkePearl_upper`: every compatible response-type
  distribution `q` satisfies `bpLower t ≤ ate q ≤ bpUpper t`.
* `balkePearl_y1_bounds` and `balkePearl_y0_bounds`: sharp interventional bounds on
  `P(Y_{x=1} = 1)` and `P(Y_{x=0} = 1)`.
* `balkePearl_lower_le_upper`: whenever `t` is valid and satisfies Pearl's four IV inequalities,
  `bpLower t ≤ bpUpper t`.
* `balkePearl_tighter_than_manski` and `balkePearl_tighter_than_natural`: Balke–Pearl bounds
  lie inside `[-1, 1]` and are at least as tight as both per-arm Manski no-assumption bounds
  and Robins–Manski–Pearl natural bounds.
-/

set_option autoImplicit false

namespace EcologicalCausalInferenceProofs

open Finset

/-- Canonical binary IV response type `(x0, x1, y0, y1) ∈ {0,1}^4`, giving treatment uptake
`X(Z=0) = x0`, `X(Z=1) = x1` and potential outcomes `Y(X=0) = y0`, `Y(X=1) = y1`. -/
abbrev RespType : Type := Bool × Bool × Bool × Bool

def RespType.x0 (r : RespType) : Bool := r.1
def RespType.x1 (r : RespType) : Bool := r.2.1
def RespType.y0 (r : RespType) : Bool := r.2.2.1
def RespType.y1 (r : RespType) : Bool := r.2.2.2

/-- Treatment received under instrument assignment `z`. -/
def RespType.evalX (r : RespType) (z : Bool) : Bool := if z then r.x1 else r.x0

/-- Outcome realized under treatment `x`. -/
def RespType.evalY (r : RespType) (x : Bool) : Bool := if x then r.y1 else r.y0

/-- A probability distribution over the 16 canonical binary IV response types. -/
def IsRespDist (q : RespType → ℚ) : Prop :=
  (∀ r : RespType, 0 ≤ q r) ∧ (∑ r : RespType, q r = 1)

/-- Observed conditional probability `P(Y = y, X = x | Z = z)` induced by `q`. -/
def obsProb (q : RespType → ℚ) (y x z : Bool) : ℚ :=
  ∑ r : RespType, if r.evalX z = x ∧ r.evalY x = y then q r else 0

/-- Interventional probability `P(Y_{x=1} = 1)` induced by `q`. -/
def pY1DoX1 (q : RespType → ℚ) : ℚ :=
  ∑ r : RespType, if r.y1 = true then q r else 0

/-- Interventional probability `P(Y_{x=0} = 1)` induced by `q`. -/
def pY1DoX0 (q : RespType → ℚ) : ℚ :=
  ∑ r : RespType, if r.y0 = true then q r else 0

/-- Average Treatment Effect `ATE = P(Y_{x=1} = 1) - P(Y_{x=0} = 1)`. -/
def ate (q : RespType → ℚ) : ℚ :=
  pY1DoX1 q - pY1DoX0 q

/-- Binary IV observational conditional probability table `p{y}{x}_{z} = P(Y=y, X=x | Z=z)`. -/
structure IVTable where
  p00_0 : ℚ
  p00_1 : ℚ
  p01_0 : ℚ
  p01_1 : ℚ
  p10_0 : ℚ
  p10_1 : ℚ
  p11_0 : ℚ
  p11_1 : ℚ
  deriving DecidableEq, Repr

/-- Nonnegativity and per-arm simplex normalisation for an observational IV table. -/
def IVTable.Valid (t : IVTable) : Prop :=
  0 ≤ t.p00_0 ∧ 0 ≤ t.p00_1 ∧ 0 ≤ t.p01_0 ∧ 0 ≤ t.p01_1 ∧
  0 ≤ t.p10_0 ∧ 0 ≤ t.p10_1 ∧ 0 ≤ t.p11_0 ∧ 0 ≤ t.p11_1 ∧
  t.p00_0 + t.p01_0 + t.p10_0 + t.p11_0 = 1 ∧
  t.p00_1 + t.p01_1 + t.p10_1 + t.p11_1 = 1

instance (t : IVTable) : Decidable t.Valid := by
  unfold IVTable.Valid; infer_instance

/-- Pearl's (1995; 2009, Eq. 8.21) four sharp testable binary IV inequalities. -/
def IVTable.SatisfiesIV (t : IVTable) : Prop :=
  t.p00_0 + t.p10_1 ≤ 1 ∧
  t.p01_0 + t.p11_1 ≤ 1 ∧
  t.p10_0 + t.p00_1 ≤ 1 ∧
  t.p11_0 + t.p01_1 ≤ 1

instance (t : IVTable) : Decidable t.SatisfiesIV := by
  unfold IVTable.SatisfiesIV; infer_instance

/-- Compatibility of a response-type distribution `q` with an observational table `t`. -/
def IVCompatible (q : RespType → ℚ) (t : IVTable) : Prop :=
  IsRespDist q ∧
  obsProb q false false false = t.p00_0 ∧
  obsProb q false false true  = t.p00_1 ∧
  obsProb q false true  false = t.p01_0 ∧
  obsProb q false true  true  = t.p01_1 ∧
  obsProb q true  false false = t.p10_0 ∧
  obsProb q true  false true  = t.p10_1 ∧
  obsProb q true  true  false = t.p11_0 ∧
  obsProb q true  true  true  = t.p11_1

/-- Intention-to-treat (encouragement) effect `P(Y=1 | Z=1) - P(Y=1 | Z=0)`. -/
def itt (t : IVTable) : ℚ :=
  (t.p10_1 + t.p11_1) - (t.p10_0 + t.p11_0)

/-- Robins–Manski–Pearl natural lower bound (Pearl 2009, Eq. 8.17). -/
def naturalLower (t : IVTable) : ℚ :=
  itt t - t.p10_1 - t.p01_0

/-- Robins–Manski–Pearl natural upper bound (Pearl 2009, Eq. 8.17). -/
def naturalUpper (t : IVTable) : ℚ :=
  itt t + t.p00_1 + t.p11_0

/-- Manski no-assumption lower bound on the `Z = 0` arm. -/
def manskiLowerZ0 (t : IVTable) : ℚ := -(t.p01_0 + t.p10_0)

/-- Manski no-assumption upper bound on the `Z = 0` arm. -/
def manskiUpperZ0 (t : IVTable) : ℚ := t.p11_0 + t.p00_0

/-- Manski no-assumption lower bound on the `Z = 1` arm. -/
def manskiLowerZ1 (t : IVTable) : ℚ := -(t.p01_1 + t.p10_1)

/-- Manski no-assumption upper bound on the `Z = 1` arm. -/
def manskiUpperZ1 (t : IVTable) : ℚ := t.p11_1 + t.p00_1

/-- Balke & Pearl (1997) closed-form 8-term sharp ATE lower bound (Pearl 2009, Eq. 8.14a). -/
def bpLower (t : IVTable) : ℚ :=
  max (t.p11_1 + t.p00_0 - 1)
  (max (t.p11_0 + t.p00_1 - 1)
  (max (t.p11_0 - t.p11_1 - t.p10_1 - t.p01_0 - t.p10_0)
  (max (t.p11_1 - t.p11_0 - t.p10_0 - t.p01_1 - t.p10_1)
  (max (-t.p01_1 - t.p10_1)
  (max (-t.p01_0 - t.p10_0)
  (max (t.p00_1 - t.p01_1 - t.p10_1 - t.p01_0 - t.p00_0)
       (t.p00_0 - t.p01_0 - t.p10_0 - t.p01_1 - t.p00_1)))))))

/-- Balke & Pearl (1997) closed-form 8-term sharp ATE upper bound (Pearl 2009, Eq. 8.14b). -/
def bpUpper (t : IVTable) : ℚ :=
  min (1 - t.p01_1 - t.p10_0)
  (min (1 - t.p01_0 - t.p10_1)
  (min (-t.p01_0 + t.p01_1 + t.p00_1 + t.p11_0 + t.p00_0)
  (min (-t.p01_1 + t.p11_1 + t.p00_1 + t.p01_0 + t.p00_0)
  (min (t.p11_1 + t.p00_1)
  (min (t.p11_0 + t.p00_0)
  (min (-t.p10_1 + t.p11_1 + t.p00_1 + t.p11_0 + t.p10_0)
       (-t.p10_0 + t.p11_0 + t.p00_0 + t.p11_1 + t.p10_1)))))))

/-- Balke & Pearl (1997) sharp lower bound on `P(Y_{x=1} = 1)` (Pearl 2009, Eq. 8.16). -/
def bpY1Lower (t : IVTable) : ℚ :=
  max t.p11_0
  (max t.p11_1
  (max (-t.p00_0 - t.p01_0 + t.p00_1 + t.p11_1)
       (-t.p00_1 - t.p01_1 + t.p00_0 + t.p11_0)))

/-- Balke & Pearl (1997) sharp upper bound on `P(Y_{x=1} = 1)` (Pearl 2009, Eq. 8.16). -/
def bpY1Upper (t : IVTable) : ℚ :=
  min (1 - t.p01_1)
  (min (1 - t.p01_0)
  (min (t.p00_0 + t.p11_0 + t.p10_1 + t.p11_1)
       (t.p10_0 + t.p11_0 + t.p00_1 + t.p11_1)))

/-- Balke & Pearl (1997) sharp lower bound on `P(Y_{x=0} = 1)` (Pearl 2009, Eq. 8.15). -/
def bpY0Lower (t : IVTable) : ℚ :=
  max (t.p10_0 + t.p11_0 - t.p00_1 - t.p11_1)
  (max t.p10_1
  (max t.p10_0
       (t.p01_0 + t.p10_0 - t.p00_1 - t.p01_1)))

/-- Balke & Pearl (1997) sharp upper bound on `P(Y_{x=0} = 1)` (Pearl 2009, Eq. 8.15). -/
def bpY0Upper (t : IVTable) : ℚ :=
  min (t.p01_0 + t.p10_0 + t.p10_1 + t.p11_1)
  (min (1 - t.p00_1)
  (min (1 - t.p00_0)
       (t.p10_0 + t.p11_0 + t.p01_1 + t.p10_1)))

private lemma sum_resp_expand (f : RespType → ℚ) :
    ∑ r : RespType, f r =
      f (true, true, true, true) + f (true, true, true, false) +
      f (true, true, false, true) + f (true, true, false, false) +
      f (true, false, true, true) + f (true, false, true, false) +
      f (true, false, false, true) + f (true, false, false, false) +
      f (false, true, true, true) + f (false, true, true, false) +
      f (false, true, false, true) + f (false, true, false, false) +
      f (false, false, true, true) + f (false, false, true, false) +
      f (false, false, false, true) + f (false, false, false, false) := by
  simp only [Fintype.sum_prod_type, Fintype.sum_bool]
  ring

private lemma obsProb_nonneg {q : RespType → ℚ} (hq : ∀ r, 0 ≤ q r) (y x z : Bool) :
    0 ≤ obsProb q y x z := by
  unfold obsProb
  refine Finset.sum_nonneg fun r _ => ?_
  split_ifs
  · exact hq r
  · exact le_rfl

/-- Every compatible response-type distribution induces a valid conditional table. -/
theorem compatible_implies_valid {q : RespType → ℚ} {t : IVTable} (hc : IVCompatible q t) :
    t.Valid := by
  rcases hc with ⟨⟨hnn, hsum⟩, h000, h001, h010, h011, h100, h101, h110, h111⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [← h000]; exact obsProb_nonneg hnn false false false
  · rw [← h001]; exact obsProb_nonneg hnn false false true
  · rw [← h010]; exact obsProb_nonneg hnn false true false
  · rw [← h011]; exact obsProb_nonneg hnn false true true
  · rw [← h100]; exact obsProb_nonneg hnn true false false
  · rw [← h101]; exact obsProb_nonneg hnn true false true
  · rw [← h110]; exact obsProb_nonneg hnn true true false
  · rw [← h111]; exact obsProb_nonneg hnn true true true
  · rw [← h000, ← h010, ← h100, ← h110]
    unfold obsProb
    simp only [sum_resp_expand, RespType.evalX, RespType.evalY, RespType.x0, RespType.x1,
      RespType.y0, RespType.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
      and_self, and_false, false_and, add_zero, zero_add] at hsum ⊢
    linarith
  · rw [← h001, ← h011, ← h101, ← h111]
    unfold obsProb
    simp only [sum_resp_expand, RespType.evalX, RespType.evalY, RespType.x0, RespType.x1,
      RespType.y0, RespType.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
      and_self, and_false, false_and, add_zero, zero_add] at hsum ⊢
    linarith

/-- Every compatible response-type distribution satisfies all four Pearl IV inequalities. -/
theorem compatible_implies_iv {q : RespType → ℚ} {t : IVTable} (hc : IVCompatible q t) :
    t.SatisfiesIV := by
  rcases hc with ⟨⟨hnn, hsum⟩, h000, h001, h010, h011, h100, h101, h110, h111⟩
  have h0000 := hnn (false, false, false, false)
  have h0001 := hnn (false, false, false, true)
  have h0010 := hnn (false, false, true, false)
  have h0011 := hnn (false, false, true, true)
  have h0100 := hnn (false, true, false, false)
  have h0101 := hnn (false, true, false, true)
  have h0110 := hnn (false, true, true, false)
  have h0111 := hnn (false, true, true, true)
  have h1000 := hnn (true, false, false, false)
  have h1001 := hnn (true, false, false, true)
  have h1010 := hnn (true, false, true, false)
  have h1011 := hnn (true, false, true, true)
  have h1100 := hnn (true, true, false, false)
  have h1101 := hnn (true, true, false, true)
  have h1110 := hnn (true, true, true, false)
  have h1111 := hnn (true, true, true, true)
  unfold obsProb at h000 h001 h010 h011 h100 h101 h110 h111
  simp only [sum_resp_expand, RespType.evalX, RespType.evalY, RespType.x0, RespType.x1,
    RespType.y0, RespType.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hsum h000 h001 h010 h011 h100 h101 h110 h111
  refine ⟨?_, ?_, ?_, ?_⟩ <;> linarith

/-- Every compatible response-type distribution satisfies the Balke–Pearl 8-term sharp ATE
lower bound. -/
theorem balkePearl_lower_le_ate {q : RespType → ℚ} {t : IVTable} (hc : IVCompatible q t) :
    bpLower t ≤ ate q := by
  rcases hc with ⟨⟨hnn, hsum⟩, h000, h001, h010, h011, h100, h101, h110, h111⟩
  have h0000 := hnn (false, false, false, false)
  have h0001 := hnn (false, false, false, true)
  have h0010 := hnn (false, false, true, false)
  have h0011 := hnn (false, false, true, true)
  have h0100 := hnn (false, true, false, false)
  have h0101 := hnn (false, true, false, true)
  have h0110 := hnn (false, true, true, false)
  have h0111 := hnn (false, true, true, true)
  have h1000 := hnn (true, false, false, false)
  have h1001 := hnn (true, false, false, true)
  have h1010 := hnn (true, false, true, false)
  have h1011 := hnn (true, false, true, true)
  have h1100 := hnn (true, true, false, false)
  have h1101 := hnn (true, true, false, true)
  have h1110 := hnn (true, true, true, false)
  have h1111 := hnn (true, true, true, true)
  unfold ate pY1DoX1 pY1DoX0 bpLower
  unfold obsProb at h000 h001 h010 h011 h100 h101 h110 h111
  simp only [sum_resp_expand, RespType.evalX, RespType.evalY, RespType.x0, RespType.x1,
    RespType.y0, RespType.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hsum h000 h001 h010 h011 h100 h101 h110 h111 ⊢
  simp only [max_le_iff]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> linarith

/-- Every compatible response-type distribution satisfies the Balke–Pearl 8-term sharp ATE
upper bound. -/
theorem ate_le_balkePearl_upper {q : RespType → ℚ} {t : IVTable} (hc : IVCompatible q t) :
    ate q ≤ bpUpper t := by
  rcases hc with ⟨⟨hnn, hsum⟩, h000, h001, h010, h011, h100, h101, h110, h111⟩
  have h0000 := hnn (false, false, false, false)
  have h0001 := hnn (false, false, false, true)
  have h0010 := hnn (false, false, true, false)
  have h0011 := hnn (false, false, true, true)
  have h0100 := hnn (false, true, false, false)
  have h0101 := hnn (false, true, false, true)
  have h0110 := hnn (false, true, true, false)
  have h0111 := hnn (false, true, true, true)
  have h1000 := hnn (true, false, false, false)
  have h1001 := hnn (true, false, false, true)
  have h1010 := hnn (true, false, true, false)
  have h1011 := hnn (true, false, true, true)
  have h1100 := hnn (true, true, false, false)
  have h1101 := hnn (true, true, false, true)
  have h1110 := hnn (true, true, true, false)
  have h1111 := hnn (true, true, true, true)
  unfold ate pY1DoX1 pY1DoX0 bpUpper
  unfold obsProb at h000 h001 h010 h011 h100 h101 h110 h111
  simp only [sum_resp_expand, RespType.evalX, RespType.evalY, RespType.x0, RespType.x1,
    RespType.y0, RespType.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hsum h000 h001 h010 h011 h100 h101 h110 h111 ⊢
  simp only [le_min_iff]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> linarith

/-- Sharp Balke–Pearl bounds on the treated interventional probability `P(Y_{x=1} = 1)`. -/
theorem balkePearl_y1_bounds {q : RespType → ℚ} {t : IVTable} (hc : IVCompatible q t) :
    bpY1Lower t ≤ pY1DoX1 q ∧ pY1DoX1 q ≤ bpY1Upper t := by
  rcases hc with ⟨⟨hnn, hsum⟩, h000, h001, h010, h011, h100, h101, h110, h111⟩
  have h0000 := hnn (false, false, false, false)
  have h0001 := hnn (false, false, false, true)
  have h0010 := hnn (false, false, true, false)
  have h0011 := hnn (false, false, true, true)
  have h0100 := hnn (false, true, false, false)
  have h0101 := hnn (false, true, false, true)
  have h0110 := hnn (false, true, true, false)
  have h0111 := hnn (false, true, true, true)
  have h1000 := hnn (true, false, false, false)
  have h1001 := hnn (true, false, false, true)
  have h1010 := hnn (true, false, true, false)
  have h1011 := hnn (true, false, true, true)
  have h1100 := hnn (true, true, false, false)
  have h1101 := hnn (true, true, false, true)
  have h1110 := hnn (true, true, true, false)
  have h1111 := hnn (true, true, true, true)
  unfold pY1DoX1 bpY1Lower bpY1Upper
  unfold obsProb at h000 h001 h010 h011 h100 h101 h110 h111
  simp only [sum_resp_expand, RespType.evalX, RespType.evalY, RespType.x0, RespType.x1,
    RespType.y0, RespType.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hsum h000 h001 h010 h011 h100 h101 h110 h111 ⊢
  simp only [max_le_iff, le_min_iff]
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> linarith

/-- Sharp Balke–Pearl bounds on the control interventional probability `P(Y_{x=0} = 1)`. -/
theorem balkePearl_y0_bounds {q : RespType → ℚ} {t : IVTable} (hc : IVCompatible q t) :
    bpY0Lower t ≤ pY1DoX0 q ∧ pY1DoX0 q ≤ bpY0Upper t := by
  rcases hc with ⟨⟨hnn, hsum⟩, h000, h001, h010, h011, h100, h101, h110, h111⟩
  have h0000 := hnn (false, false, false, false)
  have h0001 := hnn (false, false, false, true)
  have h0010 := hnn (false, false, true, false)
  have h0011 := hnn (false, false, true, true)
  have h0100 := hnn (false, true, false, false)
  have h0101 := hnn (false, true, false, true)
  have h0110 := hnn (false, true, true, false)
  have h0111 := hnn (false, true, true, true)
  have h1000 := hnn (true, false, false, false)
  have h1001 := hnn (true, false, false, true)
  have h1010 := hnn (true, false, true, false)
  have h1011 := hnn (true, false, true, true)
  have h1100 := hnn (true, true, false, false)
  have h1101 := hnn (true, true, false, true)
  have h1110 := hnn (true, true, true, false)
  have h1111 := hnn (true, true, true, true)
  unfold pY1DoX0 bpY0Lower bpY0Upper
  unfold obsProb at h000 h001 h010 h011 h100 h101 h110 h111
  simp only [sum_resp_expand, RespType.evalX, RespType.evalY, RespType.x0, RespType.x1,
    RespType.y0, RespType.y1, ite_true, ite_false, Bool.false_eq_true, Bool.true_eq_false,
    and_self, and_false, false_and, add_zero, zero_add] at hsum h000 h001 h010 h011 h100 h101 h110 h111 ⊢
  simp only [max_le_iff, le_min_iff]
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩ <;> linarith

/-- Whenever an observational IV table is valid and satisfies Pearl's four IV inequalities,
the Balke–Pearl lower bound never exceeds the upper bound. -/
theorem balkePearl_lower_le_upper {t : IVTable} (hv : t.Valid) (hiv : t.SatisfiesIV) :
    bpLower t ≤ bpUpper t := by
  rcases hv with ⟨h000, h001, h010, h011, h100, h101, h110, h111, hs0, hs1⟩
  rcases hiv with ⟨hiv1, hiv2, hiv3, hiv4⟩
  unfold bpLower bpUpper
  simp only [max_le_iff, le_min_iff]
  repeat (first | refine ⟨?_, ?_⟩ | linarith)

/-- Balke–Pearl bounds are always contained in `[-1, 1]` and are at least as tight as both
per-arm Manski no-assumption bounds and Robins–Manski–Pearl natural bounds. -/
theorem balkePearl_tighter_than_manski {t : IVTable} (hv : t.Valid) :
    -1 ≤ bpLower t ∧ bpUpper t ≤ 1 ∧
    max (manskiLowerZ0 t) (manskiLowerZ1 t) ≤ bpLower t ∧
    bpUpper t ≤ min (manskiUpperZ0 t) (manskiUpperZ1 t) ∧
    naturalLower t ≤ bpLower t ∧ bpUpper t ≤ naturalUpper t := by
  rcases hv with ⟨h000, h001, h010, h011, h100, h101, h110, h111, hs0, hs1⟩
  have hml0 : manskiLowerZ0 t ≤ bpLower t := by
    unfold manskiLowerZ0 bpLower
    have h6 : -t.p01_0 - t.p10_0 ≤
        max (-t.p01_0 - t.p10_0)
        (max (t.p00_1 - t.p01_1 - t.p10_1 - t.p01_0 - t.p00_0)
             (t.p00_0 - t.p01_0 - t.p10_0 - t.p01_1 - t.p00_1)) := le_max_left _ _
    have h5 : -t.p01_0 - t.p10_0 ≤
        max (-t.p01_1 - t.p10_1)
        (max (-t.p01_0 - t.p10_0)
        (max (t.p00_1 - t.p01_1 - t.p10_1 - t.p01_0 - t.p00_0)
             (t.p00_0 - t.p01_0 - t.p10_0 - t.p01_1 - t.p00_1))) := le_trans h6 (le_max_right _ _)
    have h4 := le_trans h5 (le_max_right (t.p11_1 - t.p11_0 - t.p10_0 - t.p01_1 - t.p10_1) _)
    have h3 := le_trans h4 (le_max_right (t.p11_0 - t.p11_1 - t.p10_1 - t.p01_0 - t.p10_0) _)
    have h2 := le_trans h3 (le_max_right (t.p11_0 + t.p00_1 - 1) _)
    have h1 := le_trans h2 (le_max_right (t.p11_1 + t.p00_0 - 1) _)
    linarith
  have hml1 : manskiLowerZ1 t ≤ bpLower t := by
    unfold manskiLowerZ1 bpLower
    have h5 : -t.p01_1 - t.p10_1 ≤
        max (-t.p01_1 - t.p10_1)
        (max (-t.p01_0 - t.p10_0)
        (max (t.p00_1 - t.p01_1 - t.p10_1 - t.p01_0 - t.p00_0)
             (t.p00_0 - t.p01_0 - t.p10_0 - t.p01_1 - t.p00_1))) := le_max_left _ _
    have h4 := le_trans h5 (le_max_right (t.p11_1 - t.p11_0 - t.p10_0 - t.p01_1 - t.p10_1) _)
    have h3 := le_trans h4 (le_max_right (t.p11_0 - t.p11_1 - t.p10_1 - t.p01_0 - t.p10_0) _)
    have h2 := le_trans h3 (le_max_right (t.p11_0 + t.p00_1 - 1) _)
    have h1 := le_trans h2 (le_max_right (t.p11_1 + t.p00_0 - 1) _)
    linarith
  have hmu0 : bpUpper t ≤ manskiUpperZ0 t := by
    unfold manskiUpperZ0 bpUpper
    have h1 := min_le_right (1 - t.p01_1 - t.p10_0)
      (min (1 - t.p01_0 - t.p10_1)
      (min (-t.p01_0 + t.p01_1 + t.p00_1 + t.p11_0 + t.p00_0)
      (min (-t.p01_1 + t.p11_1 + t.p00_1 + t.p01_0 + t.p00_0)
      (min (t.p11_1 + t.p00_1)
      (min (t.p11_0 + t.p00_0)
      (min (-t.p10_1 + t.p11_1 + t.p00_1 + t.p11_0 + t.p10_0)
           (-t.p10_0 + t.p11_0 + t.p00_0 + t.p11_1 + t.p10_1)))))))
    have h2 := le_trans h1 (min_le_right _ _)
    have h3 := le_trans h2 (min_le_right _ _)
    have h4 := le_trans h3 (min_le_right _ _)
    have h5 := le_trans h4 (min_le_right _ _)
    exact le_trans h5 (min_le_left _ _)
  have hmu1 : bpUpper t ≤ manskiUpperZ1 t := by
    unfold manskiUpperZ1 bpUpper
    have h1 := min_le_right (1 - t.p01_1 - t.p10_0)
      (min (1 - t.p01_0 - t.p10_1)
      (min (-t.p01_0 + t.p01_1 + t.p00_1 + t.p11_0 + t.p00_0)
      (min (-t.p01_1 + t.p11_1 + t.p00_1 + t.p01_0 + t.p00_0)
      (min (t.p11_1 + t.p00_1)
      (min (t.p11_0 + t.p00_0)
      (min (-t.p10_1 + t.p11_1 + t.p00_1 + t.p11_0 + t.p10_0)
           (-t.p10_0 + t.p11_0 + t.p00_0 + t.p11_1 + t.p10_1)))))))
    have h2 := le_trans h1 (min_le_right _ _)
    have h3 := le_trans h2 (min_le_right _ _)
    have h4 := le_trans h3 (min_le_right _ _)
    exact le_trans h4 (min_le_left _ _)
  have hnatL : naturalLower t ≤ bpLower t := by
    have h1 : t.p11_1 + t.p00_0 - 1 ≤ bpLower t := le_max_left _ _
    unfold naturalLower itt
    linarith
  have hnatU : bpUpper t ≤ naturalUpper t := by
    have h1 : bpUpper t ≤ 1 - t.p01_1 - t.p10_0 := min_le_left _ _
    unfold naturalUpper itt
    linarith
  refine ⟨?_, ?_, max_le hml0 hml1, le_min hmu0 hmu1, hnatL, hnatU⟩
  · have : -1 ≤ manskiLowerZ0 t := by unfold manskiLowerZ0; linarith
    exact le_trans this hml0
  · have : manskiUpperZ0 t ≤ 1 := by unfold manskiUpperZ0; linarith
    exact le_trans hmu0 this

end EcologicalCausalInferenceProofs
