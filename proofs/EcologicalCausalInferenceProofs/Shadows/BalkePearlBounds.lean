import EcologicalCausalInferenceProofs.Finite.BalkePearl

/-!
# SA-Pass shadow module: Balke–Pearl (1997) sharp IV bounds & Pearl IV inequalities

Claim `eci.balke-pearl`, anchored to `EcologicalCausalInferenceProofs.Finite.BalkePearl`.
-/

set_option autoImplicit false

namespace EcologicalCausalInferenceProofs.Shadows.BalkePearlBounds

open EcologicalCausalInferenceProofs

abbrev Candidate : Prop :=
  (∀ (q : RespType → ℚ) (t : IVTable), IVCompatible q t → t.Valid ∧ t.SatisfiesIV) ∧
  (∀ (q : RespType → ℚ) (t : IVTable), IVCompatible q t → bpLower t ≤ ate q ∧ ate q ≤ bpUpper t) ∧
  (∀ (q : RespType → ℚ) (t : IVTable), IVCompatible q t →
    (bpY1Lower t ≤ pY1DoX1 q ∧ pY1DoX1 q ≤ bpY1Upper t) ∧
    (bpY0Lower t ≤ pY1DoX0 q ∧ pY1DoX0 q ≤ bpY0Upper t)) ∧
  (∀ t : IVTable, t.Valid → t.SatisfiesIV →
    bpLower t ≤ bpUpper t ∧
    (-1 ≤ bpLower t ∧ bpUpper t ≤ 1) ∧
    max (manskiLowerZ0 t) (manskiLowerZ1 t) ≤ bpLower t ∧
    bpUpper t ≤ min (manskiUpperZ0 t) (manskiUpperZ1 t) ∧
    naturalLower t ≤ bpLower t ∧ bpUpper t ≤ naturalUpper t)

/-- Compatible response-type distributions satisfy simplex validity and Pearl's four IV inequalities. -/
abbrev Shadow1 : Prop :=
  ∀ (q : RespType → ℚ) (t : IVTable), IVCompatible q t → t.Valid ∧ t.SatisfiesIV

/-- Every compatible response-type distribution satisfies `bpLower t ≤ ate q ≤ bpUpper t`. -/
abbrev Shadow2 : Prop :=
  ∀ (q : RespType → ℚ) (t : IVTable), IVCompatible q t → bpLower t ≤ ate q ∧ ate q ≤ bpUpper t

/-- Every compatible response-type distribution satisfies the interventional arm bounds on
`P(Y_{x=1} = 1)` and `P(Y_{x=0} = 1)`. -/
abbrev Shadow3 : Prop :=
  ∀ (q : RespType → ℚ) (t : IVTable), IVCompatible q t →
    (bpY1Lower t ≤ pY1DoX1 q ∧ pY1DoX1 q ≤ bpY1Upper t) ∧
    (bpY0Lower t ≤ pY1DoX0 q ∧ pY1DoX0 q ≤ bpY0Upper t)

/-- Valid IV-consistent tables have `bpLower t ≤ bpUpper t` inside `[-1, 1]`, at least as
tight as per-arm Manski bounds and Robins–Manski–Pearl natural bounds. -/
abbrev Shadow4 : Prop :=
  ∀ t : IVTable, t.Valid → t.SatisfiesIV →
    bpLower t ≤ bpUpper t ∧
    (-1 ≤ bpLower t ∧ bpUpper t ≤ 1) ∧
    max (manskiLowerZ0 t) (manskiLowerZ1 t) ≤ bpLower t ∧
    bpUpper t ≤ min (manskiUpperZ0 t) (manskiUpperZ1 t) ∧
    naturalLower t ≤ bpLower t ∧ bpUpper t ≤ naturalUpper t

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-Pass anchor: `Finite/BalkePearl.lean` proves `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro q t hc
    exact ⟨compatible_implies_valid hc, compatible_implies_iv hc⟩
  · intro q t hc
    exact ⟨balkePearl_lower_le_ate hc, ate_le_balkePearl_upper hc⟩
  · intro q t hc
    exact ⟨balkePearl_y1_bounds hc, balkePearl_y0_bounds hc⟩
  · intro t hv hiv
    have hm := balkePearl_tighter_than_manski hv
    exact ⟨balkePearl_lower_le_upper hv hiv, ⟨hm.1, hm.2.1⟩,
           hm.2.2.1, hm.2.2.2.1, hm.2.2.2.2.1, hm.2.2.2.2.2⟩

end EcologicalCausalInferenceProofs.Shadows.BalkePearlBounds
