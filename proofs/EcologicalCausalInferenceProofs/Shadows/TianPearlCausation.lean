import EcologicalCausalInferenceProofs.Finite.TianPearl

/-!
# SA-Pass shadow module: Tian–Pearl (2000) Probabilities of Causation

Claim `eci.tian-pearl`, anchored to `EcologicalCausalInferenceProofs.Finite.TianPearl`.
-/

set_option autoImplicit false

namespace EcologicalCausalInferenceProofs.Shadows.TianPearlCausation

open EcologicalCausalInferenceProofs

abbrev Candidate : Prop :=
  (∀ (q : CFWorld → ℚ) (t : TPTable), TPCompatible q t →
    tpPNSLower t ≤ pns q ∧ pns q ≤ tpPNSUpper t) ∧
  (∀ (q : CFWorld → ℚ) (t : TPTable), TPCompatible q t → 0 < t.p11 → 0 < t.p00 →
    (tpPNLower t ≤ pn q ∧ pn q ≤ tpPNUpper t) ∧
    (tpPSLower t ≤ ps q ∧ ps q ≤ tpPSUpper t)) ∧
  (∀ (q : CFWorld → ℚ) (t : TPTable), TPCompatible q t → IsMonotonic q →
    pns q = t.pY1DoX1 - t.pY1DoX0 ∧
    pn q = (t.pY1 - t.pY1DoX0) / t.p11 ∧
    ps q = (t.pY1DoX1 - t.pY1) / t.p00) ∧
  (∀ t : TPTable, t.Consistent → 0 < t.p11 → 0 < t.p00 →
    (0 ≤ tpPNSLower t ∧ tpPNSLower t ≤ tpPNSUpper t ∧ tpPNSUpper t ≤ 1) ∧
    (0 ≤ tpPNLower t ∧ tpPNLower t ≤ tpPNUpper t ∧ tpPNUpper t ≤ 1) ∧
    (0 ≤ tpPSLower t ∧ tpPSLower t ≤ tpPSUpper t ∧ tpPSUpper t ≤ 1))

/-- Every compatible counterfactual distribution satisfies Tian–Pearl's sharp `PNS` bounds. -/
abbrev Shadow1 : Prop :=
  ∀ (q : CFWorld → ℚ) (t : TPTable), TPCompatible q t →
    tpPNSLower t ≤ pns q ∧ pns q ≤ tpPNSUpper t

/-- Under positivity `0 < t.p11` and `0 < t.p00`, every compatible distribution satisfies
Tian–Pearl's sharp `PN` and `PS` bounds. -/
abbrev Shadow2 : Prop :=
  ∀ (q : CFWorld → ℚ) (t : TPTable), TPCompatible q t → 0 < t.p11 → 0 < t.p00 →
    (tpPNLower t ≤ pn q ∧ pn q ≤ tpPNUpper t) ∧
    (tpPSLower t ≤ ps q ∧ ps q ≤ tpPSUpper t)

/-- Under monotonicity (`p_{10} = 0`), `PNS`, `PN`, and `PS` are point-identified exactly. -/
abbrev Shadow3 : Prop :=
  ∀ (q : CFWorld → ℚ) (t : TPTable), TPCompatible q t → IsMonotonic q →
    pns q = t.pY1DoX1 - t.pY1DoX0 ∧
    pn q = (t.pY1 - t.pY1DoX0) / t.p11 ∧
    ps q = (t.pY1DoX1 - t.pY1) / t.p00

/-- Every consistent positive table produces non-empty Tian–Pearl intervals inside `[0, 1]`. -/
abbrev Shadow4 : Prop :=
  ∀ t : TPTable, t.Consistent → 0 < t.p11 → 0 < t.p00 →
    (0 ≤ tpPNSLower t ∧ tpPNSLower t ≤ tpPNSUpper t ∧ tpPNSUpper t ≤ 1) ∧
    (0 ≤ tpPNLower t ∧ tpPNLower t ≤ tpPNUpper t ∧ tpPNUpper t ≤ 1) ∧
    (0 ≤ tpPSLower t ∧ tpPSLower t ≤ tpPSUpper t ∧ tpPSUpper t ≤ 1)

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-Pass anchor: `Finite/TianPearl.lean` proves `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro q t hc
    exact ⟨tianPearl_pns_lower_le_pns hc, pns_le_tianPearl_pns_upper hc⟩
  · intro q t hc hp11 hp00
    exact ⟨tianPearl_pn_bounds hc hp11, tianPearl_ps_bounds hc hp00⟩
  · intro q t hc hm
    exact ⟨tianPearl_pns_exact_under_monotonicity hc hm,
           tianPearl_pn_exact_under_monotonicity hc hm,
           tianPearl_ps_exact_under_monotonicity hc hm⟩
  · intro t hc hp11 hp00
    exact tianPearl_bounds_consistent hc hp11 hp00

end EcologicalCausalInferenceProofs.Shadows.TianPearlCausation
