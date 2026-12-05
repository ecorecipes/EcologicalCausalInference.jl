import EcologicalCausalInferenceProofs.Certificate.Checkers

/-!
# SA-Pass shadow module: Soundness of Causal Inference JSON Certificate Checkers

Claim `eci.causal-certificates`, anchored to `RawBalkePearl.accepts_sound`,
`RawTianPearl.accepts_sound`, and `RawAdjustmentSet.accepts_sound`.
-/

set_option autoImplicit false

namespace EcologicalCausalInferenceProofs.Shadows.CausalCertificates

open EcologicalCausalInferenceProofs EcologicalCausalInferenceProofs.Certificate

abbrev Candidate : Prop :=
  (∀ r : RawBalkePearl, checkBalkePearl r = true →
    r.table.Valid ∧
    r.table.SatisfiesIV ∧
    r.ateLower ≤ r.ateUpper ∧
    (-1 ≤ r.ateLower ∧ r.ateUpper ≤ 1) ∧
    (r.naturalLower ≤ r.ateLower ∧ r.ateUpper ≤ r.naturalUpper) ∧
    (∀ q : RespType → ℚ, IVCompatible q r.table →
      (r.ateLower ≤ ate q ∧ ate q ≤ r.ateUpper) ∧
      (r.y1Lower ≤ pY1DoX1 q ∧ pY1DoX1 q ≤ r.y1Upper) ∧
      (r.y0Lower ≤ pY1DoX0 q ∧ pY1DoX0 q ≤ r.y0Upper))) ∧
  (∀ r : RawTianPearl, checkTianPearl r = true →
    r.table.Consistent ∧
    0 < r.table.p11 ∧
    0 < r.table.p00 ∧
    (0 ≤ r.pnsLower ∧ r.pnsLower ≤ r.pnsUpper ∧ r.pnsUpper ≤ 1) ∧
    (0 ≤ r.pnLower ∧ r.pnLower ≤ r.pnUpper ∧ r.pnUpper ≤ 1) ∧
    (0 ≤ r.psLower ∧ r.psLower ≤ r.psUpper ∧ r.psUpper ≤ 1) ∧
    (r.monotonic = false → ∀ q : CFWorld → ℚ, TPCompatible q r.table →
      (r.pnsLower ≤ pns q ∧ pns q ≤ r.pnsUpper) ∧
      (r.pnLower ≤ pn q ∧ pn q ≤ r.pnUpper) ∧
      (r.psLower ≤ ps q ∧ ps q ≤ r.psUpper)) ∧
    (r.monotonic = true → ∀ q : CFWorld → ℚ, TPCompatible q r.table → IsMonotonic q →
      (pns q = r.pnsLower ∧ r.pnsLower = r.pnsUpper) ∧
      (pn q = r.pnLower ∧ r.pnLower = r.pnUpper) ∧
      (ps q = r.psLower ∧ r.psLower = r.psUpper))) ∧
  (∀ r : RawAdjustmentSet, checkAdjustmentSet r = true →
    ∃ g : FinDAG r.nVertices,
      (∀ u v : Fin r.nVertices, g.edge u v = true ↔ (u.val, v.val) ∈ r.edges) ∧
      (∀ u : Fin r.nVertices, ¬ DirReachPos g u u) ∧
      (r.kind = .backdoor → IsBackdoorSet g r.treatmentSet r.outcomeSet r.adjSet) ∧
      (r.kind = .frontdoor → IsFrontdoorSet g r.treatmentSet r.outcomeSet r.adjSet))

/-- Accepted `"balke-pearl-bound/1"` certificates guarantee IV validity, tighter-than-natural
bounds in `[-1, 1]`, and universal soundness over every compatible response-type distribution. -/
abbrev Shadow1 : Prop :=
  ∀ r : RawBalkePearl, checkBalkePearl r = true →
    r.table.Valid ∧
    r.table.SatisfiesIV ∧
    r.ateLower ≤ r.ateUpper ∧
    (-1 ≤ r.ateLower ∧ r.ateUpper ≤ 1) ∧
    (r.naturalLower ≤ r.ateLower ∧ r.ateUpper ≤ r.naturalUpper) ∧
    (∀ q : RespType → ℚ, IVCompatible q r.table →
      (r.ateLower ≤ ate q ∧ ate q ≤ r.ateUpper) ∧
      (r.y1Lower ≤ pY1DoX1 q ∧ pY1DoX1 q ≤ r.y1Upper) ∧
      (r.y0Lower ≤ pY1DoX0 q ∧ pY1DoX0 q ≤ r.y0Upper))

/-- Accepted `"tian-pearl-attribution/1"` certificates guarantee consistent `[0, 1]` bounds
and universal soundness in both general and monotonic point-identified modes. -/
abbrev Shadow2 : Prop :=
  ∀ r : RawTianPearl, checkTianPearl r = true →
    r.table.Consistent ∧
    0 < r.table.p11 ∧
    0 < r.table.p00 ∧
    (0 ≤ r.pnsLower ∧ r.pnsLower ≤ r.pnsUpper ∧ r.pnsUpper ≤ 1) ∧
    (0 ≤ r.pnLower ∧ r.pnLower ≤ r.pnUpper ∧ r.pnUpper ≤ 1) ∧
    (0 ≤ r.psLower ∧ r.psLower ≤ r.psUpper ∧ r.psUpper ≤ 1) ∧
    (r.monotonic = false → ∀ q : CFWorld → ℚ, TPCompatible q r.table →
      (r.pnsLower ≤ pns q ∧ pns q ≤ r.pnsUpper) ∧
      (r.pnLower ≤ pn q ∧ pn q ≤ r.pnUpper) ∧
      (r.psLower ≤ ps q ∧ ps q ≤ r.psUpper)) ∧
    (r.monotonic = true → ∀ q : CFWorld → ℚ, TPCompatible q r.table → IsMonotonic q →
      (pns q = r.pnsLower ∧ r.pnsLower = r.pnsUpper) ∧
      (pn q = r.pnLower ∧ r.pnLower = r.pnUpper) ∧
      (ps q = r.psLower ∧ r.psLower = r.psUpper))

/-- Accepted `"adjustment-set-witness/1"` certificates construct a strictly acyclic `FinDAG`
matching `r.edges` and certify `IsBackdoorSet` or `IsFrontdoorSet`. -/
abbrev Shadow3 : Prop :=
  ∀ r : RawAdjustmentSet, checkAdjustmentSet r = true →
    ∃ g : FinDAG r.nVertices,
      (∀ u v : Fin r.nVertices, g.edge u v = true ↔ (u.val, v.val) ∈ r.edges) ∧
      (∀ u : Fin r.nVertices, ¬ DirReachPos g u u) ∧
      (r.kind = .backdoor → IsBackdoorSet g r.treatmentSet r.outcomeSet r.adjSet) ∧
      (r.kind = .frontdoor → IsFrontdoorSet g r.treatmentSet r.outcomeSet r.adjSet)

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Candidate :=
  fun s1 s2 s3 => ⟨s1, s2, s3⟩

/-- SA-Pass anchor: `Certificate/Checkers.lean` proves `Candidate`. -/
theorem anchor : Candidate :=
  ⟨fun r h => RawBalkePearl.accepts_sound r h,
   fun r h => RawTianPearl.accepts_sound r h,
   fun r h => RawAdjustmentSet.accepts_sound r h⟩

end EcologicalCausalInferenceProofs.Shadows.CausalCertificates
