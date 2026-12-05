import EcologicalCausalInferenceProofs.Finite.AdjustmentSet

/-!
# SA-Pass shadow module: Finite DAG d-separation, Back-Door & Front-Door Soundness

Claim `eci.adjustment-set`, anchored to `EcologicalCausalInferenceProofs.Finite.AdjustmentSet`.
-/

set_option autoImplicit false

namespace EcologicalCausalInferenceProofs.Shadows.AdjustmentSetSoundness

open EcologicalCausalInferenceProofs

abbrev Candidate : Prop :=
  (∀ (n : ℕ) (g : FinDAG n) (X : Fin n → Bool),
    (∀ u : Fin n, ¬ DirReachPos g u u) ∧
    (∀ u v : Fin n, X u = true → (mutilateOut g X).edge u v = false) ∧
    (∀ u v : Fin n, X u = false → (mutilateOut g X).edge u v = g.edge u v)) ∧
  (∀ (n : ℕ) (g : FinDAG n) (X Y Z : Fin n → Bool),
    checkDSep g X Y Z = true ↔ dSeparated g X Y Z) ∧
  (∀ (n : ℕ) (g : FinDAG n) (X Y Z : Fin n → Bool),
    checkBackdoor g X Y Z = true ↔ IsBackdoorSet g X Y Z) ∧
  (∀ (n : ℕ) (g : FinDAG n) (X Y M : Fin n → Bool),
    checkFrontdoor g X Y M = true ↔ IsFrontdoorSet g X Y M)

/-- Every `FinDAG` is strictly acyclic and `mutilateOut` removes exactly outgoing edges from `X`. -/
abbrev Shadow1 : Prop :=
  ∀ (n : ℕ) (g : FinDAG n) (X : Fin n → Bool),
    (∀ u : Fin n, ¬ DirReachPos g u u) ∧
    (∀ u v : Fin n, X u = true → (mutilateOut g X).edge u v = false) ∧
    (∀ u v : Fin n, X u = false → (mutilateOut g X).edge u v = g.edge u v)

/-- Computable Bayes-Ball `checkDSep` is sound and complete for Pearl's `Nodup` active-trail
`dSeparated`. -/
abbrev Shadow2 : Prop :=
  ∀ (n : ℕ) (g : FinDAG n) (X Y Z : Fin n → Bool),
    checkDSep g X Y Z = true ↔ dSeparated g X Y Z

/-- Computable `checkBackdoor` is sound and complete for Pearl's Back-Door Criterion `IsBackdoorSet`. -/
abbrev Shadow3 : Prop :=
  ∀ (n : ℕ) (g : FinDAG n) (X Y Z : Fin n → Bool),
    checkBackdoor g X Y Z = true ↔ IsBackdoorSet g X Y Z

/-- Computable `checkFrontdoor` is sound and complete for Pearl's Front-Door Criterion `IsFrontdoorSet`. -/
abbrev Shadow4 : Prop :=
  ∀ (n : ℕ) (g : FinDAG n) (X Y M : Fin n → Bool),
    checkFrontdoor g X Y M = true ↔ IsFrontdoorSet g X Y M

theorem forward1 : Candidate → Shadow1 := fun hc => hc.1
theorem forward2 : Candidate → Shadow2 := fun hc => hc.2.1
theorem forward3 : Candidate → Shadow3 := fun hc => hc.2.2.1
theorem forward4 : Candidate → Shadow4 := fun hc => hc.2.2.2

theorem backward : Shadow1 → Shadow2 → Shadow3 → Shadow4 → Candidate :=
  fun s1 s2 s3 s4 => ⟨s1, s2, s3, s4⟩

/-- SA-Pass anchor: `Finite/AdjustmentSet.lean` proves `Candidate`. -/
theorem anchor : Candidate := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro n g X
    exact ⟨finDAG_acyclic g,
           fun u v hu => mutilateOut_edge_of_mem g X hu,
           fun u v hu => mutilateOut_edge_of_not_mem g X hu⟩
  · intro n g X Y Z
    exact checkDSep_iff_dSeparated g X Y Z
  · intro n g X Y Z
    exact checkBackdoor_iff g X Y Z
  · intro n g X Y M
    exact checkFrontdoor_iff g X Y M

end EcologicalCausalInferenceProofs.Shadows.AdjustmentSetSoundness
