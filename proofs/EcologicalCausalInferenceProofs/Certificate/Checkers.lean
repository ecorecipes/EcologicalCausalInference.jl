import EcologicalCausalInferenceProofs.Finite.BalkePearl
import EcologicalCausalInferenceProofs.Finite.TianPearl
import EcologicalCausalInferenceProofs.Finite.AdjustmentSet

/-!
# EcologicalCausalInferenceProofs.Certificate.Checkers

Proved decidable `ℚ` and finite-DAG certificate checkers backing `lake exe check_certificate`
for all three JSON schemas exported by `EcologicalCausalInference.jl/src/certificates.jl`:

1. `RawBalkePearl` (`"balke-pearl-bound/1"`): exact rational binary IV conditional table,
   Pearl IV inequalities, sharp Balke–Pearl 8-term ATE bounds, interventional arm bounds,
   and Robins–Manski–Pearl natural bounds (`RawBalkePearl.accepts_sound`).
2. `RawTianPearl` (`"tian-pearl-attribution/1"`): exact rational observational + experimental
   table and sharp Tian–Pearl bounds (or exact monotonic point values) on `PNS`, `PN`, and
   `PS` (`RawTianPearl.accepts_sound`).
3. `RawAdjustmentSet` (`"adjustment-set-witness/1"`): topological-order acyclicity witness
   and Pearl back-door or front-door graphical adjustment set (`RawAdjustmentSet.accepts_sound`).
-/

set_option autoImplicit false

namespace EcologicalCausalInferenceProofs.Certificate

open EcologicalCausalInferenceProofs

/-! ### 1. Balke–Pearl IV Bounds (`"balke-pearl-bound/1"`) -/

structure RawBalkePearl where
  table : IVTable
  ateLower : ℚ
  ateUpper : ℚ
  naturalLower : ℚ
  naturalUpper : ℚ
  y1Lower : ℚ
  y1Upper : ℚ
  y0Lower : ℚ
  y0Upper : ℚ
  itt : ℚ
  deriving DecidableEq, Repr

def RawBalkePearl.Accepts (r : RawBalkePearl) : Prop :=
  r.table.Valid ∧
  r.table.SatisfiesIV ∧
  r.ateLower = bpLower r.table ∧
  r.ateUpper = bpUpper r.table ∧
  r.naturalLower = EcologicalCausalInferenceProofs.naturalLower r.table ∧
  r.naturalUpper = EcologicalCausalInferenceProofs.naturalUpper r.table ∧
  r.y1Lower = bpY1Lower r.table ∧
  r.y1Upper = bpY1Upper r.table ∧
  r.y0Lower = bpY0Lower r.table ∧
  r.y0Upper = bpY0Upper r.table ∧
  r.itt = EcologicalCausalInferenceProofs.itt r.table

instance (r : RawBalkePearl) : Decidable r.Accepts := by
  unfold RawBalkePearl.Accepts; infer_instance

def checkBalkePearl (r : RawBalkePearl) : Bool := decide r.Accepts

/-- Soundness of `"balke-pearl-bound/1"`: any accepted certificate guarantees a valid IV
table satisfying Pearl's four IV inequalities, non-empty ATE bounds in `[-1, 1]` at least as
tight as both Manski and natural bounds, and universal validity over every compatible
response-type distribution `q : RespType → ℚ`. -/
theorem RawBalkePearl.accepts_sound (r : RawBalkePearl) (h : checkBalkePearl r = true) :
    r.table.Valid ∧
    r.table.SatisfiesIV ∧
    r.ateLower ≤ r.ateUpper ∧
    (-1 ≤ r.ateLower ∧ r.ateUpper ≤ 1) ∧
    (r.naturalLower ≤ r.ateLower ∧ r.ateUpper ≤ r.naturalUpper) ∧
    (∀ q : RespType → ℚ, IVCompatible q r.table →
      (r.ateLower ≤ ate q ∧ ate q ≤ r.ateUpper) ∧
      (r.y1Lower ≤ pY1DoX1 q ∧ pY1DoX1 q ≤ r.y1Upper) ∧
      (r.y0Lower ≤ pY1DoX0 q ∧ pY1DoX0 q ≤ r.y0Upper)) := by
  have hA : r.Accepts := of_decide_eq_true h
  rcases hA with ⟨hv, hiv, hal, hau, hnl, hnu, hy1l, hy1u, hy0l, hy0u, _⟩
  have hlu := balkePearl_lower_le_upper hv hiv
  have hm := balkePearl_tighter_than_manski hv
  refine ⟨hv, hiv, ?_, ?_, ?_, ?_⟩
  · rw [hal, hau]; exact hlu
  · rw [hal, hau]; exact ⟨hm.1, hm.2.1⟩
  · rw [hal, hau, hnl, hnu]; exact ⟨hm.2.2.2.2.1, hm.2.2.2.2.2⟩
  · intro q hq
    rw [hal, hau, hy1l, hy1u, hy0l, hy0u]
    exact ⟨⟨balkePearl_lower_le_ate hq, ate_le_balkePearl_upper hq⟩,
           balkePearl_y1_bounds hq,
           balkePearl_y0_bounds hq⟩

/-! ### 2. Tian–Pearl Probabilities of Causation (`"tian-pearl-attribution/1"`) -/

structure RawTianPearl where
  table : TPTable
  monotonic : Bool
  pnsLower : ℚ
  pnsUpper : ℚ
  pnLower : ℚ
  pnUpper : ℚ
  psLower : ℚ
  psUpper : ℚ
  deriving DecidableEq, Repr

def RawTianPearl.Accepts (r : RawTianPearl) : Prop :=
  r.table.Consistent ∧
  0 < r.table.p11 ∧
  0 < r.table.p00 ∧
  (if r.monotonic then
    r.table.MonotonicConsistent ∧
    r.pnsLower = r.table.pY1DoX1 - r.table.pY1DoX0 ∧
    r.pnsUpper = r.table.pY1DoX1 - r.table.pY1DoX0 ∧
    r.pnLower = (r.table.pY1 - r.table.pY1DoX0) / r.table.p11 ∧
    r.pnUpper = (r.table.pY1 - r.table.pY1DoX0) / r.table.p11 ∧
    r.psLower = (r.table.pY1DoX1 - r.table.pY1) / r.table.p00 ∧
    r.psUpper = (r.table.pY1DoX1 - r.table.pY1) / r.table.p00
  else
    r.pnsLower = tpPNSLower r.table ∧
    r.pnsUpper = tpPNSUpper r.table ∧
    r.pnLower = tpPNLower r.table ∧
    r.pnUpper = tpPNUpper r.table ∧
    r.psLower = tpPSLower r.table ∧
    r.psUpper = tpPSUpper r.table)

instance (r : RawTianPearl) : Decidable r.Accepts := by
  unfold RawTianPearl.Accepts; infer_instance

def checkTianPearl (r : RawTianPearl) : Bool := decide r.Accepts

/-- Soundness of `"tian-pearl-attribution/1"`: any accepted certificate guarantees a consistent
observational + experimental table with positive `p11, p00`, non-empty intervals inside `[0, 1]`,
and universal validity for every compatible counterfactual distribution `q : CFWorld → ℚ`
(with exact point identification whenever `monotonic = true`). -/
theorem RawTianPearl.accepts_sound (r : RawTianPearl) (h : checkTianPearl r = true) :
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
      (ps q = r.psLower ∧ r.psLower = r.psUpper)) := by
  have hA : r.Accepts := of_decide_eq_true h
  rcases hA with ⟨hcon, hp11, hp00, hbranch⟩
  cases hm : r.monotonic with
  | false =>
      simp only [hm, Bool.false_eq_true, ↓reduceIte] at hbranch
      rcases hbranch with ⟨hpnsl, hpnsu, hpnl, hpnu, hpsl, hpsu⟩
      have hb := tianPearl_bounds_consistent hcon hp11 hp00
      refine ⟨hcon, hp11, hp00, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hpnsl, hpnsu]; exact hb.1
      · rw [hpnl, hpnu]; exact hb.2.1
      · rw [hpsl, hpsu]; exact hb.2.2
      · intro _ q hq
        rw [hpnsl, hpnsu, hpnl, hpnu, hpsl, hpsu]
        exact ⟨⟨tianPearl_pns_lower_le_pns hq, pns_le_tianPearl_pns_upper hq⟩,
               tianPearl_pn_bounds hq hp11,
               tianPearl_ps_bounds hq hp00⟩
      · intro hcontr; exact absurd hcontr (by simp)
  | true =>
      simp only [hm, ↓reduceIte] at hbranch
      rcases hbranch with ⟨hmcon, hpnsl, hpnsu, hpnl, hpnu, hpsl, hpsu⟩
      have hu := tianPearl_monotonic_in_unit_interval hcon hmcon hp11 hp00
      refine ⟨hcon, hp11, hp00, ?_, ?_, ?_, ?_, ?_⟩
      · rw [hpnsl, hpnsu]; exact ⟨hu.1.1, le_rfl, hu.1.2⟩
      · rw [hpnl, hpnu]; exact ⟨hu.2.1.1, le_rfl, hu.2.1.2⟩
      · rw [hpsl, hpsu]; exact ⟨hu.2.2.1, le_rfl, hu.2.2.2⟩
      · intro hcontr; exact absurd hcontr (by simp)
      · intro _ q hq hmono
        rw [hpnsl, hpnsu, hpnl, hpnu, hpsl, hpsu]
        exact ⟨⟨tianPearl_pns_exact_under_monotonicity hq hmono, rfl⟩,
               ⟨tianPearl_pn_exact_under_monotonicity hq hmono, rfl⟩,
               ⟨tianPearl_ps_exact_under_monotonicity hq hmono, rfl⟩⟩

/-! ### 3. Graphical Back-Door & Front-Door Adjustment Witnesses (`"adjustment-set-witness/1"`) -/

inductive AdjKind where
  | backdoor
  | frontdoor
  deriving DecidableEq, Repr

structure RawAdjustmentSet where
  kind : AdjKind
  nVertices : ℕ
  edges : List (ℕ × ℕ)
  topoRank : List ℕ
  treatment : List ℕ
  outcome : List ℕ
  adjustmentSet : List ℕ
  deriving DecidableEq, Repr

def RawAdjustmentSet.maskOf (r : RawAdjustmentSet) (xs : List ℕ) : Fin r.nVertices → Bool :=
  fun v => xs.contains v.val

def RawAdjustmentSet.treatmentSet (r : RawAdjustmentSet) : Fin r.nVertices → Bool :=
  r.maskOf r.treatment

def RawAdjustmentSet.outcomeSet (r : RawAdjustmentSet) : Fin r.nVertices → Bool :=
  r.maskOf r.outcome

def RawAdjustmentSet.adjSet (r : RawAdjustmentSet) : Fin r.nVertices → Bool :=
  r.maskOf r.adjustmentSet

def RawAdjustmentSet.edgeBool (r : RawAdjustmentSet) (u v : Fin r.nVertices) : Bool :=
  r.edges.contains (u.val, v.val)

def RawAdjustmentSet.rankFn (r : RawAdjustmentSet) (u : Fin r.nVertices) : ℕ :=
  r.topoRank.getD u.val 0

def RawAdjustmentSet.ValidGraph (r : RawAdjustmentSet) : Prop :=
  0 < r.nVertices ∧
  r.topoRank.length = r.nVertices ∧
  (∀ e ∈ r.edges, e.1 < r.nVertices ∧ e.2 < r.nVertices ∧
    r.topoRank.getD e.1 0 < r.topoRank.getD e.2 0) ∧
  (∀ v ∈ r.treatment, v < r.nVertices) ∧
  (∀ v ∈ r.outcome, v < r.nVertices) ∧
  (∀ v ∈ r.adjustmentSet, v < r.nVertices) ∧
  r.treatment ≠ [] ∧
  r.outcome ≠ []

instance (r : RawAdjustmentSet) : Decidable r.ValidGraph := by
  unfold RawAdjustmentSet.ValidGraph; infer_instance

def RawAdjustmentSet.toFinDAG (r : RawAdjustmentSet) (hv : r.ValidGraph) : FinDAG r.nVertices where
  edge := r.edgeBool
  rank := r.rankFn
  acyclic u v h := by
    have hmem : (u.val, v.val) ∈ r.edges := by
      unfold RawAdjustmentSet.edgeBool at h
      exact List.contains_iff_mem.mp h
    exact (hv.2.2.1 (u.val, v.val) hmem).2.2

def checkAdjustmentSet (r : RawAdjustmentSet) : Bool :=
  if hv : r.ValidGraph then
    let g := r.toFinDAG hv
    match r.kind with
    | .backdoor => checkBackdoor g r.treatmentSet r.outcomeSet r.adjSet
    | .frontdoor => checkFrontdoor g r.treatmentSet r.outcomeSet r.adjSet
  else
    false

/-- Soundness of `"adjustment-set-witness/1"`: any accepted certificate constructs a
strictly acyclic `FinDAG r.nVertices` faithfully matching `r.edges` and certifies either
`IsBackdoorSet` (`kind = .backdoor`) or `IsFrontdoorSet` (`kind = .frontdoor`). -/
theorem RawAdjustmentSet.accepts_sound (r : RawAdjustmentSet)
    (h : checkAdjustmentSet r = true) :
    ∃ g : FinDAG r.nVertices,
      (∀ u v : Fin r.nVertices, g.edge u v = true ↔ (u.val, v.val) ∈ r.edges) ∧
      (∀ u : Fin r.nVertices, ¬ DirReachPos g u u) ∧
      (r.kind = .backdoor → IsBackdoorSet g r.treatmentSet r.outcomeSet r.adjSet) ∧
      (r.kind = .frontdoor → IsFrontdoorSet g r.treatmentSet r.outcomeSet r.adjSet) := by
  unfold checkAdjustmentSet at h
  split_ifs at h with hv
  · refine ⟨r.toFinDAG hv, ?_, finDAG_acyclic (r.toFinDAG hv), ?_, ?_⟩
    · intro u v
      exact List.contains_iff_mem
    · intro hk
      rw [hk] at h
      exact backdoor_soundness_check _ _ _ _ h
    · intro hk
      rw [hk] at h
      exact frontdoor_soundness_check _ _ _ _ h

end EcologicalCausalInferenceProofs.Certificate
