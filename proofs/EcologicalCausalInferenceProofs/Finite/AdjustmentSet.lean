import Mathlib.Data.Finset.Card
import Mathlib.Data.Fintype.Fin
import Mathlib.Data.Fintype.Prod
import Mathlib.Logic.Function.Iterate
import Mathlib.Logic.Relation

/-!
# EcologicalCausalInferenceProofs.Finite.AdjustmentSet

Formal Lean 4.30 verification of finite directed acyclic causal graphs (`FinDAG`),
exact active trails and Pearl's (2009, Def. 1.2.3) d-separation (`dSeparated`),
edge mutilation `G_{\underline{X}}` (`mutilateOut`), and Pearl's Back-Door (Def. 3.3.1)
and Front-Door (Def. 3.3.3) graphical identification criteria:

* `FinDAG n`: finite directed graph on `Fin n` bundled with a topological-order witness
  `rank : Fin n → ℕ` proving strict acyclicity (`finDAG_acyclic`, `finDAG_irrefl`).
* `reachFinset` & `mem_reachFinset_iff`: computable polynomial-time finite transitive
  closure proved equivalent to `Relation.ReflTransGen`.
* `ActiveTrail` & `activeWalk_to_activeTrail`: exact Pearl active simple trails (`Nodup`)
  with a formal DAG walk-to-simple-trail collapse theorem.
* `checkDSep` & `checkDSep_iff_dSeparated`: computable Bayes-Ball d-separation checker
  proved sound and complete with respect to formal `dSeparated`.
* `checkBackdoor`, `backdoor_soundness_check`, and `checkBackdoor_iff`: decidable
  back-door criterion checker proved sound and complete for `IsBackdoorSet`.
* `checkFrontdoor`, `frontdoor_soundness_check`, and `checkFrontdoor_iff`: decidable
  front-door criterion checker proved sound and complete for `IsFrontdoorSet`.
-/

set_option autoImplicit false

namespace EcologicalCausalInferenceProofs

open Finset

/-! ### 1. Finite DAGs with topological-order acyclicity witness -/

/-- A finite directed acyclic graph on `Fin n` witnessed by a strictly increasing
topological rank function `rank : Fin n → ℕ`. -/
structure FinDAG (n : ℕ) where
  edge : Fin n → Fin n → Bool
  rank : Fin n → ℕ
  acyclic : ∀ u v : Fin n, edge u v = true → rank u < rank v

/-- Reflexive-transitive directed reachability `u →* v` in `g`. -/
def DirReach {n : ℕ} (g : FinDAG n) : Fin n → Fin n → Prop :=
  Relation.ReflTransGen (fun u v => g.edge u v = true)

/-- Non-empty directed reachability `u →+ v` in `g`. -/
def DirReachPos {n : ℕ} (g : FinDAG n) : Fin n → Fin n → Prop :=
  Relation.TransGen (fun u v => g.edge u v = true)

theorem dirReach_rank_le {n : ℕ} (g : FinDAG n) {u v : Fin n} (h : DirReach g u v) :
    g.rank u ≤ g.rank v := by
  induction h with
  | refl => exact le_rfl
  | tail _ hab ih => exact le_trans ih (le_of_lt (g.acyclic _ _ hab))

theorem dirReachPos_rank_lt {n : ℕ} (g : FinDAG n) {u v : Fin n} (h : DirReachPos g u v) :
    g.rank u < g.rank v := by
  induction h with
  | single hab => exact g.acyclic _ _ hab
  | tail _ hbc ih => exact lt_trans ih (g.acyclic _ _ hbc)

/-- Every `FinDAG` is strictly acyclic: no vertex has a non-empty directed cycle to itself. -/
theorem finDAG_acyclic {n : ℕ} (g : FinDAG n) (u : Fin n) : ¬ DirReachPos g u u := by
  intro h
  exact lt_irrefl (g.rank u) (dirReachPos_rank_lt g h)

/-- Every `FinDAG` is irreflexive (no self-loops). -/
theorem finDAG_irrefl {n : ℕ} (g : FinDAG n) (u : Fin n) : g.edge u u = false := by
  cases h : g.edge u u
  · rfl
  · exfalso
    exact lt_irrefl (g.rank u) (g.acyclic u u h)

/-- Mutilated graph `G_{\underline{X}}` obtained by deleting all outgoing directed edges
from vertices in `X`. -/
def mutilateOut {n : ℕ} (g : FinDAG n) (X : Fin n → Bool) : FinDAG n where
  edge u v := if X u then false else g.edge u v
  rank := g.rank
  acyclic u v h := by
    cases hx : X u
    · simp only [hx, Bool.false_eq_true, ↓reduceIte] at h
      exact g.acyclic u v h
    · simp only [hx, ↓reduceIte, Bool.false_eq_true] at h

theorem mutilateOut_edge_of_mem {n : ℕ} (g : FinDAG n) (X : Fin n → Bool)
    {u v : Fin n} (hu : X u = true) : (mutilateOut g X).edge u v = false := by
  simp [mutilateOut, hu]

theorem mutilateOut_edge_of_not_mem {n : ℕ} (g : FinDAG n) (X : Fin n → Bool)
    {u v : Fin n} (hu : X u = false) : (mutilateOut g X).edge u v = g.edge u v := by
  simp [mutilateOut, hu]

/-- Vertex `v` is a descendant of `X` in `g` (reflexively). -/
def IsDescendant {n : ℕ} (g : FinDAG n) (X : Fin n → Bool) (v : Fin n) : Prop :=
  ∃ x : Fin n, X x = true ∧ DirReach g x v

/-- Vertex `v` is an ancestor of `Z` in `g` (reflexively). -/
def IsAncestor {n : ℕ} (g : FinDAG n) (Z : Fin n → Bool) (v : Fin n) : Prop :=
  ∃ z : Fin n, Z z = true ∧ DirReach g v z

/-- Non-empty directed path from `u` to `v` that visits no vertex in `M`. -/
inductive DirPathAvoiding {n : ℕ} (g : FinDAG n) (M : Fin n → Bool) : Fin n → Fin n → Prop where
  | single {u v : Fin n} :
      M u = false → M v = false → g.edge u v = true → DirPathAvoiding g M u v
  | step {u w v : Fin n} :
      M u = false → g.edge u w = true → DirPathAvoiding g M w v → DirPathAvoiding g M u v

private lemma dirPathAvoiding_start_not_mem {n : ℕ} {g : FinDAG n} {M : Fin n → Bool}
    {u v : Fin n} (h : DirPathAvoiding g M u v) : M u = false := by
  cases h with
  | single hu _ _ => exact hu
  | step hu _ _ => exact hu

/-! ### 2. Computable finite transitive closure via bounded fixed-point iteration -/

/-- One-step forward expansion under boolean transition relation `R`. -/
def stepFinset {α : Type*} [Fintype α] [DecidableEq α]
    (R : α → α → Bool) (S : Finset α) : Finset α :=
  S ∪ Finset.univ.filter (fun b => ∃ a ∈ S, R a b = true)

/-- Bounded-step transitive closure of `init` under `R` over a finite state space `α`. -/
def reachFinset {α : Type*} [Fintype α] [DecidableEq α]
    (R : α → α → Bool) (init : Finset α) : Finset α :=
  (stepFinset R)^[Fintype.card α] init

private lemma subset_stepFinset {α : Type*} [Fintype α] [DecidableEq α]
    (R : α → α → Bool) (S : Finset α) : S ⊆ stepFinset R S :=
  Finset.subset_union_left

private lemma stepFinset_mono {α : Type*} [Fintype α] [DecidableEq α]
    (R : α → α → Bool) {S T : Finset α} (h : S ⊆ T) :
    stepFinset R S ⊆ stepFinset R T := by
  intro b hb
  unfold stepFinset at hb ⊢
  rw [Finset.mem_union] at hb ⊢
  rcases hb with hb | hb
  · exact Or.inl (h hb)
  · right
    rw [Finset.mem_filter] at hb ⊢
    rcases hb with ⟨_, a, ha, hab⟩
    exact ⟨Finset.mem_univ b, a, h ha, hab⟩

private lemma iter_subset_succ {α : Type*} [Fintype α] [DecidableEq α]
    (R : α → α → Bool) (init : Finset α) (k : ℕ) :
    (stepFinset R)^[k] init ⊆ (stepFinset R)^[k + 1] init := by
  rw [Function.iterate_succ_apply']
  exact subset_stepFinset R _

private lemma init_subset_iter {α : Type*} [Fintype α] [DecidableEq α]
    (R : α → α → Bool) (init : Finset α) : ∀ k : ℕ, init ⊆ (stepFinset R)^[k] init
  | 0 => Finset.Subset.refl _
  | k + 1 => Finset.Subset.trans (init_subset_iter R init k) (iter_subset_succ R init k)

private lemma iter_fixed_after {α : Type*} [Fintype α] [DecidableEq α]
    (f : Finset α → Finset α) (init : Finset α) {k : ℕ}
    (hfix : f (f^[k] init) = f^[k] init) : ∀ m : ℕ, f^[k + m] init = f^[k] init
  | 0 => rfl
  | m + 1 => by
      rw [← Nat.add_assoc, Function.iterate_succ_apply', iter_fixed_after f init hfix m, hfix]

private lemma reachFinset_fixed {α : Type*} [Fintype α] [DecidableEq α]
    (R : α → α → Bool) (init : Finset α) :
    stepFinset R (reachFinset R init) = reachFinset R init := by
  unfold reachFinset
  by_contra hne
  have hall : ∀ k ≤ Fintype.card α,
      stepFinset R ((stepFinset R)^[k] init) ≠ (stepFinset R)^[k] init := by
    intro k hk heq
    have hm := iter_fixed_after (stepFinset R) init heq (Fintype.card α - k)
    rw [Nat.add_sub_of_le hk] at hm
    rw [hm] at hne
    exact hne heq
  have hcard : ∀ k ≤ Fintype.card α + 1, k ≤ ((stepFinset R)^[k] init).card := by
    intro k
    induction k with
    | zero => intro _; exact Nat.zero_le _
    | succ j ih =>
        intro hj
        have hj' : j ≤ Fintype.card α := Nat.le_of_succ_le_succ hj
        have hlt : ((stepFinset R)^[j] init).card < ((stepFinset R)^[j + 1] init).card := by
          apply Finset.card_lt_card
          rw [Finset.ssubset_iff_subset_ne]
          refine ⟨iter_subset_succ R init j, ?_⟩
          intro heq
          apply hall j hj'
          rw [← Function.iterate_succ_apply' (stepFinset R) j init]
          exact heq.symm
        have hprev := ih (Nat.le_trans hj' (Nat.le_succ _))
        exact Nat.succ_le_of_lt (Nat.lt_of_le_of_lt hprev hlt)
  have hbig := hcard (Fintype.card α + 1) (le_refl _)
  have hle : ((stepFinset R)^[Fintype.card α + 1] init).card ≤ Fintype.card α :=
    Finset.card_le_univ _
  exact Nat.not_succ_le_self (Fintype.card α) (Nat.le_trans hbig hle)

/-- Computable `reachFinset` agrees exactly with `Relation.ReflTransGen`. -/
theorem mem_reachFinset_iff {α : Type*} [Fintype α] [DecidableEq α]
    (R : α → α → Bool) (init : Finset α) (b : α) :
    b ∈ reachFinset R init ↔
      ∃ a ∈ init, Relation.ReflTransGen (fun x y => R x y = true) a b := by
  constructor
  · intro hb
    have hstep : ∀ k : ℕ, ∀ y ∈ (stepFinset R)^[k] init,
        ∃ a ∈ init, Relation.ReflTransGen (fun x z => R x z = true) a y := by
      intro k
      induction k with
      | zero =>
          intro y hy
          exact ⟨y, hy, Relation.ReflTransGen.refl⟩
      | succ j ih =>
          intro y hy
          rw [Function.iterate_succ_apply'] at hy
          unfold stepFinset at hy
          rw [Finset.mem_union] at hy
          rcases hy with hy | hy
          · exact ih y hy
          · rw [Finset.mem_filter] at hy
            rcases hy with ⟨_, c, hc, hcy⟩
            rcases ih c hc with ⟨a, ha, hac⟩
            exact ⟨a, ha, Relation.ReflTransGen.tail hac hcy⟩
    exact hstep (Fintype.card α) b hb
  · rintro ⟨a, ha, hab⟩
    induction hab with
    | refl => exact init_subset_iter R init (Fintype.card α) ha
    | tail _ hcb ih =>
        rw [← reachFinset_fixed R init]
        unfold stepFinset
        rw [Finset.mem_union]
        right
        rw [Finset.mem_filter]
        exact ⟨Finset.mem_univ _, _, ih, hcb⟩

private lemma reflTransGen_swap {α : Type*} {R : α → α → Prop} {u v : α} :
    Relation.ReflTransGen (fun a b => R b a) u v ↔ Relation.ReflTransGen R v u := by
  constructor
  · intro h
    induction h with
    | refl => exact Relation.ReflTransGen.refl
    | tail _ hba ih => exact Relation.ReflTransGen.head hba ih
  · intro h
    induction h with
    | refl => exact Relation.ReflTransGen.refl
    | tail _ hab ih => exact Relation.ReflTransGen.head hab ih

/-- Computable descendant finset of `X` in `g`. -/
def descFinset {n : ℕ} (g : FinDAG n) (X : Fin n → Bool) : Finset (Fin n) :=
  reachFinset g.edge (Finset.univ.filter fun u => X u = true)

/-- Computable ancestor finset of `Z` in `g`. -/
def ancFinset {n : ℕ} (g : FinDAG n) (Z : Fin n → Bool) : Finset (Fin n) :=
  reachFinset (fun u v => g.edge v u) (Finset.univ.filter fun u => Z u = true)

theorem mem_descFinset_iff {n : ℕ} (g : FinDAG n) (X : Fin n → Bool) (v : Fin n) :
    v ∈ descFinset g X ↔ IsDescendant g X v := by
  unfold descFinset IsDescendant DirReach
  rw [mem_reachFinset_iff]
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]

theorem mem_ancFinset_iff {n : ℕ} (g : FinDAG n) (Z : Fin n → Bool) (v : Fin n) :
    v ∈ ancFinset g Z ↔ IsAncestor g Z v := by
  unfold ancFinset IsAncestor DirReach
  rw [mem_reachFinset_iff]
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨z, hz, h⟩
    exact ⟨z, hz, reflTransGen_swap.mp h⟩
  · rintro ⟨z, hz, h⟩
    exact ⟨z, hz, reflTransGen_swap.mpr h⟩

/-! ### 3. Pearl Active Trails, Walk-to-Trail Collapse, and Decidable d-Separation -/

/-- Oriented edge traversal: `d = true` traverses `u → v` (arrowhead at `v`),
`d = false` traverses `u ← v` (tail at `v`). -/
def dirEdge {n : ℕ} (g : FinDAG n) (u : Fin n) (d : Bool) (v : Fin n) : Bool :=
  if d then g.edge u v else g.edge v u

/-- Pearl's (2009, Def. 1.2.3) active-triple condition at internal vertex `v`:
a collider (`true, false`, i.e., `→ v ←`) is active iff `v ∈ An(Z)`; every non-collider
(chain or fork) is active iff `v ∉ Z`. -/
def tripleActive {n : ℕ} (g : FinDAG n) (Z : Fin n → Bool)
    (d_in : Bool) (v : Fin n) (d_out : Bool) : Prop :=
  match d_in, d_out with
  | true, false => IsAncestor g Z v
  | _, _ => Z v = false

/-- Validity of a suffix of edge steps `(d_i, v_i)` starting from `(u, d_in)`. -/
def ValidSteps {n : ℕ} (g : FinDAG n) (Z : Fin n → Bool) :
    Fin n → Bool → List (Bool × Fin n) → Prop
  | _, _, [] => True
  | u, d_in, (d_out, w) :: rest =>
      tripleActive g Z d_in u d_out ∧ dirEdge g u d_out w = true ∧ ValidSteps g Z w d_out rest

/-- Last vertex of a walk starting at `x` with edge steps `es`. -/
def walkEnd {n : ℕ} (x : Fin n) : List (Bool × Fin n) → Fin n
  | [] => x
  | (_, v) :: rest => walkEnd v rest

/-- Vertex sequence visited by a walk starting at `x` with edge steps `es`. -/
def walkVertices {n : ℕ} (x : Fin n) (es : List (Bool × Fin n)) : List (Fin n) :=
  x :: es.map Prod.snd

/-- A non-empty active walk starting at `x` (outside `Z`) with edge steps `es`. -/
def ActiveWalk {n : ℕ} (g : FinDAG n) (Z : Fin n → Bool)
    (x : Fin n) (es : List (Bool × Fin n)) : Prop :=
  match es with
  | [] => False
  | (d1, v1) :: rest =>
      Z x = false ∧ dirEdge g x d1 v1 = true ∧ ValidSteps g Z v1 d1 rest

/-- Pearl's (2009, Def. 1.2.3) active simple trail (`Nodup`) from `x` to `y` given `Z`. -/
def ActiveTrail {n : ℕ} (g : FinDAG n) (Z : Fin n → Bool) (x y : Fin n) : Prop :=
  (x = y ∧ Z x = false) ∨
  ∃ es : List (Bool × Fin n),
    ActiveWalk g Z x es ∧ walkEnd x es = y ∧ Z y = false ∧ (walkVertices x es).Nodup

/-- Pearl d-separation: no active simple trail connects any `x ∈ X` to any `y ∈ Y` given `Z`. -/
def dSeparated {n : ℕ} (g : FinDAG n) (X Y Z : Fin n → Bool) : Prop :=
  ∀ x y : Fin n, X x = true → Y y = true → ¬ ActiveTrail g Z x y

private lemma walkEnd_append {n : ℕ} (x : Fin n) (es1 es2 : List (Bool × Fin n)) :
    walkEnd x (es1 ++ es2) = walkEnd (walkEnd x es1) es2 := by
  induction es1 generalizing x with
  | nil => rfl
  | cons e rest ih =>
      rcases e with ⟨d, v⟩
      exact ih v

private lemma validSteps_append_iff {n : ℕ} {g : FinDAG n} {Z : Fin n → Bool}
    {u : Fin n} {d_in : Bool} {es1 es2 : List (Bool × Fin n)} :
    ValidSteps g Z u d_in (es1 ++ es2) ↔
      ValidSteps g Z u d_in es1 ∧
        match es1.getLast? with
        | none => ValidSteps g Z u d_in es2
        | some (d_last, v_last) => ValidSteps g Z v_last d_last es2 := by
  induction es1 generalizing u d_in with
  | nil => simp [ValidSteps]
  | cons e rest ih =>
      rcases e with ⟨d', w⟩
      cases rest with
      | nil =>
          simp [ValidSteps, and_assoc]
      | cons e2 rest2 =>
          rw [List.cons_append]
          change (tripleActive g Z d_in u d' ∧ dirEdge g u d' w = true ∧
            ValidSteps g Z w d' ((e2 :: rest2) ++ es2)) ↔ _
          rw [ih, List.getLast?_cons_cons,
              List.getLast?_eq_some_getLast (List.cons_ne_nil e2 rest2)]
          change (tripleActive g Z d_in u d' ∧ dirEdge g u d' w = true ∧
            ValidSteps g Z w d' (e2 :: rest2) ∧ _) ↔
            ((tripleActive g Z d_in u d' ∧ dirEdge g u d' w = true ∧
              ValidSteps g Z w d' (e2 :: rest2)) ∧ _)
          simp only [and_assoc]

/-- Key DAG lemma: an active forward-entering suffix starting at `u` (strictly downstream of `v`
in topological rank) that eventually returns to `v` must hit an active collider downstream of
`v`, forcing `IsAncestor g Z v`. -/
private lemma fwd_return_isAncestor {n : ℕ} {g : FinDAG n} {Z : Fin n → Bool} {v : Fin n}
    (tail : List (Bool × Fin n)) :
    ∀ {u : Fin n},
      DirReach g v u →
      g.rank v < g.rank u →
      ValidSteps g Z u true tail →
      walkEnd u tail = v →
      IsAncestor g Z v := by
  induction tail with
  | nil =>
      intro u _ hlt _ hend
      simp only [walkEnd] at hend
      subst hend
      exact absurd hlt (lt_irrefl _)
  | cons e rest ih =>
      intro u hreach hlt hvalid hend
      rcases e with ⟨d', w⟩
      rcases hvalid with ⟨htrip, hedge, hrest⟩
      cases d' with
      | false =>
          rcases htrip with ⟨z, hz, huz⟩
          exact ⟨z, hz, Relation.ReflTransGen.trans hreach huz⟩
      | true =>
          simp only [dirEdge, ↓reduceIte] at hedge
          have hreach' : DirReach g v w := Relation.ReflTransGen.tail hreach hedge
          have hlt' : g.rank v < g.rank w := lt_trans hlt (g.acyclic u w hedge)
          exact ih hreach' hlt' hrest hend

private lemma exists_dup_split {α : Type*} {l : List α} (hnd : ¬ l.Nodup) :
    ∃ (l1 l2 l3 : List α) (a : α), l = l1 ++ a :: l2 ++ a :: l3 := by
  induction l with
  | nil => exact absurd List.nodup_nil hnd
  | cons x xs ih =>
      rw [List.nodup_cons] at hnd
      by_cases hmem : x ∈ xs
      · rcases List.append_of_mem hmem with ⟨l2, l3, rfl⟩
        exact ⟨[], l2, l3, x, by simp⟩
      · have hnd' : ¬ xs.Nodup := fun h => hnd ⟨hmem, h⟩
        rcases ih hnd' with ⟨l1, l2, l3, a, rfl⟩
        exact ⟨x :: l1, l2, l3, a, by simp⟩

private lemma map_snd_split {α β : Type*} {l : List (α × β)} {s1 s2 : List β} {b : β}
    (h : l.map Prod.snd = s1 ++ b :: s2) :
    ∃ (l1 l2 : List (α × β)) (a : α),
      l = l1 ++ (a, b) :: l2 ∧ l1.map Prod.snd = s1 ∧ l2.map Prod.snd = s2 := by
  induction s1 generalizing l with
  | nil =>
      cases l with
      | nil => simp at h
      | cons e rest =>
          rcases e with ⟨a, b'⟩
          simp only [List.map_cons, List.nil_append, List.cons.injEq] at h
          rcases h with ⟨rfl, hrest⟩
          exact ⟨[], rest, a, rfl, rfl, hrest⟩
  | cons y ys ih =>
      cases l with
      | nil => simp at h
      | cons e rest =>
          simp only [List.map_cons, List.cons_append, List.cons.injEq] at h
          rcases h with ⟨rfl, hrest⟩
          rcases ih hrest with ⟨l1, l2, a, rfl, h1, h2⟩
          exact ⟨e :: l1, l2, a, rfl, by simp [h1], h2⟩

private lemma exists_snd_dup_split {n : ℕ} {es : List (Bool × Fin n)}
    (hnd : ¬ (es.map Prod.snd).Nodup) :
    ∃ (es1 es2 es3 : List (Bool × Fin n)) (d1 d2 : Bool) (v : Fin n),
      es = es1 ++ (d1, v) :: es2 ++ (d2, v) :: es3 := by
  rcases exists_dup_split hnd with ⟨s1, s2, s3, v, hsplit⟩
  have hsplit' : es.map Prod.snd = s1 ++ v :: (s2 ++ v :: s3) := by
    simpa [List.append_assoc] using hsplit
  rcases map_snd_split hsplit' with ⟨es1, rest, d1, rfl, _, hrest⟩
  rcases map_snd_split hrest with ⟨es2, es3, d2, rfl, _, _⟩
  exact ⟨es1, es2, es3, d1, d2, v, by simp [List.append_assoc]⟩

private lemma activeWalk_shortcut_at_start {n : ℕ} {g : FinDAG n} {Z : Fin n → Bool}
    {x : Fin n} {es1 es2 : List (Bool × Fin n)} {dx : Bool}
    (hw : ActiveWalk g Z x (es1 ++ (dx, x) :: es2)) :
    (es2 = [] ∧ walkEnd x (es1 ++ (dx, x) :: es2) = x ∧ Z x = false) ∨
    (ActiveWalk g Z x es2 ∧ walkEnd x es2 = walkEnd x (es1 ++ (dx, x) :: es2) ∧
      es2.length < (es1 ++ (dx, x) :: es2).length) := by
  have hzx : Z x = false := by
    cases es1 with
    | nil => exact hw.1
    | cons e r => exact hw.1
  have hend : walkEnd x (es1 ++ (dx, x) :: es2) = walkEnd x es2 := by
    rw [walkEnd_append]
    rfl
  cases es2 with
  | nil =>
      left
      exact ⟨rfl, hend, hzx⟩
  | cons e3 rest3 =>
      right
      rcases e3 with ⟨d3, w3⟩
      have hv_tail : ValidSteps g Z x dx ((d3, w3) :: rest3) := by
        cases es1 with
        | nil =>
            simp only [List.nil_append, ActiveWalk] at hw
            exact hw.2.2
        | cons e1 r1 =>
            rcases e1 with ⟨d1, v1⟩
            simp only [List.cons_append, ActiveWalk] at hw
            have h1 := validSteps_append_iff.mp hw.2.2
            cases r1 with
            | nil =>
                simp only [List.getLast?_nil] at h1
                exact h1.2.2.2
            | cons e1' r1' =>
                have hne : (e1' :: r1') ≠ [] := List.cons_ne_nil _ _
                rcases List.exists_cons_of_ne_nil (List.reverse_ne_nil_iff.mpr hne) with _
                have hgl := List.getLast?_eq_some_getLast hne
                rw [hgl] at h1
                exact h1.2.2.2
      rcases hv_tail with ⟨_, hedge3, hrest3⟩
      refine ⟨⟨hzx, hedge3, hrest3⟩, hend.symm, ?_⟩
      simp
      omega

private lemma activeWalk_to_activeTrail_aux {n : ℕ} {g : FinDAG n} {Z : Fin n → Bool}
    {x y : Fin n} :
    ∀ k : ℕ, ∀ es : List (Bool × Fin n),
      es.length ≤ k →
      ActiveWalk g Z x es →
      walkEnd x es = y →
      Z y = false →
      ActiveTrail g Z x y := by
  intro k
  induction k with
  | zero =>
      intro es hlen hw _ _
      cases es with
      | nil => exact False.elim hw
      | cons _ _ => simp at hlen
  | succ k ih =>
      intro es hlen hw hend hzy
      by_cases hnd : (walkVertices x es).Nodup
      · exact Or.inr ⟨es, hw, hend, hzy, hnd⟩
      · unfold walkVertices at hnd
        rw [List.nodup_cons] at hnd
        by_cases hxmem : x ∈ es.map Prod.snd
        · rcases List.append_of_mem hxmem with ⟨s1, s2, hsp⟩
          rcases map_snd_split hsp with ⟨es1, es2, dx, rfl, _, _⟩
          rcases activeWalk_shortcut_at_start hw with ⟨_, hend', hzx⟩ | ⟨hw2, hend2, hlt2⟩
          · exact Or.inl ⟨by rw [← hend, hend'], hzx⟩
          · exact ih es2 (Nat.le_of_lt_succ (lt_of_lt_of_le hlt2 hlen)) hw2 (hend2.trans hend) hzy
        · have hnd_snd : ¬ (es.map Prod.snd).Nodup := fun h => hnd ⟨hxmem, h⟩
          rcases exists_snd_dup_split hnd_snd with ⟨es1, es2, es3, d1, d2, v, rfl⟩
          -- Build the shorter walk es' = es1 ++ (d1, v) :: es3
          have hlen' : (es1 ++ (d1, v) :: es3).length ≤ k := by
            have hlt : (es1 ++ (d1, v) :: es3).length <
                (es1 ++ (d1, v) :: es2 ++ (d2, v) :: es3).length := by
              simp
              omega
            exact Nat.le_of_lt_succ (lt_of_lt_of_le hlt hlen)
          have hend' : walkEnd x (es1 ++ (d1, v) :: es3) = y := by
            rw [← hend]
            simp only [walkEnd_append, walkEnd]
          -- Extract validity of the prefix up to (d1, v), the middle loop, and the suffix es3
          have hmid_and_suf : ValidSteps g Z v d1 (es2 ++ (d2, v) :: es3) := by
            cases es1 with
            | nil =>
                simp only [List.nil_append, List.cons_append, ActiveWalk] at hw
                exact hw.2.2
            | cons e1 r1 =>
                rcases e1 with ⟨da, va⟩
                simp only [List.cons_append, ActiveWalk] at hw
                have hsplit := validSteps_append_iff.mp (by
                  simpa [List.append_assoc] using hw.2.2 :
                    ValidSteps g Z va da (r1 ++ (d1, v) :: (es2 ++ (d2, v) :: es3)))
                cases r1 with
                | nil =>
                    simp only [List.getLast?_nil] at hsplit
                    exact hsplit.2.2.2
                | cons e1' r1' =>
                    have hne : (e1' :: r1') ≠ [] := List.cons_ne_nil _ _
                    rw [List.getLast?_eq_some_getLast hne] at hsplit
                    exact hsplit.2.2.2
          have hmid_split := validSteps_append_iff.mp hmid_and_suf
          have hv_es3 : ValidSteps g Z v d2 es3 := by
            cases es2 with
            | nil =>
                simp only [List.getLast?_nil] at hmid_split
                exact hmid_split.2.2.2
            | cons e2 r2 =>
                have hne : (e2 :: r2) ≠ [] := List.cons_ne_nil _ _
                rw [List.getLast?_eq_some_getLast hne] at hmid_split
                exact hmid_split.2.2.2
          -- Prove ValidSteps g Z v d1 es3
          have hv_es3_from_d1 : ValidSteps g Z v d1 es3 := by
            cases es3 with
            | nil => trivial
            | cons e3 rest3 =>
                rcases e3 with ⟨d3, w3⟩
                rcases hv_es3 with ⟨htrip23, hedge3, hrest3⟩
                refine ⟨?_, hedge3, hrest3⟩
                cases d1 with
                | false =>
                    -- Left first v from d1 = false along the non-empty loop es2 ++ [(d2, v)]
                    cases es2 with
                    | nil => exact hmid_and_suf.1
                    | cons e2 r2 =>
                        rcases e2 with ⟨dm, wm⟩
                        exact hmid_and_suf.1
                | true =>
                    cases d3 with
                    | true =>
                        -- Leaving second v via d3 = true forces Z v = false regardless of d2
                        cases d2 with
                        | false => exact htrip23
                        | true => exact htrip23
                    | false =>
                        -- Collider at v: use closed forward-returning walk lemma on es2 ++ [(d2, v)]
                        have hloop_valid : ValidSteps g Z v true (es2 ++ [(d2, v)]) := by
                          have hsp := validSteps_append_iff.mp (by
                            simpa [List.append_assoc] using hmid_and_suf :
                              ValidSteps g Z v true ((es2 ++ [(d2, v)]) ++ ((false, w3) :: rest3)))
                          exact hsp.1
                        have hloop_end : walkEnd v (es2 ++ [(d2, v)]) = v := by
                          rw [walkEnd_append]; rfl
                        cases hloop : es2 ++ [(d2, v)] with
                        | nil => exact absurd hloop (List.append_ne_nil_of_right_ne_nil _ (List.cons_ne_nil _ _))
                        | cons e0 tail0 =>
                            rcases e0 with ⟨d0, w0⟩
                            rw [hloop] at hloop_valid hloop_end
                            rcases hloop_valid with ⟨ht0, hedge0, htail0⟩
                            cases d0 with
                            | false => exact ht0
                            | true =>
                                simp only [dirEdge, ↓reduceIte] at hedge0
                                exact fwd_return_isAncestor tail0
                                  (Relation.ReflTransGen.single hedge0)
                                  (g.acyclic v w0 hedge0)
                                  htail0
                                  hloop_end
          -- Reassemble ActiveWalk g Z x (es1 ++ (d1, v) :: es3)
          have hw' : ActiveWalk g Z x (es1 ++ (d1, v) :: es3) := by
            cases es1 with
            | nil =>
                simp only [List.nil_append, List.cons_append, ActiveWalk] at hw ⊢
                exact ⟨hw.1, hw.2.1, hv_es3_from_d1⟩
            | cons e1 r1 =>
                rcases e1 with ⟨da, va⟩
                simp only [List.cons_append, ActiveWalk] at hw ⊢
                refine ⟨hw.1, hw.2.1, ?_⟩
                have hsplit := validSteps_append_iff.mp (by
                  simpa [List.append_assoc] using hw.2.2 :
                    ValidSteps g Z va da (r1 ++ (d1, v) :: (es2 ++ (d2, v) :: es3)))
                apply validSteps_append_iff.mpr
                refine ⟨hsplit.1, ?_⟩
                cases r1 with
                | nil =>
                    simp only [List.getLast?_nil] at hsplit ⊢
                    exact ⟨hsplit.2.1, hsplit.2.2.1, hv_es3_from_d1⟩
                | cons e1' r1' =>
                    have hne : (e1' :: r1') ≠ [] := List.cons_ne_nil _ _
                    rw [List.getLast?_eq_some_getLast hne] at hsplit ⊢
                    exact ⟨hsplit.2.1, hsplit.2.2.1, hv_es3_from_d1⟩
          exact ih (es1 ++ (d1, v) :: es3) hlen' hw' hend' hzy

/-- Every active walk in a `FinDAG` collapses to an active simple (`Nodup`) trail. -/
theorem activeWalk_to_activeTrail {n : ℕ} {g : FinDAG n} {Z : Fin n → Bool}
    {x y : Fin n} {es : List (Bool × Fin n)}
    (hw : ActiveWalk g Z x es) (hend : walkEnd x es = y) (hzy : Z y = false) :
    ActiveTrail g Z x y :=
  activeWalk_to_activeTrail_aux es.length es (le_refl _) hw hend hzy

/-! ### 4. Computable Bayes-Ball d-Separation Checker -/

/-- One-step Bayes-Ball transition on `(vertex, arrived_via_arrowhead)`. -/
def bayesStep {n : ℕ} (g : FinDAG n) (Z : Fin n → Bool) (ancZ : Finset (Fin n))
    (s t : Fin n × Bool) : Bool :=
  let (v, d_in) := s
  let (w, d_out) := t
  let ok := match d_in, d_out with
    | true, false => decide (v ∈ ancZ)
    | _, _ => !Z v
  ok && dirEdge g v d_out w

/-- Initial Bayes-Ball frontier leaving `X \ Z`. -/
def bayesInit {n : ℕ} (g : FinDAG n) (X Z : Fin n → Bool) : Finset (Fin n × Bool) :=
  Finset.univ.filter fun s =>
    ∃ x : Fin n, X x = true ∧ Z x = false ∧ dirEdge g x s.2 s.1 = true

/-- Computable polynomial-time d-separation checker (`true` iff `X ⟂ Y | Z` in `g`). -/
def checkDSep {n : ℕ} (g : FinDAG n) (X Y Z : Fin n → Bool) : Bool :=
  let noOverlap := decide (∀ v : Fin n, ¬ (X v = true ∧ Y v = true ∧ Z v = false))
  let ancZ := ancFinset g Z
  let reach := reachFinset (bayesStep g Z ancZ) (bayesInit g X Z)
  let noActive := decide (∀ s ∈ reach, ¬ (Y s.1 = true ∧ Z s.1 = false))
  noOverlap && noActive

private lemma bayesStep_eq_true_iff {n : ℕ} (g : FinDAG n) (Z : Fin n → Bool)
    (s t : Fin n × Bool) :
    bayesStep g Z (ancFinset g Z) s t = true ↔
      tripleActive g Z s.2 s.1 t.2 ∧ dirEdge g s.1 t.2 t.1 = true := by
  rcases s with ⟨v, d_in⟩
  rcases t with ⟨w, d_out⟩
  unfold bayesStep tripleActive
  cases d_in <;> cases d_out <;> simp [mem_ancFinset_iff]

private lemma validSteps_to_reflTransGen {n : ℕ} {g : FinDAG n} {Z : Fin n → Bool}
    {u : Fin n} {du : Bool} {es : List (Bool × Fin n)}
    (hv : ValidSteps g Z u du es) :
    ∃ d_end : Bool,
      Relation.ReflTransGen
        (fun s t => bayesStep g Z (ancFinset g Z) s t = true)
        (u, du) (walkEnd u es, d_end) := by
  induction es generalizing u du with
  | nil => exact ⟨du, Relation.ReflTransGen.refl⟩
  | cons e rest ih =>
      rcases e with ⟨d', w⟩
      rcases hv with ⟨htrip, hedge, hrest⟩
      rcases ih hrest with ⟨d_end, hrt⟩
      have hstep : bayesStep g Z (ancFinset g Z) (u, du) (w, d') = true :=
        (bayesStep_eq_true_iff g Z (u, du) (w, d')).mpr ⟨htrip, hedge⟩
      exact ⟨d_end, Relation.ReflTransGen.head hstep hrt⟩

private lemma reflTransGen_to_validSteps {n : ℕ} {g : FinDAG n} {Z : Fin n → Bool}
    {s t : Fin n × Bool}
    (h : Relation.ReflTransGen
      (fun a b => bayesStep g Z (ancFinset g Z) a b = true) s t) :
    ∃ es : List (Bool × Fin n), ValidSteps g Z s.1 s.2 es ∧ walkEnd s.1 es = t.1 := by
  induction h using Relation.ReflTransGen.head_induction_on with
  | refl => exact ⟨[], trivial, rfl⟩
  | @head a b hab _ ih =>
      rcases (bayesStep_eq_true_iff g Z a b).mp hab with ⟨htrip, hedge⟩
      rcases ih with ⟨es, hvalid, hend⟩
      exact ⟨(b.2, b.1) :: es, ⟨htrip, hedge, hvalid⟩, hend⟩

/-- Exact soundness and completeness of `checkDSep` with respect to Pearl's `dSeparated`. -/
theorem checkDSep_iff_dSeparated {n : ℕ} (g : FinDAG n) (X Y Z : Fin n → Bool) :
    checkDSep g X Y Z = true ↔ dSeparated g X Y Z := by
  unfold checkDSep dSeparated
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨hnoOv, hnoAct⟩ x y hx hy htrail
    rcases htrail with ⟨rfl, hzx⟩ | ⟨es, hwalk, hend, hzy, _⟩
    · exact hnoOv x ⟨hx, hy, hzx⟩
    · cases es with
      | nil => exact hwalk
      | cons e1 rest =>
          rcases e1 with ⟨d1, v1⟩
          rcases hwalk with ⟨hzx, hedge1, hvalid⟩
          have hinit : (v1, d1) ∈ bayesInit g X Z := by
            unfold bayesInit
            rw [Finset.mem_filter]
            exact ⟨Finset.mem_univ _, x, hx, hzx, hedge1⟩
          rcases validSteps_to_reflTransGen hvalid with ⟨d_end, hrt⟩
          have hmem : (walkEnd v1 rest, d_end) ∈
              reachFinset (bayesStep g Z (ancFinset g Z)) (bayesInit g X Z) :=
            (mem_reachFinset_iff _ _ _).mpr ⟨(v1, d1), hinit, hrt⟩
          have hend' : walkEnd v1 rest = y := hend
          exact hnoAct (walkEnd v1 rest, d_end) hmem ⟨by rw [hend']; exact hy, by rw [hend']; exact hzy⟩
  · intro hdsep
    refine ⟨?_, ?_⟩
    · intro v ⟨hxv, hyv, hzv⟩
      exact hdsep v v hxv hyv (Or.inl ⟨rfl, hzv⟩)
    · intro s hs ⟨hys, hzs⟩
      rcases (mem_reachFinset_iff _ _ _).mp hs with ⟨s0, hs0, hrt⟩
      unfold bayesInit at hs0
      rw [Finset.mem_filter] at hs0
      rcases hs0 with ⟨_, x, hx, hzx, hedge0⟩
      rcases reflTransGen_to_validSteps hrt with ⟨rest, hvalid, hend⟩
      have hwalk : ActiveWalk g Z x ((s0.2, s0.1) :: rest) := ⟨hzx, hedge0, hvalid⟩
      have htrail : ActiveTrail g Z x s.1 :=
        activeWalk_to_activeTrail hwalk hend hzs
      exact hdsep x s.1 hx hys htrail

/-! ### 5. Pearl's Back-Door and Front-Door Criteria -/

/-- Pairwise disjointness of two vertex indicator predicates. -/
def DisjointMask {n : ℕ} (A B : Fin n → Bool) : Prop :=
  ∀ v : Fin n, ¬ (A v = true ∧ B v = true)

instance {n : ℕ} (A B : Fin n → Bool) : Decidable (DisjointMask A B) := by
  unfold DisjointMask; infer_instance

/-- Pearl's Back-Door Criterion (Pearl 2009, Definition 3.3.1):
`X`, `Y`, `Z` are pairwise disjoint, no vertex in `Z` is a descendant of `X`, and `Z`
d-separates `X` from `Y` in the mutilated graph `G_{\underline{X}}`. -/
def IsBackdoorSet {n : ℕ} (g : FinDAG n) (X Y Z : Fin n → Bool) : Prop :=
  DisjointMask X Y ∧
  DisjointMask X Z ∧
  DisjointMask Y Z ∧
  (∀ z : Fin n, Z z = true → ¬ IsDescendant g X z) ∧
  dSeparated (mutilateOut g X) X Y Z

/-- Decidable boolean checker for Pearl's Back-Door Criterion. -/
def checkBackdoor {n : ℕ} (g : FinDAG n) (X Y Z : Fin n → Bool) : Bool :=
  let descX := descFinset g X
  decide (DisjointMask X Y) &&
  decide (DisjointMask X Z) &&
  decide (DisjointMask Y Z) &&
  decide (∀ z : Fin n, Z z = true → z ∉ descX) &&
  checkDSep (mutilateOut g X) X Y Z

/-- Soundness and completeness of `checkBackdoor` with respect to `IsBackdoorSet`. -/
theorem checkBackdoor_iff {n : ℕ} (g : FinDAG n) (X Y Z : Fin n → Bool) :
    checkBackdoor g X Y Z = true ↔ IsBackdoorSet g X Y Z := by
  unfold checkBackdoor IsBackdoorSet
  simp only [Bool.and_eq_true, decide_eq_true_eq, mem_descFinset_iff, checkDSep_iff_dSeparated,
    and_assoc]

/-- Soundness of the decidable back-door checker: `checkBackdoor g X Y Z = true` implies
formal `IsBackdoorSet g X Y Z`. -/
theorem backdoor_soundness_check {n : ℕ} (g : FinDAG n) (X Y Z : Fin n → Bool)
    (h : checkBackdoor g X Y Z = true) : IsBackdoorSet g X Y Z :=
  (checkBackdoor_iff g X Y Z).mp h

/-- Pearl's Front-Door Criterion (Pearl 2009, Definition 3.3.3):
1. `X`, `Y`, `M` are pairwise disjoint and `M` is non-empty.
2. `M` intercepts every directed path from `X` to `Y`.
3. There is no unblocked back-door path from `X` to `M` (`∅` d-separates `X` and `M` in `G_{\underline{X}}`).
4. Every back-door path from `M` to `Y` is blocked by `X` (`X` contains no descendant of `M`
   and `X` d-separates `M` and `Y` in `G_{\underline{M}}`). -/
def IsFrontdoorSet {n : ℕ} (g : FinDAG n) (X Y M : Fin n → Bool) : Prop :=
  DisjointMask X Y ∧
  DisjointMask X M ∧
  DisjointMask Y M ∧
  (∃ m : Fin n, M m = true) ∧
  (∀ x y : Fin n, X x = true → Y y = true → ¬ DirPathAvoiding g M x y) ∧
  dSeparated (mutilateOut g X) X M (fun _ => false) ∧
  (∀ x : Fin n, X x = true → ¬ IsDescendant g M x) ∧
  dSeparated (mutilateOut g M) M Y X

/-- One-step directed edge avoiding `M`. -/
def avoidEdge {n : ℕ} (g : FinDAG n) (M : Fin n → Bool) (u v : Fin n) : Bool :=
  !M u && !M v && g.edge u v

/-- Vertices reachable in one directed edge from `X` while avoiding `M`. -/
def firstAvoid {n : ℕ} (g : FinDAG n) (M X : Fin n → Bool) : Finset (Fin n) :=
  Finset.univ.filter fun w =>
    ∃ x : Fin n, X x = true ∧ M x = false ∧ M w = false ∧ g.edge x w = true

private lemma dirPathAvoiding_snoc {n : ℕ} {g : FinDAG n} {M : Fin n → Bool}
    {u a b : Fin n} (hp : DirPathAvoiding g M u a)
    (hma : M a = false) (hmb : M b = false) (hab : g.edge a b = true) :
    DirPathAvoiding g M u b := by
  induction hp with
  | single hu _ huv =>
      exact DirPathAvoiding.step hu huv (DirPathAvoiding.single hma hmb hab)
  | step hu huw _ ihp =>
      exact DirPathAvoiding.step hu huw (ihp hma hab)

private lemma mem_reachAvoid_iff {n : ℕ} (g : FinDAG n) (M X : Fin n → Bool) (y : Fin n) :
    y ∈ reachFinset (avoidEdge g M) (firstAvoid g M X) ↔
      ∃ x : Fin n, X x = true ∧ DirPathAvoiding g M x y := by
  rw [mem_reachFinset_iff]
  constructor
  · rintro ⟨w, hw, hrt⟩
    unfold firstAvoid at hw
    rw [Finset.mem_filter] at hw
    rcases hw with ⟨_, x, hx, hmx, hmw, hxw⟩
    have haux : ∀ z : Fin n,
        Relation.ReflTransGen (fun a b => avoidEdge g M a b = true) w z →
        DirPathAvoiding g M x z := by
      intro z h
      induction h with
      | refl => exact DirPathAvoiding.single hmx hmw hxw
      | @tail a b _ hab ih =>
          unfold avoidEdge at hab
          simp only [Bool.and_eq_true, Bool.not_eq_true'] at hab
          rcases hab with ⟨⟨hma, hmb⟩, hab'⟩
          exact dirPathAvoiding_snoc ih hma hmb hab'
    exact ⟨x, hx, haux y hrt⟩
  · rintro ⟨x, hx, hp⟩
    induction hp with
    | @single u v hmu hmv huv =>
        refine ⟨v, ?_, Relation.ReflTransGen.refl⟩
        unfold firstAvoid
        rw [Finset.mem_filter]
        exact ⟨Finset.mem_univ v, u, hx, hmu, hmv, huv⟩
    | @step u w v hmu huw hrest _ =>
        have hmw : M w = false := dirPathAvoiding_start_not_mem hrest
        have hw0 : w ∈ firstAvoid g M X := by
          unfold firstAvoid
          rw [Finset.mem_filter]
          exact ⟨Finset.mem_univ w, u, hx, hmu, hmw, huw⟩
        have hrt : ∀ {a b : Fin n}, DirPathAvoiding g M a b →
            Relation.ReflTransGen (fun c d => avoidEdge g M c d = true) a b := by
          intro a b hp'
          induction hp' with
          | single ha hb hab =>
              refine Relation.ReflTransGen.single ?_
              simp [avoidEdge, ha, hb, hab]
          | step ha hac hr ih' =>
              have hc : M _ = false := dirPathAvoiding_start_not_mem hr
              refine Relation.ReflTransGen.head ?_ ih'
              simp [avoidEdge, ha, hc, hac]
        exact ⟨w, hw0, hrt hrest⟩

/-- Decidable boolean checker for Pearl's Front-Door Criterion. -/
def checkFrontdoor {n : ℕ} (g : FinDAG n) (X Y M : Fin n → Bool) : Bool :=
  let unblocked := reachFinset (avoidEdge g M) (firstAvoid g M X)
  let descM := descFinset g M
  decide (DisjointMask X Y) &&
  decide (DisjointMask X M) &&
  decide (DisjointMask Y M) &&
  decide (∃ m : Fin n, M m = true) &&
  decide (∀ y : Fin n, Y y = true → y ∉ unblocked) &&
  checkDSep (mutilateOut g X) X M (fun _ => false) &&
  decide (∀ x : Fin n, X x = true → x ∉ descM) &&
  checkDSep (mutilateOut g M) M Y X

/-- Soundness and completeness of `checkFrontdoor` with respect to `IsFrontdoorSet`. -/
theorem checkFrontdoor_iff {n : ℕ} (g : FinDAG n) (X Y M : Fin n → Bool) :
    checkFrontdoor g X Y M = true ↔ IsFrontdoorSet g X Y M := by
  unfold checkFrontdoor IsFrontdoorSet
  simp only [Bool.and_eq_true, decide_eq_true_eq, mem_descFinset_iff, mem_reachAvoid_iff,
    checkDSep_iff_dSeparated, and_assoc]
  have hinter :
      (∀ y : Fin n, Y y = true → ¬ ∃ x : Fin n, X x = true ∧ DirPathAvoiding g M x y) ↔
        ∀ x y : Fin n, X x = true → Y y = true → ¬ DirPathAvoiding g M x y := by
    constructor
    · intro h x y hx hy hp
      exact h y hy ⟨x, hx, hp⟩
    · rintro h y hy ⟨x, hx, hp⟩
      exact h x y hx hy hp
  rw [hinter]

/-- Soundness of the decidable front-door checker: `checkFrontdoor g X Y M = true` implies
formal `IsFrontdoorSet g X Y M`. -/
theorem frontdoor_soundness_check {n : ℕ} (g : FinDAG n) (X Y M : Fin n → Bool)
    (h : checkFrontdoor g X Y M = true) : IsFrontdoorSet g X Y M :=
  (checkFrontdoor_iff g X Y M).mp h

end EcologicalCausalInferenceProofs
