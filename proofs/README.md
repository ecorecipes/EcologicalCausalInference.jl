# EcologicalCausalInference.jl — Lean 4.30 Proofs & Certificate Checker

Machine-checked Lean 4.30 formalisation for `EcologicalCausalInference.jl`, sharing the
sibling `../../.lake-packages` Mathlib v4.30.0 checkout (ADR 0005).

## Modules

- `EcologicalCausalInferenceProofs/Finite/BalkePearl.lean` — Binary IV canonical-partition
  response types `RespType := Bool × Bool × Bool × Bool`, Pearl's (1995; 2009, Ch. 8.4)
  four testable IV inequalities (`compatible_implies_iv`), Balke & Pearl's (1997; Pearl
  2009, Ch. 8.2) 8-term sharp ATE bounds (`balkePearl_lower_le_ate`,
  `ate_le_balkePearl_upper`), sharp interventional arm bounds (`balkePearl_y1_bounds`,
  `balkePearl_y0_bounds`), IV feasibility non-emptiness (`balkePearl_lower_le_upper`), and
  dominance over Manski and Robins–Manski–Pearl natural bounds
  (`balkePearl_tighter_than_manski`).
- `EcologicalCausalInferenceProofs/Finite/TianPearl.lean` — Binary counterfactual worlds
  `CFWorld := Bool × Bool × Bool`, Tian & Pearl's (2000; Pearl 2009, Ch. 9) sharp bounds on
  `PNS`, `PN`, and `PS` (`tianPearl_pns_lower_le_pns`, `pns_le_tianPearl_pns_upper`,
  `tianPearl_pn_bounds`, `tianPearl_ps_bounds`), exact point identification under
  monotonicity (`tianPearl_pns_exact_under_monotonicity`,
  `tianPearl_pn_exact_under_monotonicity`, `tianPearl_ps_exact_under_monotonicity`), and
  interval consistency in `[0, 1]` (`tianPearl_bounds_consistent`,
  `tianPearl_monotonic_in_unit_interval`).
- `EcologicalCausalInferenceProofs/Finite/AdjustmentSet.lean` — Finite DAGs (`FinDAG n`)
  with topological-rank acyclicity witness (`finDAG_acyclic`, `finDAG_irrefl`), edge
  mutilation `G_{\underline{X}}` (`mutilateOut`), polynomial-time finite transitive closure
  (`mem_reachFinset_iff`), Pearl's `Nodup` active-trail `dSeparated` with formal DAG
  walk-to-simple-trail collapse (`activeWalk_to_activeTrail`), sound and complete Bayes-Ball
  (`checkDSep_iff_dSeparated`), and sound and complete checkers for Pearl's Back-Door
  (`backdoor_soundness_check`, `checkBackdoor_iff`) and Front-Door
  (`frontdoor_soundness_check`, `checkFrontdoor_iff`) identification criteria.
- `EcologicalCausalInferenceProofs/Certificate/Checkers.lean` & `CheckCertificate.lean` —
  Proved decidable checkers (`RawBalkePearl.accepts_sound`, `RawTianPearl.accepts_sound`,
  `RawAdjustmentSet.accepts_sound`) backing `lake exe check_certificate FILE.json` for
  `"balke-pearl-bound/1"`, `"tian-pearl-attribution/1"`, and `"adjustment-set-witness/1"`,
  verified against 14 fixtures (6 valid + 8 tampered negative controls) in `fixtures/`.
- `EcologicalCausalInferenceProofs/Shadows/*.lean` & `shadows.json` — Four ShadowBench
  SA-PASS ([arXiv:2608.29270v1](https://arxiv.org/html/2608.29270v1)) semantic-alignment
  shadow modules (15 atomic shadows, 23 verified Forward/Backward/Anchor declarations).

## Building & Auditing

Always invoke `lake` / `make` from inside `proofs/` so `elan` uses `leanprover/lean4:v4.30.0`:

```bash
cd proofs
make build
make audit
make shadows
make check-fixtures
```
