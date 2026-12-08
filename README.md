# EcologicalCausalInference.jl

A pure-MIT, Catlab-free Julia 1.13 package for causal inference in ecology,
epidemiology, and conservation management, uniting **Hernán & Robins (2026) *Causal
Inference: What If* (Parts I–III)**, **Judea Pearl (2009) *Causality* (2nd ed.)**, and
modern conservation econometrics.

## Features

1. **Graphical Causal Models, SWIGs, do-Calculus & Complete Identification (`src/graphs_and_id.jl`):**
   - `CausalDAG`, `ADMG` (with c-component / district decomposition), `mutilate`, and
     Richardson–Robins Single-World Intervention Graphs (`SWIG`, `swig`).
   - Exact $O(|V| + |E|)$ Bayes-Ball `d_separated` on both DAGs and ADMGs,
     `testable_implications`, Perković et al. / `dagitty`-exact `is_valid_adjustment_set`,
     `backdoor_sets`, `minimal_backdoor_sets`, `canonical_adjustment_set`, `frontdoor_sets`,
     `frontdoor_estimate`, `sequential_backdoor_criterion`, `find_colliders`, and `check_m_bias`.
   - Pearl's three rules of do-calculus (`check_do_rule1`, `check_do_rule2`, `check_do_rule3`),
     Shpitser–Pearl (2006) complete `identify_causal_effect` with evaluable
     `evaluate_identified_effect` and explicit `HedgeWitness`es, and Bareinboim–Pearl
     `SelectionDiagram` / `check_transportability`.
2. **Point-Treatment g-Methods & Doubly Robust Estimators (`src/point_gmethods.jl`):**
   - Pure-Julia IRLS logistic regression, WLS, HC0–HC3 and CR0–CR2 sandwich covariance.
   - `fit_ipw_msm` (unstabilised, stabilised, IPCW, continuous quadratic dose–response,
     effect modification, truncation, bootstrap), `fit_gformula` (standardisation),
     `fit_gestimation` (1- and multi-parameter SNMMs with score-test inversion CIs),
     `estimate_propensity`, `balance_table`, `match_units` / `estimate_matched_effect`,
     `fit_aipw` (ATE/ATT with K-fold cross-fitting), and `fit_tmle`.
3. **Causal Survival Analysis & Target Trial Emulation (`src/survival_and_trials.jl`):**
   - `fit_causal_survival_ipw` (pooled-logistic hazard MSM and IP-weighted Kaplan–Meier),
     `fit_causal_survival_gformula`, and `TargetTrialSpec` / `emulate_target_trial`
     (`:itt`, `:per_protocol`, `:clone_censor_weight`).
4. **Time-Varying Treatments & Treatment–Confounder Feedback (`src/time_varying.jl`):**
   - `LongitudinalData`, `fit_longitudinal_ipw`, `fit_longitudinal_gformula`
     (Rao–Blackwellised baseline stratification, exact linear-tower & small binary-tree
     collapse, and CRN across treated/control regimes), `fit_ice_gformula` (Bang–Robins
     doubly robust Iterated Conditional Expectations supporting static and dynamic
     state-dependent regimes), and `fit_longitudinal_gestimation`.
5. **Instrumental Variables, Exact Rational Bounds, Structural Counterfactuals & Mediation (`src/iv_bounds_mediation.jl`):**
   - `wald_iv`, `fit_iv_2sls` (classical/HC/CR SEs, weak-IV $F$-stat, Anderson–Rubin CI),
     `check_pearl_iv_inequalities`, exact `Rational` `balke_pearl_bounds` (closed-form &
     optional JuMP LP), `manski_bounds`, `StructuralCausalModel` / `LinearGaussianSCM` /
     `evaluate_counterfactual`, Tian–Pearl `probabilities_of_causation` (`PNS`, `PN`, `PS`),
     and `fit_causal_mediation` (Pearl Mediation Formula, Imai–Keele–Tingley sensitivity,
     and Hernán–Robins separable effects).
6. **Conservation Econometrics & Confounding Sensitivity (`src/quasi_experimental.jl`, `src/confounding_sensitivity.jl`):**
   - `fit_baci`, `fit_mbaci` (CR1/CR2 and Rademacher wild cluster bootstrap), `fit_did`,
     `fit_event_study` (joint pre-trend Wald $F$-test), `fit_staggered_did`
     (Callaway & Sant'Anna 2021), `fit_synthetic_control` + `placebo_test` (Abadie et al.
     2010), `rosenbaum_bounds`, `ovb_sensitivity` (Cinelli & Hazlett 2020), and `e_value`
     (VanderWeele & Ding 2017).
7. **Machine-Checked Lean 4.30 Proofs & Exact Certificates (`src/certificates.jl`, `proofs/`):**
   - Pure-Julia exact rational & graphical JSON certificate exporters (`export_balke_pearl_certificate`,
     `export_tian_pearl_certificate`, `export_adjustment_certificate`) for schemas
     `"balke-pearl-bound/1"`, `"tian-pearl-attribution/1"`, and `"adjustment-set-witness/1"`,
     backed by Lean 4.30 proofs (`proofs/`), axiom auditing (`make audit`), ShadowBench
     SA-PASS semantic alignment (`make shadows`), and `lake exe check_certificate`.
8. **Weak-Dependency Extensions (`ext/`):**
   - `DecisionAnalysis`: `causal_design_experiment`, `compare_causal_designs_voi`
   - `AdaptiveManagement`: `dynamic_regime_to_policy`
   - `ResilienceCore`: `causal_derivation_ledger`, `derivation_events`, `derivation_ledger`
   - `ModelProvenance`: `causal_estimate_to_parameter`, `confounding_knowledge_gap`
   - `EcologicalMonitoring`: `design_observation_channel`

## Cross-Language Parity

`validation/parity_whatif_pearl_r_py.jl` verifies live numerical parity against:
- Official Hernán & Robins *What If* R and Python scripts on `nhefs.csv` (Programs
  12.2–12.7, 13.3, 14.3, 15.2, 16.2, 16.5, 17.1, 17.3, 17.4);
- CRAN R `dagitty`, `MatchIt`, `WeightIt`, `cobalt`, `did`, `Synth`, `mediation`,
  `sensemakr`, `EValue`, `AER`, `geepack`, `sandwich`, and `survival`;
- Python `statsmodels` and `dowhy`;
- Exact Pearl (2009) *Causality* benchmarks (Ch. 3, 7, 8, 9).

## Licence

MIT License — see [LICENSE](LICENSE).
