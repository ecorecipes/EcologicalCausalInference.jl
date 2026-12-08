# EcologicalCausalInference.jl

A pure-MIT, Catlab-free Julia 1.13 package for causal inference in ecology,
epidemiology, and conservation management, unifying **Hernán & Robins (2026) *Causal
Inference: What If* (Parts I–III)**, **Judea Pearl (2009) *Causality* (2nd ed.)**, and
modern conservation econometrics.

## Capabilities at a Glance

- **Graphical Causal Models, SWIGs, do-Calculus & Complete Identification**:
  `CausalDAG`, `ADMG`, Richardson–Robins `SWIG` (`swig`), `mutilate`, exact Bayes-Ball
  `d_separated`, `testable_implications`, Perković et al. / `dagitty`-exact
  `is_valid_adjustment_set`, `backdoor_sets`, `minimal_backdoor_sets`,
  `canonical_adjustment_set`, `frontdoor_sets`, `frontdoor_estimate`,
  `sequential_backdoor_criterion`, `find_colliders`, `check_m_bias`, Pearl's three
  rules of do-calculus (`check_do_rule1`, `check_do_rule2`, `check_do_rule3`),
  Shpitser–Pearl complete `identify_causal_effect` + `evaluate_identified_effect`
  (with explicit `HedgeWitness`es), and Bareinboim–Pearl `SelectionDiagram` /
  `check_transportability`.
- **Point-Treatment g-Methods & Doubly Robust Estimators**:
  `fit_ipw_msm` (unstabilised, stabilised, IPCW, continuous dose–response, effect
  modification), `fit_gformula` (standardisation), `fit_gestimation` (1- and
  multi-parameter SNMMs with score-test inversion CIs), `estimate_propensity`,
  `balance_table`, `match_units` / `estimate_matched_effect`, `fit_aipw` (with
  optional K-fold cross-fitting), and `fit_tmle`.
- **Causal Survival Analysis & Target Trial Emulation**:
  `fit_causal_survival_ipw` (pooled-logistic hazard MSM and IP-weighted Kaplan–Meier),
  `fit_causal_survival_gformula`, `TargetTrialSpec`, and `emulate_target_trial`
  (`:itt`, `:per_protocol`, `:clone_censor_weight`).
- **Time-Varying Treatments & Treatment–Confounder Feedback**:
  `LongitudinalData`, `fit_longitudinal_ipw`, `fit_longitudinal_gformula`
  (Rao–Blackwellised baseline stratification, exact linear-tower & binary-tree collapse,
  and Common Random Numbers), `fit_ice_gformula` (Bang–Robins doubly robust Iterated
  Conditional Expectations supporting static and dynamic regimes), and
  `fit_longitudinal_gestimation`.
- **Instrumental Variables, Exact Rational Bounds, Structural Counterfactuals & Mediation**:
  `wald_iv`, `fit_iv_2sls` (with weak-IV F and Anderson–Rubin CIs),
  `check_pearl_iv_inequalities`, exact `Rational` `balke_pearl_bounds` (closed-form &
  optional JuMP LP), `manski_bounds`, `StructuralCausalModel` / `LinearGaussianSCM` /
  `evaluate_counterfactual`, exact `Rational` Tian–Pearl `probabilities_of_causation`
  (`PN`, `PS`, `PNS`), and `fit_causal_mediation` (Pearl Mediation Formula,
  Imai–Keele–Tingley sensitivity, and Hernán–Robins separable effects).
- **Conservation Econometrics & Confounding Sensitivity**:
  `fit_baci`, `fit_mbaci` (CR1/CR2 and Rademacher wild cluster bootstrap), `fit_did`,
  `fit_event_study` (joint pre-trend Wald F-test), `fit_staggered_did`
  (Callaway & Sant'Anna 2021), `fit_synthetic_control` + `placebo_test` (Abadie et al.
  2010), `rosenbaum_bounds`, `ovb_sensitivity` (Cinelli & Hazlett 2020), and
  `e_value` (VanderWeele & Ding 2017).
- **Machine-Checked Lean 4.30 Proofs & Exact Certificates (`src/certificates.jl`, `proofs/`):**
  `export_balke_pearl_certificate` (`"balke-pearl-bound/1"`),
  `export_tian_pearl_certificate` (`"tian-pearl-attribution/1"`), and
  `export_adjustment_certificate` (`"adjustment-set-witness/1"`), verified independently by
  `lake exe check_certificate` with zero `sorry` and 100% ShadowBench SA-PASS coverage.
- **Optional Weak-Dependency Extensions**:
  `DecisionAnalysis` (`causal_design_experiment`, `compare_causal_designs_voi`),
  `AdaptiveManagement` (`dynamic_regime_to_policy`),
  `ResilienceCore` (`causal_derivation_ledger`),
  `ModelProvenance` (`causal_estimate_to_parameter`, `confounding_knowledge_gap`), and
  `EcologicalMonitoring` (`design_observation_channel`).

## Quick Start

```julia
using EcologicalCausalInference

# 1. Graphical identification & M-bias check
g = CausalDAG([:Z => :A, :Z => :Y, :A => :Y])
minimal_backdoor_sets(g, :A, :Y)       # [[:Z]]
identify_causal_effect(g, :A, :Y)      # identifiable functional

# 2. Exact Rational Balke-Pearl bounds (Pearl Ch. 8.2.6 Cholestyramine)
chol = (
    p00_0 = 919 // 1000, p01_0 = 0 // 1000, p10_0 = 81 // 1000, p11_0 = 0 // 1000,
    p00_1 = 315 // 1000, p01_1 = 139 // 1000, p10_1 = 73 // 1000, p11_1 = 473 // 1000,
)
balke_pearl_bounds(chol)               # ATE ∈ [49//125, 39//50] == [0.392, 0.780]
```
