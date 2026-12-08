# User Guide

`EcologicalCausalInference.jl` organises causal inference into six complementary
modules plus five zero-overwrite weak-dependency extensions.

## 1. Graphical Identification Before Estimation

Always encode domain assumptions explicitly as a [`CausalDAG`](@ref) or
[`ADMG`](@ref) (when latent confounders `<->` exist) before fitting an estimator:

- Use [`minimal_backdoor_sets`](@ref) or [`canonical_adjustment_set`](@ref) to obtain
  valid adjustment sets (exact parity with `dagitty::adjustmentSets`), and
  [`check_m_bias`](@ref) to flag pre-treatment colliders.
- Use [`swig`](@ref) to split treatment nodes into random and fixed halves and verify
  conditional exchangeability ``Y^a \perp\!\!\!\perp A \mid L`` directly via
  [`d_separated`](@ref).
- When latent confounders block all back-door sets, invoke the complete
  Shpitser–Pearl algorithm [`identify_causal_effect`](@ref): it either produces an
  evaluable identifying functional (covering front-door, Napkin, and nested Markov
  identifiability) or returns a [`HedgeWitness`](@ref) proving non-identifiability.
- Use [`SelectionDiagram`](@ref) and [`check_transportability`](@ref) to check whether
  experimental estimates transfer across ecosystems.

## 2. Point-Treatment, Survival, and Longitudinal g-Methods

For point treatments under conditional exchangeability, compare multiple estimators to
verify model robustness:

- [`fit_ipw_msm`](@ref): unstabilised, stabilised, IPCW-adjusted, effect-modification,
  and continuous-treatment dose–response marginal structural models with Liang–Zeger
  sandwich SEs (exact parity with `geepack::geeglm`).
- [`fit_gformula`](@ref) and [`fit_gestimation`](@ref): parametric standardisation and
  1- or multi-parameter structural nested mean models.
- [`fit_aipw`](@ref) and [`fit_tmle`](@ref): doubly robust estimators with optional
  stratified `K`-fold cross-fitting and influence-function standard errors.
- [`fit_causal_survival_ipw`](@ref), [`fit_causal_survival_gformula`](@ref), and
  [`emulate_target_trial`](@ref): discrete-time causal survival curves and target trial
  emulation (including clone–censor–weight for grace-period interventions).
- [`LongitudinalData`](@ref) with [`fit_longitudinal_ipw`](@ref),
  [`fit_longitudinal_gformula`](@ref) (Rao–Blackwellised with exact empirical baseline
  stratification, analytical linear-tower / stage-``K`` marginalisation, small all-binary
  tree enumeration, and CRN across treated/control regimes), [`fit_ice_gformula`](@ref)
  (Bang–Robins doubly robust ICE supporting state-dependent dynamic regimes), and
  [`fit_longitudinal_gestimation`](@ref) under treatment–confounder feedback.

## 3. Instrumental Variables, Partial Identification, Counterfactuals & Mediation

When unobserved confounding cannot be eliminated:

- Use [`wald_iv`](@ref) and [`fit_iv_2sls`](@ref) with first-stage weak-IV ``F``-tests
  and weak-IV-robust Anderson–Rubin confidence sets, and check
  [`check_pearl_iv_inequalities`](@ref).
- Compute assumption-transparent exact `Rational` partial-identification intervals with
  [`balke_pearl_bounds`](@ref) (closed-form or JuMP LP) and [`manski_bounds`](@ref).
- Perform exact three-step Abduction–Action–Prediction counterfactual inference on
  [`StructuralCausalModel`](@ref) and [`LinearGaussianSCM`](@ref) via
  [`evaluate_counterfactual`](@ref), compute Tian–Pearl sharp bounds on `PNS`, `PN`,
  and `PS` via [`probabilities_of_causation`](@ref), and decompose direct/indirect
  pathways via [`fit_causal_mediation`](@ref).

## 4. Conservation Econometrics, Confounding Sensitivity & Ecosystem Bridges

For landscape and marine quasi-experiments:

- Use [`fit_baci`](@ref), [`fit_mbaci`](@ref) (CR1/CR2 and Rademacher wild cluster
  bootstrap), [`fit_did`](@ref), [`fit_event_study`](@ref) (pre-trend Wald ``F``-test),
  [`fit_staggered_did`](@ref) (Callaway & Sant'Anna 2021), and
  [`fit_synthetic_control`](@ref) + [`placebo_test`](@ref) (Abadie et al. 2010).
- Stress-test every observational conclusion with [`rosenbaum_bounds`](@ref),
  [`ovb_sensitivity`](@ref) (Cinelli & Hazlett 2020), and [`e_value`](@ref)
  (VanderWeele & Ding 2017).
- Load `DecisionAnalysis`, `AdaptiveManagement`, `ResilienceCore`, `ModelProvenance`,
  or `EcologicalMonitoring` to price causal study designs via EVSI/ENBS/Blackwell
  deficiency, bridge dynamic causal regimes into evaluated `MDPPolicy` objects, and
  emit machine-auditable derivation ledgers and provenance records.
