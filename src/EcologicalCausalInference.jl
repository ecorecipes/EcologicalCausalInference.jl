"""
    EcologicalCausalInference

Pure-MIT, Catlab-free causal inference for ecology, epidemiology, and conservation
management in Julia 1.13, unifying Pearl (2009) *Causality* (2nd ed.), Hernán & Robins
(2026) *Causal Inference: What If* (Parts I–III), and modern conservation econometrics.

Provides:
- **Graphical causal models, SWIGs, do-calculus & complete identification**:
  [`CausalDAG`](@ref), [`ADMG`](@ref), [`SWIG`](@ref), [`swig`](@ref), [`mutilate`](@ref),
  exact Bayes-Ball [`d_separated`](@ref), [`testable_implications`](@ref), Perković et al. /
  `dagitty`-exact [`is_valid_adjustment_set`](@ref), [`backdoor_sets`](@ref),
  [`minimal_backdoor_sets`](@ref), [`canonical_adjustment_set`](@ref),
  [`is_frontdoor_set`](@ref), [`frontdoor_sets`](@ref), [`frontdoor_estimate`](@ref),
  [`sequential_backdoor_criterion`](@ref), [`find_colliders`](@ref), [`check_m_bias`](@ref),
  Pearl's do-calculus ([`check_do_rule1`](@ref), [`check_do_rule2`](@ref),
  [`check_do_rule3`](@ref)), Shpitser–Pearl complete [`identify_causal_effect`](@ref) with
  evaluable [`evaluate_identified_effect`](@ref) and explicit [`HedgeWitness`](@ref)es, and
  Bareinboim–Pearl [`SelectionDiagram`](@ref) / [`check_transportability`](@ref).
- **Point-treatment g-methods, matching & doubly robust estimation**:
  [`fit_ipw_msm`](@ref) (unstabilised, stabilised, IPCW, continuous dose–response, effect
  modification), [`fit_gformula`](@ref), [`fit_gestimation`](@ref) (1- and multi-parameter
  SNMMs), [`estimate_propensity`](@ref), [`match_units`](@ref), [`estimate_matched_effect`](@ref),
  [`balance_table`](@ref), [`fit_aipw`](@ref) (with optional K-fold cross-fitting), and
  [`fit_tmle`](@ref).
- **Causal survival analysis & target trial emulation**:
  [`fit_causal_survival_ipw`](@ref) (pooled-logistic hazard MSM and IP-weighted Kaplan–Meier),
  [`fit_causal_survival_gformula`](@ref), [`TargetTrialSpec`](@ref), and
  [`emulate_target_trial`](@ref) (intention-to-treat, per-protocol IPCW, and
  clone–censor–weight).
- **Time-varying treatments under treatment–confounder feedback**:
  [`LongitudinalData`](@ref), [`fit_longitudinal_ipw`](@ref),
  [`fit_longitudinal_gformula`](@ref), [`fit_ice_gformula`](@ref) (Bang–Robins doubly
  robust Iterated Conditional Expectations supporting dynamic regimes), and
  [`fit_longitudinal_gestimation`](@ref).
- **Instrumental variables, exact rational partial-identification bounds, structural
  counterfactuals & mediation**:
  [`wald_iv`](@ref), [`fit_iv_2sls`](@ref), [`check_pearl_iv_inequalities`](@ref),
  [`balke_pearl_bounds`](@ref) (exact `Rational` closed-form and optional JuMP LP),
  [`manski_bounds`](@ref), [`StructuralCausalModel`](@ref), [`LinearGaussianSCM`](@ref),
  [`evaluate_counterfactual`](@ref), [`probabilities_of_causation`](@ref) (Tian–Pearl sharp
  bounds on `PNS`, `PN`, `PS`), and [`fit_causal_mediation`](@ref) (Pearl's Mediation
  Formula, Imai–Keele–Tingley sensitivity, and Hernán–Robins separable effects).
- **Conservation econometrics & confounding sensitivity**:
  [`fit_baci`](@ref), [`fit_mbaci`](@ref) (CR1/CR2 and Rademacher wild cluster bootstrap),
  [`fit_did`](@ref), [`fit_event_study`](@ref) (with joint pre-trend Wald ``F``-test),
  [`fit_staggered_did`](@ref) (Callaway & Sant'Anna 2021), [`fit_synthetic_control`](@ref),
  [`placebo_test`](@ref), [`rosenbaum_bounds`](@ref), [`ovb_sensitivity`](@ref) (Cinelli &
  Hazlett 2020), and [`e_value`](@ref) (VanderWeele & Ding 2017).
- **Exact Lean 4.30 machine-checked certificates (`src/certificates.jl`, `proofs/`):**
  [`BALKE_PEARL_CERTIFICATE_SCHEMA`](@ref), [`export_balke_pearl_certificate`](@ref),
  [`TIAN_PEARL_CERTIFICATE_SCHEMA`](@ref), [`export_tian_pearl_certificate`](@ref),
  [`ADJUSTMENT_SET_CERTIFICATE_SCHEMA`](@ref), and [`export_adjustment_certificate`](@ref).
- **Optional weak-dependency extensions**:
  `DecisionAnalysis` ([`causal_design_experiment`](@ref), [`compare_causal_designs_voi`](@ref)),
  `AdaptiveManagement` ([`dynamic_regime_to_policy`](@ref)),
  `ResilienceCore` ([`causal_derivation_ledger`](@ref)),
  `ModelProvenance` ([`causal_estimate_to_parameter`](@ref), [`confounding_knowledge_gap`](@ref)),
  and `EcologicalMonitoring` ([`design_observation_channel`](@ref)).
"""
module EcologicalCausalInference

using Distributions: Chisq, FDist, Normal, TDist, ccdf, cdf, pdf, quantile
using EcologicalInterfaces: EcologicalInterfaces
using JuMP: JuMP
using LinearAlgebra: Diagonal, I, Symmetric, cholesky, dot, eigen, inv, issuccess, mul!, norm, qr
using Optim: Optim
using Random: AbstractRNG, Xoshiro, shuffle
using Statistics: cov, mean, std, var
using Tables: Tables

# Exceptions (ADR 0013)
export EcologicalCausalError, CausalGraphError, IdentificationError, EstimationError,
    CausalConvergenceError, MissingCausalExtensionError, InexactCertificateError,
    CausalValidationError

# Module 1: Graphical Causal Models, SWIGs, do-Calculus, ID & Transportability
export AbstractCausalGraph, CausalDAG, ADMG, SWIG, ConditionalIndependence,
    FrontdoorResult, MBiasReport, CausalExpr, HedgeWitness, IdentificationResult,
    SelectionDiagram, TransportabilityResult
export graph_vertices, directed_edges, bidirected_edges, topological_order,
    parents, children, ancestors, descendants, nondescendants, induced_subgraph,
    c_components, district, mutilate, swig, d_separated, testable_implications,
    is_valid_adjustment_set, canonical_adjustment_set, backdoor_sets, minimal_backdoor_sets,
    is_frontdoor_set, frontdoor_sets, frontdoor_estimate, sequential_backdoor_criterion,
    find_colliders, check_m_bias, check_do_rule1, check_do_rule2, check_do_rule3,
    identify_causal_effect, evaluate_identified_effect, check_transportability

# Module 2: Point-Treatment g-Methods, Matching, Balance & Doubly Robust Estimators
export WeightDiagnostics, IPWResult, GFormulaResult, GEstimationResult, PropensityFit,
    BalanceRow, BalanceTable, MatchingResult, MatchedEffectResult, AIPWResult, TMLEResult
export fit_ipw_msm, fit_gformula, fit_gestimation, estimate_propensity, balance_table,
    match_units, estimate_matched_effect, fit_aipw, fit_tmle

# Module 3: Causal Survival Analysis & Target Trial Emulation
export CausalSurvivalResult, TargetTrialSpec, TargetTrialResult
export fit_causal_survival_ipw, fit_causal_survival_gformula, emulate_target_trial

# Module 4: Time-Varying Treatments & Treatment-Confounder Feedback
export LongitudinalData, LongitudinalIPWResult, LongitudinalGFormulaResult,
    LongitudinalGEstimationResult
export fit_longitudinal_ipw, fit_longitudinal_gformula, fit_ice_gformula,
    fit_longitudinal_gestimation

# Module 5: IV, Exact Bounds, Structural Counterfactuals, PN/PS/PNS & Mediation
export IVResult, IVInequalityReport, BalkePearlBounds, ManskiBounds,
    StructuralCausalModel, LinearGaussianSCM, CounterfactualResult,
    CausationProbabilities, MediationSensitivityCurve, CausalMediationResult
export wald_iv, fit_iv_2sls, check_pearl_iv_inequalities, balke_pearl_bounds,
    manski_bounds, evaluate_counterfactual, probabilities_of_causation, fit_causal_mediation

# Module 6: Conservation Econometrics & Confounding Sensitivity
export BACIResult, DiDResult, EventStudyResult, GroupTimeATT, StaggeredDiDResult,
    SyntheticControlResult, PlaceboTestResult, RosenbaumBoundsResult,
    OVBSensitivityResult, EValueResult
export fit_baci, fit_mbaci, fit_did, fit_event_study, fit_staggered_did,
    fit_synthetic_control, placebo_test, rosenbaum_bounds, ovb_sensitivity, e_value

# Weak-dependency extension constants, types & entry points
export VALID_CAUSAL_DESIGNS, CausalDesignVOI, CausalDesignVOITable
export causal_design_experiment, compare_causal_designs_voi, dynamic_regime_to_policy,
    causal_derivation_ledger, causal_estimate_to_parameter, confounding_knowledge_gap,
    design_observation_channel

# Module 7: Machine-Checked Lean 4.30 Exact Certificate Exporters
export BALKE_PEARL_CERTIFICATE_SCHEMA, TIAN_PEARL_CERTIFICATE_SCHEMA,
    ADJUSTMENT_SET_CERTIFICATE_SCHEMA
export export_balke_pearl_certificate, export_tian_pearl_certificate,
    export_adjustment_certificate

include("errors.jl")
include("utils.jl")
include("graphs_and_id.jl")
include("point_gmethods.jl")
include("survival_and_trials.jl")
include("time_varying.jl")
include("iv_bounds_mediation.jl")
include("quasi_experimental.jl")
include("confounding_sensitivity.jl")
include("certificates.jl")
include("extensions.jl")

end # module EcologicalCausalInference
