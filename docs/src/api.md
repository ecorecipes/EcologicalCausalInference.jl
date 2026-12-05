# API Reference

```@meta
CurrentModule = EcologicalCausalInference
```

## Module Overview

```@docs
EcologicalCausalInference
```

## Typed Exceptions

```@docs
EcologicalCausalError
CausalGraphError
IdentificationError
EstimationError
CausalConvergenceError
MissingCausalExtensionError
InexactCertificateError
CausalValidationError
```

## Module 1: Graphical Causal Models, SWIGs, do-Calculus & Complete Identification

```@docs
AbstractCausalGraph
CausalDAG
ADMG
SWIG
ConditionalIndependence
FrontdoorResult
MBiasReport
CausalExpr
HedgeWitness
IdentificationResult
SelectionDiagram
TransportabilityResult
graph_vertices
directed_edges
bidirected_edges
topological_order
parents
children
ancestors
descendants
nondescendants
induced_subgraph
c_components
district
mutilate
swig
d_separated
testable_implications
is_valid_adjustment_set
canonical_adjustment_set
backdoor_sets
minimal_backdoor_sets
is_frontdoor_set
frontdoor_sets
frontdoor_estimate
sequential_backdoor_criterion
find_colliders
check_m_bias
check_do_rule1
check_do_rule2
check_do_rule3
identify_causal_effect
evaluate_identified_effect
check_transportability
```

## Module 2: Point-Treatment g-Methods, Matching, Balance & Doubly Robust Estimators

```@docs
WeightDiagnostics
IPWResult
GFormulaResult
GEstimationResult
PropensityFit
BalanceRow
BalanceTable
MatchingResult
MatchedEffectResult
AIPWResult
TMLEResult
fit_ipw_msm
fit_gformula
fit_gestimation
estimate_propensity
balance_table
match_units
estimate_matched_effect
fit_aipw
fit_tmle
```

## Module 3: Causal Survival Analysis & Target Trial Emulation

```@docs
CausalSurvivalResult
TargetTrialSpec
TargetTrialResult
fit_causal_survival_ipw
fit_causal_survival_gformula
emulate_target_trial
```

## Module 4: Time-Varying Treatments & Treatment–Confounder Feedback

```@docs
LongitudinalData
LongitudinalIPWResult
LongitudinalGFormulaResult
LongitudinalGEstimationResult
fit_longitudinal_ipw
fit_longitudinal_gformula
fit_ice_gformula
fit_longitudinal_gestimation
```

## Module 5: Instrumental Variables, Exact Bounds, Counterfactuals & Mediation

```@docs
IVResult
IVInequalityReport
BalkePearlBounds
ManskiBounds
StructuralCausalModel
LinearGaussianSCM
CounterfactualResult
CausationProbabilities
MediationSensitivityCurve
CausalMediationResult
wald_iv
fit_iv_2sls
check_pearl_iv_inequalities
balke_pearl_bounds
manski_bounds
evaluate_counterfactual
probabilities_of_causation
fit_causal_mediation
```

## Module 6: Conservation Econometrics & Confounding Sensitivity

```@docs
BACIResult
DiDResult
EventStudyResult
GroupTimeATT
StaggeredDiDResult
SyntheticControlResult
PlaceboTestResult
RosenbaumBoundsResult
OVBSensitivityResult
EValueResult
fit_baci
fit_mbaci
fit_did
fit_event_study
fit_staggered_did
fit_synthetic_control
placebo_test
rosenbaum_bounds
ovb_sensitivity
e_value
```

## Module 7: Machine-Checked Lean 4.30 Exact Certificates

```@docs
BALKE_PEARL_CERTIFICATE_SCHEMA
TIAN_PEARL_CERTIFICATE_SCHEMA
ADJUSTMENT_SET_CERTIFICATE_SCHEMA
export_balke_pearl_certificate
export_tian_pearl_certificate
export_adjustment_certificate
```

## Weak-Dependency Extensions

```@docs
VALID_CAUSAL_DESIGNS
CausalDesignVOI
CausalDesignVOITable
causal_design_experiment
compare_causal_designs_voi
dynamic_regime_to_policy
causal_derivation_ledger
causal_estimate_to_parameter
confounding_knowledge_gap
design_observation_channel
```
