module EcologicalCausalInferenceModelProvenanceExt

using EcologicalCausalInference: EcologicalCausalInference, AIPWResult, BACIResult,
    BalkePearlBounds, DiDResult, GEstimationResult, GFormulaResult, IPWResult, IVResult,
    IdentificationResult, ManskiBounds, OVBSensitivityResult, StaggeredDiDResult, TMLEResult
using ModelProvenance: KnowledgeGap, LiteratureParameter

function _extract_est_bounds(r::IPWResult)
    return r.ate, r.ate_ci[1], r.ate_ci[2], "IPW MSM estimate (n=$(r.n), ESS=$(round(r.diagnostics.ess; digits = 1)))"
end
function _extract_est_bounds(r::GFormulaResult)
    lo = isfinite(r.ci_lower) ? r.ci_lower : r.ate
    hi = isfinite(r.ci_upper) ? r.ci_upper : r.ate
    return r.ate, lo, hi, "Parametric g-formula estimate (n=$(r.n))"
end
function _extract_est_bounds(r::GEstimationResult)
    return r.psi[1], r.ci_lower[1], r.ci_upper[1], "SNMM g-estimation blip (n=$(r.n_uncensored))"
end
function _extract_est_bounds(r::AIPWResult)
    return r.estimate, r.ci_lower, r.ci_upper, "Doubly robust AIPW ($(r.estimand), folds=$(r.cross_fit_folds), n=$(r.n))"
end
function _extract_est_bounds(r::TMLEResult)
    return r.ate, r.ci_lower, r.ci_upper, "TMLE estimate (folds=$(r.cross_fit_folds), n=$(r.n))"
end
function _extract_est_bounds(r::IVResult)
    return r.estimate, r.estimate_ci[1], r.estimate_ci[2], "IV ($(r.method), F1=$(round(r.first_stage_f; digits = 2)), n=$(r.n))"
end
function _extract_est_bounds(r::Union{BACIResult, DiDResult})
    val = r isa DiDResult ? r.att : r.estimate
    return val, r.ci_lower, r.ci_upper, "$(nameof(typeof(r))) estimate (n=$(r.n))"
end
function _extract_est_bounds(r::StaggeredDiDResult)
    return r.overall_att, r.overall_ci[1], r.overall_ci[2], "Callaway-Sant'Anna staggered DiD (n_units=$(r.n_units))"
end
function _extract_est_bounds(r::Union{BalkePearlBounds, ManskiBounds})
    lo = Float64(r.ate_lower)
    hi = Float64(r.ate_upper)
    return 0.5 * (lo + hi), lo, hi, "Partial-identification bounds [$(round(lo; digits = 4)), $(round(hi; digits = 4))]"
end

function _causal_estimate_to_parameter(
        result,
        name::Symbol;
        label::AbstractString = "Causal effect estimate ($name)",
        units::AbstractString = "effect units",
        grade::Symbol = :empirical,
        citation_keys::AbstractVector{<:AbstractString} = String["HernanRobins2026"],
        source_system::AbstractString = "focal ecological study",
        uncertainty_axis::Symbol = :epistemic,
        notes::AbstractString = ""
    )::LiteratureParameter
    val, lo, hi, default_note = _extract_est_bounds(result)
    lo_safe = min(lo, val)
    hi_safe = max(hi, val)
    full_note = isempty(notes) ? default_note : String(notes)
    return LiteratureParameter(
        name, label, val, lo_safe, hi_safe, units, grade,
        citation_keys, source_system, full_note;
        uncertainty_axis = uncertainty_axis,
    )
end

function _confounding_knowledge_gap(
        id::Symbol,
        parameter::Symbol,
        result::IdentificationResult;
        priority::Symbol = :high,
        closure_study::Union{Nothing, AbstractString} = nothing,
        estimated_study_cost::Union{Nothing, Real} = nothing
    )::KnowledgeGap
    desc = result.identifiable ?
        "Observational causal effect P($(join(result.outcome, ",")) | do($(join(result.treatment, ",")))) identified via $(result.formula) subject to untestable graphical assumptions." :
        "Unmeasured confounding creates a Shpitser-Pearl hedge $(result.hedge) rendering P($(join(result.outcome, ",")) | do($(join(result.treatment, ",")))) non-identifiable."
    study = closure_study === nothing ?
        "Randomised field experiment, instrumental variable study, or measurement of latent confounder breaking hedge." :
        String(closure_study)
    return KnowledgeGap(
        id, parameter, desc,
        "Unresolved confounding may reverse the sign or magnitude of management action effectiveness.",
        "Graphical identification audit via Shpitser-Pearl ID algorithm.",
        study, priority;
        gap_class = :structural,
        uncertainty_axis = :epistemic,
        estimated_study_cost = estimated_study_cost,
    )
end

function _confounding_knowledge_gap(
        id::Symbol,
        parameter::Symbol,
        result::OVBSensitivityResult;
        priority::Symbol = (result.rv_qa < 0.1 ? :high : :medium),
        closure_study::Union{Nothing, AbstractString} = nothing,
        estimated_study_cost::Union{Nothing, Real} = nothing
    )::KnowledgeGap
    desc = "Omitted variable bias sensitivity indicates RV_q=$(round(result.rv_q; digits = 3)) and RV_qa=$(round(result.rv_qa; digits = 3)) for baseline estimate $(round(result.estimate; digits = 3))."
    study = closure_study === nothing ?
        "Targeted confounder measurement or replicated MBACI/RCT trial to bound unobserved confounding below RV_qa." :
        String(closure_study)
    return KnowledgeGap(
        id, parameter, desc,
        "Omitted confounders explaining >= $(round(100 * result.rv_qa; digits = 1))% of residual treatment and outcome variance would nullify statistical significance.",
        "Cinelli-Hazlett (2020) partial-R^2 OVB sensitivity analysis.",
        study, priority;
        gap_class = :parametric,
        uncertainty_axis = :epistemic,
        estimated_study_cost = estimated_study_cost,
    )
end

function _confounding_knowledge_gap(
        id::Symbol,
        parameter::Symbol,
        result::Union{BalkePearlBounds, ManskiBounds};
        priority::Symbol = :high,
        closure_study::Union{Nothing, AbstractString} = nothing,
        estimated_study_cost::Union{Nothing, Real} = nothing
    )::KnowledgeGap
    lo, hi = Float64(result.ate_lower), Float64(result.ate_upper)
    desc = "Partial-identification bounds on ATE span [$(round(lo; digits = 3)), $(round(hi; digits = 3))] (width=$(round(hi - lo; digits = 3)))."
    study = closure_study === nothing ?
        "Higher-compliance randomised encouragement design or full-compliance controlled trial." :
        String(closure_study)
    return KnowledgeGap(
        id, parameter, desc,
        "Wide partial-identification interval leaves management decision ambiguous across plausible causal effects.",
        "Exact nonparametric partial-identification bounds ($(nameof(typeof(result)))).",
        study, priority;
        gap_class = :parametric,
        uncertainty_axis = :epistemic,
        estimated_study_cost = estimated_study_cost,
    )
end

end # module EcologicalCausalInferenceModelProvenanceExt
