module EcologicalCausalInferenceResilienceCoreExt

using EcologicalCausalInference: EcologicalCausalInference, AIPWResult, BACIResult,
    BalkePearlBounds, DiDResult, GEstimationResult, GFormulaResult, IPWResult, IVResult,
    IdentificationResult, OVBSensitivityResult, StaggeredDiDResult, SyntheticControlResult,
    TMLEResult
using ResilienceCore: ResilienceCore, DerivationEvent, ModelLedger

function _events_for_result(res::IdentificationResult)::Vector{DerivationEvent}
    wit = Dict{Symbol, Any}(
        :identifiable => res.identifiable,
        :treatment => copy(res.treatment),
        :outcome => copy(res.outcome),
        :formula => res.formula,
    )
    if res.hedge !== nothing
        wit[:hedge_F] = copy(res.hedge.F)
        wit[:hedge_F_prime] = copy(res.hedge.F_prime)
    end
    tier = res.identifiable ? :checked_runtime : :unverified
    note = res.identifiable ? "Shpitser-Pearl ID: $(res.formula)" :
        "Non-identifiable (hedge witness F=$(res.hedge.F))"
    return DerivationEvent[
        DerivationEvent(
            :derive, first(res.outcome);
            inputs = copy(res.treatment),
            witness = wit,
            verification = tier,
            note = note,
        ),
    ]
end

function _events_for_result(res::IPWResult)::Vector{DerivationEvent}
    wit = Dict{Symbol, Any}(
        :estimator => :ipw_msm,
        :ate => res.ate,
        :se => res.ate_se,
        :ess => res.diagnostics.ess,
        :max_weight => res.diagnostics.max_weight,
        :n => res.n,
    )
    return DerivationEvent[
        DerivationEvent(
            :parameterize, :ipw_msm;
            witness = wit,
            verification = :checked_runtime,
            note = "IPW MSM ATE=$(round(res.ate; digits = 4)) (SE=$(round(res.ate_se; digits = 4)), ESS=$(round(res.diagnostics.ess; digits = 1)))",
        ),
    ]
end

function _events_for_result(res::GFormulaResult)::Vector{DerivationEvent}
    wit = Dict{Symbol, Any}(
        :estimator => :gformula, :ate => res.ate, :se => res.se, :n => res.n,
    )
    return DerivationEvent[
        DerivationEvent(
            :parameterize, :gformula;
            witness = wit,
            verification = :checked_runtime,
            note = "Parametric g-formula ATE=$(round(res.ate; digits = 4)) (n=$(res.n))",
        ),
    ]
end

function _events_for_result(res::GEstimationResult)::Vector{DerivationEvent}
    wit = Dict{Symbol, Any}(
        :estimator => :gestimation, :psi => copy(res.psi), :se => copy(res.se),
        :n_uncensored => res.n_uncensored,
    )
    return DerivationEvent[
        DerivationEvent(
            :parameterize, :snmm_gestimation;
            witness = wit,
            verification = :checked_runtime,
            note = "SNMM g-estimation psi=$(round.(res.psi; digits = 4))",
        ),
    ]
end

function _events_for_result(res::AIPWResult)::Vector{DerivationEvent}
    wit = Dict{Symbol, Any}(
        :estimator => :aipw, :estimand => res.estimand, :estimate => res.estimate,
        :se => res.se, :cross_fit_folds => res.cross_fit_folds, :n => res.n,
    )
    return DerivationEvent[
        DerivationEvent(
            :parameterize, :aipw;
            witness = wit,
            verification = :checked_runtime,
            note = "AIPW ($(res.estimand))=$(round(res.estimate; digits = 4)) (SE=$(round(res.se; digits = 4)))",
        ),
    ]
end

function _events_for_result(res::TMLEResult)::Vector{DerivationEvent}
    wit = Dict{Symbol, Any}(
        :estimator => :tmle, :ate => res.ate, :se => res.se,
        :mean_eic => res.mean_eic, :n => res.n,
    )
    return DerivationEvent[
        DerivationEvent(
            :parameterize, :tmle;
            witness = wit,
            verification = :checked_runtime,
            error_bound = abs(res.mean_eic),
            note = "TMLE ATE=$(round(res.ate; digits = 4)) (SE=$(round(res.se; digits = 4)), |mean(EIC)|=$(round(abs(res.mean_eic); sigdigits = 2)))",
        ),
    ]
end

function _events_for_result(res::BalkePearlBounds)::Vector{DerivationEvent}
    lo, hi = Float64(res.ate_lower), Float64(res.ate_upper)
    wit = Dict{Symbol, Any}(
        :estimator => :balke_pearl_bounds,
        :ate_lower => lo, :ate_upper => hi,
        :iv_satisfied => res.iv_inequalities.satisfied,
        :method => res.method,
    )
    return DerivationEvent[
        DerivationEvent(
            :derive, :balke_pearl_bounds;
            witness = wit,
            verification = :checked_runtime,
            error_bound = 0.5 * (hi - lo),
            note = "Balke-Pearl sharp ATE bounds [$(round(lo; digits = 4)), $(round(hi; digits = 4))]",
        ),
    ]
end

function _events_for_result(res::OVBSensitivityResult)::Vector{DerivationEvent}
    wit = Dict{Symbol, Any}(
        :estimator => :ovb_sensitivity,
        :r2yd_x => res.r2yd_x, :rv_q => res.rv_q, :rv_qa => res.rv_qa,
    )
    return DerivationEvent[
        DerivationEvent(
            :parameterize, :ovb_sensitivity;
            witness = wit,
            verification = :checked_runtime,
            note = "Cinelli-Hazlett OVB sensitivity RV_q=$(round(res.rv_q; digits = 4)), RV_qa=$(round(res.rv_qa; digits = 4))",
        ),
    ]
end

function _events_for_result(res::StaggeredDiDResult)::Vector{DerivationEvent}
    wit = Dict{Symbol, Any}(
        :estimator => :staggered_did,
        :overall_att => res.overall_att, :overall_se => res.overall_se,
        :control_group => res.control_group, :n_units => res.n_units,
    )
    return DerivationEvent[
        DerivationEvent(
            :parameterize, :staggered_did;
            witness = wit,
            verification = :checked_runtime,
            note = "Callaway-Sant'Anna overall ATT=$(round(res.overall_att; digits = 4)) (SE=$(round(res.overall_se; digits = 4)))",
        ),
    ]
end

function _events_for_result(res::SyntheticControlResult)::Vector{DerivationEvent}
    wit = Dict{Symbol, Any}(
        :estimator => :synthetic_control,
        :post_att => res.post_att, :pre_rmspe => res.pre_rmspe,
        :rmspe_ratio => res.rmspe_ratio,
    )
    return DerivationEvent[
        DerivationEvent(
            :parameterize, :synthetic_control;
            witness = wit,
            verification = :checked_runtime,
            error_bound = res.pre_rmspe,
            note = "Synthetic control post ATT=$(round(res.post_att; digits = 4)), pre-RMSPE=$(round(res.pre_rmspe; digits = 4))",
        ),
    ]
end

function _events_for_result(res::Union{IVResult, BACIResult, DiDResult})::Vector{DerivationEvent}
    est = res isa DiDResult ? res.att : res.estimate
    se = res isa IVResult ? res.estimate_se : res.se
    wit = Dict{Symbol, Any}(:type => nameof(typeof(res)), :estimate => est, :se => se)
    return DerivationEvent[
        DerivationEvent(
            :parameterize, nameof(typeof(res));
            witness = wit,
            verification = :checked_runtime,
            note = "$(nameof(typeof(res))) estimate=$(round(est; digits = 4)) (SE=$(round(se; digits = 4)))",
        ),
    ]
end

function _causal_derivation_ledger(
        result;
        model_name::Symbol = :causal_analysis
    )::ModelLedger
    evs = _events_for_result(result)
    meta = Dict{Symbol, Any}(:source_package => "EcologicalCausalInference.jl")
    return ModelLedger(model_name, evs, meta)
end

const _LEDGER_TYPES = Union{
    IdentificationResult, IPWResult, GFormulaResult, GEstimationResult, AIPWResult,
    TMLEResult, BalkePearlBounds, OVBSensitivityResult, StaggeredDiDResult,
    SyntheticControlResult, IVResult, BACIResult, DiDResult,
}

ResilienceCore.derivation_events(r::_LEDGER_TYPES) = _events_for_result(r)
function ResilienceCore.derivation_ledger(r::_LEDGER_TYPES; model_name::Symbol = :causal_analysis)
    return _causal_derivation_ledger(r; model_name = model_name)
end

end # module EcologicalCausalInferenceResilienceCoreExt
