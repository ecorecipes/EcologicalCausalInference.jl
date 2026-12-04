# Weak-dependency extension shared helpers, result types, and zero-overwrite
# `Base.get_extension` dispatch stubs.

"""
    VALID_CAUSAL_DESIGNS

Allowed causal study design identifiers for [`causal_design_experiment`](@ref) and
[`design_observation_channel`](@ref):
`:after_only`, `:ci`, `:baci`, `:mbaci`, `:synthetic_control`, `:did`, `:iv`, and `:rct`.
"""
const VALID_CAUSAL_DESIGNS = (
    :after_only, :ci, :baci, :mbaci, :synthetic_control, :did, :iv, :rct,
)

function _causal_design_moments(
        design::Symbol;
        sigma_noise::Float64 = 1.0,
        n_sites::Int = 10,
        n_pre::Int = 2,
        n_post::Int = 2,
        confounding_bias::Float64 = 0.0,
        confounding_sd::Float64 = 0.5,
        compliance::Float64 = 0.6
    )::Tuple{Float64, Float64}
    design in VALID_CAUSAL_DESIGNS ||
        throw(ArgumentError("unknown causal design :$design; expected one of $VALID_CAUSAL_DESIGNS"))
    sigma_noise > 0.0 || throw(ArgumentError("sigma_noise must be positive"))
    n_sites >= 2 || throw(ArgumentError("n_sites must be >= 2"))
    n_pre >= 1 && n_post >= 1 || throw(ArgumentError("n_pre and n_post must be >= 1"))
    confounding_sd >= 0.0 || throw(ArgumentError("confounding_sd must be nonnegative"))
    (0.0 < compliance <= 1.0) || throw(ArgumentError("compliance must lie in (0, 1]"))

    s2 = sigma_noise * sigma_noise
    c2 = confounding_sd * confounding_sd
    t_eff = Float64(min(n_pre, n_post))

    if design === :rct
        return 0.0, sqrt(4.0 * s2 / (n_sites * n_post))
    elseif design === :iv
        return 0.0, sqrt(4.0 * s2 / (n_sites * n_post * compliance * compliance))
    elseif design === :mbaci
        return 0.05 * confounding_bias, sqrt(4.0 * s2 / (n_sites * t_eff) + 0.05 * c2)
    elseif design === :did
        return 0.05 * confounding_bias, sqrt(4.0 * s2 / (n_sites * sqrt(Float64(n_pre * n_post))) + 0.08 * c2)
    elseif design === :synthetic_control
        donor_fac = 1.0 + 1.0 / max(n_sites - 1, 1)
        return 0.08 * confounding_bias, sqrt(2.0 * s2 * donor_fac / n_post + 0.06 * c2)
    elseif design === :baci
        return 0.15 * confounding_bias, sqrt(4.0 * s2 / t_eff + 0.25 * c2)
    elseif design === :ci
        return confounding_bias, sqrt(4.0 * s2 / n_sites + c2)
    else # :after_only
        return 1.5 * confounding_bias, sqrt(2.0 * s2 / n_sites + 2.0 * c2)
    end
end

function _causal_design_likelihood_matrix(
        design::Symbol,
        state_effects::AbstractVector{<:Real};
        sigma_noise::Real = 1.0,
        n_sites::Int = 10,
        n_pre::Int = 2,
        n_post::Int = 2,
        confounding_bias::Real = 0.0,
        confounding_sd::Real = 0.5,
        compliance::Real = 0.6,
        bins::Int = 40,
        grid_bounds::Union{Nothing, Tuple{Real, Real}} = nothing
    )::Tuple{Matrix{Float64}, Vector{Symbol}, Float64, Float64}
    effs = _to_float_vector(state_effects, "state_effects")
    isempty(effs) && throw(ArgumentError("state_effects must be non-empty"))
    bins >= 2 || throw(ArgumentError("bins must be >= 2"))

    bias, sd = _causal_design_moments(
        design;
        sigma_noise = Float64(sigma_noise),
        n_sites = n_sites,
        n_pre = n_pre,
        n_post = n_post,
        confounding_bias = Float64(confounding_bias),
        confounding_sd = Float64(confounding_sd),
        compliance = Float64(compliance),
    )

    means = effs .+ bias
    lo, hi = if grid_bounds === nothing
        (minimum(means) - 5.0 * sd, maximum(means) + 5.0 * sd)
    else
        (Float64(grid_bounds[1]), Float64(grid_bounds[2]))
    end
    lo < hi || throw(ArgumentError("grid_bounds must satisfy lo < hi"))

    edges = collect(range(lo, hi; length = bins + 1))
    n_states = length(effs)
    L = Matrix{Float64}(undef, bins, n_states)
    for j in 1:n_states
        d = Normal(means[j], sd)
        col_sum = 0.0
        for i in 1:bins
            p_lo = i == 1 ? 0.0 : cdf(d, edges[i])
            p_hi = i == bins ? 1.0 : cdf(d, edges[i + 1])
            val = max(p_hi - p_lo, 0.0)
            L[i, j] = val
            col_sum += val
        end
        if col_sum > 0.0
            L[:, j] ./= col_sum
        else
            L[:, j] .= 1.0 / bins
        end
    end
    signals = Symbol[Symbol("bin_", i) for i in 1:bins]
    return L, signals, bias, sd
end

"""
    CausalDesignVOI

Immutable summary row comparing an ecological causal study design's estimator bias/SD,
study cost, Expected Value of Sample Information (`evsi`), Expected Net Benefit of
Sampling (`enbs`), and Blackwell deficiency relative to a reference design (`deficiency`).
"""
struct CausalDesignVOI
    design::Symbol
    bias::Float64
    estimator_sd::Float64
    cost::Float64
    evsi::Float64
    enbs::Float64
    blackwell_deficiency::Float64
end

"""
    CausalDesignVOITable

`Tables.jl`-compatible comparison table returned by [`compare_causal_designs_voi`](@ref).
"""
struct CausalDesignVOITable
    reference::Symbol
    evpi::Float64
    rows::Vector{CausalDesignVOI}
end

Base.length(t::CausalDesignVOITable) = length(t.rows)

const _DVOI_COLS = (:design, :bias, :estimator_sd, :cost, :evsi, :enbs, :blackwell_deficiency)
const _DVOI_TYPES = (Symbol, Float64, Float64, Float64, Float64, Float64, Float64)

Tables.istable(::Type{CausalDesignVOITable}) = true
Tables.rowaccess(::Type{CausalDesignVOITable}) = true
Tables.columnaccess(::Type{CausalDesignVOITable}) = true
Tables.schema(::CausalDesignVOITable) = Tables.Schema(_DVOI_COLS, _DVOI_TYPES)

function Tables.columns(t::CausalDesignVOITable)
    return (
        design = Symbol[r.design for r in t.rows],
        bias = Float64[r.bias for r in t.rows],
        estimator_sd = Float64[r.estimator_sd for r in t.rows],
        cost = Float64[r.cost for r in t.rows],
        evsi = Float64[r.evsi for r in t.rows],
        enbs = Float64[r.enbs for r in t.rows],
        blackwell_deficiency = Float64[r.blackwell_deficiency for r in t.rows],
    )
end

function Tables.rows(t::CausalDesignVOITable)
    return NamedTuple{_DVOI_COLS, Tuple{_DVOI_TYPES...}}[
        (r.design, r.bias, r.estimator_sd, r.cost, r.evsi, r.enbs, r.blackwell_deficiency)
            for r in t.rows
    ]
end

function Base.show(io::IO, t::CausalDesignVOITable)
    print(
        io, "CausalDesignVOITable(", length(t.rows), " designs, ref=:", t.reference,
        ", EVPI=", round(t.evpi; digits = 4), ")"
    )
    return nothing
end

# ------------------------------------------------------------------------------
# Zero-overwrite weak-dependency extension stubs (`Base.get_extension`)
# ------------------------------------------------------------------------------

"""
    causal_design_experiment(design::Symbol, state_effects::AbstractVector{<:Real};
                             states = nothing, sigma_noise = 1.0, n_sites = 10,
                             n_pre = 2, n_post = 2, confounding_bias = 0.0,
                             confounding_sd = 0.5, compliance = 0.6,
                             bins = 40, cost = 0.0, grid_bounds = nothing) -> DecisionAnalysis.Experiment

Convert an ecological causal study design in [`VALID_CAUSAL_DESIGNS`](@ref)
(`:after_only`, `:ci`, `:baci`, `:mbaci`, `:synthetic_control`, `:did`, `:iv`, `:rct`)
into a calibrated column-stochastic `DecisionAnalysis.Experiment` for exact Value of
Information (`evsi`, `enbs`) and Blackwell `deficiency` comparison.

Requires `using DecisionAnalysis` (`EcologicalCausalInferenceDecisionAnalysisExt`).
"""
function causal_design_experiment(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalCausalInference, :EcologicalCausalInferenceDecisionAnalysisExt
    )
    ext === nothing &&
        throw(MissingCausalExtensionError(:causal_design_experiment, :DecisionAnalysis))
    return ext._causal_design_experiment(args...; kwargs...)
end

"""
    compare_causal_designs_voi(dp, designs, state_effects; costs = Dict{Symbol, Float64}(),
                               reference = :rct, kwargs...) -> CausalDesignVOITable

Compare a portfolio of causal study designs on a `DecisionAnalysis.DecisionProblem` `dp`,
returning a `Tables.jl`-compatible [`CausalDesignVOITable`](@ref) reporting each design's
calibrated bias, estimator SD, `evsi`, `enbs`, and Blackwell deficiency relative to
`reference`.

Requires `using DecisionAnalysis` (`EcologicalCausalInferenceDecisionAnalysisExt`).
"""
function compare_causal_designs_voi(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalCausalInference, :EcologicalCausalInferenceDecisionAnalysisExt
    )
    ext === nothing &&
        throw(MissingCausalExtensionError(:compare_causal_designs_voi, :DecisionAnalysis))
    return ext._compare_causal_designs_voi(args...; kwargs...)
end

"""
    dynamic_regime_to_policy(mdp, regime; state_features = nothing, stage = 1,
                             a_history = Float64[], treated_action = nothing,
                             control_action = nothing) -> AdaptiveManagement.MDPPolicy

Bridge a dynamic g-formula treatment regime `regime(k, l_hist, a_hist) -> 0/1` (or static
regime `:always_treat` / `:never_treat`) into an evaluated `AdaptiveManagement.MDPPolicy`
on an `AdaptiveManagement.EcologicalMDP`.

Requires `using AdaptiveManagement` (`EcologicalCausalInferenceAdaptiveManagementExt`).
"""
function dynamic_regime_to_policy(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalCausalInference, :EcologicalCausalInferenceAdaptiveManagementExt
    )
    ext === nothing &&
        throw(MissingCausalExtensionError(:dynamic_regime_to_policy, :AdaptiveManagement))
    return ext._dynamic_regime_to_policy(args...; kwargs...)
end

"""
    causal_derivation_ledger(result; model_name = :causal_analysis) -> ResilienceCore.ModelLedger

Construct an immutable `ResilienceCore.ModelLedger` recording audited derivation events
(identification formula / hedge status, weight ESS, EIC residuals, IV inequalities, or
robustness values) from any `EcologicalCausalInference` identification, estimation,
bounds, or sensitivity result.

Requires `using ResilienceCore` (`EcologicalCausalInferenceResilienceCoreExt`).
"""
function causal_derivation_ledger(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalCausalInference, :EcologicalCausalInferenceResilienceCoreExt
    )
    ext === nothing &&
        throw(MissingCausalExtensionError(:causal_derivation_ledger, :ResilienceCore))
    return ext._causal_derivation_ledger(args...; kwargs...)
end

"""
    causal_estimate_to_parameter(result, name::Symbol; label, units = "effect units",
                                 grade = :empirical, citation_keys = ["HernanRobins2026"],
                                 source_system = "focal ecological study",
                                 uncertainty_axis = :epistemic, notes = "") -> ModelProvenance.LiteratureParameter

Convert an `EcologicalCausalInference` point/interval estimate (or exact partial-identification
bounds) into a machine-auditable `ModelProvenance.LiteratureParameter`.

Requires `using ModelProvenance` (`EcologicalCausalInferenceModelProvenanceExt`).
"""
function causal_estimate_to_parameter(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalCausalInference, :EcologicalCausalInferenceModelProvenanceExt
    )
    ext === nothing &&
        throw(MissingCausalExtensionError(:causal_estimate_to_parameter, :ModelProvenance))
    return ext._causal_estimate_to_parameter(args...; kwargs...)
end

"""
    confounding_knowledge_gap(id::Symbol, parameter::Symbol, result;
                              priority = :high, closure_study = nothing,
                              estimated_study_cost = nothing) -> ModelProvenance.KnowledgeGap

Convert a non-identifiable [`IdentificationResult`](@ref) hedge witness, fragile
[`OVBSensitivityResult`](@ref), or wide [`BalkePearlBounds`](@ref) into a structured
`ModelProvenance.KnowledgeGap` ready for evidence-ledger auditing and VOI triage.

Requires `using ModelProvenance` (`EcologicalCausalInferenceModelProvenanceExt`).
"""
function confounding_knowledge_gap(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalCausalInference, :EcologicalCausalInferenceModelProvenanceExt
    )
    ext === nothing &&
        throw(MissingCausalExtensionError(:confounding_knowledge_gap, :ModelProvenance))
    return ext._confounding_knowledge_gap(args...; kwargs...)
end

"""
    design_observation_channel(design::Symbol, state_effects::AbstractVector{<:Real};
                               states = nothing, kwargs...) -> EcologicalMonitoring.ObservationChannel

Convert an ecological causal study design in [`VALID_CAUSAL_DESIGNS`](@ref) into a
column-stochastic `EcologicalMonitoring.ObservationChannel` for Shannon mutual information
and sequential channel-algebra analysis.

Requires `using EcologicalMonitoring` (`EcologicalCausalInferenceEcologicalMonitoringExt`).
"""
function design_observation_channel(args...; kwargs...)
    ext = Base.get_extension(
        EcologicalCausalInference, :EcologicalCausalInferenceEcologicalMonitoringExt
    )
    ext === nothing &&
        throw(MissingCausalExtensionError(:design_observation_channel, :EcologicalMonitoring))
    return ext._design_observation_channel(args...; kwargs...)
end
