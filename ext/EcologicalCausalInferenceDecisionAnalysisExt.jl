module EcologicalCausalInferenceDecisionAnalysisExt

using DecisionAnalysis: DecisionAnalysis, DecisionProblem, Experiment, deficiency, enbs,
    evpi, evsi, state_labels
using EcologicalCausalInference: EcologicalCausalInference, CausalDesignVOI,
    CausalDesignVOITable, VALID_CAUSAL_DESIGNS, _causal_design_likelihood_matrix

function _causal_design_experiment(
        design::Symbol,
        state_effects::AbstractVector{<:Real};
        states::Union{Nothing, AbstractVector{Symbol}} = nothing,
        sigma_noise::Real = 1.0,
        n_sites::Int = 10,
        n_pre::Int = 2,
        n_post::Int = 2,
        confounding_bias::Real = 0.0,
        confounding_sd::Real = 0.5,
        compliance::Real = 0.6,
        bins::Int = 40,
        cost::Real = 0.0,
        grid_bounds::Union{Nothing, Tuple{Real, Real}} = nothing
    )
    L, sigs, _, _ = _causal_design_likelihood_matrix(
        design, state_effects;
        sigma_noise = sigma_noise,
        n_sites = n_sites,
        n_pre = n_pre,
        n_post = n_post,
        confounding_bias = confounding_bias,
        confounding_sd = confounding_sd,
        compliance = compliance,
        bins = bins,
        grid_bounds = grid_bounds,
    )
    return Experiment(L; signals = sigs, states = states, cost = Float64(cost))
end

function _compare_causal_designs_voi(
        dp::DecisionProblem,
        designs::AbstractVector{Symbol},
        state_effects::AbstractVector{<:Real};
        costs::AbstractDict{Symbol, <:Real} = Dict{Symbol, Float64}(),
        reference::Symbol = :rct,
        sigma_noise::Real = 1.0,
        n_sites::Int = 10,
        n_pre::Int = 2,
        n_post::Int = 2,
        confounding_bias::Real = 0.0,
        confounding_sd::Real = 0.5,
        compliance::Real = 0.6,
        bins::Int = 25,
        optimizer = nothing
    )::CausalDesignVOITable
    st = state_labels(dp)
    length(state_effects) == length(st) ||
        throw(DimensionMismatch("state_effects length must match DecisionProblem states ($(length(st)))"))

    # Build reference experiment on a common signal support
    ref_exp = _causal_design_experiment(
        reference, state_effects;
        states = st, sigma_noise = sigma_noise, n_sites = n_sites,
        n_pre = n_pre, n_post = n_post, confounding_bias = confounding_bias,
        confounding_sd = confounding_sd, compliance = compliance,
        bins = bins, cost = Float64(get(costs, reference, 0.0)),
    )
    evpi_val = Float64(evpi(dp))

    rows = CausalDesignVOI[]
    for d in designs
        L, sigs, bias, sd = _causal_design_likelihood_matrix(
            d, state_effects;
            sigma_noise = sigma_noise, n_sites = n_sites,
            n_pre = n_pre, n_post = n_post, confounding_bias = confounding_bias,
            confounding_sd = confounding_sd, compliance = compliance, bins = bins,
        )
        c = Float64(get(costs, d, 0.0))
        exp_d = Experiment(L; signals = sigs, states = st, cost = c)
        v_evsi = Float64(evsi(dp, exp_d))
        v_enbs = Float64(enbs(dp, exp_d))
        # Blackwell deficiency delta(exp_d, ref_exp) (how much information d loses vs reference)
        def_val = if d === reference
            0.0
        else
            Float64(deficiency(exp_d, ref_exp; optimizer = optimizer))
        end
        push!(rows, CausalDesignVOI(d, bias, sd, c, v_evsi, v_enbs, def_val))
    end
    return CausalDesignVOITable(reference, evpi_val, rows)
end

end # module EcologicalCausalInferenceDecisionAnalysisExt
