module EcologicalCausalInferenceEcologicalMonitoringExt

using EcologicalCausalInference: EcologicalCausalInference, _causal_design_likelihood_matrix
using EcologicalMonitoring: ObservationChannel

function _design_observation_channel(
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
        grid_bounds::Union{Nothing, Tuple{Real, Real}} = nothing
    )::ObservationChannel{Float64}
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
    st = states === nothing ? Symbol[Symbol("theta_", i) for i in eachindex(state_effects)] :
        collect(Symbol, states)
    return ObservationChannel(
        st, sigs, L; state_name = :causal_effect, obs_name = design
    )
end

end # module EcologicalCausalInferenceEcologicalMonitoringExt
