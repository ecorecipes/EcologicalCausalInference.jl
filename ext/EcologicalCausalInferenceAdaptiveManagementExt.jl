module EcologicalCausalInferenceAdaptiveManagementExt

using AdaptiveManagement: AdaptiveManagement, EcologicalMDP, MDPPolicy, bellman_backup,
    evaluate_policy, n_actions, n_states
using EcologicalCausalInference: EcologicalCausalInference, _eval_regime

function _dynamic_regime_to_policy(
        mdp::EcologicalMDP{T},
        regime;
        state_features::Union{Nothing, AbstractDict{Symbol, <:AbstractVector{<:Real}}, AbstractVector{<:AbstractVector{<:Real}}} = nothing,
        stage::Int = 1,
        a_history::AbstractVector{<:Real} = Float64[],
        treated_action::Union{Nothing, Symbol} = nothing,
        control_action::Union{Nothing, Symbol} = nothing
    ) where {T}
    ns = n_states(mdp)
    na = n_actions(mdp)
    na >= 2 || throw(ArgumentError("EcologicalMDP must have at least 2 actions for binary regime mapping"))

    a_ctrl = control_action === nothing ? 1 : findfirst(==(control_action), mdp.actions)
    a_trt = treated_action === nothing ? na : findfirst(==(treated_action), mdp.actions)
    a_ctrl === nothing && throw(ArgumentError("control_action :$control_action not in mdp.actions"))
    a_trt === nothing && throw(ArgumentError("treated_action :$treated_action not in mdp.actions"))

    ah = Float64[Float64(x) for x in a_history]
    pol_idx = Vector{Int}(undef, ns)
    for s in 1:ns
        feat = if state_features === nothing
            Float64[Float64(s)]
        elseif state_features isa AbstractDict
            Float64[Float64(x) for x in state_features[mdp.states[s]]]
        else
            Float64[Float64(x) for x in state_features[s]]
        end
        l_hist = Vector{Vector{Float64}}(undef, stage)
        for k in 1:stage
            l_hist[k] = feat
        end
        act = _eval_regime(regime, stage, l_hist, ah)
        pol_idx[s] = act == 1.0 ? a_trt : a_ctrl
    end

    V = evaluate_policy(mdp, pol_idx; horizon = mdp.horizon)
    F = eltype(V)
    Q = bellman_backup(mdp, V).q_values
    return MDPPolicy{F}(
        copy(mdp.states), copy(mdp.actions), pol_idx, nothing,
        Vector{F}(V), Matrix{F}(Q), :dynamic_causal_regime, 1, 0.0, true, false
    )
end

end # module EcologicalCausalInferenceAdaptiveManagementExt
