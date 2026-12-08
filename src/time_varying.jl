# Module 4: Time-Varying Treatments & Treatment-Confounder Feedback
# (Hernán & Robins 2026, Part III Ch. 19–21: longitudinal IPW MSMs, Monte Carlo
# parametric g-formula, Bang-Robins Iterated Conditional Expectations (ICE) g-formula,
# and sequential backward blip g-estimation of time-varying SNMMs).

"""
    LongitudinalData(A, L, Y; censored = nothing)

Immutable panel dataset for ``K``-stage time-varying treatments under treatment–confounder
feedback ``L_1 \\to A_1 \\to L_2 \\to A_2 \\to \\dots \\to L_K \\to A_K \\to Y``:
- `A::Matrix{Float64}` (`N × K`): binary treatment indicators at stages `1:K`.
- `L::Vector{Matrix{Float64}}`: length-`K` vector where `L[k]` (`N × p_k`) stores
  covariates measured immediately before treatment `A[:, k]`.
- `Y::Vector{Float64}` (`N`): terminal outcome measured after `A[:, K]`.
- `censored::Union{Nothing, Matrix{Float64}}` (`N × K`): optional monotone censoring
  indicators (`1` = censored by stage `k`, `0` = uncensored).
"""
struct LongitudinalData
    A::Matrix{Float64}
    L::Vector{Matrix{Float64}}
    Y::Vector{Float64}
    censored::Union{Nothing, Matrix{Float64}}
    n::Int
    stages::Int

    function LongitudinalData(
            A::AbstractMatrix{<:Real},
            L::AbstractVector{<:AbstractMatrix{<:Real}},
            Y::AbstractVector;
            censored::Union{Nothing, AbstractMatrix{<:Real}} = nothing
        )
        Am = _to_float_matrix(A, "A")
        N, K = size(Am)
        K >= 1 || throw(ArgumentError("need at least 1 treatment stage"))
        for k in 1:K, i in 1:N
            (Am[i, k] == 0.0 || Am[i, k] == 1.0) ||
                throw(ArgumentError("A must be binary (0/1), got $(Am[i, k]) at ($i, $k)"))
        end
        length(L) == K ||
            throw(DimensionMismatch("length(L) ($(length(L))) must match number of stages $K"))
        Lm = Matrix{Float64}[_to_float_matrix(Lk, "L[$k]") for (k, Lk) in enumerate(L)]
        for (k, Lk) in enumerate(Lm)
            size(Lk, 1) == N ||
                throw(DimensionMismatch("L[$k] has $(size(Lk, 1)) rows, expected $N"))
        end
        Cm = if censored === nothing
            nothing
        else
            cm_raw = _to_float_matrix(censored, "censored")
            size(cm_raw) == (N, K) ||
                throw(DimensionMismatch("censored must have size ($N, $K)"))
            for k in 1:K, i in 1:N
                (cm_raw[i, k] == 0.0 || cm_raw[i, k] == 1.0) ||
                    throw(ArgumentError("censored must be binary (0/1)"))
            end
            cm_raw
        end
        length(Y) == N || throw(DimensionMismatch("length(Y) ($(length(Y))) != $N"))
        cens_final = Cm === nothing ? nothing : vec(Cm[:, K])
        Yv = _sanitize_outcome_with_censoring(Y, cens_final)
        return new(Am, Lm, Yv, Cm, N, K)
    end
end

function Base.show(io::IO, d::LongitudinalData)
    print(io, "LongitudinalData(n=", d.n, ", stages=", d.stages, ")")
    return nothing
end

# Resolve a static (:always_treat, :never_treat, Vector) or dynamic callable regime
# g(k, l_hist, a_hist) -> 0.0 or 1.0.
function _eval_regime(
        regime,
        k::Int,
        l_hist::Vector{Vector{Float64}},
        a_hist::Vector{Float64}
    )::Float64
    if regime === :always_treat
        return 1.0
    elseif regime === :never_treat
        return 0.0
    elseif regime isa AbstractVector{<:Real}
        return Float64(regime[k])
    elseif regime isa Function
        val = Float64(regime(k, l_hist, a_hist))
        (val == 0.0 || val == 1.0) ||
            throw(EstimationError("dynamic regime must return 0 or 1, got $val at stage $k"))
        return val
    else
        throw(
            ArgumentError(
                "regime must be :always_treat, :never_treat, a binary vector, or a function (k, l_hist, a_hist) -> 0/1"
            )
        )
    end
end

function _history_matrix(data::LongitudinalData, k::Int; include_ak::Bool = false)::Matrix{Float64}
    # Columns: [1, L_1, ..., L_k, A_1, ..., A_{k-1} (, A_k)]
    N = data.n
    cols = Matrix{Float64}[ones(Float64, N, 1)]
    for j in 1:k
        size(data.L[j], 2) > 0 && push!(cols, data.L[j])
    end
    if k > 1
        push!(cols, data.A[:, 1:(k - 1)])
    end
    if include_ak
        push!(cols, reshape(data.A[:, k], N, 1))
    end
    return reduce(hcat, cols)
end

function _action_history_matrix(data::LongitudinalData, k::Int)::Matrix{Float64}
    N = data.n
    k == 1 && return ones(Float64, N, 1)
    return hcat(ones(Float64, N), data.A[:, 1:(k - 1)])
end

# ------------------------------------------------------------------------------
# 1. Longitudinal IPW MSM (Product Stabilised Treatment & Censoring Weights)
# ------------------------------------------------------------------------------

"""
    LongitudinalIPWResult

Immutable result returned by [`fit_longitudinal_ipw`](@ref) for a sequential marginal
structural model under treatment–confounder feedback (Hernán & Robins 2026, Ch. 19–20).
"""
struct LongitudinalIPWResult
    msm_type::Symbol
    stabilized::Bool
    coef_names::Vector{Symbol}
    coefficients::Vector{Float64}
    se::Vector{Float64}
    ci_lower::Vector{Float64}
    ci_upper::Vector{Float64}
    vcov::Matrix{Float64}
    always_treat_mean::Float64
    never_treat_mean::Float64
    ate_always_vs_never::Float64
    ate_se::Float64
    ate_ci::Tuple{Float64, Float64}
    weights::Vector{Float64}
    diagnostics::WeightDiagnostics
    n::Int
    stages::Int
end

function Base.show(io::IO, r::LongitudinalIPWResult)
    print(
        io, "LongitudinalIPWResult(msm=:", r.msm_type, ", stages=", r.stages,
        ", always_vs_never=", round(r.ate_always_vs_never; digits = 4),
        " (SE=", round(r.ate_se; digits = 4), "))"
    )
    return nothing
end

"""
    fit_longitudinal_ipw(data::LongitudinalData; stabilized = true,
                         msm_type = :cumulative, truncate = nothing,
                         alpha = 0.05) -> LongitudinalIPWResult

Estimate a longitudinal Marginal Structural Model using product inverse-probability weights
``SW_i = \\prod_{k=1}^K SW_{i,k}^A SW_{i,k}^C`` (Hernán & Robins 2026, Ch. 19–20).

- `msm_type = :cumulative` (default): ``E[Y^{\\bar{a}}] = \\beta_0 + \\beta_1 \\sum_k a_k``.
- `msm_type = :additive`: ``E[Y^{\\bar{a}}] = \\beta_0 + \\sum_{k=1}^K \\beta_k a_k``.
"""
function fit_longitudinal_ipw(
        data::LongitudinalData;
        stabilized::Bool = true,
        msm_type::Symbol = :cumulative,
        truncate::Union{Nothing, Tuple{Real, Real}} = nothing,
        alpha::Float64 = _DEFAULT_ALPHA
    )::LongitudinalIPWResult
    msm_type in (:cumulative, :additive) ||
        throw(ArgumentError("msm_type must be :cumulative or :additive, got :$msm_type"))
    N, K = data.n, data.stages
    w = ones(Float64, N)

    for k in 1:K
        alive = if data.censored === nothing || k == 1
            collect(1:N)
        else
            Int[i for i in 1:N if data.censored[i, k - 1] == 0.0]
        end
        ak = data.A[:, k]
        X_den = _history_matrix(data, k; include_ak = false)
        den_fit = _fit_logistic_irls(X_den[alive, :], ak[alive])
        pd = _predict_logistic(den_fit, X_den)

        pn = if stabilized
            X_num = _action_history_matrix(data, k)
            num_fit = _fit_logistic_irls(X_num[alive, :], ak[alive])
            _predict_logistic(num_fit, X_num)
        else
            ones(Float64, N)
        end

        @inbounds for i in alive
            pdi = clamp(pd[i], 1.0e-8, 1.0 - 1.0e-8)
            if stabilized
                pni = clamp(pn[i], 1.0e-8, 1.0 - 1.0e-8)
                w[i] *= ak[i] == 1.0 ? (pni / pdi) : ((1.0 - pni) / (1.0 - pdi))
            else
                w[i] *= ak[i] == 1.0 ? inv(pdi) : inv(1.0 - pdi)
            end
        end

        # Optional stage-k IPCW
        if data.censored !== nothing
            ck = data.censored[:, k]
            uncens_k = 1.0 .- ck
            Xc_den = _history_matrix(data, k; include_ak = true)
            cd_fit = _fit_logistic_irls(Xc_den[alive, :], uncens_k[alive])
            pc_den = _predict_logistic(cd_fit, Xc_den)
            pc_num = if stabilized
                Xc_num = hcat(ones(Float64, N), data.A[:, 1:k])
                cn_fit = _fit_logistic_irls(Xc_num[alive, :], uncens_k[alive])
                _predict_logistic(cn_fit, Xc_num)
            else
                ones(Float64, N)
            end
            @inbounds for i in 1:N
                if ck[i] == 1.0
                    w[i] = 0.0
                elseif i in alive
                    w[i] *= pc_num[i] / max(pc_den[i], 1.0e-8)
                end
            end
        end
    end

    w, ntrunc = _truncate_weights(w, truncate)
    diag = _weight_diagnostics(w, ntrunc)

    if msm_type === :cumulative
        cum_a = vec(sum(data.A; dims = 2))
        Xmsm = hcat(ones(Float64, N), cum_a)
        cnames = Symbol[:intercept, :cumulative_treatment]
        c_vec = Float64[0.0, Float64(K)]
    else
        Xmsm = hcat(ones(Float64, N), data.A)
        cnames = vcat(Symbol[:intercept], Symbol[Symbol("A", k) for k in 1:K])
        c_vec = vcat(Float64[0.0], ones(Float64, K))
    end

    fit = _fit_wls(Xmsm, data.Y, w)
    V = _sandwich_vcov(Xmsm, fit.residuals, fit.weights, fit.bread, fit.leverage; vcov_type = :gee)
    se = Float64[sqrt(max(V[j, j], 0.0)) for j in eachindex(fit.beta)]
    zc = _z_crit(alpha)
    ci_lo = fit.beta .- zc .* se
    ci_hi = fit.beta .+ zc .* se

    never_m = fit.beta[1]
    ate = dot(c_vec, fit.beta)
    always_m = never_m + ate
    ate_se = sqrt(max(dot(c_vec, V * c_vec), 0.0))
    return LongitudinalIPWResult(
        msm_type, stabilized, cnames, fit.beta, se, ci_lo, ci_hi, V,
        always_m, never_m, ate, ate_se, (ate - zc * ate_se, ate + zc * ate_se),
        w, diag, N, K
    )
end

# ------------------------------------------------------------------------------
# 2. Longitudinal Monte Carlo Parametric g-Formula (What If Ch. 21.1)
# ------------------------------------------------------------------------------

"""
    LongitudinalGFormulaResult

Immutable result returned by [`fit_longitudinal_gformula`](@ref) or [`fit_ice_gformula`](@ref)
comparing two static or dynamic treatment regimes (`regime_treated` vs `regime_control`).
"""
struct LongitudinalGFormulaResult
    method::Symbol
    e_treated::Float64
    e_control::Float64
    contrast::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    p_value::Float64
    eif_contrast::Union{Nothing, Vector{Float64}}
    n::Int
    stages::Int
end

function Base.show(io::IO, r::LongitudinalGFormulaResult)
    print(
        io, "LongitudinalGFormulaResult(method=:", r.method,
        ", E[g1]=", round(r.e_treated; digits = 4),
        ", E[g0]=", round(r.e_control; digits = 4),
        ", contrast=", round(r.contrast; digits = 4),
        ", se=", isnan(r.se) ? "NaN" : string(round(r.se; digits = 4)), ")"
    )
    return nothing
end

struct _CovariateStageModel
    is_binary::Vector{Bool}
    betas::Vector{Vector{Float64}}
    sigmas::Vector{Float64}
end

function _fit_mc_gformula_models(data::LongitudinalData, outcome_family::Symbol)
    N, K = data.n, data.stages
    cov_models = _CovariateStageModel[]
    for k in 2:K
        # Fit each column of L[k] given (L[1..k-1], A[1..k-1])
        X_prev = _history_matrix(data, k - 1; include_ak = true)
        alive = data.censored === nothing ? collect(1:N) :
            Int[i for i in 1:N if data.censored[i, k - 1] == 0.0]
        Lk = data.L[k]
        pk = size(Lk, 2)
        is_bin = Vector{Bool}(undef, pk)
        betas = Vector{Vector{Float64}}(undef, pk)
        sigmas = Vector{Float64}(undef, pk)
        for j in 1:pk
            col = Lk[alive, j]
            bin = all(v -> v == 0.0 || v == 1.0, col)
            is_bin[j] = bin
            if bin
                f = _fit_logistic_irls(X_prev[alive, :], col)
                betas[j] = f.beta
                sigmas[j] = 0.0
            else
                f = _fit_wls(X_prev[alive, :], col)
                betas[j] = f.beta
                sigmas[j] = f.sigma
            end
        end
        push!(cov_models, _CovariateStageModel(is_bin, betas, sigmas))
    end

    # Outcome model Y ~ 1 + L_1..L_K + A_1..A_K
    X_y = _history_matrix(data, K; include_ak = true)
    alive_y = data.censored === nothing ? collect(1:N) :
        Int[i for i in 1:N if data.censored[i, K] == 0.0]
    y_beta = if outcome_family === :binomial
        _fit_logistic_irls(X_y[alive_y, :], data.Y[alive_y]).beta
    else
        _fit_wls(X_y[alive_y, :], data.Y[alive_y]).beta
    end
    return cov_models, y_beta
end

const _MAX_BINARY_ENUM_BITS = 6

@inline function _is_static_regime(regime)::Bool
    return regime === :always_treat || regime === :never_treat || regime isa AbstractVector{<:Real}
end

function _validate_regime(regime, K::Int)::Nothing
    if regime === :always_treat || regime === :never_treat || regime isa Function
        return nothing
    elseif regime isa AbstractVector{<:Real}
        length(regime) >= K ||
            throw(DimensionMismatch("static regime vector length $(length(regime)) < stages $K"))
        return nothing
    else
        throw(
            ArgumentError(
                "regime must be :always_treat, :never_treat, a binary vector, or a function (k, l_hist, a_hist) -> 0/1"
            )
        )
    end
end

@inline function _static_action_at(regime::Symbol, ::Int)::Float64
    return regime === :always_treat ? 1.0 : 0.0
end
@inline function _static_action_at(regime::AbstractVector{<:Real}, k::Int)::Float64
    return Float64(regime[k])
end
@inline function _static_action_at(regime, ::Int)::Float64
    throw(ArgumentError("expected static regime"))
end

function _static_regime_actions(regime, K::Int)::Vector{Float64}
    if regime === :always_treat
        return ones(Float64, K)
    elseif regime === :never_treat
        return zeros(Float64, K)
    elseif regime isa AbstractVector{<:Real}
        length(regime) >= K ||
            throw(DimensionMismatch("static regime vector length $(length(regime)) < stages $K"))
        return Float64[Float64(regime[k]) for k in 1:K]
    else
        throw(ArgumentError("expected static regime"))
    end
end

function _fork_crn_rngs(rng::AbstractRNG)::Tuple{Xoshiro, Xoshiro}
    seed = rand(rng, UInt64)
    return Xoshiro(seed), Xoshiro(seed)
end

struct _OutcomeLeafEvaluator
    y_beta::Vector{Float64}
    is_binomial::Bool
end

@inline function _eval_leaf(ev::_OutcomeLeafEvaluator, x::Vector{Float64})::Float64
    lp = dot(x, ev.y_beta)
    return ev.is_binomial ? _sigmoid(lp) : lp
end

struct _LinearCollapsedLeafEvaluator
    w_direct::Vector{Float64}
    w_lk::Vector{Float64}
    cm::_CovariateStageModel
end

@inline function _eval_leaf(ev::_LinearCollapsedLeafEvaluator, x::Vector{Float64})::Float64
    val = dot(ev.w_direct, x)
    cm = ev.cm
    w_lk = ev.w_lk
    @inbounds for j in eachindex(w_lk)
        wj = w_lk[j]
        wj == 0.0 && continue
        lp = dot(x, cm.betas[j])
        e_lkj = cm.is_binary[j] ? _sigmoid(lp) : lp
        val += wj * e_lkj
    end
    return val
end

@inline function _fill_history_vec!(
        x::Vector{Float64},
        l_buf::Vector{Vector{Float64}},
        a_hist::Vector{Float64},
        k::Int
    )::Vector{Float64}
    @inbounds begin
        x[1] = 1.0
        pos = 2
        for s in 1:k
            ls = l_buf[s]
            for j in eachindex(ls)
                x[pos] = ls[j]
                pos += 1
            end
        end
        for s in 1:k
            x[pos] = a_hist[s]
            pos += 1
        end
    end
    return x
end

function _cum_cov_dims(data::LongitudinalData)::Vector{Int}
    K = data.stages
    P = Vector{Int}(undef, K)
    acc = 0
    @inbounds for k in 1:K
        acc += size(data.L[k], 2)
        P[k] = acc
    end
    return P
end

# Exact backward linear-tower collapse for Gaussian outcomes under a static regime.
# Folds every contiguous trailing linear-Gaussian stage k into the affine weight vector w
# on [1, L_1..L_{k-1}, A_1..A_{k-1}]. Stops at the first stage k* that has a binary
# covariate (whose conditional expectation sigmoid(eta) is nonlinear in L_{1:k*-1}),
# collapsing stage k* analytically into a _LinearCollapsedLeafEvaluator without ever
# pushing E[L_s] through a nonlinear sigmoid.
function _fold_linear_suffix(
        cov_models::Vector{_CovariateStageModel},
        y_beta::Vector{Float64},
        a_static::Vector{Float64},
        P::Vector{Int}
    )::Tuple{Int, Union{_OutcomeLeafEvaluator, _LinearCollapsedLeafEvaluator}}
    K = length(a_static)
    w = copy(y_beta)
    k = K
    while k >= 2
        cm = cov_models[k - 1]
        P_prev = P[k - 1]
        P_cur = P[k]
        p_k = P_cur - P_prev
        n_prev = 1 + P_prev + (k - 1)

        w_direct = zeros(Float64, n_prev)
        @inbounds for idx in 1:(1 + P_prev)
            w_direct[idx] = w[idx]
        end
        @inbounds w_direct[1] += w[1 + P_cur + k] * a_static[k]
        @inbounds for s in 1:(k - 1)
            w_direct[1 + P_prev + s] = w[1 + P_cur + s]
        end
        w_lk = Float64[w[1 + P_prev + j] for j in 1:p_k]

        if any(cm.is_binary)
            return k - 1, _LinearCollapsedLeafEvaluator(w_direct, w_lk, cm)
        end

        @inbounds for j in 1:p_k
            wj = w_lk[j]
            bj = cm.betas[j]
            for idx in 1:n_prev
                w_direct[idx] += wj * bj[idx]
            end
        end
        w = w_direct
        k -= 1
    end
    return 1, _OutcomeLeafEvaluator(w, false)
end

function _find_binary_enum_start(
        cov_models::Vector{_CovariateStageModel},
        k_term::Int
    )::Int
    enum_start = k_term + 1
    total_bits = 0
    for k in k_term:-1:2
        cm = cov_models[k - 1]
        if all(cm.is_binary) && (total_bits + length(cm.is_binary) <= _MAX_BINARY_ENUM_BITS)
            total_bits += length(cm.is_binary)
            enum_start = k
        else
            break
        end
    end
    return enum_start
end

function _enumerate_binary_suffix(
        k::Int,
        k_term::Int,
        weight::Float64,
        cov_models::Vector{_CovariateStageModel},
        regime::R,
        leaf_ev::E,
        l_buf::Vector{Vector{Float64}},
        l_prefixes::Vector{Vector{Vector{Float64}}},
        a_hist::Vector{Float64},
        x_bufs::Vector{Vector{Float64}},
        probs_bufs::Vector{Vector{Float64}}
    )::Float64 where {R, E}
    cm = cov_models[k - 1]
    lk = l_buf[k]
    pk = length(lk)
    probs = probs_bufs[k]

    x_prev = _fill_history_vec!(x_bufs[k - 1], l_buf, a_hist, k - 1)
    @inbounds for j in 1:pk
        probs[j] = _sigmoid(dot(x_prev, cm.betas[j]))
    end

    n_states = 1 << pk
    acc = 0.0
    @inbounds for mask in 0:(n_states - 1)
        w_mask = 1.0
        for j in 1:pk
            bit_one = ((mask >> (j - 1)) & 1) == 1
            lk[j] = bit_one ? 1.0 : 0.0
            w_mask *= bit_one ? probs[j] : (1.0 - probs[j])
        end
        w_mask == 0.0 && continue
        ak = _eval_regime(regime, k, l_prefixes[k], a_hist)
        push!(a_hist, ak)
        w_next = weight * w_mask
        if k < k_term
            acc += _enumerate_binary_suffix(
                k + 1, k_term, w_next, cov_models, regime, leaf_ev,
                l_buf, l_prefixes, a_hist, x_bufs, probs_bufs
            )
        else
            x_term = _fill_history_vec!(x_bufs[k_term], l_buf, a_hist, k_term)
            acc += w_next * _eval_leaf(leaf_ev, x_term)
        end
        pop!(a_hist)
    end
    return acc
end

function _run_rb_plan(
        data::LongitudinalData,
        cov_models::Vector{_CovariateStageModel},
        regime::R,
        k_term::Int,
        leaf_ev::E,
        n_mc::Int,
        rng::AbstractRNG
    )::Float64 where {R, E}
    N = data.n
    K = data.stages
    L1 = data.L[1]

    # Zero-allocation O(N) column-major fast path when linear-Gaussian static regime
    # collapses completely to the baseline stage (k_term == 1).
    if k_term == 1 && leaf_ev isa _OutcomeLeafEvaluator && !leaf_ev.is_binomial && _is_static_regime(regime)
        w = leaf_ev.y_beta
        p1 = size(L1, 2)
        a1 = _static_action_at(regime, 1)
        val = @inbounds w[1] + w[2 + p1] * a1
        @inbounds for j in 1:p1
            s = 0.0
            @simd for i0 in 1:N
                s += L1[i0, j]
            end
            val += w[1 + j] * (s / N)
        end
        return val
    end

    l_buf = Vector{Vector{Float64}}(undef, K)
    probs_bufs = Vector{Vector{Float64}}(undef, K)
    x_bufs = Vector{Vector{Float64}}(undef, K)
    cum_p = 0
    for k in 1:K
        pk = size(data.L[k], 2)
        cum_p += pk
        l_buf[k] = Vector{Float64}(undef, pk)
        probs_bufs[k] = Vector{Float64}(undef, pk)
        x_bufs[k] = Vector{Float64}(undef, 1 + cum_p + k)
    end
    l_prefixes = Vector{Vector{Float64}}[l_buf[1:k] for k in 1:K]
    a_hist = Float64[]
    sizehint!(a_hist, K)

    # Case 1: Fully collapsed to baseline stage (k_term == 1) — deterministic O(N) pass
    if k_term == 1
        acc = 0.0
        l1 = l_buf[1]
        x1 = x_bufs[1]
        for i0 in 1:N
            @inbounds for j in eachindex(l1)
                l1[j] = L1[i0, j]
            end
            empty!(a_hist)
            a1 = _eval_regime(regime, 1, l_prefixes[1], a_hist)
            push!(a_hist, a1)
            _fill_history_vec!(x1, l_buf, a_hist, 1)
            acc += _eval_leaf(leaf_ev, x1)
        end
        return acc / N
    end

    enum_start = _find_binary_enum_start(cov_models, k_term)

    # Case 2: All remaining stages 2:k_term are small all-binary — exact full-tree enumeration
    if enum_start == 2
        acc = 0.0
        l1 = l_buf[1]
        for i0 in 1:N
            @inbounds for j in eachindex(l1)
                l1[j] = L1[i0, j]
            end
            empty!(a_hist)
            a1 = _eval_regime(regime, 1, l_prefixes[1], a_hist)
            push!(a_hist, a1)
            acc += _enumerate_binary_suffix(
                2, k_term, 1.0, cov_models, regime, leaf_ev,
                l_buf, l_prefixes, a_hist, x_bufs, probs_bufs
            )
        end
        return acc / N
    end

    # Case 3: Exact empirical baseline stratification with m = max(1, cld(n_mc, N)) reps
    # over stochastic stages 2:(enum_start - 1), plus exact binary suffix & leaf collapse.
    m = max(1, cld(n_mc, N))
    k_sim_end = enum_start - 1
    acc = 0.0
    l1 = l_buf[1]
    for i0 in 1:N
        @inbounds for j in eachindex(l1)
            l1[j] = L1[i0, j]
        end
        empty!(a_hist)
        a1 = _eval_regime(regime, 1, l_prefixes[1], a_hist)
        for _ in 1:m
            resize!(a_hist, 1)
            @inbounds a_hist[1] = a1
            for k in 2:k_sim_end
                x_prev = _fill_history_vec!(x_bufs[k - 1], l_buf, a_hist, k - 1)
                cm = cov_models[k - 1]
                lk = l_buf[k]
                @inbounds for j in eachindex(lk)
                    lp = dot(x_prev, cm.betas[j])
                    if cm.is_binary[j]
                        lk[j] = rand(rng) < _sigmoid(lp) ? 1.0 : 0.0
                    else
                        lk[j] = lp + cm.sigmas[j] * randn(rng)
                    end
                end
                ak = _eval_regime(regime, k, l_prefixes[k], a_hist)
                push!(a_hist, ak)
            end
            if enum_start <= k_term
                acc += _enumerate_binary_suffix(
                    enum_start, k_term, 1.0, cov_models, regime, leaf_ev,
                    l_buf, l_prefixes, a_hist, x_bufs, probs_bufs
                )
            else
                x_term = _fill_history_vec!(x_bufs[k_term], l_buf, a_hist, k_term)
                acc += _eval_leaf(leaf_ev, x_term)
            end
        end
    end
    return acc / (N * m)
end

function _simulate_regime_mc_naive(
        data::LongitudinalData,
        cov_models::Vector{_CovariateStageModel},
        y_beta::Vector{Float64},
        outcome_family::Symbol,
        regime::R,
        n_mc::Int,
        rng::AbstractRNG
    )::Float64 where {R}
    N, K = data.n, data.stages
    acc = 0.0
    for _ in 1:n_mc
        i0 = rand(rng, 1:N)
        l_hist = Vector{Vector{Float64}}(undef, K)
        a_hist = Float64[]
        l_hist[1] = collect(Float64, data.L[1][i0, :])
        a1 = _eval_regime(regime, 1, l_hist[1:1], a_hist)
        push!(a_hist, a1)

        for k in 2:K
            # Build predictor [1, L_1..L_{k-1}, A_1..A_{k-1}] matching _history_matrix(data, k-1; include_ak=true)
            x_vec = Float64[1.0]
            for j in 1:(k - 1)
                append!(x_vec, l_hist[j])
            end
            append!(x_vec, a_hist)
            cm = cov_models[k - 1]
            pk = length(cm.is_binary)
            lk = Vector{Float64}(undef, pk)
            for j in 1:pk
                lp = dot(x_vec, cm.betas[j])
                if cm.is_binary[j]
                    lk[j] = rand(rng) < _sigmoid(lp) ? 1.0 : 0.0
                else
                    lk[j] = lp + cm.sigmas[j] * randn(rng)
                end
            end
            l_hist[k] = lk
            ak = _eval_regime(regime, k, l_hist[1:k], a_hist)
            push!(a_hist, ak)
        end

        x_y = Float64[1.0]
        for j in 1:K
            append!(x_y, l_hist[j])
        end
        append!(x_y, a_hist)
        lp_y = dot(x_y, y_beta)
        acc += outcome_family === :binomial ? _sigmoid(lp_y) : lp_y
    end
    return acc / n_mc
end

function _simulate_regime_mc(
        data::LongitudinalData,
        cov_models::Vector{_CovariateStageModel},
        y_beta::Vector{Float64},
        outcome_family::Symbol,
        regime::R,
        n_mc::Int,
        rng::AbstractRNG;
        method::Symbol = :rao_blackwell
    )::Float64 where {R}
    K = data.stages
    _validate_regime(regime, K)
    if method === :naive_mc
        return _simulate_regime_mc_naive(
            data, cov_models, y_beta, outcome_family, regime, n_mc, rng
        )
    elseif method !== :rao_blackwell
        throw(ArgumentError("method must be :rao_blackwell or :naive_mc, got :$method"))
    end

    if outcome_family === :gaussian && _is_static_regime(regime) && K >= 2
        a_static = _static_regime_actions(regime, K)
        P = _cum_cov_dims(data)
        k_term, leaf_ev = _fold_linear_suffix(cov_models, y_beta, a_static, P)
        if leaf_ev isa _OutcomeLeafEvaluator
            return _run_rb_plan(data, cov_models, regime, k_term, leaf_ev, n_mc, rng)
        else
            return _run_rb_plan(data, cov_models, regime, k_term, leaf_ev, n_mc, rng)
        end
    end

    leaf_ev = _OutcomeLeafEvaluator(y_beta, outcome_family === :binomial)
    return _run_rb_plan(data, cov_models, regime, K, leaf_ev, n_mc, rng)
end

"""
    fit_longitudinal_gformula(data::LongitudinalData; regime_treated = :always_treat,
                              regime_control = :never_treat, n_mc = 2000,
                              outcome_family = :gaussian, n_boot = 0,
                              alpha = 0.05, rng = Xoshiro(42),
                              method = :rao_blackwell) -> LongitudinalGFormulaResult

Estimate counterfactual means ``E[Y^{g_1}]``, ``E[Y^{g_0}]``, and their contrast under
static or dynamic treatment regimes via the sequential parametric g-formula
(Hernán & Robins 2026, Ch. 21.1).

A dynamic regime is any Julia function `g(k, l_hist, a_hist) -> 0 or 1` mapping stage
`k`, covariate history `l_hist::Vector{Vector{Float64}}`, and prior treatment history
`a_hist::Vector{Float64}` to a binary action.

- `method = :rao_blackwell` (default): combines exact empirical baseline stratification
  over all `1:N` subjects, exact analytical stage-``K`` / linear-tower marginalisation for
  linear-Gaussian static regimes, exact binary tree enumeration for small all-binary
  suffixes (``\\le 6`` bits) without Jensen bias, and Common Random Numbers (CRN) across
  `regime_treated` and `regime_control` (including inside every bootstrap replicate).
- `method = :naive_mc`: unstratified Monte Carlo simulation resampling baseline rows with
  replacement and independent RNG streams.
"""
function fit_longitudinal_gformula(
        data::LongitudinalData;
        regime_treated = :always_treat,
        regime_control = :never_treat,
        n_mc::Int = 2000,
        outcome_family::Symbol = :gaussian,
        n_boot::Int = 0,
        alpha::Float64 = _DEFAULT_ALPHA,
        rng::AbstractRNG = Xoshiro(42),
        method::Symbol = :rao_blackwell
    )::LongitudinalGFormulaResult
    outcome_family in (:gaussian, :binomial) ||
        throw(ArgumentError("outcome_family must be :gaussian or :binomial"))
    method in (:rao_blackwell, :naive_mc) ||
        throw(ArgumentError("method must be :rao_blackwell or :naive_mc, got :$method"))
    n_mc >= 10 || throw(ArgumentError("n_mc must be >= 10"))
    _validate_regime(regime_treated, data.stages)
    _validate_regime(regime_control, data.stages)
    cov_models, y_beta = _fit_mc_gformula_models(data, outcome_family)
    if method === :rao_blackwell
        rng1, rng0 = _fork_crn_rngs(rng)
        e1 = _simulate_regime_mc(
            data, cov_models, y_beta, outcome_family, regime_treated, n_mc, rng1;
            method = :rao_blackwell
        )
        e0 = _simulate_regime_mc(
            data, cov_models, y_beta, outcome_family, regime_control, n_mc, rng0;
            method = :rao_blackwell
        )
    else
        e1 = _simulate_regime_mc(
            data, cov_models, y_beta, outcome_family, regime_treated, n_mc, rng;
            method = :naive_mc
        )
        e0 = _simulate_regime_mc(
            data, cov_models, y_beta, outcome_family, regime_control, n_mc, rng;
            method = :naive_mc
        )
    end
    contrast = e1 - e0

    se = NaN
    if n_boot >= 2
        boots = Vector{Float64}(undef, n_boot)
        N, K = data.n, data.stages
        idx = Vector{Int}(undef, N)
        for b in 1:n_boot
            @inbounds for i in 1:N
                idx[i] = rand(rng, 1:N)
            end
            Lb = Matrix{Float64}[data.L[k][idx, :] for k in 1:K]
            Cb = data.censored === nothing ? nothing : data.censored[idx, :]
            db = LongitudinalData(data.A[idx, :], Lb, data.Y[idx]; censored = Cb)
            cm_b, yb_b = _fit_mc_gformula_models(db, outcome_family)
            if method === :rao_blackwell
                brng1, brng0 = _fork_crn_rngs(rng)
                be1 = _simulate_regime_mc(
                    db, cm_b, yb_b, outcome_family, regime_treated, n_mc, brng1;
                    method = :rao_blackwell
                )
                be0 = _simulate_regime_mc(
                    db, cm_b, yb_b, outcome_family, regime_control, n_mc, brng0;
                    method = :rao_blackwell
                )
            else
                be1 = _simulate_regime_mc(
                    db, cm_b, yb_b, outcome_family, regime_treated, n_mc, rng;
                    method = :naive_mc
                )
                be0 = _simulate_regime_mc(
                    db, cm_b, yb_b, outcome_family, regime_control, n_mc, rng;
                    method = :naive_mc
                )
            end
            boots[b] = be1 - be0
        end
        se = std(boots)
    end
    zc = _z_crit(alpha)
    pval = _two_sided_normal_p(contrast / max(se, 1.0e-300))
    return LongitudinalGFormulaResult(
        :mc_gformula, e1, e0, contrast, se,
        contrast - zc * se, contrast + zc * se, pval, nothing, data.n, data.stages
    )
end

# ------------------------------------------------------------------------------
# 3. Iterated Conditional Expectations (ICE) / Bang-Robins DR Longitudinal g-Formula
#    (What If Ch. 21.3)
# ------------------------------------------------------------------------------

function _ice_evaluate_regime(
        data::LongitudinalData,
        regime,
        doubly_robust::Bool,
        trim::Float64
    )::Tuple{Float64, Vector{Float64}}
    N, K = data.n, data.stages

    # Precompute propensity scores e_k = P(A_k = 1 | A_{1:k-1}, L_{1:k})
    # and regime-prescribed actions g_k(L_{1:k}, A_{1:k-1}) and cumulative weights H_k
    g_act = Matrix{Float64}(undef, N, K)
    H_mat = zeros(Float64, N, K)
    fol_mat = falses(N, K)

    # Precompute l_hist per unit once
    for i in 1:N
        lh = Vector{Vector{Float64}}(undef, K)
        ah = Float64[]
        for k in 1:K
            lh[k] = collect(Float64, data.L[k][i, :])
            g_act[i, k] = _eval_regime(regime, k, lh[1:k], ah)
            push!(ah, data.A[i, k])
        end
    end

    cum_h = ones(Float64, N)
    for k in 1:K
        alive = (data.censored === nothing || k == 1) ? collect(1:N) :
            Int[i for i in 1:N if data.censored[i, k - 1] == 0.0]
        X_ps = _history_matrix(data, k; include_ak = false)
        ps_fit = _fit_logistic_irls(X_ps[alive, :], data.A[alive, k])
        ek = clamp.(_predict_logistic(ps_fit, X_ps), trim, 1.0 - trim)

        # Optional censoring probability at stage k
        pc = ones(Float64, N)
        if data.censored !== nothing
            uncens_k = 1.0 .- data.censored[:, k]
            Xc = _history_matrix(data, k; include_ak = true)
            cf = _fit_logistic_irls(Xc[alive, :], uncens_k[alive])
            pc = clamp.(_predict_logistic(cf, Xc), trim, 1.0)
        end

        @inbounds for i in 1:N
            unc = data.censored === nothing ? true : (data.censored[i, k] == 0.0)
            prev_fol = k == 1 ? true : fol_mat[i, k - 1]
            match_k = prev_fol && unc && (data.A[i, k] == g_act[i, k])
            fol_mat[i, k] = match_k
            if match_k
                p_match = g_act[i, k] == 1.0 ? ek[i] : (1.0 - ek[i])
                cum_h[i] *= inv(p_match * pc[i])
                H_mat[i, k] = cum_h[i]
            else
                cum_h[i] = 0.0
                H_mat[i, k] = 0.0
            end
        end
    end

    # Backward iterated conditional expectations Q_{K+1} = Y -> Q_K -> ... -> Q_1
    Q_all = Matrix{Float64}(undef, N, K + 1)
    Q_all[:, K + 1] .= data.Y

    for k in K:-1:1
        Q_next = Q_all[:, k + 1]
        # Fit Q_k(L_{1:k}, A_{1:k-1}) on subjects following regime through stage k
        fol_idx = Int[i for i in 1:N if fol_mat[i, k]]
        X_k = _history_matrix(data, k; include_ak = false)
        p_k = size(X_k, 2)

        if length(fol_idx) >= p_k + 1
            # Restrict fit to regime-consistent units at stage k
            # (with Bang-Robins clever covariate weight H_{i,k} when doubly_robust = true!)
            w_fit = doubly_robust ? Float64[H_mat[i, k] for i in fol_idx] :
                ones(Float64, length(fol_idx))
            fit_k = _fit_wls(X_k[fol_idx, :], Q_next[fol_idx], w_fit)
            Q_k = X_k * fit_k.beta
        else
            # Fallback to pooled model with A_k included when few exact-match units remain
            alive = data.censored === nothing ? collect(1:N) :
                Int[i for i in 1:N if data.censored[i, k] == 0.0]
            X_full = _history_matrix(data, k; include_ak = true)
            fit_k = _fit_wls(X_full[alive, :], Q_next[alive])
            X_pred = copy(X_full)
            X_pred[:, end] .= g_act[:, k]
            Q_k = X_pred * fit_k.beta
        end

        # Exact Bang-Robins targeting step guaranteeing E[H_k (Q_{k+1} - Q_k^*)] = 0
        if doubly_robust && !isempty(fol_idx)
            num = 0.0
            den = 0.0
            @inbounds for i in fol_idx
                hi = H_mat[i, k]
                num += hi * (Q_next[i] - Q_k[i])
                den += hi
            end
            if den > 0.0
                Q_k .+= num / den
            end
        end
        Q_all[:, k] .= Q_k
    end

    psi = mean(view(Q_all, :, 1))
    eif = Vector{Float64}(undef, N)
    @inbounds for i in 1:N
        acc = Q_all[i, 1] - psi
        for k in 1:K
            acc += H_mat[i, k] * (Q_all[i, k + 1] - Q_all[i, k])
        end
        eif[i] = acc
    end
    return psi, eif
end

"""
    fit_ice_gformula(data::LongitudinalData; regime_treated = :always_treat,
                     regime_control = :never_treat, doubly_robust = true,
                     trim = 1e-3, alpha = 0.05) -> LongitudinalGFormulaResult

Estimate static or dynamic longitudinal treatment regimes via **Iterated Conditional
Expectations (ICE)** and the **Bang & Robins (2005) doubly robust sequential regression
g-formula** (Hernán & Robins 2026, Ch. 21.3).

Avoids modelling the joint distribution of high-dimensional time-varying covariates `L_k`,
handles arbitrary state-dependent dynamic regimes `g(k, l_hist, a_hist) -> 0/1`, and
returns exact longitudinal efficient influence function standard errors (`eif_contrast`).
"""
function fit_ice_gformula(
        data::LongitudinalData;
        regime_treated = :always_treat,
        regime_control = :never_treat,
        doubly_robust::Bool = true,
        trim::Float64 = 1.0e-3,
        alpha::Float64 = _DEFAULT_ALPHA
    )::LongitudinalGFormulaResult
    (0.0 < trim < 0.5) || throw(ArgumentError("trim must lie in (0, 0.5)"))
    e1, eif1 = _ice_evaluate_regime(data, regime_treated, doubly_robust, trim)
    e0, eif0 = _ice_evaluate_regime(data, regime_control, doubly_robust, trim)
    contrast = e1 - e0
    eif_diff = eif1 .- eif0
    N = data.n
    se = sqrt(sum(x -> x * x, eif_diff) / (N * (N - 1)))
    zc = _z_crit(alpha)
    pval = _two_sided_normal_p(contrast / max(se, 1.0e-300))
    method = doubly_robust ? :ice_dr_gformula : :ice_gformula
    return LongitudinalGFormulaResult(
        method, e1, e0, contrast, se,
        contrast - zc * se, contrast + zc * se, pval, eif_diff, N, data.stages
    )
end

# ------------------------------------------------------------------------------
# 4. Longitudinal Sequential Blip g-Estimation (What If Ch. 21.4)
# ------------------------------------------------------------------------------

"""
    LongitudinalGEstimationResult

Immutable result returned by [`fit_longitudinal_gestimation`](@ref) containing stage-specific
SNMM blip estimates `psi[1:K]`, joint sandwich standard errors, confidence intervals, and
the cumulative `always_treat` vs `never_treat` effect `cumulative_effect = sum(psi)`.
"""
struct LongitudinalGEstimationResult
    psi::Vector{Float64}
    se::Vector{Float64}
    ci_lower::Vector{Float64}
    ci_upper::Vector{Float64}
    vcov::Matrix{Float64}
    cumulative_effect::Float64
    cumulative_se::Float64
    cumulative_ci::Tuple{Float64, Float64}
    n::Int
    stages::Int
end

function Base.show(io::IO, r::LongitudinalGEstimationResult)
    print(
        io, "LongitudinalGEstimationResult(stages=", r.stages,
        ", psi=", round.(r.psi; digits = 4),
        ", sum(psi)=", round(r.cumulative_effect; digits = 4),
        " (SE=", round(r.cumulative_se; digits = 4), "))"
    )
    return nothing
end

"""
    fit_longitudinal_gestimation(data::LongitudinalData; alpha = 0.05) -> LongitudinalGEstimationResult

Estimate stage-specific structural nested mean model blips ``\\psi_1, \\dots, \\psi_K`` by
backward sequential blip-down g-estimation (Robins 1994; Hernán & Robins 2026, Ch. 21.4).

At each stage ``k = K, \\dots, 1``, blips down future treatment effects
``H_{i,k} = Y_i - \\sum_{j=k+1}^K \\hat{\\psi}_j A_{i,j}`` and solves the doubly-robust
locally efficient score equation ``\\sum_i (H_{i,k} - \\psi_k A_{i,k} - \\hat{m}_k(\\bar{L}_k, \\bar{A}_{k-1}))(A_{i,k} - \\hat{e}_k(\\bar{L}_k, \\bar{A}_{k-1})) = 0``,
computing joint stacked sandwich covariance across all ``K`` stages.
"""
function fit_longitudinal_gestimation(
        data::LongitudinalData;
        alpha::Float64 = _DEFAULT_ALPHA
    )::LongitudinalGEstimationResult
    N, K = data.n, data.stages
    data.censored === nothing || any(==(1.0), data.censored) &&
        throw(EstimationError("fit_longitudinal_gestimation requires uncensored complete trajectories"))

    psi = Vector{Float64}(undef, K)
    e_mat = Matrix{Float64}(undef, N, K)
    m_mat = Matrix{Float64}(undef, N, K)

    # Backward blip-down estimation
    for k in K:-1:1
        # H_{i, k} = Y_i - sum_{j = k+1}^K psi_j A_{i, j}
        Hk = copy(data.Y)
        for j in (k + 1):K
            @inbounds for i in 1:N
                Hk[i] -= psi[j] * data.A[i, j]
            end
        end
        Xk = _history_matrix(data, k; include_ak = false)
        ak = data.A[:, k]
        ek = _fit_logistic_irls(Xk, ak).mu
        e_mat[:, k] .= ek

        # Outcome nuisance regression E[Hk | A_{1:k-1}, L_{1:k}, A_k] evaluated at A_k = 0
        # for orthogonal efficiency (Robins locally efficient score)
        X_out = hcat(Xk, ak)
        ofit = _fit_wls(X_out, Hk)
        mk = Xk * ofit.beta[1:(end - 1)]
        m_mat[:, k] .= mk

        num = 0.0
        den = 0.0
        @inbounds for i in 1:N
            d = ak[i] - ek[i]
            num += (Hk[i] - mk[i]) * d
            den += ak[i] * d
        end
        abs(den) > 1.0e-12 ||
            throw(EstimationError("degenerate treatment variation at stage $k in g-estimation"))
        psi[k] = num / den
    end

    # Joint triangular M-estimation sandwich covariance across stages k = 1..K:
    # U_i[k] = (Y_i - sum_{j >= k} psi_j A_{i,j} - m_{i,k}) * (A_{i,k} - e_{i,k})
    # Jacobian J[k, j] = -dU[k]/dpsi[j] = sum_i A_{i,j} * (A_{i,k} - e_{i,k}) for j >= k (upper triangular!)
    U = Matrix{Float64}(undef, N, K)
    J = zeros(Float64, K, K)
    @inbounds for k in 1:K
        for i in 1:N
            hk_res = data.Y[i] - m_mat[i, k]
            for j in k:K
                hk_res -= psi[j] * data.A[i, j]
            end
            dk = data.A[i, k] - e_mat[i, k]
            U[i, k] = hk_res * dk
            for j in k:K
                J[k, j] += data.A[i, j] * dk
            end
        end
    end
    Jinv = inv(J)
    meat = U' * U
    V = Jinv * meat * Jinv'
    V = 0.5 .* (V .+ V')
    se = Float64[sqrt(max(V[k, k], 0.0)) for k in 1:K]
    zc = _z_crit(alpha)
    ci_lo = psi .- zc .* se
    ci_hi = psi .+ zc .* se
    cum_eff = sum(psi)
    ones_k = ones(Float64, K)
    cum_se = sqrt(max(dot(ones_k, V * ones_k), 0.0))
    return LongitudinalGEstimationResult(
        psi, se, ci_lo, ci_hi, V, cum_eff, cum_se,
        (cum_eff - zc * cum_se, cum_eff + zc * cum_se), N, K
    )
end
