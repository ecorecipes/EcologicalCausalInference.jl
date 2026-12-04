# Module 2: Point-Treatment g-Methods, Propensity Matching, Balance Diagnostics,
# and Doubly Robust Estimators (Hernán & Robins 2026, Ch. 11–15 & 18).

# ------------------------------------------------------------------------------
# Weight diagnostics & IPW Marginal Structural Models (What If Ch. 12)
# ------------------------------------------------------------------------------

"""
    WeightDiagnostics

Summary diagnostics for inverse-probability weights (IPW / IPCW), including effective
sample size ``\\mathrm{ESS} = (\\sum w_i)^2 / \\sum w_i^2`` and truncation counts.
"""
struct WeightDiagnostics
    min_weight::Float64
    max_weight::Float64
    mean_weight::Float64
    sd_weight::Float64
    ess::Float64
    n_positive::Int
    n_truncated::Int
end

function _weight_diagnostics(w::Vector{Float64}, n_truncated::Int = 0)::WeightDiagnostics
    pos = Float64[wi for wi in w if wi > 0.0]
    isempty(pos) && throw(EstimationError("no positive weights"))
    sw = sum(pos)
    sw2 = sum(wi -> wi * wi, pos)
    ess = (sw * sw) / sw2
    sdw = length(pos) >= 2 ? std(pos) : 0.0
    return WeightDiagnostics(
        minimum(pos), maximum(pos), mean(pos), sdw, ess, length(pos), n_truncated
    )
end

function Base.show(io::IO, d::WeightDiagnostics)
    print(
        io, "WeightDiagnostics(mean=", round(d.mean_weight; digits = 3),
        ", range=[", round(d.min_weight; digits = 3), ", ", round(d.max_weight; digits = 3),
        "], ess=", round(d.ess; digits = 1), ")"
    )
    return nothing
end

"""
    IPWResult

Immutable result returned by [`fit_ipw_msm`](@ref), containing estimated marginal
structural model (MSM) coefficients, Liang–Zeger GEE / sandwich standard errors and
confidence intervals, optional nonparametric bootstrap SEs, treatment/censoring weights,
and [`WeightDiagnostics`](@ref).

For a binary treatment without effect modifiers, `ate` is `coefficients[2]` (mean
difference for `:gaussian`, log odds ratio for `:binomial`).
"""
struct IPWResult
    treatment_type::Symbol
    outcome_family::Symbol
    stabilized::Bool
    coef_names::Vector{Symbol}
    coefficients::Vector{Float64}
    se::Vector{Float64}
    ci_lower::Vector{Float64}
    ci_upper::Vector{Float64}
    p_values::Vector{Float64}
    vcov::Matrix{Float64}
    ate::Float64
    ate_se::Float64
    ate_ci::Tuple{Float64, Float64}
    boot_se::Union{Nothing, Vector{Float64}}
    weights::Vector{Float64}
    treatment_weights::Vector{Float64}
    censoring_weights::Union{Nothing, Vector{Float64}}
    diagnostics::WeightDiagnostics
    n::Int
end

function Base.show(io::IO, r::IPWResult)
    print(
        io, "IPWResult(type=:", r.treatment_type, ", family=:", r.outcome_family,
        ", stabilized=", r.stabilized,
        ", ate=", round(r.ate; digits = 4),
        " (SE=", round(r.ate_se; digits = 4), "), n=", r.n, ")"
    )
    return nothing
end

function _truncate_weights(
        w::Vector{Float64},
        truncate::Union{Nothing, Tuple{Real, Real}}
    )::Tuple{Vector{Float64}, Int}
    truncate === nothing && return copy(w), 0
    lo_q, hi_q = Float64(truncate[1]), Float64(truncate[2])
    (0.0 <= lo_q < hi_q <= 1.0) ||
        throw(ArgumentError("truncate quantiles must satisfy 0 <= lo < hi <= 1"))
    pos = Float64[wi for wi in w if wi > 0.0]
    isempty(pos) && return copy(w), 0
    lo_val = quantile(pos, lo_q)
    hi_val = quantile(pos, hi_q)
    out = copy(w)
    ntrunc = 0
    @inbounds for i in eachindex(out)
        if out[i] > 0.0
            if out[i] < lo_val
                out[i] = lo_val
                ntrunc += 1
            elseif out[i] > hi_val
                out[i] = hi_val
                ntrunc += 1
            end
        end
    end
    return out, ntrunc
end

function _compute_ipw_weights(
        Av::Vector{Float64},
        Lm::Matrix{Float64},
        treatment_type::Symbol,
        stabilized::Bool,
        modifiers::Union{Nothing, Matrix{Float64}},
        censored::Union{Nothing, Vector{Float64}},
        censoring_covariates::Union{Nothing, Matrix{Float64}}
    )
    n = length(Av)
    XL = _add_intercept(Lm)

    # 1. Treatment weights
    w_a = Vector{Float64}(undef, n)
    if treatment_type === :binary
        den_fit = _fit_logistic_irls(XL, Av)
        pd = den_fit.mu
        if stabilized
            Xnum = modifiers === nothing ? ones(Float64, n, 1) : _add_intercept(modifiers)
            num_fit = _fit_logistic_irls(Xnum, Av)
            pn = num_fit.mu
            @inbounds for i in 1:n
                w_a[i] = Av[i] == 1.0 ? (pn[i] / pd[i]) : ((1.0 - pn[i]) / (1.0 - pd[i]))
            end
        else
            @inbounds for i in 1:n
                w_a[i] = Av[i] == 1.0 ? inv(pd[i]) : inv(1.0 - pd[i])
            end
        end
    elseif treatment_type === :continuous
        den_fit = _fit_wls(XL, Av)
        Xnum = modifiers === nothing ? ones(Float64, n, 1) : _add_intercept(modifiers)
        num_fit = _fit_wls(Xnum, Av)
        @inbounds for i in 1:n
            d_den = _standard_normal_pdf(Av[i], den_fit.fitted[i], den_fit.sigma)
            d_num = stabilized ?
                _standard_normal_pdf(Av[i], num_fit.fitted[i], num_fit.sigma) : 1.0
            w_a[i] = d_num / max(d_den, 1.0e-300)
        end
    else
        throw(ArgumentError("treatment_type must be :binary or :continuous, got :$treatment_type"))
    end

    # 2. Optional censoring weights (IPCW — What If Program 12.7)
    w_c = nothing
    w_total = copy(w_a)
    if censored !== nothing
        Lc = censoring_covariates === nothing ? Lm : censoring_covariates
        Xc_den = hcat(ones(Float64, n), Av, Lc)
        c_den_fit = _fit_logistic_irls(Xc_den, censored)
        pd_uncens = 1.0 .- c_den_fit.mu
        if stabilized
            Xc_num = modifiers === nothing ?
                hcat(ones(Float64, n), Av) :
                hcat(ones(Float64, n), Av, modifiers)
            c_num_fit = _fit_logistic_irls(Xc_num, censored)
            pn_uncens = 1.0 .- c_num_fit.mu
        else
            pn_uncens = ones(Float64, n)
        end
        w_c_vec = Vector{Float64}(undef, n)
        @inbounds for i in 1:n
            if censored[i] == 0.0
                w_c_vec[i] = pn_uncens[i] / max(pd_uncens[i], 1.0e-15)
                w_total[i] = w_a[i] * w_c_vec[i]
            else
                w_c_vec[i] = 0.0
                w_total[i] = 0.0
            end
        end
        w_c = w_c_vec
    end

    return w_total, w_a, w_c
end

function _build_msm_design(
        Av::Vector{Float64},
        treatment_type::Symbol,
        degree::Int,
        modifiers::Union{Nothing, Matrix{Float64}},
        modifier_names::Union{Nothing, Vector{Symbol}}
    )::Tuple{Matrix{Float64}, Vector{Symbol}}
    n = length(Av)
    if treatment_type === :continuous
        degree >= 1 || throw(ArgumentError("degree must be >= 1, got $degree"))
        cols = Vector{Float64}[ones(Float64, n)]
        names = Symbol[:intercept]
        for d in 1:degree
            push!(cols, Av .^ d)
            push!(names, d == 1 ? :treatment : Symbol("treatment_pow", d))
        end
        if modifiers !== nothing
            q = size(modifiers, 2)
            mnames = modifier_names === nothing ?
                Symbol[Symbol("V", j) for j in 1:q] : modifier_names
            for j in 1:q
                push!(cols, modifiers[:, j])
                push!(names, mnames[j])
                push!(cols, Av .* modifiers[:, j])
                push!(names, Symbol("treatment_x_", mnames[j]))
            end
        end
        return reduce(hcat, cols), names
    end

    # Binary treatment MSM
    cols = Vector{Float64}[ones(Float64, n), Av]
    names = Symbol[:intercept, :treatment]
    if modifiers !== nothing
        q = size(modifiers, 2)
        mnames = modifier_names === nothing ?
            Symbol[Symbol("V", j) for j in 1:q] : modifier_names
        for j in 1:q
            push!(cols, modifiers[:, j])
            push!(names, mnames[j])
        end
        for j in 1:q
            push!(cols, Av .* modifiers[:, j])
            push!(names, Symbol("treatment_x_", mnames[j]))
        end
    end
    return reduce(hcat, cols), names
end

function _fit_msm_core(
        Xmsm::Matrix{Float64},
        Yv::Vector{Float64},
        w::Vector{Float64},
        outcome_family::Symbol,
        vcov_type::Symbol,
        clusters::Union{Nothing, AbstractVector}
    )
    if outcome_family === :gaussian
        fit = _fit_wls(Xmsm, Yv, w)
        V = _sandwich_vcov(
            Xmsm, fit.residuals, fit.weights, fit.bread, fit.leverage;
            vcov_type = vcov_type, clusters = clusters
        )
        return fit.beta, V
    elseif outcome_family === :binomial
        fit = _fit_logistic_irls(Xmsm, Yv, w)
        V = _logistic_sandwich_vcov(Xmsm, Yv, fit; clusters = clusters)
        return fit.beta, V
    else
        throw(ArgumentError("outcome_family must be :gaussian or :binomial, got :$outcome_family"))
    end
end

function _sanitize_outcome_with_censoring(
        Y::AbstractVector,
        censored::Union{Nothing, Vector{Float64}}
    )::Vector{Float64}
    n = length(Y)
    out = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        if censored !== nothing && censored[i] == 1.0
            out[i] = 0.0
        else
            val = Y[i]
            (val isa Real && isfinite(Float64(val))) ||
                throw(ArgumentError("uncensored outcome Y[$i] is missing or non-finite"))
            out[i] = Float64(val)
        end
    end
    return out
end

"""
    fit_ipw_msm(A, Y, L; stabilized = true, treatment_type = :binary,
                outcome_family = :gaussian, degree = 2, modifiers = nothing,
                modifier_names = nothing, censored = nothing,
                censoring_covariates = nothing, truncate = nothing,
                vcov_type = :gee, clusters = nothing, n_boot = 0,
                alpha = 0.05, rng = Xoshiro(42)) -> IPWResult

Estimate a Marginal Structural Model (MSM) via Inverse Probability Weighting (Hernán &
Robins 2026, Ch. 12, Programs 12.2–12.7).

Supports:
- Binary treatments with unstabilised (`stabilized = false`) or stabilised (`stabilized = true`)
  logistic IP weights, for continuous (`outcome_family = :gaussian`) or binary
  (`outcome_family = :binomial`) outcomes.
- Continuous dose–response treatments (`treatment_type = :continuous`, polynomial `degree`)
  using stabilised normal-density weights (Program 12.4).
- Effect-measure modification (`modifiers::AbstractMatrix` or `AbstractVector`, Program 12.6).
- Inverse-probability-of-censoring weights (`censored`, `censoring_covariates`, Program 12.7).
- Optional quantile weight truncation (`truncate = (lo, hi)`), Liang–Zeger GEE sandwich SEs
  (`vcov_type = :gee`, matching `geepack::geeglm(..., corstr = "independence")`), cluster-robust
  SEs (`clusters`), and nonparametric bootstrap SEs (`n_boot > 0`).
"""
function fit_ipw_msm(
        A::AbstractVector{<:Real},
        Y::AbstractVector,
        L::Union{AbstractMatrix{<:Real}, AbstractVector{<:Real}};
        stabilized::Bool = true,
        treatment_type::Symbol = :binary,
        outcome_family::Symbol = :gaussian,
        degree::Int = 2,
        modifiers::Union{Nothing, AbstractMatrix{<:Real}, AbstractVector{<:Real}} = nothing,
        modifier_names::Union{Nothing, AbstractVector{Symbol}} = nothing,
        censored::Union{Nothing, AbstractVector{<:Real}} = nothing,
        censoring_covariates::Union{Nothing, AbstractMatrix{<:Real}, AbstractVector{<:Real}} = nothing,
        truncate::Union{Nothing, Tuple{Real, Real}} = nothing,
        vcov_type::Symbol = :gee,
        clusters::Union{Nothing, AbstractVector} = nothing,
        n_boot::Int = 0,
        alpha::Float64 = _DEFAULT_ALPHA,
        rng::AbstractRNG = Xoshiro(42)
    )::IPWResult
    Av = treatment_type === :binary ? _to_binary_vector(A, "A") : _to_float_vector(A, "A")
    n = length(Av)
    length(Y) == n || throw(DimensionMismatch("length(Y) != length(A)"))
    Lm = _to_float_matrix(L, "L")
    size(Lm, 1) == n || throw(DimensionMismatch("L rows $(size(Lm, 1)) != length(A) $n"))

    Vm = modifiers === nothing ? nothing : _to_float_matrix(modifiers, "modifiers")
    if Vm !== nothing && size(Vm, 1) != n
        throw(DimensionMismatch("modifiers rows $(size(Vm, 1)) != length(A) $n"))
    end
    mnames = modifier_names === nothing ? nothing : collect(Symbol, modifier_names)
    Cv = censored === nothing ? nothing : _to_binary_vector(censored, "censored")
    if Cv !== nothing && length(Cv) != n
        throw(DimensionMismatch("censored length $(length(Cv)) != length(A) $n"))
    end
    Lcm = censoring_covariates === nothing ? nothing :
        _to_float_matrix(censoring_covariates, "censoring_covariates")
    if Lcm !== nothing && size(Lcm, 1) != n
        throw(DimensionMismatch("censoring_covariates rows != length(A)"))
    end

    Yv = _sanitize_outcome_with_censoring(Y, Cv)
    if outcome_family === :binomial
        for i in 1:n
            if Cv === nothing || Cv[i] == 0.0
                (Yv[i] == 0.0 || Yv[i] == 1.0) ||
                    throw(ArgumentError("binomial outcome must be 0/1, got $(Yv[i]) at $i"))
            end
        end
    end

    w_raw, w_a, w_c = _compute_ipw_weights(Av, Lm, treatment_type, stabilized, Vm, Cv, Lcm)
    w, ntrunc = _truncate_weights(w_raw, truncate)
    diag = _weight_diagnostics(w, ntrunc)

    Xmsm, cnames = _build_msm_design(Av, treatment_type, degree, Vm, mnames)
    beta, V = _fit_msm_core(Xmsm, Yv, w, outcome_family, vcov_type, clusters)
    se = Float64[sqrt(max(V[j, j], 0.0)) for j in eachindex(beta)]
    zc = _z_crit(alpha)
    ci_lo = beta .- zc .* se
    ci_hi = beta .+ zc .* se
    pvals = Float64[_two_sided_normal_p(beta[j] / max(se[j], 1.0e-300)) for j in eachindex(beta)]

    boot_se = nothing
    if n_boot >= 2
        p = length(beta)
        bmat = Matrix{Float64}(undef, n_boot, p)
        idx = Vector{Int}(undef, n)
        for b in 1:n_boot
            @inbounds for i in 1:n
                idx[i] = rand(rng, 1:n)
            end
            Ab = Av[idx]
            Yb = Yv[idx]
            Lb = Lm[idx, :]
            Vb = Vm === nothing ? nothing : Vm[idx, :]
            Cb = Cv === nothing ? nothing : Cv[idx]
            Lcb = Lcm === nothing ? nothing : Lcm[idx, :]
            wb_raw, _, _ = _compute_ipw_weights(
                Ab, Lb, treatment_type, stabilized, Vb, Cb, Lcb
            )
            wb, _ = _truncate_weights(wb_raw, truncate)
            Xmsmb, _ = _build_msm_design(Ab, treatment_type, degree, Vb, mnames)
            betab, _ = _fit_msm_core(Xmsmb, Yb, wb, outcome_family, :gee, nothing)
            bmat[b, :] .= betab
        end
        boot_se = Float64[std(view(bmat, :, j)) for j in 1:p]
    end

    ate = beta[2]
    ate_se = se[2]
    return IPWResult(
        treatment_type, outcome_family, stabilized, cnames, beta, se, ci_lo, ci_hi, pvals,
        V, ate, ate_se, (ci_lo[2], ci_hi[2]), boot_se, w, w_a, w_c, diag, n
    )
end

# ------------------------------------------------------------------------------
# Parametric g-Formula / Standardization (What If Ch. 13)
# ------------------------------------------------------------------------------

"""
    GFormulaResult

Immutable result returned by [`fit_gformula`](@ref) containing standardized counterfactual
means `e_y1 = E[Y^{a=1}]`, `e_y0 = E[Y^{a=0}]`, observed predicted mean `e_obs`, causal
mean/risk difference `ate`, optional `risk_ratio` and `odds_ratio` (for binary outcomes),
outcome-model coefficients, and nonparametric bootstrap SEs and CIs.
"""
struct GFormulaResult
    outcome_family::Symbol
    e_y1::Float64
    e_y0::Float64
    e_obs::Float64
    ate::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    risk_ratio::Union{Nothing, Float64}
    odds_ratio::Union{Nothing, Float64}
    outcome_coefficients::Vector{Float64}
    n::Int
    n_uncensored::Int
end

function Base.show(io::IO, r::GFormulaResult)
    print(
        io, "GFormulaResult(family=:", r.outcome_family,
        ", E[Y^1]=", round(r.e_y1; digits = 4),
        ", E[Y^0]=", round(r.e_y0; digits = 4),
        ", ate=", round(r.ate; digits = 4),
        ", se=", isnan(r.se) ? "NaN" : string(round(r.se; digits = 4)), ")"
    )
    return nothing
end

function _build_gformula_design(
        Av::Vector{Float64},
        Lm::Matrix{Float64},
        interaction_cols::Vector{Int}
    )::Matrix{Float64}
    n, p = size(Lm)
    k = length(interaction_cols)
    X = Matrix{Float64}(undef, n, 2 + p + k)
    @inbounds for i in 1:n
        X[i, 1] = 1.0
        X[i, 2] = Av[i]
        for j in 1:p
            X[i, 2 + j] = Lm[i, j]
        end
        for (m, col) in enumerate(interaction_cols)
            X[i, 2 + p + m] = Av[i] * Lm[i, col]
        end
    end
    return X
end

function _gformula_point(
        Av::Vector{Float64},
        Yv::Vector{Float64},
        Lm::Matrix{Float64},
        uncens_idx::Vector{Int},
        interaction_cols::Vector{Int},
        outcome_family::Symbol
    )
    n = length(Av)
    X_all = _build_gformula_design(Av, Lm, interaction_cols)
    X_fit = X_all[uncens_idx, :]
    Y_fit = Yv[uncens_idx]
    X0 = _build_gformula_design(zeros(Float64, n), Lm, interaction_cols)
    X1 = _build_gformula_design(ones(Float64, n), Lm, interaction_cols)

    if outcome_family === :gaussian
        fit = _fit_wls(X_fit, Y_fit)
        pred_obs = X_all * fit.beta
        pred0 = X0 * fit.beta
        pred1 = X1 * fit.beta
        return mean(pred1), mean(pred0), mean(pred_obs), fit.beta
    elseif outcome_family === :binomial
        fit = _fit_logistic_irls(X_fit, Y_fit)
        pred_obs = _predict_logistic(fit, X_all)
        pred0 = _predict_logistic(fit, X0)
        pred1 = _predict_logistic(fit, X1)
        return mean(pred1), mean(pred0), mean(pred_obs), fit.beta
    else
        throw(ArgumentError("outcome_family must be :gaussian or :binomial, got :$outcome_family"))
    end
end

"""
    fit_gformula(A, Y, L; outcome_family = :gaussian, interaction_cols = Int[],
                 interact_all = false, censored = nothing, n_boot = 200,
                 alpha = 0.05, rng = Xoshiro(42)) -> GFormulaResult

Estimate standardized counterfactual expectations ``E[Y^{a=1}]``, ``E[Y^{a=0}]``, and the
average causal effect ``E[Y^{a=1}] - E[Y^{a=0}]`` via the parametric g-formula
(standardization; Hernán & Robins 2026, Ch. 13, Programs 13.1–13.4).

When `censored` is provided (or `Y` contains `NaN`/`missing` on censored rows), the outcome
model is fitted on uncensored rows and predicted over the full population covariate
distribution `L`, matching Program 13.3 on NHEFS. Pass `interaction_cols` (column indices
of `L`) or `interact_all = true` to include `A * L` effect-modification terms.
"""
function fit_gformula(
        A::AbstractVector{<:Real},
        Y::AbstractVector,
        L::Union{AbstractMatrix{<:Real}, AbstractVector{<:Real}};
        outcome_family::Symbol = :gaussian,
        interaction_cols::AbstractVector{Int} = Int[],
        interact_all::Bool = false,
        censored::Union{Nothing, AbstractVector{<:Real}} = nothing,
        n_boot::Int = 200,
        alpha::Float64 = _DEFAULT_ALPHA,
        rng::AbstractRNG = Xoshiro(42)
    )::GFormulaResult
    Av = _to_binary_vector(A, "A")
    n = length(Av)
    length(Y) == n || throw(DimensionMismatch("length(Y) != length(A)"))
    Lm = _to_float_matrix(L, "L")
    size(Lm, 1) == n || throw(DimensionMismatch("L rows $(size(Lm, 1)) != length(A) $n"))
    p = size(Lm, 2)

    icols = interact_all ? collect(1:p) : collect(Int, interaction_cols)
    for c in icols
        (1 <= c <= p) || throw(ArgumentError("interaction_col $c out of range 1:$p"))
    end

    # Determine uncensored rows (either explicit `censored` or non-finite/missing Y)
    Cv = if censored !== nothing
        _to_binary_vector(censored, "censored")
    else
        Float64[(Y[i] isa Real && isfinite(Float64(Y[i]))) ? 0.0 : 1.0 for i in 1:n]
    end
    Yv = _sanitize_outcome_with_censoring(Y, Cv)
    uncens = Int[i for i in 1:n if Cv[i] == 0.0]
    length(uncens) >= p + 2 ||
        throw(EstimationError("insufficient uncensored observations ($(length(uncens)))"))

    e1, e0, eobs, beta = _gformula_point(Av, Yv, Lm, uncens, icols, outcome_family)
    ate = e1 - e0

    se = NaN
    if n_boot >= 2
        boots = Vector{Float64}(undef, n_boot)
        idx = Vector{Int}(undef, n)
        for b in 1:n_boot
            @inbounds for i in 1:n
                idx[i] = rand(rng, 1:n)
            end
            Ab = Av[idx]
            Yb = Yv[idx]
            Lb = Lm[idx, :]
            Cb = Cv[idx]
            ub = Int[i for i in 1:n if Cb[i] == 0.0]
            b1, b0, _, _ = _gformula_point(Ab, Yb, Lb, ub, icols, outcome_family)
            boots[b] = b1 - b0
        end
        se = std(boots)
    end
    zc = _z_crit(alpha)
    rr = if outcome_family === :binomial && e0 > 0.0
        e1 / e0
    else
        nothing
    end
    or_val = if outcome_family === :binomial && 0.0 < e0 < 1.0 && 0.0 < e1 < 1.0
        (e1 / (1.0 - e1)) / (e0 / (1.0 - e0))
    else
        nothing
    end
    return GFormulaResult(
        outcome_family, e1, e0, eobs, ate, se, ate - zc * se, ate + zc * se,
        rr, or_val, beta, n, length(uncens)
    )
end

# ------------------------------------------------------------------------------
# G-Estimation of Structural Nested Mean Models (SNMMs — What If Ch. 14)
# ------------------------------------------------------------------------------

"""
    GEstimationResult

Immutable result of [`fit_gestimation`](@ref) for a 1-parameter or multi-parameter linear
Structural Nested Mean Model (SNMM; Hernán & Robins 2026, Ch. 14).

Fields include blip parameter estimates `psi`, joint M-estimation sandwich standard errors
`se` (accounting for propensity estimation uncertainty), Wald confidence intervals
(`ci_lower`, `ci_upper`), exact 1-parameter score-test-inversion CI (`score_ci`, for
1-parameter SNMMs), and propensity scores `propensity`.
"""
struct GEstimationResult
    param_names::Vector{Symbol}
    psi::Vector{Float64}
    se::Vector{Float64}
    ci_lower::Vector{Float64}
    ci_upper::Vector{Float64}
    p_values::Vector{Float64}
    vcov::Matrix{Float64}
    score_ci::Union{Nothing, Tuple{Float64, Float64}}
    propensity::Vector{Float64}
    censoring_weights::Vector{Float64}
    n::Int
    n_uncensored::Int
end

function Base.show(io::IO, r::GEstimationResult)
    print(
        io, "GEstimationResult(psi=", round.(r.psi; digits = 4),
        ", se=", round.(r.se; digits = 4), ", n_uncensored=", r.n_uncensored, ")"
    )
    return nothing
end

function _gestimation_score_stat(
        psi_val::Float64,
        Au::Vector{Float64},
        Yu::Vector{Float64},
        eu::Vector{Float64},
        wcu::Vector{Float64}
    )::Float64
    n = length(Au)
    s = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        s[i] = wcu[i] * (Yu[i] - psi_val * Au[i]) * (Au[i] - eu[i])
    end
    tot = sum(s)
    v = sum(x -> x * x, s)
    return v > 0.0 ? (tot * tot) / v : Inf
end

"""
    fit_gestimation(A, Y, L; modifiers = nothing, modifier_names = nothing,
                    censored = nothing, censoring_covariates = nothing,
                    alpha = 0.05) -> GEstimationResult

Estimate a Structural Nested Mean Model (SNMM) by closed-form g-estimation solving the
estimating equation ``\\sum_i w_{c,i} (Y_i - A_i Z_i^\\top \\psi)(A_i - \\hat{e}(L_i)) Z_i = 0``
(Hernán & Robins 2026, Ch. 14, Programs 14.1–14.3).

- When `modifiers === nothing`, estimates the 1-parameter SNMM blip ``\\psi A`` together with
  both joint M-estimation sandwich CIs and exact score-test-inversion CIs (`score_ci`).
- When `modifiers` is supplied (e.g., baseline smoking intensity in Program 14.3), estimates
  the multi-parameter SNMM blip ``A (\\psi_0 + \\psi_1 V_1 + \\dots)``.
- When `censored` is supplied, fits IPCW weights ``w_c = 1 / P(C = 0 \\mid A, L)`` and uses
  them in both the propensity score model and the g-estimation equations (matching Program 14.3).
"""
function fit_gestimation(
        A::AbstractVector{<:Real},
        Y::AbstractVector,
        L::Union{AbstractMatrix{<:Real}, AbstractVector{<:Real}};
        modifiers::Union{Nothing, AbstractMatrix{<:Real}, AbstractVector{<:Real}} = nothing,
        modifier_names::Union{Nothing, AbstractVector{Symbol}} = nothing,
        censored::Union{Nothing, AbstractVector{<:Real}} = nothing,
        censoring_covariates::Union{Nothing, AbstractMatrix{<:Real}, AbstractVector{<:Real}} = nothing,
        alpha::Float64 = _DEFAULT_ALPHA
    )::GEstimationResult
    Av = _to_binary_vector(A, "A")
    n = length(Av)
    length(Y) == n || throw(DimensionMismatch("length(Y) != length(A)"))
    Lm = _to_float_matrix(L, "L")
    size(Lm, 1) == n || throw(DimensionMismatch("L rows != length(A)"))
    Vm = modifiers === nothing ? nothing : _to_float_matrix(modifiers, "modifiers")
    if Vm !== nothing && size(Vm, 1) != n
        throw(DimensionMismatch("modifiers rows != length(A)"))
    end

    # Optional censoring weights (Program 14.1)
    Cv = censored === nothing ?
        Float64[(Y[i] isa Real && isfinite(Float64(Y[i]))) ? 0.0 : 1.0 for i in 1:n] :
        _to_binary_vector(censored, "censored")
    Yv = _sanitize_outcome_with_censoring(Y, Cv)

    wc = ones(Float64, n)
    if any(==(1.0), Cv)
        Lc = censoring_covariates === nothing ? Lm :
            _to_float_matrix(censoring_covariates, "censoring_covariates")
        Xc = hcat(ones(Float64, n), Av, Lc)
        # Fit P(C == 0 | A, L) matching Program 14.1 `glm(cens==0 ~ ...)`
        uncens_bin = 1.0 .- Cv
        cfit = _fit_logistic_irls(Xc, uncens_bin)
        @inbounds for i in 1:n
            wc[i] = Cv[i] == 0.0 ? inv(max(cfit.mu[i], 1.0e-15)) : 0.0
        end
    end

    uncens = Int[i for i in 1:n if Cv[i] == 0.0]
    nu = length(uncens)
    nu >= 4 || throw(EstimationError("insufficient uncensored observations for g-estimation"))

    XL = _add_intercept(Lm)
    Au = Av[uncens]
    Yu = Yv[uncens]
    XLu = XL[uncens, :]
    wcu = wc[uncens]

    # Fit weighted propensity model on uncensored rows (matching Program 14.3 `glm(..., weight=wc)`)
    ps_fit = _fit_logistic_irls(XLu, Au, wcu)
    eu = ps_fit.mu
    e_all = _predict_logistic(ps_fit, XL)

    # Build modifier matrix Z = [1, V...]
    q = Vm === nothing ? 1 : (1 + size(Vm, 2))
    Zu = Matrix{Float64}(undef, nu, q)
    @inbounds for i in 1:nu
        Zu[i, 1] = 1.0
        if Vm !== nothing
            for j in 1:(q - 1)
                Zu[i, j + 1] = Vm[uncens[i], j]
            end
        end
    end
    pnames = if Vm === nothing
        Symbol[:psi0]
    else
        mnames = modifier_names === nothing ?
            Symbol[Symbol("psi_V", j) for j in 1:(q - 1)] :
            Symbol[Symbol("psi_", nm) for nm in modifier_names]
        vcat(Symbol[:psi0], mnames)
    end

    # Closed-form linear system: LHS * psi = RHS
    lhs = zeros(Float64, q, q)
    rhs = zeros(Float64, q)
    @inbounds for i in 1:nu
        d = wcu[i] * (Au[i] - eu[i])
        ai = Au[i]
        yi = Yu[i]
        for r in 1:q
            z_ir = Zu[i, r]
            rhs[r] += yi * z_ir * d
            for c in 1:q
                lhs[r, c] += ai * z_ir * Zu[i, c] * d
            end
        end
    end
    psi = lhs \ rhs

    # Stacked M-estimation sandwich variance accounting for propensity parameters gamma:
    # Score 1 (propensity): U_gamma_i = wcu_i * (A_i - e_i) * XLu_i
    # Score 2 (g-est):      U_psi_i   = wcu_i * H_i(psi) * (A_i - e_i) * Z_i
    # Derivative dU_psi / dpsi = -lhs
    # Derivative dU_psi / dgamma = -sum_i wcu_i * H_i * e_i * (1 - e_i) * Z_i * XLu_i'
    p_x = size(XLu, 2)
    B_pg = zeros(Float64, q, p_x)
    U_psi = Matrix{Float64}(undef, nu, q)
    U_gam = Matrix{Float64}(undef, nu, p_x)
    @inbounds for i in 1:nu
        hi = Yu[i]
        for r in 1:q
            hi -= Au[i] * Zu[i, r] * psi[r]
        end
        diff_i = Au[i] - eu[i]
        wdi = wcu[i] * diff_i
        wvi = wcu[i] * hi * eu[i] * (1.0 - eu[i])
        for r in 1:q
            U_psi[i, r] = hi * Zu[i, r] * wdi
            for k in 1:p_x
                B_pg[r, k] -= wvi * Zu[i, r] * XLu[i, k]
            end
        end
        for k in 1:p_x
            U_gam[i, k] = wdi * XLu[i, k]
        end
    end
    # Influence function for gamma is ps_fit.bread * U_gam_i
    # Effective score for psi: S_i = U_psi_i + B_pg * ps_fit.bread * U_gam_i
    M_proj = B_pg * ps_fit.bread
    S_eff = U_psi .+ (U_gam * M_proj')
    meat = S_eff' * S_eff
    A_inv = inv(lhs)
    V = A_inv * meat * A_inv'
    V = 0.5 .* (V .+ V')
    se = Float64[sqrt(max(V[j, j], 0.0)) for j in 1:q]
    zc = _z_crit(alpha)
    ci_lo = psi .- zc .* se
    ci_hi = psi .+ zc .* se
    pvals = Float64[_two_sided_normal_p(psi[j] / max(se[j], 1.0e-300)) for j in 1:q]

    # Exact score-test inversion CI for 1-parameter SNMM
    score_ci = nothing
    if q == 1
        crit = quantile(Chisq(1), 1.0 - alpha)
        psi0 = psi[1]
        step = max(se[1], 0.1)
        # Bracket lower & upper roots of score_stat(p) - crit = 0
        lo_r = psi0
        lo_l = psi0 - step
        iter = 0
        while _gestimation_score_stat(lo_l, Au, Yu, eu, wcu) < crit && iter < 40
            lo_l -= step * (1.5^iter)
            iter += 1
        end
        if _gestimation_score_stat(lo_l, Au, Yu, eu, wcu) >= crit
            for _ in 1:60
                mid = 0.5 * (lo_l + lo_r)
                if _gestimation_score_stat(mid, Au, Yu, eu, wcu) > crit
                    lo_l = mid
                else
                    lo_r = mid
                end
            end
        end
        hi_l = psi0
        hi_r = psi0 + step
        iter = 0
        while _gestimation_score_stat(hi_r, Au, Yu, eu, wcu) < crit && iter < 40
            hi_r += step * (1.5^iter)
            iter += 1
        end
        if _gestimation_score_stat(hi_r, Au, Yu, eu, wcu) >= crit
            for _ in 1:60
                mid = 0.5 * (hi_l + hi_r)
                if _gestimation_score_stat(mid, Au, Yu, eu, wcu) > crit
                    hi_r = mid
                else
                    hi_l = mid
                end
            end
        end
        score_ci = (0.5 * (lo_l + lo_r), 0.5 * (hi_l + hi_r))
    end

    return GEstimationResult(
        pnames, psi, se, ci_lo, ci_hi, pvals, V, score_ci, e_all, wc, n, nu
    )
end

# ------------------------------------------------------------------------------
# Propensity Scores, Covariate Balance, and Matching (What If Ch. 15)
# ------------------------------------------------------------------------------

"""
    PropensityFit

Immutable propensity score model returned by [`estimate_propensity`](@ref).
"""
struct PropensityFit
    scores::Vector{Float64}
    coefficients::Vector{Float64}
    se::Vector{Float64}
    treated_range::Tuple{Float64, Float64}
    control_range::Tuple{Float64, Float64}
    common_support::Tuple{Float64, Float64}
    c_statistic::Float64
    converged::Bool
    n::Int
end

function Base.show(io::IO, f::PropensityFit)
    print(
        io, "PropensityFit(n=", f.n,
        ", c_stat=", round(f.c_statistic; digits = 4),
        ", support=[", round(f.common_support[1]; digits = 3), ", ",
        round(f.common_support[2]; digits = 3), "])"
    )
    return nothing
end

function _compute_auroc(A::Vector{Float64}, scores::Vector{Float64})::Float64
    s1 = Float64[scores[i] for i in eachindex(A) if A[i] == 1.0]
    s0 = Float64[scores[i] for i in eachindex(A) if A[i] == 0.0]
    (isempty(s1) || isempty(s0)) && return NaN
    sort!(s0)
    n0 = length(s0)
    conc = 0.0
    for x in s1
        lo = searchsortedfirst(s0, x)
        hi = searchsortedlast(s0, x)
        conc += (lo - 1) + 0.5 * max(hi - lo + 1, 0)
    end
    return conc / (length(s1) * n0)
end

"""
    estimate_propensity(A, L; ridge = 0.0) -> PropensityFit

Estimate treatment propensity scores ``\\hat{e}(L) = \\hat{P}(A = 1 \\mid L)`` via pure-Julia
IRLS logistic regression (Hernán & Robins 2026, Ch. 15, Program 15.2), returning overlap
diagnostics and the concordance (AUROC) statistic.
"""
function estimate_propensity(
        A::AbstractVector{<:Real},
        L::Union{AbstractMatrix{<:Real}, AbstractVector{<:Real}};
        ridge::Float64 = 0.0
    )::PropensityFit
    Av = _to_binary_vector(A, "A")
    Lm = _to_float_matrix(L, "L")
    n = length(Av)
    size(Lm, 1) == n || throw(DimensionMismatch("L rows != length(A)"))
    XL = _add_intercept(Lm)
    fit = _fit_logistic_irls(XL, Av; ridge = ridge)
    se = Float64[sqrt(max(fit.bread[j, j], 0.0)) for j in eachindex(fit.beta)]
    s1 = Float64[fit.mu[i] for i in 1:n if Av[i] == 1.0]
    s0 = Float64[fit.mu[i] for i in 1:n if Av[i] == 0.0]
    (isempty(s1) || isempty(s0)) &&
        throw(EstimationError("propensity estimation requires both treated and control units"))
    r1 = (minimum(s1), maximum(s1))
    r0 = (minimum(s0), maximum(s0))
    cs = (max(r1[1], r0[1]), min(r1[2], r0[2]))
    return PropensityFit(
        fit.mu, fit.beta, se, r1, r0, cs, _compute_auroc(Av, fit.mu), fit.converged, n
    )
end

"""
    BalanceRow

Single covariate row of a [`BalanceTable`](@ref) reporting treated/control means,
standardised mean difference (`smd`), and variance ratio (`variance_ratio`).
"""
struct BalanceRow
    covariate::Symbol
    mean_treated::Float64
    mean_control::Float64
    smd::Float64
    variance_ratio::Float64
end

"""
    BalanceTable

`Tables.jl`-compatible covariate balance table produced by [`balance_table`](@ref),
matching `cobalt::bal.tab` standardised mean differences and variance ratios.
"""
struct BalanceTable
    rows::Vector{BalanceRow}
    max_abs_smd::Float64
    weighted::Bool
    sd_denom::Symbol
end

Base.length(b::BalanceTable) = length(b.rows)

const _BAL_COLS = (:covariate, :mean_treated, :mean_control, :smd, :variance_ratio)
const _BAL_TYPES = (Symbol, Float64, Float64, Float64, Float64)

Tables.istable(::Type{BalanceTable}) = true
Tables.rowaccess(::Type{BalanceTable}) = true
Tables.columnaccess(::Type{BalanceTable}) = true
Tables.schema(::BalanceTable) = Tables.Schema(_BAL_COLS, _BAL_TYPES)

function Tables.columns(b::BalanceTable)
    return (
        covariate = Symbol[r.covariate for r in b.rows],
        mean_treated = Float64[r.mean_treated for r in b.rows],
        mean_control = Float64[r.mean_control for r in b.rows],
        smd = Float64[r.smd for r in b.rows],
        variance_ratio = Float64[r.variance_ratio for r in b.rows],
    )
end

function Tables.rows(b::BalanceTable)
    return NamedTuple{_BAL_COLS, Tuple{_BAL_TYPES...}}[
        (r.covariate, r.mean_treated, r.mean_control, r.smd, r.variance_ratio) for r in b.rows
    ]
end

function Base.show(io::IO, b::BalanceTable)
    print(
        io, "BalanceTable(", length(b.rows), " covariates, weighted=", b.weighted,
        ", max|SMD|=", round(b.max_abs_smd; digits = 4), ")"
    )
    return nothing
end

function _weighted_mean_var(x::Vector{Float64}, w::Vector{Float64})::Tuple{Float64, Float64}
    sw = sum(w)
    sw > 0.0 || return NaN, NaN
    mu = dot(w, x) / sw
    # Reliability-weight unbiased variance matching cobalt::col_w_sd / Hmisc::wtd.var
    sw2 = sum(wi -> wi * wi, w)
    denom = sw - sw2 / sw
    v = if denom > 1.0e-12
        acc = 0.0
        @inbounds for i in eachindex(x)
            acc += w[i] * (x[i] - mu)^2
        end
        acc / denom
    else
        0.0
    end
    return mu, max(v, 0.0)
end

"""
    balance_table(A, L; weights = nothing, covariate_names = nothing,
                  sd_denom = :pooled) -> BalanceTable

Compute pre- or post-weighting/matching covariate balance diagnostics (treated and control
means, standardised mean differences, and variance ratios), matching `cobalt::bal.tab`.

- `sd_denom = :pooled` (default, ATE convention): denominator ``\\sqrt{(s_1^2 + s_0^2)/2}``
  computed on the unweighted sample (or unweighted pooled SD matching `cobalt`).
- `sd_denom = :treated` (ATT convention): denominator ``s_1`` (unweighted treated SD).
"""
function balance_table(
        A::AbstractVector{<:Real},
        L::Union{AbstractMatrix{<:Real}, AbstractVector{<:Real}};
        weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        covariate_names::Union{Nothing, AbstractVector{Symbol}} = nothing,
        sd_denom::Symbol = :pooled
    )::BalanceTable
    sd_denom in (:pooled, :treated) ||
        throw(ArgumentError("sd_denom must be :pooled or :treated, got :$sd_denom"))
    Av = _to_binary_vector(A, "A")
    Lm = _to_float_matrix(L, "L")
    n, p = size(Lm)
    length(Av) == n || throw(DimensionMismatch("length(A) != size(L, 1)"))
    wv = weights === nothing ? ones(Float64, n) : _to_float_vector(weights, "weights")
    length(wv) == n || throw(DimensionMismatch("length(weights) != $n"))

    cnames = covariate_names === nothing ?
        Symbol[Symbol("L", j) for j in 1:p] : collect(Symbol, covariate_names)
    length(cnames) == p || throw(DimensionMismatch("covariate_names length != $p"))

    idx1 = Int[i for i in 1:n if Av[i] == 1.0]
    idx0 = Int[i for i in 1:n if Av[i] == 0.0]
    (isempty(idx1) || isempty(idx0)) &&
        throw(EstimationError("balance_table requires both treated and control units"))

    rows = BalanceRow[]
    sizehint!(rows, p)
    max_smd = 0.0
    for j in 1:p
        x1 = Float64[Lm[i, j] for i in idx1]
        x0 = Float64[Lm[i, j] for i in idx0]
        w1 = Float64[wv[i] for i in idx1]
        w0 = Float64[wv[i] for i in idx0]
        m1, v1 = _weighted_mean_var(x1, w1)
        m0, v0 = _weighted_mean_var(x0, w0)
        # Unweighted reference SD (cobalt standard)
        _, v1_unw = _weighted_mean_var(x1, ones(Float64, length(x1)))
        _, v0_unw = _weighted_mean_var(x0, ones(Float64, length(x0)))
        denom = sd_denom === :pooled ? sqrt(0.5 * (v1_unw + v0_unw)) : sqrt(v1_unw)
        smd = denom > 1.0e-15 ? (m1 - m0) / denom : 0.0
        vr = v0 > 1.0e-15 ? (v1 / v0) : NaN
        push!(rows, BalanceRow(cnames[j], m1, m0, smd, vr))
        if isfinite(smd) && abs(smd) > max_smd
            max_smd = abs(smd)
        end
    end
    return BalanceTable(rows, max_smd, weights !== nothing, sd_denom)
end

"""
    MatchingResult

Immutable result returned by [`match_units`](@ref), recording matched treated–control
pairs `(treated_index, control_index)`, matching weights `weights`, matched/unmatched
indices, and matching method metadata.
"""
struct MatchingResult
    method::Symbol
    replace::Bool
    ratio::Int
    caliper::Union{Nothing, Float64}
    pairs::Vector{Tuple{Int, Int}}
    weights::Vector{Float64}
    matched_treated::Vector{Int}
    matched_control::Vector{Int}
    unmatched_treated::Vector{Int}
    n::Int
end

function Base.show(io::IO, m::MatchingResult)
    print(
        io, "MatchingResult(method=:", m.method, ", pairs=", length(m.pairs),
        ", matched_treated=", length(m.matched_treated),
        ", unmatched_treated=", length(m.unmatched_treated), ")"
    )
    return nothing
end

"""
    match_units(A, L; method = :propensity, caliper = nothing, replace = false,
                ratio = 1, scores = nothing, logit_scale = false) -> MatchingResult

Perform nearest-neighbour matching of treated units (`A == 1`) to control units (`A == 0`)
for ATT estimation (matching `MatchIt::matchit(..., method = "nearest")`).

- `method = :propensity`: nearest neighbour on estimated propensity score (or logit
  propensity score when `logit_scale = true`).
- `method = :mahalanobis`: nearest neighbour on Mahalanobis distance over covariates `L`.
- `caliper`: maximum allowed distance (in raw distance units; when `method = :propensity` and
  `caliper` is provided, matches exceeding `caliper` are rejected).
- `replace`: whether control units can be reused across treated units.
- `ratio`: number of controls matched per treated unit (`>= 1`).
"""
function match_units(
        A::AbstractVector{<:Real},
        L::Union{AbstractMatrix{<:Real}, AbstractVector{<:Real}};
        method::Symbol = :propensity,
        caliper::Union{Nothing, Real} = nothing,
        replace::Bool = false,
        ratio::Int = 1,
        scores::Union{Nothing, AbstractVector{<:Real}} = nothing,
        logit_scale::Bool = false
    )::MatchingResult
    method in (:propensity, :mahalanobis) ||
        throw(ArgumentError("method must be :propensity or :mahalanobis, got :$method"))
    ratio >= 1 || throw(ArgumentError("ratio must be >= 1, got $ratio"))
    cal = caliper === nothing ? nothing : Float64(caliper)
    if cal !== nothing && !(isfinite(cal) && cal > 0.0)
        throw(ArgumentError("caliper must be positive and finite, got $caliper"))
    end

    Av = _to_binary_vector(A, "A")
    Lm = _to_float_matrix(L, "L")
    n = length(Av)
    size(Lm, 1) == n || throw(DimensionMismatch("L rows != length(A)"))

    treated = Int[i for i in 1:n if Av[i] == 1.0]
    controls = Int[i for i in 1:n if Av[i] == 0.0]
    (isempty(treated) || isempty(controls)) &&
        throw(EstimationError("match_units requires both treated and control units"))

    # Precompute distance measure inputs
    ps_vec = Float64[]
    cov_inv = Matrix{Float64}(undef, 0, 0)
    if method === :propensity
        raw_s = scores === nothing ? estimate_propensity(Av, Lm).scores :
            _to_float_vector(scores, "scores")
        length(raw_s) == n || throw(DimensionMismatch("length(scores) != $n"))
        ps_vec = logit_scale ? Float64[_logit(s) for s in raw_s] : raw_s
    else
        S = cov(Lm)
        cov_inv = _safe_inv_sym(Matrix{Float64}(S))
    end

    used = Set{Int}()
    pairs_out = Tuple{Int, Int}[]
    matched_t = Int[]
    unmatched_t = Int[]
    weights = zeros(Float64, n)

    for ti in treated
        # Find up to `ratio` nearest eligible controls
        cands = Tuple{Float64, Int}[]
        for ci in controls
            (!replace && ci in used) && continue
            d = if method === :propensity
                abs(ps_vec[ti] - ps_vec[ci])
            else
                diff = Lm[ti, :] .- Lm[ci, :]
                sqrt(max(dot(diff, cov_inv * diff), 0.0))
            end
            if cal === nothing || d <= cal
                push!(cands, (d, ci))
            end
        end
        sort!(cands; by = first)
        k_take = min(ratio, length(cands))
        if k_take == 0
            push!(unmatched_t, ti)
        else
            push!(matched_t, ti)
            weights[ti] = 1.0
            for m in 1:k_take
                ci = cands[m][2]
                push!(pairs_out, (ti, ci))
                weights[ci] += 1.0 / k_take
                replace || push!(used, ci)
            end
        end
    end
    matched_c = sort!(unique(Int[p[2] for p in pairs_out]))
    return MatchingResult(
        method, replace, ratio, cal, pairs_out, weights,
        matched_t, matched_c, unmatched_t, n
    )
end

"""
    MatchedEffectResult

Immutable ATT estimate produced by [`estimate_matched_effect`](@ref) from a
[`MatchingResult`](@ref) and outcome vector `Y`.
"""
struct MatchedEffectResult
    att::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    p_value::Float64
    n_matched_treated::Int
    n_pairs::Int
end

function Base.show(io::IO, r::MatchedEffectResult)
    print(
        io, "MatchedEffectResult(att=", round(r.att; digits = 4),
        ", se=", round(r.se; digits = 4), ", pairs=", r.n_pairs, ")"
    )
    return nothing
end

"""
    estimate_matched_effect(m::MatchingResult, Y; alpha = 0.05) -> MatchedEffectResult

Compute the matched Average Treatment Effect on the Treated (ATT) and paired/weighted
standard error from a [`MatchingResult`](@ref) and outcome vector `Y`.
"""
function estimate_matched_effect(
        m::MatchingResult,
        Y::AbstractVector{<:Real};
        alpha::Float64 = _DEFAULT_ALPHA
    )::MatchedEffectResult
    Yv = _to_float_vector(Y, "Y")
    length(Yv) == m.n || throw(DimensionMismatch("length(Y) != $(m.n)"))
    isempty(m.matched_treated) &&
        throw(EstimationError("no matched treated units available"))

    # Group matched controls by treated unit
    ctrl_by_t = Dict{Int, Vector{Int}}()
    for (ti, ci) in m.pairs
        push!(get!(Vector{Int}, ctrl_by_t, ti), ci)
    end
    diffs = Float64[]
    sizehint!(diffs, length(m.matched_treated))
    for ti in m.matched_treated
        cs = ctrl_by_t[ti]
        y_ctrl = mean(Yv[ci] for ci in cs)
        push!(diffs, Yv[ti] - y_ctrl)
    end
    att = mean(diffs)
    se = length(diffs) >= 2 ? std(diffs) / sqrt(length(diffs)) : NaN
    zc = _z_crit(alpha)
    pval = _two_sided_normal_p(att / max(se, 1.0e-300))
    return MatchedEffectResult(
        att, se, att - zc * se, att + zc * se, pval,
        length(m.matched_treated), length(m.pairs)
    )
end

# ------------------------------------------------------------------------------
# Doubly Robust Estimators: AIPW (with optional cross-fitting) & TMLE
# ------------------------------------------------------------------------------

"""
    AIPWResult

Immutable result of [`fit_aipw`](@ref) (Augmented Inverse Probability Weighting) containing
the doubly robust ATE or ATT estimate, efficient influence-function standard error,
confidence interval, p-value, estimated nuisance predictions, and influence function values.
"""
struct AIPWResult
    estimand::Symbol
    outcome_family::Symbol
    cross_fit_folds::Int
    estimate::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    p_value::Float64
    e_y1::Float64
    e_y0::Float64
    influence_function::Vector{Float64}
    propensity::Vector{Float64}
    n::Int
end

function Base.show(io::IO, r::AIPWResult)
    print(
        io, "AIPWResult(estimand=:", r.estimand, ", folds=", r.cross_fit_folds,
        ", est=", round(r.estimate; digits = 4),
        ", se=", round(r.se; digits = 4), ", n=", r.n, ")"
    )
    return nothing
end

function _fit_predict_nuisances(
        Av::Vector{Float64},
        Yv::Vector{Float64},
        Lm::Matrix{Float64},
        outcome_family::Symbol,
        cross_fit_folds::Int,
        trim::Float64,
        rng::AbstractRNG
    )::Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}}
    n = length(Av)
    XL = _add_intercept(Lm)
    e_hat = Vector{Float64}(undef, n)
    mu1 = Vector{Float64}(undef, n)
    mu0 = Vector{Float64}(undef, n)

    if cross_fit_folds <= 1
        ps = _fit_logistic_irls(XL, Av)
        e_hat .= clamp.(ps.mu, trim, 1.0 - trim)
        idx1 = Int[i for i in 1:n if Av[i] == 1.0]
        idx0 = Int[i for i in 1:n if Av[i] == 0.0]
        (length(idx1) >= size(XL, 2) && length(idx0) >= size(XL, 2)) ||
            throw(EstimationError("insufficient treated or control observations for outcome regression"))
        if outcome_family === :gaussian
            f1 = _fit_wls(XL[idx1, :], Yv[idx1])
            f0 = _fit_wls(XL[idx0, :], Yv[idx0])
            mu1 .= XL * f1.beta
            mu0 .= XL * f0.beta
        else
            f1 = _fit_logistic_irls(XL[idx1, :], Yv[idx1])
            f0 = _fit_logistic_irls(XL[idx0, :], Yv[idx0])
            mu1 .= _predict_logistic(f1, XL)
            mu0 .= _predict_logistic(f0, XL)
        end
        return e_hat, mu1, mu0
    end

    # Stratified K-fold cross-fitting
    K = cross_fit_folds
    fold_ids = Vector{Int}(undef, n)
    idx1_all = shuffle(rng, Int[i for i in 1:n if Av[i] == 1.0])
    idx0_all = shuffle(rng, Int[i for i in 1:n if Av[i] == 0.0])
    for (k, i) in enumerate(idx1_all)
        fold_ids[i] = mod1(k, K)
    end
    for (k, i) in enumerate(idx0_all)
        fold_ids[i] = mod1(k, K)
    end

    for k in 1:K
        val = Int[i for i in 1:n if fold_ids[i] == k]
        trn = Int[i for i in 1:n if fold_ids[i] != k]
        trn1 = Int[i for i in trn if Av[i] == 1.0]
        trn0 = Int[i for i in trn if Av[i] == 0.0]
        XL_val = XL[val, :]
        ps = _fit_logistic_irls(XL[trn, :], Av[trn])
        e_hat[val] .= clamp.(_predict_logistic(ps, XL_val), trim, 1.0 - trim)
        if outcome_family === :gaussian
            f1 = _fit_wls(XL[trn1, :], Yv[trn1])
            f0 = _fit_wls(XL[trn0, :], Yv[trn0])
            mu1[val] .= XL_val * f1.beta
            mu0[val] .= XL_val * f0.beta
        else
            f1 = _fit_logistic_irls(XL[trn1, :], Yv[trn1])
            f0 = _fit_logistic_irls(XL[trn0, :], Yv[trn0])
            mu1[val] .= _predict_logistic(f1, XL_val)
            mu0[val] .= _predict_logistic(f0, XL_val)
        end
    end
    return e_hat, mu1, mu0
end

"""
    fit_aipw(A, Y, L; estimand = :ate, outcome_family = :gaussian,
             cross_fit_folds = 1, trim = 1e-3, alpha = 0.05,
             rng = Xoshiro(42)) -> AIPWResult

Estimate the Average Treatment Effect (`:ate`) or Average Treatment Effect on the Treated
(`:att`) using Augmented Inverse Probability Weighting (AIPW; Robins, Rotnitzky & Zhao
1994; Hernán & Robins 2026, Ch. 18.4), with optional stratified `K`-fold cross-fitting
(`cross_fit_folds >= 2`; Chernozhukov et al. 2018) and exact influence-function variance.

AIPW is **doubly robust**: consistent if either the propensity score model ``\\hat{e}(L)``
or the arm-specific outcome regression models ``\\hat{\\mu}_a(L)`` are correctly specified.
"""
function fit_aipw(
        A::AbstractVector{<:Real},
        Y::AbstractVector{<:Real},
        L::Union{AbstractMatrix{<:Real}, AbstractVector{<:Real}};
        estimand::Symbol = :ate,
        outcome_family::Symbol = :gaussian,
        cross_fit_folds::Int = 1,
        trim::Float64 = 1.0e-3,
        alpha::Float64 = _DEFAULT_ALPHA,
        rng::AbstractRNG = Xoshiro(42)
    )::AIPWResult
    estimand in (:ate, :att) ||
        throw(ArgumentError("estimand must be :ate or :att, got :$estimand"))
    outcome_family in (:gaussian, :binomial) ||
        throw(ArgumentError("outcome_family must be :gaussian or :binomial, got :$outcome_family"))
    (0.0 < trim < 0.5) || throw(ArgumentError("trim must lie in (0, 0.5), got $trim"))
    cross_fit_folds >= 1 || throw(ArgumentError("cross_fit_folds must be >= 1"))

    Av = _to_binary_vector(A, "A")
    Yv = outcome_family === :binomial ? _to_binary_vector(Y, "Y") : _to_float_vector(Y, "Y")
    Lm = _to_float_matrix(L, "L")
    n = length(Av)
    (length(Yv) == n && size(Lm, 1) == n) ||
        throw(DimensionMismatch("A, Y, and L must have matching row counts"))

    e_hat, mu1, mu0 = _fit_predict_nuisances(
        Av, Yv, Lm, outcome_family, cross_fit_folds, trim, rng
    )

    if estimand === :ate
        psi1_i = Float64[mu1[i] + (Av[i] / e_hat[i]) * (Yv[i] - mu1[i]) for i in 1:n]
        psi0_i = Float64[
            mu0[i] + ((1.0 - Av[i]) / (1.0 - e_hat[i])) * (Yv[i] - mu0[i]) for i in 1:n
        ]
        e1 = mean(psi1_i)
        e0 = mean(psi0_i)
        est = e1 - e0
        eif = Float64[(psi1_i[i] - psi0_i[i]) - est for i in 1:n]
        se = sqrt(sum(x -> x * x, eif) / (n * (n - 1)))
        zc = _z_crit(alpha)
        pval = _two_sided_normal_p(est / max(se, 1.0e-300))
        return AIPWResult(
            :ate, outcome_family, cross_fit_folds, est, se,
            est - zc * se, est + zc * se, pval, e1, e0, eif, e_hat, n
        )
    end

    # Doubly robust ATT
    p_a = mean(Av)
    p_a > 0.0 || throw(EstimationError("no treated units for ATT"))
    ey1_t = sum(Av[i] * Yv[i] for i in 1:n) / sum(Av)
    # E[Y^0 | A=1] = (1 / (n * p_a)) sum [ A_i mu0_i + (1 - A_i) * (e_i / (1 - e_i)) * (Y_i - mu0_i) ]
    y0_t_num = 0.0
    @inbounds for i in 1:n
        y0_t_num += Av[i] * mu0[i] +
            (1.0 - Av[i]) * (e_hat[i] / (1.0 - e_hat[i])) * (Yv[i] - mu0[i])
    end
    ey0_t = y0_t_num / (n * p_a)
    est = ey1_t - ey0_t
    eif = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        eif[i] = (
            Av[i] * (Yv[i] - mu0[i]) -
                (1.0 - Av[i]) * (e_hat[i] / (1.0 - e_hat[i])) * (Yv[i] - mu0[i]) -
                Av[i] * est
        ) / p_a
    end
    se = sqrt(sum(x -> x * x, eif) / (n * (n - 1)))
    zc = _z_crit(alpha)
    pval = _two_sided_normal_p(est / max(se, 1.0e-300))
    return AIPWResult(
        :att, outcome_family, cross_fit_folds, est, se,
        est - zc * se, est + zc * se, pval, ey1_t, ey0_t, eif, e_hat, n
    )
end

"""
    TMLEResult

Immutable result of [`fit_tmle`](@ref) (Targeted Minimum Loss-Based Estimation; van der
Laan & Rubin 2006; Hernán & Robins 2026, Ch. 18.4), containing the targeted ATE estimate,
targeted counterfactual means `e_y1`, `e_y0`, fluctuation parameters `epsilon`, efficient
influence curve `eic`, mean EIC residual `mean_eic` (verifying solution of the EIC equation),
standard error, and confidence interval.
"""
struct TMLEResult
    outcome_family::Symbol
    cross_fit_folds::Int
    ate::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    p_value::Float64
    e_y1::Float64
    e_y0::Float64
    epsilon::Tuple{Float64, Float64}
    eic::Vector{Float64}
    mean_eic::Float64
    propensity::Vector{Float64}
    n::Int
end

function Base.show(io::IO, r::TMLEResult)
    print(
        io, "TMLEResult(family=:", r.outcome_family, ", folds=", r.cross_fit_folds,
        ", ate=", round(r.ate; digits = 4),
        ", se=", round(r.se; digits = 4),
        ", |mean(EIC)|=", round(abs(r.mean_eic); sigdigits = 2), ")"
    )
    return nothing
end

function _tmle_fluctuate_1d(
        y_scaled::Vector{Float64},
        offset_eta::Vector{Float64},
        h_cov::Vector{Float64}
    )::Float64
    # Solve sum_i h_i * (y_i - sigmoid(offset_i + eps * h_i)) = 0 by safeguarded Newton
    eps_val = 0.0
    n = length(y_scaled)
    for _ in 1:60
        g = 0.0
        hess = 0.0
        @inbounds for i in 1:n
            hi = h_cov[i]
            hi == 0.0 && continue
            p = clamp(_sigmoid(offset_eta[i] + eps_val * hi), 1.0e-15, 1.0 - 1.0e-15)
            g += hi * (y_scaled[i] - p)
            hess += hi * hi * p * (1.0 - p)
        end
        abs(g) <= 1.0e-12 && break
        hess <= 1.0e-15 && break
        step = clamp(g / hess, -5.0, 5.0)
        eps_val += step
        abs(step) <= 1.0e-12 && break
    end
    return eps_val
end

"""
    fit_tmle(A, Y, L; outcome_family = :auto, cross_fit_folds = 1, trim = 1e-3,
             alpha = 0.05, rng = Xoshiro(42)) -> TMLEResult

Estimate the Average Treatment Effect via Targeted Minimum Loss-Based Estimation (TMLE;
van der Laan & Rubin 2006; Gruber & van der Laan 2010; Hernán & Robins 2026, Ch. 18.4).

Uses bounded-outcome logistic fluctuation targeting on arm-specific clever covariates
``H_1 = A / \\hat{e}(L)`` and ``H_0 = (1 - A) / (1 - \\hat{e}(L))`` so that the targeted
substitutive estimator respects natural outcome bounds and solves the efficient influence
curve equation ``\\frac{1}{n} \\sum_i D^*_i = 0`` to numerical precision.
"""
function fit_tmle(
        A::AbstractVector{<:Real},
        Y::AbstractVector{<:Real},
        L::Union{AbstractMatrix{<:Real}, AbstractVector{<:Real}};
        outcome_family::Symbol = :auto,
        cross_fit_folds::Int = 1,
        trim::Float64 = 1.0e-3,
        alpha::Float64 = _DEFAULT_ALPHA,
        rng::AbstractRNG = Xoshiro(42)
    )::TMLEResult
    Av = _to_binary_vector(A, "A")
    Yv = _to_float_vector(Y, "Y")
    Lm = _to_float_matrix(L, "L")
    n = length(Av)
    (length(Yv) == n && size(Lm, 1) == n) ||
        throw(DimensionMismatch("A, Y, and L must have matching row counts"))
    (0.0 < trim < 0.5) || throw(ArgumentError("trim must lie in (0, 0.5), got $trim"))

    is_bin = all(y -> y == 0.0 || y == 1.0, Yv)
    fam = outcome_family === :auto ? (is_bin ? :binomial : :gaussian) : outcome_family
    fam in (:gaussian, :binomial) ||
        throw(ArgumentError("outcome_family must be :auto, :gaussian, or :binomial"))

    # Rescale continuous outcomes to [0, 1] for bounded logistic fluctuation
    y_min = fam === :binomial ? 0.0 : minimum(Yv)
    y_max = fam === :binomial ? 1.0 : maximum(Yv)
    span = y_max - y_min
    span > 0.0 || throw(EstimationError("outcome Y is constant; cannot apply TMLE"))
    y_scaled = fam === :binomial ? Yv : Float64[(y - y_min) / span for y in Yv]

    e_hat, q1_raw, q0_raw = _fit_predict_nuisances(
        Av, Yv, Lm, fam, cross_fit_folds, trim, rng
    )
    q1_0 = Float64[clamp((q - y_min) / span, 1.0e-6, 1.0 - 1.0e-6) for q in q1_raw]
    q0_0 = Float64[clamp((q - y_min) / span, 1.0e-6, 1.0 - 1.0e-6) for q in q0_raw]
    qA_0 = Float64[Av[i] == 1.0 ? q1_0[i] : q0_0[i] for i in 1:n]

    offset_A = Float64[_logit(q) for q in qA_0]
    h1 = Float64[Av[i] / e_hat[i] for i in 1:n]
    h0 = Float64[(1.0 - Av[i]) / (1.0 - e_hat[i]) for i in 1:n]

    # Separate arm-specific logistic fluctuation solves both arm EIC equations exactly
    eps1 = _tmle_fluctuate_1d(y_scaled, offset_A, h1)
    eps0 = _tmle_fluctuate_1d(y_scaled, offset_A, h0)

    q1_star_s = Float64[_sigmoid(_logit(q1_0[i]) + eps1 / e_hat[i]) for i in 1:n]
    q0_star_s = Float64[_sigmoid(_logit(q0_0[i]) + eps0 / (1.0 - e_hat[i])) for i in 1:n]

    q1_star = Float64[y_min + span * q for q in q1_star_s]
    q0_star = Float64[y_min + span * q for q in q0_star_s]

    e1 = mean(q1_star)
    e0 = mean(q0_star)
    ate = e1 - e0

    eic = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        eic[i] = (Av[i] / e_hat[i]) * (Yv[i] - q1_star[i]) -
            ((1.0 - Av[i]) / (1.0 - e_hat[i])) * (Yv[i] - q0_star[i]) +
            (q1_star[i] - q0_star[i]) - ate
    end
    se = sqrt(sum(x -> x * x, eic) / (n * (n - 1)))
    zc = _z_crit(alpha)
    pval = _two_sided_normal_p(ate / max(se, 1.0e-300))
    return TMLEResult(
        fam, cross_fit_folds, ate, se, ate - zc * se, ate + zc * se, pval,
        e1, e0, (eps1, eps0), eic, mean(eic), e_hat, n
    )
end
