# Module 3: Causal Survival Analysis & Target Trial Emulation
# (Hernán & Robins 2026, Ch. 17 & 22; parity vs chapter17.R and R `survival`).

"""
    CausalSurvivalResult

Immutable `Tables.jl`-compatible result returned by [`fit_causal_survival_ipw`](@ref),
[`fit_causal_survival_gformula`](@ref), and [`emulate_target_trial`](@ref).

Stores discrete-time survival curves `surv_treated` (``S^{a=1}(t)``) and `surv_control`
(``S^{a=0}(t)``), survival difference `survival_diff = S^1(t) - S^0(t)`, cumulative risk
difference `risk_diff = (1 - S^1(t)) - (1 - S^0(t))`, Restricted Mean Survival Time
(`rmst_treated`, `rmst_control`, `rmst_diff`), optional bootstrap pointwise confidence
intervals, and pooled-logistic model coefficients.
"""
struct CausalSurvivalResult
    method::Symbol
    times::Vector{Int}
    surv_treated::Vector{Float64}
    surv_control::Vector{Float64}
    survival_diff::Vector{Float64}
    risk_diff::Vector{Float64}
    rmst_treated::Float64
    rmst_control::Float64
    rmst_diff::Float64
    diff_se::Union{Nothing, Vector{Float64}}
    diff_ci_lower::Union{Nothing, Vector{Float64}}
    diff_ci_upper::Union{Nothing, Vector{Float64}}
    hazard_coefficients::Vector{Float64}
    n_subjects::Int
    n_events::Int
end

Base.length(r::CausalSurvivalResult) = length(r.times)

const _SURV_COLS = (:time, :surv_treated, :surv_control, :survival_diff, :risk_diff)
const _SURV_TYPES = (Int, Float64, Float64, Float64, Float64)

Tables.istable(::Type{CausalSurvivalResult}) = true
Tables.rowaccess(::Type{CausalSurvivalResult}) = true
Tables.columnaccess(::Type{CausalSurvivalResult}) = true
Tables.schema(::CausalSurvivalResult) = Tables.Schema(_SURV_COLS, _SURV_TYPES)

function Tables.columns(r::CausalSurvivalResult)
    return (
        time = copy(r.times),
        surv_treated = copy(r.surv_treated),
        surv_control = copy(r.surv_control),
        survival_diff = copy(r.survival_diff),
        risk_diff = copy(r.risk_diff),
    )
end

function Tables.rows(r::CausalSurvivalResult)
    n = length(r.times)
    out = Vector{NamedTuple{_SURV_COLS, Tuple{_SURV_TYPES...}}}(undef, n)
    @inbounds for i in 1:n
        out[i] = (
            r.times[i], r.surv_treated[i], r.surv_control[i],
            r.survival_diff[i], r.risk_diff[i],
        )
    end
    return out
end

function Base.show(io::IO, r::CausalSurvivalResult)
    t_end = isempty(r.times) ? 0 : last(r.times)
    sd_end = isempty(r.survival_diff) ? NaN : last(r.survival_diff)
    print(
        io, "CausalSurvivalResult(method=:", r.method,
        ", horizon=", t_end,
        ", S1(T)-S0(T)=", round(sd_end; digits = 4),
        ", RMST_diff=", round(r.rmst_diff; digits = 3),
        ", n=", r.n_subjects, ")"
    )
    return nothing
end

function _validate_survival_inputs(
        time::AbstractVector{<:Integer},
        event::AbstractVector{<:Real},
        A::AbstractVector{<:Real}
    )::Tuple{Vector{Int}, Vector{Float64}, Vector{Float64}}
    tv = Int[Int(t) for t in time]
    ev = _to_binary_vector(event, "event")
    Av = _to_binary_vector(A, "A")
    n = length(tv)
    (length(ev) == n && length(Av) == n) ||
        throw(DimensionMismatch("time, event, and A must have equal length"))
    all(>=(1), tv) || throw(ArgumentError("survival times must be positive integers (>= 1)"))
    return tv, ev, Av
end

function _weighted_km_curve(
        tv::Vector{Int},
        ev::Vector{Float64},
        Av::Vector{Float64},
        w::Vector{Float64},
        arm::Float64,
        T_max::Int
    )::Vector{Float64}
    # Discrete-time IP-weighted Kaplan-Meier S^a(t) for t = 1..T_max
    n = length(tv)
    surv = Vector{Float64}(undef, T_max)
    s_cur = 1.0
    @inbounds for t in 1:T_max
        at_risk = 0.0
        events_t = 0.0
        for i in 1:n
            Av[i] == arm || continue
            if tv[i] >= t
                at_risk += w[i]
                if tv[i] == t && ev[i] == 1.0
                    events_t += w[i]
                end
            end
        end
        if at_risk > 0.0
            s_cur *= (1.0 - events_t / at_risk)
        end
        surv[t] = s_cur
    end
    return surv
end

function _expand_person_time_pooled(
        tv::Vector{Int},
        ev::Vector{Float64},
        Av::Vector{Float64},
        w_subj::Vector{Float64},
        T_max::Int,
        time_degree::Int
    )::Tuple{Matrix{Float64}, Vector{Float64}, Vector{Float64}}
    # Matches What If Program 17.2 / 17.3:
    # time runs 0:(min(tv[i], T_max) - 1); y_noevent = 1 - event_it;
    # columns: [1, A, t, ..., t^d, A*t, ..., A*t^d]
    n = length(tv)
    total_rows = 0
    @inbounds for i in 1:n
        total_rows += min(tv[i], T_max)
    end
    p = 2 + 2 * time_degree
    X = Matrix{Float64}(undef, total_rows, p)
    y_noev = Vector{Float64}(undef, total_rows)
    wt = Vector{Float64}(undef, total_rows)
    row = 0
    @inbounds for i in 1:n
        ti_max = min(tv[i], T_max)
        ai = Av[i]
        wi = w_subj[i]
        for k in 0:(ti_max - 1)
            row += 1
            X[row, 1] = 1.0
            X[row, 2] = ai
            kf = Float64(k)
            pow_k = 1.0
            for d in 1:time_degree
                pow_k *= kf
                X[row, 2 + d] = pow_k
                X[row, 2 + time_degree + d] = ai * pow_k
            end
            is_ev = (k == tv[i] - 1 && ev[i] == 1.0) ? 1.0 : 0.0
            y_noev[row] = 1.0 - is_ev
            wt[row] = wi
        end
    end
    return X, y_noev, wt
end

function _predict_pooled_curve(
        beta::Vector{Float64},
        arm::Float64,
        T_max::Int,
        time_degree::Int
    )::Vector{Float64}
    surv = Vector{Float64}(undef, T_max)
    s_cur = 1.0
    @inbounds for k in 0:(T_max - 1)
        eta = beta[1] + beta[2] * arm
        kf = Float64(k)
        pow_k = 1.0
        for d in 1:time_degree
            pow_k *= kf
            eta += beta[2 + d] * pow_k + beta[2 + time_degree + d] * arm * pow_k
        end
        p_noev = _sigmoid(eta)
        s_cur *= p_noev
        surv[k + 1] = s_cur
    end
    return surv
end

function _compute_ipw_surv_weights(
        Av::Vector{Float64},
        Lm::Union{Nothing, Matrix{Float64}},
        stabilized::Bool
    )::Vector{Float64}
    n = length(Av)
    if Lm === nothing || size(Lm, 2) == 0
        return ones(Float64, n)
    end
    XL = _add_intercept(Lm)
    den = _fit_logistic_irls(XL, Av).mu
    if stabilized
        p1 = mean(Av)
        return Float64[Av[i] == 1.0 ? (p1 / den[i]) : ((1.0 - p1) / (1.0 - den[i])) for i in 1:n]
    end
    return Float64[Av[i] == 1.0 ? inv(den[i]) : inv(1.0 - den[i]) for i in 1:n]
end

function _ipw_survival_core(
        tv::Vector{Int},
        ev::Vector{Float64},
        Av::Vector{Float64},
        Lm::Union{Nothing, Matrix{Float64}},
        T_max::Int,
        method::Symbol,
        time_degree::Int,
        stabilized::Bool
    )::Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}}
    w = _compute_ipw_surv_weights(Av, Lm, stabilized)
    if method === :kaplan_meier
        s1 = _weighted_km_curve(tv, ev, Av, w, 1.0, T_max)
        s0 = _weighted_km_curve(tv, ev, Av, w, 0.0, T_max)
        return s1, s0, Float64[]
    elseif method === :pooled_logistic
        X, y_noev, wt = _expand_person_time_pooled(tv, ev, Av, w, T_max, time_degree)
        # Scale time polynomials internally for numerical conditioning, then unscale beta
        p = size(X, 2)
        scales = ones(Float64, p)
        for d in 1:time_degree
            sc = Float64(max(T_max - 1, 1))^d
            scales[2 + d] = sc
            scales[2 + time_degree + d] = sc
        end
        Xs = Matrix{Float64}(undef, size(X, 1), p)
        @inbounds for j in 1:p
            inv_s = inv(scales[j])
            for i in 1:size(X, 1)
                Xs[i, j] = X[i, j] * inv_s
            end
        end
        fit = _fit_logistic_irls(Xs, y_noev, wt)
        beta = Float64[fit.beta[j] / scales[j] for j in 1:p]
        s1 = _predict_pooled_curve(beta, 1.0, T_max, time_degree)
        s0 = _predict_pooled_curve(beta, 0.0, T_max, time_degree)
        return s1, s0, beta
    else
        throw(ArgumentError("method must be :pooled_logistic or :kaplan_meier, got :$method"))
    end
end

"""
    fit_causal_survival_ipw(time, event, A, L = nothing; max_time = nothing,
                            method = :pooled_logistic, time_degree = 2,
                            stabilized = true, n_boot = 0, alpha = 0.05,
                            rng = Xoshiro(42)) -> CausalSurvivalResult

Estimate causal survival curves ``S^{a=1}(t)`` and ``S^{a=0}(t)`` and cumulative risk
differences via IP weighting (Hernán & Robins 2026, Ch. 17, Programs 17.1–17.3).

- `method = :pooled_logistic` (default): fits a weighted discrete-time pooled logistic
  hazard MSM with polynomial time-by-treatment interaction (`time_degree`, default `2`),
  matching Program 17.3 on NHEFS.
- `method = :kaplan_meier`: IP-weighted Kaplan–Meier product-limit survival estimator
  (reduces to standard Kaplan–Meier matching `survival::survfit` when `L === nothing`).
- Optional subject-level nonparametric bootstrap (`n_boot >= 2`) for pointwise CIs.
"""
function fit_causal_survival_ipw(
        time::AbstractVector{<:Integer},
        event::AbstractVector{<:Real},
        A::AbstractVector{<:Real},
        L::Union{Nothing, AbstractMatrix{<:Real}, AbstractVector{<:Real}} = nothing;
        max_time::Union{Nothing, Int} = nothing,
        method::Symbol = :pooled_logistic,
        time_degree::Int = 2,
        stabilized::Bool = true,
        n_boot::Int = 0,
        alpha::Float64 = _DEFAULT_ALPHA,
        rng::AbstractRNG = Xoshiro(42)
    )::CausalSurvivalResult
    tv, ev, Av = _validate_survival_inputs(time, event, A)
    n = length(tv)
    Lm = L === nothing ? nothing : _to_float_matrix(L, "L")
    if Lm !== nothing && size(Lm, 1) != n
        throw(DimensionMismatch("L rows $(size(Lm, 1)) != $n"))
    end
    T_max = max_time === nothing ? maximum(tv) : max_time
    T_max >= 1 || throw(ArgumentError("max_time must be >= 1"))
    time_degree >= 1 || throw(ArgumentError("time_degree must be >= 1"))

    s1, s0, beta = _ipw_survival_core(tv, ev, Av, Lm, T_max, method, time_degree, stabilized)
    sdiff = s1 .- s0
    rdiff = (1.0 .- s1) .- (1.0 .- s0)
    rmst1 = sum(s1)
    rmst0 = sum(s0)

    diff_se = nothing
    diff_lo = nothing
    diff_hi = nothing
    if n_boot >= 2
        bmat = Matrix{Float64}(undef, n_boot, T_max)
        idx = Vector{Int}(undef, n)
        for b in 1:n_boot
            @inbounds for i in 1:n
                idx[i] = rand(rng, 1:n)
            end
            Lb = Lm === nothing ? nothing : Lm[idx, :]
            bs1, bs0, _ = _ipw_survival_core(
                tv[idx], ev[idx], Av[idx], Lb, T_max, method, time_degree, stabilized
            )
            bmat[b, :] .= bs1 .- bs0
        end
        zc = _z_crit(alpha)
        diff_se = Float64[std(view(bmat, :, t)) for t in 1:T_max]
        diff_lo = sdiff .- zc .* diff_se
        diff_hi = sdiff .+ zc .* diff_se
    end

    return CausalSurvivalResult(
        method, collect(1:T_max), s1, s0, sdiff, rdiff, rmst1, rmst0, rmst1 - rmst0,
        diff_se, diff_lo, diff_hi, beta, n, Int(sum(ev))
    )
end

function _gformula_survival_core(
        tv::Vector{Int},
        ev::Vector{Float64},
        Av::Vector{Float64},
        Lm::Matrix{Float64},
        T_max::Int,
        time_degree::Int
    )::Tuple{Vector{Float64}, Vector{Float64}, Vector{Float64}}
    n, p_l = size(Lm)
    total_rows = sum(i -> min(tv[i], T_max), 1:n)
    p_t = 2 + 2 * time_degree
    p = p_t + p_l
    X = Matrix{Float64}(undef, total_rows, p)
    y_noev = Vector{Float64}(undef, total_rows)
    scales = ones(Float64, p)
    for d in 1:time_degree
        sc = Float64(max(T_max - 1, 1))^d
        scales[2 + d] = sc
        scales[2 + time_degree + d] = sc
    end

    row = 0
    @inbounds for i in 1:n
        ti_max = min(tv[i], T_max)
        ai = Av[i]
        for k in 0:(ti_max - 1)
            row += 1
            X[row, 1] = 1.0
            X[row, 2] = ai
            kf = Float64(k)
            pow_k = 1.0
            for d in 1:time_degree
                pow_k *= kf
                X[row, 2 + d] = pow_k / scales[2 + d]
                X[row, 2 + time_degree + d] = (ai * pow_k) / scales[2 + time_degree + d]
            end
            for j in 1:p_l
                X[row, p_t + j] = Lm[i, j]
            end
            is_ev = (k == tv[i] - 1 && ev[i] == 1.0) ? 1.0 : 0.0
            y_noev[row] = 1.0 - is_ev
        end
    end

    fit = _fit_logistic_irls(X, y_noev)
    beta = Float64[fit.beta[j] / scales[j] for j in 1:p]

    # Precompute baseline covariate linear predictor for each subject
    lp_l = Lm * beta[(p_t + 1):p]
    # Precompute time-arm linear predictor for k = 0:(T_max - 1)
    lp_t0 = Vector{Float64}(undef, T_max)
    lp_t1 = Vector{Float64}(undef, T_max)
    @inbounds for k in 0:(T_max - 1)
        kf = Float64(k)
        e0 = beta[1]
        e1 = beta[1] + beta[2]
        pow_k = 1.0
        for d in 1:time_degree
            pow_k *= kf
            e0 += beta[2 + d] * pow_k
            e1 += (beta[2 + d] + beta[2 + time_degree + d]) * pow_k
        end
        lp_t0[k + 1] = e0
        lp_t1[k + 1] = e1
    end

    # Marginalize individual survival curves over empirical L distribution (Program 17.4)
    s0 = zeros(Float64, T_max)
    s1 = zeros(Float64, T_max)
    @inbounds for i in 1:n
        lpi = lp_l[i]
        c0 = 1.0
        c1 = 1.0
        for t in 1:T_max
            c0 *= _sigmoid(lp_t0[t] + lpi)
            c1 *= _sigmoid(lp_t1[t] + lpi)
            s0[t] += c0
            s1[t] += c1
        end
    end
    inv_n = inv(Float64(n))
    s0 .*= inv_n
    s1 .*= inv_n
    return s1, s0, beta
end

"""
    fit_causal_survival_gformula(time, event, A, L; max_time = nothing,
                                 time_degree = 2, n_boot = 0, alpha = 0.05,
                                 rng = Xoshiro(42)) -> CausalSurvivalResult

Estimate causal survival curves ``S^{a=1}(t)`` and ``S^{a=0}(t)`` via the discrete-time
parametric g-formula (standardizing conditional discrete-time hazards over the empirical
baseline covariate distribution `L`; Hernán & Robins 2026, Ch. 17.5, Program 17.4).
"""
function fit_causal_survival_gformula(
        time::AbstractVector{<:Integer},
        event::AbstractVector{<:Real},
        A::AbstractVector{<:Real},
        L::Union{AbstractMatrix{<:Real}, AbstractVector{<:Real}};
        max_time::Union{Nothing, Int} = nothing,
        time_degree::Int = 2,
        n_boot::Int = 0,
        alpha::Float64 = _DEFAULT_ALPHA,
        rng::AbstractRNG = Xoshiro(42)
    )::CausalSurvivalResult
    tv, ev, Av = _validate_survival_inputs(time, event, A)
    Lm = _to_float_matrix(L, "L")
    n = length(tv)
    size(Lm, 1) == n || throw(DimensionMismatch("L rows $(size(Lm, 1)) != $n"))
    T_max = max_time === nothing ? maximum(tv) : max_time
    T_max >= 1 || throw(ArgumentError("max_time must be >= 1"))
    time_degree >= 1 || throw(ArgumentError("time_degree must be >= 1"))

    s1, s0, beta = _gformula_survival_core(tv, ev, Av, Lm, T_max, time_degree)
    sdiff = s1 .- s0
    rdiff = (1.0 .- s1) .- (1.0 .- s0)
    rmst1 = sum(s1)
    rmst0 = sum(s0)

    diff_se = nothing
    diff_lo = nothing
    diff_hi = nothing
    if n_boot >= 2
        bmat = Matrix{Float64}(undef, n_boot, T_max)
        idx = Vector{Int}(undef, n)
        for b in 1:n_boot
            @inbounds for i in 1:n
                idx[i] = rand(rng, 1:n)
            end
            bs1, bs0, _ = _gformula_survival_core(
                tv[idx], ev[idx], Av[idx], Lm[idx, :], T_max, time_degree
            )
            bmat[b, :] .= bs1 .- bs0
        end
        zc = _z_crit(alpha)
        diff_se = Float64[std(view(bmat, :, t)) for t in 1:T_max]
        diff_lo = sdiff .- zc .* diff_se
        diff_hi = sdiff .+ zc .* diff_se
    end

    return CausalSurvivalResult(
        :gformula, collect(1:T_max), s1, s0, sdiff, rdiff, rmst1, rmst0, rmst1 - rmst0,
        diff_se, diff_lo, diff_hi, beta, n, Int(sum(ev))
    )
end

# ------------------------------------------------------------------------------
# Target Trial Emulation & Clone-Censor-Weight (What If Ch. 22)
# ------------------------------------------------------------------------------

"""
    TargetTrialSpec(; name = :target_trial, time_zero = 1, grace_period = 0,
                    horizon = 12, estimand = :clone_censor_weight,
                    sustained = false)

Explicit target trial emulation protocol (Hernán & Robins 2026, Ch. 22) aligning
eligibility, treatment assignment, and start of follow-up at `time_zero`:
- `grace_period::Int`: grace period length ``m \\ge 0`` during which eligible sites/units
  may initiate the intervention under the sustained/grace-period strategy.
- `horizon::Int`: maximum follow-up duration from `time_zero`.
- `estimand::Symbol`: one of `:itt` (intention-to-treat), `:per_protocol` (censor upon
  protocol deviation with IPCW), or `:clone_censor_weight` (clone each eligible unit into
  both protocol arms at `time_zero`, artificially censor upon non-adherence, and reweight by
  time-varying IPCW).
- `sustained::Bool`: if `true`, treated strategy requires sustaining treatment after
  initiation; if `false`, only initiation within `[0, grace_period]` is required.
"""
struct TargetTrialSpec
    name::Symbol
    time_zero::Int
    grace_period::Int
    horizon::Int
    estimand::Symbol
    sustained::Bool

    function TargetTrialSpec(;
            name::Symbol = :target_trial,
            time_zero::Int = 1,
            grace_period::Int = 0,
            horizon::Int = 12,
            estimand::Symbol = :clone_censor_weight,
            sustained::Bool = false
        )
        time_zero >= 1 || throw(ArgumentError("time_zero must be >= 1"))
        grace_period >= 0 || throw(ArgumentError("grace_period must be >= 0"))
        horizon >= 1 || throw(ArgumentError("horizon must be >= 1"))
        grace_period < horizon ||
            throw(ArgumentError("grace_period ($grace_period) must be < horizon ($horizon)"))
        estimand in (:itt, :per_protocol, :clone_censor_weight) ||
            throw(
            ArgumentError(
                "estimand must be :itt, :per_protocol, or :clone_censor_weight, got :$estimand"
            )
        )
        return new(name, time_zero, grace_period, horizon, estimand, sustained)
    end
end

function Base.show(io::IO, s::TargetTrialSpec)
    print(
        io, "TargetTrialSpec(:", s.name, ", estimand=:", s.estimand,
        ", t0=", s.time_zero, ", grace=", s.grace_period, ", horizon=", s.horizon, ")"
    )
    return nothing
end

"""
    TargetTrialResult

Immutable result returned by [`emulate_target_trial`](@ref) containing the protocol
`spec`, emulated survival contrast `survival::CausalSurvivalResult`, eligibility/cloning
counts, artificial censoring count, and IPCW [`WeightDiagnostics`](@ref).
"""
struct TargetTrialResult
    spec::TargetTrialSpec
    survival::CausalSurvivalResult
    n_total::Int
    n_eligible::Int
    n_clones::Int
    n_artificial_censorings::Int
    weight_diagnostics::WeightDiagnostics
end

function Base.show(io::IO, r::TargetTrialResult)
    print(
        io, "TargetTrialResult(:", r.spec.name, ", estimand=:", r.spec.estimand,
        ", eligible=", r.n_eligible, "/", r.n_total,
        ", clones=", r.n_clones,
        ", risk_diff(T)=", round(last(r.survival.risk_diff); digits = 4), ")"
    )
    return nothing
end

"""
    emulate_target_trial(spec::TargetTrialSpec, A_panel, Y_event_panel, L_baseline;
                         eligible = nothing, L_time = nothing, time_degree = 2,
                         truncate = nothing) -> TargetTrialResult

Emulate a target trial specified by [`TargetTrialSpec`](@ref) from discrete-time panel data:
- `A_panel::AbstractMatrix{<:Real}` (`N × T`): binary treatment indicator at each period.
- `Y_event_panel::AbstractMatrix{<:Real}` (`N × T`): binary outcome event indicator
  (absorbing at first `1`).
- `L_baseline::AbstractMatrix{<:Real}` (`N × p`): baseline covariates at `time_zero`.
- `eligible`: optional binary/Bool vector of length `N` selecting eligible units at
  `time_zero` (default: units event-free prior to `time_zero`).
- `L_time`: optional `Vector{Matrix{Float64}}` of length `T` holding time-varying
  covariates for IPCW censoring models (defaults to `L_baseline` repeated).

Implements aligned time-zero eligibility, intention-to-treat (`:itt`), per-protocol with
IPCW (`:per_protocol`), and Hernán & Robins (2026, Ch. 22) **clone–censor–weight**
(`:clone_censor_weight`) for grace-period interventions.
"""
function emulate_target_trial(
        spec::TargetTrialSpec,
        A_panel::AbstractMatrix{<:Real},
        Y_event_panel::AbstractMatrix{<:Real},
        L_baseline::Union{AbstractMatrix{<:Real}, AbstractVector{<:Real}};
        eligible::Union{Nothing, AbstractVector} = nothing,
        L_time::Union{Nothing, AbstractVector{<:AbstractMatrix{<:Real}}} = nothing,
        time_degree::Int = 2,
        truncate::Union{Nothing, Tuple{Real, Real}} = nothing
    )::TargetTrialResult
    Am = _to_float_matrix(A_panel, "A_panel")
    Ym = _to_float_matrix(Y_event_panel, "Y_event_panel")
    Lb = _to_float_matrix(L_baseline, "L_baseline")
    N, T_tot = size(Am)
    size(Ym) == (N, T_tot) || throw(DimensionMismatch("Y_event_panel size != A_panel size"))
    size(Lb, 1) == N || throw(DimensionMismatch("L_baseline rows != $N"))
    t0 = spec.time_zero
    T_max = min(spec.horizon, T_tot - t0 + 1)
    T_max >= 1 || throw(EstimationError("horizon exceeds available panel length from time_zero"))

    # Eligibility check aligned at time_zero (exclude prior events)
    elig_idx = Int[]
    for i in 1:N
        prior_event = t0 > 1 && any(t -> Ym[i, t] == 1.0, 1:(t0 - 1))
        user_ok = eligible === nothing ? true : Bool(eligible[i] != 0)
        if !prior_event && user_ok
            push!(elig_idx, i)
        end
    end
    n_elig = length(elig_idx)
    n_elig >= 4 || throw(EstimationError("fewer than 4 eligible units at time_zero"))

    # Helper to extract per-unit event time and event indicator within [t0, t0 + T_max - 1]
    if spec.estimand === :itt
        tv = Vector{Int}(undef, n_elig)
        ev = Vector{Float64}(undef, n_elig)
        A0 = Vector{Float64}(undef, n_elig)
        for (idx, i) in enumerate(elig_idx)
            A0[idx] = Am[i, t0]
            found = false
            for k in 1:T_max
                if Ym[i, t0 + k - 1] == 1.0
                    tv[idx] = k
                    ev[idx] = 1.0
                    found = true
                    break
                end
            end
            if !found
                tv[idx] = T_max
                ev[idx] = 0.0
            end
        end
        L_sub = Lb[elig_idx, :]
        w = _compute_ipw_surv_weights(A0, L_sub, true)
        w, ntrunc = _truncate_weights(w, truncate)
        surv = fit_causal_survival_ipw(
            tv, ev, A0, L_sub;
            max_time = T_max, method = :pooled_logistic,
            time_degree = time_degree, stabilized = true
        )
        return TargetTrialResult(
            spec, surv, N, n_elig, n_elig, 0, _weight_diagnostics(w, ntrunc)
        )
    end

    # Build person-time table for :per_protocol or :clone_censor_weight
    p_l = L_time === nothing ? size(Lb, 2) : size(L_time[t0], 2)
    # Records: (arm, k_zero_based, event_k, censored_k, orig_i)
    arm_rec = Float64[]
    k_rec = Int[]
    ev_rec = Float64[]
    cens_rec = Float64[]
    cov_rows = Vector{Float64}[]
    clone_ids = Int[]
    n_art_cens = 0
    clone_counter = 0

    for i in elig_idx
        arms = spec.estimand === :clone_censor_weight ? (0, 1) : (Int(Am[i, t0]),)
        for arm_val in arms
            clone_counter += 1
            initiated = false
            for k in 0:(T_max - 1)
                t_cal = t0 + k
                a_cur = Am[i, t_cal] == 1.0
                if a_cur
                    initiated = true
                end
                # Determine artificial censoring at period k
                art_cens = if arm_val == 0
                    # Control strategy: never treat -> censor upon first initiation
                    a_cur
                else
                    # Treated strategy: initiate within grace_period [0, m], optionally sustain
                    if !initiated && k == spec.grace_period
                        true
                    elseif spec.sustained && initiated && !a_cur
                        true
                    else
                        false
                    end
                end
                row_l = L_time === nothing ? collect(Float64, Lb[i, :]) :
                    collect(Float64, L_time[t_cal][i, :])
                push!(clone_ids, clone_counter)
                push!(arm_rec, Float64(arm_val))
                push!(k_rec, k)
                push!(cov_rows, row_l)
                if art_cens
                    n_art_cens += 1
                    push!(cens_rec, 1.0)
                    push!(ev_rec, 0.0)
                    break
                else
                    push!(cens_rec, 0.0)
                    ev_now = Ym[i, t_cal] == 1.0 ? 1.0 : 0.0
                    push!(ev_rec, ev_now)
                    ev_now == 1.0 && break
                end
            end
        end
    end

    M = length(arm_rec)
    M >= 4 || throw(EstimationError("insufficient clone-time observations ($M)"))

    # Estimate time-varying probability of remaining uncensored P(C_k = 0 | arm, k, L_k)
    # separately by arm (or pooled with arm interaction) for IPCW
    t_scale = Float64(max(T_max - 1, 1))
    Xc_den = Matrix{Float64}(undef, M, 3 + p_l)
    Xc_num = Matrix{Float64}(undef, M, 3)
    @inbounds for r in 1:M
        kf = Float64(k_rec[r]) / t_scale
        Xc_num[r, 1] = 1.0
        Xc_num[r, 2] = arm_rec[r]
        Xc_num[r, 3] = kf
        Xc_den[r, 1] = 1.0
        Xc_den[r, 2] = arm_rec[r]
        Xc_den[r, 3] = kf
        for j in 1:p_l
            Xc_den[r, 3 + j] = cov_rows[r][j]
        end
    end
    uncens_y = 1.0 .- cens_rec
    p_den = any(==(1.0), cens_rec) ? _fit_logistic_irls(Xc_den, uncens_y).mu : ones(Float64, M)
    p_num = any(==(1.0), cens_rec) ? _fit_logistic_irls(Xc_num, uncens_y).mu : ones(Float64, M)

    # Cumulative stabilised IPCW per clone trajectory
    w_row = Vector{Float64}(undef, M)
    cur_clone = -1
    cum_w = 1.0
    @inbounds for r in 1:M
        if clone_ids[r] != cur_clone
            cur_clone = clone_ids[r]
            cum_w = 1.0
        end
        if cens_rec[r] == 1.0
            w_row[r] = 0.0
        else
            cum_w *= p_num[r] / max(p_den[r], 1.0e-6)
            w_row[r] = cum_w
        end
    end
    w_row, ntrunc = _truncate_weights(w_row, truncate)
    w_diag = _weight_diagnostics(w_row, ntrunc)

    # Fit weighted pooled logistic hazard model on uncensored clone-time rows
    keep = Int[r for r in 1:M if cens_rec[r] == 0.0]
    Mk = length(keep)
    p_h = 2 + 2 * time_degree
    Xh = Matrix{Float64}(undef, Mk, p_h)
    yh = Vector{Float64}(undef, Mk)
    wh = Vector{Float64}(undef, Mk)
    scales = ones(Float64, p_h)
    for d in 1:time_degree
        sc = t_scale^d
        scales[2 + d] = sc
        scales[2 + time_degree + d] = sc
    end
    @inbounds for (row, r) in enumerate(keep)
        ai = arm_rec[r]
        kf = Float64(k_rec[r])
        Xh[row, 1] = 1.0
        Xh[row, 2] = ai
        pow_k = 1.0
        for d in 1:time_degree
            pow_k *= kf
            Xh[row, 2 + d] = pow_k / scales[2 + d]
            Xh[row, 2 + time_degree + d] = (ai * pow_k) / scales[2 + time_degree + d]
        end
        yh[row] = 1.0 - ev_rec[r]
        wh[row] = w_row[r]
    end

    hfit = _fit_logistic_irls(Xh, yh, wh)
    beta = Float64[hfit.beta[j] / scales[j] for j in 1:p_h]
    s1 = _predict_pooled_curve(beta, 1.0, T_max, time_degree)
    s0 = _predict_pooled_curve(beta, 0.0, T_max, time_degree)
    sdiff = s1 .- s0
    rdiff = (1.0 .- s1) .- (1.0 .- s0)
    surv = CausalSurvivalResult(
        spec.estimand, collect(1:T_max), s1, s0, sdiff, rdiff,
        sum(s1), sum(s0), sum(s1) - sum(s0),
        nothing, nothing, nothing, beta, n_elig, Int(sum(ev_rec))
    )
    return TargetTrialResult(spec, surv, N, n_elig, clone_counter, n_art_cens, w_diag)
end
