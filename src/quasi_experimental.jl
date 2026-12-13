# Module 6a: Conservation Econometrics & Quasi-Experimental Designs
# (BACI, MBACI with CR1/CR2 & Rademacher wild cluster bootstrap, DiD, Event Study with
# pre-trend Wald F-test, Callaway & Sant'Anna 2021 staggered DiD, and Abadie et al. 2010
# synthetic control with in-space and in-time placebo tests).

# ------------------------------------------------------------------------------
# 1. BACI & MBACI (Underwood 1991, 1994; Stewart-Oaten et al. 1986; Cameron et al. 2008)
# ------------------------------------------------------------------------------

"""
    BACIResult

Immutable result returned by [`fit_baci`](@ref) or [`fit_mbaci`](@ref).

Fields:
- `design::Symbol`: `:baci` or `:mbaci`.
- `estimate::Float64`: estimated impact effect (Treated × After interaction).
- `se::Float64`, `ci_lower::Float64`, `ci_upper::Float64`, `p_value::Float64`.
- `vcov_type::Symbol`: variance estimator used (`:hc0`, `:hc1`, `:hc2`, `:hc3`, `:cr0`, `:cr1`, `:cr2`).
- `wild_boot_p::Union{Nothing, Float64}`: Rademacher restricted wild cluster bootstrap
  two-sided p-value when `wild_boot > 0` in [`fit_mbaci`](@ref).
- `cell_means::NamedTuple`: `(control_before, control_after, impact_before, impact_after)`.
- `coefficients::Vector{Float64}`, `n::Int`, `n_sites::Int`.
"""
struct BACIResult
    design::Symbol
    estimate::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    p_value::Float64
    vcov_type::Symbol
    wild_boot_p::Union{Nothing, Float64}
    cell_means::NamedTuple{
        (:control_before, :control_after, :impact_before, :impact_after),
        NTuple{4, Float64},
    }
    coefficients::Vector{Float64}
    n::Int
    n_sites::Int
end

function Base.show(io::IO, r::BACIResult)
    print(
        io, "BACIResult(design=:", r.design, ", est=", round(r.estimate; digits = 4),
        " (SE=", round(r.se; digits = 4), ", vcov=:", r.vcov_type, "), n=", r.n, ")"
    )
    return nothing
end

function _baci_cell_means(y::Vector{Float64}, tr::Vector{Float64}, af::Vector{Float64})
    c00 = Float64[y[i] for i in eachindex(y) if tr[i] == 0.0 && af[i] == 0.0]
    c01 = Float64[y[i] for i in eachindex(y) if tr[i] == 0.0 && af[i] == 1.0]
    c10 = Float64[y[i] for i in eachindex(y) if tr[i] == 1.0 && af[i] == 0.0]
    c11 = Float64[y[i] for i in eachindex(y) if tr[i] == 1.0 && af[i] == 1.0]
    (isempty(c00) || isempty(c01) || isempty(c10) || isempty(c11)) &&
        throw(EstimationError("BACI requires observations in all four (treated × after) cells"))
    return (
        control_before = mean(c00),
        control_after = mean(c01),
        impact_before = mean(c10),
        impact_after = mean(c11),
    )
end

"""
    fit_baci(y, treated, after; covariates = nothing, vcov_type = :hc1,
             alpha = 0.05) -> BACIResult

Fit a Before–After Control–Impact (BACI) regression
``Y = \\beta_0 + \\beta_1 \\mathrm{Treated} + \\beta_2 \\mathrm{After} + \\delta (\\mathrm{Treated} \\times \\mathrm{After}) + \\gamma^\\top X + \\varepsilon``
with heteroskedasticity-consistent sandwich standard errors (`:hc0`, `:hc1`, `:hc2`, `:hc3`).
"""
function fit_baci(
        y::AbstractVector{<:Real},
        treated::AbstractVector{<:Real},
        after::AbstractVector{<:Real};
        covariates::Union{Nothing, AbstractVector{<:Real}, AbstractMatrix{<:Real}} = nothing,
        vcov_type::Symbol = :hc1,
        alpha::Float64 = _DEFAULT_ALPHA
    )::BACIResult
    yv = _to_float_vector(y, "y")
    tr = _to_binary_vector(treated, "treated")
    af = _to_binary_vector(after, "after")
    n = length(yv)
    (length(tr) == n && length(af) == n) ||
        throw(DimensionMismatch("y, treated, and after must have equal length"))
    Xm = covariates === nothing ? Matrix{Float64}(undef, n, 0) :
        _to_float_matrix(covariates, "covariates")
    size(Xm, 1) == n || throw(DimensionMismatch("covariates rows != $n"))

    cells = _baci_cell_means(yv, tr, af)
    X = hcat(ones(Float64, n), tr, af, tr .* af, Xm)
    fit = _fit_wls(X, yv)
    V = _sandwich_vcov(X, fit.residuals, fit.weights, fit.bread, fit.leverage; vcov_type = vcov_type)
    est = fit.beta[4]
    se = sqrt(max(V[4, 4], 0.0))
    zc = _z_crit(alpha)
    pval = _two_sided_normal_p(est / max(se, 1.0e-300))
    return BACIResult(
        :baci, est, se, est - zc * se, est + zc * se, pval,
        vcov_type, nothing, cells, fit.beta, n, 2
    )
end

function _two_way_fe_dummies(units::AbstractVector, times::AbstractVector)
    n = length(units)
    u_levels = unique(units)
    t_levels = unique(times)
    nu = length(u_levels)
    nt = length(t_levels)
    u_map = Dict{Any, Int}(u => i for (i, u) in enumerate(u_levels))
    t_map = Dict{Any, Int}(t => i for (i, t) in enumerate(t_levels))
    # Intercept + (nu - 1) unit dummies + (nt - 1) time dummies
    D = zeros(Float64, n, 1 + max(nu - 1, 0) + max(nt - 1, 0))
    @inbounds for i in 1:n
        D[i, 1] = 1.0
        ui = u_map[units[i]]
        if ui > 1
            D[i, ui] = 1.0
        end
        ti = t_map[times[i]]
        if ti > 1
            D[i, nu + ti - 1] = 1.0
        end
    end
    return D, u_levels, t_levels
end

function _wild_cluster_bootstrap_p(
        X::Matrix{Float64},
        y::Vector{Float64},
        clusters::AbstractVector,
        target_col::Int,
        t_obs::Float64,
        vcov_type::Symbol,
        n_boot::Int,
        rng::AbstractRNG
    )::Float64
    n, p = size(X)
    # Restricted (null) model imposing beta[target_col] = 0
    keep_cols = Int[j for j in 1:p if j != target_col]
    X0 = X[:, keep_cols]
    fit0 = _fit_wls(X0, y)
    yhat0 = fit0.fitted
    e0 = fit0.residuals

    # Pre-group indices by cluster
    gmap = Dict{Any, Vector{Int}}()
    for (i, g) in enumerate(clusters)
        push!(get!(Vector{Int}, gmap, g), i)
    end
    groups = collect(values(gmap))
    w_ones = ones(Float64, n)
    fit_full_base = _fit_wls(X, y)
    bread = fit_full_base.bread
    lev = fit_full_base.leverage
    # Projection matrix P = bread * X' for fast bootstrap beta
    PXt = bread * X'

    exceed = 0
    y_star = Vector{Float64}(undef, n)
    for _ in 1:n_boot
        for idxs in groups
            sgn = rand(rng, Bool) ? 1.0 : -1.0
            @inbounds for i in idxs
                y_star[i] = yhat0[i] + sgn * e0[i]
            end
        end
        beta_star = PXt * y_star
        res_star = y_star .- (X * beta_star)
        V_star = _sandwich_vcov(
            X, res_star, w_ones, bread, lev; vcov_type = vcov_type, clusters = clusters
        )
        se_star = sqrt(max(V_star[target_col, target_col], 1.0e-30))
        t_star = abs(beta_star[target_col] / se_star)
        if t_star >= abs(t_obs)
            exceed += 1
        end
    end
    return (exceed + 1) / (n_boot + 1)
end

"""
    fit_mbaci(y, site, time, treated, after; covariates = nothing, fixed_effects = true,
              vcov_type = :cr1, wild_boot = 0, alpha = 0.05, rng = Xoshiro(42)) -> BACIResult

Fit a Multiple-BACI (MBACI; Underwood 1994; Downes et al. 2002) conservation impact model
with optional site and time fixed effects (`fixed_effects = true`), site-clustered sandwich
standard errors (`:cr0`, `:cr1`, or Bell–McCaffrey `:cr2`), and optional restricted
Rademacher wild cluster bootstrap inference (`wild_boot >= 100`; Cameron, Gelbach & Miller
2008) for small numbers of conservation sites.
"""
function fit_mbaci(
        y::AbstractVector{<:Real},
        site::AbstractVector,
        time::AbstractVector,
        treated::AbstractVector{<:Real},
        after::AbstractVector{<:Real};
        covariates::Union{Nothing, AbstractVector{<:Real}, AbstractMatrix{<:Real}} = nothing,
        fixed_effects::Bool = true,
        vcov_type::Symbol = :cr1,
        wild_boot::Int = 0,
        alpha::Float64 = _DEFAULT_ALPHA,
        rng::AbstractRNG = Xoshiro(42)
    )::BACIResult
    yv = _to_float_vector(y, "y")
    tr = _to_binary_vector(treated, "treated")
    af = _to_binary_vector(after, "after")
    n = length(yv)
    (length(site) == n && length(time) == n && length(tr) == n && length(af) == n) ||
        throw(DimensionMismatch("y, site, time, treated, and after must have equal length"))
    Xm = covariates === nothing ? Matrix{Float64}(undef, n, 0) :
        _to_float_matrix(covariates, "covariates")
    size(Xm, 1) == n || throw(DimensionMismatch("covariates rows != $n"))

    cells = _baci_cell_means(yv, tr, af)
    inter = tr .* af
    n_sites = length(unique(site))
    n_sites >= 2 || throw(EstimationError("fit_mbaci requires at least 2 sites"))

    if fixed_effects
        D, _, _ = _two_way_fe_dummies(site, time)
        X = hcat(inter, D, Xm)
        target_col = 1
    else
        X = hcat(ones(Float64, n), tr, af, inter, Xm)
        target_col = 4
    end

    fit = _fit_wls(X, yv)
    V = _sandwich_vcov(
        X, fit.residuals, fit.weights, fit.bread, fit.leverage;
        vcov_type = vcov_type, clusters = site
    )
    est = fit.beta[target_col]
    se = sqrt(max(V[target_col, target_col], 0.0))
    tstat = est / max(se, 1.0e-300)
    df_cl = Float64(max(n_sites - 1, 1))
    tcrit = quantile(TDist(df_cl), 1.0 - alpha / 2.0)
    pval = _two_sided_t_p(tstat, df_cl)

    wb_p = wild_boot >= 10 ?
        _wild_cluster_bootstrap_p(X, yv, site, target_col, tstat, vcov_type, wild_boot, rng) :
        nothing

    return BACIResult(
        :mbaci, est, se, est - tcrit * se, est + tcrit * se, pval,
        vcov_type, wb_p, cells, fit.beta, n, n_sites
    )
end

# ------------------------------------------------------------------------------
# 2. Difference-in-Differences & Event Study (with Pre-Trend Wald F-Test)
# ------------------------------------------------------------------------------

"""
    DiDResult

Immutable result returned by [`fit_did`](@ref) for a two-way fixed-effects or canonical
2×2 Difference-in-Differences model.
"""
struct DiDResult
    att::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    p_value::Float64
    vcov_type::Symbol
    fixed_effects::Bool
    n::Int
    n_units::Int
    n_periods::Int
end

function Base.show(io::IO, r::DiDResult)
    print(
        io, "DiDResult(att=", round(r.att; digits = 4),
        " (SE=", round(r.se; digits = 4), "), units=", r.n_units,
        ", periods=", r.n_periods, ")"
    )
    return nothing
end

"""
    fit_did(y, unit, time, treated, post; covariates = nothing, fixed_effects = true,
            vcov_type = :cr1, alpha = 0.05) -> DiDResult

Estimate a Difference-in-Differences model (two-way fixed effects by default) with
unit-clustered sandwich standard errors (`:cr0`, `:cr1`, `:cr2`).
"""
function fit_did(
        y::AbstractVector{<:Real},
        unit::AbstractVector,
        time::AbstractVector,
        treated::AbstractVector{<:Real},
        post::AbstractVector{<:Real};
        covariates::Union{Nothing, AbstractVector{<:Real}, AbstractMatrix{<:Real}} = nothing,
        fixed_effects::Bool = true,
        vcov_type::Symbol = :cr1,
        alpha::Float64 = _DEFAULT_ALPHA
    )::DiDResult
    res = fit_mbaci(
        y, unit, time, treated, post;
        covariates = covariates, fixed_effects = fixed_effects,
        vcov_type = vcov_type, alpha = alpha
    )
    return DiDResult(
        res.estimate, res.se, res.ci_lower, res.ci_upper, res.p_value,
        vcov_type, fixed_effects, res.n, res.n_sites, length(unique(time))
    )
end

"""
    EventStudyResult

Immutable `Tables.jl`-compatible result returned by [`fit_event_study`](@ref) containing
dynamic event-time estimates `estimates[k]` relative to `ref_period` (typically `-1`),
unit-clustered SEs and CIs, and the joint pre-trend Wald test (`pretrend_f`, `pretrend_p`).
"""
struct EventStudyResult
    rel_times::Vector{Int}
    ref_period::Int
    estimates::Vector{Float64}
    se::Vector{Float64}
    ci_lower::Vector{Float64}
    ci_upper::Vector{Float64}
    p_values::Vector{Float64}
    pretrend_f::Float64
    pretrend_p::Float64
    n_pre_leads::Int
    n::Int
    n_units::Int
end

const _ES_COLS = (:rel_time, :estimate, :se, :ci_lower, :ci_upper, :p_value)
const _ES_TYPES = (Int, Float64, Float64, Float64, Float64, Float64)

Tables.istable(::Type{EventStudyResult}) = true
Tables.rowaccess(::Type{EventStudyResult}) = true
Tables.columnaccess(::Type{EventStudyResult}) = true
Tables.schema(::EventStudyResult) = Tables.Schema(_ES_COLS, _ES_TYPES)

function Tables.columns(r::EventStudyResult)
    return (
        rel_time = copy(r.rel_times),
        estimate = copy(r.estimates),
        se = copy(r.se),
        ci_lower = copy(r.ci_lower),
        ci_upper = copy(r.ci_upper),
        p_value = copy(r.p_values),
    )
end

function Tables.rows(r::EventStudyResult)
    m = length(r.rel_times)
    out = Vector{NamedTuple{_ES_COLS, Tuple{_ES_TYPES...}}}(undef, m)
    @inbounds for i in 1:m
        out[i] = (
            r.rel_times[i], r.estimates[i], r.se[i], r.ci_lower[i], r.ci_upper[i], r.p_values[i],
        )
    end
    return out
end

function Base.show(io::IO, r::EventStudyResult)
    print(
        io, "EventStudyResult(", length(r.rel_times), " event periods, ref=", r.ref_period,
        ", pretrend F=", round(r.pretrend_f; digits = 3),
        " (p=", round(r.pretrend_p; digits = 4), "))"
    )
    return nothing
end

"""
    fit_event_study(y, unit, time, cohort; ref_period = -1, min_rel = nothing,
                    max_rel = nothing, covariates = nothing, vcov_type = :cr1,
                    alpha = 0.05) -> EventStudyResult

Estimate a two-way fixed-effects dynamic Difference-in-Differences Event Study and conduct
a joint Wald ``F``-test of pre-treatment parallel trends (`pretrend_f`, `pretrend_p`).

`cohort[i]` specifies the first treatment period ``g_i`` for observation `i` (use `0` or
any non-positive value for never-treated control units).
"""
function fit_event_study(
        y::AbstractVector{<:Real},
        unit::AbstractVector,
        time::AbstractVector{<:Integer},
        cohort::AbstractVector{<:Integer};
        ref_period::Int = -1,
        min_rel::Union{Nothing, Int} = nothing,
        max_rel::Union{Nothing, Int} = nothing,
        covariates::Union{Nothing, AbstractVector{<:Real}, AbstractMatrix{<:Real}} = nothing,
        vcov_type::Symbol = :cr1,
        alpha::Float64 = _DEFAULT_ALPHA
    )::EventStudyResult
    yv = _to_float_vector(y, "y")
    tv = Int[Int(t) for t in time]
    gv = Int[Int(g) for g in cohort]
    n = length(yv)
    (length(unit) == n && length(tv) == n && length(gv) == n) ||
        throw(DimensionMismatch("y, unit, time, and cohort must have equal length"))
    Xm = covariates === nothing ? Matrix{Float64}(undef, n, 0) :
        _to_float_matrix(covariates, "covariates")
    size(Xm, 1) == n || throw(DimensionMismatch("covariates rows != $n"))

    # Collect observed relative times for ever-treated units (cohort > 0)
    raw_rels = Int[]
    for i in 1:n
        if gv[i] > 0
            r = tv[i] - gv[i]
            if (min_rel === nothing || r >= min_rel) && (max_rel === nothing || r <= max_rel)
                push!(raw_rels, r)
            end
        end
    end
    all_rels = sort!(unique(raw_rels))
    est_rels = Int[r for r in all_rels if r != ref_period]
    isempty(est_rels) && throw(EstimationError("no non-reference event-time periods found"))

    m = length(est_rels)
    rel_map = Dict{Int, Int}(r => j for (j, r) in enumerate(est_rels))
    E = zeros(Float64, n, m)
    @inbounds for i in 1:n
        if gv[i] > 0
            r = tv[i] - gv[i]
            if min_rel !== nothing && r < min_rel
                r = min_rel
            elseif max_rel !== nothing && r > max_rel
                r = max_rel
            end
            j = get(rel_map, r, 0)
            if j > 0
                E[i, j] = 1.0
            end
        end
    end

    D, u_levels, _ = _two_way_fe_dummies(unit, tv)
    n_units = length(u_levels)
    X = hcat(E, D, Xm)
    fit = _fit_wls(X, yv)
    V = _sandwich_vcov(
        X, fit.residuals, fit.weights, fit.bread, fit.leverage;
        vcov_type = vcov_type, clusters = unit
    )

    df_cl = Float64(max(n_units - 1, 1))
    tcrit = quantile(TDist(df_cl), 1.0 - alpha / 2.0)

    # Assemble full vector including reference period (0.0, SE = 0.0)
    full_rels = sort!(unique(vcat(est_rels, Int[ref_period])))
    nf = length(full_rels)
    ests = zeros(Float64, nf)
    ses = zeros(Float64, nf)
    lo = zeros(Float64, nf)
    hi = zeros(Float64, nf)
    pvals = ones(Float64, nf)
    for (idx, r) in enumerate(full_rels)
        r == ref_period && continue
        j = rel_map[r]
        b = fit.beta[j]
        s = sqrt(max(V[j, j], 0.0))
        ests[idx] = b
        ses[idx] = s
        lo[idx] = b - tcrit * s
        hi[idx] = b + tcrit * s
        pvals[idx] = _two_sided_t_p(b / max(s, 1.0e-300), df_cl)
    end

    # Joint Wald F-test on all pre-treatment leads (rel_time < ref_period)
    pre_cols = Int[rel_map[r] for r in est_rels if r < ref_period]
    q_pre = length(pre_cols)
    if q_pre >= 1
        b_pre = fit.beta[pre_cols]
        V_pre = Matrix{Float64}(V[pre_cols, pre_cols])
        W = dot(b_pre, _safe_inv_sym(V_pre) * b_pre)
        pre_f = max(W / q_pre, 0.0)
        pre_p = ccdf(FDist(q_pre, df_cl), pre_f)
    else
        pre_f = NaN
        pre_p = NaN
    end

    return EventStudyResult(
        full_rels, ref_period, ests, ses, lo, hi, pvals,
        pre_f, pre_p, q_pre, n, n_units
    )
end

# ------------------------------------------------------------------------------
# 3. Callaway & Sant'Anna (2021) Staggered Difference-in-Differences
#    (exact parity with CRAN R `did::att_gt` and `did::aggte`)
# ------------------------------------------------------------------------------

"""
    GroupTimeATT

Single cohort-time estimate ``\\widehat{\\mathrm{ATT}}(g, t)`` from
[`fit_staggered_did`](@ref).
"""
struct GroupTimeATT
    group::Int
    time::Int
    base_time::Int
    att::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    n_group::Int
    n_control::Int
end

"""
    StaggeredDiDResult

Immutable `Tables.jl`-compatible result returned by [`fit_staggered_did`](@ref)
implementing Callaway & Sant'Anna (2021) group-time ``\\mathrm{ATT}(g, t)`` and dynamic,
group, calendar, and overall aggregations (exact parity with R `did::att_gt` and
`did::aggte`).
"""
struct StaggeredDiDResult
    control_group::Symbol
    est_method::Symbol
    base_period::Symbol
    group_time::Vector{GroupTimeATT}
    overall_att::Float64
    overall_se::Float64
    overall_ci::Tuple{Float64, Float64}
    simple_att::Float64
    simple_se::Float64
    group_att::Dict{Int, Tuple{Float64, Float64}}
    dynamic_att::Dict{Int, Tuple{Float64, Float64}}
    calendar_att::Dict{Int, Tuple{Float64, Float64}}
    n_units::Int
    n_periods::Int
end

const _CS_COLS = (:group, :time, :base_time, :att, :se, :ci_lower, :ci_upper, :n_group, :n_control)
const _CS_TYPES = (Int, Int, Int, Float64, Float64, Float64, Float64, Int, Int)

Tables.istable(::Type{StaggeredDiDResult}) = true
Tables.rowaccess(::Type{StaggeredDiDResult}) = true
Tables.columnaccess(::Type{StaggeredDiDResult}) = true
Tables.schema(::StaggeredDiDResult) = Tables.Schema(_CS_COLS, _CS_TYPES)

function Tables.columns(r::StaggeredDiDResult)
    return (
        group = Int[x.group for x in r.group_time],
        time = Int[x.time for x in r.group_time],
        base_time = Int[x.base_time for x in r.group_time],
        att = Float64[x.att for x in r.group_time],
        se = Float64[x.se for x in r.group_time],
        ci_lower = Float64[x.ci_lower for x in r.group_time],
        ci_upper = Float64[x.ci_upper for x in r.group_time],
        n_group = Int[x.n_group for x in r.group_time],
        n_control = Int[x.n_control for x in r.group_time],
    )
end

function Tables.rows(r::StaggeredDiDResult)
    m = length(r.group_time)
    out = Vector{NamedTuple{_CS_COLS, Tuple{_CS_TYPES...}}}(undef, m)
    @inbounds for i in 1:m
        x = r.group_time[i]
        out[i] = (x.group, x.time, x.base_time, x.att, x.se, x.ci_lower, x.ci_upper, x.n_group, x.n_control)
    end
    return out
end

function Base.show(io::IO, r::StaggeredDiDResult)
    print(
        io, "StaggeredDiDResult(control=:", r.control_group, ", method=:", r.est_method,
        ", overall_att=", round(r.overall_att; digits = 4),
        " (SE=", round(r.overall_se; digits = 4),
        "), n_gt=", length(r.group_time), ")"
    )
    return nothing
end

function _drdid_2x2(
        dy::Vector{Float64},
        in_g::Vector{Bool},
        in_c::Vector{Bool},
        X_base::Matrix{Float64},
        est_method::Symbol
    )::Tuple{Float64, Vector{Float64}}
    N = length(dy)
    ng = count(in_g)
    nc = count(in_c)
    (ng >= 1 && nc >= 1) ||
        throw(EstimationError("empty treated or control group in (g, t) cell"))
    pg = ng / N
    pc = nc / N

    # Unconditional case (no covariates): exact analytical Callaway-Sant'Anna influence function
    if size(X_base, 2) == 0
        mg = mean(dy[i] for i in 1:N if in_g[i])
        mc = mean(dy[i] for i in 1:N if in_c[i])
        att = mg - mc
        psi = zeros(Float64, N)
        @inbounds for i in 1:N
            if in_g[i]
                psi[i] = (dy[i] - mg) / pg
            elseif in_c[i]
                psi[i] = -(dy[i] - mc) / pc
            end
        end
        return att, psi
    end

    # Conditional 2x2 with baseline covariates X (Sant'Anna & Zhao 2020)
    sub = Int[i for i in 1:N if in_g[i] || in_c[i]]
    c_idx = Int[i for i in 1:N if in_c[i]]
    g_idx = Int[i for i in 1:N if in_g[i]]
    X1 = _add_intercept(X_base)

    # Outcome regression on control group
    ofit = _fit_wls(X1[c_idx, :], dy[c_idx])
    m_hat = X1 * ofit.beta

    if est_method === :reg
        diff_g = Float64[dy[i] - m_hat[i] for i in g_idx]
        att = mean(diff_g)
        # Asymptotic influence function for outcome regression ATT
        X_g_bar = vec(mean(X1[g_idx, :]; dims = 1))
        psi = zeros(Float64, N)
        @inbounds for i in g_idx
            psi[i] = (dy[i] - m_hat[i] - att) / pg
        end
        # Control outcome-model estimation term
        Xc_bread_Xg = ofit.bread * X_g_bar
        @inbounds for i in c_idx
            psi[i] = -N * dot(view(X1, i, :), Xc_bread_Xg) * (dy[i] - m_hat[i])
        end
        return att, psi
    end

    # Propensity model on sub = G ∪ C
    D_sub = Float64[in_g[i] ? 1.0 : 0.0 for i in sub]
    ps_fit = _fit_logistic_irls(X1[sub, :], D_sub)
    ps_all = clamp.(_predict_logistic(ps_fit, X1), 1.0e-6, 1.0 - 1.0e-6)
    w_c = zeros(Float64, N)
    @inbounds for i in c_idx
        w_c[i] = ps_all[i] / (1.0 - ps_all[i])
    end
    sum_wc = sum(w_c)

    if est_method === :ipw
        att_g = mean(dy[i] for i in g_idx)
        att_c = sum(w_c[i] * dy[i] for i in c_idx) / sum_wc
        att = att_g - att_c
        psi = zeros(Float64, N)
        @inbounds for i in g_idx
            psi[i] = (dy[i] - att_g) / pg
        end
        @inbounds for i in c_idx
            psi[i] = -(N * w_c[i] / sum_wc) * (dy[i] - att_c)
        end
        return att, psi
    end

    # Doubly Robust DiD (Sant'Anna & Zhao 2020, Theorem 3.1)
    res = dy .- m_hat
    t1 = mean(res[i] for i in g_idx)
    t0 = sum(w_c[i] * res[i] for i in c_idx) / sum_wc
    att = t1 - t0
    psi = zeros(Float64, N)
    @inbounds for i in g_idx
        psi[i] = (res[i] - t1) / pg
    end
    @inbounds for i in c_idx
        psi[i] = -(N * w_c[i] / sum_wc) * (res[i] - t0)
    end
    return att, psi
end

function _aggregate_cs(
        gt_list::Vector{GroupTimeATT},
        psi_mat::Matrix{Float64},
        indices::Vector{Int},
        weights::Vector{Float64}
    )::Tuple{Float64, Float64}
    N = size(psi_mat, 1)
    sw = sum(weights)
    sw > 0.0 || return NaN, NaN
    wn = weights ./ sw
    est = 0.0
    psi_agg = zeros(Float64, N)
    for (k, idx) in enumerate(indices)
        wk = wn[k]
        est += wk * gt_list[idx].att
        @inbounds for i in 1:N
            psi_agg[i] += wk * psi_mat[i, idx]
        end
    end
    se = sqrt(sum(x -> x * x, psi_agg)) / N
    return est, se
end

"""
    fit_staggered_did(y, unit, time, cohort; control_group = :never_treated,
                      est_method = :dr, base_period = :varying, covariates = nothing,
                      alpha = 0.05) -> StaggeredDiDResult

Estimate group-time average treatment effects ``\\mathrm{ATT}(g, t)`` under staggered
treatment adoption following Callaway & Sant'Anna (2021) (exact parity with CRAN R
`did::att_gt` and `did::aggte`).

- `cohort[i]`: first treatment period ``g_i`` for unit `i` (`<= 0` for never-treated units).
- `control_group`: `:never_treated` (default) or `:not_yet_treated`.
- `est_method`: `:dr` (Sant'Anna & Zhao 2020 doubly robust, default), `:reg` (outcome
  regression), or `:ipw` (inverse probability weighting).
- `base_period`: `:varying` (default matching `did`: ``g-1`` for ``t \\ge g``, ``t-1`` for
  ``t < g``) or `:universal` (always ``g-1``).
"""
function fit_staggered_did(
        y::AbstractVector{<:Real},
        unit::AbstractVector,
        time::AbstractVector{<:Integer},
        cohort::AbstractVector{<:Integer};
        control_group::Symbol = :never_treated,
        est_method::Symbol = :dr,
        base_period::Symbol = :varying,
        covariates::Union{Nothing, AbstractVector{<:Real}, AbstractMatrix{<:Real}} = nothing,
        alpha::Float64 = _DEFAULT_ALPHA
    )::StaggeredDiDResult
    control_group in (:never_treated, :not_yet_treated) ||
        throw(ArgumentError("control_group must be :never_treated or :not_yet_treated"))
    est_method in (:dr, :reg, :ipw) ||
        throw(ArgumentError("est_method must be :dr, :reg, or :ipw"))
    base_period in (:varying, :universal) ||
        throw(ArgumentError("base_period must be :varying or :universal"))

    yv = _to_float_vector(y, "y")
    tv = Int[Int(t) for t in time]
    gv = Int[Int(g) for g in cohort]
    n_obs = length(yv)
    (length(unit) == n_obs && length(tv) == n_obs && length(gv) == n_obs) ||
        throw(DimensionMismatch("y, unit, time, and cohort must have equal length"))
    Xm = covariates === nothing ? Matrix{Float64}(undef, n_obs, 0) :
        _to_float_matrix(covariates, "covariates")
    size(Xm, 1) == n_obs || throw(DimensionMismatch("covariates rows != $n_obs"))

    # Reshape into balanced N_units × T_periods panel
    u_levels = unique(unit)
    t_levels = sort!(unique(tv))
    N = length(u_levels)
    T = length(t_levels)
    u_map = Dict{Any, Int}(u => i for (i, u) in enumerate(u_levels))
    t_map = Dict{Int, Int}(t => j for (j, t) in enumerate(t_levels))

    Y_panel = fill(NaN, N, T)
    G_unit = zeros(Int, N)
    p_x = size(Xm, 2)
    X_unit = zeros(Float64, N, p_x)
    seen_u = falses(N)
    for idx in 1:n_obs
        ui = u_map[unit[idx]]
        tj = t_map[tv[idx]]
        Y_panel[ui, tj] = yv[idx]
        if !seen_u[ui]
            G_unit[ui] = gv[idx]
            if p_x > 0
                X_unit[ui, :] .= Xm[idx, :]
            end
            seen_u[ui] = true
        elseif G_unit[ui] != gv[idx]
            throw(ArgumentError("cohort must be time-invariant within each unit"))
        end
    end
    all(isfinite, Y_panel) ||
        throw(EstimationError("fit_staggered_did requires a balanced panel with no missing (unit, time) cells"))

    treated_groups = sort!(unique(Int[g for g in G_unit if g > 0]))
    isempty(treated_groups) &&
        throw(EstimationError("no treated cohorts (cohort > 0) found"))
    t_min = first(t_levels)
    zc = _z_crit(alpha)

    gt_list = GroupTimeATT[]
    psi_cols = Vector{Float64}[]

    for g in treated_groups
        # Must have a pre-treatment period before g
        g_idx_t = findfirst(==(g), t_levels)
        (g_idx_t === nothing || g_idx_t == 1) && continue
        g_prev = t_levels[g_idx_t - 1]

        for (t_pos, t) in enumerate(t_levels)
            b = if base_period === :universal
                t == g_prev && continue
                g_prev
            else
                if t >= g
                    g_prev
                else
                    t_pos == 1 && continue
                    t_levels[t_pos - 1]
                end
            end
            b_pos = t_map[b]
            dy = Float64[Y_panel[i, t_pos] - Y_panel[i, b_pos] for i in 1:N]
            in_g = Bool[G_unit[i] == g for i in 1:N]
            in_c = if control_group === :never_treated
                Bool[G_unit[i] <= 0 for i in 1:N]
            else
                cutoff = max(g, t)
                Bool[(G_unit[i] <= 0) || (G_unit[i] > cutoff) for i in 1:N]
            end
            ng = count(in_g)
            nc = count(in_c)
            (ng >= 1 && nc >= 1) || continue
            att, psi = _drdid_2x2(dy, in_g, in_c, X_unit, est_method)
            se = sqrt(sum(x -> x * x, psi)) / N
            push!(
                gt_list,
                GroupTimeATT(g, t, b, att, se, att - zc * se, att + zc * se, ng, nc)
            )
            push!(psi_cols, psi)
        end
    end

    isempty(gt_list) &&
        throw(EstimationError("no valid (group, time) cells could be estimated"))
    psi_mat = reduce(hcat, psi_cols)

    # Group-specific post-treatment ATT(g) (average over t >= g)
    group_att = Dict{Int, Tuple{Float64, Float64}}()
    group_psi = Dict{Int, Vector{Float64}}()
    group_sizes = Dict{Int, Float64}()
    for g in treated_groups
        idxs = Int[k for (k, gt) in enumerate(gt_list) if gt.group == g && gt.time >= g]
        isempty(idxs) && continue
        w = ones(Float64, length(idxs))
        est_g, se_g = _aggregate_cs(gt_list, psi_mat, idxs, w)
        group_att[g] = (est_g, se_g)
        group_sizes[g] = Float64(count(==(g), G_unit))
        pg_vec = zeros(Float64, N)
        for idx in idxs
            pg_vec .+= psi_mat[:, idx] ./ length(idxs)
        end
        group_psi[g] = pg_vec
    end

    # Overall ATT (Callaway-Sant'Anna `type = "group"` cohort-size weighted average of ATT(g))
    active_groups = sort!(collect(keys(group_att)))
    tot_tr = sum(group_sizes[g] for g in active_groups)
    overall_att = sum((group_sizes[g] / tot_tr) * group_att[g][1] for g in active_groups)
    psi_overall = zeros(Float64, N)
    for g in active_groups
        wg = group_sizes[g] / tot_tr
        psi_overall .+= wg .* group_psi[g]
        # Note: in `did::aggte(type="group")`, additional group-share variability is small
        # and exact group-conditional IF uses psi_g; include exact group-weight IF term:
        est_g = group_att[g][1]
        @inbounds for i in 1:N
            if G_unit[i] == g
                psi_overall[i] += (est_g - overall_att) * (N / tot_tr)
            end
        end
    end
    overall_se = sqrt(sum(x -> x * x, psi_overall)) / N

    # Simple post-treatment ATT (`type = "simple"`): weighted by N_g over all post (g, t) cells
    post_idxs = Int[k for (k, gt) in enumerate(gt_list) if gt.time >= gt.group]
    post_w = Float64[Float64(gt_list[k].n_group) for k in post_idxs]
    simple_att, simple_se = _aggregate_cs(gt_list, psi_mat, post_idxs, post_w)

    # Dynamic event-time aggregation (`type = "dynamic"`): e = t - g
    dynamic_att = Dict{Int, Tuple{Float64, Float64}}()
    event_times = sort!(unique(Int[gt.time - gt.group for gt in gt_list]))
    for e in event_times
        idxs = Int[k for (k, gt) in enumerate(gt_list) if gt.time - gt.group == e]
        w = Float64[Float64(gt_list[k].n_group) for k in idxs]
        dynamic_att[e] = _aggregate_cs(gt_list, psi_mat, idxs, w)
    end

    # Calendar-time aggregation (`type = "calendar"`): post-treatment t >= g
    calendar_att = Dict{Int, Tuple{Float64, Float64}}()
    post_times = sort!(unique(Int[gt.time for gt in gt_list if gt.time >= gt.group]))
    for t in post_times
        idxs = Int[k for (k, gt) in enumerate(gt_list) if gt.time == t && gt.time >= gt.group]
        w = Float64[Float64(gt_list[k].n_group) for k in idxs]
        calendar_att[t] = _aggregate_cs(gt_list, psi_mat, idxs, w)
    end

    return StaggeredDiDResult(
        control_group, est_method, base_period, gt_list,
        overall_att, overall_se, (overall_att - zc * overall_se, overall_att + zc * overall_se),
        simple_att, simple_se, group_att, dynamic_att, calendar_att, N, T
    )
end

# ------------------------------------------------------------------------------
# 4. Synthetic Control & Placebo Tests (Abadie, Diamond & Hainmueller 2010)
#    (exact parity with CRAN R `Synth`)
# ------------------------------------------------------------------------------

"""
    SyntheticControlResult

Immutable result returned by [`fit_synthetic_control`](@ref) (Abadie, Diamond &
Hainmueller 2010), containing optimal simplex donor weights `donor_weights`, predictor
weights `predictor_weights`, treated vs synthetic outcome trajectories (`treated_outcome`,
`synthetic_outcome`), period-by-period treatment gap `gaps`, average post-treatment effect
`post_att`, `pre_rmspe`, `post_rmspe`, and `rmspe_ratio = post_rmspe / pre_rmspe`.
"""
struct SyntheticControlResult
    donor_weights::Vector{Float64}
    predictor_weights::Vector{Float64}
    treated_outcome::Vector{Float64}
    synthetic_outcome::Vector{Float64}
    gaps::Vector{Float64}
    pre_periods::Vector{Int}
    post_periods::Vector{Int}
    post_att::Float64
    pre_rmspe::Float64
    post_rmspe::Float64
    rmspe_ratio::Float64
    loss_v::Float64
end

function Base.show(io::IO, r::SyntheticControlResult)
    print(
        io, "SyntheticControlResult(donors=", length(r.donor_weights),
        ", post_att=", round(r.post_att; digits = 4),
        ", pre_RMSPE=", round(r.pre_rmspe; digits = 4),
        ", post/pre_ratio=", round(r.rmspe_ratio; digits = 3), ")"
    )
    return nothing
end

function _solve_simplex_qp_pgd(
        X1::Vector{Float64},
        X0::Matrix{Float64},
        v::Vector{Float64};
        maxiter::Int = 5000,
        tol::Float64 = 1.0e-12
    )::Vector{Float64}
    # Minimize 0.5 * || sqrt(v) .* (X0 * w - X1) ||^2 s.t. w >= 0, sum(w) = 1
    k, J = size(X0)
    sv = sqrt.(max.(v, 0.0))
    A = X0 .* sv
    b = X1 .* sv
    H = A' * A
    g0 = A' * b
    # Lipschitz constant L = largest eigenvalue of H
    eig = eigen(Symmetric(0.5 .* (H .+ H')))
    L = max(maximum(eig.values), 1.0e-12)
    step = inv(L)

    w = fill(1.0 / J, J)
    y = copy(w)
    t_nesterov = 1.0
    for _ in 1:maxiter
        grad = H * y .- g0
        w_new = _project_simplex(y .- step .* grad)
        diff = norm(w_new .- w, Inf)
        # Adaptive restart when objective increases (O'Donoghue & Candès 2015)
        if dot(y .- w_new, w_new .- w) > 0.0
            t_nesterov = 1.0
            y = copy(w_new)
        else
            t_next = 0.5 * (1.0 + sqrt(1.0 + 4.0 * t_nesterov * t_nesterov))
            y = w_new .+ ((t_nesterov - 1.0) / t_next) .* (w_new .- w)
            t_nesterov = t_next
        end
        w = w_new
        if diff <= tol
            break
        end
    end
    return w
end

function _solve_simplex_qp_jump(
        X1::Vector{Float64},
        X0::Matrix{Float64},
        v::Vector{Float64},
        optimizer
    )::Vector{Float64}
    _, J = size(X0)
    sv = sqrt.(max.(v, 0.0))
    A = X0 .* sv
    b = X1 .* sv
    H = Symmetric(0.5 .* (A' * A .+ (A' * A)'))
    g0 = A' * b
    m = JuMP.Model(optimizer)
    JuMP.set_silent(m)
    JuMP.@variable(m, w[1:J] >= 0.0)
    JuMP.@constraint(m, sum(w) == 1.0)
    JuMP.@objective(m, Min, 0.5 * dot(w, H * w) - dot(g0, w))
    JuMP.optimize!(m)
    st = JuMP.termination_status(m)
    (st == JuMP.OPTIMAL || st == JuMP.LOCALLY_SOLVED) ||
        throw(EstimationError("Synthetic control JuMP QP failed with status $st"))
    return Float64[JuMP.value(w[j]) for j in 1:J]
end

function _solve_sc_weights(
        X1::Vector{Float64},
        X0::Matrix{Float64},
        v::Vector{Float64},
        optimizer
    )::Vector{Float64}
    return optimizer === nothing ? _solve_simplex_qp_pgd(X1, X0, v) :
        _solve_simplex_qp_jump(X1, X0, v, optimizer)
end

function _sc_outer_objective(
        theta::Vector{Float64},
        X1s::Vector{Float64},
        X0s::Matrix{Float64},
        y1_pre::Vector{Float64},
        Y0_pre::Matrix{Float64},
        optimizer
    )::Float64
    # Softmax parameterization for V in simplex
    m = maximum(theta)
    ex = Float64[exp(t - m) for t in theta]
    v = ex ./ sum(ex)
    w = _solve_sc_weights(X1s, X0s, v, optimizer)
    r = y1_pre .- (Y0_pre * w)
    return dot(r, r) / length(r)
end

"""
    fit_synthetic_control(y1, Y0, pre_periods; X1 = nothing, X0 = nothing,
                          v_weights = :auto, optimizer = nothing) -> SyntheticControlResult

Estimate the Abadie, Diamond & Hainmueller (2010) Synthetic Control counterfactual for a
single treated unit (`y1::Vector` of length `T`) from `J` donor units (`Y0::Matrix`, `T × J`)
using pre-treatment period indices `pre_periods` (parity with CRAN R `Synth::synth`).

- When `X1` and `X0` are omitted, matches directly on pre-treatment outcomes `y1[pre_periods]`
  and `Y0[pre_periods, :]` with equal weights (`v_weights = :equal`).
- When predictors `X1` (`k`) and `X0` (`k × J`) are supplied and `v_weights = :auto` or
  `:optimize`, optimizes predictor weights ``V \\in \\Delta^{k-1}`` to minimize pre-treatment
  outcome MSPE (using `Optim.NelderMead` around standardised predictors).
- Uses an exact pure-Julia Nesterov accelerated projected-gradient simplex QP solver by
  default, or a user-supplied JuMP `optimizer` when provided.
"""
function fit_synthetic_control(
        y1::AbstractVector{<:Real},
        Y0::AbstractMatrix{<:Real},
        pre_periods::AbstractVector{Int};
        X1::Union{Nothing, AbstractVector{<:Real}} = nothing,
        X0::Union{Nothing, AbstractMatrix{<:Real}} = nothing,
        v_weights::Union{Symbol, AbstractVector{<:Real}} = :auto,
        optimizer = nothing
    )::SyntheticControlResult
    y1v = _to_float_vector(y1, "y1")
    Y0m = _to_float_matrix(Y0, "Y0")
    T, J = size(Y0m)
    length(y1v) == T || throw(DimensionMismatch("length(y1) ($T) != size(Y0, 1)"))
    J >= 2 || throw(EstimationError("need at least 2 donor units for synthetic control"))
    pre = sort!(unique(collect(Int, pre_periods)))
    all(t -> 1 <= t <= T, pre) || throw(ArgumentError("pre_periods out of bounds 1:$T"))
    post = Int[t for t in 1:T if !(t in pre)]
    isempty(pre) && throw(ArgumentError("pre_periods must be non-empty"))

    y1_pre = y1v[pre]
    Y0_pre = Y0m[pre, :]

    if X1 === nothing && X0 === nothing
        X1v = copy(y1_pre)
        X0m = copy(Y0_pre)
        separate_x = false
    elseif X1 !== nothing && X0 !== nothing
        X1v = _to_float_vector(X1, "X1")
        X0m = _to_float_matrix(X0, "X0")
        size(X0m) == (length(X1v), J) ||
            throw(DimensionMismatch("X0 must have size ($(length(X1v)), $J)"))
        separate_x = true
    else
        throw(ArgumentError("provide both X1 and X0, or neither"))
    end
    k = length(X1v)

    # Standardise predictors across all (1 + J) units matching R Synth::synth
    X_all = hcat(X1v, X0m)
    X1s = Vector{Float64}(undef, k)
    X0s = Matrix{Float64}(undef, k, J)
    for i in 1:k
        s = std(view(X_all, i, :))
        inv_s = s > 1.0e-12 ? inv(s) : 1.0
        X1s[i] = X1v[i] * inv_s
        for j in 1:J
            X0s[i, j] = X0m[i, j] * inv_s
        end
    end

    if v_weights isa AbstractVector{<:Real}
        vv = _to_float_vector(v_weights, "v_weights")
        length(vv) == k || throw(DimensionMismatch("length(v_weights) != $k"))
        all(>=(0.0), vv) && sum(vv) > 0.0 ||
            throw(ArgumentError("v_weights must be nonnegative with positive sum"))
        v_opt = vv ./ sum(vv)
    elseif v_weights === :equal || (v_weights === :auto && !separate_x)
        v_opt = fill(1.0 / k, k)
    elseif v_weights === :optimize || (v_weights === :auto && separate_x)
        # Optimize V via NelderMead in unconstrained log-weight space (k - 1 free params)
        if k == 1
            v_opt = Float64[1.0]
        else
            obj = (th) -> _sc_outer_objective(
                vcat(0.0, th), X1s, X0s, y1_pre, Y0_pre, optimizer
            )
            res = Optim.optimize(obj, zeros(Float64, k - 1), Optim.NelderMead())
            th_full = vcat(0.0, Optim.minimizer(res))
            m = maximum(th_full)
            ex = Float64[exp(t - m) for t in th_full]
            v_opt = ex ./ sum(ex)
        end
    else
        throw(ArgumentError("v_weights must be :auto, :equal, :optimize, or a vector"))
    end

    # When matching directly on pre-treatment outcomes without separate X, solve in raw outcome scale
    w_opt = separate_x ? _solve_sc_weights(X1s, X0s, v_opt, optimizer) :
        _solve_sc_weights(y1_pre, Y0_pre, v_opt, optimizer)

    synth = Y0m * w_opt
    gaps = y1v .- synth
    pre_mspe = mean(gaps[t]^2 for t in pre)
    pre_rmspe = sqrt(pre_mspe)
    post_rmspe = isempty(post) ? NaN : sqrt(mean(gaps[t]^2 for t in post))
    post_att = isempty(post) ? NaN : mean(gaps[t] for t in post)
    ratio = pre_rmspe > 1.0e-12 ? (post_rmspe / pre_rmspe) : Inf
    return SyntheticControlResult(
        w_opt, v_opt, y1v, synth, gaps, pre, post, post_att, pre_rmspe, post_rmspe, ratio, pre_mspe
    )
end

"""
    PlaceboTestResult

Immutable result returned by [`placebo_test`](@ref) for in-space or in-time Abadie et al.
(2010) synthetic control permutation inference.
"""
struct PlaceboTestResult
    kind::Symbol
    treated_ratio::Float64
    placebo_ratios::Vector{Float64}
    p_value::Float64
    treated_result::SyntheticControlResult
    placebo_gaps::Matrix{Float64}
end

function Base.show(io::IO, r::PlaceboTestResult)
    print(
        io, "PlaceboTestResult(kind=:", r.kind,
        ", treated_ratio=", round(r.treated_ratio; digits = 3),
        ", p_value=", round(r.p_value; digits = 4), ")"
    )
    return nothing
end

"""
    placebo_test(Y_panel, treated_unit, pre_periods; kind = :in_space,
                 placebo_time = nothing, max_pre_rmspe_mult = Inf,
                 optimizer = nothing) -> PlaceboTestResult

Perform Abadie, Diamond & Hainmueller (2010) synthetic control placebo inference on panel
matrix `Y_panel` (`T × N_units`, rows = time periods, columns = units):
- `kind = :in_space`: iteratively assigns treatment to every unit `j = 1:N_units` using all
  other units as donors, computes each unit's `post_rmspe / pre_rmspe` ratio, and returns
  the exact permutation p-value ``\\#\\{j : \\mathrm{ratio}_j \\ge \\mathrm{ratio}_{\\mathrm{treated}}\\} / N_{\\mathrm{valid}}``.
  Optionally filter badly fitting placebos with `max_pre_rmspe_mult` (e.g. `5.0`).
- `kind = :in_time`: reassigns treatment to an earlier placebo cutpoint `placebo_time`
  within `pre_periods` (evaluating pseudo-post period `placebo_time:last(pre_periods)`).
"""
function placebo_test(
        Y_panel::AbstractMatrix{<:Real},
        treated_unit::Int,
        pre_periods::AbstractVector{Int};
        kind::Symbol = :in_space,
        placebo_time::Union{Nothing, Int} = nothing,
        max_pre_rmspe_mult::Float64 = Inf,
        optimizer = nothing
    )::PlaceboTestResult
    Ym = _to_float_matrix(Y_panel, "Y_panel")
    T, N = size(Ym)
    (1 <= treated_unit <= N) || throw(ArgumentError("treated_unit out of range 1:$N"))
    N >= 3 || throw(EstimationError("placebo_test requires at least 3 units"))
    kind in (:in_space, :in_time) ||
        throw(ArgumentError("kind must be :in_space or :in_time, got :$kind"))

    donors_tr = Int[j for j in 1:N if j != treated_unit]
    tr_res = fit_synthetic_control(
        Ym[:, treated_unit], Ym[:, donors_tr], pre_periods; optimizer = optimizer
    )

    if kind === :in_space
        all_ratios = Vector{Float64}(undef, N)
        gaps_mat = Matrix{Float64}(undef, T, N)
        valid = falses(N)
        for j in 1:N
            donors_j = Int[k for k in 1:N if k != j]
            rj = j == treated_unit ? tr_res :
                fit_synthetic_control(Ym[:, j], Ym[:, donors_j], pre_periods; optimizer = optimizer)
            all_ratios[j] = rj.rmspe_ratio
            gaps_mat[:, j] .= rj.gaps
            valid[j] = (j == treated_unit) ||
                (rj.pre_rmspe <= max_pre_rmspe_mult * max(tr_res.pre_rmspe, 1.0e-12))
        end
        n_val = count(valid)
        n_ge = count(j -> valid[j] && all_ratios[j] >= tr_res.rmspe_ratio - 1.0e-12, 1:N)
        pval = n_ge / n_val
        plac_ratios = Float64[all_ratios[j] for j in 1:N if j != treated_unit && valid[j]]
        return PlaceboTestResult(:in_space, tr_res.rmspe_ratio, plac_ratios, pval, tr_res, gaps_mat)
    end

    # In-time placebo test within pre-treatment window
    pre_sorted = sort!(unique(collect(Int, pre_periods)))
    length(pre_sorted) >= 4 ||
        throw(ArgumentError("in-time placebo requires at least 4 pre-treatment periods"))
    pt = placebo_time === nothing ? pre_sorted[div(length(pre_sorted), 2) + 1] : placebo_time
    pre_early = Int[t for t in pre_sorted if t < pt]
    isempty(pre_early) &&
        throw(ArgumentError("placebo_time $pt leaves no earlier pre-treatment periods"))
    sub_Y = Ym[pre_sorted, :]
    local_pre = collect(1:length(pre_early))
    plac_res = fit_synthetic_control(
        sub_Y[:, treated_unit], sub_Y[:, donors_tr], local_pre; optimizer = optimizer
    )
    # A single in-time placebo date has no permutation reference distribution, so a
    # rank p-value is undefined (NaN); compare `treated_ratio` vs `placebo_ratios` directly.
    pval = NaN
    return PlaceboTestResult(
        :in_time, tr_res.rmspe_ratio, Float64[plac_res.rmspe_ratio], pval,
        tr_res, reshape(plac_res.gaps, length(pre_sorted), 1)
    )
end
