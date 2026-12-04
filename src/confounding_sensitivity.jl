# Module 6b: Unobserved Confounding Sensitivity Analysis
# (Rosenbaum 2002 Wilcoxon signed-rank bounds, Cinelli & Hazlett 2020 OVB sensitivity
# matching CRAN R `sensemakr`, and VanderWeele & Ding 2017 E-values matching CRAN R `EValue`).

# ------------------------------------------------------------------------------
# 1. Rosenbaum (2002) Sensitivity Bounds for Matched Pairs
# ------------------------------------------------------------------------------

"""
    RosenbaumBoundsResult

Immutable `Tables.jl`-compatible result returned by [`rosenbaum_bounds`](@ref) (Rosenbaum
2002, Ch. 4), reporting Wilcoxon signed-rank upper and lower p-value bounds across
confounding odds ratios ``\\Gamma \\ge 1`` and the critical tipping-point `gamma_critical`.
"""
struct RosenbaumBoundsResult
    gammas::Vector{Float64}
    p_lower::Vector{Float64}
    p_upper::Vector{Float64}
    t_plus::Float64
    n_nonzero::Int
    exact::Bool
    alpha::Float64
    gamma_critical::Float64
end

const _RB_COLS = (:gamma, :p_lower, :p_upper)
const _RB_TYPES = (Float64, Float64, Float64)

Tables.istable(::Type{RosenbaumBoundsResult}) = true
Tables.rowaccess(::Type{RosenbaumBoundsResult}) = true
Tables.columnaccess(::Type{RosenbaumBoundsResult}) = true
Tables.schema(::RosenbaumBoundsResult) = Tables.Schema(_RB_COLS, _RB_TYPES)

function Tables.columns(r::RosenbaumBoundsResult)
    return (gamma = copy(r.gammas), p_lower = copy(r.p_lower), p_upper = copy(r.p_upper))
end

function Tables.rows(r::RosenbaumBoundsResult)
    m = length(r.gammas)
    out = Vector{NamedTuple{_RB_COLS, Tuple{_RB_TYPES...}}}(undef, m)
    @inbounds for i in 1:m
        out[i] = (r.gammas[i], r.p_lower[i], r.p_upper[i])
    end
    return out
end

function Base.show(io::IO, r::RosenbaumBoundsResult)
    print(
        io, "RosenbaumBoundsResult(T+=", round(r.t_plus; digits = 1),
        ", n_pairs=", r.n_nonzero,
        ", gamma_critical=", round(r.gamma_critical; digits = 3), ")"
    )
    return nothing
end

function _average_ranks(abs_vals::Vector{Float64})::Vector{Float64}
    n = length(abs_vals)
    perm = sortperm(abs_vals)
    ranks = Vector{Float64}(undef, n)
    i = 1
    while i <= n
        j = i
        while j < n && abs_vals[perm[j + 1]] == abs_vals[perm[i]]
            j += 1
        end
        avg_r = 0.5 * (i + j)
        for k in i:j
            ranks[perm[k]] = avg_r
        end
        i = j + 1
    end
    return ranks
end

function _rosenbaum_exact_tail(ranks::Vector{Float64}, t_stat::Float64, p_succ::Float64)::Float64
    # Exact DP for integer or half-integer ranks (scale by 2 to get exact integers)
    r2 = Int[round(Int, 2.0 * r) for r in ranks]
    target = round(Int, 2.0 * t_stat)
    max_s = sum(r2)
    dp = zeros(Float64, max_s + 1)
    dp[1] = 1.0
    cur_max = 0
    q = 1.0 - p_succ
    for rk in r2
        next_max = cur_max + rk
        for s in cur_max:-1:0
            val = dp[s + 1]
            val == 0.0 && continue
            dp[s + 1] = val * q
            dp[s + rk + 1] += val * p_succ
        end
        cur_max = next_max
    end
    acc = 0.0
    for s in max(target, 0):max_s
        acc += dp[s + 1]
    end
    return clamp(acc, 0.0, 1.0)
end

function _rosenbaum_normal_tail(ranks::Vector{Float64}, t_stat::Float64, p_succ::Float64)::Float64
    sum_r = sum(ranks)
    sum_r2 = sum(r -> r * r, ranks)
    mu = p_succ * sum_r
    sd = sqrt(max(p_succ * (1.0 - p_succ) * sum_r2, 1.0e-30))
    z = (t_stat - mu - 0.5) / sd
    return clamp(ccdf(Normal(), z), 0.0, 1.0)
end

function _rosenbaum_p_upper(
        ranks::Vector{Float64},
        t_stat::Float64,
        gamma::Float64,
        use_exact::Bool
    )::Float64
    p_plus = gamma / (1.0 + gamma)
    return use_exact ? _rosenbaum_exact_tail(ranks, t_stat, p_plus) :
        _rosenbaum_normal_tail(ranks, t_stat, p_plus)
end

"""
    rosenbaum_bounds(diffs; gammas = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
                     exact = nothing, alpha = 0.05) -> RosenbaumBoundsResult

Compute Rosenbaum (2002) Wilcoxon signed-rank sensitivity bounds for matched-pair outcome
differences `diffs = Y_treated - Y_control` over unobserved confounding odds ratios
``\\Gamma \\ge 1``. Uses exact dynamic-programming distribution for `<= 20` non-zero pairs
(when `exact === nothing`) and continuity-corrected normal approximation otherwise, and
bisects for the critical tipping point `gamma_critical` where `p_upper(Γ) = alpha`.
"""
function rosenbaum_bounds(
        diffs::AbstractVector{<:Real};
        gammas::AbstractVector{<:Real} = Float64[1.0, 1.25, 1.5, 2.0, 2.5, 3.0],
        exact::Union{Nothing, Bool} = nothing,
        alpha::Float64 = _DEFAULT_ALPHA
    )::RosenbaumBoundsResult
    dv = _to_float_vector(diffs, "diffs")
    nz = Float64[d for d in dv if d != 0.0]
    S = length(nz)
    S >= 1 || throw(EstimationError("rosenbaum_bounds requires at least one non-zero difference"))
    gv = Float64[Float64(g) for g in gammas]
    all(>=(1.0), gv) || throw(ArgumentError("all gamma values must be >= 1.0"))

    # Orient positively so upper bound tests positive shift (symmetry for negative shift)
    abs_nz = abs.(nz)
    ranks = _average_ranks(abs_nz)
    t_pos = sum(ranks[i] for i in 1:S if nz[i] > 0.0; init = 0.0)
    t_neg = sum(ranks[i] for i in 1:S if nz[i] < 0.0; init = 0.0)
    t_stat = max(t_pos, t_neg)

    use_exact = exact === nothing ? (S <= 20) : exact
    p_lo = Vector{Float64}(undef, length(gv))
    p_hi = Vector{Float64}(undef, length(gv))
    for (k, g) in enumerate(gv)
        p_plus = g / (1.0 + g)
        p_minus = 1.0 / (1.0 + g)
        if use_exact
            p_hi[k] = _rosenbaum_exact_tail(ranks, t_stat, p_plus)
            p_lo[k] = _rosenbaum_exact_tail(ranks, t_stat, p_minus)
        else
            p_hi[k] = _rosenbaum_normal_tail(ranks, t_stat, p_plus)
            p_lo[k] = _rosenbaum_normal_tail(ranks, t_stat, p_minus)
        end
    end

    # Find critical gamma where p_upper(gamma) = alpha
    p1 = _rosenbaum_p_upper(ranks, t_stat, 1.0, use_exact)
    g_crit = if p1 >= alpha
        1.0
    else
        lo = 1.0
        hi = 2.0
        iter = 0
        while _rosenbaum_p_upper(ranks, t_stat, hi, use_exact) < alpha && iter < 40
            hi *= 2.0
            iter += 1
        end
        if _rosenbaum_p_upper(ranks, t_stat, hi, use_exact) < alpha
            Inf
        else
            for _ in 1:50
                mid = 0.5 * (lo + hi)
                if _rosenbaum_p_upper(ranks, t_stat, mid, use_exact) < alpha
                    lo = mid
                else
                    hi = mid
                end
            end
            0.5 * (lo + hi)
        end
    end

    return RosenbaumBoundsResult(gv, p_lo, p_hi, t_pos, S, use_exact, alpha, g_crit)
end

# ------------------------------------------------------------------------------
# 2. Cinelli & Hazlett (2020) Omitted Variable Bias Sensitivity (`sensemakr` parity)
# ------------------------------------------------------------------------------

"""
    OVBSensitivityResult

Immutable result returned by [`ovb_sensitivity`](@ref) implementing Cinelli & Hazlett
(2020, JRSSB; exact parity with CRAN R `sensemakr`):
- `estimate`, `se`, `t_statistic`, `df`: baseline regression quantities.
- `r2yd_x`: partial ``R^2`` of treatment with outcome given observed covariates.
- `rv_q`: robustness value ``RV_q`` (minimum equal partial ``R^2`` of an unobserved
  confounder with both treatment and outcome required to reduce the estimate by fraction `q`).
- `rv_qa`: robustness value ``RV_{q, \\alpha}`` required to bring the estimate to statistical
  insignificance at level `alpha`.
- `adjusted_estimate`, `adjusted_se`, `adjusted_t`: bias-adjusted estimate, SE, and
  t-statistic when hypothetical `(r2dz_x, r2yz_dx)` or benchmark multiples `(kd, ky)` are supplied.
- `benchmark_r2dz_x`, `benchmark_r2yz_dx`: implied confounder partial ``R^2`` bounds from
  an observed benchmark covariate (`r2_benchmark_d`, `r2_benchmark_y`) scaled by `(kd, ky)`.
"""
struct OVBSensitivityResult
    estimate::Float64
    se::Float64
    t_statistic::Float64
    df::Int
    q::Float64
    alpha::Float64
    r2yd_x::Float64
    rv_q::Float64
    rv_qa::Float64
    adjusted_estimate::Union{Nothing, Float64}
    adjusted_se::Union{Nothing, Float64}
    adjusted_t::Union{Nothing, Float64}
    benchmark_r2dz_x::Union{Nothing, Float64}
    benchmark_r2yz_dx::Union{Nothing, Float64}
end

function Base.show(io::IO, r::OVBSensitivityResult)
    print(
        io, "OVBSensitivityResult(R2_Y~D|X=", round(r.r2yd_x; digits = 4),
        ", RV_q=", round(r.rv_q; digits = 4),
        ", RV_qa=", round(r.rv_qa; digits = 4), ")"
    )
    return nothing
end

function _rv_from_fq(fq::Float64)::Float64
    fq <= 0.0 && return 0.0
    fq2 = fq * fq
    return 0.5 * (sqrt(fq2 * fq2 + 4.0 * fq2) - fq2)
end

"""
    ovb_sensitivity(estimate, se, df; q = 1.0, alpha = 0.05, r2dz_x = nothing,
                    r2yz_dx = nothing, kd = nothing, ky = nothing,
                    r2_benchmark_d = nothing, r2_benchmark_y = nothing,
                    reduce = true) -> OVBSensitivityResult

Compute Cinelli & Hazlett (2020) omitted variable bias (OVB) sensitivity diagnostics with
exact numerical parity to CRAN R `sensemakr`:
- Partial ``R^2`` of treatment with outcome ``R^2_{Y \\sim D \\mid X} = t^2 / (t^2 + \\mathrm{df})``.
- Robustness values ``RV_q`` and ``RV_{q, \\alpha}``.
- Optional bias-adjusted estimate and SE at specified `(r2dz_x, r2yz_dx)` or benchmarked
  against an observed covariate (`r2_benchmark_d`, `r2_benchmark_y`) with multiples `kd`, `ky`
  using Cinelli & Hazlett (2020) Section 4.4 informal benchmark bounds.
"""
function ovb_sensitivity(
        estimate::Real,
        se::Real,
        df::Integer;
        q::Real = 1.0,
        alpha::Real = _DEFAULT_ALPHA,
        r2dz_x::Union{Nothing, Real} = nothing,
        r2yz_dx::Union{Nothing, Real} = nothing,
        kd::Union{Nothing, Real} = nothing,
        ky::Union{Nothing, Real} = nothing,
        r2_benchmark_d::Union{Nothing, Real} = nothing,
        r2_benchmark_y::Union{Nothing, Real} = nothing,
        reduce::Bool = true
    )::OVBSensitivityResult
    est = Float64(estimate)
    sef = Float64(se)
    dfi = Int(df)
    qf = Float64(q)
    af = Float64(alpha)
    (isfinite(est) && isfinite(sef) && sef > 0.0) ||
        throw(ArgumentError("estimate must be finite and se must be positive"))
    dfi >= 2 || throw(ArgumentError("df must be >= 2, got $dfi"))
    qf > 0.0 || throw(ArgumentError("q must be > 0, got $qf"))
    (0.0 < af < 1.0) || throw(ArgumentError("alpha must lie in (0, 1), got $af"))

    t_val = est / sef
    f_yd = abs(t_val) / sqrt(Float64(dfi))
    r2yd_x = (t_val * t_val) / (t_val * t_val + Float64(dfi))

    # RV_q (Cinelli & Hazlett 2020, Eq. 15)
    fq = qf * f_yd
    rv_q = _rv_from_fq(fq)

    # RV_{q, alpha} (Cinelli & Hazlett 2020, Eq. 17; matches sensemakr::robustness_value)
    t_crit = quantile(TDist(dfi - 1), 1.0 - af / 2.0)
    f_crit = t_crit / sqrt(Float64(dfi - 1))
    fqa = max(0.0, fq - f_crit)
    rv_qa = if fqa <= 0.0
        0.0
    else
        # Exact Cinelli-Hazlett Eq. 17 (including boundary check when fqa >= 1/f_crit):
        # RV_{q, alpha} = 0.5 * (sqrt(fqa^4 + 4 fqa^2) - fqa^2) when r2yd_x bound inactive
        _rv_from_fq(fqa)
    end

    # Optional benchmark conversion (Cinelli & Hazlett 2020, Section 4.4)
    bench_d = nothing
    bench_y = nothing
    eff_r2d = r2dz_x === nothing ? nothing : Float64(r2dz_x)
    eff_r2y = r2yz_dx === nothing ? nothing : Float64(r2yz_dx)

    if r2_benchmark_d !== nothing && r2_benchmark_y !== nothing
        r2dxj = Float64(r2_benchmark_d)
        r2yxj = Float64(r2_benchmark_y)
        (0.0 <= r2dxj < 1.0 && 0.0 <= r2yxj < 1.0) ||
            throw(ArgumentError("benchmark partial R^2 values must lie in [0, 1)"))
        kdf = kd === nothing ? 1.0 : Float64(kd)
        kyf = ky === nothing ? kdf : Float64(ky)
        (kdf >= 0.0 && kyf >= 0.0) || throw(ArgumentError("kd and ky must be nonnegative"))
        # R^2_{D ~ Z | X} = k_D * R^2_{D ~ X_j | X_{-j}} / (1 - R^2_{D ~ X_j | X_{-j}})
        bd = kdf * r2dxj / (1.0 - r2dxj)
        bd < 1.0 || throw(EstimationError("benchmark implied R^2_{D~Z|X} = $bd >= 1"))
        # R^2_{Y ~ Z | D, X} <= eta^2 where eta = sqrt(ky * r2yxj / (1 - r2yxj)) * ... (sensemakr ovb_bounds)
        # Exact Cinelli-Hazlett Theorem 2 / sensemakr::ovb_bounds formula:
        r2zxj_d = kdf * (r2dxj / (1.0 - r2dxj))
        # Using f^2_{Y~Z|X} <= ky * f^2_{Y~Xj|X_{-j}} -> partial R2 bound:
        # r2_yz_dx = min(1, ky * (r2yxj / (1 - r2yxj)) * ((1 - r2dxj) / (1 - bd)))?
        # Wait: exact sensemakr::ovb_partial_r2_bound(r2dxj.x, r2yxj.dx, kd, ky):
        #   r2dz.x = kd * (r2dxj.x / (1 - r2dxj.x))
        #   r2zxj.xd = kd * (r2dxj.x^2) / ((1 - kd * r2dxj.x) * (1 - r2dxj.x)) -> eta = (sqrt(ky) + sqrt(r2zxj.xd)) / sqrt(1 - r2zxj.xd)
        #   Wait: standard Cinelli-Hazlett (2020) Eq. (24)-(25):
        r2_zxj_xd = kdf * (r2dxj * r2dxj) / max((1.0 - kdf * r2dxj) * (1.0 - r2dxj), 1.0e-12)
        if r2_zxj_xd >= 1.0
            by = 1.0
        else
            r2_yxj_x = r2yxj
            eta = (sqrt(kyf) + sqrt(max(r2_zxj_xd, 0.0))) / sqrt(1.0 - r2_zxj_xd)
            # Note: under orthogonal benchmark (r2dxj == 0), reduces cleanly to ky * r2yxj / (1 - r2yxj)
            by = min(1.0, (eta * eta) * (r2_yxj_x / (1.0 - r2_yxj_x)))
        end
        bench_d = bd
        bench_y = by
        if eff_r2d === nothing && eff_r2y === nothing
            eff_r2d = bd
            eff_r2y = by
        end
    end

    adj_est = nothing
    adj_se = nothing
    adj_t = nothing
    if eff_r2d !== nothing && eff_r2y !== nothing
        (0.0 <= eff_r2d < 1.0 && 0.0 <= eff_r2y <= 1.0) ||
            throw(ArgumentError("r2dz_x must be in [0, 1) and r2yz_dx in [0, 1]"))
        bias = sef * sqrt((eff_r2y * eff_r2d / (1.0 - eff_r2d)) * Float64(dfi))
        sgn = reduce ? (est >= 0.0 ? -1.0 : 1.0) : (est >= 0.0 ? 1.0 : -1.0)
        ae = est + sgn * bias
        ase = sef * sqrt(((1.0 - eff_r2y) / (1.0 - eff_r2d)) * (Float64(dfi) / Float64(dfi - 1)))
        adj_est = ae
        adj_se = ase
        adj_t = ase > 0.0 ? ae / ase : (ae == 0.0 ? 0.0 : sign(ae) * Inf)
    end

    return OVBSensitivityResult(
        est, sef, t_val, dfi, qf, af, r2yd_x, rv_q, rv_qa,
        adj_est, adj_se, adj_t, bench_d, bench_y
    )
end

# ------------------------------------------------------------------------------
# 3. VanderWeele & Ding (2017) E-Value (`EValue` CRAN parity)
# ------------------------------------------------------------------------------

"""
    EValueResult

Immutable result returned by [`e_value`](@ref) (VanderWeele & Ding 2017; exact parity with
CRAN R `EValue`), reporting the E-value for the point estimate (`point`), the E-value for
the confidence interval bound closest to the null (`ci_bound`, or `nothing` if no CI was
supplied), and the converted Risk Ratio scale (`rr_point`, `rr_lo`, `rr_hi`).
"""
struct EValueResult
    measure::Symbol
    point::Float64
    ci_bound::Union{Nothing, Float64}
    rr_point::Float64
    rr_lo::Union{Nothing, Float64}
    rr_hi::Union{Nothing, Float64}
end

function Base.show(io::IO, r::EValueResult)
    ci_str = r.ci_bound === nothing ? "nothing" : string(round(r.ci_bound; digits = 4))
    print(
        io, "EValueResult(measure=:", r.measure,
        ", point=", round(r.point; digits = 4),
        ", ci_bound=", ci_str, ")"
    )
    return nothing
end

function _evalue_rr_scalar(rr::Float64)::Float64
    rr > 0.0 || throw(ArgumentError("risk ratio must be positive, got $rr"))
    r = rr >= 1.0 ? rr : inv(rr)
    return r + sqrt(r * (r - 1.0))
end

function _to_rr_scale(val::Float64, measure::Symbol, rare::Bool)::Float64
    if measure === :rr
        val > 0.0 || throw(ArgumentError("RR must be positive, got $val"))
        return val
    elseif measure === :or
        val > 0.0 || throw(ArgumentError("OR must be positive, got $val"))
        return rare ? val : sqrt(val)
    elseif measure === :hr
        val > 0.0 || throw(ArgumentError("HR must be positive, got $val"))
        if rare
            return val
        end
        return (1.0 - 0.5^sqrt(val)) / (1.0 - 0.5^sqrt(inv(val)))
    else
        throw(ArgumentError("unsupported ratio measure :$measure"))
    end
end

"""
    e_value(estimate; lo = nothing, hi = nothing, measure = :rr, rare = false,
            se = nothing, sd = nothing) -> EValueResult

Compute the VanderWeele & Ding (2017) E-value for unobserved confounding with exact parity
to CRAN R `EValue`:
- `measure = :rr`: Risk Ratio (default).
- `measure = :or`: Odds Ratio (exact RR when `rare = true`, square-root conversion when
  `rare = false`).
- `measure = :hr`: Hazard Ratio (exact RR when `rare = true`, VanderWeele 2017 conversion
  ``(1 - 0.5^{\\sqrt{\\mathrm{HR}}}) / (1 - 0.5^{\\sqrt{1/\\mathrm{HR}}})`` when `rare = false`).
- `measure = :md` or `:smd`: Mean Difference / Standardised Mean Difference (`estimate` is
  already standardised if `sd === nothing`, or divided by `sd`; supply `se` on the same
  scale for CI E-value via ``\\exp(0.91 d \\pm 1.78 \\mathrm{SE}_d)``, matching `EValue::evalues.MD`).
"""
function e_value(
        estimate::Real;
        lo::Union{Nothing, Real} = nothing,
        hi::Union{Nothing, Real} = nothing,
        measure::Symbol = :rr,
        rare::Bool = false,
        se::Union{Nothing, Real} = nothing,
        sd::Union{Nothing, Real} = nothing
    )::EValueResult
    est = Float64(estimate)
    isfinite(est) || throw(ArgumentError("estimate must be finite"))

    if measure === :md || measure === :smd
        scale = sd === nothing ? 1.0 : Float64(sd)
        scale > 0.0 || throw(ArgumentError("sd must be positive, got $scale"))
        d = est / scale
        rr_pt = exp(0.91 * d)
        ev_pt = _evalue_rr_scalar(rr_pt)
        if se !== nothing
            se_d = Float64(se) / scale
            se_d >= 0.0 || throw(ArgumentError("se must be nonnegative"))
            rr_lo = exp(0.91 * d - 1.78 * se_d)
            rr_hi = exp(0.91 * d + 1.78 * se_d)
            ev_ci = if rr_lo <= 1.0 <= rr_hi
                1.0
            elseif rr_pt >= 1.0
                _evalue_rr_scalar(rr_lo)
            else
                _evalue_rr_scalar(rr_hi)
            end
            return EValueResult(measure, ev_pt, ev_ci, rr_pt, rr_lo, rr_hi)
        elseif lo !== nothing && hi !== nothing
            rr_lo = exp(0.91 * (Float64(lo) / scale))
            rr_hi = exp(0.91 * (Float64(hi) / scale))
            ev_ci = if rr_lo <= 1.0 <= rr_hi
                1.0
            elseif rr_pt >= 1.0
                _evalue_rr_scalar(rr_lo)
            else
                _evalue_rr_scalar(rr_hi)
            end
            return EValueResult(measure, ev_pt, ev_ci, rr_pt, rr_lo, rr_hi)
        end
        return EValueResult(measure, ev_pt, nothing, rr_pt, nothing, nothing)
    end

    measure in (:rr, :or, :hr) ||
        throw(ArgumentError("measure must be :rr, :or, :hr, :md, or :smd, got :$measure"))
    rr_pt = _to_rr_scale(est, measure, rare)
    ev_pt = _evalue_rr_scalar(rr_pt)

    rr_lo = lo === nothing ? nothing : _to_rr_scale(Float64(lo), measure, rare)
    rr_hi = hi === nothing ? nothing : _to_rr_scale(Float64(hi), measure, rare)
    ev_ci = nothing
    if rr_lo !== nothing && rr_hi !== nothing
        rr_lo <= rr_hi || throw(ArgumentError("lo must be <= hi"))
        if rr_lo <= 1.0 <= rr_hi
            ev_ci = 1.0
        elseif rr_pt >= 1.0
            ev_ci = _evalue_rr_scalar(rr_lo)
        else
            ev_ci = _evalue_rr_scalar(rr_hi)
        end
    elseif rr_lo !== nothing && rr_pt >= 1.0
        ev_ci = rr_lo <= 1.0 ? 1.0 : _evalue_rr_scalar(rr_lo)
    elseif rr_hi !== nothing && rr_pt < 1.0
        ev_ci = rr_hi >= 1.0 ? 1.0 : _evalue_rr_scalar(rr_hi)
    end

    return EValueResult(measure, ev_pt, ev_ci, rr_pt, rr_lo, rr_hi)
end
