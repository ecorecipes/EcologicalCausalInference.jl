# Module 5: Instrumental Variables (Wald, 2SLS, Anderson-Rubin, Pearl IV Inequalities),
# Exact Rational Nonparametric Partial Identification Bounds (Balke-Pearl 1997, Manski),
# Structural Causal Models & Exact Counterfactuals (Pearl Ch. 7), Probabilities of
# Causation PN/PS/PNS (Tian-Pearl 2000, Pearl Ch. 9), and Causal Mediation (Pearl Ch. 4.5,
# Imai-Keele-Tingley sensitivity, Hernán-Robins Ch. 23 separable effects).

# ------------------------------------------------------------------------------
# 1. Instrumental Variables: Wald, 2SLS, Weak-IV F, Anderson-Rubin CI
# ------------------------------------------------------------------------------

"""
    IVResult

Immutable result returned by [`wald_iv`](@ref) and [`fit_iv_2sls`](@ref).

Fields include coefficient vector `coefficients` (with `estimate = coefficients[2]` as the
primary endogenous treatment effect), standard errors `se`, Wald confidence intervals,
p-values, covariance matrix `vcov`, first-stage partial `first_stage_f` weak-IV statistic,
first-stage `compliance` (for binary `Z`), intention-to-treat `itt` (for binary `Z`), and
weak-IV-robust Anderson–Rubin confidence set `anderson_rubin_ci`.
"""
struct IVResult
    method::Symbol
    vcov_type::Symbol
    coef_names::Vector{Symbol}
    coefficients::Vector{Float64}
    se::Vector{Float64}
    ci_lower::Vector{Float64}
    ci_upper::Vector{Float64}
    p_values::Vector{Float64}
    vcov::Matrix{Float64}
    estimate::Float64
    estimate_se::Float64
    estimate_ci::Tuple{Float64, Float64}
    first_stage_f::Float64
    first_stage_p::Float64
    compliance::Union{Nothing, Float64}
    itt::Union{Nothing, Float64}
    anderson_rubin_ci::Tuple{Float64, Float64}
    anderson_rubin_unbounded::Bool
    n::Int
end

function Base.show(io::IO, r::IVResult)
    print(
        io, "IVResult(method=:", r.method, ", vcov=:", r.vcov_type,
        ", est=", round(r.estimate; digits = 4),
        " (SE=", round(r.estimate_se; digits = 4),
        "), F1=", round(r.first_stage_f; digits = 2), ", n=", r.n, ")"
    )
    return nothing
end

function _anderson_rubin_ci(
        Y::Vector{Float64},
        A::Vector{Float64},
        Z::Matrix{Float64},
        X_exog::Matrix{Float64},
        alpha::Float64
    )::Tuple{Tuple{Float64, Float64}, Bool}
    # Residualize Y, A, Z on X_exog (which includes intercept)
    n = length(Y)
    k = size(X_exog, 2)
    m = size(Z, 2)
    df2 = n - k - m
    df2 >= 1 || return (-Inf, Inf), true

    Q_x = Matrix(qr(X_exog).Q)
    Yr = Y .- Q_x * (Q_x' * Y)
    Ar = A .- Q_x * (Q_x' * A)
    Zr = Z .- Q_x * (Q_x' * Z)

    # Orthonormal basis for residualized instruments
    qz = qr(Zr)
    Qz = Matrix(qz.Q)
    # Projection of Yr and Ar onto Zr
    py = Qz * (Qz' * Yr)
    pa = Qz * (Qz' * Ar)
    my = Yr .- py
    ma = Ar .- pa

    # AR(b) = (df2 / m) * ||py - b pa||^2 / ||my - b ma||^2 <= F_crit
    # Rearranges to quadratic: c2 * b^2 + c1 * b + c0 <= 0
    fcrit = quantile(FDist(m, df2), 1.0 - alpha)
    scale = df2 / m
    a_p = dot(pa, pa)
    b_p = -2.0 * dot(py, pa)
    c_p = dot(py, py)

    a_m = dot(ma, ma)
    b_m = -2.0 * dot(my, ma)
    c_m = dot(my, my)

    c2 = scale * a_p - fcrit * a_m
    c1 = scale * b_p - fcrit * b_m
    c0 = scale * c_p - fcrit * c_m

    disc = c1 * c1 - 4.0 * c2 * c0
    if c2 > 1.0e-12
        if disc < 0.0
            return (NaN, NaN), false
        end
        sd = sqrt(disc)
        r1 = (-c1 - sd) / (2.0 * c2)
        r2 = (-c1 + sd) / (2.0 * c2)
        return (min(r1, r2), max(r1, r2)), false
    else
        # Confidence set is unbounded (whole line or complement of an interval)
        return (-Inf, Inf), true
    end
end

"""
    wald_iv(Z, A, Y; vcov_type = :hc1, alpha = 0.05) -> IVResult

Compute the binary-instrument Wald / LATE estimator
``\\hat{\\beta}_{\\mathrm{Wald}} = (\\bar{Y}_{Z=1} - \\bar{Y}_{Z=0}) / (\\bar{A}_{Z=1} - \\bar{A}_{Z=0})``
(Hernán & Robins 2026, Ch. 16, Program 16.1), along with first-stage compliance,
intention-to-treat (ITT), weak-IV first-stage ``F``-statistic, and exact Anderson–Rubin
confidence interval.
"""
function wald_iv(
        Z::AbstractVector{<:Real},
        A::AbstractVector{<:Real},
        Y::AbstractVector{<:Real};
        vcov_type::Symbol = :hc1,
        alpha::Float64 = _DEFAULT_ALPHA
    )::IVResult
    Zv = _to_binary_vector(Z, "Z")
    Av = _to_float_vector(A, "A")
    Yv = _to_float_vector(Y, "Y")
    res = fit_iv_2sls(Zv, Av, Yv; vcov_type = vcov_type, alpha = alpha)
    idx1 = Int[i for i in eachindex(Zv) if Zv[i] == 1.0]
    idx0 = Int[i for i in eachindex(Zv) if Zv[i] == 0.0]
    (isempty(idx1) || isempty(idx0)) &&
        throw(EstimationError("wald_iv requires both Z == 1 and Z == 0 observations"))
    comp = mean(Av[idx1]) - mean(Av[idx0])
    itt = mean(Yv[idx1]) - mean(Yv[idx0])
    return IVResult(
        :wald_iv, res.vcov_type, res.coef_names, res.coefficients, res.se,
        res.ci_lower, res.ci_upper, res.p_values, res.vcov,
        res.estimate, res.estimate_se, res.estimate_ci,
        res.first_stage_f, res.first_stage_p, comp, itt,
        res.anderson_rubin_ci, res.anderson_rubin_unbounded, res.n
    )
end

"""
    fit_iv_2sls(Z, A, Y; X = nothing, vcov_type = :classical, clusters = nothing,
                alpha = 0.05) -> IVResult

Estimate a linear structural equation by Two-Stage Least Squares (2SLS; Hernán & Robins
2026, Ch. 16, Programs 16.2–16.5; exact parity with `AER::ivreg` and `sem::tsls`).

- `Z`: instrument vector or `N × m` matrix.
- `A`: endogenous treatment vector (or `N × d` matrix, `d <= m`).
- `Y`: outcome vector.
- `X`: optional exogenous baseline covariates (`N × k`).
- `vcov_type`: `:classical` (homoskedastic, default matching `AER::ivreg` / `sem::tsls`),
  `:hc0`, `:hc1` (matching `sandwich::vcovHC(..., type = "HC1")`), `:cr0`, or `:cr1`.
"""
function fit_iv_2sls(
        Z::Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}},
        A::Union{AbstractVector{<:Real}, AbstractMatrix{<:Real}},
        Y::AbstractVector{<:Real};
        X::Union{Nothing, AbstractVector{<:Real}, AbstractMatrix{<:Real}} = nothing,
        vcov_type::Symbol = :classical,
        clusters::Union{Nothing, AbstractVector} = nothing,
        alpha::Float64 = _DEFAULT_ALPHA
    )::IVResult
    Zm = _to_float_matrix(Z, "Z")
    Am = _to_float_matrix(A, "A")
    Yv = _to_float_vector(Y, "Y")
    n = length(Yv)
    (size(Zm, 1) == n && size(Am, 1) == n) ||
        throw(DimensionMismatch("Z, A, and Y must have matching row counts"))
    Xm = X === nothing ? Matrix{Float64}(undef, n, 0) : _to_float_matrix(X, "X")
    size(Xm, 1) == n || throw(DimensionMismatch("X rows != $n"))

    m = size(Zm, 2)
    d = size(Am, 2)
    k = size(Xm, 2)
    m >= d || throw(EstimationError("underidentified IV: $m instruments for $d endogenous variables"))

    # Endogenous+exogenous matrix W = [1, A, X] and instrument matrix Q = [1, Z, X]
    W = hcat(ones(Float64, n), Am, Xm)
    Q = hcat(ones(Float64, n), Zm, Xm)
    p = size(W, 2)
    q = size(Q, 2)
    n > q || throw(EstimationError("insufficient observations ($n) for $q instruments/covariates"))

    # Stage 1: W_hat = P_Q W
    QtQ_inv = _safe_inv_sym(Q' * Q)
    W_hat = Q * (QtQ_inv * (Q' * W))

    # Stage 2: beta = (W_hat' W_hat)^{-1} W_hat' Y
    bread = _safe_inv_sym(W_hat' * W_hat)
    beta = bread * (W_hat' * Yv)
    # Structural residuals use ORIGINAL W
    resid = Yv .- (W * beta)

    V = if vcov_type === :classical && clusters === nothing
        s2 = sum(r -> r * r, resid) / max(n - p, 1)
        s2 .* bread
    else
        vt = vcov_type === :classical ? :cr1 : vcov_type
        _sandwich_vcov(
            W_hat, resid, ones(Float64, n), bread, zeros(Float64, n);
            vcov_type = vt, clusters = clusters
        )
    end
    se = Float64[sqrt(max(V[j, j], 0.0)) for j in 1:p]
    zc = _z_crit(alpha)
    ci_lo = beta .- zc .* se
    ci_hi = beta .+ zc .* se
    pvals = Float64[_two_sided_normal_p(beta[j] / max(se[j], 1.0e-300)) for j in 1:p]

    # First-stage partial F-statistic for A[:, 1]
    a1 = Am[:, 1]
    X_exog = hcat(ones(Float64, n), Xm)
    fit_red = _fit_wls(X_exog, a1)
    fit_full = _fit_wls(Q, a1)
    rss_r = sum(r -> r * r, fit_red.residuals)
    rss_f = sum(r -> r * r, fit_full.residuals)
    df2 = max(n - q, 1)
    f1 = rss_f > 1.0e-30 ? ((rss_r - rss_f) / m) / (rss_f / df2) : Inf
    f1 = max(f1, 0.0)
    p_f1 = isfinite(f1) ? ccdf(FDist(m, df2), f1) : 0.0

    ar_ci, ar_unb = _anderson_rubin_ci(Yv, a1, Zm, X_exog, alpha)

    cnames = vcat(
        Symbol[:intercept],
        d == 1 ? Symbol[:treatment] : Symbol[Symbol("A", j) for j in 1:d],
        Symbol[Symbol("X", j) for j in 1:k]
    )
    # Binary Z diagnostics if applicable
    comp = nothing
    itt = nothing
    if m == 1 && all(z -> z == 0.0 || z == 1.0, Zm[:, 1])
        z1 = Int[i for i in 1:n if Zm[i, 1] == 1.0]
        z0 = Int[i for i in 1:n if Zm[i, 1] == 0.0]
        if !isempty(z1) && !isempty(z0)
            comp = mean(a1[z1]) - mean(a1[z0])
            itt = mean(Yv[z1]) - mean(Yv[z0])
        end
    end

    return IVResult(
        :tsls, vcov_type, cnames, beta, se, ci_lo, ci_hi, pvals, V,
        beta[2], se[2], (ci_lo[2], ci_hi[2]), f1, p_f1, comp, itt, ar_ci, ar_unb, n
    )
end

# ------------------------------------------------------------------------------
# 2. Pearl IV Inequalities (Ch. 8.4) & Exact Rational Balke-Pearl / Manski Bounds
# ------------------------------------------------------------------------------

"""
    IVInequalityReport{T <: Real}

Immutable report returned by [`check_pearl_iv_inequalities`](@ref) evaluating Pearl's
testable instrumental variable inequalities (Pearl 2009, Ch. 8.4, Eq. 8.21–8.22):
``\\max_x \\sum_y \\max_z P(y, x \\mid z) \\le 1``. Preserves exact `Rational` types when
supplied rational probabilities.
"""
struct IVInequalityReport{T <: Real}
    satisfied::Bool
    max_lhs::T
    margin::T
    inequalities::Vector{T}
end

function Base.show(io::IO, r::IVInequalityReport)
    print(
        io, "IVInequalityReport(satisfied=", r.satisfied,
        ", max_lhs=", r.max_lhs, ", margin=", r.margin, ")"
    )
    return nothing
end

function _extract_bp_probs(tbl)
    # Returns 8-tuple (p00_0, p00_1, p01_0, p01_1, p10_0, p10_1, p11_0, p11_1)
    # preserving exact Rational type when inputs are Rational!
    if tbl isa AbstractArray && ndims(tbl) == 3 && size(tbl) == (2, 2, 2)
        # Indexed P[y+1, x+1, z+1] = P(Y=y, X=x | Z=z)
        return (
            tbl[1, 1, 1], tbl[1, 1, 2],
            tbl[1, 2, 1], tbl[1, 2, 2],
            tbl[2, 1, 1], tbl[2, 1, 2],
            tbl[2, 2, 1], tbl[2, 2, 2],
        )
    elseif tbl isa NamedTuple || tbl isa AbstractDict
        getk(k) = tbl isa NamedTuple ? getproperty(tbl, k) : tbl[k]
        return (
            getk(:p00_0), getk(:p00_1),
            getk(:p01_0), getk(:p01_1),
            getk(:p10_0), getk(:p10_1),
            getk(:p11_0), getk(:p11_1),
        )
    else
        throw(
            ArgumentError(
                "joint_table must be a 2×2×2 array P[y+1, x+1, z+1] or NamedTuple/Dict with keys (:p00_0, :p00_1, :p01_0, :p01_1, :p10_0, :p10_1, :p11_0, :p11_1)"
            )
        )
    end
end

"""
    check_pearl_iv_inequalities(p_table; atol = 0) -> IVInequalityReport

Evaluate Pearl's (1995; 2009, Ch. 8.4) sharp testable instrumental variable inequalities.

- For a binary `(Y, X, Z)` table (`NamedTuple`/`Dict` with keys `p{y}{x}_{z}` or `2×2×2`
  array `P[y+1, x+1, z+1]`), checks all four inequalities of Eq. (8.21):
  `p00_0 + p10_1 <= 1`, `p01_0 + p11_1 <= 1`, `p10_0 + p00_1 <= 1`, `p11_0 + p01_1 <= 1`.
- For a general `n_y × n_x × n_z` conditional probability array `P[y, x, z] = P(Y=y, X=x | Z=z)`,
  checks Eq. (8.22): ``\\max_x \\sum_y \\max_z P(y, x \\mid z) \\le 1``.
"""
function check_pearl_iv_inequalities(p_table; atol::Real = 0)
    if p_table isa AbstractArray && ndims(p_table) == 3 && size(p_table) != (2, 2, 2)
        ny, nx, nz = size(p_table)
        T = eltype(p_table)
        vals = Vector{T}(undef, nx)
        for x in 1:nx
            s = zero(T)
            for y in 1:ny
                s += maximum(p_table[y, x, z] for z in 1:nz)
            end
            vals[x] = s
        end
        ml = maximum(vals)
        sat = ml <= one(T) + atol
        return IVInequalityReport{T}(sat, ml, one(T) - ml, vals)
    end
    p00_0, p00_1, p01_0, p01_1, p10_0, p10_1, p11_0, p11_1 = _extract_bp_probs(p_table)
    T = promote_type(
        typeof(p00_0), typeof(p00_1), typeof(p01_0), typeof(p01_1),
        typeof(p10_0), typeof(p10_1), typeof(p11_0), typeof(p11_1),
    )
    vals = T[
        T(p00_0) + T(p10_1),
        T(p01_0) + T(p11_1),
        T(p10_0) + T(p00_1),
        T(p11_0) + T(p01_1),
    ]
    ml = maximum(vals)
    tol = T <: Rational ? zero(T) : (atol == 0 ? T(1.0e-12) : T(atol))
    return IVInequalityReport{T}(ml <= one(T) + tol, ml, one(T) - ml, vals)
end

"""
    BalkePearlBounds{T <: Real}

Immutable exact nonparametric partial-identification bounds returned by
[`balke_pearl_bounds`](@ref) (Balke & Pearl 1997; Pearl 2009, Ch. 8.2), preserving exact
`Rational` arithmetic whenever supplied rational probabilities.

Fields:
- `ate_lower`, `ate_upper`: sharp Balke–Pearl bounds on ``\\mathrm{ACE}(X \\to Y)`` (Eq. 8.14a–b).
- `natural_lower`, `natural_upper`: Robins–Manski–Pearl natural bounds (Eq. 8.17).
- `p_y1_do_x1`: sharp `(lower, upper)` bounds on ``P(Y=1 \\mid \\mathrm{do}(X=1))`` (Eq. 8.16).
- `p_y1_do_x0`: sharp `(lower, upper)` bounds on ``P(Y=1 \\mid \\mathrm{do}(X=0))`` (Eq. 8.15).
- `itt`: encouragement effect ``P(Y=1 \\mid Z=1) - P(Y=1 \\mid Z=0)``.
- `iv_inequalities`: [`IVInequalityReport`](@ref) certifying feasibility of the IV model.
- `method::Symbol`: `:closed_form` or `:jump_lp`.
"""
struct BalkePearlBounds{T <: Real}
    ate_lower::T
    ate_upper::T
    natural_lower::T
    natural_upper::T
    p_y1_do_x1::Tuple{T, T}
    p_y1_do_x0::Tuple{T, T}
    itt::T
    iv_inequalities::IVInequalityReport{T}
    method::Symbol
end

function Base.show(io::IO, b::BalkePearlBounds)
    print(
        io, "BalkePearlBounds(ATE ∈ [", b.ate_lower, ", ", b.ate_upper,
        "], natural ∈ [", b.natural_lower, ", ", b.natural_upper,
        "], method=:", b.method, ")"
    )
    return nothing
end

function _balke_pearl_jump_lp(p_vec::Vector{Float64}, optimizer)
    # 16-variable canonical response-type LP (Pearl 2009, Eq. 8.13)
    # p_vec order: [p00_0, p00_1, p01_0, p01_1, p10_0, p10_1, p11_0, p11_1]
    R = zeros(Float64, 8, 16)
    idx(j, k) = 4 * j + k + 1
    for k in (0, 1)
        R[1, idx(0, k)] = 1.0
        R[1, idx(1, k)] = 1.0
        R[2, idx(0, k)] = 1.0
        R[2, idx(2, k)] = 1.0
    end
    for k in (0, 2)
        R[3, idx(2, k)] = 1.0
        R[3, idx(3, k)] = 1.0
        R[4, idx(1, k)] = 1.0
        R[4, idx(3, k)] = 1.0
    end
    for k in (2, 3)
        R[5, idx(0, k)] = 1.0
        R[5, idx(1, k)] = 1.0
        R[6, idx(0, k)] = 1.0
        R[6, idx(2, k)] = 1.0
    end
    for k in (1, 3)
        R[7, idx(2, k)] = 1.0
        R[7, idx(3, k)] = 1.0
        R[8, idx(1, k)] = 1.0
        R[8, idx(3, k)] = 1.0
    end

    c_ace = zeros(Float64, 16)
    c_y1 = zeros(Float64, 16)
    c_y0 = zeros(Float64, 16)
    for j in 0:3
        c_ace[idx(j, 1)] = 1.0
        c_ace[idx(j, 2)] = -1.0
        c_y1[idx(j, 1)] = 1.0
        c_y1[idx(j, 3)] = 1.0
        c_y0[idx(j, 2)] = 1.0
        c_y0[idx(j, 3)] = 1.0
    end

    function _solve_dir(c::Vector{Float64}, minimize::Bool)::Float64
        m = JuMP.Model(optimizer)
        JuMP.set_silent(m)
        JuMP.@variable(m, q[1:16] >= 0.0)
        JuMP.@constraint(m, sum(q) == 1.0)
        JuMP.@constraint(m, R * q .== p_vec)
        if minimize
            JuMP.@objective(m, Min, dot(c, q))
        else
            JuMP.@objective(m, Max, dot(c, q))
        end
        JuMP.optimize!(m)
        st = JuMP.termination_status(m)
        (st == JuMP.OPTIMAL || st == JuMP.LOCALLY_SOLVED) ||
            throw(EstimationError("Balke-Pearl JuMP LP failed with status $st"))
        return Float64(JuMP.objective_value(m))
    end

    ate_lo = _solve_dir(c_ace, true)
    ate_hi = _solve_dir(c_ace, false)
    y1_lo = _solve_dir(c_y1, true)
    y1_hi = _solve_dir(c_y1, false)
    y0_lo = _solve_dir(c_y0, true)
    y0_hi = _solve_dir(c_y0, false)
    return ate_lo, ate_hi, (y1_lo, y1_hi), (y0_lo, y0_hi)
end

"""
    balke_pearl_bounds(joint_table; optimizer = nothing) -> BalkePearlBounds
    balke_pearl_bounds(Z, X, Y; exact_rational = false, optimizer = nothing) -> BalkePearlBounds

Compute exact Balke & Pearl (1997) sharp nonparametric bounds on the Average Causal Effect
``\\mathrm{ACE}(X \\to Y)`` and arm-specific interventional probabilities
``P(Y=1 \\mid \\mathrm{do}(X=x))`` under imperfect compliance (Pearl 2009, Ch. 8.2,
Eqs. 8.13–8.17).

- When `optimizer === nothing` (default), uses the exact closed-form Balke–Pearl 1997 dual
  vertex formulas, preserving exact `Rational` arithmetic when given `Rational` inputs.
- When a JuMP `optimizer` (e.g., `HiGHS.Optimizer`) is passed, solves the 16-variable
  canonical-partition linear programme (Eq. 8.13) directly via `JuMP`.
"""
function balke_pearl_bounds(joint_table; optimizer = nothing)
    p00_0, p00_1, p01_0, p01_1, p10_0, p10_1, p11_0, p11_1 = _extract_bp_probs(joint_table)
    T = promote_type(
        typeof(p00_0), typeof(p00_1), typeof(p01_0), typeof(p01_1),
        typeof(p10_0), typeof(p10_1), typeof(p11_0), typeof(p11_1),
    )
    T = T <: Integer ? Rational{Int} : T
    a00_0, a00_1 = T(p00_0), T(p00_1)
    a01_0, a01_1 = T(p01_0), T(p01_1)
    a10_0, a10_1 = T(p10_0), T(p10_1)
    a11_0, a11_1 = T(p11_0), T(p11_1)

    tol = T <: Rational ? zero(T) : T(1.0e-9)
    for (name, val) in (
            (:p00_0, a00_0), (:p00_1, a00_1), (:p01_0, a01_0), (:p01_1, a01_1),
            (:p10_0, a10_0), (:p10_1, a10_1), (:p11_0, a11_0), (:p11_1, a11_1),
        )
        val >= -tol || throw(ArgumentError("probability $name must be nonnegative, got $val"))
    end
    s0 = a00_0 + a01_0 + a10_0 + a11_0
    s1 = a00_1 + a01_1 + a10_1 + a11_1
    abs(s0 - one(T)) <= tol ||
        throw(ArgumentError("P(y, x | z=0) must sum to 1, got $s0"))
    abs(s1 - one(T)) <= tol ||
        throw(ArgumentError("P(y, x | z=1) must sum to 1, got $s1"))

    iv_rep = check_pearl_iv_inequalities(
        (
            p00_0 = a00_0, p00_1 = a00_1, p01_0 = a01_0, p01_1 = a01_1,
            p10_0 = a10_0, p10_1 = a10_1, p11_0 = a11_0, p11_1 = a11_1,
        )
    )
    iv_rep.satisfied ||
        throw(
        EstimationError(
            "table violates Pearl's IV inequalities (max LHS = $(iv_rep.max_lhs) > 1); IV model is infeasible"
        )
    )

    py1_z1 = a10_1 + a11_1
    py1_z0 = a10_0 + a11_0
    itt = py1_z1 - py1_z0
    nat_lo = itt - a10_1 - a01_0
    nat_hi = itt + a00_1 + a11_0

    if optimizer !== nothing
        pvec = Float64[a00_0, a00_1, a01_0, a01_1, a10_0, a10_1, a11_0, a11_1]
        lo, hi, y1_b, y0_b = _balke_pearl_jump_lp(pvec, optimizer)
        iv_f = IVInequalityReport{Float64}(
            iv_rep.satisfied, Float64(iv_rep.max_lhs), Float64(iv_rep.margin),
            Float64.(iv_rep.inequalities)
        )
        return BalkePearlBounds{Float64}(
            lo, hi, Float64(nat_lo), Float64(nat_hi), y1_b, y0_b, Float64(itt), iv_f, :jump_lp
        )
    end

    # Exact Balke & Pearl (1997) closed-form sharp bounds (Pearl 2009, Eqs. 8.14a-b, 8.15-8.16)
    ate_lo = max(
        a11_1 + a00_0 - one(T),
        a11_0 + a00_1 - one(T),
        a11_0 - a11_1 - a10_1 - a01_0 - a10_0,
        a11_1 - a11_0 - a10_0 - a01_1 - a10_1,
        -a01_1 - a10_1,
        -a01_0 - a10_0,
        a00_1 - a01_1 - a10_1 - a01_0 - a00_0,
        a00_0 - a01_0 - a10_0 - a01_1 - a00_1,
    )
    ate_hi = min(
        one(T) - a01_1 - a10_0,
        one(T) - a01_0 - a10_1,
        -a01_0 + a01_1 + a00_1 + a11_0 + a00_0,
        -a01_1 + a11_1 + a00_1 + a01_0 + a00_0,
        a11_1 + a00_1,
        a11_0 + a00_0,
        -a10_1 + a11_1 + a00_1 + a11_0 + a10_0,
        -a10_0 + a11_0 + a00_0 + a11_1 + a10_1,
    )
    y0_lo = max(
        a10_0 + a11_0 - a00_1 - a11_1,
        a10_1,
        a10_0,
        a01_0 + a10_0 - a00_1 - a01_1,
    )
    y0_hi = min(
        a01_0 + a10_0 + a10_1 + a11_1,
        one(T) - a00_1,
        one(T) - a00_0,
        a10_0 + a11_0 + a01_1 + a10_1,
    )
    y1_lo = max(
        a11_0,
        a11_1,
        -a00_0 - a01_0 + a00_1 + a11_1,
        -a00_1 - a01_1 + a00_0 + a11_0,
    )
    y1_hi = min(
        one(T) - a01_1,
        one(T) - a01_0,
        a00_0 + a11_0 + a10_1 + a11_1,
        a10_0 + a11_0 + a00_1 + a11_1,
    )
    return BalkePearlBounds{T}(
        ate_lo, ate_hi, nat_lo, nat_hi, (y1_lo, y1_hi), (y0_lo, y0_hi),
        itt, iv_rep, :closed_form
    )
end

function balke_pearl_bounds(
        Z::AbstractVector{<:Real},
        X::AbstractVector{<:Real},
        Y::AbstractVector{<:Real};
        exact_rational::Bool = false,
        optimizer = nothing
    )
    Zv = _to_binary_vector(Z, "Z")
    Xv = _to_binary_vector(X, "X")
    Yv = _to_binary_vector(Y, "Y")
    n = length(Zv)
    (length(Xv) == n && length(Yv) == n) ||
        throw(DimensionMismatch("Z, X, and Y must have equal length"))
    c = zeros(Int, 2, 2, 2)
    @inbounds for i in 1:n
        c[Int(Yv[i]) + 1, Int(Xv[i]) + 1, Int(Zv[i]) + 1] += 1
    end
    n0 = sum(c[:, :, 1])
    n1 = sum(c[:, :, 2])
    (n0 > 0 && n1 > 0) ||
        throw(EstimationError("need positive counts in both Z = 0 and Z = 1 arms"))
    if exact_rational
        P = Array{Rational{Int}, 3}(undef, 2, 2, 2)
        for y in 1:2, x in 1:2
            P[y, x, 1] = c[y, x, 1] // n0
            P[y, x, 2] = c[y, x, 2] // n1
        end
        return balke_pearl_bounds(P; optimizer = optimizer)
    end
    Pf = Array{Float64, 3}(undef, 2, 2, 2)
    for y in 1:2, x in 1:2
        Pf[y, x, 1] = c[y, x, 1] / n0
        Pf[y, x, 2] = c[y, x, 2] / n1
    end
    return balke_pearl_bounds(Pf; optimizer = optimizer)
end

"""
    ManskiBounds{T <: Real}

Immutable partial-identification bounds returned by [`manski_bounds`](@ref) (Manski 1990,
1997) under either no assumptions (`:none`) or Monotone Treatment Response (`:positive` or
`:negative`). Preserves exact `Rational` arithmetic when given `Rational` summary inputs.
"""
struct ManskiBounds{T <: Real}
    mtr::Symbol
    ate_lower::T
    ate_upper::T
    e_y1_bounds::Tuple{T, T}
    e_y0_bounds::Tuple{T, T}
    naive_diff::T
end

function Base.show(io::IO, b::ManskiBounds)
    print(
        io, "ManskiBounds(mtr=:", b.mtr, ", ATE ∈ [", b.ate_lower, ", ", b.ate_upper, "])"
    )
    return nothing
end

"""
    manski_bounds(p_treated::Real, ey_treated::Real, ey_control::Real;
                  y_min = 0, y_max = 1, mtr = :none) -> ManskiBounds
    manski_bounds(A::AbstractVector, Y::AbstractVector;
                  y_min = nothing, y_max = nothing, mtr = :none) -> ManskiBounds

Compute exact Manski (1990, 1997) worst-case (`mtr = :none`) or Monotone Treatment
Response (`mtr = :positive` assuming ``Y^1 \\ge Y^0``, or `mtr = :negative` assuming
``Y^1 \\le Y^0``) partial-identification bounds on ``E[Y^1]``, ``E[Y^0]``, and
``\\mathrm{ATE} = E[Y^1] - E[Y^0]``.
"""
function manski_bounds(
        p_treated::Real,
        ey_treated::Real,
        ey_control::Real;
        y_min::Real = 0,
        y_max::Real = 1,
        mtr::Symbol = :none
    )
    mtr in (:none, :positive, :negative) ||
        throw(ArgumentError("mtr must be :none, :positive, or :negative, got :$mtr"))
    T = promote_type(
        typeof(p_treated), typeof(ey_treated), typeof(ey_control),
        typeof(y_min), typeof(y_max),
    )
    T = T <: Integer ? Rational{Int} : T
    p1 = T(p_treated)
    p0 = one(T) - p1
    y1 = T(ey_treated)
    y0 = T(ey_control)
    ymin = T(y_min)
    ymax = T(y_max)
    (zero(T) <= p1 <= one(T)) || throw(ArgumentError("p_treated must lie in [0, 1]"))
    ymin <= ymax || throw(ArgumentError("y_min must be <= y_max"))
    (ymin <= y1 <= ymax && ymin <= y0 <= ymax) ||
        throw(ArgumentError("conditional means must lie in [y_min, y_max]"))

    ey_obs = p1 * y1 + p0 * y0
    e1_lo = p1 * y1 + p0 * ymin
    e1_hi = p1 * y1 + p0 * ymax
    e0_lo = p0 * y0 + p1 * ymin
    e0_hi = p0 * y0 + p1 * ymax

    if mtr === :positive
        e1_lo = max(e1_lo, ey_obs)
        e0_hi = min(e0_hi, ey_obs)
        ate_lo = zero(T)
        ate_hi = e1_hi - e0_lo
    elseif mtr === :negative
        e1_hi = min(e1_hi, ey_obs)
        e0_lo = max(e0_lo, ey_obs)
        ate_lo = e1_lo - e0_hi
        ate_hi = zero(T)
    else
        ate_lo = e1_lo - e0_hi
        ate_hi = e1_hi - e0_lo
    end
    return ManskiBounds{T}(mtr, ate_lo, ate_hi, (e1_lo, e1_hi), (e0_lo, e0_hi), y1 - y0)
end

function manski_bounds(
        A::AbstractVector{<:Real},
        Y::AbstractVector{<:Real};
        y_min::Union{Nothing, Real} = nothing,
        y_max::Union{Nothing, Real} = nothing,
        mtr::Symbol = :none
    )::ManskiBounds{Float64}
    Av = _to_binary_vector(A, "A")
    Yv = _to_float_vector(Y, "Y")
    length(Av) == length(Yv) || throw(DimensionMismatch("length(A) != length(Y)"))
    idx1 = Int[i for i in eachindex(Av) if Av[i] == 1.0]
    idx0 = Int[i for i in eachindex(Av) if Av[i] == 0.0]
    (isempty(idx1) || isempty(idx0)) &&
        throw(EstimationError("manski_bounds requires both treated and control units"))
    ymin = y_min === nothing ? minimum(Yv) : Float64(y_min)
    ymax = y_max === nothing ? maximum(Yv) : Float64(y_max)
    return manski_bounds(
        length(idx1) / length(Av), mean(Yv[idx1]), mean(Yv[idx0]);
        y_min = ymin, y_max = ymax, mtr = mtr
    )
end

# ------------------------------------------------------------------------------
# 3. Structural Causal Models & Exact Counterfactuals (Pearl Ch. 7)
# ------------------------------------------------------------------------------

"""
    StructuralCausalModel(dag::CausalDAG, equations::AbstractDict{Symbol, <:Function},
                          exogenous_worlds::AbstractVector{<:Tuple{<:AbstractDict{Symbol}, <:Real}})

Discrete Structural Causal Model (SCM; Pearl 2009, Definition 7.1.1) pairing a
[`CausalDAG`](@ref) over endogenous variables `V`, deterministic structural equations
`v => f_v(values::Dict{Symbol, Any}, u::Dict{Symbol, Any})`, and a discrete probability
distribution over exogenous noise worlds `exogenous_worlds = [(u_dict, prob), ...]`.

Supports exact 3-step Abduction–Action–Prediction counterfactual inference via
[`evaluate_counterfactual`](@ref).
"""
struct StructuralCausalModel
    dag::CausalDAG
    equations::Dict{Symbol, Function}
    exogenous_worlds::Vector{Tuple{Dict{Symbol, Any}, Float64}}

    function StructuralCausalModel(
            dag::CausalDAG,
            equations::AbstractDict{Symbol, <:Function},
            exogenous_worlds::AbstractVector
        )
        eqs = Dict{Symbol, Function}()
        for v in dag.vertices
            haskey(equations, v) ||
                throw(CausalGraphError("missing structural equation for vertex :$v"))
            eqs[v] = equations[v]
        end
        isempty(exogenous_worlds) &&
            throw(ArgumentError("exogenous_worlds must be non-empty"))
        worlds = Tuple{Dict{Symbol, Any}, Float64}[]
        tot = 0.0
        for item in exogenous_worlds
            u_raw, p_raw = item[1], Float64(item[2])
            (isfinite(p_raw) && p_raw >= 0.0) ||
                throw(ArgumentError("exogenous probability must be finite and nonnegative"))
            ud = Dict{Symbol, Any}(Symbol(k) => v for (k, v) in pairs(u_raw))
            push!(worlds, (ud, p_raw))
            tot += p_raw
        end
        tot > 0.0 || throw(ArgumentError("exogenous world probabilities must sum to > 0"))
        norm_worlds = Tuple{Dict{Symbol, Any}, Float64}[(u, p / tot) for (u, p) in worlds]
        return new(dag, eqs, norm_worlds)
    end
end

function Base.show(io::IO, scm::StructuralCausalModel)
    print(
        io, "StructuralCausalModel(", length(scm.dag.vertices), " endogenous vars, ",
        length(scm.exogenous_worlds), " exogenous worlds)"
    )
    return nothing
end

"""
    LinearGaussianSCM(variables::AbstractVector{Symbol}, B::AbstractMatrix{<:Real},
                      intercepts::AbstractVector{<:Real}, noise_cov::AbstractMatrix{<:Real})

Linear-Gaussian Structural Causal Model ``V = B V + \\mu + \\varepsilon``,
``\\varepsilon \\sim \\mathcal{N}(0, \\Sigma)``, where `B` encodes direct linear causal
effects (`B[i, j]` is the structural effect of `variables[j]` on `variables[i]`) and
defines an acyclic graph. Supports exact analytical 3-step Abduction–Action–Prediction
counterfactual distributions via [`evaluate_counterfactual`](@ref) (Pearl 2009, Ch. 7).
"""
struct LinearGaussianSCM
    variables::Vector{Symbol}
    B::Matrix{Float64}
    intercepts::Vector{Float64}
    noise_cov::Matrix{Float64}
    dag::CausalDAG

    function LinearGaussianSCM(
            variables::AbstractVector{Symbol},
            B::AbstractMatrix{<:Real},
            intercepts::AbstractVector{<:Real},
            noise_cov::AbstractMatrix{<:Real}
        )
        vars = collect(Symbol, variables)
        allunique(vars) || throw(CausalGraphError("variables must be unique"))
        n = length(vars)
        Bm = _to_float_matrix(B, "B")
        mu = _to_float_vector(intercepts, "intercepts")
        Sig = _to_float_matrix(noise_cov, "noise_cov")
        size(Bm) == (n, n) || throw(DimensionMismatch("B must be $n × $n"))
        length(mu) == n || throw(DimensionMismatch("intercepts length must be $n"))
        size(Sig) == (n, n) || throw(DimensionMismatch("noise_cov must be $n × $n"))

        edges = Pair{Symbol, Symbol}[]
        for i in 1:n, j in 1:n
            if abs(Bm[i, j]) > 0.0
                push!(edges, vars[j] => vars[i])
            end
        end
        dag = CausalDAG(vars, edges)
        return new(vars, Bm, mu, 0.5 .* (Sig .+ Sig'), dag)
    end
end

function Base.show(io::IO, scm::LinearGaussianSCM)
    print(io, "LinearGaussianSCM(", length(scm.variables), " variables)")
    return nothing
end

"""
    CounterfactualResult

Immutable result returned by [`evaluate_counterfactual`](@ref):
- For a discrete [`StructuralCausalModel`](@ref): exact counterfactual posterior
  distribution `distribution::Dict{Any, Float64}`, `expectation::Float64`, and factual
  evidence probability `evidence_probability`.
- For a [`LinearGaussianSCM`](@ref): exact analytical Gaussian counterfactual mean
  `expectation::Float64`, variance `variance::Float64`, and full posterior counterfactual
  mean vector `full_mean` / covariance `full_cov`.
"""
struct CounterfactualResult
    query::Symbol
    expectation::Float64
    variance::Float64
    distribution::Union{Nothing, Dict{Any, Float64}}
    evidence_probability::Float64
    full_mean::Union{Nothing, Vector{Float64}}
    full_cov::Union{Nothing, Matrix{Float64}}
end

function Base.show(io::IO, r::CounterfactualResult)
    print(
        io, "CounterfactualResult(query=:", r.query,
        ", E=", round(r.expectation; digits = 4),
        ", Var=", round(r.variance; digits = 4), ")"
    )
    return nothing
end

function _eval_scm_world(
        scm::StructuralCausalModel,
        u::Dict{Symbol, Any},
        intervention::Dict{Symbol, Any}
    )::Dict{Symbol, Any}
    vals = Dict{Symbol, Any}()
    for v in scm.dag.topo_order
        if haskey(intervention, v)
            vals[v] = intervention[v]
        else
            vals[v] = scm.equations[v](vals, u)
        end
    end
    return vals
end

"""
    evaluate_counterfactual(scm::StructuralCausalModel, evidence, intervention, query::Symbol) -> CounterfactualResult
    evaluate_counterfactual(scm::LinearGaussianSCM, evidence, intervention, query::Symbol) -> CounterfactualResult

Execute Pearl's exact three-step counterfactual algorithm (Abduction–Action–Prediction;
Pearl 2009, Theorem 7.1.7):
1. **Abduction**: update exogenous distribution ``P(U \\mid \\mathrm{evidence})``.
2. **Action**: apply surgical intervention ``\\mathrm{do}(\\mathrm{intervention})``.
3. **Prediction**: evaluate the counterfactual distribution and expectation of `query`.
"""
function evaluate_counterfactual(
        scm::StructuralCausalModel,
        evidence::AbstractDict{Symbol},
        intervention::AbstractDict{Symbol},
        query::Symbol
    )::CounterfactualResult
    query in scm.dag.vertices ||
        throw(IdentificationError("query :$query is not in SCM vertices"))
    ev_dict = Dict{Symbol, Any}(k => v for (k, v) in pairs(evidence))
    do_dict = Dict{Symbol, Any}(k => v for (k, v) in pairs(intervention))
    empty_do = Dict{Symbol, Any}()

    # Step 1 (Abduction): filter worlds matching evidence
    post_worlds = Tuple{Dict{Symbol, Any}, Float64}[]
    ev_prob = 0.0
    for (u, p) in scm.exogenous_worlds
        p == 0.0 && continue
        factual = _eval_scm_world(scm, u, empty_do)
        matches = true
        for (k, v) in pairs(ev_dict)
            if factual[k] != v
                matches = false
                break
            end
        end
        if matches
            push!(post_worlds, (u, p))
            ev_prob += p
        end
    end
    ev_prob > 0.0 ||
        throw(IdentificationError("factual evidence has zero probability under the SCM"))

    # Steps 2 & 3 (Action + Prediction)
    dist = Dict{Any, Float64}()
    for (u, p) in post_worlds
        cf = _eval_scm_world(scm, u, do_dict)
        qval = cf[query]
        dist[qval] = get(dist, qval, 0.0) + p / ev_prob
    end
    exp_val = NaN
    var_val = NaN
    all_real = true
    for k in keys(dist)
        if !(k isa Real)
            all_real = false
            break
        end
    end
    if all_real
        m = 0.0
        for (k, prob) in pairs(dist)
            m += Float64(k) * prob
        end
        v = 0.0
        for (k, prob) in pairs(dist)
            v += (Float64(k) - m)^2 * prob
        end
        exp_val = m
        var_val = max(v, 0.0)
    end
    return CounterfactualResult(query, exp_val, var_val, dist, ev_prob, nothing, nothing)
end

function evaluate_counterfactual(
        scm::LinearGaussianSCM,
        evidence::AbstractDict{Symbol, <:Real},
        intervention::AbstractDict{Symbol, <:Real},
        query::Symbol
    )::CounterfactualResult
    n = length(scm.variables)
    vidx = Dict{Symbol, Int}(v => i for (i, v) in enumerate(scm.variables))
    haskey(vidx, query) || throw(IdentificationError("query :$query is not in SCM variables"))

    I_n = Matrix{Float64}(I, n, n)
    A_inv = inv(I_n .- scm.B) # V = A_inv * (mu + eps)
    mu_V = A_inv * scm.intercepts
    Sig_V = A_inv * scm.noise_cov * A_inv'
    Cov_eps_V = scm.noise_cov * A_inv'

    # Step 1 (Abduction): posterior of eps | V_E = v_E
    ev_keys = collect(keys(evidence))
    if isempty(ev_keys)
        mu_eps_post = zeros(Float64, n)
        Sig_eps_post = copy(scm.noise_cov)
    else
        e_idx = Int[vidx[k] for k in ev_keys]
        v_obs = Float64[Float64(evidence[k]) for k in ev_keys]
        Sig_EE = Sig_V[e_idx, e_idx]
        Sig_EE_inv = _safe_inv_sym(Matrix{Float64}(Sig_EE))
        C_eE = Cov_eps_V[:, e_idx]
        mu_eps_post = C_eE * (Sig_EE_inv * (v_obs .- mu_V[e_idx]))
        Sig_eps_post = scm.noise_cov .- C_eE * Sig_EE_inv * C_eE'
        Sig_eps_post = 0.5 .* (Sig_eps_post .+ Sig_eps_post')
    end

    # Step 2 (Action): mutilated B_x, mu_x, and zeroed noise on intervened rows
    B_x = copy(scm.B)
    mu_x = copy(scm.intercepts)
    eps_mu_x = copy(mu_eps_post)
    eps_cov_x = copy(Sig_eps_post)
    for (k, val) in pairs(intervention)
        haskey(vidx, k) || throw(IdentificationError("intervention :$k is not in SCM variables"))
        idx = vidx[k]
        B_x[idx, :] .= 0.0
        mu_x[idx] = Float64(val)
        eps_mu_x[idx] = 0.0
        eps_cov_x[idx, :] .= 0.0
        eps_cov_x[:, idx] .= 0.0
    end

    # Step 3 (Prediction): V_x = (I - B_x)^{-1} * (mu_x + eps_x)
    Ax_inv = inv(I_n .- B_x)
    cf_mean = Ax_inv * (mu_x .+ eps_mu_x)
    cf_cov = Ax_inv * eps_cov_x * Ax_inv'
    cf_cov = 0.5 .* (cf_cov .+ cf_cov')
    qi = vidx[query]
    return CounterfactualResult(
        query, cf_mean[qi], max(cf_cov[qi, qi], 0.0), nothing, 1.0, cf_mean, cf_cov
    )
end

# ------------------------------------------------------------------------------
# 4. Probabilities of Causation: PN, PS, PNS (Tian-Pearl 2000; Pearl Ch. 9)
# ------------------------------------------------------------------------------

"""
    CausationProbabilities{T <: Real}

Immutable Tian & Pearl (2000) / Pearl (2009, Ch. 9) bounds (or point-identified values
under monotonicity) for the three counterfactual Probabilities of Causation:
- `pns::Tuple{T, T}`: Probability of Necessity and Sufficiency ``P(Y_1=1, Y_0=0)``.
- `pn::Tuple{T, T}`: Probability of Necessity ``P(Y_0=0 \\mid X=1, Y=1)``.
- `ps::Tuple{T, T}`: Probability of Sufficiency ``P(Y_1=1 \\mid X=0, Y=0)``.
- `point_identified::Bool`: `true` when monotonicity + interventional/exogenous info
  collapses all three bounds to exact point values.
"""
struct CausationProbabilities{T <: Real}
    pns::Tuple{T, T}
    pn::Tuple{T, T}
    ps::Tuple{T, T}
    point_identified::Bool
    exogenous::Bool
    monotonic::Bool
end

function Base.show(io::IO, c::CausationProbabilities)
    print(
        io, "CausationProbabilities(PNS=", c.pns,
        ", PN=", c.pn, ", PS=", c.ps,
        ", point_identified=", c.point_identified, ")"
    )
    return nothing
end

"""
    probabilities_of_causation(p00, p01, p10, p11; p_y1_do_x1 = nothing,
                               p_y1_do_x0 = nothing, exogenous = false,
                               monotonic = false) -> CausationProbabilities
    probabilities_of_causation(X::AbstractVector, Y::AbstractVector; kwargs...) -> CausationProbabilities

Compute exact Tian & Pearl (2000) sharp bounds on Probability of Necessity and Sufficiency
(`PNS`), Probability of Necessity (`PN`), and Probability of Sufficiency (`PS`) fusing
observational joint probabilities ``p_{xy} = P(X=x, Y=y)`` with optional experimental
probabilities ``P(Y=1 \\mid \\mathrm{do}(X=1))`` and ``P(Y=1 \\mid \\mathrm{do}(X=0))``
(Pearl 2009, Ch. 9, Theorems 9.2.10, 9.2.14, 9.2.15).

Preserves exact `Rational` arithmetic when given `Rational` inputs.
"""
function probabilities_of_causation(
        p00::Real,
        p01::Real,
        p10::Real,
        p11::Real;
        p_y1_do_x1::Union{Nothing, Real} = nothing,
        p_y1_do_x0::Union{Nothing, Real} = nothing,
        exogenous::Bool = false,
        monotonic::Bool = false
    )
    # Determine exact element type
    ts = Type[typeof(p00), typeof(p01), typeof(p10), typeof(p11)]
    p_y1_do_x1 === nothing || push!(ts, typeof(p_y1_do_x1))
    p_y1_do_x0 === nothing || push!(ts, typeof(p_y1_do_x0))
    T = promote_type(ts...)
    T = T <: Integer ? Rational{Int} : T

    a00, a01, a10, a11 = T(p00), T(p01), T(p10), T(p11)
    tol = T <: Rational ? zero(T) : T(1.0e-9)
    (a00 >= -tol && a01 >= -tol && a10 >= -tol && a11 >= -tol) ||
        throw(ArgumentError("joint probabilities must be nonnegative"))
    abs((a00 + a01 + a10 + a11) - one(T)) <= tol ||
        throw(ArgumentError("joint probabilities p00+p01+p10+p11 must sum to 1"))

    px1 = a10 + a11
    px0 = a00 + a01
    py1 = a01 + a11

    has_exp = (p_y1_do_x1 !== nothing && p_y1_do_x0 !== nothing) || exogenous
    if has_exp
        py_x1 = p_y1_do_x1 !== nothing ? T(p_y1_do_x1) :
            (px1 > zero(T) ? a11 / px1 : zero(T))
        py_x0 = p_y1_do_x0 !== nothing ? T(p_y1_do_x0) :
            (px0 > zero(T) ? a01 / px0 : zero(T))
        py0_x0 = one(T) - py_x0

        if monotonic
            pns_val = py_x1 - py_x0
            pn_val = a11 > zero(T) ? (py1 - py_x0) / a11 : zero(T)
            ps_val = a00 > zero(T) ? (py_x1 - py1) / a00 : zero(T)
            return CausationProbabilities{T}(
                (pns_val, pns_val), (pn_val, pn_val), (ps_val, ps_val),
                true, exogenous, true
            )
        end

        # Tian & Pearl (2000) general sharp bounds fusing observational + experimental data
        pns_lo = max(zero(T), py_x1 - py_x0, py1 - py_x0, py_x1 - py1)
        pns_hi = min(py_x1, py0_x0, a11 + a00, py_x1 - py_x0 + a10 + a01)

        pn_lo = a11 > zero(T) ? max(zero(T), (py1 - py_x0) / a11) : zero(T)
        pn_hi = a11 > zero(T) ? min(one(T), (py0_x0 - a00) / a11) : one(T)

        ps_lo = a00 > zero(T) ? max(zero(T), (py_x1 - py1) / a00) : zero(T)
        ps_hi = a00 > zero(T) ? min(one(T), (py_x1 - a11) / a00) : one(T)

        return CausationProbabilities{T}(
            (pns_lo, pns_hi), (pn_lo, pn_hi), (ps_lo, ps_hi),
            false, exogenous, false
        )
    end

    # Purely observational sharp bounds (Tian & Pearl 2000)
    pns_lo = zero(T)
    pns_hi = a11 + a00
    pn_lo = zero(T)
    pn_hi = one(T)
    ps_lo = zero(T)
    ps_hi = one(T)
    return CausationProbabilities{T}(
        (pns_lo, pns_hi), (pn_lo, pn_hi), (ps_lo, ps_hi),
        false, false, monotonic
    )
end

function probabilities_of_causation(
        X::AbstractVector{<:Real},
        Y::AbstractVector{<:Real};
        exact_rational::Bool = false,
        kwargs...
    )
    Xv = _to_binary_vector(X, "X")
    Yv = _to_binary_vector(Y, "Y")
    n = length(Xv)
    length(Yv) == n || throw(DimensionMismatch("length(X) != length(Y)"))
    c00 = c01 = c10 = c11 = 0
    @inbounds for i in 1:n
        if Xv[i] == 0.0 && Yv[i] == 0.0
            c00 += 1
        elseif Xv[i] == 0.0 && Yv[i] == 1.0
            c01 += 1
        elseif Xv[i] == 1.0 && Yv[i] == 0.0
            c10 += 1
        else
            c11 += 1
        end
    end
    if exact_rational
        return probabilities_of_causation(c00 // n, c01 // n, c10 // n, c11 // n; kwargs...)
    end
    return probabilities_of_causation(c00 / n, c01 / n, c10 / n, c11 / n; kwargs...)
end

# ------------------------------------------------------------------------------
# 5. Causal Mediation Analysis (Pearl Ch. 4.5, Imai-Keele-Tingley, What If Ch. 23)
# ------------------------------------------------------------------------------

"""
    MediationSensitivityCurve

Imai, Keele & Yamamoto (2010) mediation sensitivity curve over mediator–outcome error
correlation ``\\rho \\in (-1, 1)``, reporting `rho_grid`, `nie_at_rho` (ACME as a function
of ``\\rho``), and `rho_zero` (the critical confounding correlation ``\\rho^*`` where the
natural indirect effect vanishes).
"""
struct MediationSensitivityCurve
    rho_grid::Vector{Float64}
    nie_at_rho::Vector{Float64}
    rho_zero::Float64
end

"""
    CausalMediationResult

Immutable result returned by [`fit_causal_mediation`](@ref) reporting Pearl's Mediation
Formula decomposition (CDE, NDE, NIE, total effect, proportion mediated), Hernán & Robins
(2026, Ch. 23) separable direct/indirect effects, nonparametric bootstrap SEs/CIs, and
Imai–Keele–Tingley confounding sensitivity [`MediationSensitivityCurve`](@ref).
"""
struct CausalMediationResult
    method::Symbol
    interaction::Bool
    cde::Float64
    nde_control::Float64
    nde_treated::Float64
    nde_average::Float64
    nie_control::Float64
    nie_treated::Float64
    nie_average::Float64
    total_effect::Float64
    proportion_mediated::Float64
    separable_direct::Float64
    separable_indirect::Float64
    nde_se::Float64
    nie_se::Float64
    total_se::Float64
    nde_ci::Tuple{Float64, Float64}
    nie_ci::Tuple{Float64, Float64}
    total_ci::Tuple{Float64, Float64}
    sensitivity::Union{Nothing, MediationSensitivityCurve}
    n::Int
end

function Base.show(io::IO, r::CausalMediationResult)
    print(
        io, "CausalMediationResult(method=:", r.method,
        ", NDE=", round(r.nde_control; digits = 4),
        ", NIE=", round(r.nie_treated; digits = 4),
        ", TE=", round(r.total_effect; digits = 4),
        ", prop_med=", round(r.proportion_mediated; digits = 3), ")"
    )
    return nothing
end

function _linear_mediation_point(
        Av::Vector{Float64},
        Mv::Vector{Float64},
        Yv::Vector{Float64},
        Lm::Matrix{Float64},
        interaction::Bool,
        cde_m::Float64
    )
    n, p_l = size(Lm)
    # Mediator model: M = a0 + a1*A + aL*L
    Xm = hcat(ones(Float64, n), Av, Lm)
    fit_m = _fit_wls(Xm, Mv)
    a0 = fit_m.beta[1]
    a1 = fit_m.beta[2]
    aL = p_l > 0 ? fit_m.beta[3:(2 + p_l)] : Float64[]

    # Outcome model: Y = b0 + b1*A + b2*M (+ b3*A*M) + bL*L
    if interaction
        Xy = hcat(ones(Float64, n), Av, Mv, Av .* Mv, Lm)
    else
        Xy = hcat(ones(Float64, n), Av, Mv, Lm)
    end
    fit_y = _fit_wls(Xy, Yv)
    b1 = fit_y.beta[2]
    b2 = fit_y.beta[3]
    b3 = interaction ? fit_y.beta[4] : 0.0

    lbar = p_l > 0 ? vec(mean(Lm; dims = 1)) : Float64[]
    m0_bar = a0 + (p_l > 0 ? dot(aL, lbar) : 0.0)
    m1_bar = m0_bar + a1

    cde = b1 + b3 * cde_m
    # NDE(0) = E[Y(1, M(0)) - Y(0, M(0))] = b1 + b3 * E[M(0)]
    nde0 = b1 + b3 * m0_bar
    # NDE(1) = E[Y(1, M(1)) - Y(0, M(1))] = b1 + b3 * E[M(1)]
    nde1 = b1 + b3 * m1_bar
    # NIE(0) = E[Y(0, M(1)) - Y(0, M(0))] = a1 * b2
    nie0 = a1 * b2
    # NIE(1) = E[Y(1, M(1)) - Y(1, M(0))] = a1 * (b2 + b3)
    nie1 = a1 * (b2 + b3)
    te = nde0 + nie1 # == nde1 + nie0 identically

    return cde, nde0, nde1, nie0, nie1, te, a1, b2, b3, fit_m.sigma, fit_y.sigma
end

"""
    fit_causal_mediation(A, M, Y, L = nothing; method = :linear, interaction = false,
                         cde_m = 0.0, rho_grid = collect(-0.9:0.1:0.9),
                         n_boot = 200, alpha = 0.05, rng = Xoshiro(42)) -> CausalMediationResult

Perform causal mediation analysis unifying Pearl's Mediation Formula (Pearl 2009, Ch. 4.5),
Imai, Keele & Tingley (2010) parametric mediation & confounding sensitivity (`rho_grid`),
and Hernán & Robins (2026, Ch. 23) separable direct/indirect effects.

- `method = :linear` (default, matching `mediation::mediate` for linear mediator/outcome
  models): computes CDE at `M = cde_m`, `nde_control` (ADE0), `nde_treated` (ADE1),
  `nie_control` (ACME0), `nie_treated` (ACME1), total effect, proportion mediated,
  bootstrap CIs, and exact Imai–Keele–Yamamoto sensitivity curve `ACME(ρ)`.
- `method = :discrete`: evaluates Pearl's nonparametric discrete Mediation Formula directly
  over empirical conditional expectations and mediator distributions.
"""
function fit_causal_mediation(
        A::AbstractVector{<:Real},
        M::AbstractVector{<:Real},
        Y::AbstractVector{<:Real},
        L::Union{Nothing, AbstractMatrix{<:Real}, AbstractVector{<:Real}} = nothing;
        method::Symbol = :linear,
        interaction::Bool = false,
        cde_m::Float64 = 0.0,
        rho_grid::AbstractVector{<:Real} = collect(-0.9:0.1:0.9),
        n_boot::Int = 200,
        alpha::Float64 = _DEFAULT_ALPHA,
        rng::AbstractRNG = Xoshiro(42)
    )::CausalMediationResult
    method in (:linear, :discrete) ||
        throw(ArgumentError("method must be :linear or :discrete, got :$method"))
    Av = _to_binary_vector(A, "A")
    Mv = _to_float_vector(M, "M")
    Yv = _to_float_vector(Y, "Y")
    n = length(Av)
    (length(Mv) == n && length(Yv) == n) ||
        throw(DimensionMismatch("A, M, and Y must have equal length"))
    Lm = L === nothing ? Matrix{Float64}(undef, n, 0) : _to_float_matrix(L, "L")
    size(Lm, 1) == n || throw(DimensionMismatch("L rows != $n"))
    zc = _z_crit(alpha)

    if method === :discrete
        # Nonparametric discrete Pearl Mediation Formula (stratum-averaged if L provided)
        m_vals = sort!(unique(Mv))
        # Group rows by L tuple (or single stratum if L has 0 cols)
        strata = Dict{Vector{Float64}, Vector{Int}}()
        for i in 1:n
            key = size(Lm, 2) == 0 ? Float64[] : collect(Float64, Lm[i, :])
            push!(get!(Vector{Int}, strata, key), i)
        end
        e10 = 0.0
        e00 = 0.0
        e11 = 0.0
        e01 = 0.0
        cde_acc = 0.0
        for (_, idxs) in pairs(strata)
            w_s = length(idxs) / n
            a1_i = Int[i for i in idxs if Av[i] == 1.0]
            a0_i = Int[i for i in idxs if Av[i] == 0.0]
            (isempty(a1_i) || isempty(a0_i)) && continue
            for mv in m_vals
                pm1 = count(i -> Mv[i] == mv, a1_i) / length(a1_i)
                pm0 = count(i -> Mv[i] == mv, a0_i) / length(a0_i)
                y1m = Float64[Yv[i] for i in a1_i if Mv[i] == mv]
                y0m = Float64[Yv[i] for i in a0_i if Mv[i] == mv]
                ey1 = isempty(y1m) ? 0.0 : mean(y1m)
                ey0 = isempty(y0m) ? 0.0 : mean(y0m)
                e11 += w_s * ey1 * pm1
                e10 += w_s * ey1 * pm0
                e01 += w_s * ey0 * pm1
                e00 += w_s * ey0 * pm0
                if mv == cde_m
                    cde_acc += w_s * (ey1 - ey0)
                end
            end
        end
        nde0 = e10 - e00
        nde1 = e11 - e01
        nie0 = e01 - e00
        nie1 = e11 - e10
        te = e11 - e00
        prop = abs(te) > 1.0e-12 ? (0.5 * (nie0 + nie1)) / te : NaN
        return CausalMediationResult(
            :discrete, true, cde_acc, nde0, nde1, 0.5 * (nde0 + nde1),
            nie0, nie1, 0.5 * (nie0 + nie1), te, prop, nde0, nie1,
            NaN, NaN, NaN, (NaN, NaN), (NaN, NaN), (NaN, NaN), nothing, n
        )
    end

    cde, nde0, nde1, nie0, nie1, te, a1, b2, b3, sig_m, sig_y = _linear_mediation_point(
        Av, Mv, Yv, Lm, interaction, cde_m
    )
    nde_avg = 0.5 * (nde0 + nde1)
    nie_avg = 0.5 * (nie0 + nie1)
    prop = abs(te) > 1.0e-12 ? nie_avg / te : NaN

    # Imai-Keele-Yamamoto (2010) exact sensitivity over rho in (-1, 1)
    rhos = Float64[Float64(r) for r in rho_grid if -1.0 < Float64(r) < 1.0]
    ratio = sig_y / max(sig_m, 1.0e-15)
    b_eff = b2 + 0.5 * b3
    nie_rho = Float64[a1 * (b_eff - (r / sqrt(1.0 - r * r)) * ratio) for r in rhos]
    c_star = b_eff / max(ratio, 1.0e-15)
    rho_zero = c_star / sqrt(1.0 + c_star * c_star)
    sens = MediationSensitivityCurve(rhos, nie_rho, rho_zero)

    nde_se = NaN
    nie_se = NaN
    te_se = NaN
    if n_boot >= 2
        b_nde = Vector{Float64}(undef, n_boot)
        b_nie = Vector{Float64}(undef, n_boot)
        b_te = Vector{Float64}(undef, n_boot)
        idx = Vector{Int}(undef, n)
        for b in 1:n_boot
            @inbounds for i in 1:n
                idx[i] = rand(rng, 1:n)
            end
            _, bn0, bn1, bi0, bi1, bte, _, _, _, _, _ = _linear_mediation_point(
                Av[idx], Mv[idx], Yv[idx], Lm[idx, :], interaction, cde_m
            )
            b_nde[b] = 0.5 * (bn0 + bn1)
            b_nie[b] = 0.5 * (bi0 + bi1)
            b_te[b] = bte
        end
        nde_se = std(b_nde)
        nie_se = std(b_nie)
        te_se = std(b_te)
    end

    return CausalMediationResult(
        :linear, interaction, cde, nde0, nde1, nde_avg,
        nie0, nie1, nie_avg, te, prop,
        nde0, nie1, # Under dismissible components (What If Ch. 23), separable direct=NDE(0), indirect=NIE(1)
        nde_se, nie_se, te_se,
        (nde_avg - zc * nde_se, nde_avg + zc * nde_se),
        (nie_avg - zc * nie_se, nie_avg + zc * nie_se),
        (te - zc * te_se, te + zc * te_se),
        sens, n
    )
end
