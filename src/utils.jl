# Pure-Julia numerical linear models, IRLS logistic regression, robust/cluster sandwich
# variance estimators, and design-matrix utilities.

const _DEFAULT_ALPHA = 0.05

_sigmoid(x::Float64)::Float64 = x >= 0.0 ? inv(1.0 + exp(-x)) : (ex = exp(x); ex / (1.0 + ex))

function _logit(p::Float64)::Float64
    pc = clamp(p, 1.0e-15, 1.0 - 1.0e-15)
    return log(pc / (1.0 - pc))
end

function _z_crit(alpha::Float64)::Float64
    (0.0 < alpha < 1.0) || throw(ArgumentError("alpha must lie in (0, 1), got $alpha"))
    return quantile(Normal(), 1.0 - alpha / 2.0)
end

function _two_sided_normal_p(z::Float64)::Float64
    isfinite(z) || return NaN
    return 2.0 * ccdf(Normal(), abs(z))
end

function _two_sided_t_p(tstat::Float64, df::Float64)::Float64
    (isfinite(tstat) && df > 0.0) || return NaN
    return 2.0 * ccdf(TDist(df), abs(tstat))
end

function _to_float_vector(v::AbstractVector{<:Real}, name::AbstractString)::Vector{Float64}
    out = Vector{Float64}(undef, length(v))
    @inbounds for i in eachindex(v)
        val = Float64(v[i])
        isfinite(val) || throw(ArgumentError("$name contains non-finite value at index $i"))
        out[i] = val
    end
    return out
end

function _to_binary_vector(v::AbstractVector{<:Real}, name::AbstractString)::Vector{Float64}
    out = _to_float_vector(v, name)
    @inbounds for i in eachindex(out)
        (out[i] == 0.0 || out[i] == 1.0) ||
            throw(ArgumentError("$name must be binary (0/1), got $(out[i]) at index $i"))
    end
    return out
end

function _to_float_matrix(M::AbstractMatrix{<:Real}, name::AbstractString)::Matrix{Float64}
    nr, nc = size(M)
    out = Matrix{Float64}(undef, nr, nc)
    @inbounds for j in 1:nc, i in 1:nr
        val = Float64(M[i, j])
        isfinite(val) || throw(ArgumentError("$name contains non-finite value at ($i, $j)"))
        out[i, j] = val
    end
    return out
end

function _to_float_matrix(v::AbstractVector{<:Real}, name::AbstractString)::Matrix{Float64}
    col = _to_float_vector(v, name)
    return reshape(col, length(col), 1)
end

function _add_intercept(X::Matrix{Float64})::Matrix{Float64}
    n, p = size(X)
    out = Matrix{Float64}(undef, n, p + 1)
    @inbounds for i in 1:n
        out[i, 1] = 1.0
    end
    @inbounds for j in 1:p, i in 1:n
        out[i, j + 1] = X[i, j]
    end
    return out
end

function _safe_inv_sym(A::Matrix{Float64})::Matrix{Float64}
    S = Symmetric(0.5 .* (A .+ A'))
    F = cholesky(S; check = false)
    if issuccess(F)
        return Matrix{Float64}(inv(F))
    end
    eig = eigen(S)
    maxev = maximum(abs, eig.values)
    tol = max(1.0e-12 * maxev, 1.0e-15)
    inv_vals = Float64[v > tol ? inv(v) : 0.0 for v in eig.values]
    return eig.vectors * Diagonal(inv_vals) * eig.vectors'
end

function _safe_solve_sym(A::Matrix{Float64}, b::Vector{Float64})::Vector{Float64}
    S = Symmetric(0.5 .* (A .+ A'))
    F = cholesky(S; check = false)
    if issuccess(F)
        return F \ b
    end
    return _safe_inv_sym(A) * b
end

struct _WLSFit
    beta::Vector{Float64}
    fitted::Vector{Float64}
    residuals::Vector{Float64}
    weights::Vector{Float64}
    bread::Matrix{Float64}
    leverage::Vector{Float64}
    sigma::Float64
    df_residual::Int
end

function _fit_wls(
        X::Matrix{Float64},
        y::Vector{Float64},
        weights::Vector{Float64} = ones(Float64, length(y))
    )::_WLSFit
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X has $n rows but y has $(length(y))"))
    length(weights) == n ||
        throw(DimensionMismatch("weights length $(length(weights)) != $n"))
    all(w -> isfinite(w) && w >= 0.0, weights) ||
        throw(EstimationError("weights must be finite and nonnegative"))
    pos_count = count(>(0.0), weights)
    pos_count >= p ||
        throw(EstimationError("need at least $p positive-weight observations, got $pos_count"))

    sw = sqrt.(weights)
    Xw = X .* sw
    yw = y .* sw
    XtWX = Xw' * Xw
    XtWy = Xw' * yw
    bread = _safe_inv_sym(XtWX)
    beta = bread * XtWy
    fitted = X * beta
    residuals = y .- fitted
    df_res = max(pos_count - p, 1)
    rss = 0.0
    @inbounds for i in 1:n
        rss += weights[i] * residuals[i]^2
    end
    sigma = sqrt(rss / df_res)
    leverage = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        xi = view(X, i, :)
        h = weights[i] * dot(xi, bread * xi)
        leverage[i] = clamp(h, 0.0, 1.0 - 1.0e-12)
    end
    return _WLSFit(beta, fitted, residuals, copy(weights), bread, leverage, sigma, df_res)
end

struct _LogisticFit
    beta::Vector{Float64}
    eta::Vector{Float64}
    mu::Vector{Float64}
    weights::Vector{Float64}
    bread::Matrix{Float64}
    converged::Bool
    iterations::Int
    loglik::Float64
end

function _logistic_loglik(
        X::Matrix{Float64},
        y::Vector{Float64},
        weights::Vector{Float64},
        b::Vector{Float64},
        ridge::Float64
    )::Float64
    n, p = size(X)
    s = 0.0
    @inbounds for i in 1:n
        wi = weights[i]
        wi == 0.0 && continue
        etai = 0.0
        for j in 1:p
            etai += X[i, j] * b[j]
        end
        lp = etai > 0.0 ? etai + log1p(exp(-etai)) : log1p(exp(etai))
        s += wi * (y[i] * etai - lp)
    end
    if ridge > 0.0
        @inbounds for j in 2:p
            s -= 0.5 * ridge * b[j]^2
        end
    end
    return s
end

function _fit_logistic_irls(
        X::Matrix{Float64},
        y::Vector{Float64},
        weights::Vector{Float64} = ones(Float64, length(y));
        maxiter::Int = 100,
        tol::Float64 = 1.0e-10,
        ridge::Float64 = 0.0
    )::_LogisticFit
    n, p = size(X)
    length(y) == n || throw(DimensionMismatch("X has $n rows but y has $(length(y))"))
    length(weights) == n ||
        throw(DimensionMismatch("weights length $(length(weights)) != $n"))
    all(w -> isfinite(w) && w >= 0.0, weights) ||
        throw(EstimationError("weights must be finite and nonnegative"))

    beta = zeros(Float64, p)
    # Initialize intercept at weighted log-odds if first column is all ones
    wsum = sum(weights)
    if wsum > 0.0 && p >= 1 && all(i -> X[i, 1] == 1.0, 1:n)
        ybar = clamp(dot(weights, y) / wsum, 1.0e-4, 1.0 - 1.0e-4)
        beta[1] = _logit(ybar)
    end

    converged = false
    iters = 0
    ll_cur = _logistic_loglik(X, y, weights, beta, ridge)
    eta = Vector{Float64}(undef, n)
    mu = Vector{Float64}(undef, n)
    H = Matrix{Float64}(undef, p, p)
    g = Vector{Float64}(undef, p)

    for iter in 1:maxiter
        iters = iter
        mul!(eta, X, beta)
        fill!(H, 0.0)
        fill!(g, 0.0)
        @inbounds for i in 1:n
            mui = clamp(_sigmoid(eta[i]), 1.0e-15, 1.0 - 1.0e-15)
            mu[i] = mui
            wi = weights[i]
            wi == 0.0 && continue
            ri = wi * (y[i] - mui)
            vi = wi * mui * (1.0 - mui)
            for j in 1:p
                xij = X[i, j]
                g[j] += xij * ri
            end
            for k in 1:p
                xik = X[i, k] * vi
                for j in 1:k
                    H[j, k] += X[i, j] * xik
                end
            end
        end
        @inbounds for k in 1:p, j in 1:(k - 1)
            H[k, j] = H[j, k]
        end
        if ridge > 0.0
            @inbounds for j in 2:p
                H[j, j] += ridge
                g[j] -= ridge * beta[j]
            end
        end

        step = _safe_solve_sym(H, g)
        if !all(isfinite, step)
            break
        end
        alpha_step = 1.0
        beta_new = beta .+ step
        ll_new = _logistic_loglik(X, y, weights, beta_new, ridge)
        halvings = 0
        while (!isfinite(ll_new) || ll_new < ll_cur - 1.0e-12) && halvings < 25
            alpha_step *= 0.5
            beta_new = beta .+ alpha_step .* step
            ll_new = _logistic_loglik(X, y, weights, beta_new, ridge)
            halvings += 1
        end
        diff_norm = norm(beta_new .- beta, Inf)
        beta = beta_new
        ll_cur = ll_new
        if diff_norm <= tol * (1.0 + norm(beta, Inf))
            converged = true
            break
        end
    end

    mul!(eta, X, beta)
    fill!(H, 0.0)
    @inbounds for i in 1:n
        mui = clamp(_sigmoid(eta[i]), 1.0e-15, 1.0 - 1.0e-15)
        mu[i] = mui
        wi = weights[i]
        wi == 0.0 && continue
        vi = wi * mui * (1.0 - mui)
        for k in 1:p
            xik = X[i, k] * vi
            for j in 1:k
                H[j, k] += X[i, j] * xik
            end
        end
    end
    @inbounds for k in 1:p, j in 1:(k - 1)
        H[k, j] = H[j, k]
    end
    if ridge > 0.0
        @inbounds for j in 2:p
            H[j, j] += ridge
        end
    end
    bread = _safe_inv_sym(H)
    return _LogisticFit(beta, eta, mu, copy(weights), bread, converged, iters, ll_cur)
end

function _predict_logistic(fit::_LogisticFit, Xnew::Matrix{Float64})::Vector{Float64}
    eta = Xnew * fit.beta
    return Float64[_sigmoid(e) for e in eta]
end

"""
Compute heteroskedasticity-consistent (`:hc0`, `:hc1`, `:hc2`, `:hc3`) or cluster-robust
(`:cr0`, `:cr1`, `:cr2`) sandwich covariance matrix for linear WLS or logistic IRLS models.
Matches R `sandwich::vcovHC`, `sandwich::vcovCL`, and `geepack::geeglm` (`:hc0`/`:cr0`).
"""
function _sandwich_vcov(
        X::Matrix{Float64},
        residuals::Vector{Float64},
        weights::Vector{Float64},
        bread::Matrix{Float64},
        leverage::Vector{Float64};
        vcov_type::Symbol = :hc0,
        clusters::Union{Nothing, AbstractVector} = nothing
    )::Matrix{Float64}
    n, p = size(X)
    if clusters === nothing
        meat = zeros(Float64, p, p)
        @inbounds for i in 1:n
            wi = weights[i]
            wi == 0.0 && continue
            ri = residuals[i]
            scale = if vcov_type === :hc0 || vcov_type === :hc1 || vcov_type === :gee
                1.0
            elseif vcov_type === :hc2
                inv(max(1.0 - leverage[i], 1.0e-8))
            elseif vcov_type === :hc3
                inv(max(1.0 - leverage[i], 1.0e-8)^2)
            else
                throw(
                    ArgumentError(
                        "unknown vcov_type :$vcov_type; expected :hc0, :hc1, :hc2, :hc3, :cr0, :cr1, :cr2"
                    )
                )
            end
            c = scale * (wi * ri)^2
            for k in 1:p
                xik = X[i, k] * c
                for j in 1:k
                    meat[j, k] += X[i, j] * xik
                end
            end
        end
        @inbounds for k in 1:p, j in 1:(k - 1)
            meat[k, j] = meat[j, k]
        end
        V = bread * meat * bread
        if vcov_type === :hc1
            n_pos = count(>(0.0), weights)
            V .*= (n_pos / max(n_pos - p, 1))
        end
        return 0.5 .* (V .+ V')
    end

    length(clusters) == n ||
        throw(DimensionMismatch("clusters length $(length(clusters)) != $n"))
    group_map = Dict{Any, Vector{Int}}()
    for (i, g) in enumerate(clusters)
        weights[i] == 0.0 && continue
        push!(get!(Vector{Int}, group_map, g), i)
    end
    groups = collect(values(group_map))
    G = length(groups)
    G >= 2 || throw(EstimationError("need at least 2 non-empty clusters, got $G"))
    n_pos = sum(length, groups)

    meat = zeros(Float64, p, p)
    if vcov_type === :cr2
        # Bell-McCaffrey / Pustejovsky-Tipton CR2 adjustment
        for idxs in groups
            m = length(idxs)
            Xg = X[idxs, :]
            wg = weights[idxs]
            rg = residuals[idxs]
            swg = sqrt.(wg)
            Xgw = Xg .* swg
            Hgg = Xgw * bread * Xgw'
            Mgg = Symmetric(Matrix{Float64}(I, m, m) .- Hgg)
            eig = eigen(Mgg)
            inv_sqrt_vals = Float64[v > 1.0e-10 ? inv(sqrt(v)) : 0.0 for v in eig.values]
            Agg = eig.vectors * Diagonal(inv_sqrt_vals) * eig.vectors'
            ug = Xgw' * (Agg * (swg .* rg))
            meat .+= ug * ug'
        end
        V = bread * meat * bread
        return 0.5 .* (V .+ V')
    end

    for idxs in groups
        ug = zeros(Float64, p)
        @inbounds for i in idxs
            wr = weights[i] * residuals[i]
            for j in 1:p
                ug[j] += X[i, j] * wr
            end
        end
        meat .+= ug * ug'
    end
    V = bread * meat * bread
    if vcov_type === :cr1 || vcov_type === :hc1
        V .*= (G / (G - 1)) * ((n_pos - 1) / max(n_pos - p, 1))
    elseif !(vcov_type === :cr0 || vcov_type === :hc0 || vcov_type === :gee)
        throw(ArgumentError("unknown cluster vcov_type :$vcov_type; expected :cr0, :cr1, :cr2"))
    end
    return 0.5 .* (V .+ V')
end

function _logistic_sandwich_vcov(
        X::Matrix{Float64},
        y::Vector{Float64},
        fit::_LogisticFit;
        clusters::Union{Nothing, AbstractVector} = nothing
    )::Matrix{Float64}
    resid = y .- fit.mu
    dummy_lev = zeros(Float64, length(y))
    return _sandwich_vcov(
        X, resid, fit.weights, fit.bread, dummy_lev;
        vcov_type = clusters === nothing ? :hc0 : :cr0,
        clusters = clusters
    )
end

# Extract columns from any Tables.jl table cleanly.
function _extract_table_column(table, col::Symbol)::Vector{Any}
    Tables.istable(table) || throw(ArgumentError("expected a Tables.jl-compatible table"))
    cols = Tables.columns(table)
    hasproperty(cols, col) || throw(ArgumentError("column :$col not found in table"))
    return collect(Any, getproperty(cols, col))
end

function _extract_table_float(table, col::Symbol)::Vector{Float64}
    raw = _extract_table_column(table, col)
    out = Vector{Float64}(undef, length(raw))
    @inbounds for i in eachindex(raw)
        v = raw[i]
        (v isa Real && isfinite(Float64(v))) ||
            throw(ArgumentError("column :$col has non-finite or missing value at row $i"))
        out[i] = Float64(v)
    end
    return out
end

function _extract_table_matrix(table, cols::AbstractVector{Symbol})::Matrix{Float64}
    isempty(cols) && return Matrix{Float64}(undef, length(Tables.rows(table)), 0)
    first_col = _extract_table_float(table, cols[1])
    n = length(first_col)
    M = Matrix{Float64}(undef, n, length(cols))
    M[:, 1] .= first_col
    for j in 2:length(cols)
        M[:, j] .= _extract_table_float(table, cols[j])
    end
    return M
end

function _standard_normal_pdf(x::Float64, mu::Float64, sigma::Float64)::Float64
    sigma > 0.0 || throw(EstimationError("standard deviation must be positive, got $sigma"))
    return pdf(Normal(mu, sigma), x)
end

# Simplex projection (Duchi et al. 2008) onto {w >= 0, sum(w) = 1}.
function _project_simplex(v::AbstractVector{Float64})::Vector{Float64}
    n = length(v)
    u = sort(v; rev = true)
    cssv = cumsum(u) .- 1.0
    rho = 0
    @inbounds for j in 1:n
        if u[j] - cssv[j] / j > 0.0
            rho = j
        end
    end
    theta = cssv[rho] / rho
    return Float64[max(vi - theta, 0.0) for vi in v]
end
