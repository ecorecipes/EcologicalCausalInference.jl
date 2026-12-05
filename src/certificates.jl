# Exact-rational & graphical JSON certificate exporters backed by Lean 4.30
# (`proofs/CheckCertificate.lean` and `proofs/EcologicalCausalInferenceProofs/Certificate/Checkers.lean`).
# Pure-Julia JSON serializer with zero external JSON hard dependency.

"""
    BALKE_PEARL_CERTIFICATE_SCHEMA

Schema identifier written into Balke–Pearl binary IV bound certificates:
`"balke-pearl-bound/1"`.
"""
const BALKE_PEARL_CERTIFICATE_SCHEMA = "balke-pearl-bound/1"

"""
    TIAN_PEARL_CERTIFICATE_SCHEMA

Schema identifier written into Tian–Pearl probabilities-of-causation certificates:
`"tian-pearl-attribution/1"`.
"""
const TIAN_PEARL_CERTIFICATE_SCHEMA = "tian-pearl-attribution/1"

"""
    ADJUSTMENT_SET_CERTIFICATE_SCHEMA

Schema identifier written into graphical back-door / front-door adjustment-set witnesses:
`"adjustment-set-witness/1"`.
"""
const ADJUSTMENT_SET_CERTIFICATE_SCHEMA = "adjustment-set-witness/1"

function _is_exact_number(x::Real)::Bool
    return (x isa Rational) || (x isa Integer && !(x isa Bool))
end

function _to_exact_rational(what::AbstractString, x::Real)::Rational{BigInt}
    _is_exact_number(x) ||
        throw(InexactCertificateError(String(what), string(typeof(x))))
    return Rational{BigInt}(x)
end

function _rational_to_string(x::Rational{BigInt})::String
    return isone(denominator(x)) ? string(numerator(x)) :
        string(numerator(x), "/", denominator(x))
end

function _cert_json_string(s::AbstractString)::String
    str::String = s isa String ? s : String(s)
    io = IOBuffer()
    print(io, '"')
    for c in str
        if c == '"'
            print(io, "\\\"")
        elseif c == '\\'
            print(io, "\\\\")
        elseif c == '\n'
            print(io, "\\n")
        elseif c == '\r'
            print(io, "\\r")
        elseif c == '\t'
            print(io, "\\t")
        elseif c < ' '
            print(io, "\\u", string(UInt16(c); base = 16, pad = 4))
        else
            print(io, c)
        end
    end
    print(io, '"')
    return String(take!(io))
end

_cert_json_rat(x::Rational{BigInt})::String = _cert_json_string(_rational_to_string(x))
_cert_json_bool(b::Bool)::String = b ? "true" : "false"

function _cert_json_int_vec(v::Vector{Int})::String
    io = IOBuffer()
    print(io, '[')
    for (i, x) in enumerate(v)
        i > 1 && print(io, ", ")
        print(io, x)
    end
    print(io, ']')
    return String(take!(io))
end

function _cert_json_symbol_vec(vs::Vector{Symbol})::String
    io = IOBuffer()
    print(io, '[')
    for (i, s) in enumerate(vs)
        i > 1 && print(io, ", ")
        print(io, _cert_json_string(String(s)))
    end
    print(io, ']')
    return String(take!(io))
end

function _cert_json_edge_vec(es::Vector{Tuple{Int, Int}})::String
    io = IOBuffer()
    print(io, '[')
    for (i, (u, v)) in enumerate(es)
        i > 1 && print(io, ", ")
        print(io, '[', u, ", ", v, ']')
    end
    print(io, ']')
    return String(take!(io))
end

function _write_cert_object(io::IO, pairs::Vector{Pair{String, String}}, indent::Int)::Nothing
    pad = " "^indent
    println(io, "{")
    n = length(pairs)
    for (i, (key, value)) in enumerate(pairs)
        print(io, pad, "  ", _cert_json_string(key), ": ", value)
        println(io, i == n ? "" : ",")
    end
    print(io, pad, "}")
    return nothing
end

function _cert_object_string(pairs::Vector{Pair{String, String}}, indent::Int)::String
    io = IOBuffer()
    _write_cert_object(io, pairs, indent)
    return String(take!(io))
end

"""
    export_balke_pearl_certificate(io::IO, joint_table) -> Nothing
    export_balke_pearl_certificate(path::AbstractString, joint_table) -> String
    export_balke_pearl_certificate(::Nothing, joint_table) -> String

Export an exact rational Balke–Pearl (1997) binary IV partial-identification certificate in
JSON schema `"balke-pearl-bound/1"` ([`BALKE_PEARL_CERTIFICATE_SCHEMA`](@ref)), verified by
Lean 4.30's `Certificate.RawBalkePearl.accepts_sound` via `lake exe check_certificate`.

`joint_table` may be a `2 × 2 × 2` array `P[y+1, x+1, z+1]` or a `NamedTuple`/`AbstractDict`
with keys `(:p00_0, :p00_1, :p01_0, :p01_1, :p10_0, :p10_1, :p11_0, :p11_1)`. All eight
probabilities must be exact `Integer` or `Rational` values (otherwise
[`InexactCertificateError`](@ref) is thrown), nonnegative, normalised per instrument arm
`z ∈ {0, 1}`, and satisfy all four Pearl IV inequalities (otherwise
[`CausalValidationError`](@ref) is thrown).

The `IO` form returns `nothing`, the path form returns the written path as `String`, and
passing `nothing` returns the JSON string directly.
"""
function export_balke_pearl_certificate(io::IO, joint_table)::Nothing
    raw = _extract_bp_probs(joint_table)
    p00_0 = _to_exact_rational("p00_0", raw[1])
    p00_1 = _to_exact_rational("p00_1", raw[2])
    p01_0 = _to_exact_rational("p01_0", raw[3])
    p01_1 = _to_exact_rational("p01_1", raw[4])
    p10_0 = _to_exact_rational("p10_0", raw[5])
    p10_1 = _to_exact_rational("p10_1", raw[6])
    p11_0 = _to_exact_rational("p11_0", raw[7])
    p11_1 = _to_exact_rational("p11_1", raw[8])

    z0 = zero(Rational{BigInt})
    o1 = one(Rational{BigInt})
    for (nm, val) in (
            ("p00_0", p00_0), ("p00_1", p00_1), ("p01_0", p01_0), ("p01_1", p01_1),
            ("p10_0", p10_0), ("p10_1", p10_1), ("p11_0", p11_0), ("p11_1", p11_1),
        )
        val >= z0 || throw(CausalValidationError("probability $nm must be nonnegative, got $val"))
    end
    s0 = p00_0 + p01_0 + p10_0 + p11_0
    s1 = p00_1 + p01_1 + p10_1 + p11_1
    s0 == o1 || throw(CausalValidationError("P(y, x | z=0) must sum to 1, got $s0"))
    s1 == o1 || throw(CausalValidationError("P(y, x | z=1) must sum to 1, got $s1"))

    tbl = (
        p00_0 = p00_0, p00_1 = p00_1, p01_0 = p01_0, p01_1 = p01_1,
        p10_0 = p10_0, p10_1 = p10_1, p11_0 = p11_0, p11_1 = p11_1,
    )
    iv_rep = check_pearl_iv_inequalities(tbl)
    iv_rep.satisfied ||
        throw(
        CausalValidationError(
            "table violates Pearl's IV inequalities (max LHS = $(iv_rep.max_lhs) > 1)"
        )
    )

    bp = balke_pearl_bounds(tbl)
    bp.ate_lower <= bp.ate_upper ||
        throw(CausalValidationError("computed Balke–Pearl bounds are empty"))

    p_pairs = Pair{String, String}[
        "p00_0" => _cert_json_rat(p00_0),
        "p00_1" => _cert_json_rat(p00_1),
        "p01_0" => _cert_json_rat(p01_0),
        "p01_1" => _cert_json_rat(p01_1),
        "p10_0" => _cert_json_rat(p10_0),
        "p10_1" => _cert_json_rat(p10_1),
        "p11_0" => _cert_json_rat(p11_0),
        "p11_1" => _cert_json_rat(p11_1),
    ]
    c_pairs = Pair{String, String}[
        "ate_lower" => _cert_json_rat(bp.ate_lower),
        "ate_upper" => _cert_json_rat(bp.ate_upper),
        "natural_lower" => _cert_json_rat(bp.natural_lower),
        "natural_upper" => _cert_json_rat(bp.natural_upper),
        "p_y1_do_x1_lower" => _cert_json_rat(bp.p_y1_do_x1[1]),
        "p_y1_do_x1_upper" => _cert_json_rat(bp.p_y1_do_x1[2]),
        "p_y1_do_x0_lower" => _cert_json_rat(bp.p_y1_do_x0[1]),
        "p_y1_do_x0_upper" => _cert_json_rat(bp.p_y1_do_x0[2]),
        "itt" => _cert_json_rat(bp.itt),
    ]
    top = Pair{String, String}[
        "schema" => _cert_json_string(BALKE_PEARL_CERTIFICATE_SCHEMA),
        "p_xy_given_z" => _cert_object_string(p_pairs, 2),
        "claims" => _cert_object_string(c_pairs, 2),
    ]
    _write_cert_object(io, top, 0)
    println(io)
    return nothing
end

function export_balke_pearl_certificate(path::AbstractString, joint_table)::String
    p = String(path)
    open(p, "w") do io
        export_balke_pearl_certificate(io, joint_table)
    end
    return p
end

function export_balke_pearl_certificate(::Nothing, joint_table)::String
    io = IOBuffer()
    export_balke_pearl_certificate(io, joint_table)
    return String(take!(io))
end

"""
    export_tian_pearl_certificate(io::IO, p00, p01, p10, p11; p_y1_do_x1 = nothing,
                                  p_y1_do_x0 = nothing, exogenous = false,
                                  monotonic = false) -> Nothing
    export_tian_pearl_certificate(path::AbstractString, p00, p01, p10, p11; kw...) -> String
    export_tian_pearl_certificate(::Nothing, p00, p01, p10, p11; kw...) -> String

Export an exact rational Tian–Pearl (2000) probabilities-of-causation certificate (`PNS`,
`PN`, `PS`) in JSON schema `"tian-pearl-attribution/1"`
([`TIAN_PEARL_CERTIFICATE_SCHEMA`](@ref)), verified by Lean 4.30's
`Certificate.RawTianPearl.accepts_sound` via `lake exe check_certificate`.

All supplied probabilities must be exact `Integer` or `Rational` values (otherwise
[`InexactCertificateError`](@ref) is thrown). Requires positive `p00 > 0` and `p11 > 0`,
either explicit experimental probabilities `(p_y1_do_x1, p_y1_do_x0)` or `exogenous = true`,
observational–experimental consistency (`p11 ≤ P(y1 | do(x1)) ≤ 1 - p10` and
`p01 ≤ P(y1 | do(x0)) ≤ 1 - p00`), and—when `monotonic = true`—monotonicity feasibility
`P(y1 | do(x0)) ≤ P(Y=1) ≤ P(y1 | do(x1))` (otherwise [`CausalValidationError`](@ref) is
thrown).
"""
function export_tian_pearl_certificate(
        io::IO,
        p00::Real,
        p01::Real,
        p10::Real,
        p11::Real;
        p_y1_do_x1::Union{Nothing, Real} = nothing,
        p_y1_do_x0::Union{Nothing, Real} = nothing,
        exogenous::Bool = false,
        monotonic::Bool = false
    )::Nothing
    a00 = _to_exact_rational("p00", p00)
    a01 = _to_exact_rational("p01", p01)
    a10 = _to_exact_rational("p10", p10)
    a11 = _to_exact_rational("p11", p11)

    z0 = zero(Rational{BigInt})
    o1 = one(Rational{BigInt})
    (a00 >= z0 && a01 >= z0 && a10 >= z0 && a11 >= z0) ||
        throw(CausalValidationError("observational joint probabilities must be nonnegative"))
    (a00 + a01 + a10 + a11 == o1) ||
        throw(
        CausalValidationError(
            "observational joint probabilities must sum to 1, got $(a00 + a01 + a10 + a11)"
        )
    )
    (a11 > z0 && a00 > z0) ||
        throw(
        CausalValidationError(
            "tian-pearl-attribution/1 requires positive P(X=1, Y=1) > 0 and P(X=0, Y=0) > 0"
        )
    )

    py1_do1::Rational{BigInt} = z0
    py1_do0::Rational{BigInt} = z0
    if p_y1_do_x1 !== nothing && p_y1_do_x0 !== nothing
        py1_do1 = _to_exact_rational("p_y1_do_x1", p_y1_do_x1)
        py1_do0 = _to_exact_rational("p_y1_do_x0", p_y1_do_x0)
    elseif exogenous
        py1_do1 = a11 / (a10 + a11)
        py1_do0 = a01 / (a00 + a01)
    else
        throw(
            CausalValidationError(
                "tian-pearl-attribution/1 requires both p_y1_do_x1 and p_y1_do_x0 (or exogenous = true)"
            )
        )
    end

    (a11 <= py1_do1 && py1_do1 <= o1 - a10) ||
        throw(
        CausalValidationError(
            "p_y1_do_x1 ($py1_do1) violates observational consistency [$a11, $(o1 - a10)]"
        )
    )
    (a01 <= py1_do0 && py1_do0 <= o1 - a00) ||
        throw(
        CausalValidationError(
            "p_y1_do_x0 ($py1_do0) violates observational consistency [$a01, $(o1 - a00)]"
        )
    )
    py1 = a01 + a11
    if monotonic && !(py1_do0 <= py1 && py1 <= py1_do1)
        throw(
            CausalValidationError(
                "monotonic = true requires p_y1_do_x0 ($py1_do0) <= P(Y=1) ($py1) <= p_y1_do_x1 ($py1_do1)"
            )
        )
    end

    cp = probabilities_of_causation(
        a00, a01, a10, a11;
        p_y1_do_x1 = py1_do1,
        p_y1_do_x0 = py1_do0,
        exogenous = exogenous,
        monotonic = monotonic,
    )

    obs_pairs = Pair{String, String}[
        "p00" => _cert_json_rat(a00),
        "p01" => _cert_json_rat(a01),
        "p10" => _cert_json_rat(a10),
        "p11" => _cert_json_rat(a11),
    ]
    exp_pairs = Pair{String, String}[
        "p_y1_do_x1" => _cert_json_rat(py1_do1),
        "p_y1_do_x0" => _cert_json_rat(py1_do0),
    ]
    c_pairs = Pair{String, String}[
        "pns_lower" => _cert_json_rat(cp.pns[1]),
        "pns_upper" => _cert_json_rat(cp.pns[2]),
        "pn_lower" => _cert_json_rat(cp.pn[1]),
        "pn_upper" => _cert_json_rat(cp.pn[2]),
        "ps_lower" => _cert_json_rat(cp.ps[1]),
        "ps_upper" => _cert_json_rat(cp.ps[2]),
    ]
    top = Pair{String, String}[
        "schema" => _cert_json_string(TIAN_PEARL_CERTIFICATE_SCHEMA),
        "observational" => _cert_object_string(obs_pairs, 2),
        "experimental" => _cert_object_string(exp_pairs, 2),
        "monotonic" => _cert_json_bool(monotonic),
        "claims" => _cert_object_string(c_pairs, 2),
    ]
    _write_cert_object(io, top, 0)
    println(io)
    return nothing
end

function export_tian_pearl_certificate(
        path::AbstractString,
        p00::Real,
        p01::Real,
        p10::Real,
        p11::Real;
        p_y1_do_x1::Union{Nothing, Real} = nothing,
        p_y1_do_x0::Union{Nothing, Real} = nothing,
        exogenous::Bool = false,
        monotonic::Bool = false
    )::String
    p = String(path)
    open(p, "w") do io
        export_tian_pearl_certificate(
            io, p00, p01, p10, p11;
            p_y1_do_x1 = p_y1_do_x1,
            p_y1_do_x0 = p_y1_do_x0,
            exogenous = exogenous,
            monotonic = monotonic,
        )
    end
    return p
end

function export_tian_pearl_certificate(
        ::Nothing,
        p00::Real,
        p01::Real,
        p10::Real,
        p11::Real;
        p_y1_do_x1::Union{Nothing, Real} = nothing,
        p_y1_do_x0::Union{Nothing, Real} = nothing,
        exogenous::Bool = false,
        monotonic::Bool = false
    )::String
    io = IOBuffer()
    export_tian_pearl_certificate(
        io, p00, p01, p10, p11;
        p_y1_do_x1 = p_y1_do_x1,
        p_y1_do_x0 = p_y1_do_x0,
        exogenous = exogenous,
        monotonic = monotonic,
    )
    return String(take!(io))
end

function _canonical_latent_dag(g::CausalDAG)::CausalDAG
    return g
end

function _canonical_latent_dag(g::ADMG)::CausalDAG
    isempty(g.bidirected) && return CausalDAG(g.vertices, g.directed)
    verts = copy(g.vertices)
    vset = Set{Symbol}(verts)
    edges = copy(g.directed)
    idx = 1
    for (u, v) in g.bidirected
        lname = Symbol("_latent_", idx)
        while lname in vset
            idx += 1
            lname = Symbol("_latent_", idx)
        end
        idx += 1
        push!(vset, lname)
        push!(verts, lname)
        push!(edges, lname => u)
        push!(edges, lname => v)
    end
    return CausalDAG(verts, edges)
end

function _unique_zero_based_indices(
        vidx::Dict{Symbol, Int},
        xs::Vector{Symbol}
    )::Vector{Int}
    out = Int[]
    seen = Set{Int}()
    for s in xs
        haskey(vidx, s) ||
            throw(CausalValidationError("vertex :$s is not present in the causal graph"))
        k = vidx[s]
        if !(k in seen)
            push!(seen, k)
            push!(out, k)
        end
    end
    return out
end

"""
    export_adjustment_certificate(io::IO, graph::AbstractCausalGraph, treatment, outcome,
                                  adj_set; kind = :backdoor) -> Nothing
    export_adjustment_certificate(path::AbstractString, graph::AbstractCausalGraph,
                                  treatment, outcome, adj_set; kind = :backdoor) -> String
    export_adjustment_certificate(::Nothing, graph::AbstractCausalGraph, treatment,
                                  outcome, adj_set; kind = :backdoor) -> String

Export a machine-checkable graphical adjustment-set witness in JSON schema
`"adjustment-set-witness/1"` ([`ADJUSTMENT_SET_CERTIFICATE_SCHEMA`](@ref)), verified by
Lean 4.30's `Certificate.RawAdjustmentSet.accepts_sound` via `lake exe check_certificate`.

- `kind = :backdoor` (default): certifies Pearl's Back-Door Criterion (Definition 3.3.1):
  `treatment`, `outcome`, and `adj_set` are pairwise disjoint, no node in `adj_set` is a
  descendant of `treatment`, and `adj_set` d-separates `treatment` from `outcome` in the
  mutilated graph ``G_{\\underline{X}}``.
- `kind = :frontdoor`: certifies Pearl's Front-Door Criterion (Definition 3.3.3): `adj_set`
  is non-empty, intercepts every directed path from `treatment` to `outcome`, has no
  unblocked back-door path from `treatment`, and has all back-door paths to `outcome`
  blocked by `treatment`.
- If `graph` is an [`ADMG`](@ref) with bidirected arcs, each latent confounder arc `(u, v)`
  is canonically represented as an explicit source parent `_latent_k => u`, `_latent_k => v`
  in the exported DAG witness.

Throws [`CausalValidationError`](@ref) if `kind` is invalid or the supplied adjustment set
fails the exact criterion before any byte is written.
"""
function export_adjustment_certificate(
        io::IO,
        graph::AbstractCausalGraph,
        treatment,
        outcome,
        adj_set;
        kind::Symbol = :backdoor
    )::Nothing
    (kind === :backdoor || kind === :frontdoor) ||
        throw(CausalValidationError("kind must be :backdoor or :frontdoor, got :$kind"))

    dag = _canonical_latent_dag(graph)
    xs = _as_symbol_vec(treatment)
    ys = _as_symbol_vec(outcome)
    zs = _as_symbol_vec(adj_set)

    isempty(xs) && throw(CausalValidationError("treatment set must be non-empty"))
    isempty(ys) && throw(CausalValidationError("outcome set must be non-empty"))

    vidx = Dict{Symbol, Int}()
    for (i, v) in enumerate(dag.vertices)
        vidx[v] = i - 1
    end
    x_idx = _unique_zero_based_indices(vidx, xs)
    y_idx = _unique_zero_based_indices(vidx, ys)
    z_idx = _unique_zero_based_indices(vidx, zs)

    xset = Set{Symbol}(xs)
    yset = Set{Symbol}(ys)
    zset = Set{Symbol}(zs)
    isempty(intersect(xset, yset)) ||
        throw(CausalValidationError("treatment and outcome sets must be disjoint"))
    isempty(intersect(xset, zset)) ||
        throw(CausalValidationError("treatment and adjustment sets must be disjoint"))
    isempty(intersect(yset, zset)) ||
        throw(CausalValidationError("outcome and adjustment sets must be disjoint"))

    if kind === :backdoor
        desc_x = descendants(dag, xs)
        isempty(intersect(zset, desc_x)) ||
            throw(
            CausalValidationError(
                "invalid back-door set: adjustment set contains a descendant of treatment"
            )
        )
        g_mut = mutilate(dag, xs; incoming = false, outgoing = true)
        d_separated(g_mut, xs, ys, zs) ||
            throw(
            CausalValidationError(
                "invalid back-door set: adjustment set does not d-separate treatment and outcome in G_underline(X)"
            )
        )
    else
        isempty(zs) &&
            throw(CausalValidationError("invalid front-door set: mediator set must be non-empty"))
        _has_directed_path_avoiding(dag, xs, ys, zset) &&
            throw(
            CausalValidationError(
                "invalid front-door set: mediator set does not intercept all directed paths from treatment to outcome"
            )
        )
        g_mut_x = mutilate(dag, xs; incoming = false, outgoing = true)
        d_separated(g_mut_x, xs, zs, Symbol[]) ||
            throw(
            CausalValidationError(
                "invalid front-door set: unblocked back-door path exists from treatment to mediator set"
            )
        )
        desc_m = descendants(dag, zs)
        isempty(intersect(xset, desc_m)) ||
            throw(
            CausalValidationError(
                "invalid front-door set: treatment contains a descendant of the mediator set"
            )
        )
        g_mut_m = mutilate(dag, zs; incoming = false, outgoing = true)
        d_separated(g_mut_m, zs, ys, xs) ||
            throw(
            CausalValidationError(
                "invalid front-door set: treatment does not block all back-door paths from mediator set to outcome"
            )
        )
    end

    rank_map = Dict{Symbol, Int}()
    for (i, v) in enumerate(dag.topo_order)
        rank_map[v] = i - 1
    end
    topo_rank = Int[rank_map[v] for v in dag.vertices]
    edge_pairs = Tuple{Int, Int}[(vidx[first(e)], vidx[last(e)]) for e in dag.edges]

    top = Pair{String, String}[
        "schema" => _cert_json_string(ADJUSTMENT_SET_CERTIFICATE_SCHEMA),
        "kind" => _cert_json_string(kind === :backdoor ? "backdoor" : "frontdoor"),
        "n_vertices" => string(length(dag.vertices)),
        "vertices" => _cert_json_symbol_vec(dag.vertices),
        "edges" => _cert_json_edge_vec(edge_pairs),
        "topo_rank" => _cert_json_int_vec(topo_rank),
        "treatment" => _cert_json_int_vec(x_idx),
        "outcome" => _cert_json_int_vec(y_idx),
        "adjustment_set" => _cert_json_int_vec(z_idx),
    ]
    _write_cert_object(io, top, 0)
    println(io)
    return nothing
end

function export_adjustment_certificate(
        path::AbstractString,
        graph::AbstractCausalGraph,
        treatment,
        outcome,
        adj_set;
        kind::Symbol = :backdoor
    )::String
    p = String(path)
    open(p, "w") do io
        export_adjustment_certificate(io, graph, treatment, outcome, adj_set; kind = kind)
    end
    return p
end

function export_adjustment_certificate(
        ::Nothing,
        graph::AbstractCausalGraph,
        treatment,
        outcome,
        adj_set;
        kind::Symbol = :backdoor
    )::String
    io = IOBuffer()
    export_adjustment_certificate(io, graph, treatment, outcome, adj_set; kind = kind)
    return String(take!(io))
end
