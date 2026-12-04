# Module 1: Graphical Causal Models (CausalDAG, ADMG, SWIG), exact d-/m-separation,
# Perković et al. / dagitty adjustment sets, front-door identification & estimation,
# sequential back-door criterion, Pearl's do-calculus, Shpitser-Pearl complete ID,
# and Bareinboim-Pearl causal transportability.

"""
    AbstractCausalGraph

Abstract supertype for graphical causal models ([`CausalDAG`](@ref) and [`ADMG`](@ref)).
"""
abstract type AbstractCausalGraph end

function _topological_sort_checked(
        vertices::Vector{Symbol},
        children_map::Dict{Symbol, Vector{Symbol}},
        parents_map::Dict{Symbol, Vector{Symbol}}
    )::Vector{Symbol}
    indeg = Dict{Symbol, Int}(v => length(parents_map[v]) for v in vertices)
    queue = Symbol[v for v in vertices if indeg[v] == 0]
    order = Symbol[]
    sizehint!(order, length(vertices))
    head = 1
    while head <= length(queue)
        u = queue[head]
        head += 1
        push!(order, u)
        for w in children_map[u]
            indeg[w] -= 1
            if indeg[w] == 0
                push!(queue, w)
            end
        end
    end
    length(order) == length(vertices) ||
        throw(CausalGraphError("causal graph contains a directed cycle"))
    return order
end

function _build_directed_adjacency(
        vertices::Vector{Symbol},
        edges::Vector{Pair{Symbol, Symbol}}
    )
    vset = Set{Symbol}(vertices)
    parents_map = Dict{Symbol, Vector{Symbol}}(v => Symbol[] for v in vertices)
    children_map = Dict{Symbol, Vector{Symbol}}(v => Symbol[] for v in vertices)
    seen = Set{Pair{Symbol, Symbol}}()
    clean_edges = Pair{Symbol, Symbol}[]
    for (u, v) in edges
        u in vset || throw(CausalGraphError("edge source :$u is not in vertices"))
        v in vset || throw(CausalGraphError("edge target :$v is not in vertices"))
        u === v && throw(CausalGraphError("self-loop :$u => :$v is forbidden in a DAG"))
        p = u => v
        if !(p in seen)
            push!(seen, p)
            push!(clean_edges, p)
            push!(children_map[u], v)
            push!(parents_map[v], u)
        end
    end
    order = _topological_sort_checked(vertices, children_map, parents_map)
    return clean_edges, parents_map, children_map, order
end

"""
    CausalDAG(vertices::AbstractVector{Symbol}, edges::AbstractVector{<:Pair{Symbol, Symbol}})
    CausalDAG(edges::AbstractVector{<:Pair{Symbol, Symbol}})

Immutable directed acyclic graph with named `Symbol` vertices and directed edges `u => v`
encoding direct causal mechanisms (Pearl 2009, Ch. 1; Hernán & Robins 2026, Ch. 6).

Throws [`CausalGraphError`](@ref) if any directed cycle, self-loop, duplicate vertex, or
undeclared edge endpoint is encountered.
"""
struct CausalDAG <: AbstractCausalGraph
    vertices::Vector{Symbol}
    edges::Vector{Pair{Symbol, Symbol}}
    parents_map::Dict{Symbol, Vector{Symbol}}
    children_map::Dict{Symbol, Vector{Symbol}}
    topo_order::Vector{Symbol}

    function CausalDAG(
            vertices::AbstractVector{Symbol},
            edges::AbstractVector{<:Pair{Symbol, Symbol}}
        )
        verts = Symbol[v for v in vertices]
        allunique(verts) || throw(CausalGraphError("vertices must be unique"))
        edge_vec = Pair{Symbol, Symbol}[Pair{Symbol, Symbol}(first(e), last(e)) for e in edges]
        clean_edges, pmap, cmap, order = _build_directed_adjacency(verts, edge_vec)
        return new(verts, clean_edges, pmap, cmap, order)
    end
end

function CausalDAG(edges::AbstractVector{<:Pair{Symbol, Symbol}})
    verts = Symbol[]
    seen = Set{Symbol}()
    for (u, v) in edges
        if !(u in seen)
            push!(seen, u)
            push!(verts, u)
        end
        if !(v in seen)
            push!(seen, v)
            push!(verts, v)
        end
    end
    return CausalDAG(verts, edges)
end

function Base.:(==)(a::CausalDAG, b::CausalDAG)
    return Set(a.vertices) == Set(b.vertices) && Set(a.edges) == Set(b.edges)
end

function Base.hash(g::CausalDAG, h::UInt)
    return hash(Set(g.edges), hash(Set(g.vertices), hash(:CausalDAG, h)))
end

function Base.show(io::IO, g::CausalDAG)
    print(
        io, "CausalDAG(", length(g.vertices), " vertices, ",
        length(g.edges), " directed edges)"
    )
    return nothing
end

"""
    ADMG(vertices, directed_edges, bidirected_edges = Tuple{Symbol, Symbol}[])
    ADMG(directed_edges, bidirected_edges = Tuple{Symbol, Symbol}[])
    ADMG(dag::CausalDAG)

Immutable Acyclic Directed Mixed Graph (Richardson 2003; Shpitser & Pearl 2006) containing
directed causal edges `u => v` (`->`) and symmetric bidirected arcs `(u, v)` (`<->`)
representing unmeasured common causes (latent confounders).
"""
struct ADMG <: AbstractCausalGraph
    vertices::Vector{Symbol}
    directed::Vector{Pair{Symbol, Symbol}}
    bidirected::Vector{Tuple{Symbol, Symbol}}
    parents_map::Dict{Symbol, Vector{Symbol}}
    children_map::Dict{Symbol, Vector{Symbol}}
    spouses_map::Dict{Symbol, Vector{Symbol}}
    topo_order::Vector{Symbol}

    function ADMG(
            vertices::AbstractVector{Symbol},
            directed_edges::AbstractVector{<:Pair{Symbol, Symbol}},
            bidirected_edges::AbstractVector = Tuple{Symbol, Symbol}[]
        )
        verts = Symbol[v for v in vertices]
        allunique(verts) || throw(CausalGraphError("vertices must be unique"))
        vset = Set{Symbol}(verts)
        dir_vec = Pair{Symbol, Symbol}[
            Pair{Symbol, Symbol}(first(e), last(e)) for e in directed_edges
        ]
        clean_dir, pmap, cmap, order = _build_directed_adjacency(verts, dir_vec)

        smap = Dict{Symbol, Vector{Symbol}}(v => Symbol[] for v in verts)
        seen_bi = Set{Tuple{Symbol, Symbol}}()
        clean_bi = Tuple{Symbol, Symbol}[]
        for e in bidirected_edges
            u, v = e isa Pair ? (first(e), last(e)) : (e[1], e[2])
            us = Symbol(u)
            vs = Symbol(v)
            us in vset || throw(CausalGraphError("bidirected endpoint :$us is not in vertices"))
            vs in vset || throw(CausalGraphError("bidirected endpoint :$vs is not in vertices"))
            us === vs && throw(CausalGraphError("self bidirected loop :$us <-> :$vs is forbidden"))
            canon = string(us) <= string(vs) ? (us, vs) : (vs, us)
            if !(canon in seen_bi)
                push!(seen_bi, canon)
                push!(clean_bi, canon)
                push!(smap[us], vs)
                push!(smap[vs], us)
            end
        end
        return new(verts, clean_dir, clean_bi, pmap, cmap, smap, order)
    end
end

function ADMG(
        directed_edges::AbstractVector{<:Pair{Symbol, Symbol}},
        bidirected_edges::AbstractVector = Tuple{Symbol, Symbol}[]
    )
    verts = Symbol[]
    seen = Set{Symbol}()
    for (u, v) in directed_edges
        for x in (u, v)
            if !(x in seen)
                push!(seen, x)
                push!(verts, x)
            end
        end
    end
    for e in bidirected_edges
        u, v = e isa Pair ? (first(e), last(e)) : (e[1], e[2])
        for x in (Symbol(u), Symbol(v))
            if !(x in seen)
                push!(seen, x)
                push!(verts, x)
            end
        end
    end
    return ADMG(verts, directed_edges, bidirected_edges)
end

ADMG(g::CausalDAG) = ADMG(g.vertices, g.edges, Tuple{Symbol, Symbol}[])
ADMG(g::ADMG) = g

function Base.:(==)(a::ADMG, b::ADMG)
    return Set(a.vertices) == Set(b.vertices) &&
        Set(a.directed) == Set(b.directed) &&
        Set(a.bidirected) == Set(b.bidirected)
end

function Base.hash(g::ADMG, h::UInt)
    return hash(
        Set(g.bidirected),
        hash(Set(g.directed), hash(Set(g.vertices), hash(:ADMG, h))),
    )
end

function Base.show(io::IO, g::ADMG)
    print(
        io, "ADMG(", length(g.vertices), " vertices, ",
        length(g.directed), " directed, ",
        length(g.bidirected), " bidirected)"
    )
    return nothing
end

# ------------------------------------------------------------------------------
# Basic graph queries and structural operations
# ------------------------------------------------------------------------------

function _as_symbol_vec(x::Symbol)::Vector{Symbol}
    return Symbol[x]
end

function _as_symbol_vec(xs::AbstractVector{Symbol})::Vector{Symbol}
    return collect(Symbol, xs)
end

function _as_symbol_vec(xs::AbstractSet{Symbol})::Vector{Symbol}
    return collect(Symbol, xs)
end

function _check_vertices_present(g::AbstractCausalGraph, xs::Vector{Symbol})
    vset = Set{Symbol}(g.vertices)
    for x in xs
        x in vset || throw(CausalGraphError("vertex :$x is not in graph"))
    end
    return nothing
end

"""
    graph_vertices(g::AbstractCausalGraph) -> Vector{Symbol}

Return a copy of the vertex labels of `g`.
"""
graph_vertices(g::AbstractCausalGraph)::Vector{Symbol} = copy(g.vertices)

"""
    directed_edges(g::AbstractCausalGraph) -> Vector{Pair{Symbol, Symbol}}

Return a copy of the directed causal edges `u => v` of `g`.
"""
directed_edges(g::CausalDAG)::Vector{Pair{Symbol, Symbol}} = copy(g.edges)
directed_edges(g::ADMG)::Vector{Pair{Symbol, Symbol}} = copy(g.directed)

"""
    bidirected_edges(g::AbstractCausalGraph) -> Vector{Tuple{Symbol, Symbol}}

Return a copy of the bidirected latent-confounder arcs `(u, v)` of `g` (empty for a
[`CausalDAG`](@ref)).
"""
bidirected_edges(::CausalDAG)::Vector{Tuple{Symbol, Symbol}} = Tuple{Symbol, Symbol}[]
bidirected_edges(g::ADMG)::Vector{Tuple{Symbol, Symbol}} = copy(g.bidirected)

"""
    topological_order(g::AbstractCausalGraph) -> Vector{Symbol}

Return a topological ordering of the vertices of `g` respecting all directed edges.
"""
topological_order(g::AbstractCausalGraph)::Vector{Symbol} = copy(g.topo_order)

"""
    parents(g::AbstractCausalGraph, v::Symbol) -> Vector{Symbol}

Return the direct parents of vertex `v` in `g`.
"""
function parents(g::AbstractCausalGraph, v::Symbol)::Vector{Symbol}
    haskey(g.parents_map, v) || throw(CausalGraphError("vertex :$v is not in graph"))
    return copy(g.parents_map[v])
end

"""
    children(g::AbstractCausalGraph, v::Symbol) -> Vector{Symbol}

Return the direct children of vertex `v` in `g`.
"""
function children(g::AbstractCausalGraph, v::Symbol)::Vector{Symbol}
    haskey(g.children_map, v) || throw(CausalGraphError("vertex :$v is not in graph"))
    return copy(g.children_map[v])
end

_spouses(::CausalDAG, ::Symbol)::Vector{Symbol} = Symbol[]
_spouses(g::ADMG, v::Symbol)::Vector{Symbol} = g.spouses_map[v]

"""
    ancestors(g::AbstractCausalGraph, X) -> Set{Symbol}

Return the set of all ancestors of `X` in `g` (inclusive of `X` itself).
"""
function ancestors(g::AbstractCausalGraph, X)::Set{Symbol}
    xs = _as_symbol_vec(X)
    _check_vertices_present(g, xs)
    visited = Set{Symbol}(xs)
    stack = copy(xs)
    while !isempty(stack)
        v = pop!(stack)
        for p in g.parents_map[v]
            if !(p in visited)
                push!(visited, p)
                push!(stack, p)
            end
        end
    end
    return visited
end

"""
    descendants(g::AbstractCausalGraph, X) -> Set{Symbol}

Return the set of all descendants of `X` in `g` (inclusive of `X` itself).
"""
function descendants(g::AbstractCausalGraph, X)::Set{Symbol}
    xs = _as_symbol_vec(X)
    _check_vertices_present(g, xs)
    visited = Set{Symbol}(xs)
    stack = copy(xs)
    while !isempty(stack)
        v = pop!(stack)
        for c in g.children_map[v]
            if !(c in visited)
                push!(visited, c)
                push!(stack, c)
            end
        end
    end
    return visited
end

"""
    nondescendants(g::AbstractCausalGraph, X) -> Set{Symbol}

Return all vertices in `g` that are not descendants of `X`.
"""
function nondescendants(g::AbstractCausalGraph, X)::Set{Symbol}
    de = descendants(g, X)
    return Set{Symbol}(v for v in g.vertices if !(v in de))
end

"""
    induced_subgraph(g::AbstractCausalGraph, subset) -> AbstractCausalGraph

Return the induced subgraph of `g` on vertices in `subset`, preserving vertex ordering and
both directed and bidirected edges.
"""
function induced_subgraph(g::CausalDAG, subset)::CausalDAG
    ss = _as_symbol_vec(subset)
    _check_vertices_present(g, ss)
    keep = Set{Symbol}(ss)
    verts = Symbol[v for v in g.vertices if v in keep]
    es = Pair{Symbol, Symbol}[e for e in g.edges if first(e) in keep && last(e) in keep]
    return CausalDAG(verts, es)
end

function induced_subgraph(g::ADMG, subset)::ADMG
    ss = _as_symbol_vec(subset)
    _check_vertices_present(g, ss)
    keep = Set{Symbol}(ss)
    verts = Symbol[v for v in g.vertices if v in keep]
    des = Pair{Symbol, Symbol}[e for e in g.directed if first(e) in keep && last(e) in keep]
    bes = Tuple{Symbol, Symbol}[e for e in g.bidirected if e[1] in keep && e[2] in keep]
    return ADMG(verts, des, bes)
end

"""
    c_components(g::AbstractCausalGraph) -> Vector{Vector{Symbol}}

Decompose `g` into its confounded components (c-components / districts): connected
components of the bidirected subgraph. For a [`CausalDAG`](@ref), every vertex forms its
own singleton c-component.
"""
function c_components(g::CausalDAG)::Vector{Vector{Symbol}}
    return Vector{Symbol}[Symbol[v] for v in g.topo_order]
end

function c_components(g::ADMG)::Vector{Vector{Symbol}}
    visited = Set{Symbol}()
    comps = Vector{Symbol}[]
    for v in g.topo_order
        v in visited && continue
        comp = Symbol[]
        stack = Symbol[v]
        push!(visited, v)
        while !isempty(stack)
            u = pop!(stack)
            push!(comp, u)
            for s in g.spouses_map[u]
                if !(s in visited)
                    push!(visited, s)
                    push!(stack, s)
                end
            end
        end
        # Order component according to topological order for canonical determinism
        cset = Set{Symbol}(comp)
        ordered = Symbol[w for w in g.topo_order if w in cset]
        push!(comps, ordered)
    end
    return comps
end

"""
    district(g::AbstractCausalGraph, v::Symbol) -> Vector{Symbol}

Return the c-component (district) containing vertex `v` in `g`.
"""
function district(g::AbstractCausalGraph, v::Symbol)::Vector{Symbol}
    _check_vertices_present(g, Symbol[v])
    for comp in c_components(g)
        v in comp && return comp
    end
    return Symbol[v]
end

"""
    mutilate(g::AbstractCausalGraph, X; incoming = true, outgoing = false)

Return the mutilated causal graph obtained by removing edges incident to `X`:
- `incoming = true, outgoing = false`: ``G_{\\overline{X}}`` (removes all incoming directed
  edges into `X` and all bidirected arcs incident to `X`).
- `incoming = false, outgoing = true`: ``G_{\\underline{X}}`` (removes all outgoing directed
  edges from `X`, keeping bidirected arcs intact).
- `incoming = true, outgoing = true`: ``G_{\\overline{X}, \\underline{X}}``.
"""
function mutilate(
        g::CausalDAG,
        X;
        incoming::Bool = true,
        outgoing::Bool = false
    )::CausalDAG
    xs = _as_symbol_vec(X)
    _check_vertices_present(g, xs)
    xset = Set{Symbol}(xs)
    es = Pair{Symbol, Symbol}[
        e for e in g.edges if !(incoming && last(e) in xset) && !(outgoing && first(e) in xset)
    ]
    return CausalDAG(g.vertices, es)
end

function mutilate(
        g::ADMG,
        X;
        incoming::Bool = true,
        outgoing::Bool = false
    )::ADMG
    xs = _as_symbol_vec(X)
    _check_vertices_present(g, xs)
    xset = Set{Symbol}(xs)
    des = Pair{Symbol, Symbol}[
        e for e in g.directed if !(incoming && last(e) in xset) && !(outgoing && first(e) in xset)
    ]
    bes = Tuple{Symbol, Symbol}[
        e for e in g.bidirected if !(incoming && (e[1] in xset || e[2] in xset))
    ]
    return ADMG(g.vertices, des, bes)
end

# ------------------------------------------------------------------------------
# Single-World Intervention Graphs (SWIGs — Richardson & Robins 2013; What If Ch. 7.5)
# ------------------------------------------------------------------------------

"""
    SWIG

Immutable Single-World Intervention Graph (Richardson & Robins 2013; Hernán & Robins 2026,
Ch. 7.5) constructed by [`swig`](@ref). Each intervened node `A` is split into a pre-intervention
random half `A` (inheriting all incoming directed and bidirected edges) and a fixed
intervention half `fixed_nodes[A]` (inheriting all outgoing directed edges).

Conditional exchangeability ``Y^a \\perp\\!\\!\\!\\perp A \\mid L`` can be verified directly
with [`d_separated`](@ref)`(s, :Y, :A, [:L])`.
"""
struct SWIG
    graph::ADMG
    intervened::Vector{Symbol}
    random_nodes::Dict{Symbol, Symbol}
    fixed_nodes::Dict{Symbol, Symbol}
    potential_outcomes::Dict{Symbol, Symbol}
end

function Base.show(io::IO, s::SWIG)
    print(
        io, "SWIG(intervened=", s.intervened, ", ",
        length(s.graph.vertices), " vertices, ",
        length(s.graph.directed), " directed, ",
        length(s.graph.bidirected), " bidirected)"
    )
    return nothing
end

"""
    swig(g::AbstractCausalGraph, intervene; fixed_names = Dict{Symbol, Symbol}()) -> SWIG

Construct the Single-World Intervention Graph (SWIG) for intervention set `intervene` by
applying Richardson & Robins (2013) node splitting (`A -> (A, a)`). Every intervened node `A`
retains its incoming directed and bidirected edges on the random half `A`, while all outgoing
directed edges from `A` are moved onto the fixed half `fixed_names[A]` (default
`Symbol(lowercase(string(A)), "_fixed")` unless supplied). Descendants of `intervene` are
recorded in `potential_outcomes`.
"""
function swig(
        g::AbstractCausalGraph,
        intervene;
        fixed_names::AbstractDict{Symbol, Symbol} = Dict{Symbol, Symbol}()
    )::SWIG
    admg = ADMG(g)
    inter = _as_symbol_vec(intervene)
    _check_vertices_present(admg, inter)
    inter_set = Set{Symbol}(inter)
    vset = Set{Symbol}(admg.vertices)

    rand_map = Dict{Symbol, Symbol}()
    fixed_map = Dict{Symbol, Symbol}()
    verts = copy(admg.vertices)
    for a in inter
        rand_map[a] = a
        fname = get(fixed_names, a, Symbol(lowercase(string(a)), "_fixed"))
        while fname in vset || fname in values(fixed_map)
            fname = Symbol(string(fname), "_")
        end
        fixed_map[a] = fname
        push!(verts, fname)
    end

    new_dir = Pair{Symbol, Symbol}[]
    for (u, v) in admg.directed
        src = u in inter_set ? fixed_map[u] : u
        push!(new_dir, src => v)
    end
    # Bidirected edges stay attached to the pre-intervention random half
    new_bi = copy(admg.bidirected)

    # Track descendants of fixed nodes as potential-outcome variables
    new_admg = ADMG(verts, new_dir, new_bi)
    fixed_list = Symbol[fixed_map[a] for a in inter]
    desc_fixed = isempty(fixed_list) ? Set{Symbol}() : descendants(new_admg, fixed_list)
    pot_map = Dict{Symbol, Symbol}()
    for v in admg.vertices
        if v in desc_fixed
            pot_map[v] = v
        end
    end
    return SWIG(new_admg, inter, rand_map, fixed_map, pot_map)
end

# ------------------------------------------------------------------------------
# Exact d-separation / m-separation (Bayes-Ball for DAGs and ADMGs)
# ------------------------------------------------------------------------------

"""
    d_separated(g::AbstractCausalGraph, X, Y, Z = Symbol[]) -> Bool
    d_separated(s::SWIG, X, Y, Z = Symbol[]) -> Bool

Test exact d-separation (for [`CausalDAG`](@ref)) or m-separation (for [`ADMG`](@ref) and
[`SWIG`](@ref)) of vertex sets `X` and `Y` given conditioning set `Z` in ``O(|V| + |E|)``
time using Bayes-Ball / active-trail reachability.
"""
function d_separated(
        g::AbstractCausalGraph,
        X,
        Y,
        Z = Symbol[]
    )::Bool
    xs = _as_symbol_vec(X)
    ys = _as_symbol_vec(Y)
    zs = _as_symbol_vec(Z)
    _check_vertices_present(g, xs)
    _check_vertices_present(g, ys)
    _check_vertices_present(g, zs)

    (isempty(xs) || isempty(ys)) && return true
    zset = Set{Symbol}(zs)
    yset = Set{Symbol}(ys)
    # Any vertex in both X and Y that is not conditioned on is trivially d-connected
    for x in xs
        if (x in yset) && !(x in zset)
            return false
        end
    end

    anc_z = isempty(zs) ? Set{Symbol}() : ancestors(g, zs)

    # State = (node, arrived_by_arrowhead::Bool)
    # arrived_by_arrowhead = true  -> arrived via u -> v or u <-> v
    # arrived_by_arrowhead = false -> arrived via v -> w (moving child -> parent)
    visited = Set{Tuple{Symbol, Bool}}()
    queue = Tuple{Symbol, Bool}[]

    for x in xs
        x in zset && continue
        for c in g.children_map[x]
            st = (c, true)
            if !(st in visited)
                push!(visited, st)
                push!(queue, st)
            end
        end
        for p in g.parents_map[x]
            st = (p, false)
            if !(st in visited)
                push!(visited, st)
                push!(queue, st)
            end
        end
        for s in _spouses(g, x)
            st = (s, true)
            if !(st in visited)
                push!(visited, st)
                push!(queue, st)
            end
        end
    end

    head = 1
    while head <= length(queue)
        v, via_arrow = queue[head]
        head += 1
        if (v in yset) && !(v in zset)
            return false
        end

        if via_arrow
            # Non-collider continuation through tail (v -> c) if v not in Z
            if !(v in zset)
                for c in g.children_map[v]
                    st = (c, true)
                    if !(st in visited)
                        push!(visited, st)
                        push!(queue, st)
                    end
                end
            end
            # Collider activation at v if v in An(Z): exit via arrowhead at v
            if v in anc_z
                for p in g.parents_map[v]
                    st = (p, false)
                    if !(st in visited)
                        push!(visited, st)
                        push!(queue, st)
                    end
                end
                for s in _spouses(g, v)
                    st = (s, true)
                    if !(st in visited)
                        push!(visited, st)
                        push!(queue, st)
                    end
                end
            end
        else
            # Arrived via tail (v -> w): non-collider, active iff v not in Z
            if !(v in zset)
                for c in g.children_map[v]
                    st = (c, true)
                    if !(st in visited)
                        push!(visited, st)
                        push!(queue, st)
                    end
                end
                for p in g.parents_map[v]
                    st = (p, false)
                    if !(st in visited)
                        push!(visited, st)
                        push!(queue, st)
                    end
                end
                for s in _spouses(g, v)
                    st = (s, true)
                    if !(st in visited)
                        push!(visited, st)
                        push!(queue, st)
                    end
                end
            end
        end
    end
    return true
end

function d_separated(s::SWIG, X, Y, Z = Symbol[])::Bool
    return d_separated(s.graph, X, Y, Z)
end

# ------------------------------------------------------------------------------
# Testable conditional independence implications (basis set matching dagitty)
# ------------------------------------------------------------------------------

"""
    ConditionalIndependence

Immutable testable conditional independence implication `x ⟂ y | given` implied by a causal
graph (Pearl 2009, Ch. 1; `dagitty::impliedConditionalIndependencies`).
"""
struct ConditionalIndependence
    x::Symbol
    y::Symbol
    given::Vector{Symbol}
end

function Base.:(==)(a::ConditionalIndependence, b::ConditionalIndependence)
    same_pair = (a.x === b.x && a.y === b.y) || (a.x === b.y && a.y === b.x)
    return same_pair && Set(a.given) == Set(b.given)
end

function Base.hash(c::ConditionalIndependence, h::UInt)
    p = string(c.x) <= string(c.y) ? (c.x, c.y) : (c.y, c.x)
    return hash(Set(c.given), hash(p, hash(:ConditionalIndependence, h)))
end

function Base.show(io::IO, c::ConditionalIndependence)
    if isempty(c.given)
        print(io, c.x, " ⟂ ", c.y)
    else
        print(io, c.x, " ⟂ ", c.y, " | {", join(c.given, ", "), "}")
    end
    return nothing
end

function _are_adjacent(g::AbstractCausalGraph, u::Symbol, v::Symbol)::Bool
    return (v in g.children_map[u]) || (u in g.children_map[v]) || (v in _spouses(g, u))
end

"""
    testable_implications(g::AbstractCausalGraph; max_cond_size = nothing) -> Vector{ConditionalIndependence}

Return the basis set of testable conditional independence implications implied by `g`.
For a [`CausalDAG`](@ref), enumerates each non-adjacent pair `(u, v)` and returns the
Markov basis conditioning set `parents(g, v)` (where `u` is a non-descendant of `v`),
matching `dagitty::impliedConditionalIndependencies(g, type = "basis.set")`. For an
[`ADMG`](@ref), searches separating sets up to `max_cond_size` (default `length(g.vertices) - 2`)
and returns a minimal separating set for every m-separable non-adjacent pair.
"""
function testable_implications(
        g::CausalDAG;
        max_cond_size::Union{Nothing, Int} = nothing
    )::Vector{ConditionalIndependence}
    order = g.topo_order
    pos = Dict{Symbol, Int}(v => i for (i, v) in enumerate(order))
    out = ConditionalIndependence[]
    n = length(order)
    for i in 1:n
        u = order[i]
        for j in (i + 1):n
            v = order[j]
            _are_adjacent(g, u, v) && continue
            # v comes after u in topological order => u is a non-descendant of v
            # Conditioning on Pa(v) (which are all before v) separates u and v.
            cond = sort(copy(g.parents_map[v]); by = s -> pos[s])
            if max_cond_size === nothing || length(cond) <= max_cond_size
                push!(out, ConditionalIndependence(u, v, cond))
            end
        end
    end
    return out
end

function testable_implications(
        g::ADMG;
        max_cond_size::Union{Nothing, Int} = nothing
    )::Vector{ConditionalIndependence}
    verts = g.topo_order
    n = length(verts)
    limit = max_cond_size === nothing ? max(n - 2, 0) : max_cond_size
    out = ConditionalIndependence[]
    for i in 1:n
        u = verts[i]
        for j in (i + 1):n
            v = verts[j]
            _are_adjacent(g, u, v) && continue
            # Candidate conditioning vertices: An({u, v}) \ {u, v} (exact for m-separation)
            anc = ancestors(g, Symbol[u, v])
            cands = Symbol[w for w in verts if (w in anc) && w !== u && w !== v]
            found = false
            for k in 0:min(limit, length(cands))
                for sub in _combinations(cands, k)
                    if d_separated(g, u, v, sub)
                        push!(out, ConditionalIndependence(u, v, sub))
                        found = true
                        break
                    end
                end
                found && break
            end
        end
    end
    return out
end

function _combinations(items::Vector{Symbol}, k::Int)::Vector{Vector{Symbol}}
    k == 0 && return Vector{Symbol}[Symbol[]]
    n = length(items)
    k > n && return Vector{Symbol}[]
    res = Vector{Symbol}[]
    buf = Vector{Symbol}(undef, k)
    _comb_rec!(res, items, buf, 1, 1, k)
    return res
end

function _comb_rec!(
        res::Vector{Vector{Symbol}},
        items::Vector{Symbol},
        buf::Vector{Symbol},
        start::Int,
        depth::Int,
        k::Int
    )
    if depth > k
        push!(res, copy(buf))
        return nothing
    end
    n = length(items)
    limit = n - (k - depth)
    for i in start:limit
        buf[depth] = items[i]
        _comb_rec!(res, items, buf, i + 1, depth + 1, k)
    end
    return nothing
end

# ------------------------------------------------------------------------------
# Generalized Adjustment Criterion (Perković et al. 2018 / dagitty exact parity)
# ------------------------------------------------------------------------------

# Return all causal nodes cn(X, Y, G) lying on proper causal paths from X to Y (excluding X),
# and the set of first edges (x => v) leaving X on proper causal paths.
function _proper_causal_structure(g::AbstractCausalGraph, xs::Vector{Symbol}, ys::Vector{Symbol})
    xset = Set{Symbol}(xs)
    yset = Set{Symbol}(ys)
    # Forward reachability from X without re-entering X
    fwd = Set{Symbol}()
    stack = Symbol[]
    for x in xs
        for c in g.children_map[x]
            if !(c in xset) && !(c in fwd)
                push!(fwd, c)
                push!(stack, c)
            end
        end
    end
    while !isempty(stack)
        v = pop!(stack)
        for c in g.children_map[v]
            if !(c in xset) && !(c in fwd)
                push!(fwd, c)
                push!(stack, c)
            end
        end
    end

    # Backward reachability from Y within fwd (never passing through X)
    cn = Set{Symbol}()
    bstack = Symbol[]
    for y in ys
        if y in fwd
            push!(cn, y)
            push!(bstack, y)
        end
    end
    while !isempty(bstack)
        v = pop!(bstack)
        for p in g.parents_map[v]
            if (p in fwd) && !(p in cn)
                push!(cn, p)
                push!(bstack, p)
            end
        end
    end

    first_edges = Set{Pair{Symbol, Symbol}}()
    for x in xs
        for c in g.children_map[x]
            if c in cn
                push!(first_edges, x => c)
            end
        end
    end

    forb = isempty(cn) ? Set{Symbol}() : descendants(g, collect(Symbol, cn))
    union!(forb, xset)
    return cn, forb, first_edges
end

function _proper_backdoor_graph(
        g::AbstractCausalGraph,
        first_edges::Set{Pair{Symbol, Symbol}}
    )::ADMG
    admg = ADMG(g)
    des = Pair{Symbol, Symbol}[e for e in admg.directed if !(e in first_edges)]
    return ADMG(admg.vertices, des, admg.bidirected)
end

"""
    is_valid_adjustment_set(g::AbstractCausalGraph, X, Y, Z) -> Bool

Test whether `Z` is a valid covariate adjustment set for the total causal effect of `X` on
`Y` in `g` under the sound-and-complete generalized adjustment criterion of Shpitser,
VanderWeele & Robins (2010) and Perković et al. (2018) (exact parity with
`dagitty::adjustmentSets`).
"""
function is_valid_adjustment_set(g::AbstractCausalGraph, X, Y, Z)::Bool
    xs = _as_symbol_vec(X)
    ys = _as_symbol_vec(Y)
    zs = _as_symbol_vec(Z)
    _check_vertices_present(g, xs)
    _check_vertices_present(g, ys)
    _check_vertices_present(g, zs)
    xset = Set{Symbol}(xs)
    yset = Set{Symbol}(ys)
    zset = Set{Symbol}(zs)
    isempty(intersect(xset, yset)) ||
        throw(CausalGraphError("treatment X and outcome Y must be disjoint"))
    (!isempty(intersect(zset, xset)) || !isempty(intersect(zset, yset))) && return false

    _, forb, first_edges = _proper_causal_structure(g, xs, ys)
    isempty(intersect(zset, forb)) || return false
    pbd = _proper_backdoor_graph(g, first_edges)
    return d_separated(pbd, xs, ys, zs)
end

"""
    canonical_adjustment_set(g::AbstractCausalGraph, X, Y; allowed = nothing) -> Union{Nothing, Vector{Symbol}}

Compute the Perković et al. (2018) canonical adjustment set
``\\operatorname{An}_G(X \\cup Y) \\setminus \\operatorname{Forb}(X, Y, G)`` (intersected
with `allowed` if provided). Returns `nothing` when no valid adjustment set exists
(matching `dagitty::adjustmentSets(g, X, Y, type = "canonical")`).
"""
function canonical_adjustment_set(
        g::AbstractCausalGraph,
        X,
        Y;
        allowed::Union{Nothing, AbstractVector{Symbol}} = nothing
    )::Union{Nothing, Vector{Symbol}}
    xs = _as_symbol_vec(X)
    ys = _as_symbol_vec(Y)
    _check_vertices_present(g, xs)
    _check_vertices_present(g, ys)
    _, forb, _ = _proper_causal_structure(g, xs, ys)
    yset = Set{Symbol}(ys)
    anc = ancestors(g, vcat(xs, ys))
    allow_set = allowed === nothing ? Set{Symbol}(g.vertices) : Set{Symbol}(allowed)
    cand = Symbol[
        v for v in g.topo_order if (v in anc) && !(v in forb) && !(v in yset) && (v in allow_set)
    ]
    return is_valid_adjustment_set(g, xs, ys, cand) ? cand : nothing
end

"""
    backdoor_sets(g::AbstractCausalGraph, X, Y; allowed = nothing, max_size = nothing) -> Vector{Vector{Symbol}}

Enumerate all valid adjustment sets for the total causal effect of `X` on `Y` in `g`.
Optionally restrict candidate covariates to `allowed` or cardinality `<= max_size`.
"""
function backdoor_sets(
        g::AbstractCausalGraph,
        X,
        Y;
        allowed::Union{Nothing, AbstractVector{Symbol}} = nothing,
        max_size::Union{Nothing, Int} = nothing
    )::Vector{Vector{Symbol}}
    xs = _as_symbol_vec(X)
    ys = _as_symbol_vec(Y)
    _check_vertices_present(g, xs)
    _check_vertices_present(g, ys)
    _, forb, first_edges = _proper_causal_structure(g, xs, ys)
    yset = Set{Symbol}(ys)
    allow_set = allowed === nothing ? Set{Symbol}(g.vertices) : Set{Symbol}(allowed)
    cands = Symbol[
        v for v in g.topo_order if !(v in forb) && !(v in yset) && (v in allow_set)
    ]
    pbd = _proper_backdoor_graph(g, first_edges)
    limit = max_size === nothing ? length(cands) : min(max_size, length(cands))
    valid = Vector{Symbol}[]
    for k in 0:limit
        for sub in _combinations(cands, k)
            if d_separated(pbd, xs, ys, sub)
                push!(valid, sub)
            end
        end
    end
    return valid
end

"""
    minimal_backdoor_sets(g::AbstractCausalGraph, X, Y; allowed = nothing) -> Vector{Vector{Symbol}}

Enumerate all inclusion-minimal valid adjustment sets for the total causal effect of `X` on
`Y` in `g`, matching `dagitty::adjustmentSets(g, X, Y, type = "minimal")`.
"""
function minimal_backdoor_sets(
        g::AbstractCausalGraph,
        X,
        Y;
        allowed::Union{Nothing, AbstractVector{Symbol}} = nothing
    )::Vector{Vector{Symbol}}
    xs = _as_symbol_vec(X)
    ys = _as_symbol_vec(Y)
    _check_vertices_present(g, xs)
    _check_vertices_present(g, ys)
    _, forb, first_edges = _proper_causal_structure(g, xs, ys)
    yset = Set{Symbol}(ys)
    allow_set = allowed === nothing ? Set{Symbol}(g.vertices) : Set{Symbol}(allowed)
    # Any vertex outside An(X ∪ Y) is redundant in a minimal separating set
    anc = ancestors(g, vcat(xs, ys))
    cands = Symbol[
        v for v in g.topo_order if (v in anc) && !(v in forb) && !(v in yset) && (v in allow_set)
    ]
    pbd = _proper_backdoor_graph(g, first_edges)
    minimal = Vector{Symbol}[]
    minimal_sets = Set{Symbol}[]
    for k in 0:length(cands)
        for sub in _combinations(cands, k)
            ssub = Set{Symbol}(sub)
            any(m -> issubset(m, ssub), minimal_sets) && continue
            if d_separated(pbd, xs, ys, sub)
                push!(minimal, sub)
                push!(minimal_sets, ssub)
            end
        end
    end
    return minimal
end

# ------------------------------------------------------------------------------
# Front-door Criterion and Front-door Estimator (Pearl Ch. 3.3.2–3.3.3)
# ------------------------------------------------------------------------------

function _has_directed_path_avoiding(
        g::AbstractCausalGraph,
        xs::Vector{Symbol},
        ys::Vector{Symbol},
        blocked::Set{Symbol}
    )::Bool
    yset = Set{Symbol}(ys)
    visited = Set{Symbol}()
    stack = Symbol[]
    for x in xs
        if !(x in blocked)
            push!(visited, x)
            push!(stack, x)
        end
    end
    while !isempty(stack)
        u = pop!(stack)
        for c in g.children_map[u]
            c in blocked && continue
            c in yset && return true
            if !(c in visited)
                push!(visited, c)
                push!(stack, c)
            end
        end
    end
    return false
end

"""
    is_frontdoor_set(g::AbstractCausalGraph, X, Y, Z) -> Bool

Check Pearl's front-door criterion (Pearl 2009, Definition 3.3.3) for mediator set `Z`
relative to `(X, Y)`:
1. `Z` intercepts all directed paths from `X` to `Y`.
2. There is no unblocked back-door path from `X` to `Z`.
3. All back-door paths from `Z` to `Y` are blocked by `X`.
"""
function is_frontdoor_set(g::AbstractCausalGraph, X, Y, Z)::Bool
    xs = _as_symbol_vec(X)
    ys = _as_symbol_vec(Y)
    zs = _as_symbol_vec(Z)
    _check_vertices_present(g, xs)
    _check_vertices_present(g, ys)
    _check_vertices_present(g, zs)
    isempty(zs) && return false
    xset = Set{Symbol}(xs)
    yset = Set{Symbol}(ys)
    zset = Set{Symbol}(zs)
    isempty(intersect(xset, yset)) || return false
    isempty(intersect(zset, xset)) || return false
    isempty(intersect(zset, yset)) || return false

    # Condition 1: Z intercepts all directed paths from X to Y
    _has_directed_path_avoiding(g, xs, ys, zset) && return false
    # Condition 2: Empty set is a valid adjustment set for (X, Z)
    is_valid_adjustment_set(g, xs, zs, Symbol[]) || return false
    # Condition 3: X is a valid adjustment set for (Z, Y)
    is_valid_adjustment_set(g, zs, ys, xs) || return false
    return true
end

"""
    frontdoor_sets(g::AbstractCausalGraph, X, Y; max_size = nothing) -> Vector{Vector{Symbol}}

Enumerate all non-empty mediator sets `Z` satisfying Pearl's front-door criterion for `(X, Y)`.
"""
function frontdoor_sets(
        g::AbstractCausalGraph,
        X,
        Y;
        max_size::Union{Nothing, Int} = nothing
    )::Vector{Vector{Symbol}}
    xs = _as_symbol_vec(X)
    ys = _as_symbol_vec(Y)
    _check_vertices_present(g, xs)
    _check_vertices_present(g, ys)
    cn, _, _ = _proper_causal_structure(g, xs, ys)
    yset = Set{Symbol}(ys)
    cands = Symbol[v for v in g.topo_order if (v in cn) && !(v in yset)]
    limit = max_size === nothing ? length(cands) : min(max_size, length(cands))
    out = Vector{Symbol}[]
    for k in 1:limit
        for sub in _combinations(cands, k)
            if is_frontdoor_set(g, xs, ys, sub)
                push!(out, sub)
            end
        end
    end
    return out
end

"""
    FrontdoorResult

Immutable result of [`frontdoor_estimate`](@ref) reporting estimated interventional
expectations `E[Y | do(X = x)]`, the average treatment effect `ate = E[Y | do(X = 1)] - E[Y | do(X = 0)]`,
standard error, confidence interval, and estimation method (`:discrete` or `:linear`).
"""
struct FrontdoorResult
    method::Symbol
    ate::Float64
    se::Float64
    ci_lower::Float64
    ci_upper::Float64
    e_y1::Float64
    e_y0::Float64
    interventional_means::Dict{Any, Float64}
    n::Int
end

function Base.show(io::IO, r::FrontdoorResult)
    print(
        io, "FrontdoorResult(method=:", r.method,
        ", ate=", round(r.ate; digits = 4),
        ", se=", isnan(r.se) ? "NaN" : string(round(r.se; digits = 4)),
        ", n=", r.n, ")"
    )
    return nothing
end

function _discrete_frontdoor_means(
        x::AbstractVector,
        m::AbstractVector,
        y::Vector{Float64}
    )::Dict{Any, Float64}
    n = length(y)
    x_levels = unique(x)
    m_levels = unique(m)
    # P(X = x')
    px = Dict{Any, Float64}()
    for xi in x
        px[xi] = get(px, xi, 0.0) + 1.0 / n
    end
    # P(M = m | X = x)
    count_x = Dict{Any, Int}()
    count_xm = Dict{Tuple{Any, Any}, Int}()
    sum_xmy = Dict{Tuple{Any, Any}, Float64}()
    for i in 1:n
        xi = x[i]
        mi = m[i]
        count_x[xi] = get(count_x, xi, 0) + 1
        key = (xi, mi)
        count_xm[key] = get(count_xm, key, 0) + 1
        sum_xmy[key] = get(sum_xmy, key, 0.0) + y[i]
    end
    means = Dict{Any, Float64}()
    for x0 in x_levels
        cx0 = count_x[x0]
        total = 0.0
        for mv in m_levels
            pm_given_x0 = get(count_xm, (x0, mv), 0) / cx0
            pm_given_x0 == 0.0 && continue
            inner = 0.0
            for xp in x_levels
                cxpm = get(count_xm, (xp, mv), 0)
                if cxpm > 0
                    ey_xpm = sum_xmy[(xp, mv)] / cxpm
                    inner += ey_xpm * px[xp]
                end
            end
            total += pm_given_x0 * inner
        end
        means[x0] = total
    end
    return means
end

"""
    frontdoor_estimate(x, m, y; method = :auto, n_boot = 200, alpha = 0.05, rng = Xoshiro(42)) -> FrontdoorResult
    frontdoor_estimate(joint_counts::AbstractDict) -> FrontdoorResult

Estimate the causal effect via Pearl's front-door adjustment formula:
``E[Y \\mid \\mathrm{do}(X = x)] = \\sum_m P(M = m \\mid X = x) \\sum_{x'} E[Y \\mid X = x', M = m] P(X = x')``.

- `method = :discrete`: exact nonparametric plug-in front-door formula with nonparametric
  bootstrap SEs (selected automatically when `x` and `m` have `<= 20` unique values).
- `method = :linear`: parametric two-stage linear front-door estimator (`M ~ 1 + X`,
  `Y ~ 1 + M + X`, ATE = ``\\hat{\\alpha}_X \\hat{\\beta}_M``) with exact delta-method SE.
- Passing `joint_counts::AbstractDict` mapping `(x, m, y) => probability_or_count` computes
  the exact population front-door functional (matching Pearl 2009, Ch. 3.3.3).
"""
function frontdoor_estimate(
        x::AbstractVector,
        m::AbstractVector,
        y::AbstractVector{<:Real};
        method::Symbol = :auto,
        n_boot::Int = 200,
        alpha::Float64 = _DEFAULT_ALPHA,
        rng::AbstractRNG = Xoshiro(42)
    )::FrontdoorResult
    n = length(y)
    (length(x) == n && length(m) == n) ||
        throw(DimensionMismatch("x, m, and y must have equal length"))
    n >= 4 || throw(EstimationError("need at least 4 observations for front-door estimation"))
    yv = _to_float_vector(y, "y")

    chosen = if method === :auto
        (length(unique(x)) <= 20 && length(unique(m)) <= 20) ? :discrete : :linear
    else
        method
    end
    chosen in (:discrete, :linear) ||
        throw(ArgumentError("method must be :auto, :discrete, or :linear, got :$method"))

    zc = _z_crit(alpha)
    if chosen === :discrete
        means = _discrete_frontdoor_means(x, m, yv)
        # Identify binary contrast levels (1 vs 0 if present, else max vs min)
        keys_sorted = sort(collect(keys(means)))
        low_key = 0 in keys_sorted ? 0 : (0.0 in keys_sorted ? 0.0 : first(keys_sorted))
        high_key = 1 in keys_sorted ? 1 : (1.0 in keys_sorted ? 1.0 : last(keys_sorted))
        e0 = means[low_key]
        e1 = means[high_key]
        ate = e1 - e0

        se = NaN
        if n_boot >= 2
            boot_ates = Float64[]
            sizehint!(boot_ates, n_boot)
            idx = Vector{Int}(undef, n)
            for _ in 1:n_boot
                @inbounds for i in 1:n
                    idx[i] = rand(rng, 1:n)
                end
                bm = _discrete_frontdoor_means(x[idx], m[idx], yv[idx])
                if haskey(bm, high_key) && haskey(bm, low_key)
                    push!(boot_ates, bm[high_key] - bm[low_key])
                end
            end
            se = length(boot_ates) >= 2 ? std(boot_ates) : NaN
        end
        return FrontdoorResult(
            :discrete, ate, se, ate - zc * se, ate + zc * se, e1, e0, means, n
        )
    end

    # Linear front-door: M = a0 + a1*X + e1; Y = b0 + b1*M + b2*X + e2 => ATE = a1 * b1
    xv = _to_float_vector(x, "x")
    mv = _to_float_vector(m, "m")
    Xm = hcat(ones(Float64, n), xv)
    fit_m = _fit_wls(Xm, mv)
    Xy = hcat(ones(Float64, n), mv, xv)
    fit_y = _fit_wls(Xy, yv)
    a1 = fit_m.beta[2]
    b1 = fit_y.beta[2]
    ate = a1 * b1
    # Delta method using HC1 variance of a1 and b1 (orthogonal scores since X is common)
    Vm = _sandwich_vcov(Xm, fit_m.residuals, fit_m.weights, fit_m.bread, fit_m.leverage; vcov_type = :hc1)
    Vy = _sandwich_vcov(Xy, fit_y.residuals, fit_y.weights, fit_y.bread, fit_y.leverage; vcov_type = :hc1)
    se = sqrt(max(b1^2 * Vm[2, 2] + a1^2 * Vy[2, 2], 0.0))
    # Implied interventional means at x=0 and x=1 using empirical mean of X
    xbar = mean(xv)
    m_x0 = fit_m.beta[1]
    m_x1 = fit_m.beta[1] + a1
    e0 = fit_y.beta[1] + b1 * m_x0 + fit_y.beta[3] * xbar
    e1 = fit_y.beta[1] + b1 * m_x1 + fit_y.beta[3] * xbar
    means = Dict{Any, Float64}(0 => e0, 1 => e1)
    return FrontdoorResult(:linear, ate, se, ate - zc * se, ate + zc * se, e1, e0, means, n)
end

function frontdoor_estimate(joint_table::AbstractDict)::FrontdoorResult
    total = sum(Float64(v) for v in values(joint_table))
    total > 0.0 || throw(EstimationError("joint_table probabilities must sum to a positive number"))
    # Normalize to P(X, M, Y)
    p = Dict{Tuple{Any, Any, Any}, Float64}()
    x_set = Set{Any}()
    m_set = Set{Any}()
    y_set = Set{Any}()
    for (k, v) in pairs(joint_table)
        val = Float64(v) / total
        val >= 0.0 || throw(EstimationError("joint_table contains negative weight $v"))
        xk, mk, yk = k[1], k[2], k[3]
        p[(xk, mk, yk)] = get(p, (xk, mk, yk), 0.0) + val
        push!(x_set, xk)
        push!(m_set, mk)
        push!(y_set, yk)
    end
    px = Dict{Any, Float64}(xv => 0.0 for xv in x_set)
    pxm = Dict{Tuple{Any, Any}, Float64}()
    for ((xv, mv, _), prob) in pairs(p)
        px[xv] += prob
        pxm[(xv, mv)] = get(pxm, (xv, mv), 0.0) + prob
    end
    means = Dict{Any, Float64}()
    for x0 in x_set
        px0 = px[x0]
        px0 == 0.0 && continue
        acc = 0.0
        for mv in m_set
            pm_given_x0 = get(pxm, (x0, mv), 0.0) / px0
            pm_given_x0 == 0.0 && continue
            inner = 0.0
            for xp in x_set
                pxpm = get(pxm, (xp, mv), 0.0)
                pxpm == 0.0 && continue
                ey = 0.0
                for yv in y_set
                    ey += Float64(yv) * get(p, (xp, mv, yv), 0.0) / pxpm
                end
                inner += ey * px[xp]
            end
            acc += pm_given_x0 * inner
        end
        means[x0] = acc
    end
    keys_sorted = sort(collect(keys(means)))
    low_key = 0 in keys_sorted ? 0 : (0.0 in keys_sorted ? 0.0 : first(keys_sorted))
    high_key = 1 in keys_sorted ? 1 : (1.0 in keys_sorted ? 1.0 : last(keys_sorted))
    e0 = means[low_key]
    e1 = means[high_key]
    return FrontdoorResult(:discrete, e1 - e0, 0.0, e1 - e0, e1 - e0, e1, e0, means, 0)
end

# ------------------------------------------------------------------------------
# Sequential Back-Door Criterion (Pearl Ch. 4.4.3), Colliders & M-Bias
# ------------------------------------------------------------------------------

"""
    sequential_backdoor_criterion(g::AbstractCausalGraph, actions, covariates, Y) -> Bool

Check Pearl's Sequential Back-Door Criterion (Pearl 2009, Definition 4.4.3) for a sequential
plan `actions = [X_1, ..., X_K]` with time-indexed covariate sets
`covariates = [Z_1, ..., Z_K]` and outcome `Y`.

Returns `true` if for every stage `k = 1:K`:
1. `Z_k` contains no descendants of `{X_k, ..., X_K}`, and
2. ``(Y \\perp\\!\\!\\!\\perp X_k \\mid X_1, \\dots, X_{k-1}, Z_1, \\dots, Z_k)_{G_{\\underline{X_k}, \\overline{X_{k+1:K}}}}``.
"""
function sequential_backdoor_criterion(
        g::AbstractCausalGraph,
        actions::AbstractVector{Symbol},
        covariates::AbstractVector{<:AbstractVector{Symbol}},
        Y::Symbol
    )::Bool
    K = length(actions)
    length(covariates) == K ||
        throw(DimensionMismatch("covariates length $(length(covariates)) != actions length $K"))
    _check_vertices_present(g, vcat(collect(Symbol, actions), Symbol[Y]))
    for k in 1:K
        _check_vertices_present(g, collect(Symbol, covariates[k]))
    end
    for k in 1:K
        future_x = Symbol[actions[j] for j in k:K]
        desc_future = descendants(g, future_x)
        zk = covariates[k]
        any(z -> z in desc_future, zk) && return false

        gk = mutilate(g, Symbol[actions[k]]; incoming = false, outgoing = true)
        if k < K
            gk = mutilate(gk, Symbol[actions[j] for j in (k + 1):K]; incoming = true, outgoing = false)
        end
        cond = Symbol[]
        for j in 1:(k - 1)
            push!(cond, actions[j])
        end
        for j in 1:k
            append!(cond, covariates[j])
        end
        unique!(cond)
        d_separated(gk, Symbol[Y], Symbol[actions[k]], cond) || return false
    end
    return true
end

"""
    find_colliders(g::AbstractCausalGraph) -> Vector{Tuple{Symbol, Symbol, Symbol}}

Return all collider triples `(u, c, v)` in `g` where both `u` and `v` have arrowheads into
`c` (via directed edges `->` or bidirected arcs `<->`), with `u < v` lexicographically.
"""
function find_colliders(g::AbstractCausalGraph)::Vector{Tuple{Symbol, Symbol, Symbol}}
    out = Tuple{Symbol, Symbol, Symbol}[]
    for c in g.topo_order
        in_neighbors = unique(vcat(g.parents_map[c], _spouses(g, c)))
        sort!(in_neighbors; by = string)
        m = length(in_neighbors)
        for i in 1:m, j in (i + 1):m
            push!(out, (in_neighbors[i], c, in_neighbors[j]))
        end
    end
    return out
end

"""
    MBiasReport

Immutable diagnostic returned by [`check_m_bias`](@ref) flagging pre-treatment colliders
whose inclusion opens a spurious non-causal path between `X` and `Y`.
"""
struct MBiasReport
    has_m_bias::Bool
    m_bias_nodes::Vector{Symbol}
    empty_set_valid::Bool
end

function Base.show(io::IO, r::MBiasReport)
    print(
        io, "MBiasReport(has_m_bias=", r.has_m_bias,
        ", nodes=", r.m_bias_nodes,
        ", empty_set_valid=", r.empty_set_valid, ")"
    )
    return nothing
end

"""
    check_m_bias(g::AbstractCausalGraph, X::Symbol, Y::Symbol) -> MBiasReport

Detect M-bias (collider stratification bias) in `g` for the causal effect of `X` on `Y`:
identifies non-descendant vertices `M` of `X` and `Y` such that conditioning on `M` opens a
back-door path between `X` and `Y` that is blocked without `M`.
"""
function check_m_bias(g::AbstractCausalGraph, X::Symbol, Y::Symbol)::MBiasReport
    _check_vertices_present(g, Symbol[X, Y])
    _, forb, first_edges = _proper_causal_structure(g, Symbol[X], Symbol[Y])
    pbd = _proper_backdoor_graph(g, first_edges)
    empty_valid = d_separated(pbd, Symbol[X], Symbol[Y], Symbol[])
    m_nodes = Symbol[]
    desc_xy = descendants(g, Symbol[X, Y])
    for v in g.topo_order
        (v === X || v === Y || v in forb || v in desc_xy) && continue
        # Check if v is a collider on some path between X and Y that opens when conditioning on v
        in_deg = length(g.parents_map[v]) + length(_spouses(g, v))
        in_deg >= 2 || continue
        if empty_valid && !d_separated(pbd, Symbol[X], Symbol[Y], Symbol[v])
            push!(m_nodes, v)
        end
    end
    return MBiasReport(!isempty(m_nodes), m_nodes, empty_valid)
end

# ------------------------------------------------------------------------------
# Pearl's Three Rules of do-Calculus (Pearl 2009, Theorem 3.4.1)
# ------------------------------------------------------------------------------

"""
    check_do_rule1(g::AbstractCausalGraph, Y, Z, X, W = Symbol[]) -> Bool

Check Rule 1 of Pearl's do-calculus (insertion/deletion of observations):
``P(y \\mid \\mathrm{do}(x), z, w) = P(y \\mid \\mathrm{do}(x), w)`` iff
``(Y \\perp\\!\\!\\!\\perp Z \\mid X, W)_{G_{\\overline{X}}}``.
"""
function check_do_rule1(g::AbstractCausalGraph, Y, Z, X, W = Symbol[])::Bool
    ys = _as_symbol_vec(Y)
    zs = _as_symbol_vec(Z)
    xs = _as_symbol_vec(X)
    ws = _as_symbol_vec(W)
    _check_vertices_present(g, vcat(ys, zs, xs, ws))
    g_over_x = mutilate(g, xs; incoming = true, outgoing = false)
    return d_separated(g_over_x, ys, zs, unique(vcat(xs, ws)))
end

"""
    check_do_rule2(g::AbstractCausalGraph, Y, Z, X, W = Symbol[]) -> Bool

Check Rule 2 of Pearl's do-calculus (action/observation exchange):
``P(y \\mid \\mathrm{do}(x), \\mathrm{do}(z), w) = P(y \\mid \\mathrm{do}(x), z, w)`` iff
``(Y \\perp\\!\\!\\!\\perp Z \\mid X, W)_{G_{\\overline{X}, \\underline{Z}}}``.
"""
function check_do_rule2(g::AbstractCausalGraph, Y, Z, X, W = Symbol[])::Bool
    ys = _as_symbol_vec(Y)
    zs = _as_symbol_vec(Z)
    xs = _as_symbol_vec(X)
    ws = _as_symbol_vec(W)
    _check_vertices_present(g, vcat(ys, zs, xs, ws))
    g_mod = mutilate(g, xs; incoming = true, outgoing = false)
    g_mod = mutilate(g_mod, zs; incoming = false, outgoing = true)
    return d_separated(g_mod, ys, zs, unique(vcat(xs, ws)))
end

"""
    check_do_rule3(g::AbstractCausalGraph, Y, Z, X, W = Symbol[]) -> Bool

Check Rule 3 of Pearl's do-calculus (insertion/deletion of actions):
``P(y \\mid \\mathrm{do}(x), \\mathrm{do}(z), w) = P(y \\mid \\mathrm{do}(x), w)`` iff
``(Y \\perp\\!\\!\\!\\perp Z \\mid X, W)_{G_{\\overline{X}, \\overline{Z(W)}}}``, where
``Z(W) = Z \\setminus \\operatorname{An}_{G_{\\overline{X}}}(W)``.
"""
function check_do_rule3(g::AbstractCausalGraph, Y, Z, X, W = Symbol[])::Bool
    ys = _as_symbol_vec(Y)
    zs = _as_symbol_vec(Z)
    xs = _as_symbol_vec(X)
    ws = _as_symbol_vec(W)
    _check_vertices_present(g, vcat(ys, zs, xs, ws))
    g_over_x = mutilate(g, xs; incoming = true, outgoing = false)
    anc_w = isempty(ws) ? Set{Symbol}() : ancestors(g_over_x, ws)
    z_of_w = Symbol[z for z in zs if !(z in anc_w)]
    g_mod = mutilate(g_over_x, z_of_w; incoming = true, outgoing = false)
    return d_separated(g_mod, ys, zs, unique(vcat(xs, ws)))
end

# ------------------------------------------------------------------------------
# Shpitser & Pearl (2006) Complete ID Algorithm + Symbolic/Numeric Evaluator
# ------------------------------------------------------------------------------

"""
    CausalExpr

Abstract supertype for symbolic identifying functionals returned by
[`identify_causal_effect`](@ref) and numerically evaluable via
[`evaluate_identified_effect`](@ref).
"""
abstract type CausalExpr end

struct _BaseDistExpr <: CausalExpr
    vars::Vector{Symbol}
end

struct _MarginalExpr <: CausalExpr
    sum_vars::Vector{Symbol}
    inner::CausalExpr
end

struct _CondFactorExpr <: CausalExpr
    target::Symbol
    given::Vector{Symbol}
    dist::CausalExpr
    dist_vars::Vector{Symbol}
end

struct _ProductExpr <: CausalExpr
    factors::Vector{CausalExpr}
end

function _format_expr(e::_BaseDistExpr)::String
    return string("P(", join(e.vars, ", "), ")")
end

function _format_expr(e::_MarginalExpr)::String
    inner_str = _format_expr(e.inner)::String
    isempty(e.sum_vars) && return inner_str
    return string("∑_{", join(e.sum_vars, ", "), "} [", inner_str, "]")
end

function _format_expr(e::_CondFactorExpr)::String
    if e.dist isa _BaseDistExpr
        if isempty(e.given)
            return string("P(", e.target, ")")
        end
        return string("P(", e.target, " | ", join(e.given, ", "), ")")
    end
    dstr = _format_expr(e.dist)::String
    if isempty(e.given)
        return string("Q(", e.target, ") [from ", dstr, "]")
    end
    return string("Q(", e.target, " | ", join(e.given, ", "), ") [from ", dstr, "]")
end

function _format_expr(e::_ProductExpr)::String
    isempty(e.factors) && return "1"
    length(e.factors) == 1 && return _format_expr(e.factors[1])::String
    parts = String[_format_expr(f)::String for f in e.factors]
    return join(parts, " * ")
end

Base.show(io::IO, e::CausalExpr) = print(io, _format_expr(e))

"""
    HedgeWitness

Explicit Shpitser & Pearl (2006) hedge witness `(F, F_prime, root)` proving that
``P(Y \\mid \\mathrm{do}(X))`` is not identifiable from observational data ``P(V)`` in the
supplied [`ADMG`](@ref).
"""
struct HedgeWitness
    F::Vector{Symbol}
    F_prime::Vector{Symbol}
    root::Vector{Symbol}
    reason::String
end

function Base.show(io::IO, h::HedgeWitness)
    print(io, "HedgeWitness(F=", h.F, ", F'=", h.F_prime, ", root=", h.root, ")")
    return nothing
end

"""
    IdentificationResult

Immutable result returned by [`identify_causal_effect`](@ref):
- `identifiable::Bool`: `true` iff ``P(Y \\mid \\mathrm{do}(X))`` is identifiable.
- `treatment::Vector{Symbol}`, `outcome::Vector{Symbol}`.
- `expression::Union{Nothing, CausalExpr}`: evaluable identifying functional when identifiable.
- `formula::String`: human-readable formula string (or `"non-identifiable"`).
- `hedge::Union{Nothing, HedgeWitness}`: explicit Shpitser–Pearl hedge witness when not identifiable.
- `auxiliary_interventions::Vector{Symbol}`: extra variables fixed during Line 3 reduction.
"""
struct IdentificationResult
    identifiable::Bool
    treatment::Vector{Symbol}
    outcome::Vector{Symbol}
    expression::Union{Nothing, CausalExpr}
    formula::String
    hedge::Union{Nothing, HedgeWitness}
    auxiliary_interventions::Vector{Symbol}
end

function Base.show(io::IO, r::IdentificationResult)
    if r.identifiable
        print(
            io, "IdentificationResult(identifiable=true, P(",
            join(r.outcome, ","), " | do(", join(r.treatment, ","), ")) = ",
            r.formula, ")"
        )
    else
        print(
            io, "IdentificationResult(identifiable=false, P(",
            join(r.outcome, ","), " | do(", join(r.treatment, ","), ")), ",
            r.hedge, ")"
        )
    end
    return nothing
end

struct _HedgeFail <: Exception
    witness::HedgeWitness
end

function _id_recurse(
        y::Vector{Symbol},
        x::Vector{Symbol},
        P_expr::CausalExpr,
        P_vars::Vector{Symbol},
        g::ADMG,
        aux_fixed::Vector{Symbol}
    )::CausalExpr
    V = g.topo_order
    vset = Set{Symbol}(V)
    yset = Set{Symbol}(y)
    xset = Set{Symbol}(x)

    # Line 1: X == empty => sum_{V \ Y} P(V)
    if isempty(xset)
        sum_vars = Symbol[v for v in V if !(v in yset)]
        return isempty(sum_vars) ? P_expr : _MarginalExpr(sum_vars, P_expr)
    end

    # Line 2: V != An_G(Y) => restrict to An_G(Y)
    anc_y = ancestors(g, y)
    if length(anc_y) < length(V)
        drop_vars = Symbol[v for v in V if !(v in anc_y)]
        new_P = isempty(drop_vars) ? P_expr : _MarginalExpr(drop_vars, P_expr)
        new_V = Symbol[v for v in V if v in anc_y]
        new_x = Symbol[v for v in new_V if v in xset]
        sub_g = induced_subgraph(g, new_V)
        return _id_recurse(y, new_x, new_P, new_V, sub_g, aux_fixed)
    end

    # Line 3: W = (V \ X) \ An_{G_{\overline{X}}}(Y)
    g_over_x = mutilate(g, x; incoming = true, outgoing = false)
    anc_y_over_x = ancestors(g_over_x, y)
    W = Symbol[v for v in V if !(v in xset) && !(v in anc_y_over_x)]
    if !isempty(W)
        for w in W
            w in aux_fixed || push!(aux_fixed, w)
        end
        new_x = Symbol[v for v in V if (v in xset) || (v in W)]
        return _id_recurse(y, new_x, P_expr, P_vars, g, aux_fixed)
    end

    # Line 4: C-components of G[V \ X]
    v_minus_x = Symbol[v for v in V if !(v in xset)]
    g_sub = induced_subgraph(g, v_minus_x)
    s_comps = c_components(g_sub)
    if length(s_comps) > 1
        factors = CausalExpr[]
        for s_i in s_comps
            s_i_set = Set{Symbol}(s_i)
            x_i = Symbol[v for v in V if !(v in s_i_set)]
            push!(factors, _id_recurse(s_i, x_i, P_expr, P_vars, g, aux_fixed))
        end
        prod_expr = _ProductExpr(factors)
        sum_vars = Symbol[v for v in V if !(v in yset) && !(v in xset)]
        return isempty(sum_vars) ? prod_expr : _MarginalExpr(sum_vars, prod_expr)
    end

    # Single c-component S = V \ X
    S = s_comps[1]
    s_set = Set{Symbol}(S)
    g_comps = c_components(g)

    # Line 5: C(G) == {V} => hedge! Non-identifiable!
    if length(g_comps) == 1
        # Minimal root R = sinks of G[S] (which are subset of Y by Line 2 & 3)
        roots = Symbol[v for v in S if all(c -> !(c in s_set), g.children_map[v])]
        isempty(roots) && (roots = copy(y))
        throw(
            _HedgeFail(
                HedgeWitness(
                    copy(V),
                    copy(S),
                    roots,
                    "C-component F = $V contains proper C-forest F' = $S rooted in $roots with X ∩ F ≠ ∅",
                )
            )
        )
    end

    # Find S' in C(G) containing S
    S_prime = Symbol[]
    for comp in g_comps
        if issubset(s_set, Set{Symbol}(comp))
            S_prime = comp
            break
        end
    end

    # Line 6: S in C(G) (S == S')
    if length(S_prime) == length(S)
        factors = CausalExpr[]
        for (idx, v) in enumerate(V)
            if v in s_set
                pred = Symbol[V[j] for j in 1:(idx - 1)]
                push!(factors, _CondFactorExpr(v, pred, P_expr, copy(V)))
            end
        end
        prod_expr = length(factors) == 1 ? factors[1] : _ProductExpr(factors)
        sum_vars = Symbol[v for v in S if !(v in yset)]
        return isempty(sum_vars) ? prod_expr : _MarginalExpr(sum_vars, prod_expr)
    end

    # Line 7: S ⊂ S' ⊂ V
    sp_set = Set{Symbol}(S_prime)
    factors = CausalExpr[]
    for (idx, v) in enumerate(V)
        if v in sp_set
            pred = Symbol[V[j] for j in 1:(idx - 1)]
            push!(factors, _CondFactorExpr(v, pred, P_expr, copy(V)))
        end
    end
    new_P = length(factors) == 1 ? factors[1] : _ProductExpr(factors)
    new_x = Symbol[v for v in S_prime if v in xset]
    sub_g = induced_subgraph(g, S_prime)
    return _id_recurse(y, new_x, new_P, copy(S_prime), sub_g, aux_fixed)
end

"""
    identify_causal_effect(g::AbstractCausalGraph, X, Y) -> IdentificationResult

Execute the sound-and-complete Shpitser & Pearl (2006) `ID` algorithm to determine whether
the interventional distribution ``P(Y \\mid \\mathrm{do}(X))`` is nonparametrically
identifiable from observational data ``P(V)`` in `g`.

Returns an [`IdentificationResult`](@ref) containing either an evaluable symbolic
[`CausalExpr`](@ref) functional or an explicit [`HedgeWitness`](@ref) certifying
non-identifiability (e.g., for the bow-arc graph ``X \\to Y, X \\leftrightarrow Y``).
"""
function identify_causal_effect(g::AbstractCausalGraph, X, Y)::IdentificationResult
    admg = ADMG(g)
    xs = _as_symbol_vec(X)
    ys = _as_symbol_vec(Y)
    _check_vertices_present(admg, xs)
    _check_vertices_present(admg, ys)
    isempty(intersect(Set{Symbol}(xs), Set{Symbol}(ys))) ||
        throw(IdentificationError("treatment X and outcome Y must be disjoint"))
    base = _BaseDistExpr(copy(admg.topo_order))
    aux = Symbol[]
    try
        expr = _id_recurse(ys, xs, base, copy(admg.topo_order), admg, aux)
        return IdentificationResult(true, xs, ys, expr, _format_expr(expr), nothing, aux)
    catch err
        if err isa _HedgeFail
            return IdentificationResult(
                false, xs, ys, nothing, "non-identifiable", err.witness, aux
            )
        end
        rethrow(err)
    end
end

# Numerical evaluation of a CausalExpr on a discrete joint probability distribution.
struct _DiscreteDist
    vars::Vector{Symbol}
    domains::Dict{Symbol, Vector{Any}}
    probs::Dict{Tuple, Float64}
end

function _eval_causal_expr(
        e::_BaseDistExpr,
        base::_DiscreteDist,
        assignment::Dict{Symbol, Any}
    )::Float64
    key = Tuple(assignment[v] for v in base.vars)
    return get(base.probs, key, 0.0)
end

function _eval_causal_expr(
        e::_ProductExpr,
        base::_DiscreteDist,
        assignment::Dict{Symbol, Any}
    )::Float64
    prod_val = 1.0
    for f in e.factors
        v = _eval_causal_expr(f, base, assignment)
        v == 0.0 && return 0.0
        prod_val *= v
    end
    return prod_val
end

function _sum_over_vars(
        e::CausalExpr,
        base::_DiscreteDist,
        sum_vars::Vector{Symbol},
        idx::Int,
        assignment::Dict{Symbol, Any}
    )::Float64
    if idx > length(sum_vars)
        return _eval_causal_expr(e, base, assignment)
    end
    v = sum_vars[idx]
    total = 0.0
    for val in base.domains[v]
        assignment[v] = val
        total += _sum_over_vars(e, base, sum_vars, idx + 1, assignment)
    end
    delete!(assignment, v)
    return total
end

function _eval_causal_expr(
        e::_MarginalExpr,
        base::_DiscreteDist,
        assignment::Dict{Symbol, Any}
    )::Float64
    return _sum_over_vars(e.inner, base, e.sum_vars, 1, copy(assignment))
end

function _eval_causal_expr(
        e::_CondFactorExpr,
        base::_DiscreteDist,
        assignment::Dict{Symbol, Any}
    )::Float64
    # Evaluate P_dist(target | given) = sum_{rest} dist(target, given, rest) / sum_{target, rest} dist(...)
    fixed_set = Set{Symbol}(e.given)
    push!(fixed_set, e.target)
    rest_num = Symbol[v for v in e.dist_vars if !(v in fixed_set)]
    num = _sum_over_vars(e.dist, base, rest_num, 1, copy(assignment))
    num == 0.0 && return 0.0
    rest_den = vcat(Symbol[e.target], rest_num)
    a_den = copy(assignment)
    delete!(a_den, e.target)
    den = _sum_over_vars(e.dist, base, rest_den, 1, a_den)
    den <= 0.0 && return 0.0
    return num / den
end

"""
    evaluate_identified_effect(res::IdentificationResult, vars::AbstractVector{Symbol},
                               joint_probs::AbstractDict, intervention::AbstractDict{Symbol, <:Any}) -> Dict{Tuple, Float64}

Numerically evaluate an identifiable [`IdentificationResult`](@ref) functional on a discrete
joint probability distribution `joint_probs` (mapping value tuples matching `vars` to
nonnegative probabilities) under `intervention` (mapping each treatment symbol in `X` to its
intervened value). Returns a dictionary mapping outcome tuples (in `res.outcome` order) to
``P(Y = y \\mid \\mathrm{do}(X = x))``.
"""
function evaluate_identified_effect(
        res::IdentificationResult,
        vars::AbstractVector{Symbol},
        joint_probs::AbstractDict,
        intervention::AbstractDict{Symbol}
    )::Dict{Tuple, Float64}
    res.identifiable ||
        throw(IdentificationError("cannot evaluate non-identifiable effect: $(res.hedge)"))
    expr = res.expression
    expr === nothing && throw(IdentificationError("missing expression in IdentificationResult"))

    vlist = collect(Symbol, vars)
    total = sum(Float64(v) for v in values(joint_probs))
    total > 0.0 || throw(IdentificationError("joint_probs must have positive total mass"))
    domains = Dict{Symbol, Vector{Any}}(v => Any[] for v in vlist)
    seen = Dict{Symbol, Set{Any}}(v => Set{Any}() for v in vlist)
    probs = Dict{Tuple, Float64}()
    for (k, w) in pairs(joint_probs)
        length(k) == length(vlist) ||
            throw(DimensionMismatch("tuple key length $(length(k)) != length(vars) $(length(vlist))"))
        wf = Float64(w) / total
        wf >= 0.0 || throw(IdentificationError("joint_probs contains negative entry $w"))
        kt = Tuple(k)
        probs[kt] = get(probs, kt, 0.0) + wf
        for (j, v) in enumerate(vlist)
            val = kt[j]
            if !(val in seen[v])
                push!(seen[v], val)
                push!(domains[v], val)
            end
        end
    end
    base = _DiscreteDist(vlist, domains, probs)

    base_assign = Dict{Symbol, Any}()
    for x in res.treatment
        haskey(intervention, x) ||
            throw(IdentificationError("intervention is missing treatment :$x"))
        base_assign[x] = intervention[x]
    end
    # For any auxiliary variables added by Line 3 (value-invariant by Rule 3), fix to a
    # positive-probability support value from the domain.
    for w in res.auxiliary_interventions
        if !haskey(base_assign, w)
            base_assign[w] = first(domains[w])
        end
    end

    # Enumerate all outcome value tuples
    out = Dict{Tuple, Float64}()
    y_doms = Vector{Any}[domains[y] for y in res.outcome]
    for ytuple in Iterators.product(y_doms...)
        assign = copy(base_assign)
        for (j, y) in enumerate(res.outcome)
            assign[y] = ytuple[j]
        end
        out[Tuple(ytuple)] = _eval_causal_expr(expr, base, assign)
    end
    return out
end

# ------------------------------------------------------------------------------
# Causal Transportability across Ecosystems (Bareinboim & Pearl 2013/2014)
# ------------------------------------------------------------------------------

"""
    SelectionDiagram(graph::AbstractCausalGraph, selection_nodes::AbstractVector{Symbol})

Bareinboim & Pearl (2013) selection diagram augmenting a causal graph with selection/domain
shift indicator nodes `S` (`selection_nodes`), where an edge ``S \\to V`` indicates that the
structural mechanism or distribution of ``V`` may differ between source and target ecosystems.
"""
struct SelectionDiagram
    graph::ADMG
    selection_nodes::Vector{Symbol}

    function SelectionDiagram(
            g::AbstractCausalGraph,
            selection_nodes::AbstractVector{Symbol}
        )
        admg = ADMG(g)
        sn = collect(Symbol, selection_nodes)
        allunique(sn) || throw(CausalGraphError("selection_nodes must be unique"))
        _check_vertices_present(admg, sn)
        for s in sn
            isempty(admg.parents_map[s]) ||
                throw(CausalGraphError("selection node :$s must have no incoming directed edges"))
            isempty(admg.spouses_map[s]) ||
                throw(CausalGraphError("selection node :$s must have no incident bidirected arcs"))
        end
        return new(admg, sn)
    end
end

function Base.show(io::IO, sd::SelectionDiagram)
    print(
        io, "SelectionDiagram(", length(sd.graph.vertices), " vertices, selection_nodes=",
        sd.selection_nodes, ")"
    )
    return nothing
end

"""
    TransportabilityResult

Immutable result of [`check_transportability`](@ref) classifying whether the causal effect
``P^*(Y \\mid \\mathrm{do}(X))`` is `:direct`, `:reweighted` (via target covariate
distribution ``P^*(Z)``), or `:not_transportable` across domains.
"""
struct TransportabilityResult
    transportable::Bool
    mode::Symbol
    reweight_set::Vector{Symbol}
    blocking_selection_nodes::Vector{Symbol}
    formula::String
end

function Base.show(io::IO, r::TransportabilityResult)
    print(
        io, "TransportabilityResult(transportable=", r.transportable,
        ", mode=:", r.mode, ", reweight_set=", r.reweight_set, ")"
    )
    return nothing
end

"""
    check_transportability(sd::SelectionDiagram, X, Y; target_covariates = nothing) -> TransportabilityResult

Check Bareinboim & Pearl (2013) transportability of ``P^*(Y \\mid \\mathrm{do}(X))`` from a
source experimental ecosystem to a target ecosystem represented by [`SelectionDiagram`](@ref)
`sd`:
1. **Direct transportability** (`:direct`): ``(Y \\perp\\!\\!\\!\\perp S \\mid X)_{G_{\\overline{X}}}``,
   yielding ``P^*(y \\mid \\mathrm{do}(x)) = P(y \\mid \\mathrm{do}(x))``.
2. **Covariate reweighting transportability** (`:reweighted`): finds a minimal pre-treatment
   covariate set `Z` (restricted to `target_covariates` if supplied, non-descendants of `X`)
   such that ``(Y \\perp\\!\\!\\!\\perp S \\mid X, Z)_{G_{\\overline{X}}}``, yielding
   ``P^*(y \\mid \\mathrm{do}(x)) = \\sum_z P(y \\mid \\mathrm{do}(x), z) P^*(z)``.
3. Otherwise returns `:not_transportable` with the selection nodes that remain d-connected
   to `Y` in ``G_{\\overline{X}}``.
"""
function check_transportability(
        sd::SelectionDiagram,
        X,
        Y;
        target_covariates::Union{Nothing, AbstractVector{Symbol}} = nothing
    )::TransportabilityResult
    xs = _as_symbol_vec(X)
    ys = _as_symbol_vec(Y)
    _check_vertices_present(sd.graph, vcat(xs, ys))
    sn = sd.selection_nodes
    xset = Set{Symbol}(xs)
    yset = Set{Symbol}(ys)
    sset = Set{Symbol}(sn)
    isempty(intersect(xset, sset)) && isempty(intersect(yset, sset)) ||
        throw(CausalGraphError("selection nodes must be disjoint from X and Y"))

    g_over_x = mutilate(sd.graph, xs; incoming = true, outgoing = false)

    # 1. Direct transportability: Y ⟂ S | X in G_{\overline{X}}
    if isempty(sn) || d_separated(g_over_x, ys, sn, xs)
        f = "P*($(join(ys, ",")) | do($(join(xs, ",")))) = P($(join(ys, ",")) | do($(join(xs, ","))))"
        return TransportabilityResult(true, :direct, Symbol[], Symbol[], f)
    end

    # 2. Search for minimal non-descendant Z separating Y from S given X in G_{\overline{X}}
    desc_x = descendants(sd.graph, xs)
    allow_set = target_covariates === nothing ? Set{Symbol}(sd.graph.vertices) :
        Set{Symbol}(target_covariates)
    cands = Symbol[
        v for v in sd.graph.topo_order if !(v in xset) && !(v in yset) && !(v in sset) &&
            !(v in desc_x) && (v in allow_set)
    ]
    for k in 1:length(cands)
        for sub in _combinations(cands, k)
            if d_separated(g_over_x, ys, sn, vcat(xs, sub))
                zstr = join(sub, ", ")
                f = "P*($(join(ys, ",")) | do($(join(xs, ",")))) = ∑_{$zstr} P($(join(ys, ",")) | do($(join(xs, ","))), $zstr) P*($zstr)"
                return TransportabilityResult(true, :reweighted, sub, Symbol[], f)
            end
        end
    end

    # Identify blocking selection nodes
    blocking = Symbol[s for s in sn if !d_separated(g_over_x, ys, Symbol[s], xs)]
    return TransportabilityResult(false, :not_transportable, Symbol[], blocking, "not transportable")
end
