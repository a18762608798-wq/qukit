export TopologyQubit, TopologySnapshot, TopologyFilter,
       parse_topology, to_internal, to_physical,
       is_dead_qubit, usable_qubits, usable_edges, filter_topology,
       priority_seed, chain_is_valid, ring_is_valid,
       expand_chains, slide_chains, multi_seeds, sample_chains,
       find_rings, build_chains,
       BenchmarkCircuitSet,
       stabilizer_labels, stabilizer_paulis,
       build_stabilizer_circuits, build_circuits,
       build_ghz_circuit, build_ghz_circuits,
       expectation_from_counts, recover_group, readout_fidelity,
       StabilizerScore, GHZScore,
       score_stabilizer, score_chain, score_ghz,
       ChainBenchmarkResult, rank_chains

# ---------------------------------------------------------------------------
# Internal dict helpers (accept String or Symbol keys, nothing/missing -> 0)
# ---------------------------------------------------------------------------

function _dict_get(d::AbstractDict, key::AbstractString, default=nothing)
    haskey(d, key) && return d[key]
    sym = Symbol(key)
    haskey(d, sym) && return d[sym]
    return default
end

function _to_float(x, default::Float64=0.0)::Float64
    (x === nothing || x === missing) && return default
    x isa Bool && throw(ArgumentError("expected numeric value, got Bool"))
    v = Float64(x)
    return isfinite(v) ? v : default
end

function _parse_label_index(label::AbstractString)::Int
    m = match(r"(\d+)$", label)
    m === nothing && throw(ArgumentError("cannot infer physical qubit index from label $(repr(label))"))
    return parse(Int, m.captures[1])
end

function _parse_coord(raw)::Tuple{Float64,Float64}
    raw === nothing && return (0.0, 0.0)
    length(raw) >= 2 || return (0.0, 0.0)
    return (_to_float(raw[1]), _to_float(raw[2]))
end

# ---------------------------------------------------------------------------
# Topology snapshot & 1-based <-> physical index conversions
# ---------------------------------------------------------------------------

"""
    TopologyQubit

Single qubit calibration entry stored inside [`TopologySnapshot`](@ref).

`index` is the internal 1-based Julia index (`1:nqubits`). `physical` is the
hardware qubit ID from the raw snapshot (typically 0-based, possibly sparse).
"""
struct TopologyQubit
    index::Int
    physical::Int
    label::String
    t1::Float64
    t2::Float64
    fidelity::Float64
    readout_fidelity::Float64
    coordinate::Tuple{Float64,Float64}
end

"""
    TopologySnapshot

Normalized chip topology snapshot using 1-based internal qubit indices (`1:length(qubits)`).

Physical hardware IDs are preserved in `index_to_physical` and mapped back to
1-based indices via `physical_to_index`. Use [`to_internal`](@ref) and
[`to_physical`](@ref) for explicit conversions.
"""
struct TopologySnapshot
    qubits::Vector{TopologyQubit}
    physical_to_index::Dict{Int,Int}
    index_to_physical::Vector{Int}
    edges::Dict{Tuple{Int,Int},Float64}
    priority_chains::Vector{Vector{Int}}
    calibration_time::Union{String,Nothing}
end

"""
    TopologyFilter(; min_edge_fidelity=0.0, min_qubit_fidelity=0.0,
                     min_t1=0.0, min_t2=0.0, min_readout_fidelity=0.0)

Threshold filter for usable qubits and couplers. Dead qubits (where `T1`, `T2`,
and gate `fidelity` are all zero) are always excluded regardless of thresholds.
Edges must always have strictly positive fidelity (`> 0.0`) and satisfy
`fidelity >= min_edge_fidelity`.
"""
struct TopologyFilter
    min_edge_fidelity::Float64
    min_qubit_fidelity::Float64
    min_t1::Float64
    min_t2::Float64
    min_readout_fidelity::Float64

    function TopologyFilter(;
        min_edge_fidelity::Real=0.0,
        min_qubit_fidelity::Real=0.0,
        min_t1::Real=0.0,
        min_t2::Real=0.0,
        min_readout_fidelity::Real=0.0,
    )
        ef = Float64(min_edge_fidelity)
        qf = Float64(min_qubit_fidelity)
        t1 = Float64(min_t1)
        t2 = Float64(min_t2)
        rf = Float64(min_readout_fidelity)
        (isfinite(ef) && 0.0 <= ef <= 1.0) || throw(ArgumentError("min_edge_fidelity must be in [0, 1]"))
        (isfinite(qf) && 0.0 <= qf <= 1.0) || throw(ArgumentError("min_qubit_fidelity must be in [0, 1]"))
        (isfinite(t1) && t1 >= 0.0) || throw(ArgumentError("min_t1 must be finite and non-negative"))
        (isfinite(t2) && t2 >= 0.0) || throw(ArgumentError("min_t2 must be finite and non-negative"))
        (isfinite(rf) && 0.0 <= rf <= 1.0) || throw(ArgumentError("min_readout_fidelity must be in [0, 1]"))
        return new(ef, qf, t1, t2, rf)
    end
end

function _resolve_filter(
    filter::Union{TopologyFilter,Nothing}=nothing;
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::TopologyFilter
    if filter !== nothing
        return filter
    end
    return TopologyFilter(;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
end

"""
    parse_topology(info::AbstractDict) -> TopologySnapshot

Parse a hardware topology snapshot containing `qubits_info` and `couplers_info`
(and optional `priority_qubits`, `calibration_time`) into a [`TopologySnapshot`](@ref)
with deterministic 1-based internal indexing sorted by physical qubit ID.

If a coupler pair appears multiple times with positive fidelity, the maximum
fidelity is retained so parsing is independent of dictionary iteration order.
"""
function parse_topology(info::AbstractDict)::TopologySnapshot
    raw_qubits = _dict_get(info, "qubits_info")
    raw_qubits isa AbstractDict || throw(ArgumentError("snapshot must contain a dict 'qubits_info'"))
    raw_couplers = _dict_get(info, "couplers_info", Dict{String,Any}())
    raw_couplers isa AbstractDict || throw(ArgumentError("'couplers_info' must be a dict"))

    parsed_q = Tuple{Int,String,Float64,Float64,Float64,Float64,Tuple{Float64,Float64}}[]
    seen_phys = Set{Int}()
    for (k, qv) in raw_qubits
        qv isa AbstractDict || continue
        label = String(_dict_get(qv, "label", string(k)))
        idx_raw = _dict_get(qv, "index")
        phys = idx_raw === nothing ? _parse_label_index(label) : Int(idx_raw)
        phys in seen_phys && throw(ArgumentError("duplicate physical qubit index $phys in qubits_info"))
        push!(seen_phys, phys)
        t1 = _to_float(_dict_get(qv, "T1", 0.0))
        t2 = _to_float(_dict_get(qv, "T2", 0.0))
        fid = _to_float(_dict_get(qv, "fidelity", 0.0))
        rf_raw = _dict_get(qv, "readout_fidelity")
        ro_fid = if rf_raw !== nothing
            _to_float(rf_raw)
        else
            g = _dict_get(qv, "readout g_fidelity")
            e = _dict_get(qv, "readout e_fidelity")
            if g === nothing && e === nothing
                0.0
            else
                (_to_float(g) + _to_float(e)) / 2.0
            end
        end
        coord = _parse_coord(_dict_get(qv, "coordinate"))
        push!(parsed_q, (phys, label, t1, t2, fid, ro_fid, coord))
    end
    sort!(parsed_q; by=first)

    n = length(parsed_q)
    qubits = Vector{TopologyQubit}(undef, n)
    p2i = Dict{Int,Int}()
    i2p = Vector{Int}(undef, n)
    for (i, (phys, label, t1, t2, fid, ro_fid, coord)) in enumerate(parsed_q)
        qubits[i] = TopologyQubit(i, phys, label, t1, t2, fid, ro_fid, coord)
        p2i[phys] = i
        i2p[i] = phys
    end

    edges = Dict{Tuple{Int,Int},Float64}()
    for cv in values(raw_couplers)
        cv isa AbstractDict || continue
        qpair = _dict_get(cv, "qubits_index")
        (qpair !== nothing && length(qpair) == 2) || continue
        pa, pb = Int(qpair[1]), Int(qpair[2])
        pa == pb && continue
        (haskey(p2i, pa) && haskey(p2i, pb)) || continue
        f = _to_float(_dict_get(cv, "fidelity", 0.0))
        if f > 0.0
            ua, ub = p2i[pa], p2i[pb]
            e = ua < ub ? (ua, ub) : (ub, ua)
            edges[e] = max(get(edges, e, 0.0), f)
        end
    end

    priority_chains = Vector{Int}[]
    raw_prio = _dict_get(info, "priority_qubits", Any[])
    if raw_prio !== nothing
        for cand in raw_prio
            if all(q -> haskey(p2i, Int(q)), cand)
                push!(priority_chains, Int[p2i[Int(q)] for q in cand])
            end
        end
    end

    ct_raw = _dict_get(info, "calibration_time")
    calib_time = ct_raw === nothing ? nothing : string(ct_raw)
    return TopologySnapshot(qubits, p2i, i2p, edges, priority_chains, calib_time)
end

"""
    to_internal(topo::TopologySnapshot, physical::Integer) -> Int
    to_internal(topo::TopologySnapshot, physical_chain::AbstractVector{<:Integer}) -> Vector{Int}

Convert physical hardware qubit ID(s) to 1-based internal index/indices.
"""
function to_internal(topo::TopologySnapshot, physical::Integer)::Int
    p = Int(physical)
    idx = get(topo.physical_to_index, p, 0)
    idx == 0 && throw(KeyError(p))
    return idx
end
to_internal(topo::TopologySnapshot, chain::AbstractVector{<:Integer})::Vector{Int} =
    Int[to_internal(topo, p) for p in chain]

"""
    to_physical(topo::TopologySnapshot, idx::Integer) -> Int
    to_physical(topo::TopologySnapshot, chain::AbstractVector{<:Integer}) -> Vector{Int}

Convert 1-based internal qubit index/indices back to physical hardware qubit ID(s).
"""
function to_physical(topo::TopologySnapshot, idx::Integer)::Int
    i = Int(idx)
    1 <= i <= length(topo.index_to_physical) || throw(BoundsError(topo.index_to_physical, i))
    return topo.index_to_physical[i]
end
to_physical(topo::TopologySnapshot, chain::AbstractVector{<:Integer})::Vector{Int} =
    Int[to_physical(topo, i) for i in chain]

# ---------------------------------------------------------------------------
# Dead-qubit detection & threshold filtering
# ---------------------------------------------------------------------------

"""
    is_dead_qubit(q::TopologyQubit) -> Bool
    is_dead_qubit(qinfo::AbstractDict) -> Bool
    is_dead_qubit(topo::TopologySnapshot, idx::Integer) -> Bool

Return `true` when `T1`, `T2`, and gate `fidelity` are all zero (or missing).
"""
is_dead_qubit(q::TopologyQubit)::Bool =
    iszero(q.t1) && iszero(q.t2) && iszero(q.fidelity)

function is_dead_qubit(topo::TopologySnapshot, idx::Integer)::Bool
    i = Int(idx)
    1 <= i <= length(topo.qubits) || throw(BoundsError(topo.qubits, i))
    return is_dead_qubit(topo.qubits[i])
end

function _is_usable_qubit(q::TopologyQubit, flt::TopologyFilter)::Bool
    is_dead_qubit(q) && return false
    return q.fidelity >= flt.min_qubit_fidelity &&
           q.t1 >= flt.min_t1 &&
           q.t2 >= flt.min_t2 &&
           q.readout_fidelity >= flt.min_readout_fidelity
end

"""
    usable_qubits(topo::TopologySnapshot; filter=nothing, min_edge_fidelity=0.0,
                  min_qubit_fidelity=0.0, min_t1=0.0, min_t2=0.0,
                  min_readout_fidelity=0.0) -> Vector{Int}

Return sorted 1-based internal indices of non-dead qubits passing all thresholds.
"""
function usable_qubits(
    topo::TopologySnapshot;
    filter::Union{TopologyFilter,Nothing}=nothing,
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::Vector{Int}
    flt = _resolve_filter(
        filter;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
    return Int[q.index for q in topo.qubits if _is_usable_qubit(q, flt)]
end

"""
    usable_edges(topo::TopologySnapshot; filter=nothing, min_edge_fidelity=0.0,
                 min_qubit_fidelity=0.0, min_t1=0.0, min_t2=0.0,
                 min_readout_fidelity=0.0) -> Dict{Tuple{Int,Int},Float64}

Return usable undirected edges `(u, v) => fidelity` with `u < v` in 1-based
internal indices, excluding dead qubits, qubits failing thresholds, and edges
with fidelity `<= 0` or `< min_edge_fidelity`.
"""
function usable_edges(
    topo::TopologySnapshot;
    filter::Union{TopologyFilter,Nothing}=nothing,
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::Dict{Tuple{Int,Int},Float64}
    flt = _resolve_filter(
        filter;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
    out = Dict{Tuple{Int,Int},Float64}()
    for ((u, v), f) in topo.edges
        if f > 0.0 && f >= flt.min_edge_fidelity &&
           _is_usable_qubit(topo.qubits[u], flt) &&
           _is_usable_qubit(topo.qubits[v], flt)
            out[(u, v)] = f
        end
    end
    return out
end

"""
    filter_topology(topo::TopologySnapshot; filter=nothing, kwargs...) -> TopologySnapshot

Return a copy of `topo` retaining only usable edges and priority chains valid
under the specified [`TopologyFilter`](@ref). Qubit 1-based indices and physical
ID mappings are preserved unchanged.
"""
function filter_topology(
    topo::TopologySnapshot;
    filter::Union{TopologyFilter,Nothing}=nothing,
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::TopologySnapshot
    flt = _resolve_filter(
        filter;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
    edges = usable_edges(topo; filter=flt)
    ok = BitVector(_is_usable_qubit(q, flt) for q in topo.qubits)
    valid_prio = Vector{Int}[
        copy(c) for c in topo.priority_chains if _path_valid(c, ok, edges, false)
    ]
    return TopologySnapshot(
        copy(topo.qubits),
        copy(topo.physical_to_index),
        copy(topo.index_to_physical),
        edges,
        valid_prio,
        topo.calibration_time,
    )
end

function _edge_key(a::Int, b::Int)::Tuple{Int,Int}
    return a < b ? (a, b) : (b, a)
end

function _adjacency(edges::Dict{Tuple{Int,Int},Float64})::Dict{Int,Vector{Int}}
    adj = Dict{Int,Vector{Int}}()
    for (u, v) in keys(edges)
        push!(get!(adj, u, Int[]), v)
        push!(get!(adj, v, Int[]), u)
    end
    for nbs in values(adj)
        sort!(nbs)
    end
    return adj
end

function _usable_mask(topo::TopologySnapshot, flt::TopologyFilter)::BitVector
    return BitVector(_is_usable_qubit(q, flt) for q in topo.qubits)
end

function _path_valid(
    path::AbstractVector{<:Integer},
    ok::BitVector,
    edges::Dict{Tuple{Int,Int},Float64},
    ring::Bool,
)::Bool
    n = length(path)
    ring ? (n >= 3 || return false) : (n >= 1 || return false)
    seen = Set{Int}()
    for q_raw in path
        q = Int(q_raw)
        (1 <= q <= length(ok) && ok[q]) || return false
        q in seen && return false
        push!(seen, q)
    end
    for i in 1:(n - 1)
        haskey(edges, _edge_key(Int(path[i]), Int(path[i + 1]))) || return false
    end
    if ring
        haskey(edges, _edge_key(Int(path[n]), Int(path[1]))) || return false
    end
    return true
end

function _path_fidelity_sum(
    path::AbstractVector{<:Integer},
    edges::Dict{Tuple{Int,Int},Float64},
    ring::Bool,
)::Float64
    n = length(path)
    total = 0.0
    for i in 1:(n - 1)
        total += edges[_edge_key(Int(path[i]), Int(path[i + 1]))]
    end
    if ring && n >= 2
        total += edges[_edge_key(Int(path[n]), Int(path[1]))]
    end
    return total
end

function _canonical_chain(chain::Vector{Int}, dedup_reverse::Bool)::Vector{Int}
    dedup_reverse || return chain
    rev = reverse(chain)
    return rev < chain ? rev : chain
end

function _canonical_ring(ring::AbstractVector{<:Integer})::Vector{Int}
    n = length(ring)
    _, pos = findmin(ring)
    fwd = Int[Int(ring[mod1(pos + k, n)]) for k in 0:(n - 1)]
    rev = Int[fwd[1]; reverse(view(fwd, 2:n))]
    return rev < fwd ? rev : fwd
end

"""
    priority_seed(topo::TopologySnapshot, len::Integer) -> Union{Vector{Int},Nothing}

Return the first recommended chain of length `len` (1-based internal indices),
or `nothing` if none matches.
"""
function priority_seed(topo::TopologySnapshot, len::Integer)::Union{Vector{Int},Nothing}
    for cand in topo.priority_chains
        if length(cand) == len
            return copy(cand)
        end
    end
    return nothing
end

"""
    chain_is_valid(chain::AbstractVector{<:Integer}, topo::TopologySnapshot; kwargs...) -> Bool

Hard filter for a 1-based chain: non-empty, in bounds, no duplicate qubits,
all qubits usable under the filter, and all consecutive pairs connected by
usable edges.
"""
function chain_is_valid(
    chain::AbstractVector{<:Integer},
    topo::TopologySnapshot;
    filter::Union{TopologyFilter,Nothing}=nothing,
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::Bool
    flt = _resolve_filter(
        filter;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
    return _path_valid(chain, _usable_mask(topo, flt), usable_edges(topo; filter=flt), false)
end

"""
    ring_is_valid(ring::AbstractVector{<:Integer}, topo::TopologySnapshot; kwargs...) -> Bool

Hard filter for a 1-based ring: length `>= 3`, in bounds, no duplicate qubits,
all qubits usable under the filter, and all cyclic adjacent pairs (including
`(ring[end], ring[1])`) connected by usable edges.
"""
function ring_is_valid(
    ring::AbstractVector{<:Integer},
    topo::TopologySnapshot;
    filter::Union{TopologyFilter,Nothing}=nothing,
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::Bool
    flt = _resolve_filter(
        filter;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
    return _path_valid(ring, _usable_mask(topo, flt), usable_edges(topo; filter=flt), true)
end

# ---------------------------------------------------------------------------
# Chain & ring generation, deduplication, and ranking
# ---------------------------------------------------------------------------

function _expand_chains(
    seed::Vector{Int},
    ok::BitVector,
    edges::Dict{Tuple{Int,Int},Float64},
    adj::Dict{Int,Vector{Int}},
    max_chains::Int,
    dedup_reverse::Bool,
)::Vector{Vector{Int}}
    out = Vector{Int}[copy(seed)]
    seen = Set{Vector{Int}}([_canonical_chain(seed, dedup_reverse)])
    n = length(seed)
    in_seed = Set{Int}(seed)
    for i in 1:n
        cands = Set{Int}()
        if i > 1
            union!(cands, get(adj, seed[i - 1], Int[]))
        end
        if i < n
            union!(cands, get(adj, seed[i + 1], Int[]))
        end
        for nb in sort!(collect(cands))
            (nb in in_seed || !ok[nb]) && continue
            var = copy(seed)
            var[i] = nb
            key = _canonical_chain(var, dedup_reverse)
            if !(key in seen) && _path_valid(var, ok, edges, false)
                push!(seen, key)
                push!(out, var)
                length(out) >= max_chains && return out
            end
        end
    end
    return out
end

"""
    expand_chains(seed, topo::TopologySnapshot, max_chains::Integer;
                  dedup_reverse=false, kwargs...) -> Vector{Vector{Int}}

One-hop single-position neighbor replacements around `seed`, preserving length
and validity.
"""
function expand_chains(
    seed::AbstractVector{<:Integer},
    topo::TopologySnapshot,
    max_chains::Integer;
    dedup_reverse::Bool=false,
    filter::Union{TopologyFilter,Nothing}=nothing,
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::Vector{Vector{Int}}
    max_chains >= 1 || return Vector{Int}[]
    flt = _resolve_filter(
        filter;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
    edges = usable_edges(topo; filter=flt)
    return _expand_chains(Int.(seed), _usable_mask(topo, flt), edges, _adjacency(edges), Int(max_chains), dedup_reverse)
end

function _slide_chains(
    seed::Vector{Int},
    ok::BitVector,
    edges::Dict{Tuple{Int,Int},Float64},
    adj::Dict{Int,Vector{Int}},
    max_chains::Int,
    dedup_reverse::Bool,
)::Vector{Vector{Int}}
    out = Vector{Int}[copy(seed)]
    seen = Set{Vector{Int}}([_canonical_chain(seed, dedup_reverse)])
    queue = Vector{Int}[copy(seed)]
    head_idx = 1
    while head_idx <= length(queue) && length(out) < max_chains
        cur = queue[head_idx]
        head_idx += 1
        for new_head in get(adj, cur[1], Int[])
            var = Int[new_head; cur[1:(end - 1)]]
            key = _canonical_chain(var, dedup_reverse)
            if !(key in seen) && _path_valid(var, ok, edges, false)
                push!(seen, key)
                push!(out, var)
                push!(queue, var)
                length(out) >= max_chains && return out
            end
        end
        for new_tail in get(adj, cur[end], Int[])
            var = Int[cur[2:end]; new_tail]
            key = _canonical_chain(var, dedup_reverse)
            if !(key in seen) && _path_valid(var, ok, edges, false)
                push!(seen, key)
                push!(out, var)
                push!(queue, var)
                length(out) >= max_chains && return out
            end
        end
    end
    return out
end

"""
    slide_chains(seed, topo::TopologySnapshot, max_chains::Integer;
                 dedup_reverse=false, kwargs...) -> Vector{Vector{Int}}

BFS equal-length sliding variants of `seed` extending one qubit at one end and
dropping one qubit from the opposite end.
"""
function slide_chains(
    seed::AbstractVector{<:Integer},
    topo::TopologySnapshot,
    max_chains::Integer;
    dedup_reverse::Bool=false,
    filter::Union{TopologyFilter,Nothing}=nothing,
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::Vector{Vector{Int}}
    max_chains >= 1 || return Vector{Int}[]
    flt = _resolve_filter(
        filter;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
    edges = usable_edges(topo; filter=flt)
    return _slide_chains(Int.(seed), _usable_mask(topo, flt), edges, _adjacency(edges), Int(max_chains), dedup_reverse)
end

function _multi_seeds(
    topo::TopologySnapshot,
    len::Int,
    ok::BitVector,
    edges::Dict{Tuple{Int,Int},Float64},
    adj::Dict{Int,Vector{Int}},
    dedup_reverse::Bool,
)::Vector{Vector{Int}}
    seeds = Vector{Int}[]
    seen = Set{Vector{Int}}()
    function try_add!(chain::Vector{Int})
        length(chain) == len || return
        _path_valid(chain, ok, edges, false) || return
        key = _canonical_chain(chain, dedup_reverse)
        if !(key in seen)
            push!(seen, key)
            push!(seeds, chain)
        end
    end

    s0 = priority_seed(topo, len)
    s0 !== nothing && try_add!(s0)
    for cand in topo.priority_chains
        length(cand) == len && continue
        if length(cand) > len
            for i in 1:(length(cand) - len + 1)
                try_add!(cand[i:(i + len - 1)])
            end
        elseif length(cand) == len - 1
            for nb in get(adj, cand[1], Int[])
                try_add!(Int[nb; cand])
            end
            for nb in get(adj, cand[end], Int[])
                try_add!(Int[cand; nb])
            end
        end
    end
    return seeds
end

"""
    multi_seeds(topo::TopologySnapshot, len::Integer;
                dedup_reverse=false, kwargs...) -> Vector{Vector{Int}}

Collect valid seed chains of length `len` from matching `priority_chains`,
sliding slices of longer chains, and one-hop extensions of length `len - 1`.
"""
function multi_seeds(
    topo::TopologySnapshot,
    len::Integer;
    dedup_reverse::Bool=false,
    filter::Union{TopologyFilter,Nothing}=nothing,
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::Vector{Vector{Int}}
    flt = _resolve_filter(
        filter;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
    edges = usable_edges(topo; filter=flt)
    return _multi_seeds(topo, Int(len), _usable_mask(topo, flt), edges, _adjacency(edges), dedup_reverse)
end

function _sample_chains(
    topo::TopologySnapshot,
    len::Int,
    n::Int,
    ok::BitVector,
    edges::Dict{Tuple{Int,Int},Float64},
    adj::Dict{Int,Vector{Int}},
    rng::AbstractRNG,
    dedup_reverse::Bool,
)::Vector{Vector{Int}}
    n <= 0 && return Vector{Int}[]
    usable = Int[q.index for q in topo.qubits if ok[q.index]]
    isempty(usable) && return Vector{Int}[]

    xs = sort!(Float64[topo.qubits[i].coordinate[1] for i in usable])
    ys = sort!(Float64[topo.qubits[i].coordinate[2] for i in usable])
    mx = xs[(length(xs) ÷ 2) + 1]
    my = ys[(length(ys) ÷ 2) + 1]

    region_dict = Dict{Tuple{Bool,Bool},Vector{Int}}()
    for i in usable
        x, y = topo.qubits[i].coordinate
        push!(get!(region_dict, (x >= mx, y >= my), Int[]), i)
    end
    starts = Vector{Int}[sort!(region_dict[k]) for k in sort!(collect(keys(region_dict)))]
    isempty(starts) && return Vector{Int}[]

    found = Dict{Vector{Int},Float64}()
    attempts = 0
    max_attempts = max(n * 200, 200)
    target = n * 4
    while length(found) < target && attempts < max_attempts
        attempts += 1
        region = starts[mod1(attempts, length(starts))]
        start = region[rand(rng, 1:length(region))]
        chain = Int[start]
        while length(chain) < len
            nbs = Int[nb for nb in get(adj, chain[end], Int[]) if !(nb in chain)]
            isempty(nbs) && break
            push!(chain, nbs[rand(rng, 1:length(nbs))])
        end
        if length(chain) == len && _path_valid(chain, ok, edges, false)
            key = _canonical_chain(chain, dedup_reverse)
            if !haskey(found, key)
                found[key] = _path_fidelity_sum(key, edges, false)
            end
        end
    end
    ranked = sort!(collect(keys(found)); by=c -> (-found[c], c))
    return ranked[1:min(n, length(ranked))]
end

"""
    sample_chains(topo::TopologySnapshot, len::Integer, n::Integer;
                  rng=MersenneTwister(0), seed=nothing, dedup_reverse=false,
                  kwargs...) -> Vector{Vector{Int}}

Quadrant-stratified random-walk chain sampling on usable qubits/edges.
Deduplicates candidates and ranks them by descending total edge fidelity
(lexicographical tie-break).
"""
function sample_chains(
    topo::TopologySnapshot,
    len::Integer,
    n::Integer;
    rng::Union{AbstractRNG,Nothing}=nothing,
    seed::Union{Integer,Nothing}=nothing,
    dedup_reverse::Bool=false,
    filter::Union{TopologyFilter,Nothing}=nothing,
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::Vector{Vector{Int}}
    flt = _resolve_filter(
        filter;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
    gen = rng !== nothing ? rng : MersenneTwister(seed === nothing ? 0 : Int(seed))
    edges = usable_edges(topo; filter=flt)
    return _sample_chains(topo, Int(len), Int(n), _usable_mask(topo, flt), edges, _adjacency(edges), gen, dedup_reverse)
end

function _find_rings_core(
    nqubits::Int,
    len::Int,
    ok::BitVector,
    edges::Dict{Tuple{Int,Int},Float64},
    adj::Dict{Int,Vector{Int}},
    rank_by::Symbol,
)::Vector{Vector{Int}}
    (len >= 4 && iseven(len)) ||
        throw(ArgumentError("ring length must be even and >= 4, got $len"))
    (rank_by === :lex || rank_by === :fidelity) ||
        throw(ArgumentError("rank_by must be :lex or :fidelity, got $(repr(rank_by))"))

    found = Set{Vector{Int}}()
    starts = sort!(collect(keys(adj)))
    visited = falses(nqubits)
    path = Int[]
    sizehint!(path, len)

    function dfs!(s::Int, cur::Int)
        if length(path) == len
            if s in get(adj, cur, Int[])
                push!(found, _canonical_ring(path))
            end
            return
        end
        for nb in get(adj, cur, Int[])
            if nb > s && !visited[nb] && ok[nb]
                visited[nb] = true
                push!(path, nb)
                dfs!(s, nb)
                pop!(path)
                visited[nb] = false
            end
        end
    end

    for s in starts
        ok[s] || continue
        empty!(path)
        push!(path, s)
        visited[s] = true
        dfs!(s, s)
        visited[s] = false
    end

    rings = Vector{Int}[c for c in found if _path_valid(c, ok, edges, true)]
    if rank_by === :fidelity
        sort!(rings; by=c -> (-_path_fidelity_sum(c, edges, true), c))
    else
        sort!(rings)
    end
    return rings
end

"""
    find_rings(topo::TopologySnapshot, len::Integer; rank_by=:lex, kwargs...) -> Vector{Vector{Int}}

Enumerate all simple even-length rings of length `len` (`>= 4`, even) in 1-based
internal indices, canonicalized so each ring starts at its minimum node and
chooses the lexicographically smaller orientation.

`rank_by=:lex` returns rings in sorted canonical order; `rank_by=:fidelity`
sorts by descending total edge fidelity with lexicographical tie-breaking.
"""
function find_rings(
    topo::TopologySnapshot,
    len::Integer;
    rank_by::Symbol=:lex,
    filter::Union{TopologyFilter,Nothing}=nothing,
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::Vector{Vector{Int}}
    flt = _resolve_filter(
        filter;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
    edges = usable_edges(topo; filter=flt)
    return _find_rings_core(length(topo.qubits), Int(len), _usable_mask(topo, flt), edges, _adjacency(edges), rank_by)
end

function _normalize_expansion(expansion::Union{Symbol,AbstractString})::Symbol
    s = replace(lowercase(String(expansion)), "-" => "_")
    sym = Symbol(s)
    sym in (:conservative, :slide, :multi_seed, :sample) ||
        throw(ArgumentError("expansion must be conservative/slide/multi-seed/sample, got $(repr(expansion))"))
    return sym
end

function _normalize_shape(shape::Union{Symbol,AbstractString})::Symbol
    sym = Symbol(lowercase(String(shape)))
    sym in (:chain, :ring) ||
        throw(ArgumentError("shape must be chain or ring, got $(repr(shape))"))
    return sym
end

"""
    build_chains(topo::TopologySnapshot, len::Integer, max_chains::Integer;
                 expansion=:conservative, shape=:chain, rng=nothing, seed=0,
                 dedup_reverse=false, rank_by_fidelity=false,
                 kwargs...) -> Tuple{Vector{Vector{Int}}, Vector{Tuple{Vector{Int},String}}}

Build deduplicated candidate chains or rings in 1-based internal indices.
Returns `(candidates, dropped)` where `dropped` records rejected seeds or
failed greedy fallbacks with a human-readable reason.

- `shape=:ring`: only even `len >= 4` and `expansion=:sample` are allowed; rings
  are enumerated via [`find_rings`](@ref) and ranked by descending total edge
  fidelity.
- `shape=:chain`: supports `:conservative`, `:slide`, `:multi_seed` (or
  `"multi-seed"`), and `:sample`. Falls back to a greedy highest-fidelity walk
  when no priority seed yields a valid chain.
"""
function build_chains(
    topo::TopologySnapshot,
    len::Integer,
    max_chains::Integer;
    expansion::Union{Symbol,AbstractString}=:conservative,
    shape::Union{Symbol,AbstractString}=:chain,
    rng::Union{AbstractRNG,Nothing}=nothing,
    seed::Integer=0,
    dedup_reverse::Bool=false,
    rank_by_fidelity::Bool=false,
    filter::Union{TopologyFilter,Nothing}=nothing,
    min_edge_fidelity::Real=0.0,
    min_qubit_fidelity::Real=0.0,
    min_t1::Real=0.0,
    min_t2::Real=0.0,
    min_readout_fidelity::Real=0.0,
)::Tuple{Vector{Vector{Int}},Vector{Tuple{Vector{Int},String}}}
    L = Int(len)
    M = Int(max_chains)
    L >= 2 || throw(ArgumentError("chain length must be >= 2, got $L"))
    M >= 1 || throw(ArgumentError("max_chains must be >= 1, got $M"))

    exp_sym = _normalize_expansion(expansion)
    shp_sym = _normalize_shape(shape)
    flt = _resolve_filter(
        filter;
        min_edge_fidelity=min_edge_fidelity,
        min_qubit_fidelity=min_qubit_fidelity,
        min_t1=min_t1,
        min_t2=min_t2,
        min_readout_fidelity=min_readout_fidelity,
    )
    ok = _usable_mask(topo, flt)
    edges = usable_edges(topo; filter=flt)
    adj = _adjacency(edges)

    if shp_sym === :ring
        (L >= 4 && iseven(L)) ||
            throw(ArgumentError("ring only supports even length >= 4, got $L"))
        exp_sym === :sample ||
            throw(ArgumentError("ring only supports expansion=:sample, got $(repr(expansion))"))
        rings = _find_rings_core(length(topo.qubits), L, ok, edges, adj, :fidelity)
        return rings[1:min(M, length(rings))], Tuple{Vector{Int},String}[]
    end

    dropped = Tuple{Vector{Int},String}[]
    seeds = Vector{Int}[]
    if exp_sym === :multi_seed
        seeds = _multi_seeds(topo, L, ok, edges, adj, dedup_reverse)
    else
        pseed = priority_seed(topo, L)
        if pseed !== nothing
            if _path_valid(pseed, ok, edges, false)
                push!(seeds, pseed)
            else
                push!(dropped, (pseed, "seed contains dead/filtered qubit, duplicate node, or unusable edge"))
            end
        end
    end

    chains = Vector{Int}[]
    seen = Set{Vector{Int}}()
    function push_unique!(c::Vector{Int})
        key = _canonical_chain(c, dedup_reverse)
        if !(key in seen)
            push!(seen, key)
            push!(chains, c)
        end
    end

    if exp_sym === :sample
        if !isempty(seeds)
            push_unique!(seeds[1])
        end
        gen = rng !== nothing ? rng : MersenneTwister(Int(seed))
        for c in _sample_chains(topo, L, M, ok, edges, adj, gen, dedup_reverse)
            push_unique!(c)
            length(chains) >= M && break
        end
    else
        for s in seeds
            ext = exp_sym === :slide ?
                  _slide_chains(s, ok, edges, adj, M, dedup_reverse) :
                  _expand_chains(s, ok, edges, adj, M, dedup_reverse)
            for c in ext
                push_unique!(c)
                length(chains) >= M && break
            end
            length(chains) >= M && break
        end
    end

    if !isempty(chains)
        if rank_by_fidelity
            sort!(chains; by=c -> (-_path_fidelity_sum(c, edges, false), c))
        end
        return chains[1:min(M, length(chains))], dropped
    end

    # Fallback: greedy walk starting from the highest-fidelity usable edge
    isempty(edges) && return Vector{Int}[], dropped
    best_edge = first(sort!(collect(keys(edges)); by=e -> (-edges[e], e)))
    chain = Int[best_edge[1], best_edge[2]]
    while length(chain) < L
        cur = chain[end]
        nxt = Int[nb for nb in get(adj, cur, Int[]) if ok[nb] && !(nb in chain)]
        isempty(nxt) && break
        best_nb = first(sort!(nxt; by=nb -> (-edges[_edge_key(cur, nb)], nb)))
        push!(chain, best_nb)
    end
    if length(chain) == L && _path_valid(chain, ok, edges, false)
        return Vector{Int}[chain], dropped
    end
    push!(dropped, (chain, "greedy fallback failed to construct a valid chain of requested length"))
    return Vector{Int}[], dropped
end

# ---------------------------------------------------------------------------
# Stabilizer (cluster state) & GHZ benchmark circuit generation
# ---------------------------------------------------------------------------

"""
    BenchmarkCircuitSet

Collection of benchmark circuits keyed by `Symbol`, together with optional
stabilizer QWC groups, measurement bases, and parity angles.
"""
struct BenchmarkCircuitSet
    nqubits::Int
    kind::Symbol
    circuits::Dict{Symbol,Circuit}
    stab_groups::Dict{Symbol,Vector{PauliString}}
    meas_bases::Dict{Symbol,PauliString}
    parity_angles::Vector{Float64}
end

"""
    stabilizer_labels(n::Integer; ring::Bool=false) -> Vector{String}

Return the `n` cluster-state stabilizer Pauli strings in `QuKitCore` little-endian
string convention (rightmost character is qubit `1`, leftmost character is qubit `n`):

- Chain: `S_1 = X_1 Z_2`, `S_q = Z_{q-1} X_q Z_{q+1}`, `S_n = Z_{n-1} X_n`.
- Ring (`ring=true`, even `n >= 4`): indices wrap periodically mod `n`.
"""
function stabilizer_labels(n::Integer; ring::Bool=false)::Vector{String}
    N = Int(n)
    if ring
        (N >= 4 && iseven(N)) ||
            throw(ArgumentError("ring stabilizer requires even n >= 4, got $N"))
    else
        N >= 2 || throw(ArgumentError("chain stabilizer requires n >= 2, got $N"))
    end
    labels = Vector{String}(undef, N)
    for q in 1:N
        chars = fill('I', N)
        chars[N - q + 1] = 'X'
        if ring || q > 1
            prev_q = ring ? mod1(q - 1, N) : q - 1
            chars[N - prev_q + 1] = 'Z'
        end
        if ring || q < N
            next_q = ring ? mod1(q + 1, N) : q + 1
            chars[N - next_q + 1] = 'Z'
        end
        labels[q] = String(chars)
    end
    return labels
end

"""
    stabilizer_paulis(n::Integer; ring::Bool=false) -> Vector{PauliString}

Return the `n` cluster-state stabilizer generators as `QuKitCore.PauliString`s.
"""
stabilizer_paulis(n::Integer; ring::Bool=false)::Vector{PauliString} =
    PauliString[PauliString(s) for s in stabilizer_labels(n; ring=ring)]

function _group_qwc_paulis(paulis::Vector{PauliString})::Vector{Vector{PauliString}}
    groups = Vector{PauliString}[]
    for p in paulis
        idx = findfirst(g -> all(q -> qwc_commutes(p, q), g), groups)
        if idx === nothing
            push!(groups, PauliString[p])
        else
            push!(groups[idx], p)
        end
    end
    return groups
end

function _combined_meas_basis(group::Vector{PauliString})::PauliString
    n = group[1].nqubits
    chars = fill('I', n)
    for q in 1:n
        for p in group
            ch = p[q]
            if ch !== 'I'
                chars[n - q + 1] = ch
                break
            end
        end
    end
    return PauliString(String(chars))
end

function _cluster_prep_circuit(n::Int, ring::Bool)::Circuit
    c = Circuit(n; nclbits=n)
    for q in 1:n
        add!(c, H(), q)
    end
    for q in 1:(n - 1)
        add!(c, CZ(), q, q + 1)
    end
    if ring
        add!(c, CZ(), n, 1)
    end
    return c
end

function _apply_basis_rotations!(c::Circuit, basis::PauliString)
    for q in 1:c.nqubits
        ch = basis[q]
        if ch === 'X'
            add!(c, RY(-Float64(pi) / 2), q)
        elseif ch === 'Y'
            add!(c, RX(Float64(pi) / 2), q)
        end
    end
    return c
end

function _measure_all!(c::Circuit)
    for q in 1:c.nqubits
        measure!(c, q, q)
    end
    return c
end

"""
    build_stabilizer_circuits(n::Integer; ring::Bool=false) -> BenchmarkCircuitSet

Build the 4-circuit cluster-state stabilizer benchmark set (`:stab_g0`,
`:stab_g1`, `:allzero`, `:allone`) on 1-based logical qubits `1:n`.
"""
function build_stabilizer_circuits(n::Integer; ring::Bool=false)::BenchmarkCircuitSet
    N = Int(n)
    ops = stabilizer_paulis(N; ring=ring)
    groups = _group_qwc_paulis(ops)
    length(groups) == 2 ||
        error("expected 2 QWC stabilizer groups for n=$N (ring=$ring), got $(length(groups))")

    circuits = Dict{Symbol,Circuit}()
    stab_groups = Dict{Symbol,Vector{PauliString}}()
    meas_bases = Dict{Symbol,PauliString}()

    for (gidx, group) in enumerate(groups)
        key = Symbol("stab_g$(gidx - 1)")
        basis = _combined_meas_basis(group)
        qc = _cluster_prep_circuit(N, ring)
        _apply_basis_rotations!(qc, basis)
        _measure_all!(qc)
        circuits[key] = qc
        stab_groups[key] = group
        meas_bases[key] = basis
    end

    q0 = Circuit(N; nclbits=N)
    _measure_all!(q0)
    circuits[:allzero] = q0

    q1 = Circuit(N; nclbits=N)
    for q in 1:N
        add!(q1, X(), q)
    end
    _measure_all!(q1)
    circuits[:allone] = q1

    kind = ring ? :stabilizer_ring : :stabilizer_chain
    return BenchmarkCircuitSet(N, kind, circuits, stab_groups, meas_bases, Float64[])
end

"""
    build_circuits(n::Integer; ring::Bool=false) -> BenchmarkCircuitSet

Convenience alias for [`build_stabilizer_circuits`](@ref).
"""
build_circuits(n::Integer; ring::Bool=false)::BenchmarkCircuitSet =
    build_stabilizer_circuits(n; ring=ring)

"""
    build_ghz_circuit(n::Integer; meas_basis::Symbol=:z, phi::Real=0.0,
                      layout::Symbol=:linear, measure::Bool=true) -> Circuit

Build an `n`-qubit GHZ benchmark circuit on 1-based logical qubits `1:n`:
- `layout=:linear`: nearest-neighbor ladder `H(1), CX(1,2), ..., CX(n-1,n)`
  (matches physical chain topologies).
- `layout=:star`: `H(1), CX(1,2), ..., CX(1,n)`.
- `phi != 0`: applies `RZ(phi)` to every qubit before measurement rotation so
  the ideal `X^⊗n` parity oscillates as `cos(n * phi)`.
- `meas_basis`: `:z` (population), `:x` (coherence/parity), `:y`, or `:none`.
"""
function build_ghz_circuit(
    n::Integer;
    meas_basis::Symbol=:z,
    phi::Real=0.0,
    layout::Symbol=:linear,
    measure::Bool=true,
)::Circuit
    N = Int(n)
    N >= 2 || throw(ArgumentError("GHZ circuit requires n >= 2, got $N"))
    layout in (:linear, :star) ||
        throw(ArgumentError("layout must be :linear or :star, got $(repr(layout))"))
    meas_basis in (:z, :x, :y, :none) ||
        throw(ArgumentError("meas_basis must be :z, :x, :y, or :none, got $(repr(meas_basis))"))

    c = Circuit(N; nclbits=(measure ? N : 0))
    add!(c, H(), 1)
    if layout === :linear
        for q in 1:(N - 1)
            add!(c, CX(), q, q + 1)
        end
    else
        for q in 2:N
            add!(c, CX(), 1, q)
        end
    end

    phi_f = Float64(phi)
    isfinite(phi_f) || throw(ArgumentError("phi must be finite, got $phi"))
    if !iszero(phi_f)
        for q in 1:N
            add!(c, RZ(phi_f), q)
        end
    end

    if meas_basis === :x
        for q in 1:N
            add!(c, RY(-Float64(pi) / 2), q)
        end
    elseif meas_basis === :y
        for q in 1:N
            add!(c, RX(Float64(pi) / 2), q)
        end
    end
    if measure
        meas_basis === :none &&
            throw(ArgumentError("cannot measure when meas_basis === :none"))
        _measure_all!(c)
    end
    return c
end

"""
    build_ghz_circuits(n::Integer; layout::Symbol=:linear, readout::Bool=true,
                       parity_angles::AbstractVector{<:Real}=Float64[]) -> BenchmarkCircuitSet

Build a GHZ benchmark circuit set containing `:z_basis`, `:x_basis`, optional
readout calibration circuits (`:allzero`, `:allone`), and optional parity
oscillation circuits (`:parity_1`, `:parity_2`, ...) for `parity_angles`.
"""
function build_ghz_circuits(
    n::Integer;
    layout::Symbol=:linear,
    readout::Bool=true,
    parity_angles::AbstractVector{<:Real}=Float64[],
)::BenchmarkCircuitSet
    N = Int(n)
    circuits = Dict{Symbol,Circuit}()
    meas_bases = Dict{Symbol,PauliString}()

    circuits[:z_basis] = build_ghz_circuit(N; meas_basis=:z, layout=layout)
    meas_bases[:z_basis] = PauliString("Z"^N)

    circuits[:x_basis] = build_ghz_circuit(N; meas_basis=:x, layout=layout)
    meas_bases[:x_basis] = PauliString("X"^N)

    angles = Float64[Float64(a) for a in parity_angles]
    for (k, phi) in enumerate(angles)
        key = Symbol("parity_$(k)")
        circuits[key] = build_ghz_circuit(N; meas_basis=:x, phi=phi, layout=layout)
        meas_bases[key] = PauliString("X"^N)
    end

    if readout
        q0 = Circuit(N; nclbits=N)
        _measure_all!(q0)
        circuits[:allzero] = q0

        q1 = Circuit(N; nclbits=N)
        for q in 1:N
            add!(q1, X(), q)
        end
        _measure_all!(q1)
        circuits[:allone] = q1
    end

    return BenchmarkCircuitSet(N, :ghz, circuits, Dict{Symbol,Vector{PauliString}}(), meas_bases, angles)
end

# ---------------------------------------------------------------------------
# Counts-based expectation recovery, fidelity scoring & ranking
# ---------------------------------------------------------------------------

function _lookup_counts(counts_map::AbstractDict, key::Symbol)
    haskey(counts_map, key) && return counts_map[key]
    sk = String(key)
    haskey(counts_map, sk) && return counts_map[sk]
    throw(KeyError(key))
end

function _has_counts(counts_map::AbstractDict, key::Symbol)::Bool
    return haskey(counts_map, key) || haskey(counts_map, String(key))
end

function _resolve_shots(hist::AbstractDict{<:AbstractString,<:Integer}, shots::Union{Integer,Nothing})::Int
    total = 0
    for c in values(hist)
        c >= 0 || throw(ArgumentError("counts must be non-negative, got $c"))
        total += Int(c)
    end
    s = shots === nothing ? total : Int(shots)
    s > 0 || throw(ArgumentError("shots must be positive, got $s"))
    return s
end

function _validate_hist_width(hist::AbstractDict{<:AbstractString,<:Integer}, n::Int)
    for b in keys(hist)
        length(b) == n || throw(ArgumentError("bitstring $(repr(b)) has length $(length(b)), expected $n"))
        all(ch -> ch === '0' || ch === '1', b) ||
            throw(ArgumentError("bitstring $(repr(b)) must contain only '0' and '1'"))
    end
    return nothing
end

function _infer_nbits(hist::AbstractDict{<:AbstractString,<:Integer})::Int
    isempty(hist) && throw(ArgumentError("counts dictionary is empty"))
    n = length(first(keys(hist)))
    _validate_hist_width(hist, n)
    return n
end

"""
    expectation_from_counts(p::PauliString, hist::AbstractDict; shots=nothing) -> Float64
    expectation_from_counts(label::AbstractString, hist::AbstractDict; shots=nothing) -> Float64

Recover the expectation value of a Pauli operator from a Z-basis measurement
histogram measured in a QWC-compatible basis. Bitstrings use `QuKitCore`
little-endian order (rightmost character corresponds to qubit `1`).
"""
function expectation_from_counts(
    p::PauliString,
    hist::AbstractDict{<:AbstractString,<:Integer};
    shots::Union{Integer,Nothing}=nothing,
)::Float64
    n = p.nqubits
    _validate_hist_width(hist, n)
    s = _resolve_shots(hist, shots)
    sup = support(p)
    isempty(sup) && return sum(Float64(c) for c in values(hist)) / s

    total = 0.0
    for (bstr, count) in hist
        parity = 0
        for q in sup
            if bstr[n - q + 1] === '1'
                parity ⊻= 1
            end
        end
        total += iszero(parity) ? Float64(count) : -Float64(count)
    end
    return total / s
end

expectation_from_counts(
    label::AbstractString,
    hist::AbstractDict{<:AbstractString,<:Integer};
    shots::Union{Integer,Nothing}=nothing,
)::Float64 = expectation_from_counts(PauliString(label), hist; shots=shots)

"""
    recover_group(group::AbstractVector{<:PauliString}, hist::AbstractDict; shots=nothing) -> Dict{PauliString,Float64}

Recover expectation values for every Pauli string in a QWC group from one histogram.
"""
function recover_group(
    group::AbstractVector{<:PauliString},
    hist::AbstractDict{<:AbstractString,<:Integer};
    shots::Union{Integer,Nothing}=nothing,
)::Dict{PauliString,Float64}
    out = Dict{PauliString,Float64}()
    isempty(group) && return out
    n = group[1].nqubits
    _validate_hist_width(hist, n)
    s = _resolve_shots(hist, shots)
    for p in group
        out[p] = expectation_from_counts(p, hist; shots=s)
    end
    return out
end

"""
    readout_fidelity(counts_allzero::AbstractDict, counts_allone::AbstractDict; shots=nothing) -> Float64

Compute symmetric readout fidelity `0.5 * (p("0"^n | allzero) + p("1"^n | allone))`.
"""
function readout_fidelity(
    counts_allzero::AbstractDict{<:AbstractString,<:Integer},
    counts_allone::AbstractDict{<:AbstractString,<:Integer};
    shots::Union{Integer,Nothing}=nothing,
)::Float64
    n0 = isempty(counts_allzero) ? -1 : _infer_nbits(counts_allzero)
    n1 = isempty(counts_allone) ? -1 : _infer_nbits(counts_allone)
    n = n0 > 0 ? n0 : n1
    n > 0 || throw(ArgumentError("both readout count dictionaries are empty"))
    if n0 > 0 && n1 > 0 && n0 != n1
        throw(ArgumentError("readout bitstring widths differ: $n0 vs $n1"))
    end
    s0 = _resolve_shots(counts_allzero, shots)
    s1 = _resolve_shots(counts_allone, shots)
    p0 = Float64(get(counts_allzero, "0"^n, 0)) / s0
    p1 = Float64(get(counts_allone, "1"^n, 0)) / s1
    return (p0 + p1) / 2.0
end

"""
    StabilizerScore

Score breakdown for cluster-state stabilizer benchmarking:
`score = w_stab * stab_mean + w_ro * readout_fid`.
"""
struct StabilizerScore
    stab_mean::Float64
    stab_values::Dict{PauliString,Float64}
    readout_fid::Float64
    score::Float64
    w_stab::Float64
    w_ro::Float64
end

"""
    score_chain(counts_map::AbstractDict, stab_groups::AbstractDict;
                shots=nothing, w_stab=0.8, w_ro=0.2) -> StabilizerScore

Score a 4-circuit stabilizer benchmark result (`:stab_g0`, `:stab_g1`,
`:allzero`, `:allone`; string keys are also accepted).
"""
function score_chain(
    counts_map::AbstractDict,
    stab_groups::AbstractDict;
    shots::Union{Integer,Nothing}=nothing,
    w_stab::Real=0.8,
    w_ro::Real=0.2,
)::StabilizerScore
    ws, wr = Float64(w_stab), Float64(w_ro)
    (0.0 <= ws <= 1.0 && 0.0 <= wr <= 1.0 && abs(ws + wr - 1.0) <= 1e-9) ||
        throw(ArgumentError("w_stab and w_ro must be in [0, 1] and sum to 1, got ($ws, $wr)"))

    evs = Dict{PauliString,Float64}()
    for key in (:stab_g0, :stab_g1)
        group = _lookup_counts(stab_groups, key)
        hist = _lookup_counts(counts_map, key)
        merge!(evs, recover_group(group, hist; shots=shots))
    end
    isempty(evs) && throw(ArgumentError("stabilizer groups are empty"))
    stab_mean = sum(values(evs)) / length(evs)
    ro = readout_fidelity(
        _lookup_counts(counts_map, :allzero),
        _lookup_counts(counts_map, :allone);
        shots=shots,
    )
    return StabilizerScore(stab_mean, evs, ro, ws * stab_mean + wr * ro, ws, wr)
end

"""
    score_stabilizer(counts_map::AbstractDict, cset::BenchmarkCircuitSet;
                     shots=nothing, w_stab=0.8, w_ro=0.2) -> StabilizerScore

Score a stabilizer [`BenchmarkCircuitSet`](@ref) using its stored `stab_groups`.
"""
score_stabilizer(
    counts_map::AbstractDict,
    cset::BenchmarkCircuitSet;
    shots::Union{Integer,Nothing}=nothing,
    w_stab::Real=0.8,
    w_ro::Real=0.2,
)::StabilizerScore =
    score_chain(counts_map, cset.stab_groups; shots=shots, w_stab=w_stab, w_ro=w_ro)

"""
    GHZScore

Score breakdown for GHZ benchmarking:
- `population`: `p(0^n) + p(1^n)` in the computational Z basis.
- `coherence`: `⟨X^⊗n⟩` witness (or parity oscillation amplitude `√(A² + B²)`
  when parity oscillation angles and counts are provided).
- `fidelity`: `(population + coherence) / 2`.
- `readout_fid`: optional symmetric readout fidelity when `:allzero` and
  `:allone` histograms are provided.
- `score`: `w_ghz * fidelity + w_ro * readout_fid` when `readout_fid !== nothing`,
  otherwise `fidelity`.
"""
struct GHZScore
    population::Float64
    coherence::Float64
    fidelity::Float64
    readout_fid::Union{Float64,Nothing}
    score::Float64
    parity_angles::Vector{Float64}
    parity_values::Vector{Float64}
end

function _fit_parity_amplitude(n::Int, angles::Vector{Float64}, ys::Vector{Float64})::Float64
    m = length(angles)
    (m >= 2 && m == length(ys)) ||
        throw(ArgumentError("parity fit requires at least 2 matching (angle, value) pairs"))
    c2 = 0.0
    s2 = 0.0
    cs = 0.0
    cy = 0.0
    sy = 0.0
    for k in 1:m
        c = cos(n * angles[k])
        s = sin(n * angles[k])
        c2 += c * c
        s2 += s * s
        cs += c * s
        cy += c * ys[k]
        sy += s * ys[k]
    end
    det = c2 * s2 - cs * cs
    abs(det) > 1e-12 ||
        throw(ArgumentError("parity angles are degenerate for n=$n; cannot fit oscillation amplitude"))
    a = (s2 * cy - cs * sy) / det
    b = (-cs * cy + c2 * sy) / det
    return hypot(a, b)
end

"""
    score_ghz(counts_z, counts_x; shots=nothing, counts_allzero=nothing,
              counts_allone=nothing, w_ghz=0.8, w_ro=0.2) -> GHZScore

Compute GHZ population, `X^⊗n` coherence, witness fidelity `(P + C) / 2`, and
optional composite score with readout fidelity.
"""
function score_ghz(
    counts_z::AbstractDict{<:AbstractString,<:Integer},
    counts_x::AbstractDict{<:AbstractString,<:Integer};
    shots::Union{Integer,Nothing}=nothing,
    counts_allzero::Union{AbstractDict{<:AbstractString,<:Integer},Nothing}=nothing,
    counts_allone::Union{AbstractDict{<:AbstractString,<:Integer},Nothing}=nothing,
    w_ghz::Real=0.8,
    w_ro::Real=0.2,
)::GHZScore
    nz = _infer_nbits(counts_z)
    nx = _infer_nbits(counts_x)
    nz == nx || throw(ArgumentError("Z and X basis bitstring widths differ: $nz vs $nx"))
    sz = _resolve_shots(counts_z, shots)
    pop = (Float64(get(counts_z, "0"^nz, 0)) + Float64(get(counts_z, "1"^nz, 0))) / sz
    coh = expectation_from_counts(PauliString("X"^nz), counts_x; shots=shots)
    fid = (pop + coh) / 2.0

    ro = nothing
    score = fid
    if counts_allzero !== nothing && counts_allone !== nothing
        wg, wr = Float64(w_ghz), Float64(w_ro)
        (0.0 <= wg <= 1.0 && 0.0 <= wr <= 1.0 && abs(wg + wr - 1.0) <= 1e-9) ||
            throw(ArgumentError("w_ghz and w_ro must be in [0, 1] and sum to 1, got ($wg, $wr)"))
        ro = readout_fidelity(counts_allzero, counts_allone; shots=shots)
        score = wg * fid + wr * ro
    end
    return GHZScore(pop, coh, fid, ro, score, Float64[], Float64[])
end

"""
    score_ghz(counts_map::AbstractDict, cset::BenchmarkCircuitSet;
              shots=nothing, parity_angles=nothing, w_ghz=0.8, w_ro=0.2) -> GHZScore

Score a GHZ [`BenchmarkCircuitSet`](@ref). If `parity_angles` (from `cset` or
the keyword argument) are non-empty and `:parity_k` counts are present, coherence
is estimated via a least-squares parity oscillation fit `√(A² + B²)`.
"""
function score_ghz(
    counts_map::AbstractDict,
    cset::BenchmarkCircuitSet;
    shots::Union{Integer,Nothing}=nothing,
    parity_angles::Union{AbstractVector{<:Real},Nothing}=nothing,
    w_ghz::Real=0.8,
    w_ro::Real=0.2,
)::GHZScore
    counts_z = _lookup_counts(counts_map, :z_basis)
    nz = _infer_nbits(counts_z)
    nz == cset.nqubits ||
        throw(ArgumentError("bitstring width $nz does not match circuit width $(cset.nqubits)"))
    sz = _resolve_shots(counts_z, shots)
    pop = (Float64(get(counts_z, "0"^nz, 0)) + Float64(get(counts_z, "1"^nz, 0))) / sz

    angles = parity_angles === nothing ? copy(cset.parity_angles) : Float64[Float64(a) for a in parity_angles]
    pvals = Float64[]
    x_op = PauliString("X"^nz)
    if !isempty(angles) && all(k -> _has_counts(counts_map, Symbol("parity_$(k)")), eachindex(angles))
        for k in eachindex(angles)
            push!(pvals, expectation_from_counts(x_op, _lookup_counts(counts_map, Symbol("parity_$(k)")); shots=shots))
        end
        coh = _fit_parity_amplitude(nz, angles, pvals)
    else
        coh = expectation_from_counts(x_op, _lookup_counts(counts_map, :x_basis); shots=shots)
        empty!(angles)
    end
    fid = (pop + coh) / 2.0

    ro = nothing
    score = fid
    if _has_counts(counts_map, :allzero) && _has_counts(counts_map, :allone)
        wg, wr = Float64(w_ghz), Float64(w_ro)
        (0.0 <= wg <= 1.0 && 0.0 <= wr <= 1.0 && abs(wg + wr - 1.0) <= 1e-9) ||
            throw(ArgumentError("w_ghz and w_ro must be in [0, 1] and sum to 1, got ($wg, $wr)"))
        ro = readout_fidelity(
            _lookup_counts(counts_map, :allzero),
            _lookup_counts(counts_map, :allone);
            shots=shots,
        )
        score = wg * fid + wr * ro
    end
    return GHZScore(pop, coh, fid, ro, score, angles, pvals)
end

# ---------------------------------------------------------------------------
# Candidate ranking
# ---------------------------------------------------------------------------

"""
    ChainBenchmarkResult

Scored candidate chain/ring benchmark record storing both 1-based internal
indices (`chain`) and hardware physical qubit IDs (`physical_chain`).
"""
struct ChainBenchmarkResult
    chip::String
    chain::Vector{Int}
    physical_chain::Vector{Int}
    shots::Int
    score::Float64
    detail::Union{StabilizerScore,GHZScore,Nothing}
end

function ChainBenchmarkResult(
    chip::AbstractString,
    topo::TopologySnapshot,
    chain::AbstractVector{<:Integer},
    shots::Integer,
    score::Real;
    detail::Union{StabilizerScore,GHZScore,Nothing}=nothing,
)
    c = Int[Int(q) for q in chain]
    return ChainBenchmarkResult(String(chip), c, to_physical(topo, c), Int(shots), Float64(score), detail)
end

"""
    rank_chains(results::AbstractVector{ChainBenchmarkResult}) -> Vector{ChainBenchmarkResult}

Return a new vector sorted deterministically by descending `score`, breaking
ties by `(chip, chain)`.
"""
function rank_chains(results::AbstractVector{ChainBenchmarkResult})::Vector{ChainBenchmarkResult}
    isempty(results) && throw(ArgumentError("cannot rank an empty list of ChainBenchmarkResult"))
    return sort(collect(results); by=r -> (-r.score, r.chip, r.chain))
end
