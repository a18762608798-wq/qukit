export group_gc, group_qwc, qwc_bases, diagonalize_gc, readout, allocate_shots,
       MeasurementPlan, measurement_plan, product_plan

function _partition(h, compatible)
    groups = Vector{Int}[]
    for i in eachindex(h.terms)
        j = findfirst(g -> all(k -> compatible(h.terms[i], h.terms[k]), g), groups)
        isnothing(j) ? push!(groups,[i]) : push!(groups[j],i)
    end
    groups
end

"""First-fit partition, with indices into the simplified PauliSum."""
group_qwc(h::PauliSum) = _partition(h, qwc_commutes)
group_gc(h::PauliSum) = _partition(h, commutes)

function qwc_bases(h::PauliSum{W}, groups=group_qwc(h)) where W
    bases = PauliString{W}[]
    for g in groups
        p = PauliString("I"^h.nqubits)
        for i in g
            t = h.terms[i]
            qwc_commutes(p,t) || throw(ArgumentError("incompatible local axes"))
            p = PauliString(h.nqubits, p.xmask .| t.xmask, p.zmask .| t.zmask)
        end
        push!(bases,p)
    end
    bases
end

# Conjugation of Hermitian Pauli strings. Track the sign separately from the masks.
struct _Row
    x::UInt64
    z::UInt64
    negative::Bool
end
_Row(p::PauliString{1}) = _Row(only(p.xmask),only(p.zmask),false)
_bit(q) = UInt64(1) << (q-1)
function _conjugate(r::_Row, op)
    x,z,neg = r.x,r.z,r.negative
    a = _bit(first(op.qubits))
    xa,za = !iszero(x&a),!iszero(z&a)
    if op.gate isa H
        flip = xa ⊻ za ? a : zero(a)
        return _Row(x ⊻ flip,z ⊻ flip,neg ⊻ (xa & za))
    elseif op.gate isa Sdg
        return _Row(x,z ⊻ (x&a),neg ⊻ (xa & !za))
    elseif op.gate isa CX
        b = _bit(last(op.qubits))
        xb,zb = !iszero(x&b),!iszero(z&b)
        return _Row(x ⊻ (xa ? b : zero(b)),z ⊻ (zb ? a : zero(a)),
                    neg ⊻ (xa & zb & (xb == za)))
    end
    throw(ArgumentError("readout expects H, Sdg and CX gates"))
end
_propagate(p,c) = foldl(_conjugate,c.ops;init=_Row(p))

"""Return (sign, mask) for a diagonal image in big-endian readout bit order, or nothing if not measured."""
function readout(c::Circuit,p::PauliString)
    n = length(p)
    c.nqubits == n || throw(DimensionMismatch("readout width"))
    1 <= n <= 64 || throw(ArgumentError("readout requires 1:64 qubits"))
    r = _propagate(p,c)
    iszero(r.x) ? (r.negative ? -1 : 1, bitreverse(r.z) >>> (64 - n)) : nothing
end

function _axis!(c,q,axis)
    axis == 'Y' && add!(c,Sdg(),q)
    axis in ('X','Y') && add!(c,H(),q)
    c
end
function _rotation(p)
    c = Circuit(length(p))
    for q in eachindex(p)
        _axis!(c,q,p[q])
    end
    c
end

"""Synthesize a simultaneous diagonalizer. Only row operations change the working generators."""
function diagonalize_gc(terms::AbstractVector{<:PauliString})
    isempty(terms) && throw(ArgumentError("empty group"))
    n = length(first(terms))
    1 <= n <= 64 || throw(ArgumentError("packed readout requires 1:64 qubits"))
    all(p -> length(p)==n,terms) || throw(DimensionMismatch("group width"))
    c = Circuit(n)
    rows = _Row.(terms)
    generators = Int[]
    for i in eachindex(rows)
        # After prior pivots were cleared, a dependent row is exactly zero.
        r = rows[i]
        occupied = r.x | r.z
        iszero(occupied) && continue
        push!(generators,i)
        start = length(c.ops)+1
        for q in 1:n
            !iszero(r.x & _bit(q)) && _axis!(c,q,iszero(r.z & _bit(q)) ? 'X' : 'Y')
        end
        k = trailing_zeros(occupied)+1
        for q in k+1:n
            !iszero(occupied & _bit(q)) && add!(c,CX(),q,k)
        end
        for j in i+1:length(rows)
            t = rows[j]
            for a in start:length(c.ops)
                t = _conjugate(t,c.ops[a])
            end
            iszero(t.x & _bit(k)) || throw(ArgumentError("noncommuting group"))
            # Replace by the product with Z_k if needed. Signs are recovered
            # from original terms by readout, never from these working rows.
            rows[j] = _Row(t.x,t.z & ~_bit(k),false)
        end
    end
    (;circuit=c,generators)
end

# Choose an unconstrained output axis using the conditional probability that
# all remaining free positions also match a target. No new CX is required.
function _fill_gc!(h,groups,cs)
    hits = [count(c -> !isnothing(readout(c,p)),cs) for p in h.terms]
    for (group,c) in zip(groups,cs)
        rows = [_propagate(p,c) for p in h.terms]
        used = foldl(|,(rows[i].z for i in group);init=zero(UInt64))
        alive = [iszero(r.x & used) for r in rows]
        hits .-= [iszero(r.x) for r in rows]
        free = ~used
        for q in 1:h.nqubits
            a = _bit(q)
            iszero(a & free) && continue
            free &= ~a
            scores = zeros(3)
            for (i,r) in enumerate(rows)
                alive[i] || continue
                idx = iszero(r.x & a) ? 1 : iszero(r.z & a) ? 2 : 3
                iszero((r.x|r.z)&a) && continue
                scores[idx] += 3.0^(-count_ones((r.x|r.z)&free))/(1+hits[i])^2
            end
            choice = argmax(scores)
            _axis!(c,q,"ZXY"[choice])
            for (i,r) in enumerate(rows)
                alive[i] &= iszero((choice==1 ? r.x : choice==2 ? r.z : r.x ⊻ r.z) & a)
            end
        end
        hits .+= alive
    end
    cs
end

"""Largest remainders allocation with positive counts for every requested setting."""
function allocate_shots(weights,budget::Integer)
    n = length(weights)
    budget >= n > 0 || throw(ArgumentError("at least one shot per basis required"))
    all(w -> isfinite(w) && w > 0,weights) || throw(ArgumentError("positive weights required"))
    w = Float64.(weights)
    quotas = budget .* (w ./ sum(w))
    a = max.(1,floor.(Int,quotas))
    while sum(a) > budget
        a[argmax(ifelse.(a .> 1, a .- quotas, -Inf))] -= 1
    end
    for i in sortperm(quotas .- a;rev=true)[1:budget-sum(a)]
        a[i] += 1
    end
    a
end

struct MeasurementPlan
    terms::Vector{PauliString{1}}
    rotations::Vector{Circuit}
    shots::Vector{Int}
    bases::Union{Nothing,Vector{PauliString{1}}}
    # A setting can also cover terms assigned to a different group.
    hits::Vector{Vector{Tuple{Int,Int,UInt64}}}
    assigned::Vector{Int}
end

function _plan(h,cs,shots,bases,groups=nothing)
    1 <= h.nqubits <= 64 || throw(ArgumentError("packed measurement requires 1:64 qubits"))
    length(cs)==length(shots) > 0 || throw(DimensionMismatch("one count per basis required"))
    all(s -> s isa Integer && s>0,shots) || throw(ArgumentError("positive integer shots required"))
    hits = [Tuple{Int,Int,UInt64}[] for _ in cs]
    assigned = zeros(Int,length(h))
    for (j,c) in enumerate(cs), (i,p) in enumerate(h.terms)
        if isnothing(bases)
            pair = readout(c,p)
            isnothing(pair) && continue
            sign,mask = pair
        else
            qwc_commutes(p,bases[j]) || continue
            sign,mask = 1, bitreverse(only(p.xmask) | only(p.zmask)) >>> (64 - h.nqubits)
        end
        push!(hits[j],(i,sign,mask))
        if isnothing(groups) ? iszero(assigned[i]) : i in groups[j]
            assigned[i] = j
        end
    end
    all(>(0),assigned) || throw(ArgumentError("plan leaves terms uncovered"))
    MeasurementPlan(copy(h.terms),cs,collect(Int,shots),bases,hits,assigned)
end
function product_plan(h::PauliSum,bases,shots;groups=nothing)
    all(p -> length(p)==h.nqubits && weight(p)==h.nqubits,bases) ||
        throw(ArgumentError("complete every local axis before planning"))
    _plan(h,_rotation.(bases),shots,collect(bases),groups)
end

"""Compile a full-coverage plan. All settings share exactly the requested budget."""
function measurement_plan(h::PauliSum, method::Symbol=:qwc; shots::Integer=1024,
                          fill_idle=true, num_bases=100, eta=0.9, rng=Random.default_rng())
    isempty(h) && throw(ArgumentError("empty observable"))
    if method === :gc
        groups = group_gc(h)
        cs = [diagonalize_gc(h.terms[g]).circuit for g in groups]
        fill_idle && _fill_gc!(h,groups,cs)
        return _plan(h,cs,allocate_shots(ones(length(cs)),shots),nothing,groups)
    elseif method === :derandomized
        bases,weights = derandomize_pauli(h,num_bases;eta)
        return product_plan(h,bases,allocate_shots(weights,shots))
    end
    method in (:qwc,:joint_qwc) || throw(ArgumentError("unknown measurement method"))
    groups = group_qwc(h)
    raw = qwc_bases(h,groups)
    bases = fill_idle ? fill_idle_bases(h,raw) : [PauliString(replace(String(p),'I'=>'Z')) for p in raw]
    if method === :joint_qwc
        bases,counts,_ = optimize_joint_qwc(h,bases,num_bases,shots;rng)
        return product_plan(h,bases,counts)
    end
    product_plan(h,bases,allocate_shots(ones(length(bases)),shots);groups)
end
