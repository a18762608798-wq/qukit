export PauliString, PauliSum, weight, support, commutes, qwc_commutes, pauli_mul

const _PAULI_PHASES = (
    Complex{Int8}(1, 0),
    Complex{Int8}(0, 1),
    Complex{Int8}(-1, 0),
    Complex{Int8}(0, -1),
)

@inline _nwords(nqubits::Int) = nqubits == 0 ? 0 : ((nqubits - 1) >>> 6) + 1

function _validate_masks(nqubits::Int, xmask::NTuple{W,UInt64}, zmask::NTuple{W,UInt64}) where {W}
    nqubits >= 0 || throw(ArgumentError("nqubits must be non-negative, got $nqubits"))
    expected = _nwords(nqubits)
    W == expected || throw(ArgumentError("expected $expected UInt64 word(s) for $nqubits qubits, got $W"))
    if nqubits > 0
        rem = nqubits & 63
        if rem != 0
            valid = (UInt64(1) << rem) - UInt64(1)
            @inbounds if (xmask[W] & ~valid) != 0 || (zmask[W] & ~valid) != 0
                throw(ArgumentError("unused high bits in final mask word must be zero for $nqubits qubits"))
            end
        end
    end
    return nothing
end

"""
    PauliString{W}(nqubits::Int, xmask::NTuple{W,UInt64}, zmask::NTuple{W,UInt64})
    PauliString(s::AbstractString)

Immutable symplectic representation of an `nqubits`-qubit Pauli string using `W`
`UInt64` words for the X and Z bitmasks.

For string construction, the leftmost character corresponds to qubit `1` and the
rightmost character corresponds to qubit `nqubits` (big-endian). Only uppercase
`'I'`, `'X'`, `'Y'`, and `'Z'` are accepted.
"""
struct PauliString{W}
    nqubits::Int
    xmask::NTuple{W,UInt64}
    zmask::NTuple{W,UInt64}

    function PauliString{W}(nqubits::Int, xmask::NTuple{W,UInt64}, zmask::NTuple{W,UInt64}) where {W}
        _validate_masks(nqubits, xmask, zmask)
        return new{W}(nqubits, xmask, zmask)
    end
end

function PauliString(nqubits::Integer, xmask::NTuple{W,UInt64}, zmask::NTuple{W,UInt64}) where {W}
    return PauliString{W}(Int(nqubits), xmask, zmask)
end

function PauliString(s::AbstractString)
    n = length(s)
    nw = _nwords(n)
    if nw == 0
        return PauliString{0}(0, (), ())
    elseif nw == 1
        x = UInt64(0)
        z = UInt64(0)
        q = 1
        for c in s
            bit = UInt64(1) << (q - 1)
            if c === 'I'
            elseif c === 'X'
                x |= bit
            elseif c === 'Y'
                x |= bit
                z |= bit
            elseif c === 'Z'
                z |= bit
            else
                throw(ArgumentError("invalid Pauli character $(repr(c)) at qubit $q; expected one of 'I', 'X', 'Y', 'Z'"))
            end
            q += 1
        end
        return PauliString{1}(n, (x,), (z,))
    else
        xwords = zeros(UInt64, nw)
        zwords = zeros(UInt64, nw)
        q = 1
        for c in s
            w = ((q - 1) >>> 6) + 1
            bit = UInt64(1) << ((q - 1) & 63)
            if c === 'I'
            elseif c === 'X'
                @inbounds xwords[w] |= bit
            elseif c === 'Y'
                @inbounds xwords[w] |= bit
                @inbounds zwords[w] |= bit
            elseif c === 'Z'
                @inbounds zwords[w] |= bit
            else
                throw(ArgumentError("invalid Pauli character $(repr(c)) at qubit $q; expected one of 'I', 'X', 'Y', 'Z'"))
            end
            q += 1
        end
        return PauliString{nw}(n, Tuple(xwords), Tuple(zwords))
    end
end

@inline function _check_same_qubits(a::PauliString, b::PauliString)
    a.nqubits == b.nqubits || throw(DimensionMismatch(
        "PauliStrings must act on the same number of qubits, got $(a.nqubits) and $(b.nqubits)",
    ))
    return nothing
end

Base.length(p::PauliString) = p.nqubits
Base.firstindex(::PauliString) = 1
Base.lastindex(p::PauliString) = p.nqubits
Base.eachindex(p::PauliString) = Base.OneTo(p.nqubits)

function Base.getindex(p::PauliString{W}, q::Integer) where {W}
    (1 <= q <= p.nqubits) || throw(BoundsError(p, q))
    qi = Int(q)
    w = ((qi - 1) >>> 6) + 1
    b = (qi - 1) & 63
    @inbounds x = (p.xmask[w] >>> b) & UInt64(1)
    @inbounds z = (p.zmask[w] >>> b) & UInt64(1)
    if x == 0
        return z == 0 ? 'I' : 'Z'
    else
        return z == 0 ? 'X' : 'Y'
    end
end

function Base.String(p::PauliString{W}) where {W}
    n = p.nqubits
    n == 0 && return ""
    bytes = Vector{UInt8}(undef, n)
    @inbounds for q in 1:n
        bytes[q] = UInt8(p[q])
    end
    return String(bytes)
end

Base.:(==)(a::PauliString, b::PauliString) = a.nqubits == b.nqubits && a.xmask == b.xmask && a.zmask == b.zmask
Base.hash(p::PauliString, h::UInt) = hash(p.zmask, hash(p.xmask, hash(p.nqubits, hash(:PauliString, h))))

function Base.show(io::IO, p::PauliString)
    print(io, "PauliString(\"", String(p), "\")")
end

"""
    weight(p::PauliString) -> Int

Return the number of non-identity single-qubit Pauli factors in `p`.
"""
function weight(p::PauliString{W}) where {W}
    total = 0
    @inbounds for i in 1:W
        total += count_ones(p.xmask[i] | p.zmask[i])
    end
    return total
end

"""
    support(p::PauliString) -> Vector{Int}

Return the sorted 1-based qubit indices where `p` is non-identity.
"""
function support(p::PauliString{W}) where {W}
    out = Int[]
    sizehint!(out, weight(p))
    @inbounds for i in 1:W
        m = p.xmask[i] | p.zmask[i]
        base = (i - 1) << 6
        while m != 0
            b = trailing_zeros(m)
            push!(out, base + b + 1)
            m &= m - UInt64(1)
        end
    end
    return out
end

"""
    commutes(a::PauliString, b::PauliString) -> Bool

Return `true` if `a` and `b` commute globally (`ab == ba`).
"""
function commutes(a::PauliString{W}, b::PauliString{W}) where {W}
    _check_same_qubits(a, b)
    parity = 0
    @inbounds for i in 1:W
        parity ⊻= count_ones((a.xmask[i] & b.zmask[i]) ⊻ (a.zmask[i] & b.xmask[i])) & 1
    end
    return parity == 0
end
commutes(a::PauliString, b::PauliString) = _check_same_qubits(a, b)

"""
    qwc_commutes(a::PauliString, b::PauliString) -> Bool

Return `true` if `a` and `b` commute qubit-wise on every qubit.
"""
function qwc_commutes(a::PauliString{W}, b::PauliString{W}) where {W}
    _check_same_qubits(a, b)
    @inbounds for i in 1:W
        if ((a.xmask[i] & b.zmask[i]) ⊻ (a.zmask[i] & b.xmask[i])) != 0
            return false
        end
    end
    return true
end
qwc_commutes(a::PauliString, b::PauliString) = _check_same_qubits(a, b)

"""
    pauli_mul(a::PauliString, b::PauliString) -> Tuple{Complex{Int8}, PauliString}

Multiply two Pauli strings `a` and `b` and return `(phase, product)` where
`phase` is an exact value in `{1, im, -1, -im}` stored as `Complex{Int8}`.
"""
function pauli_mul(a::PauliString{W}, b::PauliString{W}) where {W}
    _check_same_qubits(a, b)
    phase_exp = 0
    @inbounds for i in 1:W
        x1 = a.xmask[i]
        z1 = a.zmask[i]
        x2 = b.xmask[i]
        z2 = b.zmask[i]
        x3 = x1 ⊻ x2
        z3 = z1 ⊻ z2
        # P(x, z) = i^(x*z) X^x Z^z, so P(x1, z1) P(x2, z2) = i^(x1*z1 + x2*z2 + 2*z1*x2 - x3*z3) P(x3, z3)
        delta = count_ones(x1 & z1) + count_ones(x2 & z2) + 2 * count_ones(z1 & x2) - count_ones(x3 & z3)
        phase_exp = (phase_exp + delta) & 3
    end
    xmask = ntuple(i -> @inbounds(a.xmask[i] ⊻ b.xmask[i]), Val(W))
    zmask = ntuple(i -> @inbounds(a.zmask[i] ⊻ b.zmask[i]), Val(W))
    return (_PAULI_PHASES[phase_exp + 1], PauliString{W}(a.nqubits, xmask, zmask))
end
pauli_mul(a::PauliString, b::PauliString) = _check_same_qubits(a, b)

"""
    PauliSum{W,T<:Number}

Columnar representation of a linear combination of `nqubits`-qubit Pauli strings.
Stores parallel vectors `terms::Vector{PauliString{W}}` and `coeffs::Vector{T}`.
Iterating over a `PauliSum` yields `(term, coeff)` tuples.
"""
struct PauliSum{W,T<:Number}
    nqubits::Int
    terms::Vector{PauliString{W}}
    coeffs::Vector{T}

    function PauliSum{W,T}(nqubits::Int, terms::Vector{PauliString{W}}, coeffs::Vector{T}) where {W,T<:Number}
        nqubits >= 0 || throw(ArgumentError("nqubits must be non-negative, got $nqubits"))
        expected = _nwords(nqubits)
        W == expected || throw(ArgumentError("expected $expected UInt64 word(s) for $nqubits qubits, got $W"))
        length(terms) == length(coeffs) || throw(DimensionMismatch(
            "terms and coeffs must have the same length, got $(length(terms)) and $(length(coeffs))",
        ))
        for (i, t) in enumerate(terms)
            t.nqubits == nqubits || throw(DimensionMismatch(
                "term $i has $(t.nqubits) qubits, expected $nqubits",
            ))
        end
        return new{W,T}(nqubits, terms, coeffs)
    end
end

function _build_pauli_sum(
    nqubits::Int,
    raw_terms::AbstractVector{<:PauliString},
    raw_coeffs::AbstractVector{T},
) where {T<:Number}
    nqubits >= 0 || throw(ArgumentError("nqubits must be non-negative, got $nqubits"))
    length(raw_terms) == length(raw_coeffs) || throw(DimensionMismatch(
        "terms and coeffs must have the same length, got $(length(raw_terms)) and $(length(raw_coeffs))",
    ))
    nw = _nwords(nqubits)
    terms = PauliString{nw}[]
    coeffs = T[]
    index_map = Dict{PauliString{nw},Int}()
    for (i, t) in enumerate(raw_terms)
        t.nqubits == nqubits || throw(DimensionMismatch(
            "term $i has $(t.nqubits) qubits, expected $nqubits",
        ))
        c = raw_coeffs[i]
        iszero(c) && continue
        ts = t::PauliString{nw}
        idx = get(index_map, ts, 0)
        if idx == 0
            push!(terms, ts)
            push!(coeffs, c)
            index_map[ts] = length(terms)
        else
            coeffs[idx] += c
        end
    end
    write_idx = 0
    @inbounds for read_idx in eachindex(terms)
        c = coeffs[read_idx]
        if !iszero(c)
            write_idx += 1
            if write_idx != read_idx
                terms[write_idx] = terms[read_idx]
                coeffs[write_idx] = c
            end
        end
    end
    resize!(terms, write_idx)
    resize!(coeffs, write_idx)
    return PauliSum{nw,T}(nqubits, terms, coeffs)
end

function PauliSum(nqubits::Integer, ::Type{T}=ComplexF64) where {T<:Number}
    n = Int(nqubits)
    n >= 0 || throw(ArgumentError("nqubits must be non-negative, got $n"))
    nw = _nwords(n)
    return PauliSum{nw,T}(n, PauliString{nw}[], T[])
end

function PauliSum(
    nqubits::Integer,
    terms::AbstractVector{<:PauliString},
    coeffs::AbstractVector{T},
) where {T<:Number}
    return _build_pauli_sum(Int(nqubits), terms, coeffs)
end

function PauliSum(
    nqubits::Integer,
    terms::AbstractVector{<:AbstractString},
    coeffs::AbstractVector{T},
) where {T<:Number}
    n = Int(nqubits)
    n >= 0 || throw(ArgumentError("nqubits must be non-negative, got $n"))
    length(terms) == length(coeffs) || throw(DimensionMismatch(
        "terms and coeffs must have the same length, got $(length(terms)) and $(length(coeffs))",
    ))
    parsed = Vector{PauliString{_nwords(n)}}(undef, length(terms))
    for (i, s) in enumerate(terms)
        length(s) == n || throw(DimensionMismatch(
            "term $i has $(length(s)) qubits, expected $n",
        ))
        parsed[i] = PauliString(s)
    end
    return _build_pauli_sum(n, parsed, coeffs)
end

function PauliSum(
    terms::AbstractVector{<:PauliString},
    coeffs::AbstractVector{T},
) where {T<:Number}
    length(terms) == length(coeffs) || throw(DimensionMismatch(
        "terms and coeffs must have the same length, got $(length(terms)) and $(length(coeffs))",
    ))
    isempty(terms) && throw(ArgumentError(
        "cannot infer nqubits from empty terms; pass nqubits explicitly via PauliSum(nqubits, terms, coeffs)",
    ))
    return _build_pauli_sum(first(terms).nqubits, terms, coeffs)
end

function PauliSum(
    terms::AbstractVector{<:AbstractString},
    coeffs::AbstractVector{T},
) where {T<:Number}
    length(terms) == length(coeffs) || throw(DimensionMismatch(
        "terms and coeffs must have the same length, got $(length(terms)) and $(length(coeffs))",
    ))
    isempty(terms) && throw(ArgumentError(
        "cannot infer nqubits from empty terms; pass nqubits explicitly via PauliSum(nqubits, terms, coeffs)",
    ))
    return PauliSum(length(first(terms)), terms, coeffs)
end

Base.length(s::PauliSum) = length(s.terms)
Base.isempty(s::PauliSum) = isempty(s.terms)
Base.eltype(::Type{PauliSum{W,T}}) where {W,T} = Tuple{PauliString{W},T}
Base.IteratorSize(::Type{<:PauliSum}) = Base.HasLength()
Base.IteratorEltype(::Type{<:PauliSum}) = Base.HasEltype()

function Base.iterate(s::PauliSum, i::Int=1)
    i > length(s.terms) && return nothing
    return ((@inbounds(s.terms[i]), @inbounds(s.coeffs[i])), i + 1)
end

function _to_term_dict(s::PauliSum{W,T}) where {W,T}
    d = Dict{PauliString{W},T}()
    for (p, c) in s
        iszero(c) && continue
        if haskey(d, p)
            nc = d[p] + c
            if iszero(nc)
                delete!(d, p)
            else
                d[p] = nc
            end
        else
            d[p] = c
        end
    end
    return d
end

function Base.:(==)(a::PauliSum, b::PauliSum)
    a.nqubits == b.nqubits || return false
    da = _to_term_dict(a)
    db = _to_term_dict(b)
    length(da) == length(db) || return false
    for (p, ca) in da
        haskey(db, p) || return false
        ca == db[p] || return false
    end
    return true
end

function Base.hash(s::PauliSum, h::UInt)
    acc = zero(UInt)
    for (p, c) in _to_term_dict(s)
        acc ⊻= hash((p, c))
    end
    return hash(acc, hash(s.nqubits, hash(:PauliSum, h)))
end

function Base.show(io::IO, s::PauliSum{W,T}) where {W,T}
    print(io, "PauliSum{", W, ",", T, "}(nqubits=", s.nqubits, ", nterms=", length(s.terms), ")")
end

function Base.show(io::IO, ::MIME"text/plain", s::PauliSum{W,T}) where {W,T}
    print(io, "PauliSum{", W, ",", T, "}(nqubits=", s.nqubits, ", nterms=", length(s.terms), ")")
    max_show = 20
    n = length(s.terms)
    for i in 1:min(n, max_show)
        print(io, "\n  ", s.coeffs[i], " * ", String(s.terms[i]))
    end
    if n > max_show
        print(io, "\n  … (", n - max_show, " more terms)")
    end
end
