@inline _reverse_bits(mask::UInt64, n::Int) = n == 0 ? zero(UInt64) : (bitreverse(mask) >>> (64 - n))

# Insert a zero bit at the bitmask position, reserving a gate operand.
@inline _insert(i, mask) = (i & (mask-1)) | ((i & -mask) << 1)

@inline function _apply_block!(v, u, masks::Tuple{Int}, i)
    m = masks[1]
    j = _insert(i,m) + 1
    @inbounds begin
        a,b = v[j],v[j+m]
        v[j] = u[1,1]*a + u[1,2]*b
        v[j+m] = u[2,1]*a + u[2,2]*b
    end
    nothing
end

@inline function _apply_block!(v, u, masks::Tuple{Int,Int}, i)
    a,b = masks
    j = _insert(_insert(i,min(a,b)),max(a,b)) + 1
    @inbounds begin
        y = u * SVector(v[j],v[j+b],v[j+a],v[j+a+b])
        v[j],v[j+b],v[j+a],v[j+a+b] = y[1],y[2],y[3],y[4]
    end
    nothing
end

function _gate_args(op::Instruction{N}, ::Type{F}, nqubits::Int) where {N,F}
    N in (1,2) || throw(ArgumentError("only one- and two-qubit gates are supported"))
    d = 1 << N
    u = SMatrix{d,d,Complex{F}}(gate_matrix(op.gate,F))
    u, map(q -> 1 << (nqubits - q), op.qubits)
end

function _apply!(v, u, masks)
    blocks = length(v) >> length(masks)
    if blocks >= 32768 && Threads.nthreads() > 1
        Threads.@threads :static for i in 0:blocks-1
            _apply_block!(v,u,masks,i)
        end
    else
        for i in 0:blocks-1
            _apply_block!(v,u,masks,i)
        end
    end
    v
end

# ---------------------------------------------------------------------------
# Gate fusion (big-endian sorted qubit blocks, up to max_k qubits per block)
# ---------------------------------------------------------------------------

struct _FusedBlock{F<:AbstractFloat}
    qubits::Vector{Int} # strictly ascending
    matrix::Matrix{Complex{F}}
end

# Combine two disjoint blocks into a single block on the union of their qubits.
function _tensor_merge(a::_FusedBlock{F}, b::_FusedBlock{F}) where {F}
    qs = sort!(vcat(a.qubits, b.qubits))
    k = length(qs)
    d = 1 << k
    pos_a = [findfirst(==(q), qs)::Int for q in a.qubits]
    pos_b = [findfirst(==(q), qs)::Int for q in b.qubits]
    shifts_a = [k - p for p in pos_a]
    shifts_b = [k - p for p in pos_b]
    idx_a = Vector{Int}(undef, d)
    idx_b = Vector{Int}(undef, d)
    @inbounds for x in 0:(d - 1)
        ia = 0
        for s in shifts_a
            ia = (ia << 1) | ((x >> s) & 1)
        end
        ib = 0
        for s in shifts_b
            ib = (ib << 1) | ((x >> s) & 1)
        end
        idx_a[x + 1] = ia + 1
        idx_b[x + 1] = ib + 1
    end
    M = Matrix{Complex{F}}(undef, d, d)
    Ma, Mb = a.matrix, b.matrix
    @inbounds for c in 1:d
        ca, cb = idx_a[c], idx_b[c]
        for r in 1:d
            M[r, c] = Ma[idx_a[r], ca] * Mb[idx_b[r], cb]
        end
    end
    return _FusedBlock{F}(qs, M)
end

# Expand a block onto a superset of qubits by tensoring with identities on the added qubits.
function _expand_block(a::_FusedBlock{F}, qs::Vector{Int}) where {F}
    length(qs) == length(a.qubits) && return a
    extra = Int[q for q in qs if !(q in a.qubits)]
    d_extra = 1 << length(extra)
    eye = Matrix{Complex{F}}(I, d_extra, d_extra)
    return _tensor_merge(a, _FusedBlock{F}(extra, eye))
end

# Left-multiply a 1- or 2-qubit gate onto every column of a block matrix.
function _left_mul_gate!(M::Matrix{Complex{F}}, qs::Vector{Int},
                         u::SMatrix{2,2,Complex{F}}, target::Tuple{Int}) where {F}
    k = length(qs)
    d = 1 << k
    p = findfirst(==(target[1]), qs)::Int
    m = 1 << (k - p)
    u11, u12, u21, u22 = u[1,1], u[1,2], u[2,1], u[2,2]
    @inbounds for col in 1:d
        for i in 0:((d >> 1) - 1)
            j = _insert(i, m) + 1
            a, b = M[j, col], M[j + m, col]
            M[j, col] = u11 * a + u12 * b
            M[j + m, col] = u21 * a + u22 * b
        end
    end
    return M
end

function _left_mul_gate!(M::Matrix{Complex{F}}, qs::Vector{Int},
                         u::SMatrix{4,4,Complex{F}}, targets::Tuple{Int,Int}) where {F}
    k = length(qs)
    d = 1 << k
    p1 = findfirst(==(targets[1]), qs)::Int
    p2 = findfirst(==(targets[2]), qs)::Int
    a = 1 << (k - p1)
    b = 1 << (k - p2)
    lo, hi = a < b ? (a, b) : (b, a)
    @inbounds for col in 1:d
        for i in 0:((d >> 2) - 1)
            j = _insert(_insert(i, lo), hi) + 1
            y = u * SVector(M[j, col], M[j + b, col], M[j + a, col], M[j + a + b, col])
            M[j, col] = y[1]
            M[j + b, col] = y[2]
            M[j + a, col] = y[3]
            M[j + a + b, col] = y[4]
        end
    end
    return M
end

function _make_block(op::Instruction{1}, ::Type{F}) where {F}
    u = Matrix{Complex{F}}(gate_matrix(op.gate, F))
    return _FusedBlock{F}([op.qubits[1]], u)
end

function _make_block(op::Instruction{2}, ::Type{F}) where {F}
    q1, q2 = op.qubits
    u = Matrix{Complex{F}}(gate_matrix(op.gate, F))
    if q1 > q2
        perm = (1, 3, 2, 4)
        u = u[collect(perm), collect(perm)]
        return _FusedBlock{F}([q2, q1], u)
    end
    return _FusedBlock{F}([q1, q2], u)
end

# Maintain the invariant that active blocks have pairwise disjoint qubit sets.
function _fuse_ops(ops::Vector{Instruction}, ::Type{F}, max_k::Int) where {F}
    active = _FusedBlock{F}[]
    out = _FusedBlock{F}[]
    sizehint!(out, length(ops))
    for op in ops
        qs_op = op.qubits
        hits = Int[]
        for (idx, blk) in enumerate(active)
            if any(q -> q in blk.qubits, qs_op)
                push!(hits, idx)
            end
        end
        if isempty(hits)
            push!(active, _make_block(op, F))
            continue
        end
        merged_qs = Int[q for q in qs_op]
        for h in hits
            for q in active[h].qubits
                q in merged_qs || push!(merged_qs, q)
            end
        end
        sort!(merged_qs)
        if length(merged_qs) <= max_k
            blk = active[hits[1]]
            for t in 2:length(hits)
                blk = _tensor_merge(blk, active[hits[t]])
            end
            blk = _expand_block(blk, merged_qs)
            u = SMatrix{1 << length(qs_op), 1 << length(qs_op), Complex{F}}(gate_matrix(op.gate, F))
            _left_mul_gate!(blk.matrix, blk.qubits, u, qs_op)
            # Remove merged blocks from highest index down, then append the fused block.
            for t in length(hits):-1:1
                deleteat!(active, hits[t])
            end
            push!(active, blk)
        else
            for h in hits
                push!(out, active[h])
            end
            for t in length(hits):-1:1
                deleteat!(active, hits[t])
            end
            push!(active, _make_block(op, F))
        end
    end
    append!(out, active)
    return out
end

@inline function _apply_k3_block!(v, u::SMatrix{8,8,Complex{F}},
                                  m1::Int, m2::Int, m3::Int,
                                  offs::NTuple{8,Int}, i::Int) where {F}
    j = _insert(_insert(_insert(i, m3), m2), m1) + 1
    @inbounds begin
        x = SVector(
            v[j + offs[1]], v[j + offs[2]], v[j + offs[3]], v[j + offs[4]],
            v[j + offs[5]], v[j + offs[6]], v[j + offs[7]], v[j + offs[8]],
        )
        y = u * x
        v[j + offs[1]] = y[1]; v[j + offs[2]] = y[2]
        v[j + offs[3]] = y[3]; v[j + offs[4]] = y[4]
        v[j + offs[5]] = y[5]; v[j + offs[6]] = y[6]
        v[j + offs[7]] = y[7]; v[j + offs[8]] = y[8]
    end
    nothing
end

function _apply_k3!(v::Vector{Complex{F}}, U::Matrix{Complex{F}},
                    m1::Int, m2::Int, m3::Int) where {F}
    u = SMatrix{8,8,Complex{F}}(U)
    offs = (0, m3, m2, m2 + m3, m1, m1 + m3, m1 + m2, m1 + m2 + m3)
    blocks = length(v) >> 3
    if blocks >= 8192 && Threads.nthreads() > 1
        Threads.@threads :static for i in 0:(blocks - 1)
            _apply_k3_block!(v, u, m1, m2, m3, offs, i)
        end
    else
        for i in 0:(blocks - 1)
            _apply_k3_block!(v, u, m1, m2, m3, offs, i)
        end
    end
    v
end

@inline function _apply_k4_block!(v, Ut::Matrix{Complex{F}},
                                  m1::Int, m2::Int, m3::Int, m4::Int,
                                  offs::NTuple{16,Int}, i::Int) where {F}
    j = _insert(_insert(_insert(_insert(i, m4), m3), m2), m1) + 1
    @inbounds begin
        x = SVector(
            v[j + offs[1]],  v[j + offs[2]],  v[j + offs[3]],  v[j + offs[4]],
            v[j + offs[5]],  v[j + offs[6]],  v[j + offs[7]],  v[j + offs[8]],
            v[j + offs[9]],  v[j + offs[10]], v[j + offs[11]], v[j + offs[12]],
            v[j + offs[13]], v[j + offs[14]], v[j + offs[15]], v[j + offs[16]],
        )
        for r in 1:16
            acc = zero(Complex{F})
            for c in 1:16
                acc += Ut[c, r] * x[c]
            end
            v[j + offs[r]] = acc
        end
    end
    nothing
end

function _apply_k4!(v::Vector{Complex{F}}, U::Matrix{Complex{F}},
                    m1::Int, m2::Int, m3::Int, m4::Int) where {F}
    Ut = Matrix{Complex{F}}(transpose(U))
    offs = (
        0,             m4,            m3,            m3 + m4,
        m2,            m2 + m4,       m2 + m3,       m2 + m3 + m4,
        m1,            m1 + m4,       m1 + m3,       m1 + m3 + m4,
        m1 + m2,       m1 + m2 + m4,  m1 + m2 + m3,  m1 + m2 + m3 + m4,
    )
    blocks = length(v) >> 4
    if blocks >= 4096 && Threads.nthreads() > 1
        Threads.@threads :static for i in 0:(blocks - 1)
            _apply_k4_block!(v, Ut, m1, m2, m3, m4, offs, i)
        end
    else
        for i in 0:(blocks - 1)
            _apply_k4_block!(v, Ut, m1, m2, m3, m4, offs, i)
        end
    end
    v
end

function _statevector(c, ::Type{F}) where F
    n = c.nqubits
    v = zeros(Complex{F}, 1 << n)
    v[1] = 1
    if n >= 12 && length(c.ops) >= 8
        fused = _fuse_ops(c.ops, F, min(4, n))
        for blk in fused
            k = length(blk.qubits)
            if k == 1
                m1 = 1 << (n - blk.qubits[1])
                _apply!(v, SMatrix{2,2,Complex{F}}(blk.matrix), (m1,))
            elseif k == 2
                m1 = 1 << (n - blk.qubits[1])
                m2 = 1 << (n - blk.qubits[2])
                _apply!(v, SMatrix{4,4,Complex{F}}(blk.matrix), (m1, m2))
            elseif k == 3
                m1 = 1 << (n - blk.qubits[1])
                m2 = 1 << (n - blk.qubits[2])
                m3 = 1 << (n - blk.qubits[3])
                _apply_k3!(v, blk.matrix, m1, m2, m3)
            else
                m1 = 1 << (n - blk.qubits[1])
                m2 = 1 << (n - blk.qubits[2])
                m3 = 1 << (n - blk.qubits[3])
                m4 = 1 << (n - blk.qubits[4])
                _apply_k4!(v, blk.matrix, m1, m2, m3, m4)
            end
        end
    else
        for op in c.ops
            _apply!(v, _gate_args(op, F, n)...)
        end
    end
    v
end

function expectation(v::AbstractVector{Complex{F}},p::PauliString) where F
    ispow2(length(v)) && trailing_zeros(length(v)) == p.nqubits ||
        throw(DimensionMismatch("observable width"))
    p.nqubits == 0 && return abs2(only(v))
    x = Int(_reverse_bits(only(p.xmask), p.nqubits))
    z = Int(_reverse_bits(only(p.zmask), p.nqubits))
    factor = Complex{F}(im)^count_ones(x & z)
    total = zero(Complex{F})
    @inbounds for i in 0:length(v)-1
        term = conj(v[(i ⊻ x)+1])*v[i+1]
        total += isodd(count_ones(i & z)) ? -term : term
    end
    real(factor*total)
end
