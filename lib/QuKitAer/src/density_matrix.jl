# Julia's column-major order puts the row bits before the column bits in vec(ρ).
function _conjugate!(rho, u, row_masks, column_masks)
    flat = vec(rho)
    _apply!(flat, u, row_masks)
    _apply!(flat, conj(u), column_masks)
    rho
end

# Build the 4×4 superoperator S = ∑ (K* ⊗ K) acting on vec(ρ_local).
function _superop1(u::SMatrix{2,2,Complex{F}}, errors) where {F}
    S = SMatrix{4,4,Complex{F}}(kron(conj(u), u))
    isnothing(errors) && return S
    for err in errors
        acc = zeros(SMatrix{4,4,Complex{F}})
        for k in err.kraus
            iszero(k) && continue
            km = SMatrix{2,2,Complex{F}}(k)
            acc = acc + SMatrix{4,4,Complex{F}}(kron(conj(km), km))
        end
        S = acc * S
    end
    return S
end

# Build the 16×16 superoperator S = (∏_e ∑ K* ⊗ K) * (U* ⊗ U) in CSR format.
function _superop2_csr(u::SMatrix{4,4,Complex{F}}, errors) where {F}
    S = Matrix{Complex{F}}(kron(conj(u), u))
    for err in errors
        acc = zeros(Complex{F}, 16, 16)
        for k in err.kraus
            iszero(k) && continue
            km = Matrix{Complex{F}}(k)
            acc .+= kron(conj(km), km)
        end
        S = acc * S
    end
    row_ptr = Vector{Int}(undef, 17)
    col_idx = Int[]
    vals = Complex{F}[]
    sizehint!(col_idx, 64)
    sizehint!(vals, 64)
    pos = 1
    @inbounds for r in 1:16
        row_ptr[r] = pos
        for c in 1:16
            v = S[r, c]
            if !iszero(v)
                push!(col_idx, c)
                push!(vals, v)
                pos += 1
            end
        end
    end
    row_ptr[17] = pos
    return row_ptr, col_idx, vals
end

@inline function _apply_superop1_block!(flat, S::SMatrix{4,4,Complex{F}}, rm::Int, cm::Int, i::Int) where {F}
    j = _insert(_insert(i, rm), cm) + 1
    @inbounds begin
        y = S * SVector(flat[j], flat[j + rm], flat[j + cm], flat[j + rm + cm])
        flat[j] = y[1]
        flat[j + rm] = y[2]
        flat[j + cm] = y[3]
        flat[j + rm + cm] = y[4]
    end
    nothing
end

function _apply_superop1!(flat::AbstractVector{Complex{F}}, S::SMatrix{4,4,Complex{F}}, rm::Int, cm::Int) where {F}
    blocks = length(flat) >> 2
    if blocks >= 16384 && Threads.nthreads() > 1
        Threads.@threads :static for i in 0:(blocks - 1)
            _apply_superop1_block!(flat, S, rm, cm, i)
        end
    else
        for i in 0:(blocks - 1)
            _apply_superop1_block!(flat, S, rm, cm, i)
        end
    end
    flat
end

@inline function _apply_superop2_block!(flat, row_ptr, col_idx, vals,
                                        m1::Int, m2::Int, m3::Int, m4::Int,
                                        offs::NTuple{16,Int}, i::Int)
    j = _insert(_insert(_insert(_insert(i, m1), m2), m3), m4) + 1
    @inbounds begin
        x = SVector(
            flat[j + offs[1]],  flat[j + offs[2]],  flat[j + offs[3]],  flat[j + offs[4]],
            flat[j + offs[5]],  flat[j + offs[6]],  flat[j + offs[7]],  flat[j + offs[8]],
            flat[j + offs[9]],  flat[j + offs[10]], flat[j + offs[11]], flat[j + offs[12]],
            flat[j + offs[13]], flat[j + offs[14]], flat[j + offs[15]], flat[j + offs[16]],
        )
        for r in 1:16
            acc = zero(eltype(flat))
            for idx in row_ptr[r]:(row_ptr[r + 1] - 1)
                acc += vals[idx] * x[col_idx[idx]]
            end
            flat[j + offs[r]] = acc
        end
    end
    nothing
end

function _apply_superop2!(flat::AbstractVector{Complex{F}},
                          row_ptr::Vector{Int}, col_idx::Vector{Int}, vals::Vector{Complex{F}},
                          ra::Int, rb::Int, ca::Int, cb::Int) where {F}
    m1, m2 = ra < rb ? (ra, rb) : (rb, ra)
    m3, m4 = ca < cb ? (ca, cb) : (cb, ca)
    offs = (
        0,            rb,           ra,           ra + rb,
        cb,           cb + rb,      cb + ra,      cb + ra + rb,
        ca,           ca + rb,      ca + ra,      ca + ra + rb,
        ca + cb,      ca + cb + rb, ca + cb + ra, ca + cb + ra + rb,
    )
    blocks = length(flat) >> 4
    if blocks >= 4096 && Threads.nthreads() > 1
        Threads.@threads :static for i in 0:(blocks - 1)
            _apply_superop2_block!(flat, row_ptr, col_idx, vals, m1, m2, m3, m4, offs, i)
        end
    else
        for i in 0:(blocks - 1)
            _apply_superop2_block!(flat, row_ptr, col_idx, vals, m1, m2, m3, m4, offs, i)
        end
    end
    flat
end

function _density_matrix(c, ::Type{F}, noise) where F
    n = c.nqubits
    n <= (8sizeof(Int)-2) ÷ 2 || throw(ArgumentError("density matrix size overflows Int"))
    noisy_gates = !isnothing(noise) && _has_gate_errors(noise)
    (1 << (2n)) <= Sys.total_memory() ÷ sizeof(Complex{F}) ||
        throw(ArgumentError("a dense $n-qubit density matrix exceeds host memory"))

    d = 1 << n
    rho = zeros(Complex{F}, d, d)
    rho[1, 1] = 1
    flat = vec(rho)

    # Fuse consecutive 1-qubit superoperators on the same qubit before touching memory.
    pending1 = Union{Nothing,SMatrix{4,4,Complex{F}}}[nothing for _ in 1:n]
    function flush_q!(q::Int)
        S = pending1[q]
        isnothing(S) && return nothing
        rm = 1 << (n - q)
        _apply_superop1!(flat, S, rm, rm << n)
        pending1[q] = nothing
        return nothing
    end

    # Cache 2-qubit superoperators by (gate, errors_object_id).
    cache2 = noisy_gates ? Dict{Tuple{Any,UInt},Tuple{Vector{Int},Vector{Int},Vector{Complex{F}}}}() : nothing

    for op in c.ops
        u, rows = _gate_args(op, F, n)
        errors = noisy_gates ? _gate_errors(noise, op) : nothing
        if length(rows) == 1
            q = op.qubits[1]
            S = _superop1(u, errors)
            prev = pending1[q]
            pending1[q] = isnothing(prev) ? S : S * prev
        else
            q1, q2 = op.qubits
            flush_q!(q1)
            flush_q!(q2)
            cols = map(mask -> mask << n, rows)
            if isnothing(errors) || isempty(errors)
                _conjugate!(rho, u, rows, cols)
            else
                key = (op.gate, objectid(errors))
                csr = get!(cache2, key) do
                    _superop2_csr(u, errors)
                end
                _apply_superop2!(flat, csr[1], csr[2], csr[3], rows[1], rows[2], cols[1], cols[2])
            end
        end
    end
    for q in 1:n
        flush_q!(q)
    end
    rho
end

function expectation(rho::AbstractMatrix{Complex{F}}, p::PauliString) where F
    d = size(rho,1)
    size(rho,2) == d && ispow2(d) && trailing_zeros(d) == p.nqubits ||
        throw(DimensionMismatch("observable width"))
    p.nqubits == 0 && return real(only(rho))
    x = Int(_reverse_bits(only(p.xmask), p.nqubits))
    z = Int(_reverse_bits(only(p.zmask), p.nqubits))
    factor = Complex{F}(im)^count_ones(x & z)
    total = zero(Complex{F})
    @inbounds for i in 0:d-1
        term = rho[i+1,(i ⊻ x)+1]
        total += isodd(count_ones(i & z)) ? -term : term
    end
    real(factor*total)
end
