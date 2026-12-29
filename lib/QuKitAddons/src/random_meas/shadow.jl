# Pure-Julia dense classical Shadow type and algebra (no ITensors dependency).
#
# Basis convention (matches HistData / HistGroup / ops.jl):
# For basis index s in 0:(2^N - 1), bit i-1 ((s >> (i - 1)) & 1) is qubit i (1-based).
# `Shadow.rho` is a (2^N, 2^N) ComplexF64 matrix with entries rho[ket + 1, bra + 1].

export Shadow, get_dense_shadows, get_trace_product, partial_transpose,
       modified_get_calibration_vector

"""Pure-Julia dense classical shadow operator `(2^N × 2^N)` for `N` qubits."""
struct Shadow
    rho::Matrix{ComplexF64}
    N::Int
    function Shadow(rho::AbstractMatrix{<:Number}, N::Integer)
        nb = Int(N)
        dim = 1 << nb
        @assert size(rho) == (dim, dim) "shadow matrix must have size ($dim, $dim)"
        new(Matrix{ComplexF64}(rho), nb)
    end
end

"""Apply the single-qubit diagonal mixing `2 * H_i` along qubit `i` (1-based) in-place."""
function _apply_hamming_mix!(P::Vector{ComplexF64}, i::Int, G_i::Float64)
    denom = 2.0 * G_i - 1.0
    @assert !iszero(denom) "calibration factor G[$i]=$G_i makes 2G-1 zero"
    α = 3.0 / denom
    β = (G_i - 2.0) / denom
    d = α + β
    step = 1 << (i - 1)
    len = length(P)
    @inbounds for base in 0:(2 * step):(len - 1)
        for off in 0:(step - 1)
            i0 = base + off + 1
            i1 = i0 + step
            p0 = P[i0]
            p1 = P[i1]
            P[i0] = d * p0 + β * p1
            P[i1] = β * p0 + d * p1
        end
    end
    return P
end

"""Apply local conjugation `rho ← U† * rho * U` on qubit `i` (1-based) in-place."""
function _apply_local_conj!(rho::Matrix{ComplexF64}, U::AbstractMatrix{ComplexF64}, i::Int)
    dim = size(rho, 1)
    step = 1 << (i - 1)
    u11, u12, u21, u22 = U[1, 1], U[1, 2], U[2, 1], U[2, 2]
    v11, v12, v21, v22 = conj(u11), conj(u21), conj(u12), conj(u22) # U'

    # Left multiply rows by U'
    @inbounds for c in 1:dim
        for base in 0:(2 * step):(dim - 1)
            for off in 0:(step - 1)
                r0 = base + off + 1
                r1 = r0 + step
                a = rho[r0, c]
                b = rho[r1, c]
                rho[r0, c] = v11 * a + v12 * b
                rho[r1, c] = v21 * a + v22 * b
            end
        end
    end

    # Right multiply cols by U
    @inbounds for base in 0:(2 * step):(dim - 1)
        for off in 0:(step - 1)
            c0 = base + off + 1
            c1 = c0 + step
            for r in 1:dim
                a = rho[r, c0]
                b = rho[r, c1]
                rho[r, c0] = a * u11 + b * u21
                rho[r, c1] = a * u12 + b * u22
            end
        end
    end
    return rho
end

"""
    Shadow(d::HistData, U::AbstractVector{<:AbstractMatrix}, G=ones(Float64, d.n)) -> Shadow

Construct the setting-averaged classical shadow density matrix
`ρ̂ = ∑_k (w_k / nm) ⊗_i (α_i U_i† |b_i⟩⟨b_i| U_i + β_i I)`
from a single setting's `HistData`, local measurement unitaries `U`, and
readout calibration vector `G`.
"""
function Shadow(
    d::HistData,
    U::AbstractVector{<:AbstractMatrix},
    G::AbstractVector{<:Real}=ones(Float64, d.n),
)
    N = d.n
    @assert length(U) == N && length(G) == N "U and G lengths must equal N=$N"
    dim = 1 << N
    P = zeros(ComplexF64, dim)
    inv_nm = 1.0 / d.nm
    @inbounds for (k, w) in zip(d.keys, d.counts)
        P[Int(k) + 1] = w * inv_nm
    end
    for i in 1:N
        _apply_hamming_mix!(P, i, Float64(G[i]))
    end
    rho = zeros(ComplexF64, dim, dim)
    @inbounds for idx in 1:dim
        rho[idx, idx] = P[idx]
    end
    for i in 1:N
        _apply_local_conj!(rho, ComplexF64.(U[i]), i)
    end
    return Shadow(rho, N)
end

# Compat overload accepting (and ignoring) an ITensors-style site_indices vector.
function Shadow(
    d::HistData,
    U::AbstractVector{<:AbstractMatrix},
    ::AbstractVector,
    G::AbstractVector{<:Real}=ones(Float64, d.n),
)
    return Shadow(d, U, G)
end

"""
    get_dense_shadows(h::HistGroup; G=ones(Float64, h.N)) -> Vector{Shadow}
    get_dense_shadows(h::HistGroup, site_indices::AbstractVector; G=ones(Float64, h.N)) -> Vector{Shadow}

Construct one setting-averaged dense `Shadow` per random-measurement setting in `h`.
"""
function get_dense_shadows(
    h::HistGroup;
    G::AbstractVector{<:Real}=ones(Float64, h.N),
)::Vector{Shadow}
    @assert length(G) == h.N "G length must equal N=$(h.N)"
    G_f = Float64.(G)
    out = Vector{Shadow}(undef, h.NU)
    Threads.@threads for s in 1:h.NU
        U = [@view h.settings[s, j, :, :] for j in 1:h.N]
        out[s] = Shadow(h.measurements[s], U, G_f)
    end
    return out
end

function get_dense_shadows(
    h::HistGroup,
    ::AbstractVector;
    G::AbstractVector{<:Real}=ones(Float64, h.N),
)::Vector{Shadow}
    return get_dense_shadows(h; G=G)
end

"""Fast `Tr(A * B)` in `O(4^N)` without allocating a matrix product."""
@inline function _tr_prod2(A::AbstractMatrix{ComplexF64}, B::AbstractMatrix{ComplexF64})::ComplexF64
    dim = size(A, 1)
    acc = zero(ComplexF64)
    @inbounds for j in 1:dim
        for i in 1:dim
            acc += A[i, j] * B[j, i]
        end
    end
    return acc
end

"""Product of two shadows."""
function multiply(s1::Shadow, s2::Shadow)::Shadow
    @assert s1.N == s2.N "qubit counts must match"
    return Shadow(s1.rho * s2.rho, s1.N)
end

"""Trace of a shadow `Tr[ρ̂]`."""
trace(s::Shadow)::ComplexF64 = tr(s.rho)

"""Expectation value `Tr[O * ρ̂]` for a dense operator matrix `O`."""
function get_expect_shadow(O::AbstractMatrix{<:Number}, s::Shadow)::ComplexF64
    dim = 1 << s.N
    @assert size(O) == (dim, dim) "operator size must be ($dim, $dim)"
    return _tr_prod2(ComplexF64.(O), s.rho)
end

"""
    get_trace_product(shadows::Shadow...; O=nothing) -> ComplexF64

Compute `Tr(ρ̂₁ ρ̂₂ ... ρ̂ₖ)` or `Tr(O ρ̂₁ ρ̂₂ ... ρ̂ₖ)` when `O` is provided.
"""
function get_trace_product(
    shadows::Shadow...;
    O::Union{Nothing,AbstractMatrix}=nothing,
)::ComplexF64
    @assert !isempty(shadows) "at least one shadow is required"
    n = shadows[1].N
    for sh in shadows
        @assert sh.N == n "all shadows must have the same qubit count"
    end
    k = length(shadows)
    if k == 1
        return isnothing(O) ? tr(shadows[1].rho) : get_expect_shadow(O, shadows[1])
    elseif k == 2 && isnothing(O)
        return _tr_prod2(shadows[1].rho, shadows[2].rho)
    end
    prod_mat = copy(shadows[1].rho)
    for i in 2:k
        prod_mat = prod_mat * shadows[i].rho
    end
    return isnothing(O) ? tr(prod_mat) : _tr_prod2(ComplexF64.(O), prod_mat)
end

"""
    partial_transpose(shadow::Shadow, subsystem::AbstractVector{<:Integer}) -> Shadow

Return a new `Shadow` obtained by partially transposing `subsystem` (1-based qubit indices).
"""
function partial_transpose(shadow::Shadow, subsystem::AbstractVector{<:Integer})::Shadow
    N = shadow.N
    @assert all(i -> 1 <= i <= N, subsystem) "subsystem index out of range"
    @assert length(unique(subsystem)) == length(subsystem) "subsystem indices must be unique"
    mask = 0
    for i in subsystem
        mask |= 1 << (Int(i) - 1)
    end
    dim = 1 << N
    src = shadow.rho
    dst = similar(src)
    if iszero(mask)
        copyto!(dst, src)
        return Shadow(dst, N)
    end
    @inbounds for c in 0:(dim - 1)
        cm = c & mask
        c_rest = c & ~mask
        for r in 0:(dim - 1)
            rm = r & mask
            r_rest = r & ~mask
            nr = r_rest | cm
            nc = c_rest | rm
            dst[nr + 1, nc + 1] = src[r + 1, c + 1]
        end
    end
    return Shadow(dst, N)
end

"""
    modified_get_calibration_vector(tgroup::HistGroup; is_show_progress=false) -> Vector{Float64}

Estimate the per-qubit readout error mitigation vector `G` (Vitale et al., PRXQ 2025)
from a trivial (`|0...0⟩`) `HistGroup`.
"""
function modified_get_calibration_vector(
    tgroup::HistGroup;
    is_show_progress::Bool=false,
)::Vector{Float64}
    N = tgroup.N
    NU = tgroup.NU
    G_e = zeros(Float64, N)
    for i in 1:N
        acc = 0.0
        @inbounds for s_idx in 1:NU
            d = tgroup.measurements[s_idx]
            c0 = 0
            for (k, w) in zip(d.keys, d.counts)
                c0 += (hist_bit(k, i) == 0) * w
            end
            pm0 = c0 / d.nm
            pm1 = 1.0 - pm0
            pe0 = abs2(tgroup.settings[s_idx, i, 1, 1])
            pe1 = abs2(tgroup.settings[s_idx, i, 2, 1])
            cross_corr = pm0 * pe0 + pm1 * pe1
            self_corr = pe0^2 + pe1^2
            acc += 3.0 * (cross_corr - self_corr) / NU + 1.0 / NU
        end
        G_e[i] = acc
    end
    return G_e
end
