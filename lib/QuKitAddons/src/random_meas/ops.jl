# Pure-Julia operator builders for randomized measurement invariants.
#
# Basis convention (matches HistData / Shadow):
# bit i-1 (0-based) of the basis index (0..2^N-1) corresponds to qubit i (1-based).

export create_reflect_op, create_adjacent_swap_op, create_unitary_part_reversal_op

"""Build a dense permutation matrix swapping pairs `pairs` of 1-based qubit indices."""
function _pair_swap_matrix(n::Int, pairs::Vector{Tuple{Int,Int}})::Matrix{ComplexF64}
    dim = 1 << n
    M = zeros(ComplexF64, dim, dim)
    @inbounds for s in 0:(dim - 1)
        t = s
        for (a, b) in pairs
            ba = (s >> (a - 1)) & 1
            bb = (s >> (b - 1)) & 1
            if ba != bb
                t ⊻= (1 << (a - 1)) | (1 << (b - 1))
            end
        end
        M[t + 1, s + 1] = 1.0
    end
    return M
end

"""
    create_reflect_op(n::Integer) -> Matrix{ComplexF64}
    create_reflect_op(site_indices::AbstractVector) -> Matrix{ComplexF64}

Construct the spatial reflection SWAP operator exchanging site `i` and site `n - i + 1`.
Requires even `n`.
"""
function create_reflect_op(n::Integer)::Matrix{ComplexF64}
    nb = Int(n)
    @assert iseven(nb) "bitsnum must be even"
    pairs = [(i, nb - i + 1) for i in 1:(nb ÷ 2)]
    return _pair_swap_matrix(nb, pairs)
end

create_reflect_op(site_indices::AbstractVector) = create_reflect_op(length(site_indices))

"""
    create_adjacent_swap_op(n::Integer) -> Matrix{ComplexF64}
    create_adjacent_swap_op(site_indices::AbstractVector) -> Matrix{ComplexF64}

Construct the adjacent-pair SWAP operator exchanging `(1, 2), (3, 4), ..., (n-1, n)`.
Requires even `n`.
"""
function create_adjacent_swap_op(n::Integer)::Matrix{ComplexF64}
    nb = Int(n)
    @assert iseven(nb) "bitsnum must be even"
    pairs = [(2i - 1, 2i) for i in 1:(nb ÷ 2)]
    return _pair_swap_matrix(nb, pairs)
end

create_adjacent_swap_op(site_indices::AbstractVector) = create_adjacent_swap_op(length(site_indices))

"""
    create_unitary_part_reversal_op(part1, n::Integer; op_type="Matrix") -> Matrix{ComplexF64}
    create_unitary_part_reversal_op(part1, site_indices::AbstractVector; op_type="Matrix") -> Matrix{ComplexF64}

Construct the unitary part of partial time reversal, `⊗_{i ∈ part1} Y_i`,
as a dense `(2^n, 2^n)` matrix in the `Shadow` bit ordering (bit `i-1` = qubit `i`).
"""
function create_unitary_part_reversal_op(
    part1::AbstractVector{<:Integer},
    n::Integer;
    op_type::AbstractString="Matrix",
)::Matrix{ComplexF64}
    nb = Int(n)
    @assert all(i -> 1 <= i <= nb, part1) "part1 index out of range"
    op_type in ("Matrix", "dense") || error("unsupported op_type: $op_type (pure-Julia backend supports \"Matrix\")")
    Y = ComplexF64[0 -im; im 0]
    I2 = ComplexF64[1 0; 0 1]
    inset = Set(Int.(part1))
    # Bit 0 (qubit 1) is the fastest-varying index in column-major order,
    # so kron builds from qubit nb down to qubit 1.
    M = ComplexF64[1;;]
    for i in nb:-1:1
        M = kron(M, i in inset ? Y : I2)
    end
    return M
end

function create_unitary_part_reversal_op(
    part1::AbstractVector{<:Integer},
    site_indices::AbstractVector;
    op_type::AbstractString="Matrix",
)
    return create_unitary_part_reversal_op(part1, length(site_indices); op_type=op_type)
end
