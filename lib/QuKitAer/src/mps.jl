export RightCanonicalMPS, mps_from_circuit, mps_to_statevector, expectation, max_bond_dim

"""
    RightCanonicalMPS{F}

An open-boundary matrix product state in qubit order `1:n`. Each site tensor has
axes `(left bond, physical index, right bond)`. With the physical and right axes
combined, every site after the first has orthonormal rows. The tensor constructor
checks dimensions and assumes the supplied tensors already have this form.
"""
struct RightCanonicalMPS{F<:AbstractFloat}
    tensors::Vector{Array{Complex{F},3}}

    function RightCanonicalMPS{F}(tensors::Vector{Array{Complex{F},3}}) where {F<:AbstractFloat}
        bond = 1
        for tensor in tensors
            size(tensor, 1) == bond || throw(DimensionMismatch("invalid left MPS bond"))
            size(tensor, 2) == 2 || throw(DimensionMismatch("MPS sites must have physical dimension 2"))
            bond = size(tensor, 3)
            bond > 0 || throw(DimensionMismatch("MPS bond dimensions must be positive"))
        end
        bond == 1 || throw(DimensionMismatch("the final MPS bond must have dimension 1"))
        return new{F}(tensors)
    end
end

RightCanonicalMPS(tensors::Vector{Array{Complex{F},3}}) where {F<:AbstractFloat} =
    RightCanonicalMPS{F}(tensors)

function _mps_apply_one(tensor, gate)
    left, _, right = size(tensor)
    physical_first = reshape(permutedims(tensor, (2, 1, 3)), 2, :)
    return permutedims(reshape(gate * physical_first, 2, left, right), (2, 1, 3))
end

# The first site carries a matrix unit |s><t| and the last site carries the
# corresponding 2×2 block of the gate. Interior sites propagate the term index.
function _mps_expand_two_sites!(tensors, gate, first, last)
    terms = Tuple{Int,Int,typeof(gate)}[]
    for t in 1:2, s in 1:2
        block = gate[(2s - 1):(2s), (2t - 1):(2t)]
        iszero(block) || push!(terms, (s, t, block))
    end
    nterms = length(terms)
    nterms > 0 || throw(ArgumentError("expected a nonzero two-qubit gate"))

    tensor = tensors[first]
    left, _, right = size(tensor)
    expanded = zeros(eltype(tensor), left, 2, nterms * right)
    for (term, (s, t, _)) in enumerate(terms)
        cols = ((term - 1) * right + 1):(term * right)
        @views expanded[:, s, cols] .= tensor[:, t, :]
    end
    tensors[first] = expanded

    for site in (first + 1):(last - 1)
        tensor = tensors[site]
        left, _, right = size(tensor)
        expanded = zeros(eltype(tensor), nterms * left, 2, nterms * right)
        for term in 1:nterms
            rows = ((term - 1) * left + 1):(term * left)
            cols = ((term - 1) * right + 1):(term * right)
            @views expanded[rows, :, cols] .= tensor
        end
        tensors[site] = expanded
    end

    tensor = tensors[last]
    left, _, right = size(tensor)
    expanded = zeros(eltype(tensor), nterms * left, 2, right)
    for (term, (_, _, block)) in enumerate(terms)
        rows = ((term - 1) * left + 1):(term * left)
        @views expanded[rows, :, :] .= _mps_apply_one(tensor, block)
    end
    tensors[last] = expanded
    return nothing
end

function _mps_left_step!(tensors, site)
    left, _, right = size(tensors[site])
    factor = LinearAlgebra.qr(reshape(tensors[site], 2 * left, right))
    rank = min(2 * left, right)
    tensors[site] = reshape(Matrix(factor.Q), left, 2, rank)
    next_right = size(tensors[site + 1], 3)
    next_matrix = reshape(tensors[site + 1], right, 2 * next_right)
    tensors[site + 1] = reshape(factor.R * next_matrix, rank, 2, next_right)
    return nothing
end

function _mps_right_step!(tensors, site, bond_limit, cutoff)
    left, _, right = size(tensors[site])
    factor = LinearAlgebra.svd(reshape(tensors[site], left, 2 * right))
    rank = max(1, min(bond_limit, count(>(cutoff), factor.S)))
    tensors[site] = reshape(factor.Vt[1:rank, :], rank, 2, right)

    prev_left = size(tensors[site - 1], 1)
    prev_matrix = reshape(tensors[site - 1], 2 * prev_left, left)
    transfer = factor.U[:, 1:rank] * LinearAlgebra.Diagonal(factor.S[1:rank])
    tensors[site - 1] = reshape(prev_matrix * transfer, prev_left, 2, rank)
    return nothing
end

# Move the orthogonality center to the far end of the gate before truncating.
# Only the bonds between the two gate sites need to be truncated.
function _mps_compress!(tensors, first, last, bond_limit, cutoff)
    for site in 1:(last - 1)
        _mps_left_step!(tensors, site)
    end
    for site in last:-1:(first + 1)
        _mps_right_step!(tensors, site, bond_limit, cutoff)
    end
    for site in first:-1:2
        _mps_right_step!(tensors, site, typemax(Int), 0)
    end
    tensors[1] ./= LinearAlgebra.norm(tensors[1])
    return nothing
end

"""
    mps_from_circuit(c::Circuit; precision=Float64, max_bond_dim=nothing, cutoff=1e-12)

Evolve the all-zero state under the one- and two-qubit gates in `c`. The
right-to-left SVD sweep discards singular values at or below the absolute
`cutoff` and retains at most `max_bond_dim` values per bond, keeping at least one.
The state is renormalized after each sweep. Supported tensor precisions are
`Float16`, `Float32`, and `Float64`. Float16 uses Float32 for the evolution.
"""
function mps_from_circuit(c::Circuit; precision=Float64, max_bond_dim=nothing, cutoff=1e-12)
    (precision === Float16 || precision === Float32 || precision === Float64) ||
        throw(ArgumentError("precision must be Float16, Float32, or Float64"))
    max_bond_dim === nothing || (max_bond_dim isa Integer && max_bond_dim > 0) ||
        throw(ArgumentError("max_bond_dim must be a positive integer or nothing"))
    cutoff isa Real && isfinite(cutoff) && cutoff >= 0 ||
        throw(ArgumentError("cutoff must be finite and nonnegative"))

    working_precision = precision === Float16 ? Float32 : precision
    return _mps_from_circuit(c, precision, working_precision, max_bond_dim, cutoff)
end

function _mps_from_circuit(c::Circuit, ::Type{F}, ::Type{W}, max_bond_dim, cutoff) where {F,W}
    bond_limit = max_bond_dim === nothing ? typemax(Int) : Int(min(max_bond_dim, typemax(Int)))
    n = c.nqubits
    n >= 0 || throw(ArgumentError("the qubit count must be nonnegative"))
    tensors = Array{Complex{W},3}[reshape(Complex{W}[1, 0], 1, 2, 1) for _ in 1:n]
    for op in c.ops
        op.gate isa Measure && throw(ArgumentError("measurements are unsupported in MPS evolution"))
        qubits = op.qubits
        arity = length(qubits)
        arity in (1, 2) || throw(ArgumentError("MPS evolution supports gates on one or two qubits"))
        all(q -> 1 <= q <= n, qubits) || throw(BoundsError(1:n, qubits))

        gate = Matrix(gate_matrix(op.gate, W))
        size(gate) == (2^arity, 2^arity) ||
            throw(DimensionMismatch("gate matrix dimensions do not match the gate arity"))
        if arity == 1
            q = only(qubits)
            tensors[q] = _mps_apply_one(tensors[q], gate)
        else
            first, last = qubits
            first == last && throw(ArgumentError("a two-qubit gate requires distinct qubits"))
            if first > last
                first, last = last, first
                permutation = [1, 3, 2, 4]
                gate = gate[permutation, permutation]
            end
            _mps_expand_two_sites!(tensors, gate, first, last)
            _mps_compress!(tensors, first, last, bond_limit, cutoff)
        end
    end
    return RightCanonicalMPS{F}(convert(Vector{Array{Complex{F},3}}, tensors))
end

"""
    mps_to_statevector(m::RightCanonicalMPS)

Contract the state into a dense vector in big-endian order (qubit 1 is the most significant bit).
"""
function mps_to_statevector(m::RightCanonicalMPS{F}) where {F}
    _check_dense_size(length(m.tensors), F)
    amplitudes = ones(Complex{F}, 1, 1)
    for tensor in reverse(m.tensors)
        left, _, right = size(tensor)
        rphys = size(amplitudes, 2)
        product = reshape(reshape(tensor, left * 2, right) * amplitudes, left, 2, rphys)
        amplitudes = reshape(permutedims(product, (1, 3, 2)), left, 2 * rphys)
    end
    return vec(amplitudes)
end

"""
    expectation(m::RightCanonicalMPS, p::PauliString)

Contract a Pauli expectation directly in the MPS representation.
"""
function expectation(m::RightCanonicalMPS{F}, p::PauliString) where {F}
    p.nqubits == length(m.tensors) ||
        throw(DimensionMismatch("Pauli string and MPS must have the same number of qubits"))

    environment = ones(Complex{F}, 1, 1)
    for (q, tensor) in enumerate(m.tensors)
        a = @view tensor[:, 1, :]
        b = @view tensor[:, 2, :]
        ea = environment * a
        eb = environment * b
        pauli = p[q]
        environment = if pauli == 'I'
            a' * ea + b' * eb
        elseif pauli == 'X'
            a' * eb + b' * ea
        elseif pauli == 'Y'
            Complex{F}(0, 1) .* (b' * ea - a' * eb)
        elseif pauli == 'Z'
            a' * ea - b' * eb
        else
            throw(ArgumentError("invalid Pauli operator: $pauli"))
        end
    end
    return real(only(environment))
end

"""
    max_bond_dim(m::RightCanonicalMPS)

Return the maximum MPS bond dimension, including the dimension-one boundaries.
"""
max_bond_dim(m::RightCanonicalMPS) = maximum(tensor -> size(tensor, 3), m.tensors; init=1)
