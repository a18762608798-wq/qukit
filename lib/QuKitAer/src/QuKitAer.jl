module QuKitAer

using QuKitCore
using LinearAlgebra
using Random
using StaticArrays: SMatrix, SVector
import QuKitCore: evolve, sample, estimate
export AerBackend, evolve, sample, estimate, expectation, sample_rotated

struct AerBackend{F<:AbstractFloat,D} <: AbstractBackend
    method::Symbol
    max_bond_dim::Union{Nothing,Int}
    cutoff::Float64
end

function AerBackend(; method=:automatic, device=:cpu, precision=Float64,
                    max_bond_dim=nothing, cutoff=1e-12)
    method in (:automatic,:statevector,:matrix_product_state) || throw(ArgumentError("unknown simulation method"))
    device in (:cpu,:gpu) || throw(ArgumentError("device must be :cpu or :gpu"))
    precision in (Float32,Float64) || throw(ArgumentError("use Float32 or Float64"))
    max_bond_dim === nothing || (max_bond_dim isa Integer && max_bond_dim > 0) ||
        throw(ArgumentError("max_bond_dim must be positive"))
    cutoff >= 0 && isfinite(cutoff) || throw(ArgumentError("invalid cutoff"))
    AerBackend{precision,device}(method,max_bond_dim,cutoff)
end

# Both devices ultimately return a host vector. Reject impossible requests
# before gradually expanding a large MPS or allocating a dense state.
function _check_dense_size(n, ::Type{F}) where F
    n < 8sizeof(Int)-1 || throw(ArgumentError("statevector length overflows Int"))
    (1 << n) <= Sys.total_memory() ÷ sizeof(Complex{F}) ||
        throw(ArgumentError("a dense $n-qubit state exceeds host memory; use MPS contractions or sampling"))
    nothing
end

function expectation end
include("mps.jl")
include("statevector.jl")
include("sampling.jl")

function _gpu()
    ext = Base.get_extension(@__MODULE__, :QuKitAerCUDAExt)
    isnothing(ext) && throw(ArgumentError("load CUDA with 'using CUDA' before requesting :gpu"))
    ext.check_device()
    ext
end

function evolve(b::AerBackend{F,D}, c::Circuit) where {F,D}
    for op in c.ops
        op.gate isa Measure && throw(ArgumentError("evolve requires a circuit without measurements"))
        all(q -> 1 <= q <= c.nqubits, op.qubits) && allunique(op.qubits) ||
            throw(ArgumentError("invalid gate operands"))
    end
    mps = b.method === :matrix_product_state || (b.method === :automatic && c.nqubits > 24)
    if mps
        D === :gpu && _gpu()
        return mps_from_circuit(c; precision=F, max_bond_dim=b.max_bond_dim, cutoff=b.cutoff)
    end
    _check_dense_size(c.nqubits, F)
    D === :gpu ? _gpu().statevector(c,F) : _statevector(c,F)
end

function estimate(b::AerBackend, c::Circuit, p::Union{PauliString,PauliSum})
    p.nqubits == c.nqubits || throw(DimensionMismatch("observable width"))
    state = evolve(b,c)
    p isa PauliString && return expectation(state,p)
    sum((coeff*expectation(state,term) for (term,coeff) in p); init=zero(eltype(p.coeffs)))
end

end
