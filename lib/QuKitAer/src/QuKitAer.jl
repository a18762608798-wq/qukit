module QuKitAer

using QuKitCore
using LinearAlgebra
using Random
using StaticArrays: SMatrix, SVector
import QuKitCore: evolve, sample, estimate
export AerBackend, evolve, sample, estimate, expectation, sample_rotated,
       expectation_and_gradient, optimize_vqe
export NoiseModel, ReadoutError, add_quantum_error!, add_readout_error!,
       depolarizing_error, amplitude_damping_error, phase_damping_error,
       thermal_relaxation_error, readout_error

include("noise.jl")

struct AerBackend{F<:AbstractFloat,D} <: AbstractBackend
    method::Symbol
    max_bond_dim::Union{Nothing,Int}
    cutoff::Float64
    noise::Union{Nothing,NoiseModel}
end

AerBackend{F,D}(method, max_bond_dim, cutoff) where {F<:AbstractFloat,D} =
    AerBackend{F,D}(method,max_bond_dim,cutoff,nothing)

function AerBackend(; method=:automatic, device=:auto, precision=Float64,
                    max_bond_dim=nothing, cutoff=1e-12, noise=nothing)
    method in (:automatic,:statevector,:matrix_product_state,:density_matrix,:stabilizer) ||
        throw(ArgumentError("unknown simulation method"))
    noise isa Union{Nothing,NoiseModel} || throw(ArgumentError("noise must be a NoiseModel"))
    if !isnothing(noise)
        method === :automatic && (method = :density_matrix)
        method in (:density_matrix,:stabilizer) ||
            throw(ArgumentError("noise requires :density_matrix or :stabilizer"))
        method === :stabilizer && _has_gate_errors(noise) &&
            throw(ArgumentError(":stabilizer supports readout errors only"))
    end
    device in (:auto,:cpu,:gpu) || throw(ArgumentError("device must be :auto, :cpu, or :gpu, got :$device"))
    if method in (:density_matrix,:stabilizer)
        device === :gpu && throw(ArgumentError("$method requires device=:cpu"))
        device = :cpu
    end
    precision in (Float32,Float64) || throw(ArgumentError("use Float32 or Float64"))
    max_bond_dim === nothing || (max_bond_dim isa Integer && max_bond_dim > 0) ||
        throw(ArgumentError("max_bond_dim must be positive"))
    cutoff >= 0 && isfinite(cutoff) || throw(ArgumentError("invalid cutoff"))
    AerBackend{precision,device}(method,max_bond_dim,cutoff,noise)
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
include("density_matrix.jl")
include("sampling.jl")
include("adjoint.jl")

# Positive-gain thresholds for device=:auto (steady-state CPU vs GPU including
# host<->device copies and kernel launches; Julia 1.12, -t 4, RTX PRO 4000 Blackwell):
#   statevector:     crossover ~12-13q; >=14q wins 1.4x-6.8x (up to 26x F32@21q)
#   sample_rotated:  crossover ~128 traj; >=512 traj wins 3.2x-8.1x (up to 88x)
#   adjoint:         crossover ~12-13q; >=14q wins 2.5x-9.6x
#   parameter_shift: crossover ~10-11q; >=12q wins 2.2x-11.7x
const _GPU_STATEVECTOR_MIN_QUBITS = 14
const _GPU_SAMPLE_MIN_TRAJECTORIES = 512
const _GPU_ADJOINT_MIN_QUBITS = 14
const _GPU_PSHIFT_MIN_QUBITS = 12

function _gpu()
    ext = Base.get_extension(@__MODULE__, :QuKitAerCUDAExt)
    isnothing(ext) && throw(ArgumentError("load CUDA with 'using CUDA' before requesting :gpu"))
    ext.check_device()
    ext
end

function _gpu_if_functional()
    ext = Base.get_extension(@__MODULE__, :QuKitAerCUDAExt)
    !isnothing(ext) && ext.is_functional() ? ext : nothing
end

function _resolve_device(device::Symbol, worth_gpu::Bool)
    device === :cpu && return nothing
    device === :gpu && return _gpu()
    device === :auto || throw(ArgumentError("device must be :auto, :cpu, or :gpu, got :$device"))
    worth_gpu || return nothing
    return _gpu_if_functional()
end

function _stabilizer()
    ext = Base.get_extension(@__MODULE__,:QuKitAerQuantumCliffordExt)
    isnothing(ext) && throw(ArgumentError("load QuantumClifford with 'using QuantumClifford' before requesting :stabilizer"))
    ext
end

function evolve(b::AerBackend{F,D}, c::Circuit) where {F,D}
    for op in c.ops
        op.gate isa Measure && throw(ArgumentError("evolve requires a circuit without measurements"))
        all(q -> 1 <= q <= c.nqubits, op.qubits) && allunique(op.qubits) ||
            throw(ArgumentError("invalid gate operands"))
    end
    if b.method === :density_matrix
        return _density_matrix(c,F,b.noise)
    elseif b.method === :stabilizer
        !isnothing(b.noise) && _has_gate_errors(b.noise) &&
            throw(ArgumentError(":stabilizer supports readout errors only"))
        return _stabilizer().evolve_tableau(c)
    end
    mps = b.method === :matrix_product_state || (b.method === :automatic && c.nqubits > 24)
    if mps
        D === :gpu && _gpu()
        return mps_from_circuit(c; precision=F, max_bond_dim=b.max_bond_dim, cutoff=b.cutoff)
    end
    _check_dense_size(c.nqubits, F)
    ext = _resolve_device(D, c.nqubits >= _GPU_STATEVECTOR_MIN_QUBITS && !isempty(c.ops))
    isnothing(ext) ? _statevector(c,F) : ext.statevector(c,F)
end

function estimate(b::AerBackend, c::Circuit, p::Union{PauliString,PauliSum})
    p.nqubits == c.nqubits || throw(DimensionMismatch("observable width"))
    state = evolve(b,c)
    p isa PauliString && return expectation(state,p)
    sum((coeff*expectation(state,term) for (term,coeff) in p); init=zero(eltype(p.coeffs)))
end

end
