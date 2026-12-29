"""A local trace-preserving quantum channel represented by Kraus operators."""
struct QuantumError{N}
    kraus::Vector{Matrix{ComplexF64}}
end

"""Single-qubit readout probabilities, with rows indexed by the true bit."""
struct ReadoutError
    flip::NTuple{2,Float64}

    function ReadoutError(probabilities::AbstractMatrix{<:Real})
        size(probabilities) == (2,2) || throw(DimensionMismatch("readout probabilities must be 2×2"))
        all(p -> 0 <= p <= 1, probabilities) && all(isapprox.(sum(probabilities; dims=2),1)) ||
            throw(ArgumentError("readout rows must be normalized probabilities"))
        new((probabilities[1,2],probabilities[2,1]))
    end
end

readout_error(probabilities::AbstractMatrix{<:Real}) = ReadoutError(probabilities)

"""Gate-local quantum channels and independent single-qubit readout errors."""
mutable struct NoiseModel
    gate_errors::Dict{Type,Vector{QuantumError}}
    local_errors::Dict{Tuple{Type,Tuple{Vararg{Int}}},Vector{QuantumError}}
    readout::Union{Nothing,ReadoutError}
    local_readout::Dict{Int,ReadoutError}
end

NoiseModel() = NoiseModel(Dict(),Dict(),nothing,Dict())

"""
    add_quantum_error!(model, error, gate_type, qubits...)

Apply the channel after matching gates. With operands, match their exact order.
Operand-specific channels replace gate-wide channels for the same gate, and
channels registered at the same scope compose in registration order.
"""
function add_quantum_error!(model::NoiseModel, error::QuantumError{N},
                            gate::Type{<:AbstractGate{N}}, qubits::Integer...) where N
    gate === Measure && throw(ArgumentError("use a readout error for measurement"))
    if isempty(qubits)
        push!(get!(Vector{QuantumError},model.gate_errors,gate),error)
    else
        length(qubits) == N && all(>(0),qubits) && allunique(qubits) ||
            throw(ArgumentError("invalid noise operands for $gate"))
        push!(get!(Vector{QuantumError},model.local_errors,(gate,Int.(qubits))),error)
    end
    model
end

function add_quantum_error!(::NoiseModel, ::QuantumError, ::Type{<:AbstractGate}, ::Integer...)
    throw(ArgumentError("channel and gate must have the same arity"))
end

"""
    add_readout_error!(model, error[, qubit])

Register a default confusion matrix or replace the one for a physical qubit.
"""
function add_readout_error!(model::NoiseModel, error::ReadoutError)
    model.readout = error
    model
end

function add_readout_error!(model::NoiseModel, error::ReadoutError, qubit::Integer)
    qubit > 0 || throw(ArgumentError("qubit indices start at one"))
    model.local_readout[qubit] = error
    model
end

function _gate_errors(model::NoiseModel, op)
    gate = typeof(op.gate)
    family = Base.typename(gate).wrapper
    local_errors = get(model.local_errors,(gate,op.qubits),nothing)
    isnothing(local_errors) && (local_errors = get(model.local_errors,(family,op.qubits),nothing))
    isnothing(local_errors) || return local_errors
    get(model.gate_errors,gate) do
        get(model.gate_errors,family,nothing)
    end
end

_has_gate_errors(model) = !isempty(model.gate_errors) || !isempty(model.local_errors)

function _probability(p::Real)
    0 <= p <= 1 || throw(ArgumentError("probability must be in [0, 1]"))
    Float64(p)
end

"""
    depolarizing_error(p, nqubits=1)

The channel (1-p)ρ + p I/d on one or two operands, where d = 2^nqubits.
Complete positivity permits p up to d²/(d²−1).
"""
function depolarizing_error(p::Real, nqubits::Integer=1)
    nqubits in (1,2) || throw(ArgumentError("depolarization supports one or two operands"))
    d = 1 << nqubits
    0 <= p <= d^2/(d^2-1) || throw(ArgumentError("invalid depolarizing parameter"))
    q = Float64(p)/d^2
    paulimats = map(gate_matrix,(Id(),X(),Y(),Z()))
    identity_weight = sqrt(max(0.0,1-(d^2-1)*q))
    if nqubits == 1
        return QuantumError{1}([identity_weight*paulimats[1], (sqrt(q)*a for a in paulimats[2:end])...])
    end
    operators = [sqrt(q)*kron(b,a) for (j,b) in enumerate(paulimats) for (i,a) in enumerate(paulimats)
                 if i != 1 || j != 1]
    pushfirst!(operators,identity_weight*kron(paulimats[1],paulimats[1]))
    QuantumError{2}(operators)
end

function _amplitude_kraus(gamma)
    a = sqrt(1-gamma)
    b = sqrt(gamma)
    (SMatrix{2,2}(1.0,0.0,0.0,a),SMatrix{2,2}(0.0,0.0,b,0.0))
end

"""Amplitude damping with excited-state decay probability `gamma`."""
function amplitude_damping_error(gamma::Real)
    QuantumError{1}(collect(_amplitude_kraus(_probability(gamma))))
end

"""Phase damping with coherence multiplier `sqrt(1 - gamma)`."""
function phase_damping_error(gamma::Real)
    p = _probability(gamma)
    QuantumError{1}([SMatrix{2,2}(1.0,0.0,0.0,sqrt(1-p)), SMatrix{2,2}(0.0,0.0,0.0,sqrt(p))])
end

"""
    thermal_relaxation_error(t1, t2, duration; excited_state_population=0)

Relax populations toward thermal equilibrium with time constant `t1`, and decay
coherence with `t2`. Times share a unit and must satisfy `0 < t2 <= 2t1`.
"""
function thermal_relaxation_error(t1::Real, t2::Real, duration::Real;
                                  excited_state_population::Real=0)
    a,b,t = Float64(t1),Float64(t2),Float64(duration)
    a > 0 && b > 0 && (isinf(a) || b/a <= 2) || throw(ArgumentError("require 0 < T2 ≤ 2T1"))
    0 <= t && isfinite(t) || throw(ArgumentError("duration must be finite and nonnegative"))
    p = _probability(excited_state_population)
    k = _amplitude_kraus(-expm1(-t/a))
    x = gate_matrix(X())
    operators = [sqrt(1-p)*k[1],sqrt(1-p)*k[2],sqrt(p)*(x*k[1]*x),sqrt(p)*(x*k[2]*x)]
    # Generalized amplitude damping accounts for coherence decay at rate 1/(2T1).
    if t > 0 && isfinite(b)
        ratio = (b/a)/2
        if ratio < 1
            flip = -expm1(-(1-ratio)*(t/b))/2
            z = gate_matrix(Z())
            operators = vcat(sqrt(1-flip).*operators,[sqrt(flip)*(z*op) for op in operators])
        end
    end
    filter!(!iszero,operators)
    QuantumError{1}(operators)
end
