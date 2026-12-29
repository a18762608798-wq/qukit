module QuKitCore

using LinearAlgebra: I
using StaticArrays: SMatrix
export AbstractBackend, evolve, sample, estimate, SampleResult, counts,
       is_dead_qubit, usable_edges, priority_seed

abstract type AbstractBackend end
"""Return the final state of a measurement-free circuit."""
function evolve end
"""Sample a circuit, respecting its terminal measurement map."""
function sample end
"""Estimate an observable on the final state."""
function estimate end

function _topo_dict_get(d::AbstractDict, key::AbstractString, default=nothing)
    haskey(d, key) && return d[key]
    sym = Symbol(key)
    haskey(d, sym) && return d[sym]
    return default
end

function _topo_is_zero(x)::Bool
    (x === nothing || x === missing) && return true
    x isa Bool && throw(ArgumentError("expected numeric value, got Bool"))
    v = Float64(x)
    return !isfinite(v) || iszero(v)
end

"""Return true if a qubit calibration entry has zero/missing T1, T2, and gate fidelity."""
function is_dead_qubit(qinfo::AbstractDict)::Bool
    t1 = _topo_dict_get(qinfo, "T1", 0.0)
    t2 = _topo_dict_get(qinfo, "T2", 0.0)
    fid = _topo_dict_get(qinfo, "fidelity", 0.0)
    return _topo_is_zero(t1) && _topo_is_zero(t2) && _topo_is_zero(fid)
end

"""Return usable coupler edges from a topology representation."""
function usable_edges end

"""Return a recommended initial qubit chain of the requested length, or `nothing`."""
function priority_seed end

"""One packed word per shot. Bit `nbits - 1` (MSB) stores classical bit 1 (big-endian)."""
struct SampleResult
    nbits::Int
    bits::Vector{UInt64}
    function SampleResult(nbits, bits::Vector{UInt64})
        1 <= nbits <= 64 || throw(ArgumentError("expected 1 to 64 output bits"))
        all(b -> iszero(b >> nbits), bits) || throw(ArgumentError("shot exceeds register width"))
        new(nbits, bits)
    end
end

function counts(r::SampleResult)
    hist = Dict{UInt64,Int}()
    for b in r.bits
        hist[b] = get(hist, b, 0) + 1
    end
    Dict(string(b; base=2, pad=r.nbits) => n for (b,n) in hist)
end

include("circuit.jl")
include("pauli.jl")
include("qasm.jl")
include("qasm3.jl")
include("transpile.jl")
end
