module QuKitCore

using LinearAlgebra: I
using StaticArrays: SMatrix
export AbstractBackend, evolve, sample, estimate, SampleResult, counts

abstract type AbstractBackend end
"""Return the final state of a measurement-free circuit."""
function evolve end
"""Sample a circuit, respecting its terminal measurement map."""
function sample end
"""Estimate an observable on the final state."""
function estimate end

"""One packed word per shot. Bit 0 stores classical bit 1."""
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
end
