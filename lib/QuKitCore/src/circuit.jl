export AbstractGate, Id, X, Y, Z, H, S, Sdg, T, Tdg, SX, RX, RY, RZ, U3, CX, CY,
       CZ, SWAP, RXX, RYY, RZZ, UnitaryGate, Measure, Circuit, Instruction, add!, measure!,
       gate_matrix, Parameter, bind_parameters

abstract type AbstractGate{N} end

struct Parameter
    index::Int
    function Parameter(index::Integer)
        index > 0 || throw(ArgumentError("parameter indices start at 1"))
        new(index)
    end
end
const Angle = Union{Real,Parameter}

for name in (:Id,:X,:Y,:Z,:H,:S,:Sdg,:T,:Tdg,:SX,:Measure)
    @eval struct $name <: AbstractGate{1} end
end
for name in (:CX,:CY,:CZ,:SWAP)
    @eval struct $name <: AbstractGate{2} end
end
for (name, n) in ((:RX,1),(:RY,1),(:RZ,1),(:RXX,2),(:RYY,2),(:RZZ,2))
    @eval struct $name{A<:Angle} <: AbstractGate{$n}
        theta::A
    end
end
struct U3{A<:Angle,B<:Angle,C<:Angle} <: AbstractGate{1}
    theta::A
    phi::B
    lambda::C
end

"""A unitary matrix in big-endian operand order (operand 1 is the leftmost tensor factor)."""
struct UnitaryGate{N,F<:AbstractFloat} <: AbstractGate{N}
    matrix::Matrix{Complex{F}}
    function UnitaryGate(matrix::AbstractMatrix{<:Number})
        d = size(matrix,1)
        d >= 2 && ispow2(d) && d == size(matrix,2) ||
            throw(DimensionMismatch("expected a square 2^n matrix"))
        F = float(real(eltype(matrix)))
        a = Matrix{Complex{F}}(matrix)
        isapprox(a'*a, I; rtol=64eps(F)*d) || throw(ArgumentError("matrix is not unitary"))
        new{trailing_zeros(d),F}(a)
    end
end

struct Instruction{N,G<:AbstractGate{N}}
    gate::G
    qubits::NTuple{N,Int}
    clbit::Int
end

struct Circuit
    nqubits::Int
    nclbits::Int
    ops::Vector{Instruction}
    function Circuit(n::Integer; nclbits::Integer=0)
        n >= 0 && nclbits >= 0 || throw(ArgumentError("invalid register widths"))
        new(n,nclbits,Instruction[])
    end
end

function add!(c::Circuit, g::AbstractGate{N}, qs::Integer...) where N
    g isa Measure && throw(ArgumentError("use measure! to specify the classical bit"))
    length(qs) == N || throw(ArgumentError("expected $N qubits"))
    all(q -> 1 <= q <= c.nqubits,qs) || throw(BoundsError(1:c.nqubits,qs))
    allunique(qs) || throw(ArgumentError("duplicate operands"))
    !isempty(c.ops) && last(c.ops).clbit != 0 && throw(ArgumentError("only terminal measurements supported"))
    push!(c.ops,Instruction(g,Int.(qs),0))
    c
end

function measure!(c::Circuit, q::Integer, bit::Integer=q)
    1 <= q <= c.nqubits || throw(BoundsError(1:c.nqubits,q))
    1 <= bit <= c.nclbits || throw(BoundsError(1:c.nclbits,bit))
    push!(c.ops,Instruction(Measure(),(Int(q),),Int(bit)))
    c
end

_bind(g::AbstractGate, v) = g
_value(a::Real, v) = a
_value(a::Parameter,v) = v[a.index]
for name in (:RX,:RY,:RZ,:RXX,:RYY,:RZZ)
    @eval _bind(g::$name,v) = $name(_value(g.theta,v))
end
_bind(g::U3,v) = U3(_value(g.theta,v),_value(g.phi,v),_value(g.lambda,v))

"""Bind parameter slots to a vector, or return one circuit per matrix row."""
function bind_parameters(c::Circuit, v::AbstractVector{<:Real})
    out = Circuit(c.nqubits; nclbits=c.nclbits)
    for op in c.ops
        push!(out.ops,Instruction(_bind(op.gate,v),op.qubits,op.clbit))
    end
    out
end
bind_parameters(c::Circuit,v::AbstractMatrix{<:Real}) = [bind_parameters(c,r) for r in eachrow(v)]

function _angle(::Type{F}, a::Real) where F
    value = F(a)
    isfinite(value) || throw(ArgumentError("non-finite angle at requested precision"))
    value
end
_angle(::Type,::Parameter) = throw(ArgumentError("bind parameter slots first"))
gate_matrix(g::AbstractGate) = gate_matrix(g,Float64)
gate_matrix(g::UnitaryGate,::Type{F}) where F = Matrix{Complex{F}}(g.matrix)
function gate_matrix(g::Union{Id,X,Y,Z,H,S,Sdg,T,Tdg,SX,RX,RY,RZ,U3}, ::Type{F}) where F<:AbstractFloat
    M = SMatrix{2,2,Complex{F}}
    g isa Id && return M(1,0,0,1)
    g isa X && return M(0,1,1,0)
    g isa Y && return M(0,im,-im,0)
    g isa Z && return M(1,0,0,-1)
    g isa H && return M(1,1,1,-1)/sqrt(F(2))
    g isa S && return M(1,0,0,im)
    g isa Sdg && return M(1,0,0,-im)
    g isa T && return M(1,0,0,cispi(F(0.25)))
    g isa Tdg && return M(1,0,0,cispi(F(-0.25)))
    g isa SX && return M(1+im,1-im,1-im,1+im)/F(2)
    g isa Union{RX,RY,RZ,U3} || throw(ArgumentError("not a unitary gate"))
    s,c = sincos(_angle(F,g.theta)/2)
    g isa RX && return M(c,-im*s,-im*s,c)
    g isa RY && return M(c,s,-s,c)
    g isa RZ && return M(complex(c,-s),0,0,complex(c,s))
    a,b = cis(_angle(F,g.phi)),cis(_angle(F,g.lambda))
    M(c,s*a,-s*b,c*a*b)
end
function gate_matrix(g::Union{CX,CY,CZ,SWAP,RXX,RYY,RZZ},::Type{F}) where F<:AbstractFloat
    M = SMatrix{4,4,Complex{F}}
    g isa CX && return M(1,0,0,0, 0,1,0,0, 0,0,0,1, 0,0,1,0)
    g isa CY && return M(1,0,0,0, 0,1,0,0, 0,0,0,im, 0,0,-im,0)
    g isa CZ && return M(1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,-1)
    g isa SWAP && return M(1,0,0,0, 0,0,1,0, 0,1,0,0, 0,0,0,1)
    if g isa RXX
        s,c = sincos(_angle(F,g.theta)/2)
        return M(c,0,0,-im*s, 0,c,-im*s,0, 0,-im*s,c,0, -im*s,0,0,c)
    elseif g isa RYY
        s,c = sincos(_angle(F,g.theta)/2)
        return M(c,0,0,im*s, 0,c,-im*s,0, 0,-im*s,c,0, im*s,0,0,c)
    end
    g isa RZZ || throw(ArgumentError("unknown gate"))
    a = cis(-_angle(F,g.theta)/2)
    M(a,0,0,0, 0,conj(a),0,0, 0,0,conj(a),0, 0,0,0,a)
end
