using Test, QuKitCore
import LinearAlgebra

@testset "Circuit invariants and parameters" begin
    c = Circuit(2;nclbits=2)
    @test_throws ArgumentError Circuit(-1)
    @test_throws BoundsError add!(c,H(),0)
    @test_throws BoundsError add!(c,H(),3)
    @test_throws ArgumentError add!(c,CX(),1,1)
    @test_throws ArgumentError add!(c,CX(),1)
    @test_throws ArgumentError add!(c,Measure(),2)
    @test_throws BoundsError measure!(c,1,3)
    @test_throws ArgumentError Parameter(0)
    @test_throws ArgumentError gate_matrix(RX(1e100),Float32)
    @test isempty(c.ops)
    add!(c,RX(Parameter(2)),1)
    add!(c,U3(0.2,Parameter(1),0),2)
    measure!(c,1,2)
    @test_throws ArgumentError add!(c,Y(),2)
    @test_throws BoundsError bind_parameters(c,[0.1])
    @test_throws ArgumentError gate_matrix(c.ops[1].gate)
    batch = bind_parameters(c,[0.1 0.2; 0.3 0.4])
    @test batch[2].ops[1].gate == RX(0.4)
    @test batch[1].ops[2].gate == U3(0.2,0.1,0)
    @test batch[1].ops[end].clbit == 2
    @test c.ops[1].gate.theta isa Parameter
    @test_throws ArgumentError SampleResult(1,UInt64[2])
    @test counts(SampleResult(3,UInt64[4,4,1])) == Dict("100"=>2,"001"=>1)
    @test_throws ArgumentError UnitaryGate([1 1;0 1])
    @test_throws DimensionMismatch UnitaryGate(zeros(3,3))
    for g in (Id(),X(),Y(),Z(),H(),S(),Sdg(),T(),Tdg(),SX(),RX(0.5),RY(0.8),RZ(0.7),
              U3(0.23,0.31,0.45),CX(),CY(),CZ(),SWAP(),RXX(0.35),RYY(-0.55),RZZ(0.4)), F in (Float32,Float64)
        u = gate_matrix(g,F)
        @test eltype(u) == Complex{F}
        @test u'*u ≈ LinearAlgebra.I
        @test gate_matrix(UnitaryGate(u),F) == u
    end
    # Exact exponential definitions for RXX and RYY in big-endian convention
    X2 = gate_matrix(X(), Float64)
    Y2 = gate_matrix(Y(), Float64)
    I4 = Matrix{ComplexF64}(LinearAlgebra.I, 4, 4)
    for th in (-1.23, 0.0, 0.47, pi / 2, pi)
        @test gate_matrix(RXX(th), Float64) ≈ cos(th / 2) * I4 - im * sin(th / 2) * kron(X2, X2) atol=1e-15
        @test gate_matrix(RYY(th), Float64) ≈ cos(th / 2) * I4 - im * sin(th / 2) * kron(Y2, Y2) atol=1e-15
    end
    c_p = Circuit(2)
    add!(c_p, RXX(Parameter(1)), 1, 2)
    add!(c_p, RYY(Parameter(2)), 2, 1)
    @test_throws ArgumentError gate_matrix(c_p.ops[1].gate)
    @test_throws ArgumentError gate_matrix(c_p.ops[2].gate)
    cb = bind_parameters(c_p, [0.3, -0.4])
    @test cb.ops[1].gate == RXX(0.3)
    @test cb.ops[2].gate == RYY(-0.4)
end

include("pauli.jl")
include("qasm.jl")
include("qasm3.jl")
include("transpile.jl")
