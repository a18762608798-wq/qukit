using QuKitCore, QuKitAer, Test, LinearAlgebra
include("../examples/brickwall.jl")

function compare_reference()
    c = brickwall(10)
    other = Circuit(4)
    for (i,g) in enumerate((H(), Id(), RX(0.3), RY(-0.4), RZ(0.55), T(), Tdg(),
                            X(), Y(), Z(), SX(), S(), Sdg(), U3(0.2,0.4,-0.11)))
        add!(other,g,mod1(i,4))
    end
    for g in (CX(),CY(),CZ(),SWAP(),RZZ(0.63))
        add!(other,g,4,1)
    end
    python = get(ENV,"PYTHON","python3")
    ref = joinpath(@__DIR__,"qiskit_reference.py")
    bytes = read(`$python $ref $(to_qasm2(c)) $(to_qasm2(other))`)
    vectors = reinterpret(ComplexF64,bytes)
    @test length(vectors) == 2064
    for (name,v) in (("statevector",evolve(AerBackend(),c)),
                     ("MPS",mps_to_statevector(mps_from_circuit(c))),
                     ("QASM",vectors[1025:2048]))
        err = maximum(abs,vectors[1:1024]-v)
        println("10q ",name," max abs error = ",err)
        @test err < 1e-14
    end
    # The qelib1 decomposition of SX carries a global phase.
    exact = evolve(AerBackend(),other)
    @test abs(dot(vectors[2049:end],exact)) ≈ 1 atol=1e-14
end
compare_reference()
