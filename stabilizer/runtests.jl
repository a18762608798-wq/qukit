using Test, Random, QuKitCore, QuKitAer
import QuantumClifford

@testset "QuantumClifford extension" begin
    @test !isnothing(Base.get_extension(QuKitAer,:QuKitAerQuantumCliffordExt))
    b = AerBackend(method=:stabilizer)
    oracle = AerBackend(method=:statevector)
    @test estimate(b,Circuit(0),PauliString("")) == 1
    for gate in (Id(),X(),Y(),Z(),H(),S(),Sdg(),SX(),RX(-pi/2),RY(pi/2),RZ(pi/2),
                 U3(pi/2,0,pi),UnitaryGate(gate_matrix(H())))
        c = Circuit(1)
        add!(c,H(),1)
        add!(c,S(),1)
        add!(c,gate,1)
        for p in PauliString.(["X","Y","Z"])
            @test estimate(b,c,p) ≈ estimate(oracle,c,p) atol=1e-12
        end
    end
    for gate in (CX(),CY(),CZ(),SWAP(),RZZ(pi/2),UnitaryGate(gate_matrix(CY())))
        c = Circuit(2)
        add!(c,H(),2)
        add!(c,S(),1)
        add!(c,gate,2,1)
        for a in "IXYZ", d in "IXYZ"
            p = PauliString(string(a,d))
            @test estimate(b,c,p) ≈ estimate(oracle,c,p) atol=1e-12
        end
    end
    c = Circuit(3;nclbits=4)
    add!(c,H(),3)
    add!(c,CX(),3,1)
    @test evolve(b,c) isa QuantumClifford.MixedDestabilizer
    @test estimate(b,c,PauliSum(["ZIZ","XIX"],[0.4,0.6])) == 1
    @test estimate(b,c,PauliString("ZII")) == 0
    r = sample(b,c;shots=1024,rng=Xoshiro(7))
    @test r.bits == sample(b,c;shots=1024,rng=Xoshiro(7)).bits
    @test Set(keys(counts(r))) == Set(["000","101"])
    @test counts(r)["101"]/1024 ≈ 0.5 atol=0.05
    measure!(c,3,2)
    measure!(c,1,4)
    @test Set(keys(counts(sample(b,c;shots=40,rng=Xoshiro(42))))) == Set(["0000","0101"])
    noise = add_readout_error!(NoiseModel(),ReadoutError([0 1; 1 0]),3)
    noisy = AerBackend(method=:stabilizer,noise=noise)
    @test Set(keys(counts(sample(noisy,c;shots=40,rng=Xoshiro(42))))) == Set(["0100","0001"])
    @test_throws ArgumentError evolve(b,c)
    @test_throws ArgumentError AerBackend(method=:stabilizer,device=:gpu)
    add_quantum_error!(noise,amplitude_damping_error(0.1),H)
    @test_throws ArgumentError evolve(noisy,Circuit(1))
    @test_throws ArgumentError AerBackend(method=:stabilizer,noise=noise)

    wide = Circuit(70)
    add!(wide,H(),70)
    add!(wide,CX(),70,1)
    @test estimate(b,wide,PauliString("X"*repeat("I",68)*"X")) == 1
    @test_throws ArgumentError sample(b,wide;shots=1)
    for gate in (T(),RX(0.4),UnitaryGate(gate_matrix(T())))
        bad = Circuit(1)
        add!(bad,gate,1)
        @test_throws ArgumentError evolve(b,bad)
    end
end
