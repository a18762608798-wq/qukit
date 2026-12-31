using LinearAlgebra: Diagonal, tr, ishermitian

@testset "Density matrix and noise" begin
    pure = AerBackend(method=:statevector)
    c = Circuit(3)
    add!(c,H(),3)
    add!(c,S(),3)
    add!(c,CY(),3,1)
    add!(c,RX(0.39),2)
    psi = evolve(pure,c)
    for F in (Float32,Float64)
        b = AerBackend(method=:density_matrix,precision=F)
        rho = evolve(b,c)
        @test rho isa Matrix{Complex{F}}
        @test rho ≈ psi*psi' atol=8eps(F)
        @test tr(rho) ≈ 1 atol=8eps(F)
        for p in PauliString.(["IXI","YIX","XIZ","ZZZ","III"])
            @test expectation(rho,p) ≈ estimate(pure,c,p) atol=8eps(F)
        end
        p = PauliSum(["IXI","YIX"],[0.1,0.3])
        @test estimate(b,c,p) ≈ estimate(pure,c,p) atol=8eps(F)
        @test estimate(b,Circuit(0),PauliString("")) == 1
    end

    x = Circuit(1)
    add!(x,X(),1)
    plus = Circuit(1)
    add!(plus,H(),1)
    model = add_quantum_error!(NoiseModel(),amplitude_damping_error(0.25),X)
    b = AerBackend(noise=model)
    @test evolve(b,x) ≈ [0.25 0; 0 0.75]
    @test estimate(b,x,PauliString("Z")) ≈ -0.5
    result = sample(b,x;shots=10_000,rng=Xoshiro(21))
    @test get(counts(result),"1",0)/10_000 ≈ 0.75 atol=0.02
    add_quantum_error!(model,amplitude_damping_error(0.5),X)
    @test evolve(b,x) ≈ [0.625 0; 0 0.375]
    model = add_quantum_error!(NoiseModel(),phase_damping_error(0.64),H)
    @test evolve(AerBackend(noise=model),plus) ≈ [0.5 0.3; 0.3 0.5]

    rotation = Circuit(1)
    add!(rotation,RX(pi),1)
    model = add_quantum_error!(NoiseModel(),amplitude_damping_error(1),RX)
    @test evolve(AerBackend(noise=model),rotation) ≈ [1 0; 0 0]

    model = add_quantum_error!(NoiseModel(),depolarizing_error(0.4),X)
    @test evolve(AerBackend(noise=model),x) ≈ [0.2 0; 0 0.8]
    bell = Circuit(3)
    add!(bell,H(),3)
    add!(bell,CX(),3,1)
    model = add_quantum_error!(NoiseModel(),depolarizing_error(0.5,2),CX,3,1)
    add_quantum_error!(model,depolarizing_error(1,2),CX)
    density = evolve(AerBackend(noise=model),bell)
    v = evolve(pure,bell)
    mixed = Diagonal([1,1,0,0,1,1,0,0])
    @test density ≈ 0.5*v*v' + 0.125*mixed
    @test ishermitian(density)
    @test tr(density) ≈ 1
    reversed = Circuit(3)
    add!(reversed,CX(),1,3)
    @test evolve(AerBackend(noise=model),reversed) ≈ 0.25*mixed

    for t2 in (3.0,15.0)
        model = add_quantum_error!(NoiseModel(),thermal_relaxation_error(10,t2,4;
                                                                        excited_state_population=0.2),H)
        rho = evolve(AerBackend(noise=model),plus)
        pop1 = 0.2 + 0.3exp(-4/10)
        coh = 0.5exp(-4/t2)
        @test rho ≈ [1-pop1 coh; coh pop1]
    end
    for (t1,t2) in ((10,20),(Inf,Inf))
        model = add_quantum_error!(NoiseModel(),thermal_relaxation_error(t1,t2,0),H)
        @test evolve(AerBackend(noise=model),plus) ≈ fill(0.5,2,2)
    end

    @test_throws ArgumentError depolarizing_error(1.4)
    @test_throws ArgumentError depolarizing_error(0.1,3)
    @test_throws ArgumentError amplitude_damping_error(NaN)
    @test_throws ArgumentError phase_damping_error(-0.01)
    @test_throws ArgumentError thermal_relaxation_error(10,21,4)
    @test_throws ArgumentError thermal_relaxation_error(10,10,-1)
    @test_throws ArgumentError add_quantum_error!(NoiseModel(),depolarizing_error(0.2),CX)
    @test_throws ArgumentError add_quantum_error!(NoiseModel(),depolarizing_error(0.2,2),CX,1,1)
    @test_throws ArgumentError AerBackend(method=:density_matrix,device=:gpu)
    @test_throws ArgumentError AerBackend(method=:stabilizer,device=:gpu)
    @test AerBackend(method=:density_matrix,device=:auto) isa AerBackend{Float64,:cpu}
    @test AerBackend(method=:stabilizer,device=:auto) isa AerBackend{Float64,:cpu}
    @test_throws ArgumentError AerBackend(method=:statevector,noise=NoiseModel())
    @test_throws ArgumentError evolve(AerBackend(method=:density_matrix),Circuit(32))
    if isnothing(Base.get_extension(QuKitAer,:QuKitAerQuantumCliffordExt))
        @test_throws ArgumentError evolve(AerBackend(method=:stabilizer),Circuit(1))
    end
end

@testset "Readout noise and classical mapping" begin
    c = Circuit(2;nclbits=4)
    add!(c,X(),2)
    add!(c,CX(),2,1)
    model = NoiseModel()
    add_readout_error!(model,readout_error([1 0; 1 0]))
    add_readout_error!(model,ReadoutError([0 1; 0 1]),2)
    b = AerBackend(noise=model)
    @test counts(sample(b,c;shots=10)) == Dict("01"=>10)
    @test estimate(b,c,PauliString("ZZ")) == 1
    measure!(c,2,4)
    measure!(c,2,1)
    measure!(c,1,1)
    @test counts(sample(b,c;shots=10)) == Dict("0001"=>10)
    @test_throws ArgumentError evolve(b,c)
    @test_throws ArgumentError estimate(b,c,PauliString("ZZ"))
    @test_throws ArgumentError ReadoutError([0.5 0.5; 0.1 0.8])
    @test_throws DimensionMismatch ReadoutError(ones(3,3))
end
