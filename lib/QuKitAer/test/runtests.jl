using Test, QuKitCore, QuKitAer, Random
include("mps.jl")
include("noise.jl")

@testset "Local backends" begin
    for method in (:statevector,:matrix_product_state), F in (Float32,Float64)
        b = AerBackend(;method,precision=F)
        c = Circuit(2)
        add!(c,H(),1)
        add!(c,CX(),1,2)
        h = PauliSum(["XX","YY","ZZ"],[1.,1.,1.])
        @test estimate(b,c,h) ≈ 1 atol=8eps(F)
        @test estimate(b,c,PauliString("YY")) ≈ -1 atol=8eps(F)
        @test estimate(b,c,PauliSum(2)) == 0
        @test_throws DimensionMismatch estimate(b,c,PauliString("Y"))
        r = counts(sample(b,c;shots=4096,rng=Xoshiro(43)))
        @test Set(keys(r)) == Set(["00","11"])
        @test abs(r["11"]/4096-0.5) < 0.04
        d = Circuit(3;nclbits=4)
        add!(d,UnitaryGate(gate_matrix(X())),3)
        add!(d,UnitaryGate(gate_matrix(CX())),3,2)
        measure!(d,2,1)
        measure!(d,3,4)
        measure!(d,1,4)
        @test counts(sample(b,d;shots=4)) == Dict("0001"=>4)
        @test_throws ArgumentError evolve(b,d)
        @test_throws ArgumentError sample(b,c;shots=0)
    end
    @test_throws ArgumentError AerBackend(method=:bad)
    @test_throws ArgumentError AerBackend(precision=Int)
    @test_throws ArgumentError AerBackend(device=:bad)
    if isnothing(Base.get_extension(QuKitAer,:QuKitAerCUDAExt))
        @test_throws ArgumentError evolve(AerBackend(device=:gpu),Circuit(2))
    end
    @test_throws ArgumentError evolve(AerBackend(method=:statevector), Circuit(60))
    @test_throws ArgumentError mps_to_statevector(mps_from_circuit(Circuit(60)))
    c = Circuit(19)
    add!(c,X(),19)
    add!(c,CX(),19,2)
    @test evolve(AerBackend(),c)[2^18+3] == 1
end

@testset "Conditional local measurements" begin
    c = Circuit(3)
    add!(c,H(),1)
    add!(c,H(),2)
    add!(c,S(),2)
    add!(c,X(),3)
    m = mps_from_circuit(c)
    theta = [pi/2 pi/2 0; pi/2 pi/2 pi; pi/2 pi/2 0]
    phi = [0 pi/2 0; pi pi/2 0; 0 -pi/2 0]
    b = AerBackend()
    a = sample_rotated(b,m,theta,phi;shots=45_000,rng=Xoshiro(17))
    @test size(a) == (3,45_000)
    @test all(a .== UInt64[4,1,6])
    @test_throws DimensionMismatch sample_rotated(b,m,theta,zeros(1,3))
    @test_throws ArgumentError sample_rotated(b,m,theta,phi;shots=-1)
    @test_throws ArgumentError sample_rotated(b,m,theta,fill(NaN,3,3))
    @test_throws ArgumentError sample(b,Circuit(65);shots=1)
    # Compare a joint distribution in three non-Pauli bases with a dense oracle.
    add!(c,CX(),1,3)
    add!(c,CY(),2,1)
    m = mps_from_circuit(c)
    rng = Xoshiro(54)
    th,ph = 3rand(rng,3,3),6rand(rng,3,3)
    words = sample_rotated(b,m,th,ph;shots=30000,rng)
    for j in 1:3
        rotated = deepcopy(c)
        for k in 1:3
            add!(rotated,U3(-th[j,k],0,-ph[j,k]),k)
        end
        p = abs2.(evolve(b,rotated))
        freqs = [count(==(i),view(words,j,:))/size(words,2) for i in 0:7]
        @test maximum(abs,freqs-p) < 0.015
    end
end
