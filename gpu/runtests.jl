using Test, CUDA, QuKitCore, QuKitAer, Random
include("../examples/brickwall.jl")
CUDA.functional(true)
CUDA.allowscalar(false)
@testset "CUDA extension" begin
    for F in (Float32,Float64)
        c = brickwall(10)
        add!(c,CY(),9,1)
        add!(c,SWAP(),7,2)
        add!(c,RZZ(0.75),3,6)
        cpu = AerBackend(;precision=F)
        gpu = AerBackend(;precision=F,device=:gpu)
        @test evolve(gpu,c) ≈ evolve(cpu,c) atol=64eps(F)
        m = mps_from_circuit(brickwall(50))
        @test max_bond_dim(m) == 2
        rng = Xoshiro(90)
        th,ph = rand(rng,F,32,50),rand(rng,F,32,50)
        a = sample_rotated(cpu,m,th,ph;shots=32,rng=Xoshiro(10))
        b = sample_rotated(gpu,m,th,ph;shots=32,rng=Xoshiro(10))
        @test count(a .!= b) <= 2
        @test all(x -> x < (UInt64(1)<<50), b)
        # Cross a chunk boundary with a non-divisor number of bases. Check
        # all singles and adjacent pairs against a separate FP64 contraction.
        theta = zeros(F,3,50)
        theta[1:2,:] .= F(pi/2)
        phi = zeros(F,3,50)
        phi[2,:] .= F(pi/2)
        words = sample_rotated(gpu,m,theta,phi;shots=60_000,rng=Xoshiro(57))
        errors = Float64[]
        for (row,axis) in enumerate("XYZ"), width in 1:2, first in 1:(51-width)
            label = fill('I',50)
            mask = zero(UInt64)
            for q in first:(first+width-1)
                label[51-q] = axis
                mask |= UInt64(1) << (q-1)
            end
            exact = expectation(m,PauliString(join(label)))
            odd = count(x -> isodd(count_ones(x & mask)),view(words,row,:))
            push!(errors,abs(1-2*odd/size(words,2)-exact))
        end
        println(F," 50q maximum sampling error across ",length(errors)," moments = ",maximum(errors))
        @test maximum(errors) < 0.025
        bell = Circuit(64)
        add!(bell,H(),1)
        add!(bell,CX(),1,64)
        r = sample(gpu,bell;shots=500,rng=Xoshiro(1))
        @test Set(r.bits) == Set([UInt64(0), UInt64(1)<<63 | 1])
    end
end
