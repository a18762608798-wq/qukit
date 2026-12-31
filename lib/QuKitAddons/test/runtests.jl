using Test, QuKitCore, QuKitAddons, Random
h = PauliSum(["XI","IX","XX","ZI"],ones(4))
@test group_qwc(h) == [[1,2,3],[4]]
@test isempty(group_qwc(PauliSum(2)))

@testset "big-endian readout masks in product_plan and GC" begin
    # |10⟩ in big-endian has qubit 1 = 1 (bit 1 -> 0b10), qubit 2 = 0 (bit 0 -> 0)
    # so ⟨ZI⟩ = -1, ⟨IZ⟩ = +1, ⟨ZZ⟩ = -1.
    h_asym = PauliSum(["ZI", "IZ", "ZZ"], [1.0, 1.0, 1.0])
    for method in (:qwc, :gc)
        plan = measurement_plan(h_asym, method; shots=16)
        words = [fill(UInt64(0b10), s) for s in plan.shots]
        res = recover_measurements(h_asym, plan, words; reuse_shots=true)
        @test res.terms == [-1.0, 1.0, -1.0]
        @test res.value == -1.0
    end
end

@testset "shadow_estimate device handling" begin
    rng = Random.Xoshiro(7)
    d = zeros(Float64, 512, 3, 2)
    for q in 1:2, i in 1:512
        d[i, rand(rng, 1:3), q] = 1.0
    end
    w = rand(rng, UInt64(0):UInt64(3), 512, 1)
    batch = ShadowBatch(d, w)
    h_small = PauliSum(["XI", "IZ", "ZZ"], [0.5, -0.3, 0.8])
    r_cpu = shadow_estimate(batch, h_small; device=:cpu, details=true)
    @test shadow_estimate(batch, h_small; details=true) == r_cpu
    @test shadow_estimate(batch, h_small; device=:auto, details=true) == r_cpu
    @test_throws ArgumentError shadow_estimate(batch, h_small; device=:bogus)
    if isnothing(Base.get_extension(QuKitAddons, :MeasurementCUDAExt))
        @test_throws ArgumentError shadow_estimate(batch, h_small; device=:gpu)
    end
end

include("design.jl")
include("benchmark.jl")
include("random_meas.jl")
