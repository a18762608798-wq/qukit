using Test, QuKitCore, QuKitAddons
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

include("design.jl")
include("benchmark.jl")
include("random_meas.jl")
