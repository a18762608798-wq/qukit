using Test, QuKitCore, QuKitAddons
h = PauliSum(["XI","IX","XX","ZI"],ones(4))
@test group_qwc(h) == [[1,2,3],[4]]
@test isempty(group_qwc(PauliSum(2)))

include("design.jl")
include("benchmark.jl")
