using Test
@testset "QuKit workspace" begin
    for name in ("QuKitCore","QuKitAer","QuKitAddons","QuKitQuafu")
        @testset "$name" begin
            include(joinpath(@__DIR__,"..","lib",name,"test","runtests.jl"))
        end
    end
end
