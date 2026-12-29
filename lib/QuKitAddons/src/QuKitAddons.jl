module QuKitAddons
using QuKitCore, Random
import QuKitCore: is_dead_qubit, usable_edges, priority_seed

include("design.jl")
include("benchmark.jl")
include("grouping.jl")
include("measure.jl")
include("shadows.jl")
end
