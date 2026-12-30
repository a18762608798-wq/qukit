module QuKitAddons
using QuKitCore, Random, LinearAlgebra, Statistics, NPZ
import QuKitCore: is_dead_qubit, usable_edges, priority_seed

include("design.jl")
include("benchmark.jl")
include("grouping.jl")
include("measure.jl")
include("shadows.jl")

include("random_meas/hist_data.jl")
include("random_meas/data_io.jl")
include("random_meas/ops.jl")
include("random_meas/shadow.jl")
include("random_meas/calibration.jl")
include("random_meas/kernels.jl")
include("random_meas/jackknife.jl")
include("random_meas/joint_jackknife.jl")
include("random_meas/estimators.jl")
include("random_meas/factorized.jl")
include("random_meas/xxz.jl")
end
