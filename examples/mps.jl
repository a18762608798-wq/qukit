using QuKitAer, Random
include("brickwall.jl")

# Keep the state preparation in double precision. Sample in single precision.
function mps_demo(device)
    m = mps_from_circuit(brickwall(50))
    b = AerBackend(; method=:matrix_product_state, device, precision=Float32)
    theta = zeros(Float32, 3, 50)
    phi = zeros(Float32, 3, 50)
    theta[1:2, :] .= pi/2
    phi[2, :] .= pi/2
    samples = sample_rotated(b, m, theta, phi; shots=20_000, rng=Xoshiro(42))
    println("Maximum bond dimension = ", max_bond_dim(m))
    for (row, axis) in enumerate("XYZ")
        # Read out the parity of qubits 1 and 2 (big-endian: bits 49 and 48).
        mask = UInt64(3) << 48
        odd = count(word -> isodd(count_ones(word & mask)), view(samples, row, :))
        observed = 1 - 2 * odd / size(samples, 2)
        p = PauliString(string(axis, axis) * "I"^48)
        println(axis, axis, "  sampled = ", observed, "  exact = ", expectation(m, p))
    end
end

if ARGS == ["--gpu"]
    using CUDA
    mps_demo(:gpu)
elseif isempty(ARGS)
    mps_demo(:cpu)
else
    error("Expected no arguments or --gpu")
end
