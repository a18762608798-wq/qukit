using QuKitCore, QuKitAer, CUDA, Random
include("../examples/brickwall.jl")

# Each public call starts with host angles and a prepared host MPS, and
# finishes with packed samples on the host. JIT and state preparation excluded.
function compare(; batch=20_000, repeats=15)
    CUDA.functional(true)
    CUDA.allowscalar(false)
    c = brickwall(50)
    m = mps_from_circuit(c)
    @assert max_bond_dim(m) == 2
    b = AerBackend(method=:matrix_product_state,device=:gpu,precision=Float32)
    rng = Xoshiro(2026)
    theta = acos.(2f0 .* rand(rng,Float32,batch,50) .- 1f0)
    phi = Float32(2pi) .* rand(rng,Float32,batch,50)
    python = get(ENV,"PYTHON","python3")
    oracle = joinpath(@__DIR__,"reference.py")
    ref = `$python $oracle $(to_qasm2(c)) $batch $repeats`
    raw = IOBuffer()
    write(raw,permutedims(theta),permutedims(phi))
    seekstart(raw)
    previous = parse(Float64,read(pipeline(ref; stdin=raw),String))
    times = Float64[]
    for i in 1:(repeats+3)
        seconds = @elapsed samples = sample_rotated(b,m,theta,phi; shots=1,rng=Xoshiro(i-1))
        @assert size(samples)==(batch,1) && maximum(samples)<(UInt64(1)<<50)
        i > 3 && push!(times,seconds)
    end
    current = sort(times)[cld(repeats,2)]
    println("qmeas ", previous*1000, " ms, QuKit ",current*1000," ms")
    println("QuKit trajectories/s ", batch/current, ", relative throughput ",previous/current)
    (previous*1000, current*1000, previous/current)
end

function run_benchmark()
    println("50q FP32, 20000 × 1, five rounds of 3 warmups and 15 timed calls per backend")
    rounds = [compare() for _ in 1:5]
    for (j, label) in enumerate(("qmeas ms", "QuKit ms", "paired throughput ratio"))
        values = sort([r[j] for r in rounds])
        println(label, " median ", values[3], " range ", extrema(values))
    end
end
run_benchmark()
