using Test, CUDA, QuKitCore, QuKitAer, QuKitAddons, Random
include("../examples/brickwall.jl")
CUDA.functional(true)
CUDA.allowscalar(false)
@testset "CUDA extension" begin
    for F in (Float32,Float64)
        c = brickwall(10)
        add!(c,CY(),9,1)
        add!(c,SWAP(),7,2)
        add!(c,RXX(0.31),2,5)
        add!(c,RYY(-0.44),4,8)
        add!(c,RZZ(0.75),3,6)
        cpu = AerBackend(;precision=F,device=:cpu)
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
                label[q] = axis
                mask |= UInt64(1) << (50 - q)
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

    @testset "CUDA adjoint & parameter-shift gradients" begin
        rng = Xoshiro(2026)
        c = Circuit(4)
        add!(c, H(), 1)
        add!(c, RY(Parameter(1)), 1)
        add!(c, RX(Parameter(2)), 2)
        add!(c, RZ(Parameter(3)), 3)
        add!(c, U3(Parameter(4), Parameter(5), Parameter(6)), 4)
        add!(c, CX(), 1, 2)
        add!(c, RXX(Parameter(7)), 1, 2)
        add!(c, RYY(Parameter(8)), 2, 3)
        add!(c, RZZ(Parameter(9)), 3, 4)
        add!(c, RXX(Parameter(7)), 4, 1)
        add!(c, RY(Parameter(1)), 3)
        add!(c, RYY(Parameter(8)), 1, 3)
        add!(c, RZZ(Parameter(9)), 2, 4)
        terms = ["XXII", "YYII", "ZZII", "IXXI", "IYYI", "IZZI", "IIXX", "IIYY", "IIZZ", "ZIIZ", "IXIY"]
        coeffs = [0.7, -0.4, 0.9, 0.5, 0.3, -0.6, -0.8, 0.2, 0.55, 0.35, -0.25]
        h = PauliSum(4, terms, coeffs)
        params = rand(rng, 9) .* 2pi .- pi

        e_cpu_adj, g_cpu_adj = expectation_and_gradient(c, h, params; method=:adjoint, device=:cpu)
        e_gpu_adj, g_gpu_adj = expectation_and_gradient(c, h, params; method=:adjoint, device=:gpu)
        e_gpu_ps, g_gpu_ps = expectation_and_gradient(c, h, params; method=:parameter_shift, device=:gpu)

        @test e_gpu_adj ≈ e_cpu_adj atol=1e-12
        @test g_gpu_adj ≈ g_cpu_adj atol=1e-10
        @test e_gpu_ps ≈ e_cpu_adj atol=1e-12
        @test g_gpu_ps ≈ g_cpu_adj atol=1e-10

        # Float32 GPU adjoint & single PauliString & dense matrix
        e_f32, g_f32 = expectation_and_gradient(c, h, params; method=:adjoint, device=:gpu, precision=Float32)
        @test e_f32 ≈ e_cpu_adj atol=1e-4
        @test g_f32 ≈ g_cpu_adj atol=1e-4

        p1 = PauliString("YXZI")
        e1_c, g1_c = expectation_and_gradient(c, p1, params; method=:adjoint, device=:cpu)
        e1_g, g1_g = expectation_and_gradient(c, p1, params; method=:adjoint, device=:gpu)
        @test e1_g ≈ e1_c atol=1e-12
        @test g1_g ≈ g1_c atol=1e-10

        H2 = ComplexF64[1.0 0.3-0.2im 0.0 0.4;
                        0.3+0.2im -0.5 0.1 0.0;
                        0.0 0.1 0.2 -0.6im;
                        0.4 0.0 0.6im -0.7]
        c2 = Circuit(2)
        add!(c2, RXX(Parameter(1)), 1, 2)
        add!(c2, RYY(Parameter(2)), 2, 1)
        em_c, gm_c = expectation_and_gradient(c2, H2, [0.4, -0.7]; method=:adjoint, device=:cpu)
        em_g, gm_g = expectation_and_gradient(c2, H2, [0.4, -0.7]; method=:adjoint, device=:gpu)
        @test em_g ≈ em_c atol=1e-12
        @test gm_g ≈ gm_c atol=1e-10

        # 14-qubit XXZ VQE ansatz CPU vs GPU adjoint verification & timing
        n = 14
        layers = 2
        cx = Circuit(n)
        idx = 0
        for _ in 1:layers
            for q in 1:n
                idx += 1; add!(cx, RY(Parameter(idx)), q)
            end
            for q in 1:(n - 1)
                idx += 1; add!(cx, RXX(Parameter(idx)), q, q + 1)
                idx += 1; add!(cx, RYY(Parameter(idx)), q, q + 1)
                idx += 1; add!(cx, RZZ(Parameter(idx)), q, q + 1)
            end
        end
        xxz_terms = String[]
        xxz_coeffs = Float64[]
        for q in 1:(n - 1)
            for (pa, co) in (('X', 1.0), ('Y', 1.0), ('Z', 0.7))
                s = fill('I', n); s[q] = pa; s[q + 1] = pa
                push!(xxz_terms, join(s)); push!(xxz_coeffs, co)
            end
        end
        h_xxz = PauliSum(n, xxz_terms, xxz_coeffs)
        th = rand(Xoshiro(7), idx) .* 2pi .- pi
        # Warmup
        expectation_and_gradient(cx, h_xxz, th; method=:adjoint, device=:cpu)
        expectation_and_gradient(cx, h_xxz, th; method=:adjoint, device=:gpu)
        t_cpu = @elapsed (e14_c, g14_c) = expectation_and_gradient(cx, h_xxz, th; method=:adjoint, device=:cpu)
        t_gpu = @elapsed (e14_g, g14_g) = expectation_and_gradient(cx, h_xxz, th; method=:adjoint, device=:gpu)
        @test e14_g ≈ e14_c atol=1e-10
        @test g14_g ≈ g14_c atol=1e-9
        println("14q XXZ ($idx params, $(length(h_xxz)) terms): CPU=$(round(1e3*t_cpu; digits=2))ms, GPU=$(round(1e3*t_gpu; digits=2))ms, max|Δg|=$(maximum(abs, g14_g .- g14_c))")
    end

    @testset "CPU defaults with functional CUDA" begin
        aer_ext = Base.get_extension(QuKitAer, :QuKitAerCUDAExt)
        meas_ext = Base.get_extension(QuKitAddons, :MeasurementCUDAExt)
        @test CUDA.functional()
        @test !isnothing(aer_ext)
        @test !isnothing(meas_ext)

        # AerBackend defaults & CPU-only methods
        @test AerBackend() isa AerBackend{Float64, :auto}
        @test AerBackend(method=:density_matrix) isa AerBackend{Float64, :cpu}
        @test AerBackend(method=:stabilizer) isa AerBackend{Float64, :cpu}
        @test_throws ArgumentError AerBackend(method=:density_matrix, device=:gpu)
        @test_throws ArgumentError AerBackend(method=:stabilizer, device=:gpu)
        @test_throws ArgumentError AerBackend(device=:bogus)

        @test isnothing(QuKitAer._resolve_device(:auto))
        @test isnothing(QuKitAer._resolve_device(:cpu))
        @test QuKitAer._resolve_device(:gpu) === aer_ext

        b_default = AerBackend()
        b_auto = AerBackend(device=:auto)
        b_cpu = AerBackend(device=:cpu)
        b_gpu = AerBackend(device=:gpu)
        c14 = brickwall(14)
        v_cpu = evolve(b_cpu, c14)
        @test evolve(b_default, c14) == v_cpu
        @test evolve(b_auto, c14) == v_cpu
        @test evolve(b_gpu, c14) ≈ v_cpu atol=1e-12

        m20 = mps_from_circuit(brickwall(20))
        rng_s = Xoshiro(31)
        th_rot, ph_rot = rand(rng_s, 32, 20), rand(rng_s, 32, 20)
        a_cpu = sample_rotated(b_cpu, m20, th_rot, ph_rot; shots=32, rng=Xoshiro(2))
        @test sample_rotated(b_default, m20, th_rot, ph_rot; shots=32, rng=Xoshiro(2)) == a_cpu
        @test sample_rotated(b_auto, m20, th_rot, ph_rot; shots=32, rng=Xoshiro(2)) == a_cpu

        c14p = Circuit(14)
        add!(c14p, RY(Parameter(1)), 1)
        add!(c14p, RXX(Parameter(2)), 1, 2)
        add!(c14p, CX(), 2, 3)
        h14p = PauliSum(14, ["ZZ" * "I"^12, "XX" * "I"^12], [0.8, -0.5])
        params = [0.3, -0.4]
        for method in (:adjoint, :parameter_shift)
            cpu = expectation_and_gradient(c14p, h14p, params; method, device=:cpu)
            @test expectation_and_gradient(c14p, h14p, params; method) == cpu
            @test expectation_and_gradient(c14p, h14p, params; method, device=:auto) == cpu
        end
        vqe_cpu = optimize_vqe(c14p, h14p, params; device=:cpu, max_iters=2)
        @test optimize_vqe(c14p, h14p, params; max_iters=2) == vqe_cpu
        @test optimize_vqe(c14p, h14p, params; device=:auto, max_iters=2) == vqe_cpu

        @test isnothing(QuKitAddons._resolve_device(:auto))
        @test isnothing(QuKitAddons._resolve_device(:cpu))
        @test QuKitAddons._resolve_device(:gpu) === meas_ext

        rng_sh = Xoshiro(77)
        d = zeros(Float64, 1024, 3, 6)
        for q in 1:6, i in 1:1024
            d[i, rand(rng_sh, 1:3), q] = 1.0
        end
        w = rand(rng_sh, UInt64(0):(UInt64(1) << 6) - 1, 1024, 2)
        batch = ShadowBatch(d, w)
        # Use distinct terms so PauliSum retains all 256 entries.
        terms = [join(axes) * "II" for axes in Iterators.product("IXYZ", "IXYZ", "IXYZ", "IXYZ")]
        h = PauliSum(6, vec(terms), randn(rng_sh, length(terms)))
        rc = shadow_estimate(batch, h; device=:cpu, details=true)
        @test shadow_estimate(batch, h; details=true) == rc
        @test shadow_estimate(batch, h; device=:auto, details=true) == rc
        rg = shadow_estimate(batch, h; device=:gpu, details=true)
        @test rg.terms ≈ rc.terms atol=1e-12
        @test rg.value ≈ rc.value atol=1e-12
    end
end
