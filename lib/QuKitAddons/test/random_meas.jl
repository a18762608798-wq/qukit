using Test, Random, LinearAlgebra, Statistics, NPZ, QuKitCore, QuKitAddons

# Helper: random Haar 2x2 unitary via ZYZ parameterization
function _rm_rand_haar_u2(rng::AbstractRNG)::Matrix{ComplexF64}
    θ = 2.0 * acos(sqrt(rand(rng)))
    ϕ = 2π * rand(rng)
    λ = 2π * rand(rng)
    γ = 2π * rand(rng)
    c, s = cos(θ / 2), sin(θ / 2)
    return cis(γ) * ComplexF64[c -cis(λ)*s; cis(ϕ)*s cis(ϕ+λ)*c]
end

# Helper: build a random sparse HistGroup
function _rm_make_hist_group(
    rng::AbstractRNG, N::Int, NU::Int, NM::Int;
    max_unique::Int=min(NM, 16), shared_pairs::Bool=false,
)::HistGroup
    settings = Array{ComplexF64,4}(undef, NU, N, 2, 2)
    measurements = Vector{HistData}(undef, NU)
    key_mask = N == 64 ? typemax(UInt64) : ((UInt64(1) << N) - UInt64(1))
    for s in 1:NU
        if shared_pairs && iseven(N)
            for p in 1:(N ÷ 2)
                U = _rm_rand_haar_u2(rng)
                settings[s, 2p - 1, :, :] = U
                settings[s, 2p, :, :] = U
            end
        else
            for j in 1:N
                settings[s, j, :, :] = _rm_rand_haar_u2(rng)
            end
        end
        n_uniq = rand(rng, 1:max_unique)
        pool = UInt64[]
        seen = Set{UInt64}()
        while length(pool) < n_uniq
            k = rand(rng, UInt64) & key_mask
            if k ∉ seen
                push!(seen, k)
                push!(pool, k)
            end
        end
        sort!(pool)
        counts = ones(Int64, n_uniq)
        rem = NM - n_uniq
        for _ in 1:rem
            counts[rand(rng, 1:n_uniq)] += 1
        end
        measurements[s] = HistData(pool, counts, NM, N)
    end
    return HistGroup(measurements, settings, N, NU, NM)
end

function _rm_write_hist_npz(path::String, h::HistGroup; trivial=nothing, plain=nothing)
    keys_all = UInt64[k for d in h.measurements for k in d.keys]
    counts_all = Int64[c for d in h.measurements for c in d.counts]
    offs_all = Int64[0; cumsum([length(d.keys) for d in h.measurements])]
    dict = Dict{String,Any}(
        "format_version" => Int64(1),
        "measurement_hist_keys" => keys_all,
        "measurement_hist_counts" => counts_all,
        "measurement_hist_offsets" => offs_all,
        "measurement_settings" => h.settings,
        "meas_indices" => Int64.(collect(0:h.N-1)),
        "num_shots" => Int64(h.NM),
    )
    if !isnothing(trivial)
        dict["trivial_hist_keys"] = UInt64[k for d in trivial.measurements for k in d.keys]
        dict["trivial_hist_counts"] = Int64[c for d in trivial.measurements for c in d.counts]
        dict["trivial_hist_offsets"] = Int64[0; cumsum([length(d.keys) for d in trivial.measurements])]
        dict["trivial_measurement_settings"] = trivial.settings
    end
    if !isnothing(plain)
        dict["trivial_plain_hist_keys"] = UInt64[k for d in plain.measurements for k in d.keys]
        dict["trivial_plain_hist_counts"] = Int64[c for d in plain.measurements for c in d.counts]
        dict["trivial_plain_hist_offsets"] = Int64[0; cumsum([length(d.keys) for d in plain.measurements])]
    end
    npzwrite(path, dict)
    return path
end

function _rm_h1(rows)
    uk = sort(unique(rows))
    HistData(UInt64.(uk), Int64[sum(==(k), rows) for k in uk], length(rows), 1)
end

function _rm_hm(mat)
    n = size(mat, 2)
    keys = UInt64[sum(row[j] << (j - 1) for j in 1:n) for row in eachrow(mat)]
    uk = sort(unique(keys))
    HistData(uk, Int64[sum(==(k), keys) for k in uk], length(keys), n)
end

_rm_hg(d::HistData) = HistGroup([d], zeros(ComplexF64, 1, d.n, 2, 2), d.n, 1, d.nm)

function _rm_pauli_matrix(p::AbstractString)::Matrix{ComplexF64}
    mats = Dict(
        'I' => ComplexF64[1 0; 0 1],
        'X' => ComplexF64[0 1; 1 0],
        'Y' => ComplexF64[0 -im; im 0],
        'Z' => ComplexF64[1 0; 0 -1],
    )
    M = ComplexF64[1;;]
    for i in length(p):-1:1
        M = kron(M, mats[p[i]])
    end
    return M
end

@testset "random_meas: HistData / HistGroup / ops" begin
    d = _rm_hm([0 1; 1 1; 0 0; 1 0; 0 1])
    @test hist_bit(UInt64(0b1010), 1) == 0
    @test hist_bit(UInt64(0b1010), 2) == 1
    @test hist_bit(UInt64(0b1010), 4) == 1
    @test hist_dist(UInt64(0b1010), UInt64(0b0110)) == 2

    perm = [2, 1]
    pk = permute_hist_keys(UInt64[0b01, 0b10, 0b11], perm, 2)
    @test pk == UInt64[0b10, 0b01, 0b11]

    rng = MersenneTwister(1)
    g = _rm_make_hist_group(rng, 4, 5, 20)
    red = reduce_to_subsystem(g, [3, 1])
    @test (red.N, red.NU, red.NM) == (2, 5, 20)
    @test red.settings[:, 1, :, :] == g.settings[:, 3, :, :]
    @test red.settings[:, 2, :, :] == g.settings[:, 1, :, :]

    # Operators
    R = create_reflect_op(4)
    A = create_adjacent_swap_op(4)
    @test R * R ≈ I(16)
    @test A * A ≈ I(16)
    @test R == R'
    @test A == A'
    @test create_reflect_op([:q1, :q2, :q3, :q4]) == R
    @test create_adjacent_swap_op([:q1, :q2, :q3, :q4]) == A
    # Reflect exchanges site 1 (bit 0) with site 4 (bit 3): |0001> -> |1000>
    v = zeros(ComplexF64, 16); v[0b0001 + 1] = 1.0
    @test R * v == (w = zeros(ComplexF64, 16); w[0b1000 + 1] = 1.0; w)
    # Adjacent swap exchanges (1,2) and (3,4): |0001> -> |0010>
    @test A * v == (w = zeros(ComplexF64, 16); w[0b0010 + 1] = 1.0; w)

    uT = create_unitary_part_reversal_op([1, 3], 4)
    @test uT == create_unitary_part_reversal_op([1, 3], [:a, :b, :c, :d])
    @test uT ≈ _rm_pauli_matrix("YIYI")
    @test uT * uT' ≈ I(16)
end

@testset "random_meas: data I/O (hist-v1)" begin
    rng = MersenneTwister(2)
    h1 = _rm_make_hist_group(rng, 4, 4, 32)
    t1 = _rm_make_hist_group(rng, 4, 4, 32)
    p1 = _rm_make_hist_group(rng, 4, 4, 32)
    h2 = _rm_make_hist_group(rng, 4, 4, 64)

    mktempdir() do dir
        f1 = _rm_write_hist_npz(joinpath(dir, "exp1.npz"), h1; trivial=t1, plain=p1)
        f2 = _rm_write_hist_npz(joinpath(dir, "exp2.npz"), h2)
        f1_no_triv = _rm_write_hist_npz(joinpath(dir, "plain.npz"), h1)

        g, t, p = import_hist_group(f1)
        @test (g.N, g.NU, g.NM) == (4, 4, 32)
        @test !isnothing(t) && !isnothing(p)
        @test g.settings == h1.settings
        @test p.settings == t1.settings

        g_nt, t_nt, p_nt = import_hist_group(f1_no_triv)
        @test isnothing(t_nt) && isnothing(p_nt)
        @test (g_nt.N, g_nt.NU, g_nt.NM) == (4, 4, 32)

        @test_throws AssertionError import_hist_pair(f1, f2)
        ga, gb, ta, tb, pa = import_hist_pair(f1, f1; permuted_order=[4, 3, 2, 1])
        @test ga.NM == gb.NM == 32
        @test ga.settings[:, 1, :, :] == h1.settings[:, 4, :, :]
        @test !isnothing(ta) && !isnothing(tb) && !isnothing(pa)
    end
end

@testset "random_meas: calibration and Hamming kernels" begin
    @test get_f0(_rm_hg(_rm_h1([0, 0, 0, 1])), [1]) ≈ [0.75]
    @test get_R_purity(_rm_hg(_rm_h1([0, 0, 1, 1])), [1]) ≈ [1 / 3]
    @test get_R_reflect(_rm_hg(_rm_hm([0 0; 0 1; 1 1])), [1], [2]) ≈ [2 / 3]
    @test get_R_mirror(_rm_hg(_rm_hm([0 0; 0 1; 1 1])), [1], [2]) ≈ [2 / 3]
    ga = _rm_hg(_rm_h1([0, 0, 1]))
    gb = _rm_hg(_rm_h1([0, 1, 1]))
    @test get_R_cross(ga, gb, [1]) ≈ [4 / 9]

    x, y = get_xy(2 / 3, 0.0, 0.0)
    @test x ≈ 2.0 && y ≈ -1.0
    @test_throws AssertionError get_xy(1.0, 1.0, 1.0)

    res = [0 1; 1 1; 0 0; 1 0; 0 1]
    outs = [Vector(res[k, :]) for k in 1:size(res, 1)]
    NM = length(outs)
    K = [prod(a[i] == b[i] ? 2.0 : -1.0 for i in 1:2) for a in outs, b in outs]
    brute_bias = (sum(K) - sum(K[i, i] for i in 1:NM)) / (NM * (NM - 1))
    d = _rm_hm(res)
    @test get_overlap_robust(d, d, [2.0, 2.0], [-1.0, -1.0]; apply_bias_correction=true) ≈ brute_bias atol=1e-12
    @test get_overlap(d, d; apply_bias_correction=true) ≈ brute_bias atol=1e-12
    @test get_overlap(d, d; apply_bias_correction=false) ≈ sum(K) / NM^2 atol=1e-12
    @test get_reversal_hamming(d, d) ≈ sum(K) / NM^2 atol=1e-12

    brute_ref = sum(2.0 * (-2.0)^(-(o[1] != o[2])) for o in outs) / NM
    @test get_reflect_robust(d, [1], [2], [2.0], [-1.0]) ≈ brute_ref atol=1e-12
    @test get_reflect_hamming(d) ≈ brute_ref atol=1e-12

    # get_purity_xy / get_reflect_xy / get_cross_xy sanity
    rng = MersenneTwister(3)
    tr1 = _rm_make_hist_group(rng, 4, 8, 20)
    tr2 = _rm_make_hist_group(rng, 4, 8, 20)
    xs, ys = get_purity_xy(tr1, 1:4)
    @test length(xs) == length(ys) == 4
    rx, ry = get_reflect_xy(tr1, [1, 3], [2, 4])
    @test (rx, ry) == get_mirror_xy(tr1, [1, 3], [2, 4])
    cx, cy = get_cross_xy(tr1, tr2, 1:4)
    @test length(cx) == length(cy) == 4
end

@testset "random_meas: Shadow algebra, moments, and factorized Paulis" begin
    rng = MersenneTwister(42)
    h = _rm_make_hist_group(rng, 4, 8, 32)
    G = [0.97, 0.91, 1.0, 0.88]
    shadows = get_dense_shadows(h; G=G)
    @test length(shadows) == 8
    @test all(sh -> abs(tr(sh.rho) - 1.0) < 1e-12, shadows)
    @test all(sh -> maximum(abs.(sh.rho - sh.rho')) < 1e-12, shadows)
    @test get_dense_shadows(h, [:a, :b, :c, :d]; G=G)[1].rho ≈ shadows[1].rho atol=1e-14

    # Partial transpose involution
    pt = partial_transpose(shadows[1], [1, 3])
    @test partial_transpose(pt, [1, 3]).rho ≈ shadows[1].rho atol=1e-14

    # Trace product vs explicit matrix product
    @test get_trace_product(shadows[1], shadows[2]) ≈ tr(shadows[1].rho * shadows[2].rho) atol=1e-13
    @test get_trace_product(shadows[1], shadows[2], shadows[3]) ≈ tr(shadows[1].rho * shadows[2].rho * shadows[3].rho) atol=1e-13
    O = create_adjacent_swap_op(4)
    @test get_trace_product(shadows[1]; O=O) ≈ tr(O * shadows[1].rho) atol=1e-13

    # O(NU) modified_get_purity_shadow matches O(NU^2) modified_get_trace_moment(k=2)
    p_fast, b_fast, s_fast = modified_get_purity_shadow(shadows; is_compute_sem=true)
    p_gen, b_gen, s_gen = modified_get_trace_moment(shadows, 2; is_compute_sem=true)
    @test p_fast ≈ p_gen atol=1e-12
    @test b_fast ≈ b_gen atol=1e-12
    @test s_fast ≈ s_gen atol=1e-12

    # k=1 trace moment matches mean trace
    m1, _, m1_sem = modified_get_trace_moment(shadows, 1; O=O, is_compute_sem=true)
    exps = [real(tr(O * sh.rho)) for sh in shadows]
    @test m1 ≈ mean(exps) atol=1e-12
    @test m1_sem ≈ std(exps) / sqrt(length(exps)) atol=1e-12

    # Factorized Pauli & Hamiltonian match dense Shadow expectation exactly
    paulis = ["IIII", "XIII", "IYII", "IIZI", "IIIX", "XYZI", "ZZII", "IXYZ", "YYYY"]
    coeffs = [0.5, -1.2, 0.7, 0.3, -0.4, 1.1, -0.8, 0.25, 0.6]
    fac_vals = get_pauli_expect_factorized(h, paulis; G=G)
    ref_vals = [mean(real(tr(_rm_pauli_matrix(p) * sh.rho)) for sh in shadows) for p in paulis]
    @test fac_vals ≈ ref_vals atol=1e-12
    @test get_pauli_expect_factorized(h, "XYZI"; G=G) ≈ ref_vals[6] atol=1e-12

    h_est, h_sem = get_hamiltonian_expect_factorized(h, paulis, coeffs; G=G, is_compute_sem=true)
    per_s = [sum(c * real(tr(_rm_pauli_matrix(p) * sh.rho)) for (p, c) in zip(paulis, coeffs)) for sh in shadows]
    @test h_est ≈ mean(per_s) atol=1e-12
    @test h_sem ≈ std(per_s) / sqrt(length(per_s)) atol=1e-12

    # Large N=16 matrix-free smoke test
    h16 = _rm_make_hist_group(rng, 16, 4, 32)
    v16 = get_pauli_expect_factorized(h16, ["X" * "I"^15, "Z"^4 * "I"^12])
    @test length(v16) == 2 && all(isfinite, v16)

    # Validation checks
    @test_throws ArgumentError get_pauli_expect_factorized(h, ["XYZ"])
    @test_throws ArgumentError get_pauli_expect_factorized(h, ["IXYA"])
    @test_throws AssertionError get_hamiltonian_expect_factorized(h, ["IIII"], [1.0, 2.0])
    @test_throws AssertionError get_pauli_expect_factorized(h, ["IIII"]; G=[0.5, 1.0, 1.0, 1.0])
end

@testset "random_meas: high-level estimators & compat signatures" begin
    rng = MersenneTwister(99)
    h = _rm_make_hist_group(rng, 4, 8, 32; shared_pairs=true)
    h2 = _rm_make_hist_group(rng, 4, 8, 32; shared_pairs=true)
    G = modified_get_calibration_vector(h)
    @test length(G) == 4 && all(isfinite, G)

    # Compat ξ argument produces identical results to primary signature
    ξ = [:q1, :q2, :q3, :q4]
    @test get_purity_shadow(h, G; is_compute_sem=true) == get_purity_shadow(h, ξ, G; is_compute_sem=true)
    @test get_purity_shadow(h, G) == get_purity_shadow(h, nothing, G)
    @test get_reflect_shadow(h, G; is_compute_sem=true) == get_reflect_shadow(h, ξ, G; is_compute_sem=true)
    @test get_z_r_shadow(h, G; is_compute_sem=true) == get_z_r_shadow(h, ξ, G; is_compute_sem=true)
    @test get_reversal_shadow(h, G; is_compute_sem=true) == get_reversal_shadow(h, ξ, G; is_compute_sem=true)
    @test get_z_t_shadow(h, G; is_compute_sem=true) == get_z_t_shadow(h, ξ, G; is_compute_sem=true)

    # Shadow reversal matches brute-force O(NU^2) pair sum
    shs = get_dense_shadows(h; G=G)
    uT = create_unitary_part_reversal_op([1, 3], 4)
    pairs_sum = 0.0
    for a in 1:length(shs), b in 1:length(shs)
        a == b && continue
        bt = partial_transpose(shs[b], [1, 3]).rho
        pairs_sum += real(tr(shs[a].rho * uT * bt * uT'))
    end
    rev_brute = pairs_sum / (length(shs) * (length(shs) - 1))
    @test get_reversal_shadow(h, G) ≈ rev_brute rtol=1e-12 atol=1e-12

    # Hamming estimators run and match std/mean semantics
    p_h, p_hs = get_purity_hamming(h; is_compute_sem=true)
    @test isfinite(p_h) && p_hs >= 0
    r_h, r_hs = get_reflect_hamming(h; is_compute_sem=true)
    @test isfinite(r_h) && r_hs >= 0
    zr_h, zr_hb, zr_hs = get_z_r_hamming(h; is_compute_sem=true)
    @test isfinite(zr_h) && isfinite(zr_hb) && zr_hs >= 0
    rv_h, rv_hs = get_reversal_hamming(h, h2; is_compute_sem=true)
    @test isfinite(rv_h) && rv_hs >= 0
    zt_h, zt_hb, zt_hs = get_z_t_hamming(h, h2; is_compute_sem=true)
    @test isfinite(zt_h) && isfinite(zt_hb) && zt_hs >= 0

    # File & directory overloads
    mktempdir() do dir
        f1 = _rm_write_hist_npz(joinpath(dir, "sample_exp1.npz"), h; trivial=h, plain=h)
        f2 = _rm_write_hist_npz(joinpath(dir, "sample_exp2.npz"), h2; trivial=h2)
        @test get_purity_shadow(f1) ≈ get_purity_shadow(h) atol=1e-12
        @test get_reflect_shadow(f1) ≈ get_reflect_shadow(h) atol=1e-12
        @test get_z_r_shadow(f1; is_compute_sem=true)[1] ≈ get_z_r_shadow(h; is_compute_sem=true)[1] atol=1e-12
        @test get_reversal_shadow(f1) ≈ get_reversal_shadow(h) atol=1e-12
        @test get_z_t_shadow(f1; is_compute_sem=true)[1] ≈ get_z_t_shadow(h; is_compute_sem=true)[1] atol=1e-12
        @test get_purity_hamming(f1) ≈ p_h atol=1e-12
        @test get_reflect_hamming(f1) ≈ r_h atol=1e-12
        @test get_z_r_hamming(f1; is_compute_sem=true)[1] ≈ zr_h atol=1e-12
        @test get_reversal_hamming(f1, f2) ≈ rv_h atol=1e-12
        @test get_z_t_hamming(f1, f2; is_compute_sem=true)[1] ≈ zt_h atol=1e-12

        # Directory mode
        vals_zr, sems_zr = get_z_r_hamming(dir; is_compute_sem=true)
        @test length(vals_zr) == 2 && length(sems_zr) == 2
        vals_zt, sems_zt = get_z_t_hamming(dir; is_compute_sem=true)
        @test length(vals_zt) == 1 && length(sems_zt) == 1
        @test vals_zt[1] ≈ zt_h atol=1e-12
    end
end

@testset "random_meas: joint jackknife (bias correction + calibration resampling)" begin
    function _rm_drop(h::HistGroup, k::Int)
        idx = [i for i in 1:h.NU if i != k]
        return HistGroup(h.measurements[idx], h.settings[idx, :, :, :], h.N, length(idx), h.NM)
    end
    function _rm_bf_jk(est, loos)
        n = length(loos)
        sem = sqrt((n - 1)^2 / n * var(loos))
        vj = n * est - (n - 1) * mean(loos)
        return est, est - vj, sem
    end
    # Build well-conditioned product-|0...0⟩ target/reference histograms with realistic noise
    function _rm_sample_zero_group(rng, N, NU, NM; settings=nothing, p_flip=0.03)
        if isnothing(settings)
            settings = Array{ComplexF64}(undef, NU, N, 2, 2)
            for s in 1:NU, q in 1:N
                Z = randn(rng, ComplexF64, 2, 2)
                F = qr(Z)
                U = Matrix(F.Q)
                settings[s, q, :, :] = U
            end
        end
        datas = Vector{HistData}(undef, NU)
        for s in 1:NU
            counts = Dict{UInt64,Int}()
            for _ in 1:NM
                key = UInt64(0)
                for q in 1:N
                    p0 = abs2(settings[s, q, 1, 1]) * (1 - p_flip) + abs2(settings[s, q, 2, 1]) * p_flip
                    bit = rand(rng) < p0 ? 0 : 1
                    key |= UInt64(bit) << (q - 1)
                end
                counts[key] = get(counts, key, 0) + 1
            end
            ks = sort!(collect(keys(counts)))
            vs = [counts[k] for k in ks]
            datas[s] = HistData(ks, vs, NM, N)
        end
        return HistGroup(datas, settings, N, NU, NM)
    end

    rng = MersenneTwister(2026)
    NU, NM = 10, 128
    # Shared-pair settings for Z_R Hamming
    settings_sh = Array{ComplexF64}(undef, NU, 4, 2, 2)
    for s in 1:NU, pair in 1:2
        U = Matrix(qr(randn(rng, ComplexF64, 2, 2)).Q)
        settings_sh[s, 2pair - 1, :, :] = U
        settings_sh[s, 2pair, :, :] = U
    end
    g_sh = _rm_sample_zero_group(rng, 4, NU, NM; settings=settings_sh, p_flip=0.04)
    t_sh = _rm_sample_zero_group(rng, 4, NU, NM; settings=settings_sh, p_flip=0.03)

    # 1) Z_R Hamming mitigated: joint_zr_hamming & get_z_r_hamming kwargs vs brute force
    est_zr = get_z_r_hamming(g_sh; trivial=t_sh, is_mitigation=true, is_compute_sem=false)
    loos_zr = [get_z_r_hamming(_rm_drop(g_sh, k); trivial=_rm_drop(t_sh, k), is_mitigation=true, is_compute_sem=false) for k in 1:NU]
    e_bf, b_bf, s_bf = _rm_bf_jk(est_zr, loos_zr)
    vj, bj, sj = joint_zr_hamming(g_sh, t_sh, true)
    @test isapprox(vj, e_bf - b_bf; atol=1e-12)
    @test isapprox(bj, b_bf; atol=1e-12)
    @test isapprox(sj, s_bf; atol=1e-12)
    @test get_z_r_hamming(g_sh; trivial=t_sh, is_mitigation=true, is_compute_sem=true, resample_calibration=true, bias_correct=true) == (vj, bj, sj)
    e_kw, b_kw, s_kw = get_z_r_hamming(g_sh; trivial=t_sh, is_mitigation=true, is_compute_sem=true, resample_calibration=true, bias_correct=false)
    @test isapprox(e_kw, e_bf; atol=1e-12) && isapprox(b_kw, b_bf; atol=1e-12) && isapprox(s_kw, s_bf; atol=1e-12)

    # Unmitigated bias_correct=true
    vu, bu, su = get_z_r_hamming(g_sh; is_compute_sem=true, bias_correct=false)
    vuc, buc, suc = get_z_r_hamming(g_sh; is_compute_sem=true, bias_correct=true)
    @test isapprox(vuc, vu - bu; atol=1e-13) && isapprox(buc, bu; atol=1e-13) && isapprox(suc, su; atol=1e-13)

    # 2) Purity Hamming mitigated
    go = reduce_to_subsystem(g_sh, [1, 3])
    to = reduce_to_subsystem(t_sh, [1, 3])
    est_ph = get_purity_hamming(go; trivial=to, is_mitigation=true, is_compute_sem=false)
    loos_ph = [get_purity_hamming(_rm_drop(go, k); trivial=_rm_drop(to, k), is_mitigation=true, is_compute_sem=false) for k in 1:NU]
    ep_bf, bp_bf, sp_bf = _rm_bf_jk(est_ph, loos_ph)
    vp, sp = joint_purity_hamming(go; trivial=to, is_mitigation=true)
    @test isapprox(vp, ep_bf - bp_bf; atol=1e-12) && isapprox(sp, sp_bf; atol=1e-12)
    @test get_purity_hamming(go; trivial=to, is_mitigation=true, is_compute_sem=true, resample_calibration=true, bias_correct=true) == (vp, sp)

    # 3) Z_T Hamming mitigated
    g_p1 = _rm_sample_zero_group(rng, 4, NU, NM; settings=settings_sh, p_flip=0.04)
    g_p2 = _rm_sample_zero_group(rng, 4, NU, NM; settings=settings_sh, p_flip=0.04)
    t_p1 = _rm_sample_zero_group(rng, 4, NU, NM; settings=settings_sh, p_flip=0.03)
    t_p2 = _rm_sample_zero_group(rng, 4, NU, NM; settings=settings_sh, p_flip=0.03)
    est_zt = get_z_t_hamming(g_p1, g_p2; trivial1=t_p1, trivial2=t_p2, is_mitigation=true, is_compute_sem=false)
    loos_zt = [get_z_t_hamming(_rm_drop(g_p1, k), _rm_drop(g_p2, k); trivial1=_rm_drop(t_p1, k), trivial2=_rm_drop(t_p2, k), is_mitigation=true, is_compute_sem=false) for k in 1:NU]
    ezt_bf, bzt_bf, szt_bf = _rm_bf_jk(est_zt, loos_zt)
    vzt, bzt, szt = joint_zt_hamming(g_p1, g_p2; t1=t_p1, t2=t_p2, is_mitigation=true)
    @test isapprox(vzt, ezt_bf - bzt_bf; atol=1e-12)
    @test isapprox(bzt, bzt_bf; atol=1e-12)
    @test isapprox(szt, szt_bf; atol=1e-12)
    @test get_z_t_hamming(g_p1, g_p2; trivial1=t_p1, trivial2=t_p2, is_mitigation=true, is_compute_sem=true, resample_calibration=true, bias_correct=true) == (vzt, bzt, szt)

    # 4) Shadow purity, Z_R, Z_T mitigated
    g_in = _rm_sample_zero_group(rng, 4, NU, NM; p_flip=0.04)
    t_in = _rm_sample_zero_group(rng, 4, NU, NM; settings=g_in.settings, p_flip=0.03)
    gio = reduce_to_subsystem(g_in, [1, 3])
    tio = reduce_to_subsystem(t_in, [1, 3])
    est_ps = get_purity_shadow(gio, modified_get_calibration_vector(tio); is_compute_sem=false)
    loos_ps = [get_purity_shadow(_rm_drop(gio, k), modified_get_calibration_vector(_rm_drop(tio, k)); is_compute_sem=false) for k in 1:NU]
    eps_bf, bps_bf, sps_bf = _rm_bf_jk(est_ps, loos_ps)
    vps, sps = joint_purity_shadow(gio; trivial=tio, is_mitigation=true)
    @test isapprox(vps, eps_bf - bps_bf; atol=1e-12) && isapprox(sps, sps_bf; atol=1e-12)
    @test get_purity_shadow(gio; trivial=tio, is_compute_sem=true, resample_calibration=true, bias_correct=true) == (vps, sps)

    Gf = modified_get_calibration_vector(t_in)
    est_zrs = get_z_r_shadow(g_in, Gf; is_compute_sem=false)
    est_zts = get_z_t_shadow(g_in, Gf; is_compute_sem=false)
    loos_zrs = [get_z_r_shadow(_rm_drop(g_in, k), modified_get_calibration_vector(_rm_drop(t_in, k)); is_compute_sem=false) for k in 1:NU]
    loos_zts = [get_z_t_shadow(_rm_drop(g_in, k), modified_get_calibration_vector(_rm_drop(t_in, k)); is_compute_sem=false) for k in 1:NU]
    ezrs_bf, bzrs_bf, szrs_bf = _rm_bf_jk(est_zrs, loos_zrs)
    ezts_bf, bzts_bf, szts_bf = _rm_bf_jk(est_zts, loos_zts)
    vr, sr, vt, st = joint_shadow_mbti(g_in, t_in, true)
    @test isapprox(vr, ezrs_bf - bzrs_bf; atol=1e-12) && isapprox(sr, szrs_bf; atol=1e-12)
    @test isapprox(vt, ezts_bf - bzts_bf; atol=1e-12) && isapprox(st, szts_bf; atol=1e-12)
    vr_kw, br_kw, sr_kw = get_z_r_shadow(g_in; trivial=t_in, is_compute_sem=true, resample_calibration=true, bias_correct=true)
    vt_kw, bt_kw, st_kw = get_z_t_shadow(g_in; trivial=t_in, is_compute_sem=true, resample_calibration=true, bias_correct=true)
    @test isapprox(vr_kw, vr; atol=1e-13) && isapprox(br_kw, bzrs_bf; atol=1e-12) && isapprox(sr_kw, sr; atol=1e-13)
    @test isapprox(vt_kw, vt; atol=1e-13) && isapprox(bt_kw, bzts_bf; atol=1e-12) && isapprox(st_kw, st; atol=1e-13)

    # 5) Filepath overloads forward resample_calibration & bias_correct
    mktempdir() do dir
        f = _rm_write_hist_npz(joinpath(dir, "in.npz"), g_in; trivial=t_in)
        @test get_z_r_shadow(f; is_mitigation=true, is_compute_sem=true, resample_calibration=true, bias_correct=true) == (vr_kw, br_kw, sr_kw)
        @test get_z_t_shadow(f; is_mitigation=true, is_compute_sem=true, resample_calibration=true, bias_correct=true) == (vt_kw, bt_kw, st_kw)
    end
end

@testset "random_meas: xxz_initial_state" begin
    c_tri = xxz_initial_state(8; pidx=1)
    c_top = xxz_initial_state(8; pidx=-1)
    c_afm = xxz_initial_state(8; pidx=0)
    @test c_tri.nqubits == 8 && count(op -> op.gate isa CX, c_tri.ops) == 4
    @test c_top.nqubits == 8 && count(op -> op.gate isa CX, c_top.ops) == 3
    @test c_afm.nqubits == 8 && count(op -> op.gate isa CX, c_afm.ops) == 7
    @test_throws ArgumentError xxz_initial_state(8; pidx=2)
    @test_throws AssertionError xxz_initial_state(3; pidx=1)
end
