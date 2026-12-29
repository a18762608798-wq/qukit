using Test, QuKitCore, QuKitAddons, Random

function _compute_effective_shots(h::PauliSum, bases, shots)
    eff = zeros(Int, length(h.terms))
    for (b, s) in zip(bases, shots)
        for i in eachindex(h.terms)
            if qwc_commutes(b, h.terms[i])
                eff[i] += s
            end
        end
    end
    return eff
end

function _is_xyz(p::PauliString)
    for q in 1:p.nqubits
        p[q] == 'I' && return false
    end
    return true
end

function _random_pauli_sum(rng::AbstractRNG, nqubits::Int, nterms::Int, max_weight::Int)
    terms = PauliString{_nwords_test(nqubits)}[]
    seen = Set{String}()
    alphabet = ('X', 'Y', 'Z')
    while length(terms) < nterms
        chars = fill('I', nqubits)
        w = rand(rng, 1:min(max_weight, nqubits))
        for q in randperm(rng, nqubits)[1:w]
            chars[q] = rand(rng, alphabet)
        end
        s = String(chars)
        if !(s in seen)
            push!(seen, s)
            push!(terms, PauliString(s))
        end
    end
    return PauliSum(nqubits, terms, ones(Float64, length(terms)))
end

_nwords_test(n::Int) = n == 0 ? 0 : ((n - 1) >>> 6) + 1

@testset "fill_idle_bases" begin
    # Empty bases and empty Hamiltonian
    h2 = PauliSum(["XI", "IZ", "ZZ"], ones(3))
    @test isempty(fill_idle_bases(h2, PauliString[]))
    empty_h = PauliSum(3)
    res_empty = fill_idle_bases(empty_h, [PauliString("XIZ"), PauliString("III")])
    @test res_empty == [PauliString("XZZ"), PauliString("ZZZ")]

    # 0-qubit edge case
    h0 = PauliSum(0, [PauliString("")], [1.0])
    @test fill_idle_bases(h0, [PauliString("")]) == [PauliString("")]

    # Dimension mismatch
    @test_throws DimensionMismatch fill_idle_bases(h2, [PauliString("XYZ")])

    # Preserves fixed axes, fills all idle qubits, leaves input untouched
    raw = [PauliString("XI"), PauliString("IY")]
    raw_copy = copy(raw)
    filled = fill_idle_bases(PauliSum(["XI", "XZ", "IY", "ZY"], ones(4)), raw)
    @test raw == raw_copy
    @test length(filled) == 2
    @test all(_is_xyz, filled)
    @test filled[1][2] == 'X' && filled[2][1] == 'Y'
    @test filled[1] == PauliString("XZ") # qubit 1 filled with Z to cover XZ
    @test filled[2] == PauliString("ZY") # qubit 2 filled with Z to cover ZY

    # Already-filled bases returned unchanged
    full = [PauliString("XY"), PauliString("ZZ")]
    @test fill_idle_bases(h2, full) == full

    # Tie favors Z
    htie = PauliSum(["XX", "XY", "XZ"], ones(3))
    ftie = fill_idle_bases(htie, [PauliString("XI")])
    @test ftie[1] == PauliString("XZ")

    # 10-qubit and 50-qubit improvement over default-Z fill
    for (n, m, kw) in ((10, 80, 4), (50, 120, 6))
        rng = MersenneTwister(100 + n)
        h = _random_pauli_sum(rng, n, m, kw)
        groups = group_qwc(h)
        raw_bases = PauliString{_nwords_test(n)}[]
        default_z = PauliString{_nwords_test(n)}[]
        for g in groups
            chars = fill('I', n)
            for idx in g
                t = h.terms[idx]
                for q in 1:n
                    c = t[q]
                    if c != 'I'
                        chars[n - q + 1] = c
                    end
                end
            end
            push!(raw_bases, PauliString(String(chars)))
            push!(default_z, PauliString(replace(String(chars), 'I' => 'Z')))
        end
        t_fill = @elapsed filled_bases = fill_idle_bases(h, raw_bases)
        @test length(filled_bases) == length(raw_bases)
        @test all(_is_xyz, filled_bases)
        # Every original group term remains covered by its filled basis
        for (g, b) in zip(groups, filled_bases)
            for idx in g
                @test qwc_commutes(b, h.terms[idx])
            end
        end
        hits_def = _compute_effective_shots(h, default_z, ones(Int, length(default_z)))
        hits_fill = _compute_effective_shots(h, filled_bases, ones(Int, length(filled_bases)))
        @test all(>=(1), hits_fill)
        @test sum(hits_fill) >= sum(hits_def)
        @test sum(1.0 ./ hits_fill) <= sum(1.0 ./ hits_def) + 1e-12
        @info "fill_idle_bases" nqubits=n nterms=m ngroups=length(groups) obj_default=sum(1.0 ./ hits_def) obj_filled=sum(1.0 ./ hits_fill) elapsed_s=t_fill
    end

    # Multi-word (W = 2) sanity check on 70 qubits
    h70 = PauliSum([
        PauliString("X" * "I"^68 * "Z"),
        PauliString("X" * "I"^68 * "I"),
        PauliString("I" * "I"^68 * "Z"),
    ], ones(3))
    f70 = fill_idle_bases(h70, [PauliString("X" * "I"^69)])
    @test _is_xyz(f70[1])
    @test f70[1][70] == 'X' && f70[1][1] == 'Z'
end

@testset "derandomize_pauli" begin
    # Validation errors
    @test_throws ArgumentError derandomize_pauli(PauliSum(2))
    h_small = PauliSum(["XI", "YZ"], ones(2))
    @test_throws ArgumentError derandomize_pauli(h_small, 0)
    @test_throws ArgumentError derandomize_pauli(h_small, -5)
    @test_throws ArgumentError derandomize_pauli(h_small, 10; eta=0.0)
    @test_throws ArgumentError derandomize_pauli(h_small, 10; eta=-1.0)
    @test_throws ArgumentError derandomize_pauli(h_small, 10; eta=NaN)

    # 0-qubit edge case
    b0, w0 = derandomize_pauli(PauliSum(0, [PauliString("")], [1.0]), 7)
    @test b0 == [PauliString("")]
    @test w0 == [7]

    # Identity-only term
    bi, wi = derandomize_pauli(PauliSum(["III"], [1.0]), 5)
    @test length(bi) == 1 && _is_xyz(bi[1]) && wi == [5]

    # Determinism & full cover vs ensure_full_cover=false
    h_hw = PauliSum(["XXXX", "YYYY", "ZZZZ", "XYZX"], ones(4))
    b_no, w_no = derandomize_pauli(h_hw, 2; ensure_full_cover=false)
    @test sum(w_no) == 2
    @test length(b_no) == length(unique(b_no))
    @test all(_is_xyz, b_no)
    @test all(>=(1), w_no)

    b_yes, w_yes = derandomize_pauli(h_hw, 2; ensure_full_cover=true)
    @test sum(w_yes) >= 2
    @test length(b_yes) == length(unique(b_yes))
    @test all(_is_xyz, b_yes)
    eff_yes = _compute_effective_shots(h_hw, b_yes, w_yes)
    @test all(>=(1), eff_yes)
    # Deterministic output
    b_yes2, w_yes2 = derandomize_pauli(h_hw, 2; ensure_full_cover=true)
    @test b_yes == b_yes2 && w_yes == w_yes2

    # 10-qubit and 50-qubit benchmarks and full coverage
    for (n, m, kw, steps) in ((10, 60, 4, 40), (50, 120, 6, 40))
        rng = MersenneTwister(200 + n)
        h = _random_pauli_sum(rng, n, m, kw)
        t_der = @elapsed bases, weights = derandomize_pauli(h, steps; eta=0.9, ensure_full_cover=true)
        @test length(bases) == length(weights) == length(unique(bases))
        @test all(_is_xyz, bases)
        @test all(>=(1), weights)
        @test sum(weights) >= steps
        eff = _compute_effective_shots(h, bases, weights)
        @test all(>=(1), eff)
        @info "derandomize_pauli" nqubits=n nterms=m steps=steps nbases=length(bases) total_w=sum(weights) min_eff=minimum(eff) elapsed_s=t_der
    end

    # Multi-word (W = 2) sanity check on 70 qubits
    h70 = PauliSum([
        PauliString("X"^70),
        PauliString("Y"^70),
        PauliString("Z"^70),
    ], ones(3))
    b70, w70 = derandomize_pauli(h70, 3; ensure_full_cover=true)
    @test all(_is_xyz, b70)
    @test all(>=(1), _compute_effective_shots(h70, b70, w70))
end

@testset "optimize_joint_qwc" begin
    # Input validation
    h_empty = PauliSum(2)
    @test_throws ArgumentError optimize_joint_qwc(h_empty, [PauliString("ZZ")], 1, 10)

    h2 = PauliSum(["XI", "IZ", "XX"], ones(3))
    @test_throws ArgumentError optimize_joint_qwc(h2, PauliString[], 1, 10)
    @test_throws ArgumentError optimize_joint_qwc(h2, [PauliString("XI"), PauliString("IZ")], 2, 10) # contains I
    @test_throws ArgumentError optimize_joint_qwc(h2, [PauliString("ZZ")], 1, 10) # misses XI, XX
    @test_throws DimensionMismatch optimize_joint_qwc(h2, [PauliString("XYZ")], 1, 10)
    @test_throws ArgumentError optimize_joint_qwc(h2, [PauliString("XZ")], 0, 10)
    @test_throws ArgumentError optimize_joint_qwc(h2, [PauliString("XZ")], 2, 1) # total_shots < num_bases
    @test_throws ArgumentError optimize_joint_qwc(h2, [PauliString("XZ")], 10, 10) # num_bases > 3^2
    @test_throws ArgumentError optimize_joint_qwc(h2, [PauliString("XZ")], 1, 10; expansion_candidates=0)
    @test_throws ArgumentError optimize_joint_qwc(h2, [PauliString("XZ")], 1, 10; max_iterations=-1)
    @test_throws ArgumentError optimize_joint_qwc(h2, [PauliString("XZ")], 1, 10; shot_sweeps=-1)
    @test_throws ArgumentError optimize_joint_qwc(h2, [PauliString("XZ")], 1, 10; tolerance=-1e-9)

    # More useful unique seeds than num_bases
    h_two = PauliSum(["XX", "YY"], ones(2))
    @test_throws ArgumentError optimize_joint_qwc(h_two, [PauliString("XX"), PauliString("YY")], 1, 10)

    # Exceeding useful XYZ settings (1 free qubit => only 3 useful settings)
    h_xi = PauliSum(["XI"], ones(1))
    @test_throws ArgumentError optimize_joint_qwc(h_xi, [PauliString("XX")], 4, 20)
    # Exactly 3 useful settings succeeds
    b3, s3, info3 = optimize_joint_qwc(h_xi, [PauliString("XX")], 3, 20; rng=MersenneTwister(1))
    @test length(b3) == 3 && length(unique(b3)) == 3 && sum(s3) == 20
    @test all(_is_xyz, b3) && all(>=(1), s3)

    # Duplicate and unused seeds discarded before expansion
    seeds = [PauliString("XX"), PauliString("XX"), PauliString("ZZ"), PauliString("YY")]
    b_dup, s_dup, info_dup = optimize_joint_qwc(h_two, seeds, 2, 100; rng=MersenneTwister(2))
    @test info_dup.seed_bases == 2
    @test info_dup.added_bases == 0
    @test length(unique(b_dup)) == 2
    @test sum(s_dup) == 100

    # 0-qubit edge case
    h0 = PauliSum(0, [PauliString("")], [1.0])
    b0, s0, info0 = optimize_joint_qwc(h0, [PauliString("")], 1, 15)
    @test b0 == [PauliString("")] && s0 == [15]
    @test info0.objective ≈ 1.0 / 15.0

    # Boundary: num_bases == 1, num_bases == total_shots, max_iterations == 0, shot_sweeps == 0
    b1, s1, info1 = optimize_joint_qwc(h2, [PauliString("XZ"), PauliString("XX")], 2, 25; rng=MersenneTwister(3))
    @test length(b1) == 2 && sum(s1) == 25 && all(>=(1), s1)

    h2_single = PauliSum(["XI", "IZ", "XZ"], ones(3))
    b1s, s1s, info1s = optimize_joint_qwc(h2_single, [PauliString("XZ")], 1, 25; rng=MersenneTwister(3))
    @test length(b1s) == 1 && s1s == [25] && info1s.objective ≈ 3.0 / 25.0

    beq, seq, infoeq = optimize_joint_qwc(h2_single, [PauliString("XZ")], 2, 2; rng=MersenneTwister(4))
    @test length(beq) == 2 && seq == [1, 1] && sum(seq) == 2

    b0it, s0it, info0it = optimize_joint_qwc(h2_single, [PauliString("XZ")], 2, 50; max_iterations=0, rng=MersenneTwister(5))
    @test info0it.iterations == 0
    @test info0it.objective == info0it.initial_objective

    bs0, ss0, infos0 = optimize_joint_qwc(h2_single, [PauliString("XZ")], 2, 50; shot_sweeps=0, rng=MersenneTwister(6))
    @test all(h_it -> h_it.shot_moves == 0, infos0.history)

    # Reproducibility
    b_r1, s_r1, info_r1 = optimize_joint_qwc(h2_single, [PauliString("XZ")], 3, 200; rng=MersenneTwister(42))
    b_r2, s_r2, info_r2 = optimize_joint_qwc(h2_single, [PauliString("XZ")], 3, 200; rng=MersenneTwister(42))
    @test b_r1 == b_r2 && s_r1 == s_r2 && info_r1.objective == info_r2.objective

    # 50-qubit sparse term: no exponential enumeration during expansion/completion
    h50_sparse = PauliSum(["I"^49 * "X"], ones(1))
    t_sp = @elapsed b_sp, s_sp, info_sp = optimize_joint_qwc(
        h50_sparse, [PauliString("Z"^49 * "X")], 12, 120; rng=MersenneTwister(7),
    )
    @test length(b_sp) == 12 && length(unique(b_sp)) == 12
    @test all(_is_xyz, b_sp) && sum(s_sp) == 120 && all(>=(1), s_sp)
    @test t_sp < 2.0

    # 10-qubit and 50-qubit effectiveness, exact objective, and performance
    for (n, m, kw, extra_bases, total_shots) in ((10, 60, 4, 8, 2000), (50, 100, 5, 10, 4000))
        rng = MersenneTwister(300 + n)
        h = _random_pauli_sum(rng, n, m, kw)
        seed_bases, _ = derandomize_pauli(h, 20; ensure_full_cover=true)
        num_bases = length(seed_bases) + extra_bases
        total_shots = max(total_shots, num_bases * 20)
        t_opt = @elapsed bases, shots, info = optimize_joint_qwc(
            h, seed_bases, num_bases, total_shots; rng=MersenneTwister(2026 + n),
        )
        @test length(bases) == num_bases
        @test length(unique(bases)) == num_bases
        @test length(shots) == num_bases
        @test sum(shots) == total_shots
        @test all(>=(1), shots)
        @test all(_is_xyz, bases)

        eff = _compute_effective_shots(h, bases, shots)
        @test all(>=(1), eff)
        @test info.objective ≈ sum(1.0 ./ eff) atol=1e-11
        @test info.objective <= info.initial_objective + 1e-12

        # Every returned basis covers at least one term
        for b in bases
            @test any(t -> qwc_commutes(b, t), h.terms)
        end

        @info "optimize_joint_qwc" nqubits=n nterms=m seed_bases=info.seed_bases num_bases=num_bases total_shots=total_shots initial_obj=info.initial_objective final_obj=info.objective iterations=info.iterations converged=info.converged elapsed_s=t_opt
    end

    # Multi-word (W = 2) sanity check on 70 qubits
    h70 = PauliSum([
        PauliString("X"^5 * "I"^65),
        PauliString("I"^65 * "Y"^5),
        PauliString("Z"^3 * "I"^64 * "Z"^3),
    ], ones(3))
    seeds70, _ = derandomize_pauli(h70, 3; ensure_full_cover=true)
    b70, s70, info70 = optimize_joint_qwc(h70, seeds70, length(seeds70) + 2, 300; rng=MersenneTwister(99))
    @test length(unique(b70)) == length(seeds70) + 2
    @test sum(s70) == 300 && all(_is_xyz, b70)
    eff70 = _compute_effective_shots(h70, b70, s70)
    @test all(>=(1), eff70)
    @test info70.objective ≈ sum(1.0 ./ eff70) atol=1e-11
end
