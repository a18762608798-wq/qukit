using Test, QuKitCore, Random

function _mock_topology()
    # Sparse 0-based physical IDs: 0, 1, 2, 3, 4, 5, 10(dead), 11, 12, 13
    # Internal 1-based mapping:
    #   1->0, 2->1, 3->2, 4->3, 5->4, 6->5, 7->10(dead), 8->11, 9->12, 10->13
    qubits = Dict{String,Any}(
        "Q0"  => Dict("label" => "Q0",  "index" => 0,  "T1" => 70.0, "T2" => 15.0, "fidelity" => 0.998, "readout g_fidelity" => 0.97, "readout e_fidelity" => 0.95, "coordinate" => [0, 0]),
        "Q1"  => Dict("label" => "Q1",  "index" => 1,  "T1" => 65.0, "T2" => 12.0, "fidelity" => 0.996, "readout g_fidelity" => 0.96, "readout e_fidelity" => 0.94, "coordinate" => [1, 0]),
        "Q2"  => Dict("label" => "Q2",  "index" => 2,  "T1" => 55.0, "T2" => 10.0, "fidelity" => 0.994, "readout g_fidelity" => 0.95, "readout e_fidelity" => 0.93, "coordinate" => [2, 0]),
        "Q3"  => Dict("label" => "Q3",  "index" => 3,  "T1" => 80.0, "T2" => 20.0, "fidelity" => 0.999, "readout g_fidelity" => 0.98, "readout e_fidelity" => 0.96, "coordinate" => [2, 1]),
        "Q4"  => Dict("label" => "Q4",  "index" => 4,  "T1" => 60.0, "T2" => 11.0, "fidelity" => 0.995, "readout g_fidelity" => 0.96, "readout e_fidelity" => 0.94, "coordinate" => [1, 1]),
        "Q5"  => Dict("label" => "Q5",  "index" => 5,  "T1" => 50.0, "T2" => 9.0,  "fidelity" => 0.990, "readout g_fidelity" => 0.94, "readout e_fidelity" => 0.92, "coordinate" => [0, 1]),
        "Q10" => Dict("label" => "Q10", "T1" => 0.0, "T2" => 0.0, "fidelity" => 0.0, "coordinate" => [3, 0]), # dead, index inferred from label
        "Q11" => Dict("label" => "Q11", "index" => 11, "T1" => 72.0, "T2" => 14.0, "fidelity" => 0.997, "readout g_fidelity" => 0.97, "readout e_fidelity" => 0.95, "coordinate" => [0, 2]),
        "Q12" => Dict("label" => "Q12", "index" => 12, "T1" => 75.0, "T2" => 16.0, "fidelity" => 0.997, "readout g_fidelity" => 0.97, "readout e_fidelity" => 0.95, "coordinate" => [1, 2]),
        "Q13" => Dict("label" => "Q13", "index" => 13, "T1" => 40.0, "T2" => 6.0,  "fidelity" => 0.985, "readout g_fidelity" => 0.91, "readout e_fidelity" => 0.89, "coordinate" => [2, 2]),
    )
    couplers = Dict{String,Any}(
        "C0"  => Dict("qubits_index" => [0, 1], "fidelity" => 0.985),
        "C0b" => Dict("qubits_index" => [1, 0], "fidelity" => 0.990), # duplicate pair -> max retained
        "C1"  => Dict("qubits_index" => [1, 2], "fidelity" => 0.980),
        "C2"  => Dict("qubits_index" => [2, 3], "fidelity" => 0.975),
        "C3"  => Dict("qubits_index" => [3, 4], "fidelity" => 0.988),
        "C4"  => Dict("qubits_index" => [4, 5], "fidelity" => 0.982),
        "C5"  => Dict("qubits_index" => [5, 0], "fidelity" => 0.986),
        "C6"  => Dict("qubits_index" => [1, 4], "fidelity" => 0.970), # chord -> creates two 4-rings and one 6-ring
        "C7"  => Dict("qubits_index" => [5, 11], "fidelity" => 0.978),
        "C8"  => Dict("qubits_index" => [11, 12], "fidelity" => 0.984),
        "C9"  => Dict("qubits_index" => [12, 4], "fidelity" => 0.981),
        "C10" => Dict("qubits_index" => [12, 13], "fidelity" => 0.940), # low fidelity edge
        "C11" => Dict("qubits_index" => [13, 3], "fidelity" => 0.0),    # zero fidelity edge
        "C12" => Dict("qubits_index" => [2, 10], "fidelity" => 0.995),  # incident to dead Q10
        "C13" => Dict("qubits_index" => [99, 100], "fidelity" => 0.999), # unknown endpoints ignored
        "C14" => Dict("qubits_index" => [0, 0], "fidelity" => 0.999),   # self-loop ignored
    )
    return Dict{String,Any}(
        "calibration_time" => "2026-12-29T10:00:00",
        "qubits_info" => qubits,
        "couplers_info" => couplers,
        "priority_qubits" => [
            [0, 1, 2, 3],
            [0, 1, 2, 3, 4],
            [0, 1, 2],
            [2, 10, 11, 12], # invalid (dead qubit)
        ],
    )
end

@testset "Topology parsing and index conversion" begin
    raw = _mock_topology()
    topo = parse_topology(raw)
    @test length(topo.qubits) == 10
    @test topo.calibration_time == "2026-12-29T10:00:00"
    @test topo.index_to_physical == [0, 1, 2, 3, 4, 5, 10, 11, 12, 13]
    @test to_internal(topo, 0) == 1
    @test to_internal(topo, 10) == 7
    @test to_internal(topo, 13) == 10
    @test to_physical(topo, [1, 2, 7, 10]) == [0, 1, 10, 13]
    @test to_internal(topo, [0, 1, 10, 13]) == [1, 2, 7, 10]
    @test_throws KeyError to_internal(topo, 999)
    @test_throws BoundsError to_physical(topo, 0)
    @test_throws BoundsError to_physical(topo, 11)

    # Duplicate coupler pair keeps max fidelity deterministically
    @test topo.edges[(1, 2)] == 0.990
    # Zero-fidelity, self-loop, and unknown-endpoint edges excluded
    @test !haskey(topo.edges, (4, 10))
    @test !haskey(topo.edges, (1, 1))
    # Priority chain with dead qubit still parsed as internal indices, filtered at validation
    @test length(topo.priority_chains) == 4
    @test to_physical(topo, topo.priority_chains[1]) == [0, 1, 2, 3]

    # Symbol keys support
    sym_raw = Dict(
        :qubits_info => Dict(
            :Q0 => Dict(:T1 => 50, :T2 => 10, :fidelity => 0.99, :coordinate => [0, 0]),
            :Q5 => Dict(:T1 => 60, :T2 => 12, :fidelity => 0.99, :coordinate => [1, 0]),
        ),
        :couplers_info => Dict(:C0 => Dict(:qubits_index => [0, 5], :fidelity => 0.98)),
    )
    st = parse_topology(sym_raw)
    @test st.index_to_physical == [0, 5]
    @test st.edges == Dict((1, 2) => 0.98)
end

@testset "Dead qubit detection and threshold filtering" begin
    topo = parse_topology(_mock_topology())
    @test is_dead_qubit(topo, 7)
    @test !is_dead_qubit(topo, 1)
    @test is_dead_qubit(Dict("T1" => 0, "T2" => nothing, "fidelity" => 0.0))

    edges0 = usable_edges(topo)
    @test !haskey(edges0, (3, 7)) # dead endpoint filtered
    @test haskey(edges0, (9, 10)) # 0.940 passes default

    flt = TopologyFilter(; min_edge_fidelity=0.975, min_qubit_fidelity=0.992, min_t1=52.0, min_t2=10.0, min_readout_fidelity=0.94)
    edges_f = usable_edges(topo; filter=flt)
    @test !haskey(edges_f, (9, 10)) # edge 0.940 < 0.975 and Q13 fails qubit thresholds
    @test !haskey(edges_f, (2, 5))  # edge 0.970 < 0.975
    @test !haskey(edges_f, (5, 6))  # Q5 has T1=50 < 52
    @test haskey(edges_f, (1, 2))
    @test haskey(edges_f, (2, 3))
    @test haskey(edges_f, (3, 4))
    @test haskey(edges_f, (4, 5))

    ftopo = filter_topology(topo; filter=flt)
    @test ftopo.index_to_physical == topo.index_to_physical
    @test !chain_is_valid([1, 2, 3, 4], topo; min_edge_fidelity=0.985)
    @test chain_is_valid([1, 2, 3, 4], topo; min_edge_fidelity=0.975)
    @test !chain_is_valid([3, 7, 8, 9], topo)
    @test !chain_is_valid([1, 2, 1, 2], topo)
    @test !chain_is_valid([1, 2, 99], topo)
    @test_throws ArgumentError TopologyFilter(; min_edge_fidelity=1.5)
end

@testset "build_chains and find_rings deduplication & ranking" begin
    topo = parse_topology(_mock_topology())

    # Conservative expansion
    c_cons, dropped = build_chains(topo, 4, 5; expansion=:conservative)
    @test isempty(dropped)
    @test to_physical(topo, c_cons[1]) == [0, 1, 2, 3]
    @test all(c -> chain_is_valid(c, topo), c_cons)
    @test length(unique(c_cons)) == length(c_cons)

    # Slide expansion
    c_slide, _ = build_chains(topo, 4, 6; expansion=:slide)
    @test c_slide[1] == [1, 2, 3, 4]
    @test length(c_slide) >= 3
    @test all(c -> chain_is_valid(c, topo), c_slide)
    @test length(unique(c_slide)) == length(c_slide)

    # Multi-seed accepts both :multi_seed and "multi-seed"
    c_ms1, _ = build_chains(topo, 4, 8; expansion=:multi_seed)
    c_ms2, _ = build_chains(topo, 4, 8; expansion="multi-seed")
    @test c_ms1 == c_ms2
    @test [2, 3, 4, 5] in c_ms1 # slice of 5-chain [1,2,3,4,5]
    @test all(c -> chain_is_valid(c, topo), c_ms1)

    # Sample expansion is deterministic for same seed and respects dedup_reverse
    c_s1, _ = build_chains(topo, 4, 5; expansion=:sample, seed=42)
    c_s2, _ = build_chains(topo, 4, 5; expansion=:sample, seed=42)
    @test c_s1 == c_s2
    @test all(c -> chain_is_valid(c, topo), c_s1)
    c_srev, _ = build_chains(topo, 4, 5; expansion=:sample, seed=42, dedup_reverse=true)
    keys_rev = Set(min(c, reverse(c)) for c in c_srev)
    @test length(keys_rev) == length(c_srev)

    # Invalid seed is recorded in dropped and falls back to greedy walk
    raw_bad_seed = _mock_topology()
    raw_bad_seed["priority_qubits"] = [[2, 10, 11, 12]]
    topo_bad = parse_topology(raw_bad_seed)
    c_fb, dropped_fb = build_chains(topo_bad, 4, 3; expansion=:conservative)
    @test length(dropped_fb) == 1
    @test length(c_fb) == 1
    @test chain_is_valid(c_fb[1], topo_bad)

    # Ring enumeration: canonicalized, no rotation/reflection duplicates
    rings4 = find_rings(topo, 4)
    @test length(rings4) == 3
    for r in rings4
        @test ring_is_valid(r, topo)
        @test r[1] == minimum(r)
        @test r[2] < r[end]
    end
    @test length(unique(rings4)) == 3
    rings4_fid = find_rings(topo, 4; rank_by=:fidelity)
    edges = usable_edges(topo)
    fsum(r) = sum(edges[(min(r[i], r[mod1(i + 1, length(r))]), max(r[i], r[mod1(i + 1, length(r))]))] for i in eachindex(r))
    @test issorted(fsum.(rings4_fid); rev=true)

    rings6 = find_rings(topo, 6)
    @test length(rings6) >= 2
    @test all(r -> ring_is_valid(r, topo), rings6)

    # Ring dispatch & rejections
    r_top, r_drop = build_chains(topo, 4, 2; expansion=:sample, shape=:ring)
    @test isempty(r_drop)
    @test length(r_top) == 2
    @test r_top == rings4_fid[1:2]
    @test_throws ArgumentError find_rings(topo, 3)
    @test_throws ArgumentError find_rings(topo, 5)
    @test_throws ArgumentError build_chains(topo, 4, 2; expansion=:slide, shape=:ring)
    @test_throws ArgumentError build_chains(topo, 5, 2; expansion=:sample, shape=:ring)
end

@testset "Stabilizer and GHZ benchmark circuits" begin
    # Little-endian check: rightmost char = qubit 1
    labs4 = stabilizer_labels(4)
    @test labs4 == ["IIZX", "IZXZ", "ZXZI", "XZII"]
    p4 = stabilizer_paulis(4)
    @test p4[1][1] == 'X' && p4[1][2] == 'Z' && p4[1][3] == 'I'

    rlabs4 = stabilizer_labels(4; ring=true)
    @test rlabs4 == ["ZIZX", "IZXZ", "ZXZI", "XZIZ"]
    @test_throws ArgumentError stabilizer_labels(3; ring=true)
    @test_throws ArgumentError stabilizer_labels(1)

    cs = build_stabilizer_circuits(4)
    @test cs.kind === :stabilizer_chain
    @test sort!(collect(keys(cs.circuits))) == [:allone, :allzero, :stab_g0, :stab_g1]
    @test length(cs.stab_groups) == 2
    @test sum(length, values(cs.stab_groups)) == 4
    @test build_circuits(4; ring=true).kind === :stabilizer_ring

    # GHZ circuits
    ghz_z = build_ghz_circuit(4; meas_basis=:z, layout=:linear)
    @test ghz_z.nqubits == 4 && ghz_z.nclbits == 4
    @test count(op -> op.gate isa CX, ghz_z.ops) == 3
    @test count(op -> op.gate isa Measure, ghz_z.ops) == 4

    ghz_star = build_ghz_circuit(4; meas_basis=:x, layout=:star, phi=0.25)
    @test count(op -> op.gate isa CX && op.qubits[1] == 1, ghz_star.ops) == 3
    @test count(op -> op.gate isa RZ, ghz_star.ops) == 4
    @test count(op -> op.gate isa RY, ghz_star.ops) == 4

    angles = [0.0, pi / 8, pi / 4, 3pi / 8]
    gcset = build_ghz_circuits(4; parity_angles=angles)
    @test gcset.kind === :ghz
    @test haskey(gcset.circuits, :z_basis) && haskey(gcset.circuits, :x_basis)
    @test haskey(gcset.circuits, :allzero) && haskey(gcset.circuits, :allone)
    @test all(k -> haskey(gcset.circuits, Symbol("parity_$k")), eachindex(angles))
    @test_throws ArgumentError build_ghz_circuit(1)
    @test_throws ArgumentError build_ghz_circuit(3; meas_basis=:bad)
    @test_throws ArgumentError build_ghz_circuit(3; layout=:grid)
end

@testset "Counts-based fidelity scoring and ranking" begin
    # Little-endian check: rightmost char is qubit 1
    @test expectation_from_counts("IZ", Dict("01" => 75, "10" => 25)) ≈ -0.5
    @test expectation_from_counts("ZI", Dict("01" => 75, "10" => 25)) ≈ 0.5
    @test expectation_from_counts("ZZ", Dict("00" => 50, "11" => 50)) ≈ 1.0
    @test expectation_from_counts("II", Dict("00" => 30, "11" => 70)) ≈ 1.0

    # Wide (> 64 qubit) Pauli string works without UInt64 overflow
    wide_p = PauliString("Z" * "I"^68 * "Z")
    @test wide_p.nqubits == 70
    @test expectation_from_counts(wide_p, Dict("1" * "0"^68 * "1" => 10, "1" * "0"^68 * "0" => 10)) ≈ 0.0

    # Stabilizer scoring (matches qmeas formula)
    cs = build_stabilizer_circuits(8)
    perfect = Dict(
        :stab_g0 => Dict("00000000" => 1024),
        :stab_g1 => Dict("00000000" => 1024),
        :allzero => Dict("00000000" => 1024),
        :allone  => Dict("11111111" => 1024),
    )
    sc = score_stabilizer(perfect, cs)
    @test sc.stab_mean ≈ 1.0
    @test sc.readout_fid ≈ 1.0
    @test sc.score ≈ 1.0

    # String keys accepted as well
    deg = Dict(
        "stab_g0" => Dict("00000000" => 1024),
        "stab_g1" => Dict("00000000" => 1024),
        "allzero" => Dict("00000000" => 512, "00000001" => 512),
        "allone"  => Dict("11111111" => 1024),
    )
    sc2 = score_chain(deg, cs.stab_groups; shots=1024, w_stab=0.8, w_ro=0.2)
    @test sc2.readout_fid ≈ 0.75
    @test sc2.score ≈ 0.8 * sc2.stab_mean + 0.2 * 0.75
    @test_throws ArgumentError score_chain(deg, cs.stab_groups; w_stab=0.7, w_ro=0.2)

    # GHZ witness scoring
    gz = Dict("0000" => 480, "1111" => 420, "0001" => 100) # P = 0.9
    gx = Dict("0000" => 450, "1111" => 450, "0001" => 100) # ⟨XXXX⟩ = (900 - 100)/1000 = 0.8
    gsc = score_ghz(gz, gx)
    @test gsc.population ≈ 0.9
    @test gsc.coherence ≈ 0.8
    @test gsc.fidelity ≈ 0.85
    @test gsc.readout_fid === nothing
    @test gsc.score ≈ 0.85

    gsc_ro = score_ghz(gz, gx; counts_allzero=Dict("0000" => 950, "0001" => 50), counts_allone=Dict("1111" => 950, "1110" => 50), w_ghz=0.8, w_ro=0.2)
    @test gsc_ro.readout_fid ≈ 0.95
    @test gsc_ro.score ≈ 0.8 * 0.85 + 0.2 * 0.95

    # GHZ parity oscillation fit recovers coherence amplitude even with phase drift alpha
    n = 4
    alpha = 0.6
    amp = 0.8
    angles = [0.0, pi / (2n), pi / n, 3pi / (2n)]
    gcset = build_ghz_circuits(n; parity_angles=angles)
    cmap = Dict{Symbol,Any}(
        :z_basis => Dict("0000" => 500, "1111" => 500),
        :x_basis => Dict("0000" => 500, "1111" => 500),
    )
    for (k, phi) in enumerate(angles)
        target_ev = amp * cos(n * phi + alpha)
        c_even = round(Int, 1000 * (1 + target_ev) / 2)
        c_odd = 1000 - c_even
        cmap[Symbol("parity_$k")] = Dict("0000" => c_even, "0001" => c_odd)
    end
    gpf = score_ghz(cmap, gcset)
    @test gpf.coherence ≈ amp atol=5e-3
    @test gpf.fidelity ≈ (1.0 + amp) / 2 atol=5e-3
    @test length(gpf.parity_values) == length(angles)

    # Deterministic ranking with tie-break
    topo = parse_topology(_mock_topology())
    r1 = ChainBenchmarkResult("ChipA", topo, [1, 2, 3, 4], 1000, 0.90)
    r2 = ChainBenchmarkResult("ChipB", topo, [2, 3, 4, 5], 1000, 0.95)
    r3 = ChainBenchmarkResult("ChipA", topo, [1, 2, 5, 4], 1000, 0.95)
    ranked = rank_chains([r1, r2, r3])
    @test [r.chip for r in ranked] == ["ChipA", "ChipB", "ChipA"]
    @test ranked[1].physical_chain == to_physical(topo, [1, 2, 5, 4])
    @test_throws ArgumentError rank_chains(ChainBenchmarkResult[])
end
