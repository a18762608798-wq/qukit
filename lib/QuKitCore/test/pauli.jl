using Test, QuKitCore

@testset "PauliString basics and indexing" begin
    p = PauliString("XYZ")
    @test p isa PauliString{1}
    @test isbitstype(typeof(p))
    @test p.nqubits == 3
    @test length(p) == 3
    @test firstindex(p) == 1
    @test lastindex(p) == 3
    @test eachindex(p) == Base.OneTo(3)
    # Rightmost character is qubit 1
    @test p[1] === 'Z'
    @test p[2] === 'Y'
    @test p[3] === 'X'
    @test String(p) == "XYZ"
    @test p.xmask == (0b110 % UInt64,)
    @test p.zmask == (0b011 % UInt64,)
    @test weight(p) == 3
    @test support(p) == [1, 2, 3]
    @test sprint(show, p) == "PauliString(\"XYZ\")"

    pid = PauliString("IXIZ")
    @test pid[1] === 'Z'
    @test pid[2] === 'I'
    @test pid[3] === 'X'
    @test pid[4] === 'I'
    @test weight(pid) == 2
    @test support(pid) == [1, 3]
    @test String(pid) == "IXIZ"

    # Zero-qubit identity
    p0 = PauliString("")
    @test p0 isa PauliString{0}
    @test p0.nqubits == 0
    @test p0.xmask == ()
    @test p0.zmask == ()
    @test String(p0) == ""
    @test weight(p0) == 0
    @test support(p0) == Int[]
    @test commutes(p0, p0)
    @test qwc_commutes(p0, p0)
    @test pauli_mul(p0, p0) == (Complex{Int8}(1, 0), p0)
    @test_throws BoundsError p0[1]

    # Direct mask constructor
    pm = PauliString(3, (0b110 % UInt64,), (0b011 % UInt64,))
    @test pm == p
    @test hash(pm) == hash(p)

    # SubString input
    sub = SubString("IIXYZII", 3, 5)
    @test PauliString(sub) == p

    # Bounds and validation errors
    @test_throws BoundsError p[0]
    @test_throws BoundsError p[4]
    @test_throws ArgumentError PauliString("x")
    @test_throws ArgumentError PauliString("XAZ")
    @test_throws ArgumentError PauliString("XαZ")
    @test_throws ArgumentError PauliString("X Z")
    @test_throws ArgumentError PauliString{1}(-1, (UInt64(0),), (UInt64(0),))
    @test_throws ArgumentError PauliString{1}(0, (UInt64(0),), (UInt64(0),))
    @test_throws ArgumentError PauliString{0}(1, (), ())
    @test_throws ArgumentError PauliString{1}(65, (UInt64(0),), (UInt64(0),))
    @test_throws ArgumentError PauliString{1}(3, (UInt64(1) << 3,), (UInt64(0),))
    @test_throws ArgumentError PauliString{1}(3, (UInt64(0),), (UInt64(1) << 10,))
    @test_throws ArgumentError PauliString{2}(65, (UInt64(0), UInt64(2)), (UInt64(0), UInt64(0)))
end

@testset "PauliString algebraic multiplication and phases" begin
    single = Dict(
        'I' => [1 0; 0 1] .+ 0im,
        'X' => [0 1; 1 0] .+ 0im,
        'Y' => [0 -im; im 0],
        'Z' => [1 0; 0 -1] .+ 0im,
    )
    paulis = ('I', 'X', 'Y', 'Z')

    # All 16 single-qubit multiplication rules and exact phases
    for a in paulis, b in paulis
        pa = PauliString(string(a))
        pb = PauliString(string(b))
        phase, prod = pauli_mul(pa, pb)
        @test phase isa Complex{Int8}
        @test phase in (Complex{Int8}(1, 0), Complex{Int8}(0, 1), Complex{Int8}(-1, 0), Complex{Int8}(0, -1))
        @test phase * single[only(String(prod))] == single[a] * single[b]
        @test commutes(pa, pb) == (single[a] * single[b] == single[b] * single[a])
        @test qwc_commutes(pa, pb) == commutes(pa, pb)
    end

    # Explicit phase checks
    @test pauli_mul(PauliString("X"), PauliString("Y")) == (Complex{Int8}(0, 1), PauliString("Z"))
    @test pauli_mul(PauliString("Y"), PauliString("X")) == (Complex{Int8}(0, -1), PauliString("Z"))
    @test pauli_mul(PauliString("Y"), PauliString("Z")) == (Complex{Int8}(0, 1), PauliString("X"))
    @test pauli_mul(PauliString("Z"), PauliString("Y")) == (Complex{Int8}(0, -1), PauliString("X"))
    @test pauli_mul(PauliString("Z"), PauliString("X")) == (Complex{Int8}(0, 1), PauliString("Y"))
    @test pauli_mul(PauliString("X"), PauliString("Z")) == (Complex{Int8}(0, -1), PauliString("Y"))
    @test pauli_mul(PauliString("Y"), PauliString("Y")) == (Complex{Int8}(1, 0), PauliString("I"))

    # Two-qubit matrix verification for all 256 pairs
    kron_pauli(s::String) = kron(single[s[1]], single[s[2]])
    two_strs = [string(c2, c1) for c2 in paulis for c1 in paulis]
    for sa in two_strs, sb in two_strs
        pa = PauliString(sa)
        pb = PauliString(sb)
        phase, prod = pauli_mul(pa, pb)
        ma = kron_pauli(sa)
        mb = kron_pauli(sb)
        @test phase * kron_pauli(String(prod)) == ma * mb
        @test commutes(pa, pb) == (ma * mb == mb * ma)
        qwc_expected = all(single[sa[i]] * single[sb[i]] == single[sb[i]] * single[sa[i]] for i in 1:2)
        @test qwc_commutes(pa, pb) == qwc_expected
        if qwc_commutes(pa, pb)
            @test commutes(pa, pb)
        end
    end

    # Global commuting but NOT qubit-wise commuting
    xx = PauliString("XX")
    zz = PauliString("ZZ")
    @test commutes(xx, zz)
    @test !qwc_commutes(xx, zz)
    @test pauli_mul(xx, zz) == (Complex{Int8}(-1, 0), PauliString("YY"))
    @test pauli_mul(zz, xx) == (Complex{Int8}(-1, 0), PauliString("YY"))

    # Associativity across 3-qubit strings
    a = PauliString("XYZ")
    b = PauliString("ZXY")
    c = PauliString("YYX")
    p_ab, r_ab = pauli_mul(a, b)
    p_ab_c, r_ab_c = pauli_mul(r_ab, c)
    p_bc, r_bc = pauli_mul(b, c)
    p_a_bc, r_a_bc = pauli_mul(a, r_bc)
    @test r_ab_c == r_a_bc
    @test p_ab * p_ab_c == p_bc * p_a_bc

    # Dimension mismatch checks across same and different W
    @test_throws DimensionMismatch commutes(PauliString("X"), PauliString("XX"))
    @test_throws DimensionMismatch qwc_commutes(PauliString("X"), PauliString("XX"))
    @test_throws DimensionMismatch pauli_mul(PauliString("X"), PauliString("XX"))
    @test_throws DimensionMismatch commutes(PauliString("X"^64), PauliString("X"^65))
    @test_throws DimensionMismatch qwc_commutes(PauliString("X"^64), PauliString("X"^65))
    @test_throws DimensionMismatch pauli_mul(PauliString("X"^64), PauliString("X"^65))
end

@testset "Cross 64-bit word boundary" begin
    for n in (63, 64, 65, 127, 128, 129, 200)
        expected_w = ((n - 1) >>> 6) + 1
        chars = fill('I', n)
        active = unique(sort(filter(<=(n), [1, 63, 64, 65, n])))
        for q in active
            chars[n - q + 1] = q == 1 ? 'X' : (q == 64 ? 'Y' : 'Z')
        end
        s = String(chars)
        p = PauliString(s)
        @test p isa PauliString{expected_w}
        @test p.nqubits == n
        @test String(p) == s
        @test weight(p) == length(active)
        @test support(p) == active
        for q in active
            @test p[q] === s[n - q + 1]
        end
        q_idle = n > 2 ? 2 : 1
        if !(q_idle in active)
            @test p[q_idle] === 'I'
        end
    end

    # Bit 64 and bit 65 interaction in 128-qubit strings
    make_str(n, assignments) = begin
        c = fill('I', n)
        for (q, ch) in assignments
            c[n - q + 1] = ch
        end
        String(c)
    end

    p_a = PauliString(make_str(128, [(64, 'X'), (65, 'Z')]))
    p_b = PauliString(make_str(128, [(64, 'Y'), (65, 'X')]))
    # On qubit 64: X*Y = +i Z; on qubit 65: Z*X = +i Y; product phase = i*i = -1
    phase, prod = pauli_mul(p_a, p_b)
    @test phase == Complex{Int8}(-1, 0)
    @test prod == PauliString(make_str(128, [(64, 'Z'), (65, 'Y')]))
    @test commutes(p_a, p_b)
    @test !qwc_commutes(p_a, p_b)

    # Anti-commuting only on qubit 65 (word 2)
    p_c = PauliString(make_str(128, [(64, 'X'), (65, 'X')]))
    p_d = PauliString(make_str(128, [(64, 'X'), (65, 'Y')]))
    @test !commutes(p_c, p_d)
    @test !qwc_commutes(p_c, p_d)
    ph_cd, prod_cd = pauli_mul(p_c, p_d)
    @test ph_cd == Complex{Int8}(0, 1)
    @test prod_cd == PauliString(make_str(128, [(65, 'Z')]))
    @test support(prod_cd) == [65]

    # Exact 64-qubit all-Y self-product across 1 word and 200-qubit all-Y across 4 words
    for n in (64, 128, 200)
        py = PauliString("Y"^n)
        ph, pr = pauli_mul(py, py)
        @test ph == Complex{Int8}(1, 0)
        @test pr == PauliString("I"^n)
        @test weight(pr) == 0
        @test isempty(support(pr))
    end

    # Word boundary phase cancellation: 3 qubits with X*Y=+iZ across words 1,2,3 -> i^3 = -i
    pa3 = PauliString(make_str(192, [(1, 'X'), (65, 'X'), (129, 'X')]))
    pb3 = PauliString(make_str(192, [(1, 'Y'), (65, 'Y'), (129, 'Y')]))
    ph3, pr3 = pauli_mul(pa3, pb3)
    @test ph3 == Complex{Int8}(0, -1)
    @test pr3 == PauliString(make_str(192, [(1, 'Z'), (65, 'Z'), (129, 'Z')]))
    @test support(pr3) == [1, 65, 129]
end

@testset "PauliSum columnar storage and iteration" begin
    # String constructor with real coefficients
    s = PauliSum(["XX", "YY"], [1.0, 2.0])
    @test s isa PauliSum{1,Float64}
    @test s.nqubits == 2
    @test length(s) == 2
    @test !isempty(s)
    @test eltype(s) == Tuple{PauliString{1},Float64}
    @test s.terms == [PauliString("XX"), PauliString("YY")]
    @test s.coeffs == [1.0, 2.0]
    @test collect(s) == [(PauliString("XX"), 1.0), (PauliString("YY"), 2.0)]

    # PauliString vector constructor with complex coefficients
    sc = PauliSum([PauliString("XY"), PauliString("IZ")], [1.0 + 2.0im, -0.5im])
    @test sc isa PauliSum{1,ComplexF64}
    @test sc.nqubits == 2
    @test collect(sc) == [(PauliString("XY"), 1.0 + 2.0im), (PauliString("IZ"), -0.5im)]

    # Combining duplicates and dropping zeros
    sd = PauliSum(["XX", "YY", "XX", "ZZ", "YY"], [1.0, 2.0, 3.0, 0.0, -2.0])
    @test length(sd) == 1
    @test collect(sd) == [(PauliString("XX"), 4.0)]

    # All terms cancelling to empty PauliSum preserving nqubits
    se = PauliSum(["XZ", "XZ"], [1.5 + 0.5im, -1.5 - 0.5im])
    @test isempty(se)
    @test length(se) == 0
    @test se.nqubits == 2
    @test se isa PauliSum{1,ComplexF64}
    @test isempty(collect(se))

    # Explicit empty constructor
    empty3 = PauliSum(3)
    @test empty3 isa PauliSum{1,ComplexF64}
    @test empty3.nqubits == 3
    @test isempty(empty3)
    empty130 = PauliSum(130, Float32)
    @test empty130 isa PauliSum{3,Float32}
    @test empty130.nqubits == 130
    @test isempty(empty130)
    @test PauliSum(0, Int) isa PauliSum{0,Int}

    # Explicit nqubits with empty vectors
    @test PauliSum(2, String[], Float64[]) == PauliSum(2, Float64)
    @test PauliSum(2, PauliString{1}[], ComplexF64[]) == PauliSum(2, ComplexF64)

    # Order-independent equality and consistent hashing
    s1 = PauliSum(["XX", "YY"], [1.0, 2.0])
    s2 = PauliSum(["YY", "XX"], [2.0, 1.0])
    s3 = PauliSum(["XX", "YY"], [1, 2])
    @test s1 == s2
    @test hash(s1) == hash(s2)
    @test s1 == s3
    @test hash(s1) == hash(s3)
    @test s1 != PauliSum(["XX", "YY"], [1.0, 3.0])
    @test PauliSum(2) != PauliSum(3)

    # Multi-word PauliSum
    p1 = PauliString("X" * "I"^64)
    p2 = PauliString("I"^64 * "Z")
    sw = PauliSum([p1, p2], [0.5, -0.5im])
    @test sw isa PauliSum{2,ComplexF64}
    @test sw.nqubits == 65
    @test collect(sw) == [(p1, 0.5 + 0.0im), (p2, -0.5im)]

    # show methods
    @test occursin("PauliSum", sprint(show, s))
    plain = sprint(show, MIME("text/plain"), s)
    @test occursin("XX", plain) && occursin("YY", plain)

    # Input validation
    @test_throws DimensionMismatch PauliSum(["XX", "YY"], [1.0])
    @test_throws DimensionMismatch PauliSum([PauliString("XX")], [1.0, 2.0])
    @test_throws DimensionMismatch PauliSum(["X", "ZZ"], [1.0, 1.0])
    @test_throws DimensionMismatch PauliSum([PauliString("X"), PauliString("X"^65)], [1.0, 1.0])
    @test_throws DimensionMismatch PauliSum(3, ["XX"], [1.0])
    @test_throws DimensionMismatch PauliSum(3, [PauliString("XX")], [1.0])
    @test_throws ArgumentError PauliSum(String[], Float64[])
    @test_throws ArgumentError PauliSum(PauliString{1}[], Float64[])
    @test_throws ArgumentError PauliSum(["AB"], [1.0])
    @test_throws ArgumentError PauliSum(-1)
    @test_throws ArgumentError PauliSum{1,Float64}(65, PauliString{1}[], Float64[])
    @test_throws DimensionMismatch PauliSum{1,Float64}(2, [PauliString("X")], [1.0])
    @test_throws DimensionMismatch PauliSum{1,Float64}(2, [PauliString("XX")], [1.0, 2.0])
end
