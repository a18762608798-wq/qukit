using Test, QuKitCore, QuKitAer
import LinearAlgebra

@testset "Right-canonical MPS" begin
    @testset "Qubit order and right orthogonality" begin
        c = Circuit(4)
        add!(c, H(), 4)
        add!(c, CX(), 4, 1)
        m = mps_from_circuit(c)
        expected = zeros(ComplexF64, 16)
        expected[[1, 10]] .= inv(sqrt(2))
        @test m isa RightCanonicalMPS{Float64}
        @test mps_to_statevector(m) ≈ expected
        @test max_bond_dim(m) == 2
        @test expectation(m, PauliString("XIIX")) ≈ 1
        @test expectation(m, PauliString("YIIY")) ≈ -1
        @test expectation(m, PauliString("ZIIZ")) ≈ 1
        @test abs(expectation(m, PauliString("ZIII"))) < 1e-12
        @test expectation(m, PauliString("IIZI")) ≈ 1
        @test size(first(m.tensors), 1) == size(last(m.tensors), 3) == 1
        for tensor in m.tensors
            left, physical, right = size(tensor)
            @test physical == 2
            matrix = reshape(tensor, left, 2 * right)
            @test matrix * matrix' ≈ Matrix{ComplexF64}(LinearAlgebra.I, left, left)
        end

        single = Circuit(1)
        add!(single, H(), 1)
        add!(single, S(), 1)
        @test expectation(mps_from_circuit(single), PauliString("Y")) ≈ 1
    end

    @testset "Dense statevector and Pauli cross-checks" begin
        c = Circuit(5)
        add!(c, U3(0.31, -0.42, 0.53), 1)
        add!(c, RX(-0.47), 2)
        add!(c, RY(0.63), 3)
        add!(c, H(), 4)
        add!(c, Y(), 5)
        add!(c, CX(), 3, 2)
        add!(c, CX(), 4, 1)
        add!(c, CZ(), 1, 5)
        add!(c, RZZ(-0.82), 5, 2)
        add!(c, SWAP(), 4, 2)
        add!(c, RZ(0.25), 3)
        add!(c, CX(), 2, 5)

        dense = evolve(AerBackend(), c)
        m = mps_from_circuit(c)
        @test mps_to_statevector(m) ≈ dense
        for (precision, tolerance) in ((Float32, 5e-6), (Float16, 2e-3))
            smaller = mps_from_circuit(c; precision)
            @test smaller isa RightCanonicalMPS{precision}
            @test mps_to_statevector(smaller) ≈ dense atol=tolerance
        end
        local_paulis = Dict(
            'I' => Matrix{ComplexF64}(LinearAlgebra.I, 2, 2),
            'X' => ComplexF64[0 1; 1 0],
            'Y' => ComplexF64[0 -im; im 0],
            'Z' => ComplexF64[1 0; 0 -1],
        )
        for label in ("IIIII", "YIIXX", "XIIYI", "IZZZI", "IZIII")
            matrix = foldl(LinearAlgebra.kron, (local_paulis[ch] for ch in label))
            expected = real(LinearAlgebra.dot(dense, matrix * dense))
            @test expectation(m, PauliString(label)) ≈ expected atol=1e-12
        end
    end

    @testset "Schmidt truncation and normalization" begin
        c = Circuit(5)
        add!(c, RY(0.2), 5)
        add!(c, CX(), 5, 2)
        full = mps_from_circuit(c; cutoff=0)
        @test max_bond_dim(full) == 2
        @test abs(mps_to_statevector(full)[19]) ≈ sin(0.1)
        for truncated in (mps_from_circuit(c; max_bond_dim=1), mps_from_circuit(c; cutoff=0.11))
            @test max_bond_dim(truncated) == 1
            expected = zeros(ComplexF64, 32)
            expected[1] = 1
            @test mps_to_statevector(truncated) ≈ expected
            @test expectation(truncated, PauliString("IIIII")) ≈ 1
        end

        c = Circuit(4)
        add!(c, RY(0.4), 1)
        add!(c, CX(), 1, 3)
        add!(c, H(), 2)
        add!(c, CX(), 2, 4)
        @test max_bond_dim(mps_from_circuit(c)) == 4
        bond_limited = mps_from_circuit(c; max_bond_dim=2)
        @test max_bond_dim(bond_limited) == 2
        expected = zeros(ComplexF64, 16)
        expected[[1, 11]] .= inv(sqrt(2))
        @test mps_to_statevector(bond_limited) ≈ expected

        c = Circuit(70)
        add!(c, H(), 70)
        add!(c, CX(), 70, 1)
        m = mps_from_circuit(c; max_bond_dim=2)
        @test max_bond_dim(m) == 2
        @test expectation(m, PauliString("X" * "I"^68 * "X")) ≈ 1
        @test_throws ArgumentError mps_to_statevector(m)
    end

    @testset "Boundaries and invalid inputs" begin
        c = Circuit(2; nclbits=1)
        m = mps_from_circuit(c)
        @test mps_to_statevector(m) == ComplexF64[1, 0, 0, 0]
        @test max_bond_dim(m) == 1
        @test_throws DimensionMismatch expectation(m, PauliString("I"))
        @test_throws DimensionMismatch RightCanonicalMPS([zeros(ComplexF64, 2, 2, 1)])
        @test_throws DimensionMismatch RightCanonicalMPS([zeros(ComplexF64, 1, 3, 1)])
        @test_throws DimensionMismatch RightCanonicalMPS([zeros(ComplexF64, 1, 2, 2)])
        @test_throws DimensionMismatch RightCanonicalMPS([
            zeros(ComplexF64, 1, 2, 2), zeros(ComplexF64, 1, 2, 1),
        ])
        @test_throws ArgumentError mps_from_circuit(c; max_bond_dim=0)
        @test_throws ArgumentError mps_from_circuit(c; max_bond_dim=1.5)
        @test_throws ArgumentError mps_from_circuit(c; cutoff=-1)
        @test_throws ArgumentError mps_from_circuit(c; cutoff=Inf)
        @test_throws ArgumentError mps_from_circuit(c; precision=Int)
        measure!(c, 1, 1)
        @test_throws ArgumentError mps_from_circuit(c)
    end
end
