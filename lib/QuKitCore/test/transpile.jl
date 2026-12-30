using Test, QuKitCore, Random
import LinearAlgebra

function _tp_eval_unitary(c::Circuit)::Matrix{ComplexF64}
    n = c.nqubits
    d = 1 << n
    U = Matrix{ComplexF64}(LinearAlgebra.I, d, d)
    for op in c.ops
        op.gate isa Measure && continue
        M = Matrix{ComplexF64}(gate_matrix(op.gate, Float64))
        if length(op.qubits) == 1
            q = op.qubits[1]
            bit = 1 << (n - q)
            for k in 0:(d - 1)
                (k & bit) == 0 || continue
                i0 = k + 1
                i1 = k + bit + 1
                for col in 1:d
                    v0 = U[i0, col]
                    v1 = U[i1, col]
                    U[i0, col] = M[1, 1] * v0 + M[1, 2] * v1
                    U[i1, col] = M[2, 1] * v0 + M[2, 2] * v1
                end
            end
        elseif length(op.qubits) == 2
            q1, q2 = op.qubits
            b1 = 1 << (n - q1)
            b2 = 1 << (n - q2)
            for k in 0:(d - 1)
                ((k & b1) == 0 && (k & b2) == 0) || continue
                i00 = k + 1
                i01 = k + b2 + 1
                i10 = k + b1 + 1
                i11 = k + b1 + b2 + 1
                for col in 1:d
                    v00, v01, v10, v11 = U[i00, col], U[i01, col], U[i10, col], U[i11, col]
                    U[i00, col] = M[1, 1] * v00 + M[1, 2] * v01 + M[1, 3] * v10 + M[1, 4] * v11
                    U[i01, col] = M[2, 1] * v00 + M[2, 2] * v01 + M[2, 3] * v10 + M[2, 4] * v11
                    U[i10, col] = M[3, 1] * v00 + M[3, 2] * v01 + M[3, 3] * v10 + M[3, 4] * v11
                    U[i11, col] = M[4, 1] * v00 + M[4, 2] * v01 + M[4, 3] * v10 + M[4, 4] * v11
                end
            end
        else
            error("unexpected gate arity in test helper: $(length(op.qubits))")
        end
    end
    return U
end

function _tp_equiv(U1::AbstractMatrix, U2::AbstractMatrix; atol::Float64 = 1e-10)::Bool
    size(U1) == size(U2) || return false
    d = size(U1, 1)
    overlap = LinearAlgebra.tr(U1' * U2) / d
    abs(overlap) > 1.0 - atol || return false
    phase = overlap / abs(overlap)
    return isapprox(U1 * phase, U2; atol = atol)
end

const _TP_DEFAULT_TYPES = (RX, RY, RZ, CZ)

function _tp_in_default_basis(c::Circuit)::Bool
    for op in c.ops
        op.gate isa Measure && continue
        any(T -> op.gate isa T, _TP_DEFAULT_TYPES) || return false
    end
    return true
end

function _tp_measures(c::Circuit)
    return [(op.qubits, op.clbit) for op in c.ops if op.gate isa Measure]
end

@testset "transpile" begin
    @testset "All single-qubit and two-qubit gates decompose to [:rx, :ry, :rz, :cz]" begin
        one_q_gates = [
            Id(), X(), Y(), Z(), H(), S(), Sdg(), T(), Tdg(), SX(),
            RX(0.0), RX(0.37), RX(-1.9), RX(pi), RX(2pi),
            RY(0.0), RY(0.82), RY(-2.4), RY(pi),
            RZ(0.0), RZ(1.13), RZ(-0.55), RZ(pi), RZ(2pi),
            U3(0.0, 0.2, 0.3),
            U3(pi, 0.4, -0.7),
            U3(0.71, -1.23, 2.11),
            UnitaryGate(gate_matrix(H()) * gate_matrix(T()) * gate_matrix(SX())),
            UnitaryGate(ComplexF64[1 0; 0 cis(0.9)]),
            UnitaryGate(ComplexF64[0 -cis(0.4); cis(-0.4) 0]),
        ]
        for g in one_q_gates
            c = Circuit(1)
            add!(c, g, 1)
            for fuse in (false, true), cancel in (false, true)
                tc = transpile(c; fuse = fuse, cancel = cancel)
                @test _tp_in_default_basis(tc)
                @test _tp_equiv(_tp_eval_unitary(c), _tp_eval_unitary(tc))
            end
        end

        two_q_gates = [
            CX(), CY(), CZ(), SWAP(),
            RXX(0.0), RXX(0.57), RXX(-1.18), RXX(pi),
            RYY(0.0), RYY(0.49), RYY(-1.31), RYY(pi),
            RZZ(0.0), RZZ(0.63), RZZ(-1.42), RZZ(pi),
        ]
        for g in two_q_gates, (q1, q2) in ((1, 2), (2, 1))
            c = Circuit(2)
            add!(c, g, q1, q2)
            for fuse in (false, true), cancel in (false, true)
                tc = transpile(c; fuse = fuse, cancel = cancel)
                @test _tp_in_default_basis(tc)
                @test _tp_equiv(_tp_eval_unitary(c), _tp_eval_unitary(tc))
            end
        end
    end

    @testset "Adjacent cancellation and cascading" begin
        c = Circuit(3; nclbits = 2)
        add!(c, H(), 1)
        add!(c, H(), 2)
        add!(c, X(), 1)
        add!(c, X(), 1)
        add!(c, H(), 1)
        add!(c, S(), 3)
        add!(c, Sdg(), 3)
        add!(c, T(), 3)
        add!(c, Tdg(), 3)
        add!(c, CX(), 1, 2)
        add!(c, H(), 3)
        add!(c, CX(), 1, 2)
        add!(c, CY(), 2, 3)
        add!(c, CY(), 2, 3)
        add!(c, CZ(), 1, 3)
        add!(c, CZ(), 3, 1)
        add!(c, SWAP(), 1, 2)
        add!(c, SWAP(), 2, 1)
        add!(c, RXX(0.3), 1, 3)
        add!(c, RXX(-0.3), 3, 1)
        add!(c, RYY(0.25), 2, 3)
        add!(c, RYY(-0.25), 3, 2)
        add!(c, RZZ(0.4), 1, 2)
        add!(c, RZZ(-0.4), 2, 1)
        add!(c, RX(0.5), 3)
        add!(c, RX(-0.5), 3)
        measure!(c, 2, 1)
        measure!(c, 3, 2)

        tc = transpile(c)
        @test _tp_in_default_basis(tc)
        @test _tp_equiv(_tp_eval_unitary(c), _tp_eval_unitary(tc))
        # Only H(2) and H(3) remain (fused together on qubit 2 and 3, wait H(2) and H(3) are on different qubits)
        @test count(op -> op.gate isa CZ, tc.ops) == 0
        @test _tp_measures(tc) == [((2,), 1), ((3,), 2)]

        # Cascading cancellation across 2Q gate
        c2 = Circuit(2)
        add!(c2, CX(), 1, 2)
        add!(c2, T(), 1)
        add!(c2, Tdg(), 1)
        add!(c2, CX(), 1, 2)
        tc2 = transpile(c2)
        @test isempty(tc2.ops)
        @test _tp_equiv(_tp_eval_unitary(c2), _tp_eval_unitary(tc2))

        # Rotation merging
        c3 = Circuit(1)
        add!(c3, RZ(0.3), 1)
        add!(c3, RZ(0.4), 1)
        add!(c3, RZ(-0.7), 1)
        @test isempty(transpile(c3).ops)

        # RXX, RYY, and RZZ merging across reversed symmetric operand order
        c4 = Circuit(2)
        add!(c4, RZZ(0.3), 1, 2)
        add!(c4, RZZ(0.5), 2, 1)
        tc4 = transpile(c4)
        @test _tp_in_default_basis(tc4)
        @test _tp_equiv(_tp_eval_unitary(c4), _tp_eval_unitary(tc4))
        @test count(op -> op.gate isa CZ, tc4.ops) == 2

        for (G, b) in ((RXX, [:rx, :ry, :rz, :cz]), (RXX, [:rx, :ry, :rz, :cx]),
                       (RYY, [:rx, :ry, :rz, :cz]), (RYY, [:rx, :ry, :rz, :cx]))
            cm = Circuit(2)
            add!(cm, G(0.3), 1, 2)
            add!(cm, G(0.5), 2, 1)
            tcm = transpile(cm; basis = b)
            @test all(op -> op.gate isa Union{RX, RY, RZ, CZ, CX}, tcm.ops)
            @test _tp_equiv(_tp_eval_unitary(cm), _tp_eval_unitary(tcm))
            @test count(op -> op.gate isa Union{CZ, CX}, tcm.ops) == 2
        end
    end

    @testset "Single-qubit gate fusion" begin
        c = Circuit(1)
        add!(c, H(), 1)
        add!(c, S(), 1)
        add!(c, T(), 1)
        add!(c, RX(0.4), 1)
        add!(c, RY(0.7), 1)
        add!(c, RZ(-0.3), 1)
        add!(c, U3(0.5, 0.2, -0.9), 1)
        add!(c, H(), 1)
        tc = transpile(c; fuse = true)
        @test _tp_in_default_basis(tc)
        @test length(tc.ops) <= 3
        @test _tp_equiv(_tp_eval_unitary(c), _tp_eval_unitary(tc))

        # Fusing to identity yields empty circuit
        c_id = Circuit(1)
        add!(c_id, H(), 1)
        add!(c_id, Z(), 1)
        add!(c_id, H(), 1)
        add!(c_id, X(), 1)
        tc_id = transpile(c_id)
        @test isempty(tc_id.ops)
        @test _tp_equiv(_tp_eval_unitary(c_id), _tp_eval_unitary(tc_id))

        # Pure RX stays a single gate when fused
        c_rx = Circuit(1)
        add!(c_rx, RX(0.3), 1)
        add!(c_rx, RX(0.5), 1)
        tc_rx = transpile(c_rx)
        @test length(tc_rx.ops) == 1
        @test tc_rx.ops[1].gate isa RX
        @test _tp_equiv(_tp_eval_unitary(c_rx), _tp_eval_unitary(tc_rx))
    end

    @testset "Random circuits equivalence and measurement preservation" begin
        rng = MersenneTwister(2026)
        g1_pool = (
            () -> Id(), () -> X(), () -> Y(), () -> Z(), () -> H(),
            () -> S(), () -> Sdg(), () -> T(), () -> Tdg(), () -> SX(),
            () -> RX(2pi * rand(rng) - pi),
            () -> RY(2pi * rand(rng) - pi),
            () -> RZ(2pi * rand(rng) - pi),
            () -> U3(pi * rand(rng), 2pi * rand(rng) - pi, 2pi * rand(rng) - pi),
        )
        g2_pool = (
            () -> CX(), () -> CY(), () -> CZ(), () -> SWAP(),
            () -> RXX(2pi * rand(rng) - pi),
            () -> RYY(2pi * rand(rng) - pi),
            () -> RZZ(2pi * rand(rng) - pi),
        )

        for nq in 1:4
            for trial in 1:12
                nc = nq + 1
                c = Circuit(nq; nclbits = nc)
                for _ in 1:25
                    if nq >= 2 && rand(rng) < 0.35
                        g = rand(rng, g2_pool)()
                        q1 = rand(rng, 1:nq)
                        q2 = rand(rng, 1:nq)
                        while q2 == q1
                            q2 = rand(rng, 1:nq)
                        end
                        add!(c, g, q1, q2)
                    else
                        g = rand(rng, g1_pool)()
                        q = rand(rng, 1:nq)
                        add!(c, g, q)
                    end
                end
                # Non-trivial measurement mapping including reversed/overwrite order
                measure!(c, nq, 1)
                measure!(c, 1, nc)
                if nq >= 2
                    measure!(c, 2, 1)
                end

                tc = transpile(c)
                @test _tp_in_default_basis(tc)
                @test tc.nqubits == c.nqubits
                @test tc.nclbits == c.nclbits
                @test _tp_measures(tc) == _tp_measures(c)
                @test _tp_equiv(_tp_eval_unitary(c), _tp_eval_unitary(tc); atol = 1e-9)
            end
        end
    end

    @testset "Endianness of 2-qubit decompositions on 3-qubit circuit" begin
        c = Circuit(3; nclbits = 3)
        add!(c, H(), 1)
        add!(c, CX(), 1, 3)
        add!(c, CY(), 3, 2)
        add!(c, SWAP(), 1, 2)
        add!(c, RZZ(0.73), 2, 3)
        add!(c, CZ(), 3, 1)
        measure!(c, 3, 1)
        measure!(c, 1, 2)
        measure!(c, 2, 3)

        tc = transpile(c)
        @test _tp_in_default_basis(tc)
        @test _tp_measures(tc) == [((3,), 1), ((1,), 2), ((2,), 3)]
        @test _tp_equiv(_tp_eval_unitary(c), _tp_eval_unitary(tc); atol = 1e-10)
    end

    @testset "Alternate bases and parameterized circuits" begin
        c = Circuit(2; nclbits = 2)
        add!(c, H(), 1)
        add!(c, CX(), 1, 2)
        add!(c, RY(0.5), 2)
        add!(c, CY(), 2, 1)
        measure!(c, 1, 2)
        measure!(c, 2, 1)

        tc_rxrz = transpile(c; basis = [:rx, :rz, :cz])
        @test all(op -> op.gate isa Measure || op.gate isa Union{RX, RZ, CZ}, tc_rxrz.ops)
        @test _tp_equiv(_tp_eval_unitary(c), _tp_eval_unitary(tc_rxrz))
        @test _tp_measures(tc_rxrz) == _tp_measures(c)

        tc_ryrz = transpile(c; basis = [:ry, :rz, :cz])
        @test all(op -> op.gate isa Measure || op.gate isa Union{RY, RZ, CZ}, tc_ryrz.ops)
        @test _tp_equiv(_tp_eval_unitary(c), _tp_eval_unitary(tc_ryrz))

        tc_cx = transpile(c; basis = [:rx, :ry, :rz, :cx])
        @test all(op -> op.gate isa Measure || op.gate isa Union{RX, RY, RZ, CX}, tc_cx.ops)
        @test _tp_equiv(_tp_eval_unitary(c), _tp_eval_unitary(tc_cx))

        # Parameterized circuit transpilation preserves binding equivalence
        cp = Circuit(2; nclbits = 1)
        add!(cp, H(), 1)
        add!(cp, U3(Parameter(1), Parameter(2), 0.3), 1)
        add!(cp, RXX(Parameter(1)), 1, 2)
        add!(cp, RYY(Parameter(2)), 2, 1)
        add!(cp, RZZ(Parameter(3)), 1, 2)
        add!(cp, CX(), 2, 1)
        measure!(cp, 2, 1)

        tcp = transpile(cp)
        @test _tp_in_default_basis(tcp)
        @test _tp_measures(tcp) == _tp_measures(cp)
        vals = [0.41, -0.77, 1.19]
        @test _tp_equiv(_tp_eval_unitary(bind_parameters(cp, vals)),
                        _tp_eval_unitary(bind_parameters(tcp, vals)))

        # Empty and 0-qubit circuits
        @test isempty(transpile(Circuit(0)).ops)
        @test isempty(transpile(Circuit(2; nclbits = 1)).ops)
    end

    @testset "Validation errors" begin
        c2 = Circuit(2)
        add!(c2, UnitaryGate(gate_matrix(CX())), 1, 2)
        @test_throws ArgumentError transpile(c2)

        c1 = Circuit(1)
        add!(c1, H(), 1)
        @test_throws ArgumentError transpile(c1; basis = [:x])
        @test_throws ArgumentError transpile(c1; basis = [:rx, :ry, :rz, :bogus])
        @test_throws ArgumentError transpile(c1; atol = -1e-6)
        @test_throws ArgumentError transpile(c1; atol = NaN)

        c_no2q = Circuit(2)
        add!(c_no2q, CX(), 1, 2)
        @test_throws ArgumentError transpile(c_no2q; basis = [:rx, :ry, :rz])

        # Non-terminal measurement
        c_bad = Circuit(1; nclbits = 1)
        measure!(c_bad, 1, 1)
        push!(c_bad.ops, Instruction(X(), (1,), 0))
        @test_throws ArgumentError transpile(c_bad)
    end
end
