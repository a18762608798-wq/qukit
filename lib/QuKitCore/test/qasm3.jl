using Test, QuKitCore
import LinearAlgebra

function _qasm3_eval_unitary(c::Circuit)::Matrix{ComplexF64}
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
                i0, i1 = k + 1, k + bit + 1
                for col in 1:d
                    v0, v1 = U[i0, col], U[i1, col]
                    U[i0, col] = M[1, 1] * v0 + M[1, 2] * v1
                    U[i1, col] = M[2, 1] * v0 + M[2, 2] * v1
                end
            end
        else
            q1, q2 = op.qubits
            b1, b2 = 1 << (n - q1), 1 << (n - q2)
            for k in 0:(d - 1)
                ((k & b1) == 0 && (k & b2) == 0) || continue
                i00, i01, i10, i11 = k + 1, k + b2 + 1, k + b1 + 1, k + b1 + b2 + 1
                for col in 1:d
                    v00, v01, v10, v11 = U[i00, col], U[i01, col], U[i10, col], U[i11, col]
                    U[i00, col] = M[1, 1] * v00 + M[1, 2] * v01 + M[1, 3] * v10 + M[1, 4] * v11
                    U[i01, col] = M[2, 1] * v00 + M[2, 2] * v01 + M[2, 3] * v10 + M[2, 4] * v11
                    U[i10, col] = M[3, 1] * v00 + M[3, 2] * v01 + M[3, 3] * v10 + M[3, 4] * v11
                    U[i11, col] = M[4, 1] * v00 + M[4, 2] * v01 + M[4, 3] * v10 + M[4, 4] * v11
                end
            end
        end
    end
    return U
end

@testset "OpenQASM 3 subset" begin
    @testset "Header, declarations, comments, and all supported gates" begin
        qasm = """
        OPENQASM 3.0;
        // standard gates library
        include "stdgates.inc";
        qubit[2] q;
        qubit r;
        bit[2] c;
        bit d;

        id q[0];
        x q[0];
        y q[1];
        z r;
        h q;
        s q[0];
        sdg q[1];
        t r;
        tdg q[0];
        sx q[1];
        rx(pi / 2) q[0];
        ry(-sin(pi / 6)) q[1];
        rz(2 * pi / 3 + ln(exp(0.1))) r;
        p(0.45) q[0];
        u3(0.2, 0.3, 0.4) q[1];
        u(0.5, -0.2, 0.1) r;
        U(0.1, 0.2, 0.3) q[0];
        u2(0.1, 0.2) q[1];
        u1(0.6) r;
        cx q[0], q[1];
        CX r, q[0];
        cy q[1], r;
        cz q[0], r;
        swap q[0], q[1];
        rzz(sqrt(4) * 0.25) q[0], r;

        c[1] = measure q[0];
        c[0] = measure q[1];
        d = measure r;
        """

        c = from_qasm3(qasm)
        @test c.nqubits == 3
        @test c.nclbits == 3

        # Verify register concatenation and endianness: q[0]->1, q[1]->2, r->3
        # h q; broadcasts over q[0] and q[1]
        @test c.ops[1].gate == Id() && c.ops[1].qubits == (1,)
        @test c.ops[5].gate == H() && c.ops[5].qubits == (1,)
        @test c.ops[6].gate == H() && c.ops[6].qubits == (2,)
        @test c.ops[15].gate == U3(0.0, 0.0, 0.45) && c.ops[15].qubits == (1,)
        @test c.ops[21].gate == CX() && c.ops[21].qubits == (1, 2)
        @test c.ops[22].gate == CX() && c.ops[22].qubits == (3, 1)
        @test c.ops[23].gate == CY() && c.ops[23].qubits == (2, 3)
        @test c.ops[24].gate == CZ() && c.ops[24].qubits == (1, 3)
        @test c.ops[25].gate == SWAP() && c.ops[25].qubits == (1, 2)
        @test c.ops[26].gate == RZZ(0.5) && c.ops[26].qubits == (1, 3)

        # Bit-assignment measurements: c[1]->clbit 2, c[0]->clbit 1, d->clbit 3
        measures = [(op.qubits, op.clbit) for op in c.ops if op.gate isa Measure]
        @test measures == [((1,), 2), ((2,), 1), ((3,), 3)]
    end

    @testset "OPENQASM 3 header without .0 and inline bit declaration measurement" begin
        qasm = """
        OPENQASM 3;
        qubit[2] q;
        h q[0];
        cx q[0], q[1];
        bit[2] m = measure q;
        """
        c = from_qasm3(qasm)
        @test c.nqubits == 2
        @test c.nclbits == 2
        @test [(op.qubits, op.clbit) for op in c.ops if op.gate isa Measure] == [((1,), 1), ((2,), 2)]

        qasm_scalar = """
        OPENQASM 3.0;
        qubit q;
        x q;
        bit b = measure q;
        """
        cs = from_qasm3(qasm_scalar)
        @test cs.nqubits == 1
        @test cs.nclbits == 1
        @test cs.ops[end].gate == Measure()
        @test cs.ops[end].qubits == (1,)
        @test cs.ops[end].clbit == 1
    end

    @testset "to_qasm3 / from_qasm3 round-trip and matrix equivalence" begin
        c = Circuit(3; nclbits = 3)
        add!(c, Id(), 1)
        add!(c, X(), 1)
        add!(c, Y(), 2)
        add!(c, Z(), 3)
        add!(c, H(), 1)
        add!(c, S(), 2)
        add!(c, Sdg(), 3)
        add!(c, T(), 1)
        add!(c, Tdg(), 2)
        add!(c, SX(), 3)
        add!(c, RX(0.42), 1)
        add!(c, RY(-0.71), 2)
        add!(c, RZ(1.13), 3)
        add!(c, U3(0.25, -0.35, 0.91), 1)
        add!(c, CX(), 1, 2)
        add!(c, CY(), 2, 3)
        add!(c, CZ(), 3, 1)
        add!(c, SWAP(), 1, 3)
        add!(c, RXX(0.41), 1, 3)
        add!(c, RYY(-0.53), 3, 2)
        add!(c, RZZ(0.64), 2, 1)
        measure!(c, 3, 1)
        measure!(c, 1, 2)
        measure!(c, 2, 3)

        text = to_qasm3(c)
        @test startswith(text, "OPENQASM 3.0;\ninclude \"stdgates.inc\";\n")
        @test occursin("qubit[3] q;", text)
        @test occursin("bit[3] c;", text)
        @test occursin("c[0] = measure q[2];", text)
        @test occursin("c[1] = measure q[0];", text)
        @test occursin("c[2] = measure q[1];", text)

        c2 = from_qasm3(text)
        @test c2.nqubits == c.nqubits
        @test c2.nclbits == c.nclbits
        @test [(op.qubits, op.clbit) for op in c2.ops if op.gate isa Measure] ==
              [(op.qubits, op.clbit) for op in c.ops if op.gate isa Measure]
        @test _qasm3_eval_unitary(c2) ≈ _qasm3_eval_unitary(c)

        # Round-trip with transpile output
        tc = transpile(c)
        tc2 = from_qasm3(to_qasm3(tc))
        @test _qasm3_eval_unitary(tc2) ≈ _qasm3_eval_unitary(tc)
        @test [(op.qubits, op.clbit) for op in tc2.ops if op.gate isa Measure] ==
              [(op.qubits, op.clbit) for op in tc.ops if op.gate isa Measure]

        # Empty circuit
        c_empty = Circuit(0)
        @test from_qasm3(to_qasm3(c_empty)).nqubits == 0

        # Native OpenQASM 3 parsing for rxx / ryy
        c_xy = from_qasm3("""
        OPENQASM 3.0;
        include "stdgates.inc";
        qubit[2] q;
        rxx(pi/4) q[1], q[0];
        ryy(-0.35) q[0], q[1];
        """)
        @test c_xy.ops[1].gate isa RXX && c_xy.ops[1].qubits == (2, 1) && isapprox(c_xy.ops[1].gate.theta, pi / 4; atol = 1e-12)
        @test c_xy.ops[2].gate == RYY(-0.35) && c_xy.ops[2].qubits == (1, 2)
    end

    @testset "Rejects unsupported OpenQASM 3 constructs and invalid inputs" begin
        bad_cases = [
            # Header & include
            "OPENQASM 2.0; qubit q;",
            "OPENQASM 3.1; qubit q;",
            "qubit q;",
            "OPENQASM 3.0; OPENQASM 3.0;",
            "OPENQASM 3.0; include \"qelib1.inc\";",
            "OPENQASM 3.0; include \"evil.inc\";",
            "OPENQASM 3.0; include \"stdgates.inc\"; include \"stdgates.inc\";",
            "OPENQASM 3.0; qubit q; x q; include \"stdgates.inc\";",
            # Legacy QASM 2 declarations / arrow measure / standalone measure
            "OPENQASM 3.0; qreg q[1];",
            "OPENQASM 3.0; creg c[1];",
            "OPENQASM 3.0; qubit q; bit c; measure q -> c;",
            "OPENQASM 3.0; qubit q; measure q;",
            # Unsupported QASM 3 statements / modifiers / classical types
            "OPENQASM 3.0; qubit q; gate myg a { h a; }",
            "OPENQASM 3.0; def foo(int x) -> int { return x; }",
            "OPENQASM 3.0; defcal h \$0 { }",
            "OPENQASM 3.0; cal { }",
            "OPENQASM 3.0; qubit q; barrier q;",
            "OPENQASM 3.0; qubit q; reset q;",
            "OPENQASM 3.0; qubit q; delay[10ns] q;",
            "OPENQASM 3.0; qubit[2] q; ctrl @ x q[0], q[1];",
            "OPENQASM 3.0; qubit q; inv @ s q;",
            "OPENQASM 3.0; qubit q; pow(2) @ x q;",
            "OPENQASM 3.0; gphase(pi/2);",
            "OPENQASM 3.0; const float a = 0.5;",
            "OPENQASM 3.0; int[32] k = 1;",
            "OPENQASM 3.0; float[64] a = 1.0;",
            "OPENQASM 3.0; angle[32] a = pi/2;",
            "OPENQASM 3.0; bool f = true;",
            "OPENQASM 3.0; input float a;",
            "OPENQASM 3.0; output bit b;",
            "OPENQASM 3.0; let a = q[0];",
            "OPENQASM 3.0; qubit q; bit c; c = measure q; if (c) { x q; }",
            "OPENQASM 3.0; for int i in [0:2] { }",
            "OPENQASM 3.0; while (true) { }",
            "OPENQASM 3.0; switch (c) { default: }",
            "OPENQASM 3.0; pragma foo bar",
            "OPENQASM 3.0; box { }",
            # Classical assignments & expressions
            "OPENQASM 3.0; bit c; c = 1;",
            "OPENQASM 3.0; bit c; bit d; c = d;",
            "OPENQASM 3.0; bit c = 0;",
            "OPENQASM 3.0; qubit q; bit c; c = rx(1) q;",
            "OPENQASM 3.0; qubit q; r = measure q;",
            "OPENQASM 3.0; qubit[2] q; bit[2] c; r[0] = measure q[0];",
            # Block comments (including containing '=')
            "OPENQASM 3.0; /* a = b */ qubit q;",
            "OPENQASM 3.0; qubit q; /* comment */ x q;",
            # Register & indexing errors
            "OPENQASM 3.0; qubit[0] q;",
            "OPENQASM 3.0; bit[0] c;",
            "OPENQASM 3.0; qubit q; h q[0];",
            "OPENQASM 3.0; bit c; qubit q; c[0] = measure q;",
            "OPENQASM 3.0; qubit[2] q; h q[2];",
            "OPENQASM 3.0; qubit[2] q; bit[1] c; c = measure q;",
            "OPENQASM 3.0; qubit q; qubit q;",
            "OPENQASM 3.0; qubit q; bit q;",
            "OPENQASM 3.0; qubit pi;",
            "OPENQASM 3.0; qubit[2] q; cx q[0], q[0];",
            # Non-terminal measurement
            "OPENQASM 3.0; qubit q; bit c; c = measure q; x q;",
            # Unsafe / invalid expressions
            "OPENQASM 3.0; qubit q; rx(foo) q;",
            "OPENQASM 3.0; qubit q; rx(1/0) q;",
            "OPENQASM 3.0; qubit q; rx(1==2) q;",
            "OPENQASM 3.0; qubit q; rx(" * repeat("(", 70) * "1" * repeat(")", 70) * ") q;",
            "OPENQASM 3.0; qubit q; p() q;",
            "OPENQASM 3.0; qubit q; p(1, 2) q;",
            # Line comment with '=' should be ignored cleanly, while missing semi fails
            "OPENQASM 3.0; // c = measure q\nqubit q; h q",
        ]
        for bad in bad_cases
            @test_throws ArgumentError from_qasm3(bad)
        end

        # Verify line comment containing '=' does not break valid program
        c_cmt = from_qasm3("OPENQASM 3.0;\n// c = measure q;\nqubit q;\nbit c;\nh q;\nc = measure q;\n")
        @test c_cmt.nqubits == 1 && c_cmt.nclbits == 1 && length(c_cmt.ops) == 2

        # to_qasm3 rejects unsupported gate and non-finite angle
        c_u = Circuit(1)
        add!(c_u, UnitaryGate(ComplexF64[1 0; 0 1]), 1)
        @test_throws ArgumentError to_qasm3(c_u)

        c_nan = Circuit(1)
        add!(c_nan, RZ(NaN), 1)
        @test_throws ArgumentError to_qasm3(c_nan)

        c_param = Circuit(1)
        add!(c_param, RX(Parameter(1)), 1)
        @test_throws ArgumentError to_qasm3(c_param)
    end

    @testset "No eval or Meta.parse in qasm3.jl" begin
        src = read(joinpath(@__DIR__, "..", "src", "qasm3.jl"), String)
        # Check outside docstrings/comments that eval( / Meta.parse are never called
        code_lines = filter(l -> !startswith(strip(l), "#"), split(src, '\n'))
        code_text = join(code_lines, '\n')
        @test !occursin(r"\beval\s*\(", code_text)
        @test !occursin("Meta.parse", code_text)
    end
end
