using Test, QuKitCore

struct _DummyUnsupportedGate end

function _qasm_test_gate_matrix(g)
    if g isa Id
        return ComplexF64[1 0; 0 1]
    elseif g isa X
        return ComplexF64[0 1; 1 0]
    elseif g isa Y
        return ComplexF64[0 -im; im 0]
    elseif g isa Z
        return ComplexF64[1 0; 0 -1]
    elseif g isa H
        return ComplexF64[1 1; 1 -1] / sqrt(2)
    elseif g isa S
        return ComplexF64[1 0; 0 im]
    elseif g isa Sdg
        return ComplexF64[1 0; 0 -im]
    elseif g isa T
        return ComplexF64[1 0; 0 exp(im * pi / 4)]
    elseif g isa Tdg
        return ComplexF64[1 0; 0 exp(-im * pi / 4)]
    elseif g isa SX
        return ComplexF64[1 + im 1 - im; 1 - im 1 + im] / 2
    elseif g isa RX
        t = Float64(g.theta) / 2
        return ComplexF64[cos(t) -im * sin(t); -im * sin(t) cos(t)]
    elseif g isa RY
        t = Float64(g.theta) / 2
        return ComplexF64[cos(t) -sin(t); sin(t) cos(t)]
    elseif g isa RZ
        t = Float64(g.theta) / 2
        return ComplexF64[exp(-im * t) 0; 0 exp(im * t)]
    elseif g isa U3
        th, ph, la = Float64(g.theta), Float64(g.phi), Float64(g.lambda)
        return ComplexF64[
            cos(th / 2)              -exp(im * la) * sin(th / 2)
            exp(im * ph) * sin(th / 2) exp(im * (ph + la)) * cos(th / 2)
        ]
    elseif g isa CX
        return ComplexF64[
            1 0 0 0
            0 1 0 0
            0 0 0 1
            0 0 1 0
        ]
    elseif g isa RXX
        return Matrix{ComplexF64}(gate_matrix(g, Float64))
    elseif g isa RYY
        return Matrix{ComplexF64}(gate_matrix(g, Float64))
    elseif g isa RZZ
        t = Float64(g.theta) / 2
        return ComplexF64[
            exp(-im * t) 0 0 0
            0 exp(im * t) 0 0
            0 0 exp(im * t) 0
            0 0 0 exp(-im * t)
        ]
    else
        error("unhandled gate in test matrix helper: $(typeof(g))")
    end
end

function _qasm_test_eval_2q_unitary(c)
    @assert c.nqubits == 2
    I2 = ComplexF64[1 0; 0 1]
    U = ComplexF64[1 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1]
    for op in c.ops
        g = op.gate
        qs = op.qubits
        M = if length(qs) == 1
            gm = _qasm_test_gate_matrix(g)
            qs[1] == 1 ? kron(gm, I2) : kron(I2, gm)
        else
            gm = _qasm_test_gate_matrix(g)
            if qs == (1, 2)
                gm
            else
                SWAP_M = ComplexF64[1 0 0 0; 0 0 1 0; 0 1 0 0; 0 0 0 1]
                SWAP_M * gm * SWAP_M
            end
        end
        U = M * U
    end
    return U
end

function _qasm_test_same_up_to_global_phase(A, B; atol = 1e-12)
    idx = findfirst(x -> abs(x) > 1e-9, B)
    idx === nothing && return false
    phase = A[idx] / B[idx]
    abs(abs(phase) - 1.0) < atol || return false
    return isapprox(A, phase .* B; atol = atol)
end

@testset "OpenQASM 2 (from_qasm2 / to_qasm2)" begin
    @testset "All standard gates parsing" begin
        qasm = """
        // Leading comment
        OPENQASM 2.0; // inline comment
        include "qelib1.inc";

        qreg q[3];
        creg c[3];

        id q[0];
        x q[0];
        y q[0];
        z q[0];
        h q[0];
        s q[0];
        sdg q[0];
        t q[0];
        tdg q[0];
        sx q[0];
        rx(pi/2) q[0];
        ry(-pi/4) q[1];
        rz(2*pi) q[2];
        u3(pi/2, -pi/2, pi/2) q[0];
        u(0.1, 0.2, 0.3) q[1];
        U(0.4, 0.5, 0.6) q[2];
        u2(0.25, -0.5) q[0];
        u1(0.75) q[1];
        cx q[0], q[1];
        CX q[1], q[2];
        cy q[0], q[2];
        cz q[1], q[0];
        swap q[0], q[2];
        rzz(pi/3) q[2], q[0];
        measure q[0] -> c[0];
        measure q[2] -> c[1];
        """
        c = from_qasm2(qasm)
        @test c.nqubits == 3
        @test c.nclbits == 3
        @test length(c.ops) == 26

        @test c.ops[1].gate isa Id && c.ops[1].qubits == (1,) && c.ops[1].clbit == 0
        @test c.ops[2].gate isa X
        @test c.ops[3].gate isa Y
        @test c.ops[4].gate isa Z
        @test c.ops[5].gate isa H
        @test c.ops[6].gate isa S
        @test c.ops[7].gate isa Sdg
        @test c.ops[8].gate isa T
        @test c.ops[9].gate isa Tdg
        @test c.ops[10].gate isa SX
        @test c.ops[11].gate isa RX && isapprox(c.ops[11].gate.theta, pi / 2; atol = 1e-12)
        @test c.ops[12].gate isa RY && isapprox(c.ops[12].gate.theta, -pi / 4; atol = 1e-12)
        @test c.ops[13].gate isa RZ && isapprox(c.ops[13].gate.theta, 2 * pi; atol = 1e-12)
        @test c.ops[14].gate isa U3 &&
            isapprox(c.ops[14].gate.theta, pi / 2; atol = 1e-12) &&
            isapprox(c.ops[14].gate.phi, -pi / 2; atol = 1e-12) &&
            isapprox(c.ops[14].gate.lambda, pi / 2; atol = 1e-12)
        @test c.ops[15].gate isa U3 &&
            isapprox(c.ops[15].gate.theta, 0.1; atol = 1e-12) &&
            isapprox(c.ops[15].gate.phi, 0.2; atol = 1e-12) &&
            isapprox(c.ops[15].gate.lambda, 0.3; atol = 1e-12)
        @test c.ops[16].gate isa U3 &&
            isapprox(c.ops[16].gate.theta, 0.4; atol = 1e-12) &&
            isapprox(c.ops[16].gate.phi, 0.5; atol = 1e-12) &&
            isapprox(c.ops[16].gate.lambda, 0.6; atol = 1e-12)
        @test c.ops[17].gate isa U3 &&
            isapprox(c.ops[17].gate.theta, pi / 2; atol = 1e-12) &&
            isapprox(c.ops[17].gate.phi, 0.25; atol = 1e-12) &&
            isapprox(c.ops[17].gate.lambda, -0.5; atol = 1e-12)
        @test c.ops[18].gate isa U3 &&
            isapprox(c.ops[18].gate.theta, 0.0; atol = 1e-12) &&
            isapprox(c.ops[18].gate.phi, 0.0; atol = 1e-12) &&
            isapprox(c.ops[18].gate.lambda, 0.75; atol = 1e-12)
        @test c.ops[19].gate isa CX && c.ops[19].qubits == (1, 2)
        @test c.ops[20].gate isa CX && c.ops[20].qubits == (2, 3)
        @test c.ops[21].gate isa CY && c.ops[21].qubits == (1, 3)
        @test c.ops[22].gate isa CZ && c.ops[22].qubits == (2, 1)
        @test c.ops[23].gate isa SWAP && c.ops[23].qubits == (1, 3)
        @test c.ops[24].gate isa RZZ && c.ops[24].qubits == (3, 1) && isapprox(c.ops[24].gate.theta, pi / 3; atol = 1e-12)
        @test c.ops[25].gate isa Measure && c.ops[25].qubits == (1,) && c.ops[25].clbit == 1
        @test c.ops[26].gate isa Measure && c.ops[26].qubits == (3,) && c.ops[26].clbit == 2
    end

    @testset "Optional include and CRLF comments" begin
        qasm = "OPENQASM 2.0;\r\n// comment\r\nqreg q[2];\r\nh q[0];\r\ncx q[0],q[1];\r\n"
        c = from_qasm2(qasm)
        @test c.nqubits == 2
        @test c.nclbits == 0
        @test length(c.ops) == 2
        @test c.ops[1].gate isa H
        @test c.ops[2].gate isa CX && c.ops[2].qubits == (1, 2)
    end

    @testset "Expression parser without eval" begin
        qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg q[1];
        rx(pi/2) q[0];
        rx((1 + 2) * 3 - 4 / 2) q[0];
        rx(-2^2) q[0];
        rx(2^3^2) q[0];
        rx(2^-1) q[0];
        rx(sin(pi/6)) q[0];
        rx(cos(0)) q[0];
        rx(tan(pi/4)) q[0];
        rx(exp(1)) q[0];
        rx(ln(exp(2))) q[0];
        rx(sqrt(2)) q[0];
        rx(1.5e-2 + .5 + 2.) q[0];
        rx(+pi) q[0];
        """
        c = from_qasm2(qasm)
        expected = [
            pi / 2,
            7.0,
            -4.0,
            512.0,
            0.5,
            0.5,
            1.0,
            1.0,
            exp(1.0),
            2.0,
            sqrt(2.0),
            2.515,
            pi,
        ]
        @test length(c.ops) == length(expected)
        for (op, val) in zip(c.ops, expected)
            @test isapprox(op.gate.theta, val; atol = 1e-12)
        end
    end

    @testset "Multiple registers and whole-register ops" begin
        qasm = """
        OPENQASM 2.0;
        include "qelib1.inc";
        qreg a[2];
        qreg b[2];
        creg c1[2];
        creg c2[2];
        h a;
        cx a, b;
        measure a -> c1;
        measure b[1] -> c2[0];
        """
        c = from_qasm2(qasm)
        @test c.nqubits == 4
        @test c.nclbits == 4
        @test length(c.ops) == 7
        @test c.ops[1].gate isa H && c.ops[1].qubits == (1,)
        @test c.ops[2].gate isa H && c.ops[2].qubits == (2,)
        @test c.ops[3].gate isa CX && c.ops[3].qubits == (1, 3)
        @test c.ops[4].gate isa CX && c.ops[4].qubits == (2, 4)
        @test c.ops[5].gate isa Measure && c.ops[5].qubits == (1,) && c.ops[5].clbit == 1
        @test c.ops[6].gate isa Measure && c.ops[6].qubits == (2,) && c.ops[6].clbit == 2
        @test c.ops[7].gate isa Measure && c.ops[7].qubits == (4,) && c.ops[7].clbit == 3
    end

    @testset "to_qasm2 formatting and round-trip" begin
        c = Circuit(3; nclbits = 2)
        add!(c, Id(), 1)
        add!(c, X(), 1)
        add!(c, Y(), 2)
        add!(c, Z(), 3)
        add!(c, H(), 1)
        add!(c, S(), 2)
        add!(c, Sdg(), 2)
        add!(c, T(), 3)
        add!(c, Tdg(), 3)
        add!(c, RX(0.125), 1)
        add!(c, RY(-pi / 3), 2)
        add!(c, RZ(1.0e-5), 3)
        add!(c, U3(0.3, -0.4, 0.5), 1)
        add!(c, CX(), 1, 2)
        add!(c, CY(), 2, 3)
        add!(c, CZ(), 3, 1)
        add!(c, SWAP(), 1, 3)
        measure!(c, 1, 1)
        measure!(c, 3, 2)

        qasm = to_qasm2(c)
        @test startswith(qasm, "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[2];\n")

        # Verify every gate line uses strictly core qelib1.inc gates.
        core_gates = Set(["id", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "rx", "ry", "rz", "u3", "cx", "cy", "cz"])
        for line in split(strip(qasm), '\n')
            if startswith(line, "OPENQASM") || startswith(line, "include") ||
               startswith(line, "qreg") || startswith(line, "creg") ||
               startswith(line, "measure")
                continue
            end
            gname = match(r"^([a-z0-9]+)", line).captures[1]
            @test gname in core_gates
        end

        c2 = from_qasm2(qasm)
        @test c2.nqubits == c.nqubits
        @test c2.nclbits == c.nclbits
        @test length(c2.ops) == length(c.ops)+2
        @test all(op -> op.gate isa CX, c2.ops[17:19])
        @test [op.qubits for op in c2.ops[17:19]] == [(1,3),(3,1),(1,3)]
        for (o1, o2) in zip(c.ops[[1:16;18:19]], c2.ops[[1:16;20:21]])
            @test typeof(o1.gate) == typeof(o2.gate)
            @test o1.qubits == o2.qubits
            @test o1.clbit == o2.clbit
            if o1.gate isa RX || o1.gate isa RY || o1.gate isa RZ
                @test isapprox(o1.gate.theta, o2.gate.theta; atol = 1e-12)
            elseif o1.gate isa U3
                @test isapprox(o1.gate.theta, o2.gate.theta; atol = 1e-12)
                @test isapprox(o1.gate.phi, o2.gate.phi; atol = 1e-12)
                @test isapprox(o1.gate.lambda, o2.gate.lambda; atol = 1e-12)
            end
        end
    end

    @testset "to_qasm2 omits creg when nclbits == 0 and handles empty circuits" begin
        c0 = Circuit(0)
        @test to_qasm2(c0) == "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n"
        c2 = Circuit(2)
        qasm2 = to_qasm2(c2)
        @test qasm2 == "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\n"
        @test !occursin("creg", qasm2)
    end

    @testset "SX and RZZ decomposition equivalence" begin
        c_sx = Circuit(2)
        add!(c_sx, SX(), 1)
        qasm_sx = to_qasm2(c_sx)
        @test !occursin("sx ", qasm_sx)
        @test occursin("sdg q[0];\nh q[0];\nsdg q[0];", qasm_sx)
        c_sx_rt = from_qasm2(qasm_sx)
        U_sx_orig = _qasm_test_eval_2q_unitary(c_sx)
        U_sx_rt = _qasm_test_eval_2q_unitary(c_sx_rt)
        @test _qasm_test_same_up_to_global_phase(U_sx_orig, U_sx_rt)

        c_rzz = Circuit(2)
        add!(c_rzz, RZZ(0.73), 2, 1)
        qasm_rzz = to_qasm2(c_rzz)
        @test !occursin("rzz", qasm_rzz)
        @test occursin("cx q[1], q[0];\nrz(0.73) q[0];\ncx q[1], q[0];", qasm_rzz)
        c_rzz_rt = from_qasm2(qasm_rzz)
        U_rzz_orig = _qasm_test_eval_2q_unitary(c_rzz)
        U_rzz_rt = _qasm_test_eval_2q_unitary(c_rzz_rt)
        @test isapprox(U_rzz_orig, U_rzz_rt; atol = 1e-12)

        # RXX and RYY emission decomposition & native parsing
        c_rxx = Circuit(2)
        add!(c_rxx, RXX(0.61), 2, 1)
        qasm_rxx = to_qasm2(c_rxx)
        @test !occursin("rxx", qasm_rxx)
        c_rxx_rt = from_qasm2(qasm_rxx)
        @test isapprox(_qasm_test_eval_2q_unitary(c_rxx), _qasm_test_eval_2q_unitary(c_rxx_rt); atol = 1e-12)
        c_rxx_parse = from_qasm2("OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\nrxx(0.61) q[1], q[0];\n")
        @test c_rxx_parse.ops[1].gate == RXX(0.61) && c_rxx_parse.ops[1].qubits == (2, 1)

        c_ryy = Circuit(2)
        add!(c_ryy, RYY(-0.47), 1, 2)
        qasm_ryy = to_qasm2(c_ryy)
        @test !occursin("ryy", qasm_ryy)
        c_ryy_rt = from_qasm2(qasm_ryy)
        @test isapprox(_qasm_test_eval_2q_unitary(c_ryy), _qasm_test_eval_2q_unitary(c_ryy_rt); atol = 1e-12)
        c_ryy_parse = from_qasm2("OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\nryy(-0.47) q[0], q[1];\n")
        @test c_ryy_parse.ops[1].gate == RYY(-0.47) && c_ryy_parse.ops[1].qubits == (1, 2)
    end

    @testset "Rejection of unsupported and unsafe input" begin
        bad_cases = [
            # Header issues
            "qreg q[1]; h q[0];",
            "OPENQASM 3.0; qreg q[1];",
            "OPENQASM 2.1; qreg q[1];",
            "OPENQASM 2.0; OPENQASM 2.0; qreg q[1];",
            # Includes
            "OPENQASM 2.0; include \"evil.inc\"; qreg q[1];",
            "OPENQASM 2.0; include \"../secret.inc\"; qreg q[1];",
            "OPENQASM 2.0; include \"qelib1.inc\"; include \"qelib1.inc\"; qreg q[1];",
            "OPENQASM 2.0; qreg q[1]; h q[0]; include \"qelib1.inc\";",
            # Unsupported statements and gates
            "OPENQASM 2.0; qreg q[1]; reset q[0];",
            "OPENQASM 2.0; qreg q[1]; barrier q;",
            "OPENQASM 2.0; qreg q[1]; creg c[1]; if (c == 0) x q[0];",
            "OPENQASM 2.0; gate myg a { x a; } qreg q[1];",
            "OPENQASM 2.0; opaque myg a; qreg q[1];",
            "OPENQASM 2.0; qreg q[3]; ccx q[0], q[1], q[2];",
            "OPENQASM 2.0; qreg q[1]; unknown q[0];",
            "OPENQASM 2.0; /* block comment */ qreg q[1];",
            # Unsafe / invalid expressions
            "OPENQASM 2.0; qreg q[1]; rx(eval(\"1\")) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(system(\"id\")) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(1/0) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(sqrt(-1)) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(ln(0)) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(ln(-2)) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx((-1)^0.5) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(0^-1) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(exp(1000)) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(sin()) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(sin(1, 2)) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(pi(1)) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(foo) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(" * repeat("(", 80) * "1" * repeat(")", 80) * ") q[0];",
            # Register errors
            "OPENQASM 2.0; qreg q[0];",
            "OPENQASM 2.0; qreg q[999999999999999999999999];",
            "OPENQASM 2.0; qreg q[1]; qreg q[1];",
            "OPENQASM 2.0; qreg q[1]; creg q[1];",
            "OPENQASM 2.0; qreg Q[1];",
            "OPENQASM 2.0; qreg pi[1];",
            "OPENQASM 2.0; qreg q[1]; h r[0];",
            "OPENQASM 2.0; qreg q[2]; h q[2];",
            "OPENQASM 2.0; creg c[1]; h c[0];",
            "OPENQASM 2.0; qreg q[1]; creg c[1]; measure c[0] -> q[0];",
            "OPENQASM 2.0; qreg q[2]; creg c[1]; measure q -> c;",
            # Arity & syntax errors
            "OPENQASM 2.0; qreg q[1]; h q[0]",
            "OPENQASM 2.0; qreg q[1]; x(pi) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx q[0];",
            "OPENQASM 2.0; qreg q[1]; rx() q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(1, 2) q[0];",
            "OPENQASM 2.0; qreg q[1]; u3(1, 2) q[0];",
            "OPENQASM 2.0; qreg q[2]; h q[0], q[1];",
            "OPENQASM 2.0; qreg q[2]; cx q[0];",
            "OPENQASM 2.0; qreg q[2]; cx q[0], q[0];",
            "OPENQASM 2.0; qreg q[2]; cx q[0], ;",
            "OPENQASM 2.0; qreg q[1]; rx(1.2.3) q[0];",
            "OPENQASM 2.0; qreg q[1]; rx(1e) q[0];",
        ]
        for bad in bad_cases
            @test_throws ArgumentError from_qasm2(bad)
        end
    end

    @testset "to_qasm2 validation errors" begin
        c_nan = Circuit(1)
        add!(c_nan, RX(NaN), 1)
        @test_throws ArgumentError to_qasm2(c_nan)

        c_inf = Circuit(1)
        add!(c_inf, RZ(Inf), 1)
        @test_throws ArgumentError to_qasm2(c_inf)

        c_bad = (
            nqubits = 1,
            nclbits = 0,
            ops = [(gate = _DummyUnsupportedGate(), qubits = (1,), clbit = 0)],
        )
        @test_throws ArgumentError to_qasm2(c_bad)
    end
end
