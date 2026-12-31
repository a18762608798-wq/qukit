@testset "Adjoint differentiation, parameter-shift, and VQE" begin
    rng = Xoshiro(2026)
    nrm = QuKitAer.norm
    normalize_vec!(v) = (v ./= nrm(v))

    function _dense_pauli_sum(h::PauliSum)
        n = h.nqubits
        d = 1 << n
        I2 = ComplexF64[1 0; 0 1]
        X2 = ComplexF64[0 1; 1 0]
        Y2 = ComplexF64[0 -im; im 0]
        Z2 = ComplexF64[1 0; 0 -1]
        ops = Dict('I' => I2, 'X' => X2, 'Y' => Y2, 'Z' => Z2)
        H = zeros(ComplexF64, d, d)
        for (p, coeff) in h
            s = String(p)
            M = ops[s[1]]
            for k in 2:n
                M = kron(M, ops[s[k]])
            end
            H .+= coeff .* M
        end
        return H
    end

    # Test all parameterized gates (RX, RY, RZ, RXX, RYY, RZZ, U3) with shared parameters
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
    # Shared/repeated parameters on different qubits/gates
    add!(c, RXX(Parameter(7)), 4, 1)
    add!(c, RY(Parameter(1)), 3)
    add!(c, RYY(Parameter(8)), 1, 3)
    add!(c, RZZ(Parameter(9)), 2, 4)
    add!(c, CZ(), 2, 4)
    add!(c, RX(Parameter(2)), 4)

    terms = ["XXII", "YYII", "ZZII", "IXXI", "IYYI", "IZZI", "IIXX", "IIYY", "IIZZ", "ZIIZ", "IXIY"]
    coeffs = [0.7, -0.4, 0.9, 0.5, 0.3, -0.6, -0.8, 0.2, 0.55, 0.35, -0.25]
    h = PauliSum(4, terms, coeffs)
    H_dense = _dense_pauli_sum(h)
    params = rand(rng, 9) .* 2pi .- pi

    e_adj, g_adj = expectation_and_gradient(c, h, params; method=:adjoint)
    e_ps, g_ps = expectation_and_gradient(c, h, params; method=:parameter_shift)
    e_mat, g_mat = expectation_and_gradient(c, H_dense, params; method=:adjoint)
    e_ref = estimate(AerBackend(), bind_parameters(c, params), h)

    @test e_adj ≈ e_ref atol=1e-12
    @test e_ps ≈ e_ref atol=1e-12
    @test e_mat ≈ e_ref atol=1e-12
    @test g_adj ≈ g_ps atol=1e-10
    @test g_adj ≈ g_mat atol=1e-10

    # Central finite-difference sanity check
    eps_fd = 1e-6
    g_fd = zeros(length(params))
    for i in eachindex(params)
        p_plus = copy(params); p_plus[i] += eps_fd
        p_minus = copy(params); p_minus[i] -= eps_fd
        ep = estimate(AerBackend(), bind_parameters(c, p_plus), h)
        em = estimate(AerBackend(), bind_parameters(c, p_minus), h)
        g_fd[i] = (ep - em) / (2eps_fd)
    end
    @test g_adj ≈ g_fd atol=1e-7

    # Single PauliString observable + custom init_state + Float32 precision
    psi0 = normalize_vec!(randn(rng, ComplexF64, 1 << 4))
    p_single = PauliString("YXZI")
    e_s, g_s = expectation_and_gradient(c, p_single, params; method=:adjoint, init_state=psi0)
    e_sp, g_sp = expectation_and_gradient(c, p_single, params; method=:parameter_shift, init_state=psi0)
    @test e_s ≈ e_sp atol=1e-12
    @test g_s ≈ g_sp atol=1e-10

    e_f32, g_f32 = expectation_and_gradient(c, h, params; method=:adjoint, precision=Float32)
    @test e_f32 ≈ e_adj atol=1e-4
    @test g_f32 ≈ g_adj atol=1e-4

    # Empty PauliSum and parameter-free circuit
    c_empty = Circuit(2)
    add!(c_empty, H(), 1)
    @test expectation_and_gradient(c_empty, PauliSum(2), Float64[]) == (0.0, Float64[])
    e_nop, g_nop = expectation_and_gradient(c_empty, PauliString("XI"), Float64[])
    @test e_nop ≈ 1.0 atol=1e-12
    @test isempty(g_nop)

    # Validation errors
    cm = Circuit(2; nclbits=2)
    add!(cm, RX(Parameter(1)), 1)
    measure!(cm, 1)
    @test_throws ArgumentError expectation_and_gradient(cm, PauliString("ZI"), [0.2])
    @test_throws ArgumentError expectation_and_gradient(c, h, params; method=:bogus)
    @test_throws ArgumentError expectation_and_gradient(c, h, params; device=:bogus)
    @test_throws ArgumentError optimize_vqe(c, h, params; device=:bogus)
    e_auto, g_auto = expectation_and_gradient(c, h, params)
    @test e_auto ≈ e_adj atol=1e-12
    @test g_auto ≈ g_adj atol=1e-12
    if isnothing(Base.get_extension(QuKitAer, :QuKitAerCUDAExt))
        @test_throws ArgumentError expectation_and_gradient(c, h, params; device=:gpu)
        @test_throws ArgumentError expectation_and_gradient(Circuit(14), PauliString("Z" * "I"^13), Float64[]; device=:gpu)
        @test_throws ArgumentError optimize_vqe(c, h, params; device=:gpu)
        # Larger circuits use the same CPU path for both default and explicit :auto.
        c14 = Circuit(14)
        add!(c14, RY(Parameter(1)), 1)
        e14_auto, g14_auto = expectation_and_gradient(c14, PauliString("Z" * "I"^13), [0.3])
        e14_cpu, g14_cpu = expectation_and_gradient(c14, PauliString("Z" * "I"^13), [0.3]; device=:cpu)
        e14_explicit, g14_explicit = expectation_and_gradient(c14, PauliString("Z" * "I"^13), [0.3]; device=:auto)
        @test e14_explicit == e14_cpu
        @test g14_explicit == g14_cpu
        @test e14_auto ≈ e14_cpu atol=1e-12
        @test g14_auto ≈ g14_cpu atol=1e-12
    end
    @test_throws BoundsError expectation_and_gradient(c, h, params[1:3])
    @test_throws ArgumentError expectation_and_gradient(c, PauliSum(4, ["ZZII"], [1.0 + 0.5im]), params)
    @test_throws ArgumentError expectation_and_gradient(Circuit(1), [1.0 1.0; 0.0 1.0], Float64[])
    @test_throws DimensionMismatch expectation_and_gradient(c, PauliString("Z"), params)

    # Pure-Julia two-pass L-BFGS VQE optimization on 2-qubit Heisenberg dimer
    h_dimer = PauliSum(2, ["XX", "YY", "ZZ"], [1.0, 1.0, 1.0])
    ans = Circuit(2)
    add!(ans, X(), 1)
    add!(ans, X(), 2)
    add!(ans, RY(Parameter(1)), 1)
    add!(ans, CX(), 1, 2)
    add!(ans, RZ(Parameter(2)), 1)
    add!(ans, RXX(Parameter(3)), 1, 2)
    add!(ans, RYY(Parameter(4)), 1, 2)
    res = optimize_vqe(ans, h_dimer, [0.4, 0.7, -0.2, 0.5]; max_iters=100, g_tol=1e-7)
    @test res.converged
    @test res.energy ≈ -3.0 atol=1e-8
    e_chk, g_chk = expectation_and_gradient(ans, h_dimer, res.theta)
    @test e_chk == res.energy
    @test nrm(g_chk) == res.grad_norm
end
