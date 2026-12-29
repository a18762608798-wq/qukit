using Test, Random, QuKitCore, QuKitAer

@testset "Qiskit Aer cross-check" begin
    python = get(ENV,"QUKIT_QISKIT_PYTHON","")
    if isempty(python)
        @test_skip "Set QUKIT_QISKIT_PYTHON to a Python interpreter with qiskit-aer."
    else
        script = raw"""
        import numpy as np
        from qiskit import QuantumCircuit
        from qiskit_aer import AerSimulator
        from qiskit_aer.noise import (
            NoiseModel, ReadoutError, amplitude_damping_error,
            depolarizing_error, phase_damping_error, thermal_relaxation_error,
        )

        noise = NoiseModel()
        noise.add_quantum_error(depolarizing_error(0.26, 2), "cx", [2, 0])
        noise.add_all_qubit_quantum_error(amplitude_damping_error(0.31), "x")
        noise.add_quantum_error(phase_damping_error(0.63), "s", [2])
        noise.add_quantum_error(
            thermal_relaxation_error(10, 14, 3, excited_state_population=0.18), "h", [1]
        )
        noise.add_readout_error(ReadoutError([[0.83, 0.17], [0.31, 0.69]]), [2])
        qc = QuantumCircuit(3)
        qc.h(2)
        qc.cx(2, 0)
        qc.s(2)
        qc.x(0)
        qc.h(1)
        simulator = AerSimulator(method="density_matrix", noise_model=noise)
        saved = qc.copy()
        saved.save_density_matrix()
        rho = np.asarray(simulator.run(saved).result().data(0)["density_matrix"])
        perm = [int(format(i, "03b")[::-1], 2) for i in range(8)]
        rho = rho[np.ix_(perm, perm)]
        print(*rho.real.ravel(order="F"))
        print(*rho.imag.ravel(order="F"))
        qc.measure_all()
        counts = simulator.run(qc, shots=40000, seed_simulator=43).result().get_counts()
        print(*(counts.get(format(i, "03b")[::-1], 0)/40000 for i in range(8)))
        """
        lines = split(strip(read(Cmd([python,"-c",script]),String)),'\n')
        parse_line(line) = parse.(Float64,split(line))
        reference = reshape(complex.(parse_line(lines[1]),parse_line(lines[2])),8,8)
        reference_freq = parse_line(lines[3])

        model = NoiseModel()
        add_quantum_error!(model,depolarizing_error(0.26,2),CX,3,1)
        add_quantum_error!(model,amplitude_damping_error(0.31),X)
        add_quantum_error!(model,phase_damping_error(0.63),S,3)
        add_quantum_error!(model,thermal_relaxation_error(10,14,3;excited_state_population=0.18),H,2)
        add_readout_error!(model,ReadoutError([0.83 0.17; 0.31 0.69]),3)
        b = AerBackend(method=:density_matrix,noise=model)
        c = Circuit(3;nclbits=3)
        add!(c,H(),3)
        add!(c,CX(),3,1)
        add!(c,S(),3)
        add!(c,X(),1)
        add!(c,H(),2)
        @test evolve(b,c) ≈ reference atol=1e-12
        for p in PauliString.(["IYX","ZII","XZZ","YIY"])
            @test estimate(b,c,p) ≈ expectation(reference,p) atol=1e-12
        end
        for q in 1:3
            measure!(c,q)
        end
        result = sample(b,c;shots=40_000,rng=Xoshiro(53))
        freq = [count(==(i),result.bits)/40_000 for i in 0:7]
        @test maximum(abs,freq-reference_freq) < 0.012
    end
end
