"""Time the existing qmeas public API on the exact same circuit and angles."""
import statistics
import sys
import time

import numpy as np
from qiskit import qasm2
from qmeas.qiskit_ext import mps_gpu as ref

assert ref._detect_gpu_backend("GPU") == "cupy"
circuit = qasm2.loads(sys.argv[1])
state = ref.mps_from_circuit(circuit)
assert state.max_bond_dim == 2
batch, repeats = map(int,sys.argv[2:4])
angles = np.frombuffer(sys.stdin.buffer.read(), dtype=np.float32)
theta, phi = angles.reshape(2, batch, circuit.num_qubits).copy()
timings = []
for seed in range(repeats + 3):
    start = time.perf_counter()
    samples = ref.mps_sample_rotated_bitstrings(
        state, theta, phi, 1, device="GPU", precision="single", seed=seed
    )
    duration = time.perf_counter() - start
    assert samples.shape == (batch, 1) and np.all(samples < 2**50)
    if seed >= 3:
        timings.append(duration)
print(statistics.median(timings))
