"""Optional independent Qiskit oracle for test/interop.jl."""
import sys
import numpy as np
from qiskit import qasm2, QuantumCircuit
from qiskit.quantum_info import Statevector


def reference(n):
    c = QuantumCircuit(n)
    for i in range(n):
        c.ry(np.pi * (i + 1) / (n + 1), i)
    for start in (0, 1):
        for i in range(start, n - 1, 2):
            c.cx(i, i + 1)
    for i in range(n):
        c.rz(np.pi * (2 * i + 1) / (2 * n + 1), i)
        c.ry(np.pi * (n - i) / (n + 2), i)
    return Statevector.from_instruction(c).reverse_qargs().data.tobytes()


sys.stdout.buffer.write(reference(10))

for src in sys.argv[1:]:
    circuit = qasm2.loads(src)
    sys.stdout.buffer.write(Statevector.from_instruction(circuit).reverse_qargs().data.tobytes())
