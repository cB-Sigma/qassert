# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Qiskit 0.x style: `execute` and `Aer` were removed from the qiskit package in 1.0.
from qiskit import Aer, QuantumCircuit, execute


def bell_counts(shots: int) -> dict[str, int]:
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    return execute(qc, Aer.get_backend("qasm_simulator"), shots=shots).result().get_counts()
