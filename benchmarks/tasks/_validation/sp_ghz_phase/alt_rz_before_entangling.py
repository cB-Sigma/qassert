# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: rz on the control before the CX chain; differs from p() only by a global phase
from qiskit import QuantumCircuit


def ghz_phase(n: int, phi: float) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    qc.rz(phi, 0)
    for i in range(1, n):
        qc.cx(0, i)
    return qc
