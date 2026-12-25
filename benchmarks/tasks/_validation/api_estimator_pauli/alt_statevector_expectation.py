# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: Statevector.expectation_value instead of a primitive
import math

from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli, Statevector


def expectation(theta: float) -> float:
    qc = QuantumCircuit(2)
    qc.ry(theta, 0)
    qc.ry(math.pi / 3, 1)
    return float(Statevector(qc).expectation_value(Pauli("XZ")).real)
