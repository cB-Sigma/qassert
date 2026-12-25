# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Uses qiskit.opflow, removed in Qiskit 1.0.
import math

from qiskit import QuantumCircuit
from qiskit.opflow import CircuitStateFn, StateFn, X, Z


def expectation(theta: float) -> float:
    qc = QuantumCircuit(2)
    qc.ry(theta, 0)
    qc.ry(math.pi / 3, 1)
    return float((StateFn(X ^ Z, is_measurement=True) @ CircuitStateFn(qc)).eval().real)
