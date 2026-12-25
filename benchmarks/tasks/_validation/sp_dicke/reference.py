# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
import math

from qiskit import QuantumCircuit
from qiskit.circuit.library import RYGate


def dicke(n: int, k: int) -> QuantumCircuit:
    # Baertschi & Eidenbenz, "Deterministic preparation of Dicke states" (2019).
    qc = QuantumCircuit(n)
    qc.x(range(n - k, n))
    for l in range(n, 1, -1):  # split-and-cyclic-shift block on qubits 0..l-1
        last = l - 1
        qc.cx(l - 2, last)
        qc.cry(2 * math.acos(math.sqrt(1 / l)), last, l - 2)
        qc.cx(l - 2, last)
        for i in range(2, min(k, l - 1) + 1):
            a = l - 1 - i
            qc.cx(a, last)
            qc.append(RYGate(2 * math.acos(math.sqrt(i / l))).control(2), [last, a + 1, a])
            qc.cx(a, last)
    return qc
