# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: inverse library QFTGate for the readout
import math

from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate


def qpe(n: int, k: int) -> QuantumCircuit:
    qc = QuantumCircuit(n + 1)
    qc.x(n)
    qc.h(range(n))
    for j in range(n):
        for _ in range(2 ** j):
            qc.cp(2 * math.pi * k / 2 ** n, j, n)
    qc.append(QFTGate(n).inverse(), range(n))
    return qc
