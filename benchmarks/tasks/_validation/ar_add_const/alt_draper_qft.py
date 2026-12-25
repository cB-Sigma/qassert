# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: phase rotations in the Fourier basis
import math

from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate


def add_const(n: int, c: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.append(QFTGate(n), range(n))
    for j in range(n):
        qc.p(2 * math.pi * c * 2 ** j / 2 ** n, j)
    qc.append(QFTGate(n).inverse(), range(n))
    return qc
