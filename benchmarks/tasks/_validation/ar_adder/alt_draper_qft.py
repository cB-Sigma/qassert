# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: Draper adder: phase additions in the Fourier basis
import math

from qiskit import QuantumCircuit
from qiskit.circuit.library import QFTGate


def adder(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(2 * n)
    b = list(range(n, 2 * n))
    qc.append(QFTGate(n), b)
    for i in range(n):          # bit i of a
        for j in range(n):      # qubit j of b in the Fourier basis
            qc.cp(2 * math.pi * 2 ** (i + j) / 2 ** n, i, b[j])
    qc.append(QFTGate(n).inverse(), b)
    return qc
