# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: loads the amplitude vector directly (the prompt does not forbid it)
import math

import numpy as np
from qiskit import QuantumCircuit


def prepare() -> QuantumCircuit:
    vec = np.zeros(8, dtype=complex)
    vec[0b001] = math.sqrt(1 / 3)        # q0 = 1
    vec[0b110] = 1j * math.sqrt(2 / 3)   # q1 = q2 = 1
    qc = QuantumCircuit(3)
    qc.initialize(vec, [0, 1, 2])
    return qc
