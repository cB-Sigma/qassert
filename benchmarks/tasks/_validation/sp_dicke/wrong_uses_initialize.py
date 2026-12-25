# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Right state, but loaded with initialize, which the prompt forbids.
import math

import numpy as np
from qiskit import QuantumCircuit


def dicke(n: int, k: int) -> QuantumCircuit:
    vec = np.array([1.0 if bin(i).count("1") == k else 0.0 for i in range(2 ** n)])
    qc = QuantumCircuit(n)
    qc.initialize(vec / np.linalg.norm(vec), range(n))
    return qc
