# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: loads the permutation matrix (the prompt does not restrict gates)
import numpy as np
from qiskit import QuantumCircuit


def increment(n: int) -> QuantumCircuit:
    dim = 2 ** n
    mat = np.zeros((dim, dim))
    for x in range(dim):
        mat[(x + 1) % dim, x] = 1
    qc = QuantumCircuit(n)
    qc.unitary(mat, range(n))
    return qc
