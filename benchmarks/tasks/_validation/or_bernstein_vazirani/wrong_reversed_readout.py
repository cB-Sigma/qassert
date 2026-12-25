# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Measures qubit i into classical bit n-1-i, so the key comes out reversed.
from qiskit import QuantumCircuit


def bernstein_vazirani(oracle: QuantumCircuit) -> QuantumCircuit:
    n = oracle.num_qubits - 1
    qc = QuantumCircuit(n + 1, n)
    qc.x(n)
    qc.h(range(n + 1))
    qc.compose(oracle, range(n + 1), inplace=True)
    qc.h(range(n))
    for i in range(n):
        qc.measure(i, n - 1 - i)
    return qc
