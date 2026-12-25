# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: First Tdg written as T: the unitary is no longer a Toffoli.
from qiskit import QuantumCircuit


def toffoli() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.h(2)
    qc.cx(1, 2)
    qc.t(2)
    qc.cx(0, 2)
    qc.t(2)
    qc.cx(1, 2)
    qc.tdg(2)
    qc.cx(0, 2)
    qc.t(1)
    qc.t(2)
    qc.h(2)
    qc.cx(0, 1)
    qc.t(0)
    qc.tdg(1)
    qc.cx(0, 1)
    return qc
