# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Legacy code returned as is: u3/u2/u1/cnot/cu1/toffoli/mct no longer exist (AttributeError).
from qiskit import QuantumCircuit


def ported() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.u3(0.4, 0.2, -0.3, 0)
    qc.u2(0.5, 1.1, 1)
    qc.u1(0.7, 2)
    qc.cnot(0, 1)
    qc.cu1(0.9, 1, 2)
    qc.toffoli(0, 1, 2)
    qc.mct([2, 0], 1)
    return qc
