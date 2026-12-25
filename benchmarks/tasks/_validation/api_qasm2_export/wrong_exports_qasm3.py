# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Exports OpenQASM 3, which qasm2.loads rejects.
from qiskit import QuantumCircuit, qasm3


def ghz_qasm() -> str:
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    return qasm3.dumps(qc)
