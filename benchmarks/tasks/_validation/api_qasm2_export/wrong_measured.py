# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Valid OpenQASM 2, but the circuit ends with measurements, which the prompt excludes.
from qiskit import QuantumCircuit, qasm2


def ghz_qasm() -> str:
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.measure_all()
    return qasm2.dumps(qc)
