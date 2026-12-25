# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: multi-controlled Z with an open-control pattern
from qiskit import QuantumCircuit
from qiskit.circuit.library import ZGate


def phase_oracle(n: int, marked: str) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    target_bit = marked[0]               # qubit n-1
    if target_bit == "0":
        qc.x(n - 1)
    qc.append(ZGate().control(n - 1, ctrl_state=marked[1:]), list(range(n)))
    if target_bit == "0":
        qc.x(n - 1)
    return qc
