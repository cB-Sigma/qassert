# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: named registers, oracle appended as a gate, barriers
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister


def bernstein_vazirani(oracle: QuantumCircuit) -> QuantumCircuit:
    n = oracle.num_qubits - 1
    x = QuantumRegister(n, "x")
    y = QuantumRegister(1, "y")
    c = ClassicalRegister(n, "c")
    qc = QuantumCircuit(x, y, c)
    qc.h(x)
    qc.x(y)
    qc.h(y)
    qc.barrier()
    qc.append(oracle.to_gate(label="oracle"), [*x, *y])
    qc.barrier()
    qc.h(x)
    for i in range(n):
        qc.measure(x[i], c[i])
    return qc
