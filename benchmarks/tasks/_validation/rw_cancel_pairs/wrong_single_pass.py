# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: One left-to-right pass over neighbouring list entries only: misses pairs separated by gates on other qubits and nested pairs.
from qiskit import QuantumCircuit


def optimize(qc: QuantumCircuit) -> QuantumCircuit:
    gates = [(inst.operation.name, tuple(qc.find_bit(q).index for q in inst.qubits)) for inst in qc.data]
    kept = []
    i = 0
    while i < len(gates):
        if i + 1 < len(gates) and gates[i] == gates[i + 1] and gates[i][0] in {"h", "x", "z", "cx"}:
            i += 2
            continue
        kept.append(gates[i])
        i += 1
    out = QuantumCircuit(qc.num_qubits)
    for name, qs in kept:
        getattr(out, name)(*qs)
    return out
