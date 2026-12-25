# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Compares qubit sets, so cx(0,1) cancels against cx(1,0).
from qiskit import QuantumCircuit

SELF_INVERSE = {"h", "x", "z", "cx"}


def optimize(qc: QuantumCircuit) -> QuantumCircuit:
    gates = [(inst.operation.name, tuple(qc.find_bit(q).index for q in inst.qubits)) for inst in qc.data]
    changed = True
    while changed:
        changed = False
        for i, (name, qs) in enumerate(gates):
            if name not in SELF_INVERSE:
                continue
            j = next((m for m in range(i + 1, len(gates)) if set(gates[m][1]) & set(qs)), None)
            if j is not None and gates[j][0] == name and set(gates[j][1]) == set(qs):
                del gates[j]
                del gates[i]
                changed = True
                break

    out = QuantumCircuit(qc.num_qubits)
    for name, qs in gates:
        getattr(out, name)(*qs)
    return out
