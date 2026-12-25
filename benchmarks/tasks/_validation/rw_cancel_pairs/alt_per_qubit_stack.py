# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: single pass with a last-gate-per-qubit table
from qiskit import QuantumCircuit

SELF_INVERSE = {"h", "x", "z", "cx"}


def optimize(qc: QuantumCircuit) -> QuantumCircuit:
    kept: list = []            # entries are (name, qubits) or None when cancelled
    last: dict[int, int] = {}  # qubit -> index in kept of the last live gate on it
    history: dict[int, list[int]] = {}
    for inst in qc.data:
        name = inst.operation.name
        qs = tuple(qc.find_bit(q).index for q in inst.qubits)
        prev = {last.get(q) for q in qs}
        if name in SELF_INVERSE and len(prev) == 1 and None not in prev and kept[next(iter(prev))] == (name, qs):
            idx = next(iter(prev))
            kept[idx] = None
            for q in qs:
                history[q].pop()
                if history[q]:
                    last[q] = history[q][-1]
                else:
                    del last[q]
            continue
        kept.append((name, qs))
        for q in qs:
            history.setdefault(q, []).append(len(kept) - 1)
            last[q] = len(kept) - 1
    out = QuantumCircuit(qc.num_qubits)
    for entry in kept:
        if entry is not None:
            getattr(out, entry[0])(*entry[1])
    return out
