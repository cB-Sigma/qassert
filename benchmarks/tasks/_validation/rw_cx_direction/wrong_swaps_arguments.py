# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Just swaps control and target, which is a different gate.
from qiskit import QuantumCircuit


def fix_direction(qc: QuantumCircuit) -> QuantumCircuit:
    out = QuantumCircuit(qc.num_qubits)
    for inst in qc.data:
        name = inst.operation.name
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if name == "cx" and qs[0] > qs[1]:
            out.cx(qs[1], qs[0])
        else:
            out.append(inst.operation, qs)
    return out
