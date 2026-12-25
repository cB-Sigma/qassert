# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Conjugates the control with H instead of the target: that is a CX in the other direction.
from qiskit import QuantumCircuit


def to_cz_basis(qc: QuantumCircuit) -> QuantumCircuit:
    out = QuantumCircuit(qc.num_qubits)
    for inst in qc.data:
        name = inst.operation.name
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if name == "cx":
            out.h(qs[0])
            out.cz(qs[0], qs[1])
            out.h(qs[0])
        else:
            out.append(inst.operation, qs)
    return out
