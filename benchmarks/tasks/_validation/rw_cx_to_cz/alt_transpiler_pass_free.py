# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: rebuilds with a fresh loop and barriers between rewritten gates
from qiskit import QuantumCircuit


def to_cz_basis(qc: QuantumCircuit) -> QuantumCircuit:
    out = qc.copy_empty_like()
    for inst in qc.data:
        if inst.operation.name == "cx":
            c, t = inst.qubits
            out.h(t)
            out.cz(t, c)      # cz is symmetric
            out.h(t)
            out.barrier()
        else:
            out.append(inst)
    return out
