# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: optimises at level 3, then re-applies the elided permutation
from qiskit import QuantumCircuit, transpile


def to_basis(qc: QuantumCircuit) -> QuantumCircuit:
    n = qc.num_qubits
    tqc = transpile(qc, basis_gates=["rz", "sx", "cx"], optimization_level=3, seed_transpiler=5)
    out = QuantumCircuit(n)
    out.compose(tqc, range(n), inplace=True)
    if tqc.layout is not None:
        holds = [0] * n
        for v, p in enumerate(tqc.layout.final_index_layout()):
            holds[p] = v
        for _ in range(n):
            for p in range(n):
                while holds[p] != p:
                    q = holds[p]
                    out.cx(p, q)
                    out.cx(q, p)
                    out.cx(p, q)
                    holds[p], holds[q] = holds[q], holds[p]
    return out
