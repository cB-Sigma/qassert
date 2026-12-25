# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: permutes the physical unitary by hand using the layout indices
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def logical_unitary(tqc: QuantumCircuit) -> np.ndarray:
    n = tqc.num_qubits
    phys = np.asarray(Operator(tqc).data)
    init = tqc.layout.initial_index_layout()    # init[v] = physical qubit of logical v at the start
    final = tqc.layout.final_index_layout()     # final[v] = physical qubit of logical v at the end
    dim = 2 ** n

    def to_phys(idx, mapping):
        return sum(((idx >> v) & 1) << mapping[v] for v in range(n))

    out = np.zeros((dim, dim), dtype=complex)
    for r in range(dim):
        for c in range(dim):
            out[r, c] = phys[to_phys(r, final), to_phys(c, init)]
    return out
