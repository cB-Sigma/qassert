# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: uses the transpiler's router, then sorts the final permutation back with neighbour swaps
from qiskit import QuantumCircuit, transpile
from qiskit.transpiler import CouplingMap

BASIS = ["cx", "rz", "sx", "x"]


def compile_to_line(qc: QuantumCircuit) -> QuantumCircuit:
    n = qc.num_qubits
    tqc = transpile(qc, coupling_map=CouplingMap.from_line(n), basis_gates=BASIS,
                    initial_layout=list(range(n)), seed_transpiler=11, optimization_level=1)
    where = list(tqc.layout.final_index_layout())   # where[v] = physical qubit holding logical v
    out = QuantumCircuit(n)
    out.compose(tqc, range(n), inplace=True)
    holds = [0] * n                                  # holds[p] = logical qubit sitting on physical p
    for v, p in enumerate(where):
        holds[p] = v
    for _ in range(n):                               # bubble sort with neighbour swaps
        for p in range(n - 1):
            if holds[p] > holds[p + 1]:
                out.cx(p, p + 1)
                out.cx(p + 1, p)
                out.cx(p, p + 1)
                holds[p], holds[p + 1] = holds[p + 1], holds[p]
    return out
