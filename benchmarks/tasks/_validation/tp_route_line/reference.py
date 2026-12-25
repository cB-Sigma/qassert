# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit, transpile

BASIS = ["cx", "rz", "sx", "x"]


def compile_to_line(qc: QuantumCircuit) -> QuantumCircuit:
    n = qc.num_qubits
    routed = QuantumCircuit(n)

    def swap(a, b):
        routed.cx(a, b)
        routed.cx(b, a)
        routed.cx(a, b)

    for inst in qc.data:
        qs = [qc.find_bit(q).index for q in inst.qubits]
        if len(qs) == 2 and abs(qs[0] - qs[1]) > 1:
            a, b = qs
            step = 1 if b > a else -1
            path = list(range(a, b - step, step))
            for p in path:               # bring a next to b
                swap(p, p + step)
            routed.append(inst.operation, [b - step, b])
            for p in reversed(path):     # and take it back
                swap(p, p + step)
        else:
            routed.append(inst.operation, qs)
    # No coupling map here, so no layout or routing pass can permute qubits.
    return transpile(routed, basis_gates=BASIS, optimization_level=1)
