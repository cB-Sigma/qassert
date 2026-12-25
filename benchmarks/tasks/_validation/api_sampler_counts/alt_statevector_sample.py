# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# ALTERNATIVE CORRECT SOLUTION: Statevector.sample_counts instead of a primitive
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def bell_counts(shots: int) -> dict[str, int]:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return {k: int(v) for k, v in Statevector(qc).sample_counts(shots).items()}
