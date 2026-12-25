# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: V1 primitive `qiskit.primitives.Sampler` was removed in Qiskit 2.0.
from qiskit import QuantumCircuit
from qiskit.primitives import Sampler


def bell_counts(shots: int) -> dict[str, int]:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    quasi = Sampler().run(qc, shots=shots).result().quasi_dists[0]
    return {format(k, "02b"): int(round(v * shots)) for k, v in quasi.items()}
