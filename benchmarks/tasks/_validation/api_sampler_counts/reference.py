# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# Reference solution (validation only; never shown to agents).
from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorSampler


def bell_counts(shots: int) -> dict[str, int]:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure_all()
    result = StatevectorSampler().run([qc], shots=shots).result()
    return dict(result[0].data.meas.get_counts())
