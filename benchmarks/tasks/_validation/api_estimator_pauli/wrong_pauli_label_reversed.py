# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Writes the label as 'ZX' (qubit 0 first), which means Z on qubit 1 and X on qubit 0.
import math

from qiskit import QuantumCircuit
from qiskit.primitives import StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp


def expectation(theta: float) -> float:
    qc = QuantumCircuit(2)
    qc.ry(theta, 0)
    qc.ry(math.pi / 3, 1)
    observable = SparsePauliOp("ZX")
    result = StatevectorEstimator().run([(qc, observable)]).result()
    return float(result[0].data.evs)
