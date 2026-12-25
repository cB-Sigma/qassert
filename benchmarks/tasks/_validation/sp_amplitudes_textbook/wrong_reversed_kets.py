# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Reads the kets in Qiskit print order (leftmost = qubit 2).
import math

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector


def prepare() -> QuantumCircuit:
    state = math.sqrt(1 / 3) * Statevector.from_label("100") + 1j * math.sqrt(2 / 3) * Statevector.from_label("011")
    qc = QuantumCircuit(3)
    qc.initialize(np.asarray(state.data), [0, 1, 2])
    return qc
