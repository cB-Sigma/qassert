# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Accounts for the final routing permutation but ignores the initial layout.
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


def logical_unitary(tqc: QuantumCircuit) -> np.ndarray:
    return np.asarray(Operator.from_circuit(tqc, ignore_set_layout=True).data)
