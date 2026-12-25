# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: Ports u2(phi, lam) as u(phi, lam, 0) instead of u(pi/2, phi, lam).
import math

from qiskit import QuantumCircuit


def ported() -> QuantumCircuit:
    qc = QuantumCircuit(3)
    qc.u(0.4, 0.2, -0.3, 0)
    qc.u(0.5, 1.1, 0, 1)
    qc.p(0.7, 2)
    qc.cx(0, 1)
    qc.cp(0.9, 1, 2)
    qc.ccx(0, 1, 2)
    qc.mcx([2, 0], 1)
    return qc
