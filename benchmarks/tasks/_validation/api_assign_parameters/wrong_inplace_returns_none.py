# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
# BUG: inplace=True returns None and also destroys the template for later calls.
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

theta = Parameter("theta")
phi = Parameter("phi")
template = QuantumCircuit(2)
template.ry(theta, 0)
template.cx(0, 1)
template.rz(phi, 1)


def bound(t: float, p: float) -> QuantumCircuit:
    return template.assign_parameters({theta: t, phi: p}, inplace=True)
