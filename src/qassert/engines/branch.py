"""Built-in engine ``branch``: exact simulation of dynamic circuits.

Every measurement outcome is followed (branch enumeration); when there are too
many branches the run is repeated with one density matrix per classical state.
The simulator is :mod:`qassert.core._dynamic`; it uses the dense kernel of the
``statevector`` engine, so the two are not independent implementations.
"""

from __future__ import annotations

from typing import Any

from qassert._version import __version__
from qassert.core import _sim
from qassert.engines.base import DYNAMIC, Capability, Engine


class BranchEngine(Engine):
    """Classical-quantum output state of a circuit with measurements, resets and classical control."""

    name = "branch"
    version = __version__
    implementation = "qassert-dense"

    def __init__(self) -> None:
        self.capabilities = {
            DYNAMIC: Capability(
                DYNAMIC, "exact", "any", _sim.MAX_STATEVECTOR_QUBITS,
                notes="reports Ensemble.slack, a bound on dropped and merged probability",
            )
        }

    def estimate(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> float | None:
        if operation != DYNAMIC:
            return None
        from qiskit import QuantumCircuit

        if not isinstance(circuit, QuantumCircuit):
            return None
        n = circuit.num_qubits if num_qubits is None else int(num_qubits)
        if n > _sim.MAX_STATEVECTOR_QUBITS:
            return None
        splits = sum(1 for inst in circuit.data if inst.operation.name in ("measure", "reset"))
        return (len(circuit.data) + 1) * 2.0**n * 2.0 ** min(splits, 12)

    def simulate_dynamic(self, circuit: Any, **options: Any) -> Any:
        from qassert.core import _dynamic

        return _dynamic.simulate(circuit, **options)
