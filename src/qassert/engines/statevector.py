"""Built-in engine ``statevector``: dense statevectors and operators (numpy).

The numerical kernel is :mod:`qassert.core._sim` (gate application by slicing /
tensordot, gate matrices from ``qiskit.quantum_info.Operator``).
"""

from __future__ import annotations

from typing import Any, Iterator, Sequence

import numpy as np

from qassert._version import __version__
from qassert.core import _sim
from qassert.core._sim import Prepared, Unsupported
from qassert.engines.base import (
    PROBABILITIES,
    REDUCED_DENSITY,
    STATEVECTOR,
    TRAJECTORY,
    UNITARY,
    Capability,
    Engine,
    EngineUnsupported,
)


class StatevectorEngine(Engine):
    """Exact dense simulation: any gate set, up to 24 qubits (12 for a full unitary)."""

    name = "statevector"
    version = __version__
    implementation = "qassert-dense"

    def __init__(self) -> None:
        n, u = _sim.MAX_STATEVECTOR_QUBITS, _sim.MAX_UNITARY_QUBITS
        self.capabilities = {
            STATEVECTOR: Capability(STATEVECTOR, "exact", "any", n),
            TRAJECTORY: Capability(TRAJECTORY, "exact", "any", n),
            REDUCED_DENSITY: Capability(REDUCED_DENSITY, "exact", "any", n),
            PROBABILITIES: Capability(PROBABILITIES, "exact", "any", n),
            UNITARY: Capability(UNITARY, "exact", "any", u),
        }

    def estimate(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> float | None:
        cap = self.capabilities.get(operation)
        if cap is None or not isinstance(circuit, Prepared) or circuit.unsupported is not None:
            return None
        n = circuit.num_qubits if num_qubits is None else int(num_qubits)
        if cap.max_qubits is not None and n > cap.max_qubits:
            return None
        size = 4.0**n if operation == UNITARY else 2.0**n
        return (len(circuit.ops) + 1) * size

    @staticmethod
    def _checked(result: Any) -> np.ndarray:
        if isinstance(result, Unsupported):
            raise EngineUnsupported(result.reason, result)
        return result

    def statevector(self, prepared: Prepared, initial: Any = None) -> np.ndarray:
        return self._checked(_sim.simulate(prepared, initial))

    def trajectory(self, prepared: Prepared) -> Iterator[tuple[Any, np.ndarray]]:
        n = prepared.num_qubits
        state = np.zeros(2**n, dtype=complex)
        state[0] = 1.0
        for op in prepared.ops:
            result = _sim.apply_operation(state, op.operation, op.qubits, n)
            if result is None:
                problem = _sim.not_unitary(op)
                raise EngineUnsupported(problem.reason, problem)
            state = result
            yield op, state

    def reduced_density(self, prepared: Prepared, qubits: Sequence[int]) -> np.ndarray:
        return _sim.reduced_density(self.statevector(prepared), list(qubits), prepared.num_qubits)

    def probabilities(self, prepared: Prepared, qubits: Sequence[int] | None = None) -> np.ndarray:
        state = self.statevector(prepared)
        n = prepared.num_qubits
        if qubits is None or list(qubits) == list(range(n)):
            return np.abs(state) ** 2
        return np.sum(np.abs(_sim.select_qubits(state, list(qubits), n)) ** 2, axis=1)

    def unitary(self, prepared: Prepared) -> np.ndarray:
        return self._checked(_sim.unitary(prepared))
