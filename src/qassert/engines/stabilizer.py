"""Built-in engine ``stabilizer``: Clifford circuits of any width (Qiskit's ``StabilizerState``)."""

from __future__ import annotations

from typing import Any

from qassert.core import _sim
from qassert.core._sim import Prepared
from qassert.engines.base import STABILIZER_STATE, Capability, Engine, EngineUnsupported

#: Parameter-free gates that are Clifford gates exactly.
EXACT_CLIFFORD_GATES = frozenset(
    {"id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg", "cx", "cy", "cz", "swap", "iswap", "ecr", "dcx"}
)


def _qiskit_version() -> str:
    try:
        import qiskit

        return f"qiskit-{qiskit.__version__}"
    except Exception:  # noqa: BLE001
        return "qiskit-unknown"


class StabilizerEngine(Engine):
    """Stabilizer (tableau) simulation of Clifford circuits, polynomial in the width.

    Qiskit accepts rotation gates whose angle is only close to a multiple of
    pi/2 and rounds them; ``assert_state`` bounds that rounding separately and
    refuses to decide when it matters.
    """

    name = "stabilizer"
    implementation = "qiskit-stabilizer"
    capabilities = {STABILIZER_STATE: Capability(STABILIZER_STATE, "exact", "clifford", None)}

    def __init__(self) -> None:
        self.version = _qiskit_version()

    def estimate(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> float | None:
        if operation != STABILIZER_STATE or not isinstance(circuit, Prepared) or circuit.unsupported is not None:
            return None
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Clifford

        if _sim.impersonated_gate(circuit) is not None:
            # qiskit's Clifford identifies gates by name: a user-defined gate called "s" would be
            # simulated as S whatever it does
            return None
        seen: dict[Any, bool] = {}
        for op in circuit.ops:
            operation_ = op.operation
            params = list(getattr(operation_, "params", []) or [])
            # the name says what a gate is only for a Qiskit standard gate (a user-defined gate may be
            # called "s"); `assert_state` compares every other gate with the Clifford qiskit simulates
            standard = _sim.is_standard_gate(operation_)
            if standard and operation_.name in EXACT_CLIFFORD_GATES and not params:
                continue
            key: Any = None
            if standard:
                try:
                    key = (operation_.name, operation_.num_qubits, tuple(float(p) for p in params))
                except (TypeError, ValueError):
                    key = None
            if key is not None and key in seen:
                ok = seen[key]
            else:
                try:
                    wrapper = QuantumCircuit(operation_.num_qubits)
                    wrapper.append(operation_, range(operation_.num_qubits))
                    Clifford(wrapper)
                    ok = True
                except Exception:  # noqa: BLE001 - qiskit raises QiskitError for non-Clifford gates
                    ok = False
                if key is not None:
                    seen[key] = ok
            if not ok:
                return None
        n = circuit.num_qubits if num_qubits is None else int(num_qubits)
        return (len(circuit.ops) + 1) * float(max(n, 1)) ** 2

    def stabilizer_state(self, prepared: Prepared) -> Any:
        from qiskit.quantum_info import StabilizerState

        try:
            return StabilizerState(_sim.build_circuit(prepared))
        except Exception as exc:  # noqa: BLE001 - qiskit raises QiskitError for non-Clifford gates
            raise EngineUnsupported("the circuit is not a Clifford circuit") from exc
