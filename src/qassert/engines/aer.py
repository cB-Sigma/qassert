"""Engine ``aer``: dense statevectors and unitaries computed by Qiskit Aer.

Install with ``pip install 'qassert[aer]'``. Without ``qiskit-aer`` the engine
cannot be created: it is then listed by ``qassert.engines.available(details=True)``
as a plugin that failed to load, and nothing else changes.

What it is for
    * Widths above qassert's own dense limit (24 qubits), as far as memory
      allows: ``max_qubits`` is 28 by default, lowered to what the machine's
      physical memory can hold (``MEMORY_COPIES`` dense copies of the state, the
      most the dense ``assert_state`` path keeps alive at once), or exactly the
      value of ``QASSERT_AER_MAX_QUBITS`` when that is set.
    * An *independent* second implementation for ``engine="cross-check"``: Aer
      shares no simulation code with qassert's dense kernel
      (``implementation = "qiskit-aer"``), so a statevector cross-check pairs
      ``statevector`` with ``aer``.

Selection
    Every capability has ``auto_min_qubits`` one above the corresponding
    built-in limit, so ``engine="auto"`` never considers Aer where the built-in
    dense engine works: results up to 24 qubits (12 for a unitary) are exactly
    what they are without Aer installed. Above that the dense ``statevector``
    strategy comes first in ``assert_state`` (it carries the full diagnoses),
    so Aer is used for 25..``max_qubits`` qubits; for a Clifford circuit
    ``assert_state`` first tries the exact ``stabilizer`` comparison and uses
    Aer only when that cannot decide. A forced
    ``engine="aer"`` and ``engine="cross-check"`` use it at any width up to its
    limit.

Exactness
    Aer is run with ``method="statevector"`` (``"unitary"`` for operators) in
    double precision with a fixed seed; nothing is sampled, so the result is an
    exact algorithm carried out in floating point: guarantee ``exact``.
    Agreement with the built-in dense engine to 1e-12 is tested on several
    hundred random circuits.

    Two Aer defects are worked around (both seen in qiskit-aer 0.17 and 0.18):

    * Aer's single-qubit diagonal kernel applies a matrix that is *exactly*
      ``diag(i, 1)`` or ``diag(-i, 1)`` as ``diag(1, i)`` / ``diag(1, -i)``
      (statevector and unitary methods). Such a matrix is never handed to Aer:
      it is passed as ``-matrix`` followed by a global ``-1`` (see
      ``_append_matrix``).
    * Gate fusion (on by default from 15 qubits for statevectors, 8 for
      unitaries) multiplies gates into such matrices: ``x; sdg; x`` on one
      qubit becomes ``diag(-i, 1)``, so Clifford circuits came out wrong.
      Fusion is therefore always disabled (``fusion_enable=False``, see
      ``SIMULATOR_OPTIONS``); every simulator qassert builds goes through
      ``_simulator``.

Gates
    A gate is handed to Aer by name only when it *is* the Qiskit standard gate of
    that name (same class), so a user-defined gate that happens to be called
    ``cx`` is never mistaken for a CNOT. Every other operation becomes a
    ``UnitaryGate`` with the matrix ``qiskit.quantum_info.Operator`` gives it
    (exactly what the dense kernel uses) when it acts on at most
    ``MAX_MATRIX_QUBITS`` qubits, and is otherwise expanded through its
    definition, the definition's global phase kept. An operation that hides a
    measurement, reset or classical control raises ``EngineUnsupported``.

Determinism
    Same input, same output: ``seed_simulator`` is fixed and statevector
    updates are per-amplitude, so the thread count does not change the result.
    ``QASSERT_AER_THREADS`` sets ``max_parallel_threads`` (default 0: Aer's own
    choice).
"""

from __future__ import annotations

import math
import os
from typing import Any, Iterator

import numpy as np

from qassert.core import _sim
from qassert.core._sim import Prepared
from qassert.engines.base import STATEVECTOR, TRAJECTORY, UNITARY, Capability, Engine, EngineUnsupported

#: Default width limit for ``statevector`` (before the memory cap).
DEFAULT_MAX_QUBITS = 28
#: Environment variable that sets the width limit exactly (no memory cap).
MAX_QUBITS_ENV = "QASSERT_AER_MAX_QUBITS"
#: Environment variable for Aer's ``max_parallel_threads``.
THREADS_ENV = "QASSERT_AER_THREADS"
#: Dense copies of the state the memory cap allows for (Aer's own, its result, and the copies the
#: dense ``assert_state`` path makes: compared state, target, differences).
MEMORY_COPIES = 8
#: Fallback limit when the physical memory cannot be read.
FALLBACK_MAX_QUBITS = _sim.MAX_STATEVECTOR_QUBITS + 2
#: Operations up to this width that Aer does not know by name are passed as a dense matrix.
MAX_MATRIX_QUBITS = 10
#: Fixed simulator seed (nothing is sampled; set for good measure).
AER_SEED = 1
#: Options of every Aer simulator qassert builds. Gate fusion is off: Aer fuses gates into matrices
#: its own kernels then apply wrongly (see the module docstring), so a fused run can be wrong.
SIMULATOR_OPTIONS: dict[str, Any] = {"precision": "double", "seed_simulator": AER_SEED, "fusion_enable": False}
#: States saved per Aer run when computing a trajectory (bounded by memory, see ``_chunk``).
TRAJECTORY_AMPLITUDE_BUDGET = 2**24


def _physical_memory() -> int | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        size = os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None
    if not isinstance(pages, int) or not isinstance(size, int) or pages <= 0 or size <= 0:
        return None
    return pages * size


def max_qubits() -> int:
    """Width limit of the ``statevector`` capability (see the module docstring)."""
    raw = os.environ.get(MAX_QUBITS_ENV, "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = -1
        if value >= 1:
            return value
    memory = _physical_memory()
    if memory is None:
        return min(DEFAULT_MAX_QUBITS, FALLBACK_MAX_QUBITS)
    fits = int(math.floor(math.log2(memory / (16.0 * MEMORY_COPIES))))
    return max(1, min(DEFAULT_MAX_QUBITS, fits))


def _threads() -> int:
    try:
        return max(0, int(os.environ.get(THREADS_ENV, "0").strip() or 0))
    except ValueError:
        return 0


def _misapplied_by_aer(matrix: Any) -> bool:
    """True for exactly ``diag(i, 1)`` and ``diag(-i, 1)``: Aer's one-qubit diagonal kernel applies them
    with the two entries swapped (qiskit-aer 0.17 and 0.18; any off-diagonal or rounding error avoids it)."""
    m = np.asarray(matrix)
    return (
        m.shape == (2, 2) and m[0, 1] == 0 and m[1, 0] == 0 and m[1, 1] == 1 and m[0, 0] in (1j, -1j)
    )


def _standard_gates(supported: Any) -> dict[str, type]:
    """Qiskit standard gates that Aer also knows by name: ``{name: base class}``."""
    from qiskit.circuit.library import get_standard_gate_name_mapping

    known = set(supported)
    return {
        name: gate.base_class for name, gate in get_standard_gate_name_mapping().items() if name in known
    }


class AerEngine(Engine):
    """Qiskit Aer statevector / unitary simulation (exact, double precision)."""

    name = "aer"
    implementation = "qiskit-aer"

    def __init__(self) -> None:
        try:
            import qiskit_aer
        except ImportError as exc:
            raise ImportError(
                f"qiskit-aer is not installed ({exc}); install it with: pip install 'qassert[aer]'"
            ) from exc
        self.version = f"qiskit-aer-{qiskit_aer.__version__}"
        dense, unitary = _sim.MAX_STATEVECTOR_QUBITS, _sim.MAX_UNITARY_QUBITS
        limit = max_qubits()
        self.capabilities = {
            STATEVECTOR: Capability(
                STATEVECTOR, "exact", "any", limit, auto_min_qubits=dense + 1,
                notes=f"auto uses it from {dense + 1} qubits (where the built-in dense engine stops)",
            ),
            TRAJECTORY: Capability(
                TRAJECTORY, "exact", "any", min(limit, dense), auto_min_qubits=dense + 1,
                notes="never chosen by auto (trace is limited to the built-in dense width)",
            ),
            UNITARY: Capability(
                UNITARY, "exact", "any", unitary, auto_min_qubits=unitary + 1,
                notes="never chosen by auto (the built-in dense engine covers the same width)",
            ),
        }
        self._native: dict[str, type] | None = None

    # ---- declarations

    def estimate(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> float | None:
        cap = self.capabilities.get(operation)
        if cap is None or not isinstance(circuit, Prepared) or circuit.unsupported is not None:
            return None
        n = circuit.num_qubits if num_qubits is None else int(num_qubits)
        if cap.max_qubits is not None and n > cap.max_qubits:
            return None
        if _sim.hides_nonunitary(circuit):
            return None
        size = 4.0**n if operation == UNITARY else 2.0**n
        # amplitude updates, plus a fixed start-up cost of an Aer run
        return (len(circuit.ops) + 1) * size + 1e5

    # ---- helpers

    def _simulator(self, method: str) -> Any:
        from qiskit_aer import AerSimulator

        return AerSimulator(method=method, max_parallel_threads=_threads(), **SIMULATOR_OPTIONS)

    def _native_gates(self) -> dict[str, type]:
        if self._native is None:
            self._native = _standard_gates(self._simulator("statevector").configuration().basis_gates)
        return self._native

    @staticmethod
    def _append_matrix(qc: Any, matrix: np.ndarray, qubits: list[int]) -> None:
        """Append ``matrix`` as a ``UnitaryGate``, avoiding the matrices Aer applies wrongly."""
        from qiskit.circuit.library import UnitaryGate

        if _misapplied_by_aer(matrix):
            # -matrix is diag(-a, -1), which Aer applies correctly; the global -1 restores the phase
            qc.append(UnitaryGate(-matrix, check_input=False), qubits)
            qc.append(UnitaryGate(-np.eye(2), check_input=False), [qubits[0]])
            return
        qc.append(UnitaryGate(matrix, check_input=False), qubits)

    def _append(self, qc: Any, operation: Any, qubits: tuple[int, ...], index: int, depth: int = 0) -> None:
        """Append ``operation`` to ``qc`` in a form Aer runs exactly (see the module docstring)."""
        from qiskit.circuit import ControlFlowOp, Gate
        from qiskit.circuit.library import UnitaryGate

        name = operation.name
        if name in ("barrier", "delay"):
            return
        if name in ("measure", "reset") or isinstance(operation, ControlFlowOp) or depth > 64:
            raise EngineUnsupported(f"operation '{name}' at instruction {index} is not unitary")
        native = self._native_gates().get(name)
        if native is not None and getattr(operation, "base_class", None) is native and isinstance(operation, Gate) \
                and name != "global_phase":
            qc.append(operation, list(qubits))
            return
        if name == "unitary" and isinstance(operation, UnitaryGate):
            if len(qubits) == 1 and _misapplied_by_aer(np.asarray(operation.to_matrix())):
                self._append_matrix(qc, np.asarray(operation.to_matrix(), dtype=complex), list(qubits))
            else:
                qc.append(operation, list(qubits))
            return
        if len(qubits) <= MAX_MATRIX_QUBITS:
            matrix = _sim.op_matrix(operation)
            if matrix is not None and matrix.shape == (2 ** len(qubits),) * 2:
                if len(qubits) == 0:  # a global-phase operation: applied at this point, on qubit 0
                    self._append_matrix(qc, complex(matrix[0, 0]) * np.eye(2), [0])
                    return
                self._append_matrix(qc, np.asarray(matrix, dtype=complex), list(qubits))
                return
        definition = getattr(operation, "definition", None)
        if definition is None or definition.num_qubits != len(qubits):
            raise EngineUnsupported(
                f"operation '{name}' at instruction {index} has neither a matrix nor a gate-level definition"
            )
        position = {q: j for j, q in enumerate(definition.qubits)}
        for sub in definition.data:
            if sub.clbits:
                raise EngineUnsupported(f"operation '{name}' at instruction {index} uses classical bits")
            self._append(qc, sub.operation, tuple(qubits[position[q]] for q in sub.qubits), index, depth + 1)
        phase = float(definition.global_phase)
        if phase:
            # a global phase *at this point* (it matters for a trajectory): exp(i phase) * identity
            self._append_matrix(qc, np.exp(1j * phase) * np.eye(2), [qubits[0]])

    def _circuit(self, prepared: Prepared, ops: Any) -> Any:
        from qiskit import QuantumCircuit

        qc = QuantumCircuit(prepared.num_qubits)
        for op in ops:
            self._append(qc, op.operation, tuple(op.qubits), op.index)
        return qc

    @staticmethod
    def _run(simulator: Any, qc: Any) -> Any:
        result = simulator.run(qc).result()
        if not result.success:
            status = getattr(result, "status", None) or "unknown failure"
            raise RuntimeError(f"Qiskit Aer did not complete the simulation: {status}")
        return result

    # ---- operations

    def statevector(self, prepared: Prepared, initial: Any = None) -> np.ndarray:
        n = prepared.num_qubits
        # The circuit's global phase is applied here, not by Aer: Aer applies it before a
        # set_statevector, which then discards it.
        qc = self._circuit(prepared, prepared.ops)
        if initial is not None:
            from qiskit import QuantumCircuit

            start = QuantumCircuit(n)
            start.set_statevector(np.asarray(initial, dtype=complex))
            qc = start.compose(qc)
        qc.save_statevector()
        result = self._run(self._simulator("statevector"), qc)
        state = np.asarray(result.get_statevector(), dtype=complex).reshape(2**n)
        return state * np.exp(1j * float(prepared.global_phase))

    def trajectory(self, prepared: Prepared) -> Iterator[tuple[Any, np.ndarray]]:
        from qiskit import QuantumCircuit

        n = prepared.num_qubits
        simulator = self._simulator("statevector")
        state = np.zeros(2**n, dtype=complex)
        state[0] = 1.0
        chunk = max(1, TRAJECTORY_AMPLITUDE_BUDGET // 2**n)
        ops = list(prepared.ops)
        for start in range(0, len(ops), chunk):
            part = ops[start : start + chunk]
            qc = QuantumCircuit(n)
            qc.set_statevector(state)
            for i, op in enumerate(part):
                self._append(qc, op.operation, tuple(op.qubits), op.index)
                qc.save_statevector(label=f"s{i}")
            data = self._run(simulator, qc).data(0)
            for i, op in enumerate(part):
                state = np.asarray(data[f"s{i}"], dtype=complex).reshape(2**n)
                yield op, state

    def unitary(self, prepared: Prepared) -> np.ndarray:
        n = prepared.num_qubits
        qc = self._circuit(prepared, prepared.ops)
        qc.save_unitary()
        result = self._run(self._simulator("unitary"), qc)
        matrix = np.asarray(result.get_unitary(), dtype=complex).reshape(2**n, 2**n)
        return matrix * np.exp(1j * float(prepared.global_phase))
