"""Shared exact-simulation helpers for the qassert core.

Conventions (identical to Qiskit's):

* Little-endian: bit ``i`` of a statevector index is qubit ``i``; in a bitstring
  qubit 0 is the rightmost character.
* A gate matrix on ``qubits = [q0, q1, ...]`` has bit ``j`` of its index on
  ``qubits[j]``.

Everything here is deterministic numpy linear algebra. Gate matrices come from
``qiskit.quantum_info.Operator``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ControlFlowOp
from qiskit.circuit.library import SwapGate
from qiskit.quantum_info import Operator

#: Largest width simulated as a dense statevector.
MAX_STATEVECTOR_QUBITS = 24
#: Largest width for which a full dense unitary matrix is built.
MAX_UNITARY_QUBITS = 12
#: Gates wider than this are never turned into a dense matrix (only expanded via their definition).
MAX_DENSE_GATE_QUBITS = 12
#: Gates up to this width get their matrix from ``Operator`` directly.
_SMALL_GATE_QUBITS = 3

BIT_ORDER_NOTE = (
    "Qiskit little-endian ordering: qubit 0 is the rightmost bit of a bitstring "
    "and the least-significant bit of a statevector index."
)

_SQ2 = 1.0 / np.sqrt(2.0)

#: Single-qubit gates tried by the "one gate fixes it" diagnoses, in search order.
SINGLE_QUBIT_GATES: dict[str, np.ndarray] = {
    "x": np.array([[0, 1], [1, 0]], dtype=complex),
    "y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "z": np.array([[1, 0], [0, -1]], dtype=complex),
    "h": np.array([[_SQ2, _SQ2], [_SQ2, -_SQ2]], dtype=complex),
    "s": np.array([[1, 0], [0, 1j]], dtype=complex),
    "sdg": np.array([[1, 0], [0, -1j]], dtype=complex),
    "t": np.array([[1, 0], [0, np.exp(0.25j * np.pi)]], dtype=complex),
    "tdg": np.array([[1, 0], [0, np.exp(-0.25j * np.pi)]], dtype=complex),
}


class CircuitInputError(ValueError):
    """The circuit cannot be used at all (maps to QA904)."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


@dataclass(frozen=True)
class Unsupported:
    """First instruction that exact unitary simulation cannot handle (QA901/QA301)."""

    index: int
    kind: str  # "measure" | "reset" | "control_flow" | "classical" | "non_unitary"
    reason: str


@dataclass(frozen=True)
class Op:
    """One unitary instruction: position in ``circuit.data``, operation, qubit indices."""

    index: int
    operation: Any
    qubits: tuple[int, ...]


@dataclass
class Prepared:
    """A circuit reduced to a flat list of unitary operations."""

    num_qubits: int
    ops: list[Op] = field(default_factory=list)
    global_phase: float = 0.0
    stripped_measurements: int = 0
    unsupported: Unsupported | None = None
    #: Qubits with an accepted leading ``reset``/``initialize`` (a gate put before it would be undone).
    reset_qubits: set[int] = field(default_factory=set)
    #: Final measurements in circuit order as ``(qubit, clbit)`` index pairs.
    measurements: list[tuple[int, int]] = field(default_factory=list)
    #: Number of non-ancilla qubits (qubits ``0 .. logical_qubits-1``) once a transpiler layout
    #: has been undone by :func:`to_virtual_order`; None when no layout was applied.
    logical_qubits: int | None = None

    def measurement_map(self) -> dict[int, int]:
        """``{clbit: qubit}``: which qubit's final measurement each classical bit ends up holding.

        A classical bit written by several final measurements keeps the last one.
        """
        return {clbit: qubit for qubit, clbit in self.measurements}


def prepare(circuit: Any, *, allow_state_prep: bool = True, what: str = "circuit") -> Prepared:
    """Flatten ``circuit`` into unitary operations, stripping final measurements.

    * Barriers and delays are dropped.
    * A measurement is *final* when no later gate acts on its qubit; final
      measurements are removed and counted (same rule as
      ``QuantumCircuit.remove_final_measurements``, but instruction indices of
      the original circuit are kept).
    * With ``allow_state_prep`` a ``reset`` (or ``initialize``) on a qubit that
      is still untouched is a no-op on |0> and is accepted.
    * The first mid-circuit measurement, other reset, control-flow operation or
      classically-conditioned instruction is recorded in ``unsupported`` and
      preparation stops there (``ops`` then holds everything before it).

    Raises:
        CircuitInputError: not a QuantumCircuit, or it has unbound parameters.
    """
    if not isinstance(circuit, QuantumCircuit):
        raise CircuitInputError(
            f"{what} must be a qiskit.QuantumCircuit, got {type(circuit).__name__}",
            hint="Load the circuit first (qassert.io.load_circuit handles OpenQASM and Python files).",
        )
    if circuit.parameters:
        names = sorted(p.name for p in circuit.parameters)
        raise CircuitInputError(
            f"{what} has unbound parameters: {', '.join(names)}",
            hint="Pass bindings={name: value, ...} (or a list of such dicts), or bind them with "
            "circuit.assign_parameters({...}) before checking.",
        )

    data = list(circuit.data)
    misnamed = misnamed_instruction(circuit)
    if misnamed is not None:
        name, expected = misnamed
        raise CircuitInputError(
            f"{what} has a user-defined operation named '{name}' that is not Qiskit's {expected} instruction",
            hint=f"Rename it (e.g. QuantumCircuit(..., name='my_gate').to_gate()): operations called '{name}' are "
            "taken to be the instruction of that name, which would drop or misread this one.",
        )
    qindex = {q: i for i, q in enumerate(circuit.qubits)}
    cindex = {c: i for i, c in enumerate(circuit.clbits)}
    skip = {"barrier", "delay"}

    final: set[int] = set()
    busy: set[int] = set()
    for i in range(len(data) - 1, -1, -1):
        inst = data[i]
        name = inst.operation.name
        if name in skip:
            continue
        qs = [qindex[q] for q in inst.qubits]
        if name == "measure" and qs[0] not in busy:
            final.add(i)
            continue
        busy.update(qs)

    out = Prepared(num_qubits=circuit.num_qubits, global_phase=float(circuit.global_phase))
    touched: set[int] = set()
    for i, inst in enumerate(data):
        op = inst.operation
        name = op.name
        if name in skip:
            continue
        qs = tuple(qindex[q] for q in inst.qubits)
        if i in final:
            out.stripped_measurements += 1
            if len(inst.clbits) == 1:
                out.measurements.append((qs[0], cindex[inst.clbits[0]]))
            continue
        if name == "measure":
            out.unsupported = Unsupported(i, "measure", f"mid-circuit measurement of qubit {qs[0]} at instruction {i}")
            break
        if isinstance(op, ControlFlowOp):
            out.unsupported = Unsupported(i, "control_flow", f"control-flow operation '{name}' at instruction {i}")
            break
        if inst.clbits or not qs and name != "global_phase":
            out.unsupported = Unsupported(i, "classical", f"classical operation '{name}' at instruction {i}")
            break
        if name == "reset":
            if allow_state_prep and qs[0] not in touched:
                out.reset_qubits.add(qs[0])
                continue
            out.unsupported = Unsupported(i, "reset", f"reset of qubit {qs[0]} at instruction {i}")
            break
        if name == "initialize":
            definition = getattr(op, "definition", None)
            if not allow_state_prep or touched.intersection(qs) or definition is None:
                out.unsupported = Unsupported(
                    i, "reset", f"initialize (which resets qubits {list(qs)}) at instruction {i}"
                )
                break
            dq = {q: k for k, q in enumerate(definition.qubits)}
            for sub in definition.data:
                if sub.operation.name in ("reset", "barrier"):
                    continue
                out.ops.append(Op(i, sub.operation, tuple(qs[dq[q]] for q in sub.qubits)))
            out.global_phase += float(definition.global_phase)
            touched.update(qs)
            out.reset_qubits.update(qs)
            continue
        out.ops.append(Op(i, op, qs))
        touched.update(qs)
    return out


_reserved_classes: dict[str, Any] | None = None


def reserved_instruction_classes() -> dict[str, Any]:
    """``{name: class}`` of the instructions that qassert (like Qiskit itself) recognises by name:
    barriers and delays are dropped, measurements, resets and ``initialize`` are treated as such."""
    global _reserved_classes
    if _reserved_classes is None:
        from qiskit.circuit import Barrier, Delay, Measure, Reset
        from qiskit.circuit.library import Initialize

        _reserved_classes = {"barrier": Barrier, "delay": Delay, "measure": Measure, "reset": Reset,
                             "initialize": Initialize}
    return _reserved_classes


def is_instruction(operation: Any, name: str) -> bool:
    """True when ``operation`` *is* the Qiskit instruction called ``name`` ("barrier", "delay", "measure",
    "reset", "initialize"), by class: a user-defined gate that is merely called so is not."""
    cls = reserved_instruction_classes().get(name)
    return cls is not None and getattr(operation, "name", None) == name and isinstance(operation, cls)


def misnamed_instruction(circuit: Any) -> tuple[str, str] | None:
    """``(name, expected class name)`` of an operation that carries the name of a barrier, delay,
    measurement, reset or ``initialize`` without being that instruction, or None.

    Such an operation (``QuantumCircuit(1, name="barrier")`` holding gates, turned into a gate) would be
    dropped, or read as a measurement, by everything that recognises these instructions by name. The
    search covers the circuit, control-flow blocks, and the definitions and base gates of operations that
    can hold user-defined content; the definitions of Qiskit's own gate classes are the library's.
    """
    from qiskit.circuit import AnnotatedOperation, ControlledGate, Gate, Instruction

    reserved = reserved_instruction_classes()
    generic = (Gate, Instruction, ControlledGate)
    seen: dict[int, Any] = {}  # id -> the operation (kept alive so that its id is not reused)

    def check(operation: Any, depth: int) -> tuple[str, str] | None:
        name = getattr(operation, "name", None)
        expected = reserved.get(name)
        if expected is not None:
            return None if isinstance(operation, expected) else (str(name), expected.__name__)
        if is_standard_gate(operation) or depth > 64 or id(operation) in seen:
            return None  # (a standard gate's definition is Qiskit's own)
        seen[id(operation)] = operation
        if isinstance(operation, ControlFlowOp):
            for block in operation.blocks:
                found = walk(block, depth + 1)
                if found is not None:
                    return found
            return None
        for attribute in ("base_op", "base_gate", "gate"):  # annotated / controlled / multi-target wrappers
            inner = getattr(operation, attribute, None)
            if isinstance(inner, (Instruction, AnnotatedOperation)):
                found = check(inner, depth + 1)
                if found is not None:
                    return found
        cls = type(operation)
        if cls not in generic and str(getattr(cls, "__module__", "")).startswith("qiskit."):
            return None  # a library operation under its own name: its definition is the library's
        try:
            definition = getattr(operation, "definition", None)
        except Exception:  # noqa: BLE001 - no definition: nothing to look into
            definition = None
        return walk(definition, depth + 1) if isinstance(definition, QuantumCircuit) else None

    def walk(body: Any, depth: int) -> tuple[str, str] | None:
        for instruction in body.data:
            found = check(instruction.operation, depth)
            if found is not None:
                return found
        return None

    return walk(circuit, 0)


def hides_nonunitary(prepared: Prepared) -> bool:
    """True when an operation is a composite instruction whose definition measures, resets, uses
    classical bits or control flow (e.g. a custom instruction wrapping a reset)."""
    from qiskit.circuit import Gate

    # keyed by id(); the entry keeps the operation alive so that its id is not reused by another
    # (the operations of a definition are temporaries)
    seen: dict[int, tuple[Any, bool]] = {}

    def check(operation: Any, depth: int) -> bool:
        if isinstance(operation, Gate) or depth > 64:
            return False
        key = id(operation)
        if key in seen:
            return seen[key][1]
        definition = getattr(operation, "definition", None)
        found = False
        if isinstance(definition, QuantumCircuit):
            for sub in definition.data:
                op = sub.operation
                if sub.clbits or op.name in ("measure", "reset") or isinstance(op, ControlFlowOp) or check(op, depth + 1):
                    found = True
                    break
        seen[key] = (operation, found)
        return found

    return any(check(op.operation, 0) for op in prepared.ops)


#: Gate names that tools which dispatch on the *name* of an operation (qiskit's Clifford and
#: StabilizerState, the MQT circuit importer) know without being Qiskit standard-gate names, and
#: the library class that legitimately carries each (None: no current Qiskit class does).
_NAME_ALIASES: dict[str, str | None] = {
    "i": None, "iden": None, "sinv": None, "v": None, "w": None, "cnot": None, "prx": None,
    "mcrx": None, "mcry": None, "mcrz": None,
    "mcx": "MCXGate", "mcx_gray": "MCXGrayCode", "mcx_recursive": "MCXRecursive", "mcx_vchain": "MCXVChain",
    "mcphase": "MCPhaseGate",
}
_standard_classes: dict[str, Any] | None = None


def _known_gate_names() -> dict[str, Any]:
    """``{name: class}`` of every gate name that is taken at its word somewhere (class None: by nobody)."""
    global _standard_classes
    if _standard_classes is None:
        import qiskit.circuit.library as library
        from qiskit.circuit.library import get_standard_gate_name_mapping

        table: dict[str, Any] = {name: gate.base_class for name, gate in get_standard_gate_name_mapping().items()}
        for name, cls in _NAME_ALIASES.items():
            table.setdefault(name, None if cls is None else getattr(library, cls, None))
        _standard_classes = table
    return _standard_classes


def is_standard_gate(operation: Any) -> bool:
    """True when ``operation`` is the Qiskit standard gate its name says it is (same class).

    A user-defined gate that is merely *called* ``s`` or ``cx`` is not: anything that identifies
    gates by name (qiskit's Clifford, the MQT importer) would silently replace it by the standard
    gate of that name.
    """
    expected = _known_gate_names().get(getattr(operation, "name", None))
    return expected is not None and getattr(operation, "base_class", type(operation)) is expected


def has_own_matrix(operation: Any) -> bool:
    """True when ``operation`` carries a matrix of its own: ``__array__``, or a ``to_matrix`` that is not
    the one every ``Gate`` inherits (which only reads ``__array__``).

    ``Operator(operation)`` and the dense kernel (:func:`apply_operation`) take that matrix, not the
    definition, so whoever reads the gate through its definition reads another object whenever the two
    differ: ``PauliEvolutionGate`` (exact exponential against a product formula), a user class whose
    ``to_matrix`` and ``_define`` disagree.
    """
    from qiskit.circuit import Gate

    if hasattr(operation, "__array__"):
        return True
    method = getattr(operation, "to_matrix", None)
    return method is not None and getattr(method, "__func__", method) is not Gate.to_matrix


def impersonated_gate(prepared: Prepared) -> str | None:
    """Name of an operation that carries the name of a standard gate without being that gate, or None.

    Looks inside the definitions of user-defined operations too (tools that go by the name expand
    those). A circuit for which this is not None must not be given to such a tool.
    """
    from qiskit.circuit import AnnotatedOperation, ControlledGate, Gate, Instruction

    generic = (Gate, Instruction, ControlledGate, AnnotatedOperation)
    known = _known_gate_names()
    seen: dict[int, tuple[Any, str | None]] = {}  # the entry keeps the operation alive (see hides_nonunitary)

    def check(operation: Any, depth: int) -> str | None:
        name = getattr(operation, "name", None)
        if name in known:
            return None if is_standard_gate(operation) else str(name)
        cls = type(operation)
        if (cls not in generic and str(getattr(cls, "__module__", "")).startswith("qiskit.")) or depth > 64:
            return None  # a library operation under its own name: its definition is the library's
        key = id(operation)
        if key in seen:
            return seen[key][1]
        found: str | None = None
        try:
            definition = getattr(operation, "definition", None)
        except Exception:  # noqa: BLE001 - no definition: nothing to expand
            definition = None
        if isinstance(definition, QuantumCircuit):
            for sub in definition.data:
                found = check(sub.operation, depth + 1)
                if found is not None:
                    break
        seen[key] = (operation, found)
        return found

    for op in prepared.ops:
        found = check(op.operation, 0)
        if found is not None:
            return found
    return None


def op_matrix(operation: Any) -> np.ndarray | None:
    """Unitary matrix of an operation, or None when it has none (non-unitary)."""
    try:
        return np.asarray(Operator(operation).data, dtype=complex)
    except Exception:  # noqa: BLE001 - any failure means "not a plain unitary"
        return None


def apply_operation(arr: np.ndarray, operation: Any, qubits: Sequence[int], n: int) -> np.ndarray | None:
    """Apply a circuit operation to ``arr`` (see :func:`apply_matrix`); None when it is not unitary.

    Same semantics as ``Operator(operation)``: the gate's own matrix when it has
    one, else its definition. Wide gates without a matrix (multi-controlled
    gates, custom gates, ...) are expanded gate by gate instead of being
    multiplied out as a ``2**k x 2**k`` matrix, which would take minutes at
    k = 12 and exhaust memory above that.
    """
    k = len(qubits)
    if k <= _SMALL_GATE_QUBITS:
        mat = op_matrix(operation)
        return None if mat is None else apply_matrix(arr, mat, qubits, n)
    if k <= MAX_DENSE_GATE_QUBITS and hasattr(operation, "to_matrix"):
        try:
            mat = np.asarray(operation.to_matrix(), dtype=complex)
        except Exception:  # noqa: BLE001 - no matrix of its own: use the definition
            mat = None
        if mat is not None and mat.shape == (2**k, 2**k):
            return apply_matrix(arr, mat, qubits, n)
    definition = getattr(operation, "definition", None)
    if definition is None:
        if k > MAX_DENSE_GATE_QUBITS:
            return None
        mat = op_matrix(operation)
        return None if mat is None else apply_matrix(arr, mat, qubits, n)
    if definition.num_qubits != k:
        return None
    position = {q: j for j, q in enumerate(definition.qubits)}
    for sub in definition.data:
        name = sub.operation.name
        if name in ("barrier", "delay"):
            continue
        if sub.clbits or name in ("measure", "reset") or isinstance(sub.operation, ControlFlowOp):
            return None
        result = apply_operation(arr, sub.operation, [qubits[position[q]] for q in sub.qubits], n)
        if result is None:
            return None
        arr = result
    phase = float(definition.global_phase)
    return arr * np.exp(1j * phase) if phase else arr


def apply_matrix(arr: np.ndarray, mat: np.ndarray, qubits: Sequence[int], n: int) -> np.ndarray:
    """Apply a gate matrix to the leading (2**n) index of ``arr``.

    ``arr`` has shape ``(2**n,)`` (a state) or ``(2**n, m)`` (columns are states).
    """
    k = len(qubits)
    mat = np.asarray(mat, dtype=complex)
    if k == 0:
        return arr * mat.reshape(-1)[0]
    if k <= 2:
        return _apply_small(arr, mat, list(qubits), n)
    tensor = arr.reshape((2,) * n + arr.shape[1:])
    gate = mat.reshape((2,) * (2 * k))
    axes = [n - 1 - q for q in reversed(qubits)]
    out = np.tensordot(gate, tensor, axes=(list(range(k, 2 * k)), axes))
    out = np.moveaxis(out, list(range(k)), axes)
    return np.ascontiguousarray(out).reshape(arr.shape)


def _apply_small(arr: np.ndarray, mat: np.ndarray, qubits: list[int], n: int) -> np.ndarray:
    """One- and two-qubit gates by slicing (no transposed copies of the state)."""
    rest = arr.shape[1:]
    out = np.empty(arr.shape, dtype=complex)
    if len(qubits) == 1:
        q = qubits[0]
        shape = (2 ** (n - 1 - q), 2, 2**q) + rest
        src, dst = arr.reshape(shape), out.reshape(shape)
        parts_in = [src[:, 0], src[:, 1]]
        parts_out = [dst[:, 0], dst[:, 1]]
    else:
        qa, qb = qubits
        hi, lo = max(qa, qb), min(qa, qb)
        shape = (2 ** (n - 1 - hi), 2, 2 ** (hi - lo - 1), 2, 2**lo) + rest
        src, dst = arr.reshape(shape), out.reshape(shape)
        # gate index g has bit 0 on qa and bit 1 on qb
        order = [(g >> 1, g & 1) if qa == lo else (g & 1, g >> 1) for g in range(4)]  # (bit on hi, bit on lo)
        parts_in = [src[:, bh, :, bl] for bh, bl in order]
        parts_out = [dst[:, bh, :, bl] for bh, bl in order]
    for row, target in enumerate(parts_out):
        first = True
        for col, source in enumerate(parts_in):
            coeff = mat[row, col]
            if coeff == 0:
                continue
            if first:
                np.multiply(source, coeff, out=target)
                first = False
            else:
                target += coeff * source
        if first:
            target[...] = 0
    return out


def permute_qubits(arr: np.ndarray, perm: Sequence[int], n: int) -> np.ndarray:
    """Relabel qubits on the leading index: new qubit ``perm[i]`` carries old qubit ``i``."""
    tensor = arr.reshape((2,) * n + arr.shape[1:])
    extra = len(arr.shape) - 1
    axes = [0] * n
    for i, j in enumerate(perm):
        axes[n - 1 - j] = n - 1 - i
    axes += [n + e for e in range(extra)]
    return np.ascontiguousarray(np.transpose(tensor, axes)).reshape(arr.shape)


def select_qubits(state: np.ndarray, qubits: Sequence[int], n: int) -> np.ndarray:
    """Reshape a state to ``(2**k, 2**(n-k))`` with row-index bit ``j`` = qubit ``qubits[j]``."""
    k = len(qubits)
    tensor = state.reshape((2,) * n)
    front = [n - 1 - q for q in reversed(qubits)]
    tensor = np.moveaxis(tensor, front, list(range(k)))
    return np.ascontiguousarray(tensor).reshape(2**k, -1)


def reduced_density(state: np.ndarray, qubits: Sequence[int], n: int) -> np.ndarray:
    """Reduced density matrix of ``qubits`` (index bit ``j`` = ``qubits[j]``)."""
    m = select_qubits(state, qubits, n)
    return m @ m.conj().T


def not_unitary(op: Op) -> Unsupported:
    """The Unsupported record for an operation :func:`apply_operation` could not apply."""
    reason = f"operation '{op.operation.name}' at instruction {op.index} is not unitary"
    if len(op.qubits) > MAX_DENSE_GATE_QUBITS and getattr(op.operation, "definition", None) is None:
        reason = (
            f"operation '{op.operation.name}' at instruction {op.index} acts on {len(op.qubits)} qubits and has "
            "no gate-level definition, so it is too wide to simulate"
        )
    return Unsupported(op.index, "non_unitary", reason)


def simulate(prepared: Prepared, initial: np.ndarray | None = None) -> np.ndarray | Unsupported:
    """Final statevector of the prepared operations from |0...0> (or ``initial``)."""
    n = prepared.num_qubits
    if initial is None:
        state = np.zeros(2**n, dtype=complex)
        state[0] = 1.0
    else:
        state = np.array(initial, dtype=complex)
    for op in prepared.ops:
        result = apply_operation(state, op.operation, op.qubits, n)
        if result is None:
            return not_unitary(op)
        state = result
    return state * np.exp(1j * prepared.global_phase)


def unitary(prepared: Prepared) -> np.ndarray | Unsupported:
    """Full unitary matrix of the prepared operations (rows = outputs)."""
    n = prepared.num_qubits
    mat_u = np.eye(2**n, dtype=complex)
    for op in prepared.ops:
        result = apply_operation(mat_u, op.operation, op.qubits, n)
        if result is None:
            return not_unitary(op)
        mat_u = result
    return mat_u * np.exp(1j * prepared.global_phase)


def build_circuit(prepared: Prepared) -> QuantumCircuit:
    """A flat, measurement-free QuantumCircuit with the prepared operations."""
    qc = QuantumCircuit(prepared.num_qubits, global_phase=prepared.global_phase)
    for op in prepared.ops:
        qc.append(op.operation, list(op.qubits))
    return qc


def layout_maps(circuit: QuantumCircuit, n: int) -> tuple[list[int], list[int], int] | None:
    """Read a transpiler layout: ``(virt_of_phys, holder, logical)`` or None without a layout.

    * ``virt_of_phys[p]``: the virtual qubit placed on physical qubit ``p`` at the start. Relabelling
      physical qubit ``p`` as wire ``virt_of_phys[p]`` makes wire ``v`` start as virtual qubit ``v``.
    * ``holder[w]``: the virtual qubit whose state is on wire ``w`` at the end (routing permutation).
    * ``logical``: number of non-ancilla virtual qubits (they are virtual qubits ``0..logical-1``).

    Raises :class:`CircuitInputError` when the layout does not cover the circuit's qubits.
    """
    layout = getattr(circuit, "layout", None)
    if layout is None:
        return None
    try:
        init = list(layout.initial_index_layout(filter_ancillas=False))
        fin = list(layout.final_index_layout(filter_ancillas=False))
    except Exception as exc:  # noqa: BLE001
        raise CircuitInputError(f"could not read the circuit's transpiler layout: {exc}") from exc
    if sorted(init) != list(range(n)) or sorted(fin) != list(range(n)):
        raise CircuitInputError(
            "the circuit's transpiler layout does not cover all of its qubits",
            hint="Pass the circuit exactly as returned by qiskit.transpile, or remove its layout.",
        )
    virt_of_phys = [0] * n
    for v, p in enumerate(init):
        virt_of_phys[p] = v
    try:
        logical = len(layout.initial_index_layout(filter_ancillas=True))
    except Exception:  # noqa: BLE001 - older layouts without ancilla information
        logical = n
    # Virtual qubit v starts on wire v and ends on wire virt_of_phys[fin[v]].
    holder = [0] * n
    for v in range(n):
        holder[virt_of_phys[fin[v]]] = v
    return virt_of_phys, holder, logical


def to_virtual_order(circuit: QuantumCircuit, prepared: Prepared) -> Prepared:
    """Undo a transpiler layout so the operations act on the original (virtual) qubits.

    For a circuit with a ``TranspileLayout`` the result implements the same matrix
    as ``Operator.from_circuit(circuit)``: physical qubit ``p`` is relabelled to
    the virtual qubit placed on it, and the routing permutation is undone with
    explicit SWAPs at the end. Ancillas become the highest-numbered qubits.
    Circuits without a layout are returned unchanged.
    """
    maps = layout_maps(circuit, prepared.num_qubits)
    if maps is None:
        return prepared
    n = prepared.num_qubits
    virt_of_phys, _holder, logical = maps
    ops = [Op(op.index, op.operation, tuple(virt_of_phys[q] for q in op.qubits)) for op in prepared.ops]
    holder = list(_holder)  # holder[w] = virtual qubit whose state is on wire w at the end
    # A final measurement of physical qubit p reads the virtual qubit that ends there.
    measurements = [(holder[virt_of_phys[p]], clbit) for p, clbit in prepared.measurements]
    where = {v: w for w, v in enumerate(holder)}
    for v in range(n):
        w = where[v]
        if w != v:
            ops.append(Op(-1, SwapGate(), (v, w)))
            other = holder[v]
            holder[v], holder[w] = v, other
            where[v], where[other] = v, w
    return Prepared(
        num_qubits=n,
        ops=ops,
        global_phase=prepared.global_phase,
        stripped_measurements=prepared.stripped_measurements,
        unsupported=prepared.unsupported,
        reset_qubits={virt_of_phys[q] for q in prepared.reset_qubits},
        measurements=measurements,
        logical_qubits=logical,
    )


def touched_qubits(prepared: Prepared) -> set[int]:
    """Qubits some operation acts on."""
    return {q for op in prepared.ops for q in op.qubits}


def restrict_qubits(prepared: Prepared, keep: Sequence[int]) -> Prepared:
    """Drop every qubit not in ``keep`` (they must be idle); qubit ``keep[i]`` becomes qubit ``i``.

    Measurements of dropped qubits are dropped too.
    """
    new = {q: i for i, q in enumerate(keep)}
    return Prepared(
        num_qubits=len(keep),
        ops=[Op(op.index, op.operation, tuple(new[q] for q in op.qubits)) for op in prepared.ops],
        global_phase=prepared.global_phase,
        stripped_measurements=prepared.stripped_measurements,
        unsupported=prepared.unsupported,
        reset_qubits={new[q] for q in prepared.reset_qubits if q in new},
        measurements=[(new[q], c) for q, c in prepared.measurements if q in new],
        logical_qubits=prepared.logical_qubits,
    )


def fmt(value: float) -> str:
    """Number for messages: rounded to 10 decimals first so float noise prints as 0."""
    return f"{round(float(value), 10) + 0.0:.6g}"


def bitstring(index: int, n: int) -> str:
    """Basis-state label in Qiskit order (qubit 0 rightmost)."""
    return format(int(index), f"0{n}b")


def top_amplitudes(state: np.ndarray, n: int, k: int, floor: float = 1e-12) -> list[dict[str, Any]]:
    """The ``k`` most probable basis states: probability descending, index ascending."""
    probs = np.abs(state) ** 2
    order = top_indices(probs, k)
    return [
        {"basis": bitstring(i, n), "amplitude": complex(state[i]), "prob": float(probs[i])}
        for i in order
        if probs[i] > floor
    ]


def top_indices(scores: np.ndarray, k: int) -> list[int]:
    """Indices of the ``k`` largest scores; ties (to 12 decimals) broken by lower index."""
    rounded = np.round(np.asarray(scores, dtype=float), 12)
    k = min(k, rounded.size)
    if k <= 0:
        return []
    if rounded.size > 4 * k:
        threshold = np.partition(rounded, rounded.size - k)[rounded.size - k]
        candidates = np.flatnonzero(rounded >= threshold)
    else:
        candidates = np.arange(rounded.size)
    order = candidates[np.lexsort((candidates, -rounded[candidates]))]
    return [int(i) for i in order[:k]]
