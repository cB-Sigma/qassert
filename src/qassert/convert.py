"""Convert Cirq and PennyLane circuits into ``qiskit.QuantumCircuit``.

qassert checks Qiskit circuits. This module turns a ``cirq.Circuit`` or a
PennyLane tape / QNode / quantum function into an equivalent
``QuantumCircuit``, and :func:`to_qiskit` is called on every circuit argument
of the core checks (``assert_state``, ``equiv``, ``trace``, ``cost``, a circuit
``target``), of :func:`qassert.run_check` and of :mod:`qassert.io`, so a
Cirq or PennyLane object can be passed wherever a circuit is accepted.

A converter that silently changes a circuit makes qassert give a wrong
verdict, so the rules are strict:

* **Exact, global phase included.** Every gate becomes Qiskit gates whose
  product is the source gate's matrix *exactly*, global phase included (Cirq's
  ``X**t`` is ``exp(i pi t/2) RX(pi t)``, PennyLane's ``GlobalPhase(phi)`` is
  ``exp(-i phi)``, ...). Every converted operation on at most
  :data:`VERIFY_MAX_QUBITS` qubits is checked against the source library's own
  matrix (``cirq.unitary`` / ``qml.matrix``) to 1e-10, phase included; a
  mismatch is an error (QA901), never a guess.
* **Angles.** Cirq gives most angles as exponents ``t`` (in units of pi):
  the Qiskit angle is ``math.pi * t``. For an exponent that is a dyadic
  rational ``m/2^k`` (``0.25``, ``-0.5``, ``0.375``: these floats are exact)
  that product is the float nearest ``pi m / 2^k`` within one ulp, which the
  ``exact`` engine reads as ``pi m / 2^k`` (its angle rule allows 8 ulps), so
  converted Clifford+T circuits are proven. Exponents that are whole or half
  turns become named gates (``Z**0.5`` -> ``s``, ``Z**0.25`` -> ``t``,
  ``X**0.5`` -> ``sx``, ``CNOT`` -> ``cx``, ...). ``cirq.Rx/Ry/Rz(rads)`` and
  PennyLane angles (radians) are used unchanged.
* **Qubit order.** Qiskit qubit ``i`` is the ``i``-th qubit of the order:
  Cirq's sorted qubits (``LineQubit``, ``GridQubit``, ``NamedQubit`` order,
  ``cirq.QubitOrder.DEFAULT``) or ``qubit_order=``; PennyLane's ``wires=``,
  else the device's wires (QNode), else the tape's wires, sorted when they are
  all integers. qassert stays little-endian (state-vector index bit ``i`` is
  qubit ``i``), while Cirq and PennyLane state vectors are big-endian (the
  first qubit is the most significant bit). ``big_endian=True`` maps the order
  reversed, so that the Qiskit statevector equals
  ``cirq.final_state_vector(circuit, qubit_order=order)`` / ``qml.state()``
  amplitude for amplitude.
* **Unsupported operations** (noise channels, symbolic parameters,
  post-selection, qudits, ...) raise :class:`ConversionError` (QA901), or for
  bad arguments and a missing library QA904. Nothing is dropped silently
  except operations that are the identity (``cirq.I``, ``qml.Identity``,
  ``WaitGate``, ``Snapshot``) and the non-circuit parts of a PennyLane tape
  (``expval``, ``state``, ...).

The converted circuit's ``metadata["qassert_conversion"]`` records the
source library, the qubit order and the classical registers.
"""

from __future__ import annotations

import cmath
import math
import re
import sys
from typing import Any, Callable, Sequence

from qassert.io import QAssertInputError

#: Operations on at most this many qubits are checked against the source library's matrix.
#: Operations without a direct mapping (converted through their decomposition or matrix) must be
#: this small, or the conversion is refused: their result could not be checked.
VERIFY_MAX_QUBITS = 10
#: Largest number of classical bits a classical condition may depend on (it is tabulated).
MAX_CONDITION_BITS = 10
_VERIFY_ATOL = 1e-10
_MAX_DEPTH = 32


class ConversionError(QAssertInputError):
    """A circuit could not be converted to Qiskit. ``code`` is the qassert finding code."""

    def __init__(self, message: str, hint: str | None = None, code: str = "QA901"):
        super().__init__(message, hint)
        self.code = code


def error_result(tool: str, exc: QAssertInputError):
    """The ``verdict="error"`` CheckResult for a failed conversion (``exc.code``, default QA904)."""
    from qassert.result import CheckResult, Finding

    code = getattr(exc, "code", "QA904")
    return CheckResult(tool=tool, verdict="error", confidence="none", summary=exc.message,
                       findings=[Finding(code, exc.message, hint=exc.hint)])


# ------------------------------------------------------------------ dispatch

def _library_kind(obj: Any) -> str | None:
    """"cirq" / "pennylane" for an object of those libraries (no import of either), else None."""
    module = type(obj).__module__ or ""
    if module == "cirq" or module.startswith("cirq."):
        return "cirq"
    if module == "pennylane" or module.startswith("pennylane."):
        return "pennylane"
    return None


def is_foreign(obj: Any) -> bool:
    """True if ``obj`` is a Cirq or PennyLane object that :func:`to_qiskit` would convert."""
    kind = _library_kind(obj)
    if kind == "cirq":
        cirq = sys.modules.get("cirq")
        return cirq is not None and isinstance(obj, cirq.AbstractCircuit)
    if kind == "pennylane":
        return _pennylane_kind(obj) is not None
    return False


def to_qiskit(obj: Any) -> Any:
    """``obj`` converted to a QuantumCircuit if it is a Cirq circuit or a PennyLane tape / QNode.

    Anything else (a QuantumCircuit, QASM text, a target array, ...) is returned unchanged.
    Default options are used; call :func:`from_cirq` / :func:`from_pennylane` to choose the
    qubit order. Raises :class:`ConversionError` if the circuit cannot be converted exactly.
    """
    kind = _library_kind(obj)
    if kind is None or not is_foreign(obj):
        return obj
    if kind == "cirq":
        return from_cirq(obj)
    return from_pennylane(obj)


def call_recording(fn: Callable[[], Any]) -> tuple[Any, Any]:
    """Call ``fn()``; ``(result, tape or None)``.

    When PennyLane is loaded the call is recorded: if ``fn`` is a PennyLane quantum function
    (it queues operations and returns no circuit), the tape of what it queued is returned too.
    Used by :mod:`qassert.io` for ``build()`` / ``circuit()`` functions in ``.py`` files.
    """
    qml = sys.modules.get("pennylane")
    if qml is None:
        return fn(), None
    with qml.queuing.AnnotatedQueue() as queue:
        result = fn()
    if not queue.queue:
        return result, None
    return result, qml.tape.QuantumScript.from_queue(queue)


def convert_args(tool: str, *values: Any):
    """``(converted values, None)``, or ``(values, error CheckResult)`` if a conversion failed."""
    try:
        return tuple(to_qiskit(v) for v in values), None
    except QAssertInputError as exc:
        return values, error_result(tool, exc)


# ------------------------------------------------------------------ shared builder

def _qiskit():
    from qiskit import QuantumCircuit

    return QuantumCircuit


class _Sub:
    """A converted operation: gates on local qubits ``0..k-1`` plus a global phase."""

    __slots__ = ("k", "ops", "phase")

    def __init__(self, k: int):
        self.k = k
        self.ops: list[tuple[Any, tuple[int, ...]]] = []
        self.phase = 0.0

    def add(self, gate: Any, *qargs: int) -> "_Sub":
        self.ops.append((gate, tuple(qargs)))
        return self

    def extend(self, other: "_Sub", qubits: Sequence[int]) -> None:
        for gate, qargs in other.ops:
            self.ops.append((gate, tuple(qubits[q] for q in qargs)))
        self.phase += other.phase

    def circuit(self):
        qc = _qiskit()(self.k, global_phase=self.phase)
        for gate, qargs in self.ops:
            qc.append(gate, list(qargs))
        return qc

    def inverse(self) -> "_Sub":
        out = _Sub(self.k)
        for gate, qargs in reversed(self.ops):
            out.ops.append((gate.inverse(), qargs))
        out.phase = -self.phase
        return out

    def matrix_big_endian(self):
        """The matrix in the source libraries' convention: local qubit 0 is the most significant."""
        from qiskit.quantum_info import Operator

        return Operator(self.circuit()).reverse_qargs().data


def _gates():
    from qiskit.circuit import library as lib

    return lib


def _unitary_gate(matrix: Any, label: str | None = None):
    """``UnitaryGate`` for a big-endian matrix (source convention) on local qubits 0..k-1, as a _Sub."""
    import numpy as np
    from qiskit.circuit.library import UnitaryGate

    m = np.asarray(matrix, dtype=complex)
    dim = m.shape[0]
    k = max(dim.bit_length() - 1, 0)
    if m.shape != (dim, dim) or dim != 2 ** k:
        raise ConversionError(f"matrix of shape {m.shape} is not a square matrix on qubits")
    try:
        gate = UnitaryGate(m, label=label)
    except Exception as exc:
        raise ConversionError(f"matrix of {label or 'an operation'} is not unitary: {exc}") from exc
    sub = _Sub(k)
    # UnitaryGate's first qarg is its least significant bit; the source's first qubit is the most.
    sub.add(gate, *reversed(range(k)))
    return sub


def _verify(sub: _Sub, expected: Any, what: str) -> None:
    import numpy as np

    got = sub.matrix_big_endian()
    expected = np.asarray(expected, dtype=complex)
    if expected.ndim == 0 and sub.k == 0:
        expected = expected.reshape(1, 1)  # an operation on no wires: PennyLane may give a bare scalar
    if got.shape != expected.shape or not np.allclose(got, expected, rtol=0, atol=_VERIFY_ATOL):
        raise ConversionError(
            f"internal check failed: the Qiskit form of {what} does not reproduce its matrix "
            "(global phase included); refusing to convert rather than change the circuit",
            hint="This is a bug in qassert's converter; please report it with the operation. "
                 "Meanwhile convert the operation to a matrix gate yourself.")


def _controlled(sub: _Sub, num_controls: int, ctrl_state: int) -> _Sub:
    """``sub`` under ``num_controls`` controls (local qubits 0..n-1; the target is n..n+k-1).

    Controls are distributed over the gates (C(AB) = C(A) C(B)), so standard gates stay
    standard controlled gates; the global phase becomes a phase on the controls.
    ``ctrl_state`` bit ``i`` is the value control ``i`` must have.
    """
    n = num_controls
    out = _Sub(n + sub.k)
    for gate, qargs in sub.ops:
        cg = gate.control(n, ctrl_state=ctrl_state, annotated=False)
        out.add(cg, *range(n), *(n + q for q in qargs))
    if sub.phase:
        lib = _gates()
        last_open = not (ctrl_state >> (n - 1)) & 1
        if last_open:
            out.add(lib.XGate(), n - 1)
        phase = lib.PhaseGate(sub.phase)
        if n == 1:
            out.add(phase, 0)
        else:
            rest = ctrl_state & ((1 << (n - 1)) - 1)
            out.add(phase.control(n - 1, ctrl_state=rest, annotated=False), *range(n))
        if last_open:
            out.add(lib.XGate(), n - 1)
    return out


class _Builder:
    """Accumulates the converted circuit: qubits, classical registers, instructions."""

    def __init__(self, num_qubits: int, source: str, order_names: list[str]):
        from qiskit import QuantumRegister

        self.qc = _qiskit()(QuantumRegister(num_qubits, "q"))
        self.registers: dict[str, Any] = {}
        self.register_names: dict[str, str] = {}
        self.info: dict[str, Any] = {"source": source, "qubit_order": order_names, "registers": {}}
        self.ignored: list[str] = []
        self.dropped_identities = 0

    def register(self, key: str, size: int):
        from qiskit import ClassicalRegister

        name = re.sub(r"[^A-Za-z0-9_]", "_", key) or "c"
        if not re.match(r"[A-Za-z_]", name):
            name = "c_" + name
        base, i = name, 1
        while name in self.register_names or name == "q":
            i += 1
            name = f"{base}_{i}"
        reg = ClassicalRegister(size, name)
        self.qc.add_register(reg)
        self.registers[key] = reg
        self.register_names[name] = key
        self.info["registers"][name] = key
        return reg

    def emit(self, sub: _Sub, qubits: Sequence[int], condition: Any = None) -> None:
        qc = self.qc
        if condition is None:
            for gate, qargs in sub.ops:
                qc.append(gate, [qubits[q] for q in qargs])
            qc.global_phase += sub.phase
            return
        if condition is False:
            return
        body = _qiskit()(list(qc.qubits), list(qc.clbits))
        for gate, qargs in sub.ops:
            body.append(gate, [qubits[q] for q in qargs])
        if sub.phase:
            # A phase applied only on the branch where the condition holds.
            body.append(_gates().GlobalPhaseGate(sub.phase), [])
        qc.if_test(condition, body, list(qc.qubits), list(qc.clbits))

    def finish(self):
        if self.ignored:
            self.info["ignored"] = self.ignored
        self.qc.metadata = dict(self.qc.metadata or {}, qassert_conversion=self.info)
        return self.qc


def _condition(clbits: list[Any], truthy: Callable[[tuple[int, ...]], bool], what: str):
    """A Qiskit condition true exactly for the assignments of ``clbits`` where ``truthy`` holds.

    Returns None (always true), False (never), a ``(clbit, value)`` pair or a classical
    expression. The condition is tabulated over all assignments, so it is exact.
    """
    from itertools import product

    from qiskit.circuit.classical import expr

    if len(clbits) > MAX_CONDITION_BITS:
        raise ConversionError(f"{what} depends on {len(clbits)} classical bits (at most "
                              f"{MAX_CONDITION_BITS} are supported)")
    rows = list(product((0, 1), repeat=len(clbits)))
    yes = [r for r in rows if truthy(r)]
    if len(yes) == len(rows):
        return None
    if not yes:
        return False
    if len(clbits) == 1:
        return (clbits[0], yes[0][0])
    negate = len(yes) > len(rows) // 2
    chosen = [r for r in rows if not truthy(r)] if negate else yes
    terms = []
    for row in chosen:
        term = None
        for bit, value in zip(clbits, row):
            lit = expr.lift(bit) if value else expr.logic_not(bit)
            term = lit if term is None else expr.logic_and(term, lit)
        terms.append(term)
    out = terms[0]
    for t in terms[1:]:
        out = expr.logic_or(out, t)
    return expr.logic_not(out) if negate else out


def _guarded(what: str, convert: Callable[..., Any], *args: Any, **kwargs: Any):
    """Run a converter; an unexpected exception becomes a ConversionError (refused, not guessed)."""
    try:
        return convert(*args, **kwargs)
    except QAssertInputError:
        raise
    except Exception as exc:
        raise ConversionError(f"could not convert the {what}: {type(exc).__name__}: {exc}") from exc


def _require(module: str, extra: str, what: str):
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ConversionError(
            f"converting {what} needs the package {module!r}, which is not installed", code="QA904",
            hint=f"Install it with `pip install \"qassert[{extra}]\"`.") from exc


def _real(value: Any, what: str) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError) as exc:
        raise ConversionError(f"{what} has a non-numeric parameter {value!r}",
                              hint="Bind every parameter to a number before checking.") from exc
    if not math.isfinite(f):
        raise ConversionError(f"{what} has a non-finite parameter {value!r}")
    return f


# ================================================================== Cirq

def from_cirq(circuit: Any, *, qubit_order: Any = None, big_endian: bool = False):
    """Convert a ``cirq.Circuit`` to a ``qiskit.QuantumCircuit`` (exactly, global phase included).

    ``qubit_order``: None (``cirq.QubitOrder.DEFAULT``: the circuit's qubits sorted), a
    ``cirq.QubitOrder``, or a sequence of qubits (it may list idle qubits too, which become idle
    Qiskit qubits). Qiskit qubit ``i`` is the ``i``-th qubit of the order; with
    ``big_endian=True`` it is the ``i``-th from the end, so that the Qiskit statevector equals
    ``cirq.final_state_vector(circuit, qubit_order=order)``.

    Measurement keys become classical registers (in order of first measurement; bit ``j`` of a
    key's register is the key's ``j``-th qubit, so the register's integer value is the reverse of
    Cirq's big-endian value). Classically controlled operations become ``if_test`` blocks.
    Raises :class:`ConversionError` for anything that cannot be converted exactly.
    """
    return _guarded("Cirq circuit", _from_cirq, circuit, qubit_order=qubit_order, big_endian=big_endian)


def _from_cirq(circuit: Any, *, qubit_order: Any, big_endian: bool):
    cirq = _require("cirq", "cirq", "a Cirq circuit")
    if not isinstance(circuit, cirq.AbstractCircuit):
        raise ConversionError(f"from_cirq needs a cirq.Circuit, got {type(circuit).__name__}", code="QA904")
    if cirq.is_parameterized(circuit):
        names = sorted(str(s) for s in cirq.parameter_names(circuit))
        raise ConversionError(
            f"the Cirq circuit has unresolved parameters: {', '.join(names)}",
            hint="Resolve them first: cirq.resolve_parameters(circuit, {'theta': 0.5, ...}).")
    try:
        circuit = cirq.unroll_circuit_op(circuit, deep=True, tags_to_check=None)
    except Exception as exc:
        raise ConversionError(f"could not flatten the Cirq sub-circuits: {exc}") from exc
    used = circuit.all_qubits()
    if qubit_order is None:
        order = list(cirq.QubitOrder.DEFAULT.order_for(used))
    elif isinstance(qubit_order, cirq.QubitOrder):
        order = list(qubit_order.order_for(used))
    else:
        try:
            order = list(qubit_order)
        except TypeError as exc:
            raise ConversionError("qubit_order must be a cirq.QubitOrder or a sequence of qubits",
                                  code="QA904") from exc
        if len(set(order)) != len(order):
            raise ConversionError("qubit_order lists a qubit more than once", code="QA904")
        missing = [q for q in used if q not in set(order)]
        if missing:
            raise ConversionError(f"qubit_order does not list the qubits {sorted(map(str, missing))}",
                                  code="QA904")
    for q in order:
        if getattr(q, "dimension", 2) != 2:
            raise ConversionError(f"{q} is a qudit of dimension {q.dimension}; only qubits are supported")
    n = len(order)
    index = {q: (n - 1 - i if big_endian else i) for i, q in enumerate(order)}
    names = [None] * n
    for q, i in index.items():
        names[i] = str(q)
    conv = _CirqConverter(cirq, _Builder(n, "cirq", names), index)
    for op in circuit.all_operations():
        conv.operation(op)
    conv.b.info["big_endian"] = bool(big_endian)
    return conv.b.finish()


class _CirqConverter:
    def __init__(self, cirq: Any, builder: _Builder, index: dict[Any, int]):
        self.cirq = cirq
        self.b = builder
        self.index = index
        self.measured: dict[str, list[Any]] = {}
        self._cache: dict[Any, _Sub] = {}

    # ---- operations (measurement, reset, classical control) on the whole circuit
    def operation(self, op: Any) -> None:
        cirq = self.cirq
        op = op.untagged
        condition = None
        if isinstance(op, cirq.ClassicallyControlledOperation):
            condition = self._condition(op)
            op = op.without_classical_controls().untagged
            if isinstance(op, cirq.ClassicallyControlledOperation):  # pragma: no cover - defensive
                raise ConversionError(f"nested classical control in {op!r}")
        qubits = [self.index[q] for q in op.qubits]
        gate = op.gate
        if isinstance(gate, cirq.MeasurementGate):
            if condition is not None:
                raise ConversionError(f"classically controlled measurement {op!r} is not supported")
            self._measure(gate, qubits)
            return
        if isinstance(gate, cirq.ResetChannel):
            if condition is not None:
                raise ConversionError(f"classically controlled reset {op!r} is not supported")
            self.b.qc.reset(qubits[0])
            return
        if gate is not None and isinstance(gate, (cirq.IdentityGate, cirq.WaitGate)):
            return
        if gate is None and isinstance(op, cirq.WaitGate):  # pragma: no cover
            return
        sub = self.convert(op, 0)
        self.b.emit(sub, qubits, condition)

    def _measure(self, gate: Any, qubits: list[int]) -> None:
        lib = _gates()
        if gate.confusion_map:
            raise ConversionError(f"measurement {gate.key!r} has a confusion map (classical noise), "
                                  "which is not supported")
        key = str(gate.mkey)
        if key in self.b.registers:
            raise ConversionError(
                f"measurement key {key!r} is measured more than once",
                hint="Give each measurement its own key: Qiskit classical bits keep only the last value, "
                     "Cirq keeps every record.")
        reg = self.b.register(key, len(qubits))
        self.measured[key] = list(reg)
        invert = gate.full_invert_mask()
        qc = self.b.qc
        for j, q in enumerate(qubits):
            if invert[j]:
                # Flip the recorded bit, not the post-measurement state: X, measure, X.
                qc.append(lib.XGate(), [q])
                qc.measure(q, reg[j])
                qc.append(lib.XGate(), [q])
            else:
                qc.measure(q, reg[j])

    def _condition(self, op: Any):
        cirq = self.cirq
        conditions = list(op.classical_controls)
        keys: list[str] = []
        for c in conditions:
            if isinstance(c, cirq.KeyCondition):
                if c.index != -1:
                    raise ConversionError(f"condition {c} refers to an earlier record of a key")
            elif not isinstance(c, cirq.SympyCondition):
                raise ConversionError(f"classical condition {c!r} is not supported")
            for k in c.keys:
                if str(k) not in self.measured:
                    raise ConversionError(f"condition {c} uses key {str(k)!r}, which is not measured before it")
                if str(k) not in keys:
                    keys.append(str(k))
        bits = [bit for k in keys for bit in self.measured[k]]
        spans: dict[str, tuple[int, int]] = {}
        pos = 0
        for k in keys:
            spans[k] = (pos, len(self.measured[k]))
            pos += len(self.measured[k])

        def value(row: tuple[int, ...], key: str) -> int:
            start, size = spans[key]
            out = 0
            for b in row[start:start + size]:  # Cirq's value: the key's first qubit is the MSB
                out = (out << 1) | b
            return out

        def holds(row: tuple[int, ...]) -> bool:
            for c in conditions:
                if isinstance(c, cirq.KeyCondition):
                    if value(row, str(c.key)) == 0:
                        return False
                else:
                    import sympy

                    subs = {sympy.Symbol(k): value(row, k) for k in (str(x) for x in c.keys)}
                    res = c.expr.subs(subs)
                    if res not in (sympy.true, sympy.false, True, False):
                        raise ConversionError(f"condition {c} does not evaluate to true or false")
                    if not bool(res):
                        return False
            return True

        return _condition(bits, holds, f"the condition of {op!r}")

    # ---- unitary operations, on local qubits
    def convert(self, op: Any, depth: int) -> _Sub:
        cirq = self.cirq
        gate = op.gate
        k = len(op.qubits)
        what = repr(op)
        if depth > _MAX_DEPTH:
            raise ConversionError(f"{what} decomposes more than {_MAX_DEPTH} levels deep")
        key = self._cache_key(gate, k)
        if key is not None and key in self._cache:
            return self._cache[key]
        sub = self._direct(op)
        if sub is not None:
            if k <= VERIFY_MAX_QUBITS and cirq.has_unitary(op):
                _verify(sub, cirq.unitary(op), what)
        else:
            sub = self._fallback(op, depth)
        if key is not None:
            self._cache[key] = sub
        return sub

    def _cache_key(self, gate: Any, k: int) -> Any:
        """A key that identifies ``gate`` exactly (its type and exact float parameters), or None."""
        cirq = self.cirq
        if gate is None:
            return None
        try:
            if isinstance(gate, (cirq.Rx, cirq.Ry, cirq.Rz)):
                values: tuple = (float(gate._rads),)
            elif isinstance(gate, cirq.PhasedXPowGate):
                values = (float(gate.phase_exponent), float(gate.exponent), float(gate.global_shift))
            elif isinstance(gate, cirq.PhasedXZGate):
                values = (float(gate.x_exponent), float(gate.z_exponent), float(gate.axis_phase_exponent))
            elif isinstance(gate, cirq.FSimGate):
                values = (float(gate.theta), float(gate.phi))
            elif isinstance(gate, (cirq.XPowGate, cirq.YPowGate, cirq.ZPowGate, cirq.HPowGate, cirq.CZPowGate,
                                   cirq.CXPowGate, cirq.SwapPowGate, cirq.ISwapPowGate, cirq.CCZPowGate,
                                   cirq.CCXPowGate)):
                values = (float(gate.exponent), float(gate.global_shift))
            else:
                return None
        except (TypeError, ValueError):
            return None
        return (type(gate), values, k)

    def _fallback(self, op: Any, depth: int) -> _Sub:
        cirq = self.cirq
        k = len(op.qubits)
        what = repr(op)
        if isinstance(op, cirq.ControlledOperation):
            return self._controlled_op(op, depth)
        if not cirq.has_unitary(op):
            raise ConversionError(
                f"{what} is not a unitary operation qassert can convert (noise channels, Pauli-basis "
                "measurements and other non-unitary operations are not supported)")
        if k > VERIFY_MAX_QUBITS:
            raise ConversionError(
                f"{what} acts on {k} qubits and has no direct Qiskit equivalent; its conversion could "
                f"not be checked (limit {VERIFY_MAX_QUBITS} qubits)",
                hint="Decompose it with cirq.decompose(...) into standard gates first.")
        expected = cirq.unitary(op)
        local = cirq.LineQubit.range(k)
        decomposed = cirq.decompose_once(op.with_qubits(*local), default=None)
        if decomposed is not None:
            try:
                sub = _Sub(k)
                for child in decomposed:
                    child = child.untagged
                    if isinstance(child, cirq.ClassicallyControlledOperation) or cirq.is_measurement(child):
                        raise ConversionError("non-unitary decomposition")
                    if isinstance(child.gate, (cirq.IdentityGate, cirq.WaitGate)):
                        continue
                    if any(q not in local for q in child.qubits):  # e.g. an ancilla qubit
                        raise ConversionError("decomposition uses other qubits")
                    sub.extend(self.convert(child, depth + 1), [q.x for q in child.qubits])
                _verify(sub, expected, what)
                return sub
            except ConversionError:
                pass
        return _unitary_gate(expected, label=str(op.gate) if op.gate is not None else None)

    def _controlled_op(self, op: Any, depth: int) -> _Sub:
        cirq = self.cirq
        controls = op.controls
        values = op.control_values
        if any(getattr(q, "dimension", 2) != 2 for q in controls):
            raise ConversionError(f"{op!r} has a qudit control")
        state = self._ctrl_state(values, len(controls), repr(op))
        base = op.sub_operation
        n = len(controls)
        local = cirq.LineQubit.range(len(base.qubits))
        inner = self.convert(base.with_qubits(*local), depth + 1)
        sub = _controlled(inner, n, state)
        if len(op.qubits) <= VERIFY_MAX_QUBITS:
            _verify(sub, cirq.unitary(op), repr(op))
        return sub

    def _ctrl_state(self, values: Any, n: int, what: str) -> int:
        cirq = self.cirq
        if isinstance(values, cirq.SumOfProducts):
            products = list(values)
            if len(products) != 1:
                raise ConversionError(f"{what} has a sum-of-products control condition, which is not supported")
            per = [(v,) for v in products[0]]
        else:
            per = list(values)
        if len(per) != n:
            raise ConversionError(f"{what}: control values do not match the controls")
        state = 0
        for i, vs in enumerate(per):
            vs = tuple(vs) if isinstance(vs, (tuple, list, frozenset, set)) else (vs,)
            if len(vs) != 1 or vs[0] not in (0, 1):
                raise ConversionError(f"{what}: control {i} is enabled by values {vs}; only a single 0 or 1 "
                                      "is supported")
            state |= int(vs[0]) << i
        return state

    def _direct(self, op: Any) -> _Sub | None:
        """The exact mapping of a gate qassert knows (None: use the fallback)."""
        cirq = self.cirq
        lib = _gates()
        gate = op.gate
        if gate is None:
            return None
        name = repr(op)

        def exponent() -> tuple[float, float]:
            return (_real(gate.exponent, name), _real(getattr(gate, "global_shift", 0.0), name))

        if isinstance(gate, cirq.GlobalPhaseGate):
            sub = _Sub(0)
            coefficient = complex(gate.coefficient)
            sub.phase = _phase_of(coefficient, name)
            return sub
        if isinstance(gate, cirq.MatrixGate):
            return _unitary_gate(cirq.unitary(gate), label=None)
        if isinstance(gate, (cirq.Rx, cirq.Ry, cirq.Rz)):
            rads = _real(gate._rads, name)
            cls = {cirq.Rx: lib.RXGate, cirq.Ry: lib.RYGate, cirq.Rz: lib.RZGate}[type(gate)]
            return _Sub(1).add(cls(rads), 0)
        if isinstance(gate, cirq.ControlledGate):
            return None  # handled through ControlledOperation in the fallback
        if isinstance(gate, cirq.PhasedXPowGate):
            p = _real(gate.phase_exponent, name)
            t, s = exponent()
            sub = _Sub(1)
            sub.extend(_zpow(-p, 0.0), [0])
            sub.extend(_xpow(t, s), [0])
            sub.extend(_zpow(p, 0.0), [0])
            return sub
        if isinstance(gate, cirq.PhasedXZGate):
            x = _real(gate.x_exponent, name)
            z = _real(gate.z_exponent, name)
            a = _real(gate.axis_phase_exponent, name)
            sub = _Sub(1)
            sub.extend(_zpow(-a, 0.0), [0])
            sub.extend(_xpow(x, 0.0), [0])
            sub.extend(_zpow(a, 0.0), [0])
            sub.extend(_zpow(z, 0.0), [0])
            return sub
        if isinstance(gate, cirq.FSimGate):
            theta = _real(gate.theta, name)
            phi = _real(gate.phi, name)
            sub = _Sub(2)
            if theta:
                sub.add(lib.XXPlusYYGate(2 * theta), 0, 1)
            if phi:
                sub.add(lib.CPhaseGate(-phi), 0, 1)
            return sub
        builders = {
            cirq.XPowGate: _xpow, cirq.YPowGate: _ypow, cirq.ZPowGate: _zpow, cirq.HPowGate: _hpow,
            cirq.CZPowGate: _czpow, cirq.CXPowGate: _cxpow, cirq.SwapPowGate: _swappow,
            cirq.ISwapPowGate: _iswappow, cirq.CCZPowGate: _cczpow, cirq.CCXPowGate: _ccxpow,
        }
        for cls, build in builders.items():
            if isinstance(gate, cls):
                t, s = exponent()
                return build(t, s)
        if isinstance(gate, cirq.CSwapGate):
            return _Sub(3).add(lib.CSwapGate(), 0, 1, 2)
        return None


def _phase_of(coefficient: complex, what: str) -> float:
    if not math.isclose(abs(coefficient), 1.0, rel_tol=0, abs_tol=1e-12):
        raise ConversionError(f"{what}: global phase coefficient {coefficient} does not have modulus 1")
    exact = {1: 0.0, -1: math.pi, 1j: math.pi / 2, -1j: -math.pi / 2}
    return exact.get(coefficient, cmath.phase(coefficient))


def _reduce(t: float, period: float) -> float:
    """``t`` modulo ``period`` in ``(-period/2, period/2]`` (exact in floating point)."""
    r = math.fmod(t, period)
    if r <= -period / 2:
        r += period
    elif r > period / 2:
        r -= period
    return r


def _pi(t: float) -> float:
    """pi * t; for a dyadic exponent m/2^k this is the float nearest pi m / 2^k within one ulp."""
    return math.pi * t


def _shift_phase(t: float, s: float) -> float:
    return _pi(t * s) if s else 0.0


# Each builder returns the exact Qiskit form of a Cirq EigenGate with exponent t and global shift s:
# the gate is exp(i pi t s) * G**t, where G**t (s = 0) depends on t modulo the gate's period.

def _zpow(t: float, s: float) -> _Sub:
    lib = _gates()
    sub = _Sub(1)
    sub.phase = _shift_phase(t, s)
    r = _reduce(t, 2.0)
    named = {1.0: lib.ZGate, 0.5: lib.SGate, -0.5: lib.SdgGate, 0.25: lib.TGate, -0.25: lib.TdgGate}
    if r == 0:
        return sub
    if r in named:
        return sub.add(named[r](), 0)
    return sub.add(lib.PhaseGate(_pi(r)), 0)


def _xpow(t: float, s: float) -> _Sub:
    lib = _gates()
    sub = _Sub(1)
    sub.phase = _shift_phase(t, s)
    r = _reduce(t, 2.0)
    named = {1.0: lib.XGate, 0.5: lib.SXGate, -0.5: lib.SXdgGate}
    if r == 0:
        return sub
    if r in named:
        return sub.add(named[r](), 0)
    sub.phase += _pi(r / 2)  # X**r = exp(i pi r/2) RX(pi r)
    return sub.add(lib.RXGate(_pi(r)), 0)


def _ypow(t: float, s: float) -> _Sub:
    lib = _gates()
    sub = _Sub(1)
    sub.phase = _shift_phase(t, s)
    r = _reduce(t, 2.0)
    if r == 0:
        return sub
    if r == 1.0:
        return sub.add(lib.YGate(), 0)
    sub.phase += _pi(r / 2)  # Y**r = exp(i pi r/2) RY(pi r)
    return sub.add(lib.RYGate(_pi(r)), 0)


def _hpow(t: float, s: float) -> _Sub:
    lib = _gates()
    sub = _Sub(1)
    sub.phase = _shift_phase(t, s)
    r = _reduce(t, 2.0)
    if r == 0:
        return sub
    if r == 1.0:
        return sub.add(lib.HGate(), 0)
    # H = RY(pi/4) Z RY(-pi/4), so H**r = RY(pi/4) P(pi r) RY(-pi/4).
    sub.add(lib.RYGate(-math.pi / 4), 0)
    sub.extend(_zpow(r, 0.0), [0])
    sub.add(lib.RYGate(math.pi / 4), 0)
    return sub


def _czpow(t: float, s: float) -> _Sub:
    lib = _gates()
    sub = _Sub(2)
    sub.phase = _shift_phase(t, s)
    r = _reduce(t, 2.0)
    if r == 0:
        return sub
    if r == 1.0:
        return sub.add(lib.CZGate(), 0, 1)
    if r in (0.5, -0.5):
        return sub.add((lib.SGate() if r > 0 else lib.SdgGate()).control(1, annotated=False), 0, 1)
    return sub.add(lib.CPhaseGate(_pi(r)), 0, 1)


def _cxpow(t: float, s: float) -> _Sub:
    lib = _gates()
    sub = _Sub(2)
    sub.phase = _shift_phase(t, s)
    r = _reduce(t, 2.0)
    if r == 0:
        return sub
    if r == 1.0:
        return sub.add(lib.CXGate(), 0, 1)
    sub.extend(_controlled(_xpow(r, 0.0), 1, 1), [0, 1])
    return sub


def _cczpow(t: float, s: float) -> _Sub:
    lib = _gates()
    sub = _Sub(3)
    sub.phase = _shift_phase(t, s)
    r = _reduce(t, 2.0)
    if r == 0:
        return sub
    if r == 1.0:
        return sub.add(lib.CCZGate(), 0, 1, 2)
    return sub.add(lib.PhaseGate(_pi(r)).control(2, annotated=False), 0, 1, 2)


def _ccxpow(t: float, s: float) -> _Sub:
    lib = _gates()
    sub = _Sub(3)
    sub.phase = _shift_phase(t, s)
    r = _reduce(t, 2.0)
    if r == 0:
        return sub
    if r == 1.0:
        return sub.add(lib.CCXGate(), 0, 1, 2)
    sub.extend(_controlled(_xpow(r, 0.0), 2, 3), [0, 1, 2])
    return sub


def _swappow(t: float, s: float) -> _Sub:
    lib = _gates()
    sub = _Sub(2)
    sub.phase = _shift_phase(t, s)
    r = _reduce(t, 2.0)
    if r == 0:
        return sub
    if r == 1.0:
        return sub.add(lib.SwapGate(), 0, 1)
    # SWAP**r = CX(1,0) . C(X**r)(0,1) . CX(1,0)
    sub.add(lib.CXGate(), 1, 0)
    sub.extend(_cxpow(r, 0.0), [0, 1])
    sub.add(lib.CXGate(), 1, 0)
    return sub


def _iswappow(t: float, s: float) -> _Sub:
    lib = _gates()
    sub = _Sub(2)
    sub.phase = _shift_phase(t, s)
    r = _reduce(t, 4.0)
    if r == 0:
        return sub
    if r == 1.0:
        return sub.add(lib.iSwapGate(), 0, 1)
    # ISWAP**r = exp(i pi r/4 (XX + YY)) = XXPlusYY(-pi r)
    return sub.add(lib.XXPlusYYGate(-_pi(r)), 0, 1)


# ================================================================== PennyLane

def _pennylane_kind(obj: Any) -> str | None:
    qml = sys.modules.get("pennylane")
    if qml is None:
        return None
    if isinstance(obj, qml.tape.QuantumScript):
        return "tape"
    if isinstance(obj, qml.QNode):
        return "qnode"
    return None


def from_pennylane(obj: Any, *, wires: Sequence[Any] | None = None, big_endian: bool = False,
                   args: Sequence[Any] = (), kwargs: dict[str, Any] | None = None,
                   measurements: bool = True):
    """Convert a PennyLane tape, QNode or quantum function to a ``qiskit.QuantumCircuit``.

    ``obj``: a ``QuantumScript`` / ``QuantumTape``, a ``QNode`` or a quantum function (called
    with ``args`` / ``kwargs`` while recording). Qiskit qubit ``i`` is the ``i``-th wire of the
    wire order: ``wires`` if given (it may list idle wires), else the QNode device's wires, else
    the tape's wires, sorted if they are all integers (else in order of first use). With
    ``big_endian=True`` the order is reversed, so the Qiskit statevector equals ``qml.state()``.

    Mid-circuit measurements (``qml.measure``) become measurements into one-bit registers
    ``m0, m1, ...`` (``reset=True`` adds a reset); ``qml.cond`` becomes ``if_test`` blocks. With
    ``measurements=True`` (default) the wires of terminal ``qml.probs`` / ``qml.sample`` /
    ``qml.counts`` without an observable are measured at the end, into register ``meas`` (bit
    ``j`` is the ``j``-th such wire, in order of first appearance); other terminal measurements
    (``state``, ``expval``, ...) do not change the circuit and are listed in the metadata.
    """
    return _guarded("PennyLane circuit", _from_pennylane, obj, wires=wires, big_endian=big_endian, args=args,
                    kwargs=kwargs, measurements=measurements)


def _from_pennylane(obj: Any, *, wires: Sequence[Any] | None, big_endian: bool, args: Sequence[Any],
                    kwargs: dict[str, Any] | None, measurements: bool):
    qml = _require("pennylane", "pennylane", "a PennyLane circuit")
    kwargs = dict(kwargs or {})
    device_wires = None
    if isinstance(obj, qml.tape.QuantumScript):
        if args or kwargs:
            raise ConversionError("args/kwargs are only used with a QNode or a quantum function", code="QA904")
        tape = obj
    elif isinstance(obj, qml.QNode):
        dw = getattr(obj.device, "wires", None)
        device_wires = list(dw) if dw is not None and len(dw) else None
        try:
            tape = qml.workflow.construct_tape(obj, level="top")(*args, **kwargs)
        except Exception as exc:
            raise ConversionError(f"could not record the QNode: {type(exc).__name__}: {exc}", code="QA904",
                                  hint="Pass the QNode's arguments with args=(...) / kwargs={...}.") from exc
    elif callable(obj):
        try:
            tape = qml.tape.make_qscript(obj)(*args, **kwargs)
        except Exception as exc:
            raise ConversionError(f"could not record the quantum function: {type(exc).__name__}: {exc}",
                                  code="QA904", hint="Pass its arguments with args=(...) / kwargs={...}.") from exc
    else:
        raise ConversionError(f"from_pennylane needs a tape, QNode or quantum function, got {type(obj).__name__}",
                              code="QA904")
    if getattr(tape, "batch_size", None) is not None:
        raise ConversionError("the tape is broadcast (batched parameters); convert one parameter set at a time")
    used = list(tape.wires)
    if wires is not None:
        order = list(wires)
        if len(set(order)) != len(order):
            raise ConversionError("wires lists a wire more than once", code="QA904")
        missing = [w for w in used if w not in set(order)]
        if missing:
            raise ConversionError(f"wires does not list the wires {missing}", code="QA904")
    elif device_wires is not None and all(w in set(device_wires) for w in used):
        order = device_wires
    elif all(isinstance(w, int) and not isinstance(w, bool) for w in used):
        order = sorted(used)
    else:
        order = used
    n = len(order)
    index = {w: (n - 1 - i if big_endian else i) for i, w in enumerate(order)}
    names = [None] * n
    for w, i in index.items():
        names[i] = str(w)
    conv = _PennyLaneConverter(qml, _Builder(n, "pennylane", names), index)
    for op in tape.operations:
        conv.operation(op)
    conv.terminal(tape.measurements, measurements)
    conv.b.info["big_endian"] = bool(big_endian)
    return conv.b.finish()


def _pl_float(qml: Any, value: Any, what: str) -> float:
    try:
        arr = qml.math.toarray(qml.math.unwrap(value))
    except Exception:
        arr = value
    if getattr(arr, "ndim", 0):
        raise ConversionError(f"{what} has a non-scalar parameter (broadcasting is not supported)")
    if isinstance(arr, complex) or getattr(getattr(arr, "dtype", None), "kind", "") == "c":
        raise ConversionError(f"{what} has a complex parameter")
    return _real(arr, what)


class _PennyLaneConverter:
    def __init__(self, qml: Any, builder: _Builder, index: dict[Any, int]):
        self.qml = qml
        self.b = builder
        self.index = index
        self.clbit: dict[Any, Any] = {}  # MidMeasureMP id -> Clbit
        self.touched: set[int] = set()

    def operation(self, op: Any) -> None:
        qml = self.qml
        MidMeasureMP = qml.measurements.MidMeasureMP
        condition = None
        if isinstance(op, qml.ops.Conditional):
            condition = self._condition(op.meas_val, repr(op))
            op = op.base
            if isinstance(op, MidMeasureMP):
                raise ConversionError("a conditional mid-circuit measurement is not supported")
        if isinstance(op, MidMeasureMP):
            if op.postselect is not None:
                raise ConversionError(
                    f"mid-circuit measurement on wire {list(op.wires)} post-selects; post-selection is not "
                    "supported (it is not a quantum channel)")
            q = self.index[op.wires[0]]
            reg = self.b.register(f"m{len(self.clbit)}", 1)
            self.b.qc.measure(q, reg[0])
            if op.reset:
                self.b.qc.reset(q)
            self.clbit[self._mid(op)] = reg[0]
            self.touched.add(q)
            return
        name = op.name
        if name in ("Identity", "Snapshot"):
            return
        if name == "Barrier":
            if condition is None:
                self.b.qc.barrier([self.index[w] for w in op.wires] or None)
            return
        if isinstance(op, qml.operation.StatePrepBase):
            self._state_prep(op, condition)
            return
        qubits = [self.index[w] for w in op.wires]
        sub = self.convert(op, 0)
        self.b.emit(sub, qubits, condition)
        self.touched.update(qubits)

    def _state_prep(self, op: Any, condition: Any) -> None:
        """BasisState / StatePrep: preparing a state from |0>, so only on wires nothing touched yet."""
        import numpy as np

        qml = self.qml
        what = repr(op)
        qubits = [self.index[w] for w in op.wires]
        if condition is not None:
            raise ConversionError(f"a conditional state preparation ({op.name}) is not supported")
        if any(q in self.touched for q in qubits):
            raise ConversionError(
                f"{op.name} is only supported on wires that no earlier operation touched (it prepares a "
                "state from |0>, it is not a unitary)")
        self.touched.update(qubits)
        if op.name == "BasisState":
            state = [int(round(_pl_float(qml, v, op.name))) for v in qml.math.toarray(op.data[0]).ravel()]
            if len(state) != len(qubits) or any(v not in (0, 1) for v in state):
                raise ConversionError(f"BasisState {state} is not a bitstring on its wires")
            for q, v in zip(qubits, state):
                if v:
                    self.b.qc.x(q)
            return
        if not isinstance(op, qml.StatePrep):
            raise ConversionError(f"state preparation {op.name} is not supported")
        from qiskit.circuit.library import StatePreparation
        from qiskit.quantum_info import Statevector

        try:
            vec = np.asarray(qml.math.toarray(op.state_vector(wire_order=op.wires)), dtype=complex).ravel()
        except Exception as exc:
            raise ConversionError(f"could not read the state of {what}: {exc}") from exc
        k = len(qubits)
        if vec.shape != (2 ** k,) or not np.all(np.isfinite(vec)) or not math.isclose(
                float(np.vdot(vec, vec).real), 1.0, rel_tol=0, abs_tol=1e-10):
            raise ConversionError(f"{what} does not hold a normalised state on its wires")
        # PennyLane's vector is big-endian over op.wires; StatePreparation's first qarg is bit 0.
        gate = StatePreparation(vec)
        local = _qiskit()(k)
        local.append(gate, list(reversed(range(k))))
        got = Statevector(local).reverse_qargs().data
        if not np.allclose(got, vec, rtol=0, atol=_VERIFY_ATOL):
            raise ConversionError(f"internal check failed: the Qiskit form of {what} does not prepare its state")
        self.b.qc.append(gate, list(reversed(qubits)))

    @staticmethod
    def _mid(mp: Any) -> Any:
        """The identity of a mid-circuit measurement (``meas_uid``; ``id`` before PennyLane 0.42)."""
        hyper = getattr(mp, "hyperparameters", None) or {}
        return hyper.get("meas_uid") or getattr(mp, "id", None) or id(mp)

    def _condition(self, mv: Any, what: str):
        measurements = list(mv.measurements)
        bits = []
        for mp in measurements:
            key = self._mid(mp)
            if key not in self.clbit:
                raise ConversionError(f"{what} is conditioned on a measurement that is not made before it")
            bits.append(self.clbit[key])
        branches = mv.branches

        def holds(row: tuple[int, ...]) -> bool:
            return bool(branches[tuple(row)])

        return _condition(bits, holds, what)

    def terminal(self, mps: Sequence[Any], measure: bool) -> None:
        wires: list[Any] = []
        for mp in mps:
            kind = type(mp).__name__
            sampling = kind in ("ProbabilityMP", "SampleMP", "CountsMP")
            if measure and sampling and getattr(mp, "obs", None) is None and getattr(mp, "mv", None) is None:
                for w in (mp.wires if len(mp.wires) else list(self.index)):
                    if w not in wires:
                        wires.append(w)
            else:
                self.b.ignored.append(repr(mp))
        if wires:
            reg = self.b.register("meas", len(wires))
            for j, w in enumerate(wires):
                self.b.qc.measure(self.index[w], reg[j])

    # ---- unitary operations on local wires 0..k-1 (op.wires order)
    def convert(self, op: Any, depth: int) -> _Sub:
        qml = self.qml
        what = repr(op)
        k = len(op.wires)
        if depth > _MAX_DEPTH:
            raise ConversionError(f"{what} decomposes more than {_MAX_DEPTH} levels deep")
        wire_map: dict[Any, Any] = {w: i for i, w in enumerate(op.wires)}
        for j, w in enumerate(getattr(op, "work_wires", None) or ()):  # auxiliary: keep them apart
            wire_map.setdefault(w, ("qassert-work-wire", j))
        local = qml.map_wires(op, wire_map)
        if getattr(op, "batch_size", None) is not None:
            raise ConversionError(f"{what} is broadcast (batched parameters), which is not supported")
        sub = self._direct(local, what, depth)
        if sub is not None:
            if k <= VERIFY_MAX_QUBITS and op.has_matrix:
                _verify(sub, qml.matrix(local, wire_order=range(k)), what)
            elif not str(getattr(type(op), "__module__", "")).startswith("pennylane"):
                # the direct mappings go by the operation's name; unchecked, only PennyLane's own classes
                raise ConversionError(
                    f"{what} is a user-defined operation called {op.name!r} whose conversion could not be "
                    "checked (it has no matrix, or acts on more than "
                    f"{VERIFY_MAX_QUBITS} wires)",
                    hint="Give the class another name, or decompose the operation first.")
        else:
            sub = self._fallback(local, what, depth)
        return sub

    def _fallback(self, op: Any, what: str, depth: int) -> _Sub:
        qml = self.qml
        k = len(op.wires)
        if k > VERIFY_MAX_QUBITS:
            raise ConversionError(
                f"{what} acts on {k} wires and has no direct Qiskit equivalent; its conversion could not be "
                f"checked (limit {VERIFY_MAX_QUBITS} qubits)",
                hint="Decompose it first (qml.transforms.decompose) into standard gates.")
        if not op.has_matrix and not op.has_decomposition:
            raise ConversionError(f"{what} is not an operation qassert can convert")
        try:
            expected = qml.matrix(op, wire_order=range(k))
        except Exception as exc:
            raise ConversionError(f"{what} has no matrix qassert can check: {exc}") from exc
        if op.has_decomposition:
            try:
                sub = _Sub(k)
                for child in op.decomposition():
                    if isinstance(child, (qml.measurements.MidMeasureMP, qml.ops.Conditional)):
                        raise ConversionError("non-unitary decomposition")
                    if child.name in ("Identity",):
                        continue
                    if not len(child.wires) and child.name != "GlobalPhase":
                        raise ConversionError("unexpected decomposition")
                    sub.extend(self.convert(child, depth + 1), [int(w) for w in child.wires])
                _verify(sub, expected, what)
                return sub
            except ConversionError:
                pass
        return _unitary_gate(expected, label=op.name)

    def _params(self, op: Any, what: str) -> list[float]:
        return [_pl_float(self.qml, p, what) for p in op.data]

    def _direct(self, op: Any, what: str, depth: int) -> _Sub | None:
        qml = self.qml
        lib = _gates()
        name = op.name
        k = len(op.wires)
        fixed = {
            "PauliX": (lib.XGate, 1), "PauliY": (lib.YGate, 1), "PauliZ": (lib.ZGate, 1),
            "Hadamard": (lib.HGate, 1), "S": (lib.SGate, 1), "T": (lib.TGate, 1), "SX": (lib.SXGate, 1),
            "CNOT": (lib.CXGate, 2), "CZ": (lib.CZGate, 2), "CY": (lib.CYGate, 2), "CH": (lib.CHGate, 2),
            "SWAP": (lib.SwapGate, 2), "ISWAP": (lib.iSwapGate, 2), "ECR": (lib.ECRGate, 2),
            "CSWAP": (lib.CSwapGate, 3), "Toffoli": (lib.CCXGate, 3), "CCZ": (lib.CCZGate, 3),
        }
        if name in fixed:
            cls, width = fixed[name]
            if k != width:
                return None
            return _Sub(k).add(cls(), *range(k))
        rotations = {
            "RX": lib.RXGate, "RY": lib.RYGate, "RZ": lib.RZGate, "PhaseShift": lib.PhaseGate,
            "U1": lib.PhaseGate, "CRX": lib.CRXGate, "CRY": lib.CRYGate, "CRZ": lib.CRZGate,
            "ControlledPhaseShift": lib.CPhaseGate, "IsingXX": lib.RXXGate, "IsingYY": lib.RYYGate,
            "IsingZZ": lib.RZZGate,
        }
        if name in rotations:
            (theta,) = self._params(op, what)
            return _Sub(k).add(rotations[name](theta), *range(k))
        if name == "U2":
            phi, delta = self._params(op, what)
            return _Sub(1).add(lib.U2Gate(phi, delta), 0)
        if name == "U3":
            theta, phi, delta = self._params(op, what)
            return _Sub(1).add(lib.UGate(theta, phi, delta), 0)
        if name == "Rot":  # Rot(phi, theta, omega) = RZ(omega) RY(theta) RZ(phi)
            phi, theta, omega = self._params(op, what)
            return _Sub(1).add(lib.RZGate(phi), 0).add(lib.RYGate(theta), 0).add(lib.RZGate(omega), 0)
        if name == "CRot":
            phi, theta, omega = self._params(op, what)
            return (_Sub(2).add(lib.CRZGate(phi), 0, 1).add(lib.CRYGate(theta), 0, 1)
                    .add(lib.CRZGate(omega), 0, 1))
        if name == "IsingXY":  # exp(i phi/4 (XX + YY))
            (phi,) = self._params(op, what)
            return _Sub(2).add(lib.XXPlusYYGate(-phi), 0, 1)
        if name == "SISWAP":
            return _Sub(2).add(lib.XXPlusYYGate(-math.pi / 2), 0, 1)
        if name == "GlobalPhase":  # GlobalPhase(phi) = exp(-i phi) I
            (phi,) = self._params(op, what)
            sub = _Sub(k)
            sub.phase = -phi
            return sub
        if name == "MultiRZ":
            (theta,) = self._params(op, what)
            return _pauli_rotation(theta, "Z" * k)
        if name == "PauliRot":
            (theta,) = self._params(op, what)
            word = op.hyperparameters["pauli_word"]
            return _pauli_rotation(theta, word)
        if name in ("QubitUnitary", "DiagonalQubitUnitary"):
            mat = qml.math.toarray(qml.matrix(op, wire_order=range(k)))
            return _unitary_gate(mat, label=name)
        if name == "MultiControlledX" or isinstance(op, qml.ops.op_math.Controlled):
            return self._controlled(op, what, depth)
        if isinstance(op, qml.ops.op_math.Adjoint):
            return self.convert(op.base, depth + 1).inverse()
        if isinstance(op, qml.ops.op_math.Pow):
            z = op.z
            if isinstance(z, int) and not isinstance(z, bool) and 0 <= z <= 64:
                inner = self.convert(op.base, depth + 1)
                sub = _Sub(k)
                for _ in range(z):
                    sub.extend(inner, list(range(k)))
                return sub
            return None
        return None

    def _controlled(self, op: Any, what: str, depth: int) -> _Sub:
        controls = list(op.control_wires)
        values = list(op.control_values)
        n = len(controls)
        state = 0
        for i, v in enumerate(values):
            if v not in (0, 1, True, False):
                raise ConversionError(f"{what}: control value {v!r} is not 0 or 1")
            state |= int(bool(v)) << i
        base = op.base
        positions = {w: i for i, w in enumerate(op.wires)}
        if [positions[w] for w in controls] != list(range(n)):
            raise ConversionError(f"{what}: unexpected wire order")  # pragma: no cover - defensive
        inner = self.convert(base, depth + 1)
        targets = [positions[w] for w in base.wires]
        if targets != list(range(n, n + len(base.wires))):
            raise ConversionError(f"{what}: unexpected wire order")  # pragma: no cover - defensive
        return _controlled(inner, n, state)


def _pauli_rotation(theta: float, word: str) -> _Sub:
    """exp(-i theta/2 P) for the Pauli word ``word`` (letter j acts on local qubit j)."""
    lib = _gates()
    k = len(word)
    sub = _Sub(k)
    active = [j for j, p in enumerate(word) if p != "I"]
    if any(p not in "IXYZ" for p in word):
        raise ConversionError(f"Pauli word {word!r} is not made of I, X, Y, Z")
    if not active:  # exp(-i theta/2 I)
        sub.phase = -theta / 2
        return sub
    pre = []
    for j in active:
        if word[j] == "X":
            pre.append((lib.HGate(), j, lib.HGate()))
        elif word[j] == "Y":
            pre.append((lib.RXGate(math.pi / 2), j, lib.RXGate(-math.pi / 2)))
    for g, j, _ in pre:
        sub.add(g, j)
    if len(active) == 1:
        sub.add(lib.RZGate(theta), active[0])
    elif len(active) == 2:
        sub.add(lib.RZZGate(theta), active[0], active[1])
    else:
        for a, b in zip(active, active[1:]):
            sub.add(lib.CXGate(), a, b)
        sub.add(lib.RZGate(theta), active[-1])
        for a, b in reversed(list(zip(active, active[1:]))):
            sub.add(lib.CXGate(), a, b)
    for _, j, g in reversed(pre):
        sub.add(g, j)
    return sub
