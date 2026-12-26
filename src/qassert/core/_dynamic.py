"""Exact simulation of dynamic circuits (mid-circuit measurement, reset, classical feed-forward).

The output of a dynamic circuit is a classical-quantum state: a set of branches
``(classical state, unnormalised quantum state)`` whose squared norms (traces)
are the branch probabilities. Nothing is sampled: a measurement splits every
branch in two with the Born weights, so the result is the exact ensemble.

Semantics (identical to Qiskit's for the constructs below):

* ``measure q -> c``: projective measurement in the computational basis; the
  outcome is written to classical bit ``c`` (overwriting it).
* ``reset q``: measure ``q`` without recording the outcome, then flip it to
  |0> when the outcome was 1.
* ``if_test`` / ``if_else``, ``switch`` (first matching case, else the default
  case, else nothing), ``while_loop``, ``for_loop`` (the loop parameter is bound
  to each value in turn), ``box``, ``break_loop`` and ``continue_loop``.
  Conditions are evaluated on the classical state of each branch.
* Conditions and ``store`` values are either the legacy pairs ``(Clbit, value)``
  / ``(ClassicalRegister, value)`` or ``qiskit.circuit.classical.expr``
  expressions over classical bits, registers and ``Bool`` / ``Uint`` / ``Float``
  variables. Unsigned arithmetic (``+ - *``, shifts, bitwise not) wraps to the
  width of the expression's type; ``/`` on unsigned integers is floor division;
  division by zero and anything else without a defined value is reported as
  unsupported, never guessed.
* A composite instruction is run through its definition when it is not a plain
  unitary (so ``initialize`` and custom instructions containing measurements or
  resets work).

Representation and limits:

* Pure branches. Each branch holds a statevector. After every splitting
  instruction, branches with the same classical state and the same quantum
  state (up to a global phase, 2-norm distance ``<= MERGE_TOL``) are merged,
  and branches with probability ``<= PRUNE_PROBABILITY`` are dropped. Both
  effects are bounded and reported: ``Ensemble.slack`` bounds the trace-norm
  distance between the returned ensemble and the exact one.
* At most ``MAX_BRANCHES`` branches and ``BRANCH_AMPLITUDE_BUDGET`` amplitudes
  in total are kept. Beyond that, circuits of at most ``MAX_DENSITY_QUBITS``
  qubits are simulated again with one density matrix per classical state
  (at most ``DENSITY_ENTRY_BUDGET`` matrix entries in total); anything larger
  raises :class:`DynamicTooLarge` (QA902).
* ``while_loop`` bodies are executed at most ``MAX_LOOP_ITERATIONS`` times. The
  probability that the loop is still running after that must be at most the
  run's ``mass_tol`` (default ``LOOP_MASS_TOL``); it is then dropped and counted
  in ``Ensemble.dropped``. Otherwise :class:`LoopNotTerminated` (QA905).
* A work budget (``WORK_BUDGET`` amplitude updates) bounds the run time.

Global phases are not tracked: they are unobservable in a classical-quantum
state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import (
    BoxOp,
    BreakLoopOp,
    ClassicalRegister,
    Clbit,
    ContinueLoopOp,
    ControlFlowOp,
    ForLoopOp,
    IfElseOp,
    Store,
    SwitchCaseOp,
    WhileLoopOp,
)
from qiskit.circuit.classical import expr, types

from qassert.core import _sim

#: Largest number of pure branches kept at once.
MAX_BRANCHES = 4096
#: Largest total number of amplitudes over all pure branches (branches x 2**qubits).
BRANCH_AMPLITUDE_BUDGET = 2**25
#: Density-matrix fallback is available up to this many simulated qubits.
MAX_DENSITY_QUBITS = 10
#: Largest total number of density-matrix entries (classical states x 4**qubits).
DENSITY_ENTRY_BUDGET = 2**24
#: A while_loop body is executed at most this many times.
MAX_LOOP_ITERATIONS = 1000
#: Largest probability of a still-running loop that may be dropped at the iteration bound.
LOOP_MASS_TOL = 1e-12
#: Branches at or below this probability are dropped (float noise).
PRUNE_PROBABILITY = 1e-24
#: Two normalised branch states closer than this (after phase alignment) are the same state.
#: Every merge is recorded in ``Ensemble.merge_error`` (a bound on the trace-norm change).
MERGE_TOL = 1e-13
#: Upper bound on amplitude updates (instructions x branches x amplitudes) in one run.
WORK_BUDGET = 2e9
#: Dense matrices of the comparison helpers are built up to this dimension.
MAX_DENSE_DIM = 1024

_SKIP = ("barrier", "delay")
_X = np.array([[0, 1], [1, 0]], dtype=complex)


class DynamicUnsupported(Exception):
    """A construct the dynamic simulator has no exact semantics for (QA901)."""

    def __init__(self, reason: str, index: int | None = None, hint: str | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.index = index
        self.hint = hint


class DynamicTooLarge(Exception):
    """The exact ensemble does not fit the limits (QA902)."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class LoopNotTerminated(Exception):
    """A while_loop was still running with non-negligible probability at the iteration bound (QA905)."""

    def __init__(self, message: str, index: int | None, remaining: float) -> None:
        super().__init__(message)
        self.message = message
        self.index = index
        self.remaining = remaining


class _Restart(Exception):
    """Internal: too many pure branches; run again with density matrices."""


# --------------------------------------------------------------------------- circuit analysis


def trailing_measurements(circuit: QuantumCircuit) -> dict[int, tuple[int, int]]:
    """Final measurements of a (possibly dynamic) circuit: ``{instruction index: (qubit, clbit)}``.

    A top-level measurement is *final* when every later top-level instruction is
    a barrier, a delay, another final measurement, or an operation without
    classical bits (a gate, a reset) that does not act on the measured qubit; no
    control-flow or classical operation follows. Nothing can therefore read the
    result or touch the qubit afterwards. (For a circuit without any classical
    control this is the rule of :func:`qassert.core._sim.prepare`.)
    """
    qindex = {q: i for i, q in enumerate(circuit.qubits)}
    cindex = {c: i for i, c in enumerate(circuit.clbits)}
    final: dict[int, tuple[int, int]] = {}
    busy: set[int] = set()
    data = circuit.data
    for i in range(len(data) - 1, -1, -1):
        inst = data[i]
        op = inst.operation
        if op.name in _SKIP:
            continue
        qs = [qindex[q] for q in inst.qubits]
        if op.name == "measure" and len(qs) == 1 and len(inst.clbits) == 1:
            if qs[0] not in busy:
                final[i] = (qs[0], cindex[inst.clbits[0]])
                continue
            break
        if inst.clbits or isinstance(op, (ControlFlowOp, Store)):
            break
        busy.update(qs)
    return final


def touched_qubits(circuit: QuantumCircuit) -> set[int]:
    """Qubits that some top-level instruction (other than barriers and delays) acts on."""
    qindex = {q: i for i, q in enumerate(circuit.qubits)}
    return {qindex[q] for inst in circuit.data if inst.operation.name not in _SKIP for q in inst.qubits}


# --------------------------------------------------------------------------- classical data


@dataclass
class _Scope:
    """Bit objects of one circuit body -> wires / classical-bit indices of the simulated circuit."""

    qubits: dict[Any, int]
    clbits: dict[Any, int]
    parent: "_Scope | None" = None

    def wire(self, bit: Any) -> int:
        scope: _Scope | None = self
        while scope is not None:
            if bit in scope.qubits:
                return scope.qubits[bit]
            scope = scope.parent
        raise DynamicUnsupported("an instruction acts on a qubit that is not part of its circuit")

    def clbit(self, bit: Any) -> int:
        scope: _Scope | None = self
        while scope is not None:
            if bit in scope.clbits:
                return scope.clbits[bit]
            scope = scope.parent
        raise DynamicUnsupported("a classical bit is used that is not part of the circuit")


#: Classical state of a branch: (classical bits as an integer, values of standalone variables).
Classical = tuple[int, tuple]


def _mask(type_: Any) -> int:
    return (1 << int(type_.width)) - 1


class _ClassicalMachine:
    """Evaluates classical expressions and performs classical writes for one run."""

    def __init__(self) -> None:
        self._slots: dict[Any, int] = {}

    def slot(self, var: Any) -> int:
        if var not in self._slots:
            self._slots[var] = len(self._slots)
        return self._slots[var]

    # ---- reads

    def _register_value(self, register: Any, scope: _Scope, bits: int) -> int:
        value = 0
        for j, bit in enumerate(register):
            value |= ((bits >> scope.clbit(bit)) & 1) << j
        return value

    def condition(self, condition: Any, scope: _Scope, classical: Classical) -> bool:
        """Truth value of an ``if_test`` / ``while_loop`` condition."""
        if isinstance(condition, expr.Expr):
            if condition.type.kind is not types.Bool:
                raise DynamicUnsupported("a condition expression does not have type Bool")
            return bool(self.evaluate(condition, scope, classical))
        try:
            target, value = condition
        except (TypeError, ValueError):
            raise DynamicUnsupported(f"unrecognised condition {condition!r}") from None
        if isinstance(target, Clbit):
            return bool((classical[0] >> scope.clbit(target)) & 1) == bool(value)
        if isinstance(target, ClassicalRegister):
            return self._register_value(target, scope, classical[0]) == int(value)
        raise DynamicUnsupported(f"unrecognised condition target {target!r}")

    def switch_value(self, target: Any, scope: _Scope, classical: Classical) -> Any:
        if isinstance(target, expr.Expr):
            return self.evaluate(target, scope, classical)
        if isinstance(target, Clbit):
            return bool((classical[0] >> scope.clbit(target)) & 1)
        if isinstance(target, ClassicalRegister):
            return self._register_value(target, scope, classical[0])
        raise DynamicUnsupported(f"unrecognised switch target {target!r}")

    def evaluate(self, node: Any, scope: _Scope, classical: Classical) -> Any:
        """Value of a classical expression: bool (Bool), int (Uint) or float (Float)."""
        kind = node.type.kind
        if isinstance(node, expr.Var):
            if isinstance(node.var, Clbit):
                return bool((classical[0] >> scope.clbit(node.var)) & 1)
            if isinstance(node.var, ClassicalRegister):
                return self._register_value(node.var, scope, classical[0])
            slot = self._slots.get(node)
            value = classical[1][slot] if slot is not None and slot < len(classical[1]) else None
            if value is None:
                raise DynamicUnsupported(
                    f"classical variable '{getattr(node, 'name', '?')}' is read before it is given a value",
                    hint="Input variables and uninitialised variables have no value to simulate with.",
                )
            return value
        if isinstance(node, expr.Value):
            if kind is types.Bool:
                return bool(node.value)
            if kind is types.Uint:
                return int(node.value)
            if kind is types.Float:
                return float(node.value)
            raise DynamicUnsupported(f"classical values of type {node.type!r} are not supported")
        if isinstance(node, expr.Cast):
            value = self.evaluate(node.operand, scope, classical)
            source = node.operand.type.kind
            if kind is types.Bool:
                return bool(value)
            if kind is types.Uint and source in (types.Bool, types.Uint):
                return int(value) & _mask(node.type)
            if kind is types.Float and source in (types.Bool, types.Uint, types.Float):
                return float(value)
            raise DynamicUnsupported(f"cast from {node.operand.type!r} to {node.type!r} is not supported")
        if isinstance(node, expr.Unary):
            value = self.evaluate(node.operand, scope, classical)
            op = node.op
            if op is expr.Unary.Op.LOGIC_NOT:
                return not bool(value)
            if op is expr.Unary.Op.BIT_NOT:
                if kind is types.Bool:
                    return not bool(value)
                if kind is types.Uint:
                    return (~int(value)) & _mask(node.type)
            if op is expr.Unary.Op.NEGATE and kind is types.Float:
                return -float(value)
            raise DynamicUnsupported(f"unary operation {op.name} on {node.operand.type!r} is not supported")
        if isinstance(node, expr.Binary):
            return self._binary(node, scope, classical)
        if isinstance(node, expr.Index):
            target = self.evaluate(node.target, scope, classical)
            index = self.evaluate(node.index, scope, classical)
            if node.target.type.kind is not types.Uint or isinstance(index, (bool, float)):
                raise DynamicUnsupported("only bits of unsigned integers can be indexed")
            if not 0 <= int(index) < int(node.target.type.width):
                raise DynamicUnsupported(f"bit index {index} is out of range for {node.target.type!r}")
            return bool((int(target) >> int(index)) & 1)
        raise DynamicUnsupported(f"classical expression node {type(node).__name__} is not supported")

    def _binary(self, node: Any, scope: _Scope, classical: Classical) -> Any:
        ops = expr.Binary.Op
        op = node.op
        kind = node.type.kind
        left_kind = node.left.type.kind
        right_kind = node.right.type.kind
        if types.Duration in (left_kind, right_kind) or kind is types.Duration:
            raise DynamicUnsupported("expressions of type Duration are not supported")
        left = self.evaluate(node.left, scope, classical)
        if op is ops.LOGIC_AND:
            return bool(left) and bool(self.evaluate(node.right, scope, classical))
        if op is ops.LOGIC_OR:
            return bool(left) or bool(self.evaluate(node.right, scope, classical))
        right = self.evaluate(node.right, scope, classical)
        if op in (ops.BIT_AND, ops.BIT_OR, ops.BIT_XOR):
            if kind is types.Bool:
                a, b = bool(left), bool(right)
                return (a and b) if op is ops.BIT_AND else (a or b) if op is ops.BIT_OR else (a != b)
            if kind is types.Uint:
                a, b = int(left), int(right)
                value = (a & b) if op is ops.BIT_AND else (a | b) if op is ops.BIT_OR else (a ^ b)
                return value & _mask(node.type)
        elif op is ops.EQUAL:
            return left == right
        elif op is ops.NOT_EQUAL:
            return left != right
        elif op in (ops.LESS, ops.LESS_EQUAL, ops.GREATER, ops.GREATER_EQUAL):
            if types.Bool in (left_kind, right_kind):
                raise DynamicUnsupported("ordering comparisons of Bool values are not supported")
            if op is ops.LESS:
                return left < right
            if op is ops.LESS_EQUAL:
                return left <= right
            if op is ops.GREATER:
                return left > right
            return left >= right
        elif op in (ops.SHIFT_LEFT, ops.SHIFT_RIGHT):
            if kind is types.Uint and left_kind is types.Uint and right_kind is types.Uint:
                if op is ops.SHIFT_LEFT:
                    return (int(left) << min(int(right), int(node.type.width))) & _mask(node.type)
                return (int(left) >> int(right)) & _mask(node.type)
        elif op in (ops.ADD, ops.SUB, ops.MUL, ops.DIV):
            if kind is types.Uint and left_kind is types.Uint and right_kind is types.Uint:
                a, b = int(left), int(right)
                if op is ops.DIV:
                    if b == 0:
                        raise DynamicUnsupported("a classical expression divides by zero")
                    return (a // b) & _mask(node.type)
                value = a + b if op is ops.ADD else a - b if op is ops.SUB else a * b
                return value & _mask(node.type)
            if kind is types.Float and left_kind is not types.Bool and right_kind is not types.Bool:
                a, b = float(left), float(right)
                if op is ops.DIV:
                    if b == 0.0:
                        raise DynamicUnsupported("a classical expression divides by zero")
                    return a / b
                return a + b if op is ops.ADD else a - b if op is ops.SUB else a * b
        raise DynamicUnsupported(
            f"binary operation {op.name} on {node.left.type!r} and {node.right.type!r} is not supported"
        )

    # ---- writes

    def set_bit(self, classical: Classical, index: int, value: bool) -> Classical:
        bits = classical[0]
        bits = bits | (1 << index) if value else bits & ~(1 << index)
        return (bits, classical[1])

    def _set_slot(self, classical: Classical, slot: int, value: Any) -> Classical:
        values = list(classical[1])
        if slot >= len(values):
            values.extend([None] * (slot + 1 - len(values)))
        values[slot] = value
        while values and values[-1] is None:
            values.pop()
        return (classical[0], tuple(values))

    def clear(self, classical: Classical, var: Any) -> Classical:
        slot = self._slots.get(var)
        if slot is None or slot >= len(classical[1]) or classical[1][slot] is None:
            return classical
        return self._set_slot(classical, slot, None)

    def store(self, lvalue: Any, value: Any, scope: _Scope, classical: Classical) -> Classical:
        """Assign ``value`` (already evaluated, of the lvalue's type) to ``lvalue``."""
        if isinstance(lvalue, expr.Var):
            if isinstance(lvalue.var, Clbit):
                return self.set_bit(classical, scope.clbit(lvalue.var), bool(value))
            if isinstance(lvalue.var, ClassicalRegister):
                for j, bit in enumerate(lvalue.var):
                    classical = self.set_bit(classical, scope.clbit(bit), bool((int(value) >> j) & 1))
                return classical
            kind = lvalue.type.kind
            if kind is types.Bool:
                value = bool(value)
            elif kind is types.Uint:
                value = int(value) & _mask(lvalue.type)
            elif kind is types.Float:
                value = float(value)
            else:
                raise DynamicUnsupported(f"variables of type {lvalue.type!r} are not supported")
            return self._set_slot(classical, self.slot(lvalue), value)
        if isinstance(lvalue, expr.Index) and isinstance(lvalue.target, expr.Var):
            index = self.evaluate(lvalue.index, scope, classical)
            target = lvalue.target
            if isinstance(index, (bool, float)) or not 0 <= int(index) < int(target.type.width):
                raise DynamicUnsupported("a store writes to a bit index that is out of range")
            current = int(self.evaluate(target, scope, classical))
            new = current | (1 << int(index)) if value else current & ~(1 << int(index))
            return self.store(target, new, scope, classical)
        raise DynamicUnsupported("a store writes to an unsupported target")


# --------------------------------------------------------------------------- quantum state helpers


def _project(arr: np.ndarray, wire: int, bit: int, n: int) -> np.ndarray:
    """Keep the part of the leading index of ``arr`` where ``wire`` is ``bit`` (the rest becomes 0)."""
    out = np.zeros_like(arr)
    shape = (2 ** (n - 1 - wire), 2, 2**wire) + arr.shape[1:]
    out.reshape(shape)[:, bit] = arr.reshape(shape)[:, bit]
    return out


def probability(state: np.ndarray) -> float:
    """Probability of a branch: squared norm of a vector, or trace of a density matrix."""
    if state.ndim == 1:
        return float(np.real(np.vdot(state, state)))
    return float(np.real(np.trace(state)))


def reduce_density(rho: np.ndarray, keep: Sequence[int], n: int) -> np.ndarray:
    """Partial trace of a ``2**n`` density matrix onto ``keep`` (index bit ``j`` = ``keep[j]``)."""
    k = len(keep)
    if k == n and list(keep) == list(range(n)):
        return rho
    rest = [q for q in range(n - 1, -1, -1) if q not in set(keep)]
    rows = [n - 1 - q for q in reversed(keep)] + [n - 1 - q for q in rest]
    cols = [n + a for a in rows]
    tensor = rho.reshape((2,) * (2 * n)).transpose(rows + cols)
    tensor = tensor.reshape(2**k, 2 ** (n - k), 2**k, 2 ** (n - k))
    return np.einsum("ajbj->ab", tensor)


# --------------------------------------------------------------------------- the ensemble


@dataclass
class Ensemble:
    """Exact output of a dynamic circuit.

    ``branches`` holds ``(clbits, state)`` pairs: ``clbits`` is the classical
    register as an integer (classical bit ``i`` is bit ``i``) and ``state`` an
    unnormalised statevector (``density`` False) or density matrix (``density``
    True) over ``num_wires`` qubits whose squared norm / trace is the branch
    probability. Branches are sorted by ``clbits``; with ``density`` True there
    is exactly one branch per classical state.
    """

    num_wires: int
    num_clbits: int
    density: bool
    branches: list[tuple[int, np.ndarray]]
    #: Probability dropped at loop iteration bounds and by pruning.
    dropped: float = 0.0
    #: Number of while_loop iterations executed in total.
    loop_iterations: int = 0
    #: Bound on the trace-norm change caused by merging nearly equal branches.
    merge_error: float = 0.0

    @property
    def slack(self) -> float:
        """Bound on the trace-norm distance between this ensemble and the exact one."""
        return self.dropped + self.merge_error

    def total_probability(self) -> float:
        return float(sum(probability(state) for _c, state in self.branches))

    def permuted(self, perm: Sequence[int]) -> "Ensemble":
        """Relabel wires: new wire ``perm[i]`` carries old wire ``i``."""
        if list(perm) == list(range(self.num_wires)):
            return self
        n = self.num_wires
        out = []
        for clbits, state in self.branches:
            new = _sim.permute_qubits(state, perm, n)
            if self.density:
                new = _sim.permute_qubits(new.T, perm, n).T
            out.append((clbits, new))
        return Ensemble(
            n, self.num_clbits, self.density, out, self.dropped, self.loop_iterations, self.merge_error
        )

    def groups(self, clbits: Sequence[int] | None = None) -> dict[int, list[np.ndarray]]:
        """Branch states grouped by classical outcome, keys ascending.

        With ``clbits`` the outcome is the marginal on those classical bits
        (``clbits[j]`` is bit ``j`` of the key).
        """
        out: dict[int, list[np.ndarray]] = {}
        for value, state in self.branches:
            if clbits is not None:
                value = sum(((value >> c) & 1) << j for j, c in enumerate(clbits))
            out.setdefault(value, []).append(state)
        return dict(sorted(out.items()))


def group_probability(states: Sequence[np.ndarray]) -> float:
    return float(sum(probability(s) for s in states))


def group_factor(states: Sequence[np.ndarray], keep: Sequence[int], n: int) -> np.ndarray:
    """Matrix ``P`` with ``P P^dagger`` = the group's (unnormalised) state reduced to ``keep``.

    Pure branches only. Columns are the branch vectors reshaped so that the row
    index runs over ``keep`` (bit ``j`` = ``keep[j]``).
    """
    return np.hstack([_sim.select_qubits(s, keep, n) for s in states])


def group_density(states: Sequence[np.ndarray], keep: Sequence[int], n: int, density: bool) -> np.ndarray:
    """The group's (unnormalised) state reduced to ``keep`` as a dense matrix."""
    dim = 2 ** len(keep)
    if dim > MAX_DENSE_DIM:
        raise DynamicTooLarge(
            f"a density matrix on {len(keep)} qubits would be needed (limit {MAX_DENSE_DIM.bit_length() - 1})"
        )
    out = np.zeros((dim, dim), dtype=complex)
    for s in states:
        if density:
            out += reduce_density(s, keep, n)
        else:
            m = _sim.select_qubits(s, keep, n)
            out += m @ m.conj().T
    return out


def group_operator(
    states: Sequence[np.ndarray], keep: Sequence[int], n: int, density: bool
) -> tuple[str, np.ndarray] | None:
    """``("factor", P)`` or ``("dense", rho)`` for a group; None for an empty group."""
    if not states:
        return None
    if density:
        return ("dense", group_density(states, keep, n, True))
    dim = 2 ** len(keep)
    columns = len(states) * 2 ** (n - len(keep))
    if columns >= dim:
        return ("dense", group_density(states, keep, n, False))
    return ("factor", group_factor(states, keep, n))


def half_trace_norm(a: tuple[str, np.ndarray] | None, b: tuple[str, np.ndarray] | None) -> float:
    """``0.5 * || A - B ||_1`` for positive operators given as ``("factor", P)`` (``A = P P^dagger``)
    or ``("dense", A)``; None is the zero operator.

    Low-rank factors are compared through a QR factorisation of their columns,
    so the cost depends on the number of branches and not on ``4**qubits``, and
    nearly equal operators are compared without cancellation.
    """
    if a is None and b is None:
        return 0.0
    present = [x for x in (a, b) if x is not None]
    dim = present[0][1].shape[0]
    all_factor = all(kind == "factor" for kind, _m in present)
    columns = sum(m.shape[1] for kind, m in present if kind == "factor")
    if all_factor and columns < dim:
        stack = np.hstack([m for _k, m in present])
        signs = np.concatenate(
            [np.full(x[1].shape[1], sign) for x, sign in ((a, 1.0), (b, -1.0)) if x is not None]
        )
        if stack.shape[0] * stack.shape[1] ** 2 > 3e10:
            raise DynamicTooLarge("comparing the two ensembles needs too large a factorisation")
        r = np.linalg.qr(stack, mode="r")
        h = (r * signs) @ r.conj().T
        return 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh((h + h.conj().T) / 2))))
    if dim > MAX_DENSE_DIM:
        raise DynamicTooLarge(
            f"comparing the two ensembles needs dense {dim}x{dim} matrices (limit {MAX_DENSE_DIM})"
        )

    def dense(x: tuple[str, np.ndarray] | None) -> np.ndarray | float:
        if x is None:
            return 0.0
        return x[1] if x[0] == "dense" else x[1] @ x[1].conj().T

    diff = dense(a) - dense(b)
    return 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh((diff + diff.conj().T) / 2))))


def clbit_string(value: int, width: int) -> str:
    """Classical bits as a string, classical bit 0 rightmost (Qiskit counts order)."""
    return format(int(value), f"0{width}b") if width else ""


# --------------------------------------------------------------------------- the simulator


@dataclass
class _Run:
    circuit: QuantumCircuit
    qubit_map: Sequence[int]
    num_wires: int
    initial: np.ndarray | None
    skip: frozenset[int]
    mass_tol: float
    density: bool
    observer: Callable[[int, Any, tuple[int, ...], list[tuple[Classical, np.ndarray]]], None] | None
    max_branches: int
    machine: _ClassicalMachine = field(default_factory=_ClassicalMachine)
    dropped: float = 0.0
    merge_error: float = 0.0
    work: float = 0.0
    loop_iterations: int = 0
    top_index: int | None = None
    _matrices: dict[int, tuple[Any, np.ndarray | None]] = field(default_factory=dict)
    _bound: dict[tuple[int, Any], tuple[QuantumCircuit, QuantumCircuit]] = field(default_factory=dict)

    # ---- helpers

    def unsupported(self, reason: str, hint: str | None = None) -> DynamicUnsupported:
        where = "" if self.top_index is None else f" (instruction {self.top_index})"
        return DynamicUnsupported(reason + where, self.top_index, hint)

    def _charge(self, branches: int) -> None:
        self.work += branches * (2.0**self.num_wires) * (2.0**self.num_wires if self.density else 1.0)
        if self.work > WORK_BUDGET:
            raise DynamicTooLarge(
                "The circuit needs more simulation work than the exact dynamic simulator allows "
                f"(budget {WORK_BUDGET:g} amplitude updates).",
                hint="Check a smaller instance, fewer loop iterations or fewer measurement outcomes.",
            )

    def _drop(self, mass: float) -> None:
        self.dropped += mass
        if self.dropped > self.mass_tol:
            raise LoopNotTerminated(
                f"probability {self.dropped:.3g} was dropped during simulation, more than the allowed "
                f"{self.mass_tol:.3g}",
                self.top_index,
                self.dropped,
            )

    def _tidy(self, branches: list[tuple[Classical, np.ndarray]]) -> list[tuple[Classical, np.ndarray]]:
        """Drop negligible branches, merge equal ones, enforce the size limits."""
        kept: list[tuple[Classical, np.ndarray]] = []
        if self.density:
            merged: dict[Classical, np.ndarray] = {}
            for classical, state in branches:
                if classical in merged:
                    merged[classical] = merged[classical] + state
                else:
                    merged[classical] = state
            for classical, state in merged.items():
                p = probability(state)
                if p <= PRUNE_PROBABILITY:
                    self._drop(max(p, 0.0))
                else:
                    kept.append((classical, state))
            if len(kept) * 4.0**self.num_wires > DENSITY_ENTRY_BUDGET:
                raise DynamicTooLarge(
                    f"The circuit reaches {len(kept)} classical outcomes on {self.num_wires} qubits, too many "
                    "for the exact density-matrix simulation.",
                    hint="Check a smaller instance, or fewer measurement rounds at a time.",
                )
            return kept
        buckets: dict[tuple[Classical, bytes], list[int]] = {}
        norms: list[np.ndarray] = []
        probs: list[float] = []
        grown: set[int] = set()
        for classical, state in branches:
            p = probability(state)
            if p <= PRUNE_PROBABILITY:
                self._drop(max(p, 0.0))
                continue
            if len(branches) == 1:
                return [(classical, state)]
            unit = state / np.sqrt(p)
            mags = np.abs(unit)
            pivot = int(np.argmax(mags >= mags.max() * (1.0 - 1e-6)))
            canon = unit * (np.conj(unit[pivot]) / mags[pivot])
            key = (classical, (np.round(canon, 8) + 0.0).tobytes())
            found = None
            for j in buckets.get(key, ()):
                gap = float(np.linalg.norm(norms[j] - canon))
                if gap <= MERGE_TOL:
                    found = j
                    self.merge_error += 2.0 * gap * p
                    break
            if found is None:
                buckets.setdefault(key, []).append(len(kept))
                kept.append((classical, state))
                norms.append(canon)
                probs.append(p)
            else:
                probs[found] += p
                grown.add(found)
        for j in sorted(grown):
            kept[j] = (kept[j][0], norms[j] * np.sqrt(probs[j]))
        if len(kept) > self.max_branches or len(kept) * 2.0**self.num_wires > BRANCH_AMPLITUDE_BUDGET:
            if self.num_wires <= MAX_DENSITY_QUBITS:
                raise _Restart
            raise DynamicTooLarge(
                f"The circuit reaches more than {min(self.max_branches, int(BRANCH_AMPLITUDE_BUDGET // 2**self.num_wires))} "
                f"distinct measurement branches on {self.num_wires} qubits, too many to enumerate exactly.",
                hint="Check a smaller instance, or fewer measurement rounds at a time "
                f"(density matrices are used instead up to {MAX_DENSITY_QUBITS} qubits).",
            )
        return kept

    def _on_leading(self, state: np.ndarray, fn: Callable[[np.ndarray], np.ndarray | None]) -> np.ndarray | None:
        """Apply a map on the leading index to a vector, or as U rho U^dagger to a density matrix."""
        out = fn(state)
        if out is None or not self.density:
            return out
        out = fn(np.ascontiguousarray(out.conj().T))
        return None if out is None else np.ascontiguousarray(out.conj().T)

    def _matrix(self, op: Any) -> np.ndarray | None:
        entry = self._matrices.get(id(op))
        if entry is None or entry[0] is not op:
            entry = (op, _sim.op_matrix(op))
            self._matrices[id(op)] = entry
        return entry[1]

    def _apply_unitary(self, op: Any, wires: tuple[int, ...], branches: list) -> list | None:
        """Apply ``op`` as a unitary to every branch; None when it is not a plain unitary."""
        n = self.num_wires
        if len(wires) <= 3:
            mat = self._matrix(op)
            if mat is None or mat.shape != (2 ** len(wires), 2 ** len(wires)):
                return None

            def fn(arr: np.ndarray) -> np.ndarray | None:
                return _sim.apply_matrix(arr, mat, wires, n)
        else:

            def fn(arr: np.ndarray) -> np.ndarray | None:
                return _sim.apply_operation(arr, op, wires, n)

        self._charge(len(branches))
        out = []
        for classical, state in branches:
            new = self._on_leading(state, fn)
            if new is None:
                return None
            out.append((classical, new))
        return out

    def _project(self, state: np.ndarray, wire: int, bit: int) -> np.ndarray:
        n = self.num_wires
        out = _project(state, wire, bit, n)
        if self.density:
            out = _project(out.T, wire, bit, n).T
        return out

    def _flip(self, state: np.ndarray, wire: int) -> np.ndarray:
        n = self.num_wires
        out = self._on_leading(state, lambda arr: _sim.apply_matrix(arr, _X, [wire], n))
        assert out is not None
        return out

    # ---- instructions

    def _measure(self, wire: int, clbit: int | None, reset: bool, branches: list) -> list:
        self._charge(2 * len(branches))
        out = []
        for classical, state in branches:
            for bit in (0, 1):
                part = self._project(state, wire, bit)
                p = probability(part)
                if p <= PRUNE_PROBABILITY:
                    self._drop(max(p, 0.0))
                    continue
                new = classical if clbit is None else self.machine.set_bit(classical, clbit, bool(bit))
                if reset and bit:
                    part = self._flip(part, wire)
                out.append((new, part))
        return self._tidy(out)

    def _partition(self, branches: list, test: Callable[[Classical], Any]) -> dict[Any, list]:
        out: dict[Any, list] = {}
        memo: dict[Classical, Any] = {}
        for classical, state in branches:
            if classical not in memo:
                memo[classical] = test(classical)
            out.setdefault(memo[classical], []).append((classical, state))
        return out

    def _sub_scope(self, body: QuantumCircuit, inst: Any, scope: _Scope) -> _Scope:
        if len(body.qubits) != len(inst.qubits) or len(body.clbits) != len(inst.clbits):
            raise self.unsupported(f"the body of '{inst.operation.name}' does not match the bits it is applied to")
        return _Scope(
            {inner: scope.wire(outer) for inner, outer in zip(body.qubits, inst.qubits)},
            {inner: scope.clbit(outer) for inner, outer in zip(body.clbits, inst.clbits)},
            scope,
        )

    def _body(self, body: QuantumCircuit, inst: Any, scope: _Scope, branches: list, broke: list, cont: list) -> list:
        if not branches:
            return []
        normal, b, c = self._block(body, self._sub_scope(body, inst, scope), branches)
        broke.extend(b)
        cont.extend(c)
        return normal

    def _block(self, block: QuantumCircuit, scope: _Scope, branches: list, top: bool = False) -> tuple[list, list, list]:
        broke: list = []
        cont: list = []
        for index, inst in enumerate(block.data):
            if top:
                self.top_index = index
                if index in self.skip:
                    continue
            if inst.operation.name in _SKIP:
                continue
            if not branches:
                break
            branches = self._instruction(inst, scope, branches, broke, cont)
            if top and self.observer is not None:
                self.observer(index, inst, tuple(scope.wire(q) for q in inst.qubits), branches)
        declared = list(block.iter_declared_vars()) if hasattr(block, "iter_declared_vars") else []
        if declared and not top:
            def forget(items: list) -> list:
                out = []
                for classical, state in items:
                    for var in declared:
                        classical = self.machine.clear(classical, var)
                    out.append((classical, state))
                return out

            branches, broke, cont = self._tidy(forget(branches)), forget(broke), forget(cont)
        return branches, broke, cont

    def _instruction(self, inst: Any, scope: _Scope, branches: list, broke: list, cont: list) -> list:
        op = inst.operation
        name = op.name
        wires = tuple(scope.wire(q) for q in inst.qubits)
        if name == "measure":
            if len(wires) != 1 or len(inst.clbits) != 1:
                raise self.unsupported("a measurement that is not one qubit into one classical bit")
            return self._measure(wires[0], scope.clbit(inst.clbits[0]), False, branches)
        if name == "reset":
            for wire in wires:
                branches = self._measure(wire, None, True, branches)
            return branches
        if isinstance(op, IfElseOp):
            parts = self._partition(branches, lambda c: self.machine.condition(op.condition, scope, c))
            true_body, false_body = op.blocks[0], op.blocks[1] if len(op.blocks) > 1 else None
            out = self._body(true_body, inst, scope, parts.get(True, []), broke, cont)
            rest = parts.get(False, [])
            if false_body is not None:
                rest = self._body(false_body, inst, scope, rest, broke, cont)
            return self._tidy(out + rest)
        if isinstance(op, SwitchCaseOp):
            cases = list(op.cases_specifier())

            def select(classical: Classical) -> int:
                value = self.machine.switch_value(op.target, scope, classical)
                default = -1
                for j, (values, _body) in enumerate(cases):
                    for candidate in values:
                        if candidate is _case_default():
                            default = j if default < 0 else default
                        elif not isinstance(candidate, float) and int(candidate) == int(value):
                            return j
                return default

            out = []
            for j, part in sorted(self._partition(branches, select).items()):
                out.extend(part if j < 0 else self._body(cases[j][1], inst, scope, part, broke, cont))
            return self._tidy(out)
        if isinstance(op, WhileLoopOp):
            return self._while(op, inst, scope, branches)
        if isinstance(op, ForLoopOp):
            return self._for(op, inst, scope, branches)
        if isinstance(op, BoxOp):
            return self._tidy(self._body(op.blocks[0], inst, scope, branches, broke, cont))
        if isinstance(op, BreakLoopOp):
            broke.extend(branches)
            return []
        if isinstance(op, ContinueLoopOp):
            cont.extend(branches)
            return []
        if isinstance(op, ControlFlowOp):
            raise self.unsupported(f"control-flow operation '{name}' is not supported")
        if isinstance(op, Store):
            out = []
            for classical, state in branches:
                value = self.machine.evaluate(op.rvalue, scope, classical)
                out.append((self.machine.store(op.lvalue, value, scope, classical), state))
            return self._tidy(out)
        if not inst.clbits:
            if not wires:
                if name == "global_phase":
                    return branches
            else:
                applied = self._apply_unitary(op, wires, branches)
                if applied is not None:
                    return applied
        definition = getattr(op, "definition", None)
        if definition is None or not isinstance(definition, QuantumCircuit):
            kind = "classical operation" if inst.clbits or not wires else "operation"
            raise self.unsupported(f"{kind} '{name}' is neither a unitary gate nor defined in terms of supported ones")
        return self._tidy(self._body(definition, inst, scope, branches, broke, cont))

    def _while(self, op: Any, inst: Any, scope: _Scope, branches: list) -> list:
        body = op.blocks[0]
        done: list = []
        active = branches
        iterations = 0
        while True:
            parts = self._partition(active, lambda c: self.machine.condition(op.condition, scope, c))
            done.extend(parts.get(False, []))
            active = parts.get(True, [])
            if not active:
                break
            if iterations >= MAX_LOOP_ITERATIONS:
                remaining = float(sum(probability(s) for _c, s in active))
                if self.dropped + remaining > self.mass_tol:
                    raise LoopNotTerminated(
                        f"while_loop is still running with probability {remaining:.3g} after "
                        f"{MAX_LOOP_ITERATIONS} iterations",
                        self.top_index,
                        remaining,
                    )
                self.dropped += remaining
                break
            broke: list = []
            cont: list = []
            normal = self._body(body, inst, scope, active, broke, cont)
            done.extend(broke)
            active = self._tidy(normal + cont)
            done = self._tidy(done)
            iterations += 1
            self.loop_iterations += 1
        return self._tidy(done)

    def _for(self, op: Any, inst: Any, scope: _Scope, branches: list) -> list:
        indexset, parameter, body = op.params
        done: list = []
        active = branches
        for value in indexset:
            if not active:
                break
            bound = body
            if parameter is not None and parameter in body.parameters:
                # Keyed by id(), so the entry keeps ``body`` alive and is checked against it: the
                # operations inside a block are temporaries (qiskit builds a new object, with new
                # blocks, on every access), and the id of a collected body is reused by a later
                # one, which would run the wrong loop body.
                key = (id(body), value)
                entry = self._bound.get(key)
                if entry is None or entry[0] is not body:
                    entry = (body, body.assign_parameters({parameter: value}, inplace=False))
                    self._bound[key] = entry
                bound = entry[1]
            broke: list = []
            cont: list = []
            normal = self._body(bound, inst, scope, active, broke, cont)
            done.extend(broke)
            active = self._tidy(normal + cont)
        return self._tidy(done + active)

    # ---- entry

    def run(self) -> Ensemble:
        circuit = self.circuit
        n = self.num_wires
        if self.initial is None:
            state = np.zeros(2**n, dtype=complex)
            state[0] = 1.0
        else:
            state = np.array(self.initial, dtype=complex)
        if self.density:
            state = np.outer(state, state.conj())
        scope = _Scope(
            {q: self.qubit_map[i] for i, q in enumerate(circuit.qubits)},
            {c: i for i, c in enumerate(circuit.clbits)},
        )
        if hasattr(circuit, "iter_input_vars") and any(True for _ in circuit.iter_input_vars()):
            raise DynamicUnsupported(
                "the circuit has classical input variables, which have no value to simulate with",
                hint="Replace input variables by declared variables with an initial value.",
            )
        start: Classical = (0, ())
        branches, _broke, _cont = self._block(circuit, scope, [(start, state)], top=True)
        merged = Ensemble(n, circuit.num_clbits, self.density, [], self.dropped, self.loop_iterations)
        # variables are internal: the outcome of a run is its classical bits
        final = self._tidy([((classical[0], ()), s) for classical, s in branches])
        merged.branches = sorted(((classical[0], s) for classical, s in final), key=lambda item: item[0])
        merged.dropped = self.dropped
        merged.merge_error = self.merge_error
        return merged


def _case_default() -> Any:
    from qiskit.circuit import CASE_DEFAULT

    return CASE_DEFAULT


def simulate(
    circuit: QuantumCircuit,
    *,
    qubit_map: Sequence[int] | None = None,
    num_wires: int | None = None,
    initial: np.ndarray | None = None,
    skip: Sequence[int] = (),
    mass_tol: float = LOOP_MASS_TOL,
    observer: Callable[..., None] | None = None,
    on_restart: Callable[[], None] | None = None,
    max_branches: int = MAX_BRANCHES,
    density: bool = False,
) -> Ensemble:
    """Exact classical-quantum output state of ``circuit``.

    ``qubit_map[i]`` is the simulated wire of circuit qubit ``i`` (default: the
    identity) among ``num_wires`` wires, ``initial`` the initial statevector over
    those wires (default |0...0>). Top-level instructions whose index is in
    ``skip`` are not executed (used to leave out final measurements).
    ``observer(index, instruction, wires, branches)`` is called after every
    executed top-level instruction; ``on_restart()`` when the run starts again
    with density matrices.

    Raises :class:`DynamicUnsupported`, :class:`DynamicTooLarge` or
    :class:`LoopNotTerminated`.
    """
    n = circuit.num_qubits if num_wires is None else int(num_wires)
    mapping = list(range(circuit.num_qubits)) if qubit_map is None else list(qubit_map)
    for dense in ([True] if density else [False, True]):
        run = _Run(circuit, mapping, n, initial, frozenset(skip), float(mass_tol), dense, observer, max_branches)
        if dense and 4.0**n > DENSITY_ENTRY_BUDGET:
            raise DynamicTooLarge(f"{n} qubits is too large for density-matrix simulation")
        try:
            return run.run()
        except _Restart:
            if on_restart is not None:
                on_restart()
            continue
    raise AssertionError("unreachable")  # pragma: no cover


# --------------------------------------------------------------------------- layouts


@dataclass
class WirePlan:
    """How the qubits of a (possibly transpiled) circuit map onto simulated wires.

    Wires are numbered like the original (virtual) qubits: wire ``v`` starts as
    virtual qubit ``v``. Without a layout (or with ``apply_layout=False``) wires
    are the circuit's own qubits.
    """

    virtual: list[int]  # circuit qubit -> wire
    holder: list[int]  # holder[w]: the virtual qubit whose state is on wire w at the end
    logical: int  # number of non-ancilla qubits (wires 0..logical-1)
    physical: int
    applied: bool
    busy: set[int]  # wires some instruction acts on, or that the routing permutation moves

    def compress(self, keep: Sequence[int]) -> tuple[list[int], list[int]]:
        """``(qubit_map, perm)`` for a simulation of the wires in ``keep`` only (the rest must be idle).

        ``qubit_map[q]`` is the simulated wire of circuit qubit ``q`` (-1 when
        dropped); ``perm`` undoes the routing permutation: after
        ``Ensemble.permuted(perm)`` simulated wire ``i`` holds virtual qubit
        ``keep[i]``.
        """
        index = {w: i for i, w in enumerate(keep)}
        qubit_map = [index.get(w, -1) for w in self.virtual]
        perm = [index[self.holder[w]] for w in keep]
        return qubit_map, perm

    def padded(self, width: int) -> "WirePlan":
        """The same plan with idle wires appended up to ``width`` wires."""
        extra = list(range(len(self.holder), width))
        return WirePlan(self.virtual, self.holder + extra, self.logical, self.physical, self.applied, self.busy)

    def measured(self, qubit: int) -> int:
        """The virtual qubit that a final measurement of circuit qubit ``qubit`` reads."""
        return self.holder[self.virtual[qubit]]


def plan_wires(circuit: QuantumCircuit, apply_layout: bool = True) -> WirePlan:
    """Read the circuit's layout (see :class:`WirePlan`). Raises ``CircuitInputError``."""
    physical = circuit.num_qubits
    maps = _sim.layout_maps(circuit, physical) if apply_layout else None
    if maps is None:
        identity = list(range(physical))
        return WirePlan(identity, list(identity), physical, physical, False, touched_qubits(circuit))
    virt_of_phys, holder, logical = maps
    busy = {virt_of_phys[q] for q in touched_qubits(circuit)}
    busy.update(w for w in range(physical) if holder[w] != w)
    return WirePlan(list(virt_of_phys), list(holder), logical, physical, True, busy)
