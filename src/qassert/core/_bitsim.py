"""Bit-sliced simulation of *monomial* circuits on computational-basis inputs.

A gate is monomial when its matrix has exactly one non-zero entry, of modulus
1, in every column: it maps every basis state to one basis state times a
phase. X, CX, CCX, MCX, SWAP and CSWAP (the classical reversible gates) are
monomial with all phases equal to 1; Z, S, T, P, CZ, CP, RZ, Y, ... are
monomial with phases. A circuit of monomial gates is monomial, so its action
on a basis input is one bitstring and one phase, and many inputs can be
simulated at once: wire ``q`` is a bit-vector with one bit per input (packed,
``numpy.packbits(..., bitorder="little")``), a Toffoli is ``t ^= c1 & c2`` on
whole vectors, and the phases are one float per input. The cost of a gate is
linear in the number of inputs and independent of the width of the circuit.

How an operation is read (the same rule as the dense kernel,
``_sim.apply_operation``, so that both simulate the same circuit):

* up to 3 qubits: the matrix ``Operator(operation)``, which must be monomial
  with exact zeros elsewhere;
* ``MCXGate`` / ``C3XGate`` / ``C4XGate`` / ``MCPhaseGate`` objects (by class,
  never by name; the ancilla-using variants are other classes): an X or a
  phase under their controls, open controls (``ctrl_state``) included;
* 4 to 12 qubits with a matrix of its own (``to_matrix``): that matrix, when
  it is monomial and the gate has at most 6 qubits;
* anything else: its ``definition``, operation by operation.

Anything that does not fit raises :class:`NotMonomial`; the caller then uses
an engine. No gate is ever approximated: a matrix with a non-zero entry of
1e-300 off the permutation pattern is not monomial.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ControlFlowOp

from qassert.core import _sim
from qassert.core._sim import Prepared

#: A non-zero matrix entry must have modulus 1 to within this (it is then treated as a pure phase).
MODULUS_TOLERANCE = 1e-14
#: Largest gate whose own matrix is examined entry by entry.
MAX_MATRIX_QUBITS = 6
#: Nesting depth of definitions.
MAX_DEPTH = 32


class NotMonomial(Exception):
    """The circuit has an operation that is not a permutation of basis states times phases."""

    def __init__(self, reason: str, index: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.index = index


@dataclass(frozen=True)
class MonoOp:
    """``targets`` are permuted by ``perm`` (column ``m`` -> row ``perm[m]``, bit ``j`` on
    ``targets[j]``) and multiplied by ``exp(i angles[m])``, where every control ``controls[i]`` has
    the value of bit ``i`` of ``ctrl_state``."""

    controls: tuple[int, ...]
    ctrl_state: int
    targets: tuple[int, ...]
    perm: tuple[int, ...]
    angles: tuple[float, ...] | None  # None: every phase is exactly 1
    index: int


@dataclass
class Program:
    num_qubits: int
    ops: list[MonoOp] = field(default_factory=list)
    #: constant phase angle (the circuit's global phase and those of expanded definitions)
    gamma: float = 0.0
    has_phases: bool = False

    def touched(self) -> set[int]:
        return {q for op in self.ops for q in op.controls + op.targets}


def monomial(mat: Any) -> tuple[tuple[int, ...], tuple[float, ...] | None] | None:
    """``(perm, angles)`` of a monomial matrix (``angles`` None when every entry is exactly 1), else None."""
    mat = np.asarray(mat)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] == 0:
        return None
    dim = mat.shape[0]
    if not np.all(np.isfinite(mat)):
        return None
    nonzero = mat != 0
    if not np.all(nonzero.sum(axis=0) == 1) or not np.all(nonzero.sum(axis=1) == 1):
        return None
    rows = nonzero.argmax(axis=0)
    values = mat[rows, np.arange(dim)].astype(complex)
    if np.any(np.abs(np.abs(values) - 1.0) > MODULUS_TOLERANCE):
        return None
    perm = tuple(int(r) for r in rows)
    if all(v == 1 for v in values):
        return perm, None
    return perm, tuple(0.0 if v == 1 else math.atan2(v.imag, v.real) for v in values)


_structural: dict[Any, str] | None = None


def _structural_classes() -> dict[Any, str]:
    global _structural
    if _structural is None:
        from qiskit.circuit.library import C3XGate, C4XGate, MCPhaseGate, MCXGate

        _structural = {MCXGate: "x", C3XGate: "x", C4XGate: "x", MCPhaseGate: "p"}
    return _structural


class _Compiler:
    def __init__(self, num_qubits: int) -> None:
        self.program = Program(num_qubits)
        self._cache: dict[Any, Any] = {}

    def _small_matrix(self, operation: Any) -> Any:
        """``monomial(Operator(operation))`` for an operation on at most 3 qubits (cached for library gates)."""
        key = None
        cls = getattr(operation, "base_class", type(operation))
        if str(getattr(cls, "__module__", "")).startswith("qiskit.circuit.library.standard_gates"):
            try:
                key = (cls, int(operation.num_qubits), getattr(operation, "ctrl_state", None),
                       tuple(float(p) for p in operation.params))
            except Exception:  # noqa: BLE001 - a parameter that is not a number: no caching
                key = None
        if key is not None and key in self._cache:
            return self._cache[key]
        mat = _sim.op_matrix(operation)
        result = None if mat is None else monomial(mat)
        if key is not None:
            self._cache[key] = result
        return result

    def add(self, operation: Any, qubits: Sequence[int], index: int, depth: int = 0) -> None:
        k = len(qubits)
        name = str(getattr(operation, "name", "?"))
        if len(set(qubits)) != k:
            raise NotMonomial(f"operation '{name}' at instruction {index} repeats a qubit", index)
        if k <= 3:
            found = self._small_matrix(operation)
            if found is None:
                raise NotMonomial(
                    f"operation '{name}' at instruction {index} is not a permutation of basis states with phases",
                    index,
                )
            self._emit((), 0, tuple(qubits), found[0], found[1], index)
            return
        cls = getattr(operation, "base_class", type(operation))
        kind = _structural_classes().get(cls)
        if kind is not None:
            try:
                controls = int(operation.num_ctrl_qubits)
                state = int(operation.ctrl_state)
            except Exception:  # noqa: BLE001
                controls = -1
                state = 0
            if controls == k - 1 and 0 <= state < 2**controls:
                angles: tuple[float, ...] | None = None
                perm: tuple[int, ...] = (1, 0)
                if kind == "p":
                    try:
                        lam = float(operation.params[0])
                    except Exception:  # noqa: BLE001
                        raise NotMonomial(f"operation '{name}' at instruction {index} has no numeric angle", index)
                    if not math.isfinite(lam):
                        raise NotMonomial(f"operation '{name}' at instruction {index} has a non-finite angle", index)
                    perm = (0, 1)
                    angles = None if lam == 0 else (0.0, lam)
                self._emit(tuple(qubits[:controls]), state, (qubits[controls],), perm, angles, index)
                return
        if k <= _sim.MAX_DENSE_GATE_QUBITS and hasattr(operation, "to_matrix"):
            try:
                mat = np.asarray(operation.to_matrix(), dtype=complex)
            except Exception:  # noqa: BLE001 - no matrix of its own: use the definition
                mat = None
            if mat is not None and mat.shape == (2**k, 2**k):
                found = monomial(mat) if k <= MAX_MATRIX_QUBITS else None
                if found is None:
                    raise NotMonomial(
                        f"operation '{name}' at instruction {index} is given by a {k}-qubit matrix that is not "
                        "(or is too large to be read as) a permutation with phases",
                        index,
                    )
                self._emit((), 0, tuple(qubits), found[0], found[1], index)
                return
        try:
            definition = getattr(operation, "definition", None)
        except Exception:  # noqa: BLE001
            definition = None
        if not isinstance(definition, QuantumCircuit) or definition.num_qubits != k or depth >= MAX_DEPTH:
            raise NotMonomial(f"operation '{name}' at instruction {index} has no usable definition", index)
        position = {q: j for j, q in enumerate(definition.qubits)}
        for sub in definition.data:
            op = sub.operation
            if op.name in ("barrier", "delay"):
                continue
            if sub.clbits or op.name in ("measure", "reset") or isinstance(op, ControlFlowOp):
                raise NotMonomial(f"operation '{name}' at instruction {index} is not unitary", index)
            self.add(op, [qubits[position[q]] for q in sub.qubits], index, depth + 1)
        phase = float(definition.global_phase)
        if not math.isfinite(phase):
            raise NotMonomial(f"operation '{name}' at instruction {index} has a non-finite global phase", index)
        self.program.gamma += phase

    def _emit(self, controls: tuple[int, ...], state: int, targets: tuple[int, ...], perm: tuple[int, ...],
              angles: tuple[float, ...] | None, index: int) -> None:
        program = self.program
        if not targets:  # a global phase gate
            if angles is not None:
                program.gamma += angles[0]
            return
        if angles is None and all(p == m for m, p in enumerate(perm)):
            return  # identity
        if angles is not None:
            program.has_phases = True
        program.ops.append(MonoOp(controls, state, targets, perm, angles, index))


def compile_circuit(prepared: Prepared) -> Program:
    """The monomial program of ``prepared``; raises :class:`NotMonomial`."""
    if prepared.unsupported is not None:
        raise NotMonomial(prepared.unsupported.reason, prepared.unsupported.index)
    compiler = _Compiler(prepared.num_qubits)
    for op in prepared.ops:
        compiler.add(op.operation, op.qubits, op.index)
    phase = float(prepared.global_phase)
    if not math.isfinite(phase):
        raise NotMonomial("the circuit has a non-finite global phase")
    compiler.program.gamma += phase
    return compiler.program


def run(program: Program, wires: dict[int, np.ndarray], count: int) -> np.ndarray | None:
    """Apply ``program`` to ``wires`` in place (``{qubit: packed bit-vector}`` over ``count`` inputs).

    Every qubit of ``program.touched()`` must be present. Returns the phase
    angle of every input (None when the program has no phases; the constant
    ``program.gamma`` is not included). Bits beyond ``count`` in the last byte
    are meaningless.
    """
    angles = np.zeros(count, dtype=float) if program.has_phases else None
    for op in program.ops:
        mask: np.ndarray | None = None
        for i, c in enumerate(op.controls):
            w = wires[c]
            if not (op.ctrl_state >> i) & 1:
                w = ~w
            mask = w if mask is None else mask & w
        targets = op.targets
        if op.angles is None and op.perm == (1, 0):  # X under controls
            t = targets[0]
            wires[t] = ~wires[t] if mask is None else wires[t] ^ mask
            continue
        k = len(targets)
        tw = [wires[t] for t in targets]
        flips: list[np.ndarray | None] = [None] * k
        for m, image in enumerate(op.perm):
            diff = image ^ m
            angle = 0.0 if op.angles is None else op.angles[m]
            if not diff and angle == 0.0:
                continue
            term = mask
            for j in range(k):
                w = tw[j] if (m >> j) & 1 else ~tw[j]
                term = w if term is None else term & w
            assert term is not None
            for j in range(k):
                if (diff >> j) & 1:
                    flips[j] = term if flips[j] is None else flips[j] | term
            if angle != 0.0:
                assert angles is not None
                selected = np.unpackbits(term, count=count, bitorder="little").view(bool)
                np.add(angles, angle, out=angles, where=selected)
        for j in range(k):
            if flips[j] is not None:
                wires[targets[j]] = tw[j] ^ flips[j]
    return angles
