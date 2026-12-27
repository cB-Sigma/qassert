"""Exact simulation of Clifford+T+``pi/2**k`` circuits in ``Z[1/2][zeta_N]`` (see :mod:`qassert.core._cyclo`).

Three steps:

1. :func:`compile_circuit` turns a :class:`qassert.core._sim.Prepared` into a
   list of :class:`ExactGate` (controls, targets and a small matrix whose
   entries are exact sums of roots of unity over powers of two). A circuit
   that cannot be expressed that way raises :class:`Declined` with the reason.
   Next to each matrix it records the gate as the certificate format writes
   it (``Program.lowered``: native name, controls with values, each angle as
   ``[m, k, float bits]``; see docs/certificates.md), so that a certificate
   holds the circuit that was simulated.
2. :func:`run` applies the gates to an integer coefficient array.
3. The result is ``(coefficients, exponent)``: amplitude ``x`` is
   ``2**-exponent * sum_j coefficients[x, j] * zeta**j``.

How an operation is read (never by its name alone):

* Its *class* decides. A Qiskit standard gate (the class that owns the name:
  ``HGate``, ``RZGate``, ...; :func:`qassert.core._sim.is_standard_gate`) with a
  matrix written out below is applied from that matrix. Standard controlled
  gates (``CXGate``, ``CCXGate``, ``CRZGate``, ``MCXGate``, open controls, ...)
  are their base gate under controls.
* Any other standard gate, any gate without a matrix of its own (a
  user-defined gate, ``qc.to_gate()``, a gate from an OpenQASM file) and
  ``QFTGate`` are expanded through their
  ``definition``, global phase included. A user-defined gate that is merely *called* ``h`` or ``cx``
  goes this way too: its own definition is used, never the standard gate.
* A gate that is defined by a floating-point matrix and is not a standard gate
  (``UnitaryGate``, a custom class with ``__array__``, a library gate that
  carries a matrix such as ``PauliGate`` or ``PermutationGate``) is declined:
  its entries are floats, and nothing exact can be said about it.

Angles are floats in Qiskit. Each one is read as ``pi m / 2**k`` by
:func:`qassert.core._cyclo.recognise_angle` or the circuit is declined; every
angle read that way (other than an exact 0) is recorded in
``Program.interpretations``. A gate angle must be within 8 units in the last
place of itself; a global phase (of the circuit or of a definition), which
Qiskit keeps modulo ``2 pi`` in floating point, within 8 units in the last
place of ``2 pi`` (7.1e-15). An angle so large that this tolerance is more
than ``2**-20`` of the grid spacing (``|theta| >= 2**21`` at ``k <= 10``) is
not read at all.

Integer overflow: the coefficient array is ``int64`` while a bound on the
largest coefficient proves that the next gate cannot overflow, and an array of
Python integers from then on.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Sequence

import numpy as np

from qassert.core import _cyclo, _sim
from qassert.core._sim import Prepared

__all__ = ["Declined", "ExactGate", "Program", "Sym", "compile_circuit", "run", "native_matrix"]

#: int64 coefficients are used while they are provably below this in magnitude.
_INT64_SAFE = 1 << 62
#: Nesting depth of gate definitions that is followed.
_MAX_DEPTH = 64


class Declined(Exception):
    """The circuit is outside what the exact simulator can represent."""


# --------------------------------------------------------------------------- symbolic entries


class Sym:
    """A finite sum ``sum_t c_t exp(2 pi i t)`` with rational turns ``t`` and rational coefficients.

    Used to write gate matrices before the ring order is known. Turns are kept
    in ``[0, 1/2)`` (``exp(2 pi i (t + 1/2)) = -exp(2 pi i t)``).
    """

    __slots__ = ("terms",)

    def __init__(self, terms: dict[Fraction, Fraction] | None = None) -> None:
        clean: dict[Fraction, Fraction] = {}
        for turn, coefficient in (terms or {}).items():
            turn = Fraction(turn) % 1
            coefficient = Fraction(coefficient)
            if turn >= Fraction(1, 2):
                turn -= Fraction(1, 2)
                coefficient = -coefficient
            total = clean.get(turn, Fraction(0)) + coefficient
            if total:
                clean[turn] = total
            else:
                clean.pop(turn, None)
        self.terms = clean

    @classmethod
    def exp(cls, turn: Any) -> "Sym":
        """``exp(2 pi i * turn)``."""
        return cls({Fraction(turn): Fraction(1)})

    @classmethod
    def const(cls, value: Any) -> "Sym":
        return cls({Fraction(0): Fraction(value)})

    def __add__(self, other: "Sym") -> "Sym":
        out = dict(self.terms)
        for turn, coefficient in other.terms.items():
            out[turn] = out.get(turn, Fraction(0)) + coefficient
        return Sym(out)

    def __neg__(self) -> "Sym":
        return Sym({t: -c for t, c in self.terms.items()})

    def __sub__(self, other: "Sym") -> "Sym":
        return self + (-other)

    def __mul__(self, other: Any) -> "Sym":
        if not isinstance(other, Sym):
            return Sym({t: c * Fraction(other) for t, c in self.terms.items()})
        out: dict[Fraction, Fraction] = {}
        for t1, c1 in self.terms.items():
            for t2, c2 in other.terms.items():
                turn = (t1 + t2) % 1
                sign = 1
                if turn >= Fraction(1, 2):
                    turn -= Fraction(1, 2)
                    sign = -1
                out[turn] = out.get(turn, Fraction(0)) + sign * c1 * c2
        return Sym(out)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> "Sym":
        return self * Fraction(1, other)

    def is_zero(self) -> bool:
        """True when the sum has no term (sufficient, not necessary: see :meth:`coefficients`)."""
        return not self.terms

    def order(self) -> int:
        """Smallest power of two ``N >= 4`` such that every term is a power of ``zeta_N`` up to sign."""
        need = 4
        for turn in self.terms:
            den = turn.denominator
            if den & (den - 1):
                raise Declined(f"exp(2 pi i * {turn}) is not a root of unity of two-power order")
            need = max(need, den)
        return need

    def exponent(self) -> int:
        """Smallest ``e`` such that every coefficient times ``2**e`` is an integer."""
        need = 0
        for coefficient in self.terms.values():
            den = coefficient.denominator
            if den & (den - 1):
                raise Declined(f"coefficient {coefficient} is not a dyadic rational")
            need = max(need, den.bit_length() - 1)
        return need

    def coefficients(self, order: int, exponent: int) -> list[int]:
        """Integer coefficient vector of ``2**exponent * self`` in ``Z[zeta_order]``."""
        scale = 2**exponent
        terms = []
        for turn, coefficient in self.terms.items():
            scaled = coefficient * scale
            if scaled.denominator != 1:
                raise ValueError("exponent too small for this element")
            terms.append((turn, scaled.numerator))
        return _cyclo.terms_to_coefficients(terms, order)


ONE = Sym.const(1)
ZERO = Sym()
IMAG = Sym.exp(Fraction(1, 4))
#: 1/sqrt(2) = cos(pi/4) = (zeta_8 + zeta_8**-1) / 2
RSQRT2 = (Sym.exp(Fraction(1, 8)) + Sym.exp(Fraction(-1, 8))) / 2


def _phase(turn: Fraction) -> Sym:
    """``exp(i theta)`` for ``theta = 2 pi turn``."""
    return Sym.exp(turn)


def _cos_half(turn: Fraction) -> Sym:
    """``cos(theta / 2)`` for ``theta = 2 pi turn``."""
    return (Sym.exp(turn / 2) + Sym.exp(-turn / 2)) / 2


def _sin_half(turn: Fraction) -> Sym:
    """``sin(theta / 2) = cos(theta / 2 - pi / 2)`` for ``theta = 2 pi turn``."""
    quarter = Fraction(1, 4)
    return (Sym.exp(turn / 2 - quarter) + Sym.exp(quarter - turn / 2)) / 2


def _u(theta: Fraction, phi: Fraction, lam: Fraction) -> list[list[Sym]]:
    c, s = _cos_half(theta), _sin_half(theta)
    return [[c, -(_phase(lam) * s)], [_phase(phi) * s, _phase(phi + lam) * c]]


def _diag(*entries: Sym) -> list[list[Sym]]:
    size = len(entries)
    return [[entries[r] if r == c else ZERO for c in range(size)] for r in range(size)]


def _rx(theta: Fraction) -> list[list[Sym]]:
    c, s = _cos_half(theta), _sin_half(theta)
    return [[c, -(IMAG * s)], [-(IMAG * s), c]]


def _ry(theta: Fraction) -> list[list[Sym]]:
    c, s = _cos_half(theta), _sin_half(theta)
    return [[c, -s], [s, c]]


def _r(theta: Fraction, phi: Fraction) -> list[list[Sym]]:
    c, s = _cos_half(theta), _sin_half(theta)
    return [[c, -(IMAG * _phase(-phi) * s)], [-(IMAG * _phase(phi) * s), c]]


_HALF_PLUS = (ONE + IMAG) / 2
_HALF_MINUS = (ONE - IMAG) / 2
_QUARTER_TURN = Fraction(1, 4)  # theta = pi / 2

#: name -> (number of angle parameters, matrix builder). Index bit j of a matrix is the gate's qubit j.
_BUILDERS: dict[str, tuple[int, Any]] = {
    "id": (0, lambda: _diag(ONE, ONE)),
    "x": (0, lambda: [[ZERO, ONE], [ONE, ZERO]]),
    "y": (0, lambda: [[ZERO, -IMAG], [IMAG, ZERO]]),
    "z": (0, lambda: _diag(ONE, -ONE)),
    "h": (0, lambda: [[RSQRT2, RSQRT2], [RSQRT2, -RSQRT2]]),
    "s": (0, lambda: _diag(ONE, IMAG)),
    "sdg": (0, lambda: _diag(ONE, -IMAG)),
    "t": (0, lambda: _diag(ONE, Sym.exp(Fraction(1, 8)))),
    "tdg": (0, lambda: _diag(ONE, Sym.exp(Fraction(-1, 8)))),
    "sx": (0, lambda: [[_HALF_PLUS, _HALF_MINUS], [_HALF_MINUS, _HALF_PLUS]]),
    "sxdg": (0, lambda: [[_HALF_MINUS, _HALF_PLUS], [_HALF_PLUS, _HALF_MINUS]]),
    "p": (1, lambda lam: _diag(ONE, _phase(lam))),
    "u1": (1, lambda lam: _diag(ONE, _phase(lam))),
    "rz": (1, lambda theta: _diag(_phase(-theta / 2), _phase(theta / 2))),
    "rx": (1, _rx),
    "ry": (1, _ry),
    "r": (2, _r),
    "u": (3, _u),
    "u3": (3, _u),
    "u2": (2, lambda phi, lam: _u(_QUARTER_TURN, phi, lam)),
    "swap": (0, lambda: [[ONE, ZERO, ZERO, ZERO], [ZERO, ZERO, ONE, ZERO], [ZERO, ONE, ZERO, ZERO],
                         [ZERO, ZERO, ZERO, ONE]]),
    "iswap": (0, lambda: [[ONE, ZERO, ZERO, ZERO], [ZERO, ZERO, IMAG, ZERO], [ZERO, IMAG, ZERO, ZERO],
                          [ZERO, ZERO, ZERO, ONE]]),
    "rzz": (1, lambda theta: _diag(_phase(-theta / 2), _phase(theta / 2), _phase(theta / 2), _phase(-theta / 2))),
    "global_phase": (1, lambda theta: [[_phase(theta)]]),
}


#: Native names that the certificate vocabulary spells differently.
_SPEC_NAMES = {"u1": "p", "u3": "u"}


def float_bits(value: float) -> str:
    """The IEEE 754 binary64 bit pattern of ``value`` as 16 hex digits, most significant first."""
    return struct.pack(">d", value).hex()


def native_matrix(name: str, turns: Sequence[Fraction] = ()) -> list[list[Sym]]:
    """Exact matrix of native gate ``name``; each angle is given in turns (``theta / 2 pi``)."""
    count, builder = _BUILDERS[name]
    if len(turns) != count:
        raise Declined(f"gate '{name}' takes {count} angle(s), got {len(turns)}")
    return builder(*turns)


# --------------------------------------------------------------------------- class tables

_tables: tuple[dict[Any, str], frozenset[Any], Any, frozenset[Any]] | None = None


def _class_tables() -> tuple[dict[Any, str], frozenset[Any], Any, frozenset[Any]]:
    """``({class: native name}, {controlled classes read as "base gate under controls"}, CUGate,
    {library classes read through their definition although they have a matrix})``."""
    global _tables
    if _tables is None:
        import warnings

        import qiskit.circuit.library as lib

        native = {
            lib.IGate: "id", lib.XGate: "x", lib.YGate: "y", lib.ZGate: "z", lib.HGate: "h", lib.SGate: "s",
            lib.SdgGate: "sdg", lib.TGate: "t", lib.TdgGate: "tdg", lib.SXGate: "sx", lib.SXdgGate: "sxdg",
            lib.PhaseGate: "p", lib.U1Gate: "u1", lib.RZGate: "rz", lib.RXGate: "rx", lib.RYGate: "ry",
            lib.RGate: "r", lib.UGate: "u", lib.U3Gate: "u3", lib.U2Gate: "u2", lib.SwapGate: "swap",
            lib.iSwapGate: "iswap", lib.RZZGate: "rzz", lib.GlobalPhaseGate: "global_phase",
        }
        names = (
            "CXGate", "CYGate", "CZGate", "CHGate", "CSGate", "CSdgGate", "CSXGate", "CPhaseGate", "CU1Gate",
            "CU3Gate", "CRXGate", "CRYGate", "CRZGate", "CCXGate", "CCZGate", "CSwapGate", "C3XGate", "C4XGate",
            "C3SXGate", "MCXGate", "MCPhaseGate", "MCU1Gate",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            controlled = frozenset(cls for cls in (getattr(lib, n, None) for n in names) if cls is not None)
        # library gates that carry a (float) matrix as a convenience but are *defined* by an exact circuit
        by_definition = frozenset(cls for cls in (getattr(lib, n, None) for n in ("QFTGate",)) if cls is not None)
        _tables = (native, controlled, lib.CUGate, by_definition)
    return _tables


# --------------------------------------------------------------------------- compiled form


@dataclass(frozen=True)
class ExactGate:
    """``matrix`` on ``targets`` (index bit j is ``targets[j]``), applied where every control has its value."""

    controls: tuple[tuple[int, int], ...]
    targets: tuple[int, ...]
    matrix: tuple[tuple[Sym, ...], ...]


@dataclass
class Program:
    """A compiled circuit: exact gates in order, the ring order they need, and the angles that were read."""

    num_qubits: int
    gates: list[ExactGate] = field(default_factory=list)
    order: int = 8
    interpretations: list[dict[str, Any]] = field(default_factory=list)
    #: The same circuit as a plain gate list in the vocabulary of the certificate format
    #: (docs/certificates.md, section 4): ``{"g": name, "q": targets, "c": [[qubit, value], ...],
    #: "a": [[m, k, float bits], ...]}``. It is written next to ``gates`` by the same code path and
    #: does no arithmetic; nothing in the simulation reads it.
    lowered: list[dict[str, Any]] = field(default_factory=list)
    #: The ``max_k`` the angles were read under.
    max_k: int = 0


class _Compiler:
    def __init__(self, num_qubits: int, max_k: int, label: str | None) -> None:
        self.program = Program(num_qubits, max_k=max_k)
        self.max_k = max_k
        self.label = label

    # ---- angles

    def turn(self, value: Any, *, index: int | None, path: str, qubits: Sequence[int], parameter: Any) -> Fraction:
        """The angle ``value`` in turns (``theta / 2 pi``), read as ``pi m / 2**k`` or declined."""
        return self.read(value, index=index, path=path, qubits=qubits, parameter=parameter)[0]

    def read(self, value: Any, *, index: int | None, path: str, qubits: Sequence[int],
             parameter: Any) -> tuple[Fraction, list[Any]]:
        """Like :meth:`turn`, and the angle as the certificate format writes it: ``[m, k, float64 bits]``."""
        is_phase = parameter == "global_phase"
        found = _cyclo.recognise_angle(value, self.max_k, scale=2 * math.pi if is_phase else 0.0)
        where = f"{path}" + (f" at instruction {index}" if index is not None and index >= 0 else "")
        if found is None:
            try:
                shown = repr(float(value))
            except (TypeError, ValueError):
                shown = repr(value)
                raise Declined(
                    f"parameter {parameter} of {where} is {shown}, not a number (symbolic angles are not supported)"
                ) from None
            if math.isfinite(float(value)) and _cyclo.angle_too_coarse(
                float(value), self.max_k, scale=2 * math.pi if is_phase else 0.0
            ):
                raise Declined(
                    f"angle {shown} of {where} is too large to be read as pi*m/2^k with k <= {self.max_k}: "
                    f"{_cyclo.ANGLE_TOLERANCE_ULPS} units in the last place of it are not negligible against "
                    f"pi/2^{self.max_k}"
                )
            raise Declined(
                f"angle {shown} of {where} is not pi*m/2^k with k <= {self.max_k} to within "
                f"{_cyclo.ANGLE_TOLERANCE_ULPS} units in the last place"
                + (" of 2*pi" if is_phase else "")
            )
        m, k = found
        if float(value) != 0.0:
            record: dict[str, Any] = {
                "gate": path,
                "qubits": [int(q) for q in qubits],
                "parameter": parameter,
                "value": float(value),
                "value_repr": repr(float(value)),
                "interpreted_as": _cyclo.angle_text(m, k),
                "m": m,
                "k": k,
            }
            if index is not None and index >= 0:
                record["instruction"] = int(index)
            if self.label is not None:
                record["circuit"] = self.label
            self.program.interpretations.append(record)
        return Fraction(m, 2 ** (k + 1)), [m, k, float_bits(float(value))]

    def lower(self, name: str, controls: tuple[tuple[int, int], ...], targets: Sequence[int],
              angles: Sequence[Sequence[Any]] = ()) -> None:
        """Record one gate of the certificate vocabulary (controls sorted by qubit)."""
        gate: dict[str, Any] = {"g": name, "q": [int(q) for q in targets]}
        if controls:
            gate["c"] = [[int(q), int(v)] for q, v in sorted(controls)]
        if angles:
            gate["a"] = [list(angle) for angle in angles]
        self.program.lowered.append(gate)

    def lower_phase(self, value: Any, angle: Sequence[Any], controls: tuple[tuple[int, int], ...]) -> None:
        """Record a global phase (of the circuit, a definition or a CU gate) unless its float is exactly 0.

        A phase whose float is not zero but was read as 0 is recorded as ``[0, 0, f]``: the distance
        between the circuit as read and the circuit with its floats has to count it.
        """
        if float(value) != 0.0:
            self.lower("gphase", controls, (), [angle])

    # ---- gates

    def emit(self, controls: tuple[tuple[int, int], ...], targets: Sequence[int], matrix: list[list[Sym]]) -> None:
        targets = tuple(int(q) for q in targets)
        used = [q for q, _ in controls] + list(targets)
        if len(set(used)) != len(used):
            raise Declined("an operation uses the same qubit twice")
        if len(matrix) != 2 ** len(targets):
            raise Declined("internal: gate matrix does not match its qubits")
        for row in matrix:
            for entry in row:
                self.program.order = max(self.program.order, entry.order())
        self.program.gates.append(ExactGate(tuple(controls), targets, tuple(tuple(row) for row in matrix)))

    def add(self, operation: Any, qubits: Sequence[int], controls: tuple[tuple[int, int], ...], index: int,
            path: str, depth: int) -> None:
        from qiskit import QuantumCircuit
        from qiskit.circuit import Barrier, ControlFlowOp, ControlledGate, Delay

        name = str(getattr(operation, "name", "?"))
        here = name if not path else f"{path} > {name}"
        if isinstance(operation, (Barrier, Delay)):
            return
        if name in ("measure", "reset") or isinstance(operation, ControlFlowOp):
            raise Declined(f"operation '{here}' is not unitary")
        if depth > _MAX_DEPTH:
            raise Declined(f"gate definitions are nested more than {_MAX_DEPTH} deep at '{here}'")
        if len(qubits) != int(getattr(operation, "num_qubits", len(qubits))):
            raise Declined(f"operation '{here}' is applied to the wrong number of qubits")
        native, controlled, cu_class, by_definition = _class_tables()
        cls = getattr(operation, "base_class", type(operation))
        params = list(getattr(operation, "params", []) or [])

        def read(values: Sequence[Any]) -> tuple[list[Fraction], list[list[Any]]]:
            pairs = [
                self.read(v, index=index, path=here, qubits=qubits, parameter=i) for i, v in enumerate(values)
            ]
            return [turn for turn, _ in pairs], [angle for _, angle in pairs]

        # 1. a standard gate with a matrix written out here (decided by class; the name must agree)
        if cls in native and _sim.is_standard_gate(operation):
            turns, angles = read(params)
            self.emit(controls, qubits, native_matrix(native[cls], turns))
            spec = native[cls]
            if spec == "id":
                pass  # the identity is not written
            elif spec == "u2":
                self.lower("u", controls, qubits, [[1, 1]] + angles)  # u2(phi, lam) = u(pi/2, phi, lam)
            elif spec == "global_phase":
                self.lower("gphase", controls, (), angles)
            else:
                self.lower(_SPEC_NAMES.get(spec, spec), controls, qubits, angles)
            return
        # 2. a standard controlled gate: its base gate under controls (open controls included)
        if (cls in controlled or cls is cu_class) and isinstance(operation, ControlledGate):
            count = int(operation.num_ctrl_qubits)
            base = operation.base_gate
            state = int(operation.ctrl_state)
            if base is not None and count + int(base.num_qubits) == len(qubits) and 0 <= state < 2**count:
                inner = controls + tuple((int(qubits[i]), (state >> i) & 1) for i in range(count))
                rest = list(qubits[count:])
                if cls is cu_class:
                    # CUGate(theta, phi, lam, gamma) is controlled e^{i gamma} U(theta, phi, lam);
                    # its base gate does not carry gamma
                    if len(params) != 4:
                        raise Declined(f"gate '{here}' does not have the four parameters of a CU gate")
                    (theta, phi, lam, gamma), angles = read(params)
                    phase = _phase(gamma)
                    self.emit(inner, rest, [[phase * entry for entry in row] for row in _u(theta, phi, lam)])
                    self.lower("u", inner, rest, angles[:3])
                    # always written, also for gamma = 0: the OpenQASM 2 statement `cu` lowers to exactly
                    # these two gates (docs/certificates.md 22.3), and a program text can be the source
                    # of a gate list only if the list is that lowering, gate for gate
                    self.lower("gphase", inner, (), [angles[3]])
                else:
                    self.add(base, rest, inner, index, here, depth + 1)
                return
        # 3. a matrix that is not a standard gate's: floating point, nothing exact can be said
        if hasattr(operation, "__array__") and not _sim.is_standard_gate(operation) and cls not in by_definition:
            raise Declined(
                f"gate '{here}' is defined by a floating-point matrix (class {type(operation).__name__}), "
                "not by exact gates"
            )
        # 4. everything else: its definition
        try:
            definition = getattr(operation, "definition", None)
        except Exception as exc:  # noqa: BLE001 - no usable definition
            raise Declined(f"gate '{here}' has no usable definition ({type(exc).__name__})") from exc
        if not isinstance(definition, QuantumCircuit):
            raise Declined(f"gate '{here}' has no gate-level definition")
        if definition.num_qubits != len(qubits) or definition.num_clbits or getattr(definition, "parameters", None):
            raise Declined(f"the definition of gate '{here}' cannot be expanded exactly")
        position = {q: j for j, q in enumerate(definition.qubits)}
        for sub in definition.data:
            if sub.clbits:
                raise Declined(f"the definition of '{here}' uses classical bits")
            self.add(sub.operation, [qubits[position[q]] for q in sub.qubits], controls, index, here, depth + 1)
        phase = definition.global_phase
        turn, angle = self.read(phase, index=index, path=here, qubits=qubits, parameter="global_phase")
        if turn:
            self.emit(controls, (), [[_phase(turn)]])
        self.lower_phase(phase, angle, controls)


def compile_circuit(prepared: Prepared, max_k: int, label: str | None = None) -> Program:
    """Compile ``prepared`` (unitary operations only) or raise :class:`Declined`.

    ``label`` is recorded with every interpreted angle (``"circuit"``,
    ``"target"``, ``"a"``, ``"b"``).
    """
    if prepared.unsupported is not None:
        raise Declined(prepared.unsupported.reason)
    compiler = _Compiler(prepared.num_qubits, max_k, label)
    for op in prepared.ops:
        for q in op.qubits:
            if not 0 <= int(q) < prepared.num_qubits:
                raise Declined("an operation acts on a qubit outside the circuit")
        compiler.add(op.operation, list(op.qubits), (), op.index, "", 0)
    turn, angle = compiler.read(
        prepared.global_phase, index=None, path="global phase of the circuit", qubits=[], parameter="global_phase"
    )
    if turn:
        compiler.emit((), (), [[_phase(turn)]])
    compiler.lower_phase(prepared.global_phase, angle, ())
    return compiler.program


# --------------------------------------------------------------------------- lifted gates


@dataclass(frozen=True)
class _Lifted:
    """A gate matrix as integers at a fixed ring order: ``matrix = 2**-exponent * entries``."""

    #: rows[r] = [(column, [(shift j, integer coefficient), ...]), ...] for the non-zero entries
    rows: tuple[tuple[tuple[int, tuple[tuple[int, int], ...]], ...], ...]
    exponent: int
    #: largest sum over a row of |coefficients|: one application multiplies the largest magnitude by at most this
    growth: int
    #: rows that are exactly "1 on the diagonal, 0 elsewhere" (nothing to compute when exponent == 0)
    identity_rows: frozenset[int]


def _lift_gate(gate: ExactGate, order: int) -> _Lifted:
    exponent = max((entry.exponent() for row in gate.matrix for entry in row), default=0)
    rows = []
    growth = 1
    identity = set()
    for r, row in enumerate(gate.matrix):
        out = []
        weight = 0
        for c, entry in enumerate(row):
            coefficients = entry.coefficients(order, exponent)
            terms = tuple((j, v) for j, v in enumerate(coefficients) if v)
            if terms:
                out.append((c, terms))
                weight += sum(abs(v) for _, v in terms)
        if len(out) == 1 and out[0] == (r, ((0, 1),)):
            identity.add(r)
        rows.append(tuple(out))
        growth = max(growth, weight)
    return _Lifted(tuple(rows), exponent, growth, frozenset(identity))


# --------------------------------------------------------------------------- kernel


class _State:
    """Coefficient array ``a`` (leading axis: ``2**n`` basis states) with value ``a / 2**exponent``."""

    def __init__(self, a: np.ndarray, num_qubits: int, exponent: int = 0) -> None:
        self.a = a
        self.n = num_qubits
        self.exponent = exponent
        self.bound = self._largest() if a.dtype != object else None  # None: Python integers, no limit

    def _largest(self) -> int:
        return int(np.abs(self.a).max()) if self.a.size else 0

    def _make_room(self, factor: int) -> None:
        """Switch to Python integers unless ``factor`` times the largest coefficient is provably safe."""
        if self.bound is None:
            return
        if self.bound * factor >= _INT64_SAFE:
            self.bound = self._largest()  # the running bound is an over-estimate: measure
            if self.bound * factor >= _INT64_SAFE:
                self.a = self.a.astype(object)
                self.bound = None
                return
        self.bound *= factor

    def apply(self, gate: ExactGate, lifted: _Lifted) -> None:
        n = self.n
        a = self.a
        d = a.shape[-1]
        self._make_room(max(lifted.growth, 2**lifted.exponent))
        a = self.a
        tensor = a.reshape((2,) * n + a.shape[1:])
        base: list[Any] = [slice(None)] * n
        for q, value in gate.controls:
            base[n - 1 - q] = int(value)
        k = len(gate.targets)
        blocks = []
        for b in range(2**k):
            index = list(base)
            for j, q in enumerate(gate.targets):
                index[n - 1 - q] = (b >> j) & 1
            blocks.append(tuple(index))
        old = [tensor[index] for index in blocks]  # views
        new: dict[int, np.ndarray] = {}
        for r, row in enumerate(lifted.rows):
            if r in lifted.identity_rows and lifted.exponent == 0:
                continue
            acc = np.zeros_like(old[r])
            for c, terms in row:
                source = old[c]
                for j, coefficient in terms:
                    if j == 0:
                        acc += coefficient * source
                    else:
                        acc[..., j:] += coefficient * source[..., : d - j]
                        acc[..., :j] -= coefficient * source[..., d - j :]
            new[r] = acc
        if lifted.exponent and gate.controls:
            # the part of the state the controls leave alone keeps its value: (2**e * a) / 2**(E + e)
            a *= 2**lifted.exponent
        for r, value in new.items():
            tensor[blocks[r]] = value
        if lifted.exponent:
            self.exponent += lifted.exponent
            self.reduce()

    def reduce(self) -> None:
        """Cancel common factors of two between the coefficients and the denominator."""
        a = self.a
        while self.exponent > 0:
            if a.dtype == object:
                if np.any(a % 2):
                    break
                a //= 2
            else:
                if np.any(a & 1):
                    break
                a >>= 1
                if self.bound is not None:
                    self.bound = (self.bound + 1) // 2
            self.exponent -= 1


def run(program: Program, *, columns: bool = False, initial: tuple[np.ndarray, int, int] | None = None,
        order: int | None = None) -> tuple[np.ndarray, int, int]:
    """Run ``program``: returns ``(coefficients, order, exponent)``.

    ``columns=False``: the final state from ``|0...0>``, shape ``(2**n, d)``, or
    from ``initial = (coefficients, order, exponent)``. ``columns=True``: the
    unitary, shape ``(2**n, 2**n, d)`` with rows as outputs.
    """
    n = program.num_qubits
    order = max(program.order, order or 4, initial[1] if initial is not None else 4)
    d = _cyclo.degree(order)
    dim = 2**n
    exponent = 0
    if columns:
        if initial is not None:
            raise ValueError("a unitary has no initial state")
        a = np.zeros((dim, dim, d), dtype=np.int64)
        a[np.arange(dim), np.arange(dim), 0] = 1
    elif initial is None:
        a = np.zeros((dim, d), dtype=np.int64)
        a[0, 0] = 1
    else:
        start, start_order, exponent = initial
        a = _cyclo.lift(np.array(start), start_order, order)
        if a.shape != (dim, d):
            raise ValueError(f"initial state has shape {a.shape[:-1]}, expected ({dim},)")
        if a.dtype != object:
            a = a.astype(np.int64)
    state = _State(np.ascontiguousarray(a), n, int(exponent))
    cache: dict[int, _Lifted] = {}
    for gate in program.gates:
        key = id(gate.matrix)
        lifted = cache.get(key)
        if lifted is None:
            lifted = cache[key] = _lift_gate(gate, order)
        state.apply(gate, lifted)
    state.reduce()
    return state.a, order, state.exponent


def estimate_size(program: Program) -> tuple[int, int]:
    """``(order, d)`` the program needs."""
    return program.order, _cyclo.degree(program.order)


def gate_weight(program: Program) -> float:
    """Rough number of coefficient updates per basis state (for cost estimates)."""
    return float(sum(2 ** len(g.targets) * 2 for g in program.gates) + 1)
