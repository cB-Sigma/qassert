"""T-count, T-depth and the other non-Clifford counts of a circuit, as it is written.

Nothing here optimises, resynthesises or simulates: the numbers describe the
circuit after one fixed, documented expansion. They are exact counts of that
expansion, and therefore *upper bounds* on what the best Clifford+T
implementation of the same unitary needs, never the minimum.

Expansion
    Every instruction is expanded until only *leaf* gates are left. What a
    gate is, is decided by its class (a user-defined gate that is merely
    called ``t`` is expanded through its own definition), exactly as in the
    exact engine (:func:`qassert.core._sim.is_standard_gate`).

    Leaves:

    * Clifford gates: ``id x y z h s sdg sx sxdg cx cy cz swap iswap ecr dcx``;
    * ``t`` and ``tdg``: one T each;
    * one-angle rotations ``p u1 rz rx ry rzz rxx ryy rzx``: every one of them
      is ``rz(angle)`` up to Clifford gates, and is classified by its angle
      (below);
    * ``u`` / ``u3`` ``(theta, phi, lam) = rz(phi) ry(theta) rz(lam)`` and
      ``u2(phi, lam) = u(pi/2, phi, lam)`` (up to a global phase): three
      rotations, each classified by its angle. When ``theta`` is a multiple of
      ``pi`` the gate is diagonal or anti-diagonal and is one rotation, by
      ``phi + lam`` (``theta`` an even multiple of ``pi``) or ``phi - lam``
      (odd), the sum being taken exactly when both are multiples of ``pi/4``
      and in floating point otherwise;
    * ``measure``, ``reset``: no cost (they still occupy their qubit);
    * ``barrier``, ``delay``, ``global_phase``: ignored.

    Every other gate (``ccx``, ``cs``, ``ch``, ``cp``, ``crz``, ``cswap``,
    ``mcx``, ``r``, a gate made with ``to_gate()``, a ``UnitaryGate``, ...) is
    replaced by its Qiskit ``definition``, recursively. With Qiskit's
    definitions ``ccx``, ``ccz`` and ``cswap`` are 7 T, ``cs`` / ``csdg`` /
    ``csx`` 3 T, ``ch`` 2 T. An operation without a definition (an opaque
    gate), a control-flow operation and anything nested deeper than 64 levels
    is *unknown*.

Angles
    An angle is classified with the exact rule of
    :func:`qassert.core._cyclo.recognise_angle` on the grid ``pi/4`` (a float
    is read as ``pi*m/4`` only within 8 units in the last place; no other
    tolerance is used):

    * a multiple of ``pi/2``: the rotation is a Clifford gate;
    * an odd multiple of ``pi/4``: the rotation is one T gate up to Clifford
      gates, and counts 1 in ``t_count``;
    * any other number: a *rotation*. It is not in the Clifford+T gate set
      (``rz(pi/8)`` is not either: it has no exact ancilla-free Clifford+T
      implementation) and is counted in ``rotation_count``, never in
      ``t_count``;
    * an expression with unbound parameters: counted in
      ``parameterized_rotation_count``.

Counts
    ``t_count``                      T gates (``t``, ``tdg``, rotations by an odd multiple of ``pi/4``)
    ``rotation_count``               rotations by a number that is not a multiple of ``pi/4``
    ``parameterized_rotation_count`` rotations by an unbound parameter expression
    ``clifford_gates``               leaf gates that are Clifford
    ``non_clifford_gates``           leaf gates that hold at least one T or rotation
    ``unknown_gates``                leaf operations that could not be expanded
    ``clifford_plus_t``              True when the last three rotation / unknown counts are all 0: the
                                     expansion is a Clifford+T circuit and ``t_count`` is its T-count

T-depth
    The leaves in circuit order form a DAG (a leaf depends on the previous
    leaf on each of its qubits). ``t_depth`` is the largest number of T gates
    on a path of that DAG. Equivalently: every qubit has a level, starting at
    0; a leaf with ``w`` T gates acting on qubits ``Q`` sets the level of
    every qubit of ``Q`` to ``max(levels of Q) + w``; ``t_depth`` is the
    largest level at the end. Clifford gates, measurements and rotations that
    are not T gates have ``w = 0``: they synchronise their qubits but add no
    layer. This is the number of layers of simultaneous T gates the circuit
    needs when its gates are kept in the order given (no commutation, no
    resynthesis). ``non_clifford_depth`` is the same with every T *and* every
    rotation weighing 1.

Unknown gates
    They are left out. ``t_count`` and ``t_depth`` are then ``None``, and
    ``t_count_lower_bound`` / ``t_depth_lower_bound`` hold the numbers without
    them: lower bounds for the expansion once the unknown gates are replaced
    by anything (adding gates to a circuit can only add T gates and can only
    lengthen paths).
"""

from __future__ import annotations

import math
from typing import Any, Sequence

from qassert.core import _cyclo, _sim

__all__ = ["SEMANTICS", "analyse", "synthesis_estimate"]

_MAX_DEPTH = 64
#: Examples of rotations / unknown gates listed in the result.
_MAX_EXAMPLES = 8

SEMANTICS = (
    "Counts of the circuit as written, after expanding every gate that is not a leaf through its Qiskit "
    "definition (ccx = 7 T). Leaves: Clifford gates (id x y z h s sdg sx sxdg cx cy cz swap iswap ecr dcx), "
    "t/tdg, the rotations p u1 rz rx ry rzz rxx ryy rzx, and u/u2/u3 as rz.ry.rz. A rotation by a multiple of "
    "pi/2 is Clifford, by an odd multiple of pi/4 one T (angles are read exactly: a float within 8 units in "
    "the last place of pi*m/4), by anything else a 'rotation' (rotation_count; not part of t_count). "
    "t_depth: the largest number of T gates on a path of the circuit's DAG, gates kept in the given order; "
    "Clifford gates and rotations add no T layer. Exact for this expansion, an upper bound on the minimum "
    "T-count of the unitary. Gates without a definition and control flow are 'unknown': t_count is then "
    "null and t_count_lower_bound counts the rest."
)

_tables: tuple[frozenset[Any], frozenset[Any], frozenset[Any], frozenset[Any], frozenset[Any]] | None = None


def _class_tables() -> tuple[frozenset[Any], frozenset[Any], frozenset[Any], frozenset[Any], frozenset[Any]]:
    """``(clifford, t, one-angle rotations, u-like, u2)`` gate classes."""
    global _tables
    if _tables is None:
        import qiskit.circuit.library as lib

        def classes(*names: str) -> frozenset[Any]:
            return frozenset(cls for cls in (getattr(lib, n, None) for n in names) if cls is not None)

        _tables = (
            classes("IGate", "XGate", "YGate", "ZGate", "HGate", "SGate", "SdgGate", "SXGate", "SXdgGate",
                    "CXGate", "CYGate", "CZGate", "SwapGate", "iSwapGate", "ECRGate", "DCXGate"),
            classes("TGate", "TdgGate"),
            classes("PhaseGate", "U1Gate", "RZGate", "RXGate", "RYGate", "RZZGate", "RXXGate", "RYYGate",
                    "RZXGate"),
            classes("UGate", "U3Gate"),
            classes("U2Gate"),
        )
    return _tables


# --------------------------------------------------------------------------- angles

#: Classes of one rotation.
CLIFFORD, T, ROTATION, PARAMETERIZED = "clifford", "t", "rotation", "parameterized"


def _is_symbolic(value: Any) -> bool:
    parameters = getattr(value, "parameters", None)
    try:
        return bool(parameters)
    except Exception:  # noqa: BLE001
        return True


def _quarter_turns(value: Any) -> int | None:
    """``m`` when the number ``value`` is read as ``pi*m/4`` (exact rule), else None."""
    found = _cyclo.recognise_angle(_number(value), 2)
    if found is None:
        return None
    m, k = found
    return m * 2 ** (2 - k)


def _number(value: Any) -> Any:
    """A bound parameter expression as a plain number (anything else unchanged)."""
    if hasattr(value, "parameters") and not isinstance(value, (int, float)):
        try:
            return float(value)
        except (TypeError, ValueError):
            return None
    return value


def classify_angle(value: Any) -> str:
    """The class of a rotation by ``value``."""
    if _is_symbolic(value):
        return PARAMETERIZED
    quarter = _quarter_turns(value)
    if quarter is None:
        return ROTATION
    return CLIFFORD if quarter % 2 == 0 else T


def _classify_sum(first: Any, second: Any, sign: int) -> str:
    """The class of a rotation by ``first + sign * second``."""
    if _is_symbolic(first) or _is_symbolic(second):
        return PARAMETERIZED
    qa, qb = _quarter_turns(first), _quarter_turns(second)
    if qa is not None and qb is not None:
        return CLIFFORD if (qa + sign * qb) % 2 == 0 else T
    try:
        total = float(_number(first)) + sign * float(_number(second))
    except (TypeError, ValueError, OverflowError):
        return ROTATION
    # the float sum is the angle the gate's matrix is computed from
    return classify_angle(total)


def _u_components(theta: Any, phi: Any, lam: Any) -> list[str]:
    """Rotation classes of ``u(theta, phi, lam) = rz(phi) ry(theta) rz(lam)`` (Clifford ones left out)."""
    if not _is_symbolic(theta):
        quarter = _quarter_turns(theta)
        if quarter is not None and quarter % 4 == 0:
            # theta = pi * j: diagonal (j even, a rotation by phi + lam) or anti-diagonal (j odd, phi - lam)
            merged = _classify_sum(phi, lam, 1 if (quarter // 4) % 2 == 0 else -1)
            return [] if merged == CLIFFORD else [merged]
    return [c for c in (classify_angle(phi), classify_angle(theta), classify_angle(lam)) if c != CLIFFORD]


# --------------------------------------------------------------------------- expansion


class _Leaf:
    __slots__ = ("kind", "components", "positions")

    def __init__(self, kind: str, components: tuple[str, ...], positions: tuple[int, ...]) -> None:
        self.kind = kind  # "gate", "other" (measure / reset) or "unknown"
        self.components = components  # classes of its non-Clifford rotations
        self.positions = positions  # indices into the qubits of the expanded instruction


class _Analysis:
    def __init__(self, num_qubits: int) -> None:
        self.t_level = [0] * num_qubits
        self.nc_level = [0] * num_qubits
        self.t_count = 0
        self.rotations = 0
        self.parameterized = 0
        self.clifford_gates = 0
        self.non_clifford_gates = 0
        self.unknown = 0
        self.unknown_examples: list[dict[str, Any]] = []
        self.rotation_examples: list[dict[str, Any]] = []
        self.by_gate: dict[str, dict[str, int]] = {}
        self._templates: dict[Any, list[_Leaf] | None] = {}

    # ---- leaves

    def _apply(self, leaf: _Leaf, qubits: Sequence[int], entry: dict[str, int]) -> None:
        if leaf.kind == "unknown":
            self.unknown += 1
            entry["unknown_gates"] += 1
            return
        where = [qubits[p] for p in leaf.positions]
        t = sum(1 for c in leaf.components if c == T)
        r = sum(1 for c in leaf.components if c == ROTATION)
        p = sum(1 for c in leaf.components if c == PARAMETERIZED)
        if leaf.kind == "gate":
            if leaf.components:
                self.non_clifford_gates += 1
            else:
                self.clifford_gates += 1
        self.t_count += t
        self.rotations += r
        self.parameterized += p
        entry["t_count"] += t
        entry["rotation_count"] += r
        entry["parameterized_rotation_count"] += p
        if not where:
            return
        level = max(self.t_level[q] for q in where) + t
        nc = max(self.nc_level[q] for q in where) + t + r + p
        for q in where:
            self.t_level[q] = level
            self.nc_level[q] = nc

    # ---- one operation -> leaves (positions relative to the operation's qubits)

    def _leaves(self, operation: Any, depth: int, path: str) -> list[_Leaf]:
        from qiskit import QuantumCircuit
        from qiskit.circuit import Barrier, ControlFlowOp, Delay, Measure, Reset

        name = str(getattr(operation, "name", "?"))
        here = name if not path else f"{path} > {name}"
        width = int(getattr(operation, "num_qubits", 0) or 0)
        everything = tuple(range(width))
        # by class, never by name: a user-defined gate called "barrier" or "measure" is expanded like any other
        if isinstance(operation, (Barrier, Delay)):
            return []
        if isinstance(operation, (Measure, Reset)):
            return [_Leaf("other", (), everything)]
        if isinstance(operation, ControlFlowOp):
            return [self._unknown(here, "control flow: the gates that run depend on classical values")]
        if depth > _MAX_DEPTH:
            return [self._unknown(here, f"gate definitions are nested more than {_MAX_DEPTH} deep")]
        params = list(getattr(operation, "params", []) or [])
        if _sim.is_standard_gate(operation):
            clifford, t_gates, rotations, u_like, u2 = _class_tables()
            cls = getattr(operation, "base_class", type(operation))
            if cls in clifford and not params:
                return [_Leaf("gate", (), everything)]
            if cls in t_gates and not params:
                return [_Leaf("gate", (T,), everything)]
            if cls in rotations and len(params) == 1:
                kind = classify_angle(params[0])
                self._note_rotation(kind, here, params[0])
                return [_Leaf("gate", () if kind == CLIFFORD else (kind,), everything)]
            if cls in u_like and len(params) == 3:
                components = _u_components(*params)
                for kind in components:
                    self._note_rotation(kind, here, params)
                return [_Leaf("gate", tuple(components), everything)]
            if cls in u2 and len(params) == 2:
                components = [c for c in (classify_angle(params[0]), classify_angle(params[1])) if c != CLIFFORD]
                for kind in components:
                    self._note_rotation(kind, here, params)
                return [_Leaf("gate", tuple(components), everything)]
            if name == "global_phase" and width == 0:
                return []
        try:
            definition = getattr(operation, "definition", None)
        except Exception as exc:  # noqa: BLE001 - no usable definition
            return [self._unknown(here, f"its definition could not be built ({type(exc).__name__})")]
        if not isinstance(definition, QuantumCircuit):
            return [self._unknown(here, "it has no gate-level definition (an opaque operation)")]
        if definition.num_qubits != width:
            return [self._unknown(here, "its definition acts on a different number of qubits")]
        position = {q: j for j, q in enumerate(definition.qubits)}
        out: list[_Leaf] = []
        for sub in definition.data:
            where = tuple(position[q] for q in sub.qubits)
            for leaf in self._expand(sub.operation, depth + 1, here):
                out.append(_Leaf(leaf.kind, leaf.components, tuple(where[p] for p in leaf.positions)))
        return out

    def _expand(self, operation: Any, depth: int, path: str) -> list[_Leaf]:
        key = self._key(operation)
        if key is not None and key in self._templates:
            cached = self._templates[key]
            if cached is not None:
                return cached
        leaves = self._leaves(operation, depth, path)
        # (a template holding an unknown or an example-worthy rotation is not cached: every use is reported)
        if key is not None and all(leaf.kind != "unknown" for leaf in leaves):
            self._templates[key] = leaves
        return leaves

    @staticmethod
    def _key(operation: Any) -> Any:
        """A cache key for an operation whose expansion is fixed by the key, else None (do not cache).

        Class, parameters, width and ``ctrl_state`` do not determine the definition of every Qiskit
        gate: ``MCXVChain(4, dirty_ancillas=True)`` and ``MCXVChain(4)`` differ in nothing else. They
        do for the gates of Qiskit's ``StandardGate`` enumeration (``h``, ``ccx``, ``cp``, ``c3x``, ...:
        the class attribute ``_standard_gate``), so only those are cached.
        """
        if not _sim.is_standard_gate(operation):
            return None
        cls = getattr(operation, "base_class", type(operation))
        if getattr(cls, "_standard_gate", None) is None:
            return None
        params = getattr(operation, "params", []) or []
        values = []
        for value in params:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            values.append((type(value).__name__, float(value).hex() if isinstance(value, float) else value))
        return (cls, tuple(values), int(getattr(operation, "num_qubits", 0) or 0),
                getattr(operation, "ctrl_state", None))

    def _unknown(self, where: str, reason: str) -> _Leaf:
        if len(self.unknown_examples) < _MAX_EXAMPLES:
            self.unknown_examples.append({"gate": where, "reason": reason})
        return _Leaf("unknown", (), ())

    def _note_rotation(self, kind: str, where: str, value: Any) -> None:
        if kind not in (ROTATION, PARAMETERIZED) or len(self.rotation_examples) >= _MAX_EXAMPLES:
            return
        values = value if isinstance(value, (list, tuple)) else [value]
        shown = []
        for v in values:
            try:
                shown.append(str(v) if _is_symbolic(v) else float(_number(v)))
            except (TypeError, ValueError):
                shown.append(str(v))
        record = {"gate": where, "class": kind, "angles": shown}
        if record not in self.rotation_examples:
            self.rotation_examples.append(record)

    # ---- top level

    def add(self, operation: Any, qubits: Sequence[int]) -> None:
        from qiskit.circuit import Barrier, Delay

        name = str(getattr(operation, "name", "?"))
        leaves = self._expand(operation, 0, "")
        if not leaves and not (getattr(operation, "num_qubits", 0) or 0):
            return
        if isinstance(operation, (Barrier, Delay)):
            return
        entry = self.by_gate.setdefault(name, {
            "count": 0, "t_count": 0, "rotation_count": 0, "parameterized_rotation_count": 0, "unknown_gates": 0,
        })
        entry["count"] += 1
        for leaf in leaves:
            self._apply(leaf, qubits, entry)


def analyse(circuit: Any) -> dict[str, Any]:
    """The non-Clifford counts of ``circuit`` (a ``QuantumCircuit``); see the module docstring."""
    analysis = _Analysis(circuit.num_qubits)
    index = {q: i for i, q in enumerate(circuit.qubits)}
    for instruction in circuit.data:
        analysis.add(instruction.operation, [index[q] for q in instruction.qubits])
    complete = analysis.unknown == 0
    t_depth = max(analysis.t_level, default=0)
    nc_depth = max(analysis.nc_level, default=0)
    out: dict[str, Any] = {
        "t_count": analysis.t_count if complete else None,
        "t_depth": t_depth if complete else None,
        "t_count_lower_bound": analysis.t_count,
        "t_depth_lower_bound": t_depth,
        "rotation_count": analysis.rotations,
        "parameterized_rotation_count": analysis.parameterized,
        "non_clifford_depth": nc_depth if complete else None,
        "clifford_gates": analysis.clifford_gates,
        "non_clifford_gates": analysis.non_clifford_gates,
        "unknown_gates": analysis.unknown,
        "clifford_plus_t": complete and analysis.rotations == 0 and analysis.parameterized == 0,
        "by_gate": {name: dict(entry) for name, entry in sorted(analysis.by_gate.items())},
    }
    if analysis.rotation_examples:
        out["rotation_examples"] = analysis.rotation_examples
    if analysis.unknown_examples:
        out["unknown_examples"] = analysis.unknown_examples
    return out


def synthesis_estimate(counts: dict[str, Any], epsilon: float) -> dict[str, Any]:
    """An *estimate* of the T-count after approximating every rotation to ``epsilon`` (never exact).

    ``3 * log2(1 / epsilon)`` T gates per rotation is the leading term of the
    typical cost of an ancilla-free approximation of a z-rotation in the
    operator norm (Ross and Selinger, arXiv:1403.2975); lower-order terms are
    left out, and the errors of the rotations add up (at most ``rotations *
    epsilon`` for the circuit).
    """
    rotations = int(counts["rotation_count"]) + int(counts["parameterized_rotation_count"])
    per_rotation = int(math.ceil(3 * math.log2(1.0 / epsilon)))
    return {
        "exact": False,
        "epsilon_per_rotation": float(epsilon),
        "rotations": rotations,
        "t_per_rotation": per_rotation,
        "t_count_estimate": int(counts["t_count_lower_bound"]) + rotations * per_rotation,
        "circuit_error_bound": rotations * float(epsilon),
        "includes_unknown_gates": False,
        "note": (
            "ESTIMATE, not a count: 3*log2(1/epsilon) T gates per rotation is the leading term of the typical "
            "cost of approximating one z-rotation without ancillas (Ross-Selinger); the true number depends "
            "on the angle and the synthesis method. Unknown gates are not included."
        ),
    }
