"""Deciding ``assert_state`` and ``equiv`` in exact arithmetic (confidence ``proven``).

An engine that offers ``exact_state`` / ``exact_unitary`` returns
:class:`qassert.engines.base.ExactArray` objects. The checks then do two
things with them:

1. They convert them to floating point and run their ordinary dense
   comparison, which produces the verdict, the metrics and every diagnosis
   exactly as for a dense engine.
2. The functions here decide the same pass criterion again, in exact
   arithmetic (:mod:`qassert.core._cyclo`): no float takes part. ``atol`` is a
   float, i.e. an exact binary rational, and is used as that number.

:func:`combine` puts the two together:

* the exact decision agrees with the float verdict: the result is the float
  result with confidence ``proven``;
* the exact decision is the other verdict and the float comparison measured a
  distance within rounding error of ``atol``: the exact decision wins,
  confidence ``proven``, and the result says so;
* the exact decision is the other verdict anywhere else: one of the two
  comparisons is wrong, and the result is an error (QA907), not a verdict;
* there is no exact decision: the float result stands with confidence
  ``exact`` (``details.engine.backed_by`` and ``details.exact.reason`` say
  why).

When there is no exact decision
    * The target is a float object that is not exactly a valid target: a float
      statevector whose squared norm is not exactly 1, or probabilities that do
      not sum to exactly 1 (both are renormalised in floating point by the
      check). Floats that *are* exact - ``[0.5, 0.5, 0.5, 0.5]``,
      ``{"00": 0.5, "11": 0.5}`` - are exact targets.
    * A target circuit that the engine cannot simulate exactly.
    * A criterion with no exact decision procedure here: the trace distance
      of a reduced (mixed) state when the fidelity bounds
      ``1 - F <= D <= sqrt(1 - F)`` do not settle it; the operator distance of
      two unitaries that are not proportional when no witness state proves it
      larger than ``atol``; the best-fit diagonal of ``compare="measured"``
      when the rows are not exactly proportional.

The float circuit
    A verdict decided here is about the circuit with its angles read as
    ``pi*m/2^k``. :func:`float_circuit` bounds how far the circuit with the
    float angles is from it and decides the criterion once more with that
    margin; the result reports it (``details.exact.float_circuit``) and a
    proof certificate (:mod:`qassert.certificate`) takes its scope from it.
    It never changes a verdict.

Tripwire
    Every exact result is also compared with the dense float kernel and
    checked for exact unit norm. A disagreement is an :class:`EngineFailure`
    (verdict "error", QA906): it can only turn a result into an error, never
    into a pass or fail.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Sequence

import numpy as np

from qassert.core import _cyclo, _sim
from qassert.core._cyclo import Scalar
from qassert.core._sim import Prepared, Unsupported
from qassert.engines import base as _engines
from qassert.engines import session as _session
from qassert.result import CheckResult, Finding

#: Largest disagreement between an exact result (converted to floats) and the dense float kernel.
TRIPWIRE_TOLERANCE = 1e-8

ANGLE_RULE = (
    "A float angle is read as pi*m/2^k only when it is within "
    f"{_cyclo.ANGLE_TOLERANCE_ULPS} units in the last place of that value (for a global phase, which Qiskit keeps "
    "modulo 2*pi in floating point: of 2*pi, i.e. 7.1e-15) and that tolerance is at most "
    f"2^-{_cyclo.GRID_TO_TOLERANCE.bit_length() - 1} of the grid spacing pi/2^max_k; any other angle makes the "
    "engine decline the circuit."
)


class Undecided(Exception):
    """No exact decision; the float comparison stands with confidence ``exact``."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# --------------------------------------------------------------------------- fetching exact results


def _fail(choice: Any, operation: str, message: str) -> "_session.EngineFailure":
    return _session.EngineFailure(choice.name, operation, ValueError(message))


def _validated(result: Any, shape: tuple[int, ...], choice: Any, operation: str) -> _engines.ExactArray:
    if not isinstance(result, _engines.ExactArray):
        raise _fail(choice, operation, f"returned {type(result).__name__}, expected an ExactArray")
    coefficients = result.coefficients
    if not isinstance(coefficients, np.ndarray) or (
        coefficients.dtype != object and coefficients.dtype.kind not in "iu"
    ):
        raise _fail(choice, operation, "ExactArray.coefficients is not an integer numpy array")
    expected = shape + (_cyclo.degree(result.order),)
    if coefficients.shape != expected:
        raise _fail(choice, operation, f"returned coefficients of shape {coefficients.shape}, expected {expected}")
    if coefficients.dtype == object and not all(
        isinstance(v, int) and not isinstance(v, bool) for v in coefficients.flat
    ):
        raise _fail(choice, operation, "ExactArray.coefficients holds something other than Python integers")
    notes = result.interpretations
    if not isinstance(notes, (tuple, list)) or not all(isinstance(note, dict) for note in notes):
        raise _fail(choice, operation, "ExactArray.interpretations is not a sequence of dicts")
    return result


def _unit_columns(x: _engines.ExactArray) -> bool:
    """True when every column of ``x`` (a state is one column) has norm exactly 1."""
    squares = _cyclo.abs2(x.coefficients).sum(axis=0)  # (d,) for a state, (columns, d) for a unitary
    squares = squares.reshape(-1, squares.shape[-1])
    one = np.zeros(squares.shape[-1], dtype=object)
    one[0] = 4**x.exponent
    return bool(np.all(squares == one))


def exact_state(choice: Any, prepared: Prepared, label: str) -> _engines.ExactArray:
    """``choice.engine.exact_state(prepared)``, validated and checked against the dense kernel.

    Raises ``EngineUnsupported`` when the engine cannot run it and
    ``EngineFailure`` when what it returns is not a valid, normalised state
    that agrees with the dense simulation.
    """
    operation = _engines.EXACT_STATE
    x = _validated(choice.engine.exact_state(prepared), (2**prepared.num_qubits,), choice, operation)
    if not _unit_columns(x):
        raise _fail(choice, operation, "returned a state whose norm is not exactly 1")
    dense = _sim.simulate(prepared)
    if isinstance(dense, Unsupported):
        raise _engines.EngineUnsupported(dense.reason, dense)
    worst = float(np.max(np.abs(x.to_dense() - dense)))
    if not worst <= TRIPWIRE_TOLERANCE:
        raise _fail(
            choice, operation,
            f"the exact state of {label} disagrees with the dense floating-point simulation by {worst:.3g}",
        )
    return x


def exact_unitary(choice: Any, prepared: Prepared, label: str) -> _engines.ExactArray:
    """``choice.engine.exact_unitary(prepared)``, validated like :func:`exact_state`."""
    operation = _engines.EXACT_UNITARY
    dim = 2**prepared.num_qubits
    x = _validated(choice.engine.exact_unitary(prepared), (dim, dim), choice, operation)
    if not _unit_columns(x):
        raise _fail(choice, operation, "returned a matrix with a column whose norm is not exactly 1")
    dense = _sim.unitary(prepared)
    if isinstance(dense, Unsupported):
        raise _engines.EngineUnsupported(dense.reason, dense)
    worst = float(np.max(np.abs(x.to_dense() - dense)))
    if not worst <= TRIPWIRE_TOLERANCE:
        raise _fail(
            choice, operation,
            f"the exact unitary of {label} disagrees with the dense floating-point computation by {worst:.3g}",
        )
    return x


def labelled(x: _engines.ExactArray, label: str) -> list[dict[str, Any]]:
    """The interpreted angles of ``x`` with the circuit they belong to."""
    return [{"circuit": label, **dict(note)} for note in x.interpretations]


def _common(a: _engines.ExactArray, b: _engines.ExactArray) -> tuple[np.ndarray, np.ndarray, int]:
    order = max(a.order, b.order)
    return _cyclo.lift(a.coefficients, a.order, order), _cyclo.lift(b.coefficients, b.order, order), order


def _sqrt_le(left: Scalar, radicand: Scalar, right: Scalar) -> bool:
    """Decide ``left * sqrt(radicand) <= right`` exactly (all real, ``radicand > 0``)."""
    sl, sr = left.sign(), right.sign()
    if sl <= 0:
        if sr >= 0:
            return True
        return left * left * radicand >= right * right  # both sides negative
    if sr <= 0:
        return False
    return left * left * radicand <= right * right


# --------------------------------------------------------------------------- targets of assert_state


class ExactTarget:
    """An ``assert_state`` target given exactly.

    ``kind == "state"``: ``state`` is an ``ExactArray`` over the compared
    qubits, not necessarily normalised (the W state is given with integer
    amplitudes). ``kind == "probabilities"``: ``probabilities`` maps basis
    indices to ``Fraction``s that sum to exactly 1.
    """

    def __init__(self, kind: str, *, state: _engines.ExactArray | None = None,
                 probabilities: dict[int, Fraction] | None = None, source: str = "",
                 from_circuit: bool = False) -> None:
        self.kind = kind
        self.state = state
        self.probabilities = probabilities
        self.source = source
        #: True when ``state`` is what a circuit prepares (a named state, a target circuit): a
        #: certificate then names that circuit (``state.lowering``) instead of writing the vector out.
        self.from_circuit = from_circuit
        self.interpretations: list[dict[str, Any]] = [] if state is None else labelled(state, "target")


def _exact_number(value: Any) -> Fraction:
    """The exact rational value of a probability as given (a float is the binary rational it is)."""
    if isinstance(value, bool):
        return Fraction(int(value))
    if isinstance(value, (int, Fraction)):
        return Fraction(value)
    return Fraction(float(value))


def exact_target(target: Any, k: int, choice: Any, apply_layout: bool) -> ExactTarget:
    """The target of ``assert_state`` as an exact object, or :class:`Undecided` with the reason.

    The target has already been accepted by the float path, so this only has
    to say whether it is exact.
    """
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    from qassert.core import states

    dim = 2**k
    if isinstance(target, str):
        name = target.strip().lower()
        if name == "w" and k > 2:
            coefficients = np.zeros((dim, 2), dtype=object)
            for i in range(k):
                coefficients[1 << i, 0] = 1
            return ExactTarget("state", state=_engines.ExactArray(coefficients, 4, 0), source=f"named state '{name}'")
        circuit = states._named_circuit(name, k)
        assert circuit is not None
        prepared = _sim.prepare(circuit)
        try:
            state = exact_state(choice, prepared, f"the named state '{name}'")
        except _engines.EngineUnsupported as exc:
            raise Undecided(f"the engine cannot prepare the named state '{name}' exactly: {exc.reason}") from exc
        return ExactTarget("state", state=state, source=f"named state '{name}'", from_circuit=True)
    if isinstance(target, dict):
        values: dict[int, Fraction] = {}
        for key, value in target.items():
            bits = str(key).replace(" ", "").replace("_", "")
            try:
                values[int(bits, 2)] = _exact_number(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise Undecided(f"probability {value!r} has no exact value") from exc
        if sum(values.values()) != 1:
            raise Undecided(
                "the target probabilities do not sum to exactly 1 (they are floats that were renormalised), so "
                "the comparison is a floating-point one"
            )
        return ExactTarget("probabilities", probabilities=values, source="probability dict (exact binary rationals)")
    if isinstance(target, QuantumCircuit):
        try:
            prepared, logical = states._target_prepared(target, k, apply_layout)
        except states._TargetError as exc:  # (already reported by the float path)
            raise Undecided(exc.message) from exc
        try:
            state = exact_state(choice, prepared, "the target circuit")
        except _engines.EngineUnsupported as exc:
            raise Undecided(f"the target circuit cannot be simulated exactly: {exc.reason}") from exc
        if prepared.num_qubits > logical:
            rest = state.coefficients[2**logical :]
            if np.any(rest != 0):
                raise Undecided(
                    "the transpiled target circuit does not return its ancillas to |0> exactly, so its state was "
                    "renormalised in floating point"
                )
            state = _engines.ExactArray(
                state.coefficients[: 2**logical], state.order, state.exponent, state.interpretations,
                state.lowering,
            )
        return ExactTarget("state", state=state, source="target circuit", from_circuit=True)
    try:
        raw = target.data if isinstance(target, Statevector) else target
        vector = np.asarray(raw, dtype=complex).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise Undecided("the target is not an array of numbers") from exc
    if vector.size != dim or not np.all(np.isfinite(vector)):
        raise Undecided("the target is not a statevector over the compared qubits")
    parts = [(Fraction(float(z.real)), Fraction(float(z.imag))) for z in vector]
    if sum(re * re + im * im for re, im in parts) != 1:
        raise Undecided(
            "the target is a floating-point statevector whose norm is not exactly 1 (its entries are rounded, "
            "e.g. 0.7071...), so the comparison is a floating-point one; a named state or a target circuit is "
            "an exact target"
        )
    exponent = max((f.denominator.bit_length() - 1 for pair in parts for f in pair), default=0)
    coefficients = np.zeros((dim, 2), dtype=object)
    for i, (re, im) in enumerate(parts):
        coefficients[i, 0] = int(re * 2**exponent)
        coefficients[i, 1] = int(im * 2**exponent)
    return ExactTarget(
        "state", state=_engines.ExactArray(coefficients, 4, exponent),
        source="statevector (exact binary rationals of norm exactly 1)",
    )


# --------------------------------------------------------------------------- assert_state


def _select(logical: np.ndarray, sel: Sequence[int], n: int) -> np.ndarray:
    """Reshape ``(2**n, d)`` to ``(2**k, 2**(n-k), d)`` with row-index bit ``j`` = qubit ``sel[j]``."""
    k = len(sel)
    d = logical.shape[-1]
    tensor = logical.reshape((2,) * n + (d,))
    front = [n - 1 - q for q in reversed(sel)]
    tensor = np.moveaxis(tensor, front, list(range(k)))
    return np.ascontiguousarray(tensor).reshape(2**k, -1, d)


def decide_state(
    x: _engines.ExactArray,
    n: int,
    sel: Sequence[int],
    target: ExactTarget,
    atol: float,
    up_to_global_phase: bool,
    *,
    tolerance: Fraction | None = None,
) -> str:
    """``"pass"`` or ``"fail"`` for the criterion of ``assert_state``, decided exactly; or :class:`Undecided`.

    ``tolerance`` (a rational ``>= 0``) replaces ``atol`` when given: :func:`float_circuit` decides the
    same criterion at ``atol`` minus or plus the shift bound.

    ``x`` is the state of all simulated wires (the ``n`` compared-from qubits
    first, then ancillas), ``sel`` the compared qubits. Mirrors the dense
    path: the ancillas must end in |0> to within ``atol``; then, with ``a``
    the (unnormalised) part of the state with every ancilla in |0>:

    * probabilities: ``1/2 sum_i |p_i - q_i| <= atol``;
    * state on all qubits: ``||a||^2 - |<t|a>|^2 <= atol^2`` (global phase
      ignored) or ``||a - t|| <= atol``, ``t`` the normalised target;
    * state on a subset: with fidelity ``F = <t|rho|t>``, pass when
      ``sqrt(1 - F) <= atol``, fail when ``1 - F > atol`` (the trace distance
      lies between the two), undecided in between.
    """
    tolerance = Fraction(atol) if tolerance is None else tolerance
    tolerance2 = tolerance * tolerance
    k = len(sel)
    is_subset = k < n
    if target.kind == "state":
        assert target.state is not None
        a_all, t, order = _common(x, target.state)
        t_exponent = target.state.exponent
    else:
        a_all, order = x.coefficients, x.order
        t, t_exponent = None, 0
    den = 4**x.exponent  # denominator of every |amplitude|^2 below
    logical = a_all[: 2**n]
    if a_all.shape[0] > 2**n:
        leak = _cyclo.total(_cyclo.abs2(a_all[2**n :]), order, den)
        if leak > tolerance2:
            return "fail"  # ancillas not returned to |0>
    selected = _select(logical, sel, n)  # (2**k, rest, d)
    weight = _cyclo.total(_cyclo.abs2(logical), order, den)  # ||a||^2 (1 without ancilla leakage)

    if target.kind == "probabilities":
        assert target.probabilities is not None
        p = _cyclo.abs2(selected).sum(axis=1)  # (2**k, d), over den
        common = math.lcm(*[q.denominator for q in target.probabilities.values()], 1)
        differences = _cyclo.to_object(p) * common
        for index, q in target.probabilities.items():
            differences[index, 0] -= int(q * common) * den
        signs = _cyclo.signs_real(differences, order)
        d = differences.shape[-1]
        absolute = np.zeros(d, dtype=object)
        for sign, row in zip(signs, differences):
            if sign:
                absolute = absolute + sign * row
        total_variation = Scalar(order, absolute, 2 * common * den)
        return "pass" if total_variation <= tolerance else "fail"

    assert t is not None
    t_norm2 = _cyclo.total(_cyclo.abs2(t), order, 4**t_exponent)  # ||t||^2 of the target as given
    if t_norm2.sign() <= 0:
        raise Undecided("the exact target is the zero vector")
    if not is_subset:
        a = selected[:, 0, :]
        overlap = _cyclo.total(_cyclo.mul(_cyclo.conj(t), a), order, 2 ** (x.exponent + t_exponent))  # <t|a>
        if up_to_global_phase:
            # ||a||^2 - |<t|a>|^2 / ||t||^2 <= atol^2
            return "pass" if (weight - tolerance2) * t_norm2 <= overlap.abs2() else "fail"
        # ||a - t/||t|| ||^2 = ||a||^2 + 1 - 2 Re<t|a> / ||t|| <= atol^2
        return "pass" if _sqrt_le(weight + 1 - tolerance2, t_norm2, overlap.real_part() * 2) else "fail"

    if weight != 1:
        raise Undecided(
            "the ancillas are not exactly in |0> (within atol), so the compared reduced state is not normalised"
        )
    # <t| rho |t> ||t||^2 = sum_rest |sum_x conj(t_x) a_{x,rest}|^2
    projected = _cyclo.mul(_cyclo.conj(t)[:, None, :], selected).sum(axis=0)
    fidelity_scaled = _cyclo.total(_cyclo.abs2(projected), order, 4 ** (x.exponent + t_exponent))  # F ||t||^2
    if (1 - tolerance2) * t_norm2 <= fidelity_scaled:
        return "pass"  # D <= sqrt(1 - F) <= atol
    if (1 - tolerance) * t_norm2 > fidelity_scaled:
        return "fail"  # D >= 1 - F > atol
    raise Undecided(
        "the trace distance of the reduced state lies between the exact bounds 1 - F and sqrt(1 - F), which "
        "are on either side of atol"
    )


# --------------------------------------------------------------------------- equiv


def _proportional(a: np.ndarray, b: np.ndarray) -> tuple[bool, tuple[int, ...] | None]:
    """Whether ``b = c * a`` for a scalar ``c`` (arrays of ring elements, ``a`` not zero); and the pivot used."""
    d = a.shape[-1]
    flat_a, flat_b = a.reshape(-1, d), b.reshape(-1, d)
    nonzero = np.flatnonzero(np.any(flat_a != 0, axis=1))
    if nonzero.size == 0:
        return bool(not np.any(flat_b != 0)), None
    pivot = int(nonzero[0])
    if not np.any(flat_b[pivot] != 0):
        return False, None
    same = np.all(_cyclo.mul(flat_b, flat_a[pivot]) == _cyclo.mul(flat_a, flat_b[pivot]))
    return bool(same), np.unravel_index(pivot, a.shape[:-1])


def _witness(ua: np.ndarray, ub: np.ndarray) -> tuple[int, int, int] | None:
    """A state ``(|x> + i**s |y>) / sqrt(2)`` (or ``|x>`` when ``x == y``) on which the float matrices
    differ most up to a phase: ``(x, y, s)``. Only a *suggestion*; it is verified exactly afterwards."""
    w = ua.conj().T @ ub
    diag = np.diagonal(w)
    best_value, best = float(np.min(np.abs(diag))), (int(np.argmin(np.abs(diag))), int(np.argmin(np.abs(diag))), 0)
    dim = w.shape[0]
    if dim > 1:
        off = ~np.eye(dim, dtype=bool)
        for s in range(4):
            phase = 1j**s
            m = np.abs(diag[:, None] + diag[None, :] + phase * w + np.conj(phase) * w.T) / 2.0
            m = np.where(off, m, np.inf)
            flat = int(np.argmin(m))
            x, y = divmod(flat, dim)
            if float(m[x, y]) < best_value - 1e-12:
                best_value, best = float(m[x, y]), (x, y, s)
    return best


def decide_unitary(
    xa: _engines.ExactArray,
    xb: _engines.ExactArray,
    atol: float,
    up_to_global_phase: bool,
    measured: bool,
    *,
    tolerance: Fraction | None = None,
    evidence: dict[str, Any] | None = None,
) -> str:
    """``"pass"`` or ``"fail"`` for the criterion of ``equiv`` (operator method), decided exactly; or
    :class:`Undecided`.

    ``tolerance`` (a rational ``>= 0``) replaces ``atol`` when given (see :func:`decide_state`).
    ``evidence``, a dict, receives how the decision was reached: ``{"proportional": True}``,
    ``{"rows_proportional": True}`` or ``{"witness": (x, y, s)}``. A certificate is written from it.

    * ``U_b = c U_a`` exactly: the phase-free distance is 0, and the strict
      distance is ``|c - 1|``, compared with ``atol`` exactly.
    * otherwise, ``compare="unitary"``: for any unit vector ``psi``,
      ``min_theta ||U_b - e^{i theta} U_a||_op >= sqrt(2 - 2 |<psi|U_a^dagger U_b|psi>|)``.
      A basis state or an equal superposition of two is picked with the float
      matrices and the bound is then evaluated exactly; a bound above ``atol``
      is a fail.
    * otherwise, ``compare="measured"``: every row of ``U_b`` an exact multiple
      of the same row of ``U_a`` is a pass.
    """
    a, b, order = _common(xa, xb)
    tolerance2 = (Fraction(atol) if tolerance is None else tolerance) ** 2
    ea, eb = xa.exponent, xb.exponent
    if evidence is None:
        evidence = {}
    proportional, pivot = _proportional(a, b)
    if proportional:
        assert pivot is not None
        evidence["proportional"] = True
        pa = Scalar(order, a[pivot], 2**ea)
        pb = Scalar(order, b[pivot], 2**eb)
        strict = (pb - pa).abs2() <= pa.abs2() * tolerance2  # |c - 1|^2 <= atol^2 with c = pb / pa
        return "pass" if strict or up_to_global_phase or measured else "fail"
    if measured:
        for row_a, row_b in zip(a, b):
            if not _proportional(row_a, row_b)[0]:
                raise Undecided(
                    "the rows of the two unitaries are not exactly proportional; the distance for "
                    "compare='measured' uses a best-fit diagonal, which has no exact form here"
                )
        evidence["rows_proportional"] = True
        return "pass"
    threshold = 1 - tolerance2 / 2  # fail when |<psi|W|psi>| < 1 - atol^2 / 2
    if threshold <= 0:
        raise Undecided("atol is so large that no witness state can prove the unitaries further apart")
    x, y, s = _witness(xa.to_dense(), xb.to_dense())
    scale = 2 ** (ea + eb)

    def entry(i: int, j: int) -> Scalar:  # (U_a^dagger U_b)[i, j] = <a_i|b_j>
        return _cyclo.total(_cyclo.mul(_cyclo.conj(a[:, i, :]), b[:, j, :]), order, scale)

    if x == y:
        value2 = entry(x, x).abs2()
    else:
        omega = Scalar.root(order, s * (order // 4))
        value = (entry(x, x) + entry(y, y) + omega * entry(x, y) + omega.conjugate() * entry(y, x)) * Fraction(1, 2)
        value2 = value.abs2()
    if value2 < threshold * threshold:
        evidence["witness"] = (int(x), int(y), int(s))
        return "fail"
    raise Undecided(
        "the unitaries are not exactly proportional, but no witness state proves their distance larger than atol"
    )


# --------------------------------------------------------------------------- combining with the float result


def record(order: int, interpretations: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    """The ``details.exact`` block."""
    out: dict[str, Any] = {
        "ring": f"Z[1/2][zeta_{order}], zeta_{order} = exp(2*pi*i/{order})",
        "order": order,
        "decision": None,
        "interpreted_angles": interpretations,
        "angle_rule": ANGLE_RULE,
    }
    out.update(extra)
    return out


#: A float distance this close to atol (absolute, plus the same relative to atol) is "at the margin".
MARGIN_ABSOLUTE = 1e-12
MARGIN_RELATIVE = 1e-9


def at_margin(atol: float, distances: Sequence[Any]) -> bool:
    """True when one of the float ``distances`` the dense comparison measured is within rounding error of ``atol``."""
    slack = MARGIN_ABSOLUTE + MARGIN_RELATIVE * atol
    return any(
        isinstance(d, (int, float)) and not isinstance(d, bool) and math.isfinite(d) and abs(float(d) - atol) <= slack
        for d in distances
    )


def combine(
    result: CheckResult,
    decision: str | None,
    reason: str | None,
    block: dict[str, Any],
    session: "_session.Session",
    *,
    what: str,
    mismatch_code: str,
    margin: bool,
) -> CheckResult:
    """Merge the float ``result`` with the exact ``decision`` (None: undecided, for ``reason``).

    ``margin`` says whether the float comparison measured a distance within
    rounding error of ``atol``. Only then can the two comparisons legitimately
    disagree, and the exact one decides. A disagreement anywhere else means
    one of the two is wrong: the result is an error (QA907), never a verdict.
    """
    result.details["exact"] = block
    if result.verdict not in ("pass", "fail"):
        block["decision"] = "none"
        block["reason"] = "the check did not reach a pass or fail"
        return result
    if decision is None:
        block["decision"] = "floating_point"
        block["reason"] = reason
        session.back("exact", by=f"floating-point comparison of the exactly simulated {what}")
        return result
    block["decision"] = "exact_arithmetic"
    if decision == result.verdict:
        result.confidence = "proven"
        return result
    block["floating_point_verdict"] = result.verdict
    if not margin:
        block["decision"] = "disagreement"
        message = (
            f"The exact-arithmetic decision ({decision}) and the floating-point comparison ({result.verdict}) of "
            "the same exactly simulated result disagree, and the measured distance is not within rounding error "
            "of atol. This is a bug in qassert, not a property of the circuit."
        )
        return CheckResult(
            result.tool, "error", message, confidence="none", metrics=result.metrics,
            findings=[
                Finding(
                    "QA907", message,
                    hint="Please report the circuit and this result. Do not rely on either verdict; "
                    "engine='auto' uses the floating-point engines only.",
                    data={"exact_arithmetic": decision, "floating_point": result.verdict,
                          "floating_point_summary": result.summary},
                )
            ],
            details=result.details,
        )
    # The two comparisons disagree and the distance is within rounding error of atol: exact arithmetic decides.
    note = (
        f"Decided in exact arithmetic: {decision}. The floating-point comparison said '{result.verdict}' "
        f"({result.summary}); the distance is within rounding error of atol, where only the exact comparison is "
        "reliable."
    )
    kept = [f for f in result.findings if f.severity == "info"]
    if decision == "fail":
        kept = [
            Finding(
                mismatch_code,
                "The distance exceeds atol in exact arithmetic (by less than floating-point rounding error).",
                hint="Use a larger atol if a difference of this size is acceptable.",
            )
        ] + kept
    return CheckResult(
        result.tool, decision, note, confidence="proven", metrics=result.metrics, findings=kept,  # type: ignore[arg-type]
        details=result.details,
    )


# --------------------------------------------------------------------------- the float circuit


def float_circuit(
    lowerings: Sequence[tuple[Any, int]], decision: str, atol: float, decide: Any
) -> dict[str, Any]:
    """The ``details.exact.float_circuit`` block of a result decided in exact arithmetic.

    ``proven`` is a statement about the circuit *as read* (every angle
    ``pi*m/2^k``). The circuit with the floats as angles differs from it by at
    most the *shift bound* ``delta`` in operator norm (docs/certificates.md,
    section 9): the sum, over ``lowerings = [(gate list, weight), ...]``, of
    the weighted shifts of the angles that were read from floats. Every
    distance the checks compare with ``atol`` moves by at most ``delta``, so
    the same verdict holds for the float circuit when the exact criterion also
    holds at ``atol - delta`` (pass) or ``atol + delta`` (fail).
    ``decide(tolerance)`` decides it at a rational tolerance.

    Returns ``{"shift_bound", "angles_from_floats", "decided_at", "holds"}``
    (and a ``reason`` when it does not hold); ``shift_bound`` is a decimal
    upper bound as text. ``holds`` is None when an engine did not say which
    gates it simulated.
    """
    from qassert import certificate as _certificate

    delta = Fraction(0)
    count = 0
    for lowering, weight in lowerings:
        if not isinstance(lowering, dict) or "gates" not in lowering:
            return {
                "shift_bound": None,
                "holds": None,
                "reason": "the engine did not report the gate list it simulated, so the distance to the "
                "circuit with float angles is not bounded here",
            }
        delta += weight * _certificate.shift_bound(lowering["gates"])
        count += _certificate.float_angle_count(lowering["gates"])
    out: dict[str, Any] = {
        # (a string: results round floats to 10 decimal places, and this is of the order of 1e-16)
        "shift_bound": _upper_text(delta),
        "angles_from_floats": count,
        "decided_at": "atol - shift_bound" if decision == "pass" else "atol + shift_bound",
    }
    if delta == 0:
        out["holds"] = True
        return out
    tolerance = Fraction(float(atol)) - delta if decision == "pass" else Fraction(float(atol)) + delta
    reason = None
    if tolerance < 0:
        holds = False
        reason = "atol is smaller than the shift bound"
    else:
        try:
            holds = decide(tolerance) == decision
            if not holds:
                reason = "the exact criterion gives the other verdict at that tolerance: atol is within the " \
                         "shift bound of the distance"
        except Undecided as exc:
            holds, reason = False, exc.reason
        except ArithmeticError as exc:
            holds, reason = False, str(exc)
    out["holds"] = bool(holds)
    if reason is not None:
        out["reason"] = reason
    return out


def _upper_text(value: Fraction) -> str:
    """A decimal upper bound of a non-negative rational, e.g. ``'3.07e-17'`` (``'0'`` for zero)."""
    if value == 0:
        return "0"
    approx = float(value)
    while Fraction(approx) < value:
        approx = math.nextafter(approx, math.inf)
    text = f"{approx:.3e}"
    if Fraction(text) < value:  # the three-digit rounding went down: go up one unit of the last digit
        mantissa, exponent = text.split("e")
        text = f"{float(mantissa) + 0.001:.3f}e{exponent}"
    return text
