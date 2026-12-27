"""Parameterised circuits: checks at given bindings, and equivalence for *all* parameter values.

Bindings (:func:`with_bindings`)
    ``assert_state``, ``equiv``, ``trace`` and ``cost`` take ``bindings=``:

    * one dict ``{parameter or name: value}``: the parameters are bound and the
      ordinary check runs on the bound circuit(s). The result is that check's
      result, with ``details.bindings`` added.
    * a list of dicts: one check per dict, and one aggregate result:

      - "error" if any binding gave "error";
      - else "fail" if any binding gave "fail";
      - else "pass" if every binding gave "pass";
      - else "inconclusive".

      The confidence of a pass is the weakest confidence among the bindings;
      of a fail, the strongest among the failing bindings (one failing binding
      is enough); of anything else, "none". ``details.results`` holds every
      binding's own result.

    A value is a real number or a string ``"pi/4"``, ``"-3*pi/8"``, ``"0.3"``.
    Parameters are identified by name; every parameter of every circuit must
    be bound and every name must exist (QA904 otherwise), so a misspelt name
    is never ignored.

Equivalence for all parameter values (:func:`symbolic_equiv`)
    ``equiv(a, b)`` on circuits with unbound parameters and no ``bindings``
    asks: is ``equiv(a(theta), b(theta))`` a pass for **every** real value of
    the parameters (parameters of the two circuits with the same name are the
    same parameter)?

    *Fail* is always a concrete binding: the ordinary check, run on the two
    circuits bound at that point, said "fail" (QA209 carries the binding;
    ``bindings=`` reproduces it).

    *Pass* is only ever a proof (confidence "proven"), by the following
    theorem. Anything else is "inconclusive" (QA210) with the evidence that
    was gathered; agreement at sampled points is never a pass.

    Theorem. Let every parameter-dependent gate of both circuits be, after
    expanding gate definitions, one of ``rz rx ry rzz p u1 r u u2 u3
    global_phase``, a controlled version of those (``crz cp cu mcphase`` ...),
    with every angle an affine function ``alpha = c0 + sum_j c_j theta_j`` of
    the parameters whose coefficients ``c_j`` are rational. Substitute
    ``theta_j = 2 q_j phi_j`` with ``q_j`` a common denominator of the
    coefficients of ``theta_j``, so that every half-angle is ``alpha / 2 =
    c0 / 2 + sum_j n_j phi_j`` with integers ``n_j``, and write ``z_j =
    exp(i phi_j)``. Then every matrix entry of every such gate is a Laurent
    polynomial in the ``z_j`` (``rz``: ``z^-n, z^n``; ``rx``, ``ry``:
    ``(z^n +- z^-n)/2``; ``p``: ``1, z^2n``; and products of those for the
    ``u`` gates; a controlled gate adds the exponent 0). Hence so is every
    entry of the two unitaries, with exponents of ``z_j`` in the Minkowski sum
    ``S_j(a)`` (``S_j(b)``) of the exponent sets of the gates. Therefore

    * ``U_a = U_b`` for all parameter values iff the entries of ``U_a - U_b``
      vanish identically; their exponents lie in ``E_j = S_j(a) | S_j(b)``;
    * ``U_b = c(theta) U_a`` for a phase ``c`` at every parameter value
      (equivalence up to a global phase, which may depend on the parameters)
      iff all 2x2 minors ``U_a[i,j] U_b[k,l] - U_a[k,l] U_b[i,j]`` vanish
      identically (both matrices are unitary, so proportional means
      proportional by a phase); their exponents lie in ``E_j = S_j(a) +
      S_j(b)``. Likewise ``U_b = D(theta) U_a`` with ``D`` diagonal
      (``compare="measured"``) iff the minors inside every row vanish.

    A Laurent polynomial whose exponents in ``z_j`` lie in ``E_j``, a subset
    of ``min E_j + g_j * {0, ..., K_j - 1}`` (``g_j`` the gcd of the
    differences), is ``z_j^min * P(z_j^g_j)`` with ``deg P < K_j`` and so is
    zero iff it vanishes at ``K_j`` points with distinct ``z_j^g_j``; in
    several variables, iff it vanishes on the product of such point sets
    (induction on the number of variables). The points used are ``phi_j =
    2 pi t / (g_j N_j)``, ``t = 0 .. K_j - 1``, ``N_j`` the power of two ``>=
    K_j``. At them every gate angle is ``c0`` plus a dyadic multiple of
    ``pi``, so when the constants ``c0`` are dyadic multiples of ``pi`` as
    well, both unitaries are computed in exact arithmetic
    (:mod:`qassert.core._exactsim`) and "equal" / "proportional" is decided
    exactly at every grid point. Exactly equal (proportional) on the whole
    grid is a proof for all real parameter values.

    What is proved is a statement about the ideal circuits: the angles as
    exact expressions. Integers and divisions by integers are exact (``a/3``
    is one third). A float in an expression is read as ``pi*m/2^k`` by the
    rule of the exact engine (:func:`qassert.core._cyclo.recognise_angle`), as
    ``p/q`` or ``pi*p/q`` with ``q <= 64`` when it is the double for it
    (:func:`_constant`), and as the binary fraction it is otherwise;
    ``details.symbolic.floats_read_as`` lists every such reading. The
    difference between these circuits and the ones a computer evaluates is
    the rounding of each angle (relative 1e-16), which is not bounded here.

    Not covered (the result is then "inconclusive" unless a sampled binding
    fails): angles that are not affine in the parameters (``a*b``,
    ``sin(a)``), coefficients that mix rational and ``pi``-rational values
    for one parameter, constants that are not dyadic multiples of ``pi``,
    dynamic circuits and instrument comparisons, more than
    ``MAX_GRID_POINTS`` grid points or ``MAX_WORK`` estimated work (the
    grid has ``prod_j K_j`` points: exponential in the number of parameters),
    and circuits beyond the exact engine's limits (7 qubits).
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable, Sequence

from qassert.core import _cyclo, _sim
from qassert.result import CheckResult, Finding, input_error

__all__ = [
    "BindingError", "Declined", "MAX_GRID_POINTS", "MAX_WORK", "SAMPLES", "bind", "has_parameters", "parse_bindings",
    "symbolic_equiv", "with_bindings",
]

#: Largest number of exact evaluations a proof may take.
MAX_GRID_POINTS = 4096
#: Largest estimated work of a proof, in the units of ``Engine.estimate`` (a few 1e9 per second): the
#: check stays a matter of seconds, like every check that ``run_check`` runs without a worker process.
MAX_WORK = 3e10
#: Generic bindings tried before a proof (a quick, concrete fail when the circuits differ).
SAMPLES = 3
#: Largest exponent span followed per parameter.
_MAX_SPAN = 4096
#: Largest ``k`` of an angle ``pi*m/2^k`` at a grid point (the exact engine's own limit).
_MAX_K = 24
#: Ordinary checks run at grid points where the circuits differ exactly but within ``atol``.
_MAX_MISMATCH_CHECKS = 16
_MAX_DEPTH = 64
#: Disagreement allowed between an exact unitary and the dense unitary of the Qiskit-bound circuit.
_TRIPWIRE = 1e-8


class BindingError(ValueError):
    """Invalid ``bindings`` (QA904)."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class Declined(Exception):
    """The all-values proof cannot be attempted for these circuits (the reason is the message)."""


# --------------------------------------------------------------------------- bindings


def _parameters(circuit: Any) -> list[Any]:
    try:
        from qiskit import QuantumCircuit
    except ImportError:  # pragma: no cover
        return []
    if not isinstance(circuit, QuantumCircuit):
        return []
    return list(circuit.parameters)


def has_parameters(*circuits: Any) -> bool:
    """True when any of ``circuits`` is a QuantumCircuit with unbound parameters."""
    return any(_parameters(c) for c in circuits)


_PI_TEXT = re.compile(r"^\s*([+-]?)\s*(?:(\d+(?:\.\d*)?|\.\d+)\s*\*?\s*)?pi\s*(?:/\s*(\d+(?:\.\d*)?|\.\d+))?\s*$")


def _value(raw: Any, name: str) -> float:
    if isinstance(raw, bool):
        raise BindingError(f"the value of parameter {name!r} must be a number, got {raw!r}")
    if isinstance(raw, str):
        match = _PI_TEXT.match(raw.lower())
        try:
            if match:
                sign, head, den = match.groups()
                value = math.pi if head is None else float(head) * math.pi
                if den is not None:
                    value /= float(den)
                value = -value if sign == "-" else value
            else:
                value = float(raw)
        except (ValueError, ZeroDivisionError):
            raise BindingError(
                f"the value of parameter {name!r} is {raw!r}, not a number",
                hint="Use a number, or a multiple of pi written like 'pi/4', '-3*pi/8', '2*pi'.",
            ) from None
    else:
        if isinstance(raw, complex) or (hasattr(raw, "imag") and not isinstance(raw, (int, float))
                                        and getattr(raw, "imag", 0) != 0):
            raise BindingError(f"the value of parameter {name!r} must be real, got {raw!r}")
        try:
            value = float(raw)
        except (TypeError, ValueError):
            raise BindingError(f"the value of parameter {name!r} must be a number, got {raw!r}") from None
    if not math.isfinite(value):
        raise BindingError(f"the value of parameter {name!r} must be finite, got {raw!r}")
    return value


def parse_bindings(bindings: Any) -> tuple[list[dict[str, float]], bool]:
    """``(list of {name: float}, was a list)`` for the ``bindings`` argument. Raises :class:`BindingError`."""
    hint = ("Pass one dict like {\"theta\": 0.5, \"phi\": \"pi/4\"} (one check) or a list of such dicts "
            "(one check per dict).")
    many = isinstance(bindings, (list, tuple))
    items = list(bindings) if many else [bindings]
    if many and not items:
        raise BindingError("bindings is an empty list: there is nothing to check", hint=hint)
    out = []
    for position, item in enumerate(items):
        if not isinstance(item, dict):
            where = f"bindings[{position}]" if many else "bindings"
            raise BindingError(f"{where} must be a dict of parameter values, got {type(item).__name__}", hint=hint)
        one: dict[str, float] = {}
        for key, raw in item.items():
            name = key if isinstance(key, str) else getattr(key, "name", None)
            if not isinstance(name, str):
                raise BindingError(f"a binding key must be a parameter or its name, got {key!r}", hint=hint)
            if name in one:
                raise BindingError(f"parameter {name!r} is bound twice")
            one[name] = _value(raw, name)
        out.append(one)
    return out, many


def bind(circuit: Any, binding: dict[str, float], what: str = "circuit") -> Any:
    """``circuit`` with its parameters bound by name (anything that is not a parameterised circuit: unchanged)."""
    parameters = _parameters(circuit)
    if not parameters:
        return circuit
    missing = sorted(p.name for p in parameters if p.name not in binding)
    if missing:
        raise BindingError(
            f"{what} has parameters without a value in bindings: {', '.join(missing)}",
            hint="Every parameter must be bound; the circuit's parameters are: "
                 + ", ".join(sorted(p.name for p in parameters)) + ".",
        )
    return circuit.assign_parameters({p: binding[p.name] for p in parameters}, inplace=False)


def _check_names(circuits: Sequence[Any], bindings: Sequence[dict[str, float]]) -> None:
    known = {p.name for c in circuits for p in _parameters(c)}
    for position, one in enumerate(bindings):
        unknown = sorted(set(one) - known)
        if unknown:
            where = f"bindings[{position}]" if len(bindings) > 1 else "bindings"
            raise BindingError(
                f"{where} names parameters that no circuit has: {', '.join(unknown)}",
                hint="The parameters are: " + (", ".join(sorted(known)) if known else "(none: the circuit has no "
                                                                                     "unbound parameters)") + ".",
            )


def _rejected(tool: str, exc: BindingError) -> CheckResult:
    from qassert.engines.session import no_engine

    return no_engine(input_error(tool, exc.message, hint=exc.hint), "the bindings argument was rejected")


def with_bindings(tool: str, run: Callable[..., CheckResult], circuits: Sequence[Any], bindings: Any,
                  labels: Sequence[str] | None = None) -> CheckResult:
    """Run ``run(*bound circuits)`` for the binding(s); see the module docstring for the aggregate verdict."""
    labels = list(labels) if labels is not None else ["circuit"] * len(circuits)
    try:
        parsed, many = parse_bindings(bindings)
        _check_names(circuits, parsed)
        bound_sets = [[bind(c, one, label) for c, label in zip(circuits, labels)] for one in parsed]
    except BindingError as exc:
        return _rejected(tool, exc)
    except Exception as exc:  # noqa: BLE001 - Qiskit refused the assignment
        return _rejected(tool, BindingError(f"the parameters could not be bound: {type(exc).__name__}: {exc}"))
    results = []
    for one, bound in zip(parsed, bound_sets):
        result = run(*bound)
        result.details["bindings"] = dict(one)
        result.details["bindings_repr"] = _exact_text(one)
        results.append(result)
    if not many:
        return results[0]
    return _aggregate(tool, parsed, results)


def _aggregate(tool: str, bindings: list[dict[str, float]], results: list[CheckResult]) -> CheckResult:
    from qassert.engines.verdict import CONFIDENCES
    from qassert.engines.session import no_engine

    def rank(confidence: str) -> int:
        return CONFIDENCES.index(confidence) if confidence in CONFIDENCES else len(CONFIDENCES)

    counts = {v: sum(1 for r in results if r.verdict == v) for v in ("pass", "fail", "inconclusive", "error")}
    if counts["error"]:
        verdict, confidence = "error", "none"
    elif counts["fail"]:
        verdict = "fail"
        confidence = min((r.confidence for r in results if r.verdict == "fail"), key=rank)
    elif counts["pass"] == len(results):
        verdict = "pass"
        confidence = max((r.confidence for r in results), key=rank)
    else:
        verdict, confidence = "inconclusive", "none"
    tally = ", ".join(f"{n} {v}" for v, n in counts.items() if n)
    summary = f"{len(results)} bindings: {tally}."
    decisive = next((i for i, r in enumerate(results) if r.verdict == verdict), None) if verdict != "pass" else None
    findings: list[Finding] = []
    if decisive is not None:
        summary += f" First {verdict} at bindings[{decisive}] = {_shown(bindings[decisive])}: {results[decisive].summary}"
        shown = 0
        for i, r in enumerate(results):
            if r.verdict != verdict:
                continue
            if shown == 5:
                break
            shown += 1
            for f in r.findings:
                location = dict(f.location or {})
                location["binding_index"] = i
                findings.append(Finding(f.code, f"bindings[{i}]: {f.message}", f.severity, f.hint, location, f.data))
    details: dict[str, Any] = {
        "bindings": [dict(one) for one in bindings],
        "bindings_repr": [_exact_text(one) for one in bindings],
        "aggregate": {
            "rule": "error if any binding errors; else fail if any fails; else pass only if all pass; else "
                    "inconclusive",
            "counts": counts,
            "verdicts": [r.verdict for r in results],
        },
        "results": [_member(i, one, r) for i, (one, r) in enumerate(zip(bindings, results))],
    }
    metrics = {"num_bindings": len(results), "num_pass": counts["pass"], "num_fail": counts["fail"],
               "num_inconclusive": counts["inconclusive"], "num_error": counts["error"]}
    out = CheckResult(tool, verdict, summary, confidence=confidence, metrics=metrics, findings=findings,  # type: ignore[arg-type]
                      details=details)
    return no_engine(out, "one check per binding: each entry of details.results has its own details.engine")


def _member(index: int, binding: dict[str, float], result: CheckResult) -> dict[str, Any]:
    data = result.to_dict()
    data.pop("qassert_version", None)
    data.pop("tool", None)
    return {"index": index, "bindings": dict(binding), "bindings_repr": _exact_text(binding), **data}


def _exact_text(binding: dict[str, float]) -> dict[str, str]:
    """The values as text that reads back to the same floats (JSON output rounds numbers to 10 decimals)."""
    return {name: repr(float(value)) for name, value in binding.items()}


def _shown(binding: dict[str, float]) -> str:
    return "{" + ", ".join(f"{k}: {v!r}" for k, v in sorted(binding.items())) + "}"


# --------------------------------------------------------------------------- affine angles


#: Largest denominator of a rational a float coefficient is read as (see :func:`_constant`).
MAX_COEFFICIENT_DENOMINATOR = 64


@dataclass
class _Affine:
    """``rat + pi * pi_part + sum_name (r + pi * s) * name`` with rational ``rat, pi_part, r, s``.

    ``notes`` lists the floats that were *read* as a number they are not exactly (``pi*m/2^k``, ``p/q``).
    """

    rat: Fraction = Fraction(0)
    pi: Fraction = Fraction(0)
    coef: dict[str, tuple[Fraction, Fraction]] = field(default_factory=dict)
    notes: tuple[str, ...] = ()

    def is_constant(self) -> bool:
        return not self.coef

    def scaled(self, r: Fraction, s: Fraction, notes: tuple[str, ...] = ()) -> "_Affine":
        """``self * (r + pi * s)``; declines when ``pi**2`` would appear."""
        if s and (self.pi or any(c[1] for c in self.coef.values())):
            raise Declined("an angle contains pi**2 (a product of two multiples of pi)")
        coef = {}
        for name, (cr, cs) in self.coef.items():
            value = (cr * r, cs * r + cr * s)
            if value != (0, 0):
                coef[name] = value
        return _Affine(self.rat * r, self.pi * r + self.rat * s, coef, self.notes + notes)

    def plus(self, other: "_Affine", sign: int = 1) -> "_Affine":
        coef = dict(self.coef)
        for name, (cr, cs) in other.coef.items():
            r, s = coef.get(name, (Fraction(0), Fraction(0)))
            value = (r + sign * cr, s + sign * cs)
            if value == (0, 0):
                coef.pop(name, None)
            else:
                coef[name] = value
        return _Affine(self.rat + sign * other.rat, self.pi + sign * other.pi, coef, self.notes + other.notes)

    def value(self, binding: dict[str, float]) -> float:
        total = float(self.rat) + math.pi * float(self.pi)
        for name, (r, s) in self.coef.items():
            total += (float(r) + math.pi * float(s)) * binding[name]
        return total


def _constant(value: Any) -> _Affine:
    """A number of an angle expression, exactly.

    Integers and ``Fraction`` are themselves. A float is, in this order:

    * an integer, or a binary fraction with a denominator up to ``2**20`` (``0.5``, ``1.125``): itself;
    * ``pi*m/2^k``, when :func:`qassert.core._cyclo.recognise_angle` reads it so (within 8 ulp);
    * ``p/q`` with ``q <= 64`` when it is exactly the double nearest to ``p/q`` (``0.1``, ``1.3333333333333333``:
      Qiskit folds ``(4*a)/3`` into that float);
    * ``pi*p/q`` with ``q <= 64`` when it is within 8 ulp of it (``2.0943951023931953`` for ``2*pi/3``);
    * otherwise the binary fraction it is.

    The last three readings but one are interpretations and are recorded in ``notes``.
    """
    if isinstance(value, bool):
        raise Declined("a boolean appears in an angle expression")
    if isinstance(value, int):
        return _Affine(Fraction(value))
    if isinstance(value, Fraction):
        return _Affine(value)
    if isinstance(value, complex):
        if value.imag != 0:
            raise Declined("an angle expression has a complex constant")
        value = value.real
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise Declined(f"an angle expression holds {value!r}, which is not a number") from None
    if not math.isfinite(number):
        raise Declined("an angle expression has a constant that is not finite")
    if number == 0.0:
        return _Affine()
    exact = Fraction(number)
    if exact.denominator <= 2**20 and abs(exact.numerator) < 2**53:
        return _Affine(exact)
    for max_k in (10, _MAX_K):
        found = _cyclo.recognise_angle(number, max_k)
        if found is not None:
            m, k = found
            return _Affine(pi=Fraction(m, 2**k), notes=(f"{number!r} read as pi*{Fraction(m, 2**k)}",))
    simple = exact.limit_denominator(MAX_COEFFICIENT_DENOMINATOR)
    if simple != 0 and simple.numerator / simple.denominator == number:
        return _Affine(simple, notes=(f"{number!r} read as {simple}",))
    tolerance = _cyclo.ANGLE_TOLERANCE_ULPS * Fraction(math.ulp(number))
    over_pi = (exact / _cyclo.PI_LOW).limit_denominator(MAX_COEFFICIENT_DENOMINATOR)
    if over_pi != 0 and all(abs(exact - bound * over_pi) <= tolerance for bound in (_cyclo.PI_LOW, _cyclo.PI_HIGH)):
        return _Affine(pi=over_pi, notes=(f"{number!r} read as pi*{over_pi}",))
    return _Affine(exact)


def _is_symbolic(value: Any) -> bool:
    try:
        return bool(getattr(value, "parameters", None))
    except Exception:  # noqa: BLE001
        return True


def _parse(expression: Any) -> _Affine:
    """The exact affine form of a Qiskit parameter expression (or number); :class:`Declined` otherwise."""
    from qiskit.circuit import Parameter, ParameterExpression

    if not isinstance(expression, ParameterExpression):
        return _constant(expression)
    if isinstance(expression, Parameter):
        return _Affine(coef={expression.name: (Fraction(1), Fraction(0))})
    if not expression.parameters:
        try:
            return _constant(expression.numeric())
        except Declined:
            raise
        except Exception:  # noqa: BLE001
            return _constant(complex(expression))
    try:
        if expression.is_symbol():
            (parameter,) = tuple(expression.parameters)
            return _Affine(coef={parameter.name: (Fraction(1), Fraction(0))})
    except Declined:
        raise
    except Exception:  # noqa: BLE001 - older / newer Qiskit: fall through to the replay
        pass
    try:
        replay = list(expression._qpy_replay)
        from qiskit.circuit.parameterexpression import OpCode
    except Exception as exc:  # noqa: BLE001
        raise Declined(f"this Qiskit version does not expose the structure of parameter expressions "
                       f"({type(exc).__name__})") from None
    binary = {OpCode.ADD: "add", OpCode.SUB: "sub", OpCode.MUL: "mul", OpCode.DIV: "div",
              OpCode.RSUB: "rsub", OpCode.RDIV: "rdiv"}
    stack: list[_Affine] = []
    for step in replay:
        for operand in (step.lhs, step.rhs):
            if operand is not None:
                stack.append(_parse(operand))
        kind = binary.get(step.op)
        if kind is None:
            raise Declined(f"an angle is not an affine function of the parameters: {expression} "
                           f"(operation {getattr(step.op, 'name', step.op)})")
        if len(stack) < 2:
            raise Declined("the structure of a parameter expression could not be read")
        rhs = stack.pop()
        lhs = stack.pop()
        if kind in ("rsub", "rdiv"):
            lhs, rhs = rhs, lhs
            kind = kind[1:]
        if kind == "add":
            stack.append(lhs.plus(rhs))
        elif kind == "sub":
            stack.append(lhs.plus(rhs, -1))
        elif kind == "mul":
            if lhs.is_constant():
                stack.append(rhs.scaled(lhs.rat, lhs.pi, lhs.notes))
            elif rhs.is_constant():
                stack.append(lhs.scaled(rhs.rat, rhs.pi, rhs.notes))
            else:
                raise Declined(f"an angle is not an affine function of the parameters: {expression} "
                               "(a product of parameters)")
        else:
            if not rhs.is_constant():
                raise Declined(f"an angle is not an affine function of the parameters: {expression} "
                               "(a division by a parameter)")
            if rhs.pi == 0 and rhs.rat != 0:
                stack.append(lhs.scaled(1 / rhs.rat, Fraction(0), rhs.notes))
            elif rhs.rat == 0 and rhs.pi != 0 and lhs.rat == 0 and all(c[0] == 0 for c in lhs.coef.values()):
                # (pi * x) / (pi * s) = x / s
                stack.append(_Affine(lhs.pi / rhs.pi, Fraction(0),
                                     {name: (c[1] / rhs.pi, Fraction(0)) for name, c in lhs.coef.items()},
                                     lhs.notes + rhs.notes))
            else:
                raise Declined(f"an angle divides by a constant that cannot be handled exactly: {expression}")
    if len(stack) != 1:
        raise Declined("the structure of a parameter expression could not be read")
    form = stack[0]
    _verify_form(expression, form)
    return form


def _verify_form(expression: Any, form: _Affine) -> None:
    """Compare the parsed form with Qiskit's own evaluation at three points (a guard, not part of the proof)."""
    parameters = sorted(expression.parameters, key=lambda p: p.name)
    if set(form.coef) - {p.name for p in parameters}:
        raise Declined("internal: a parsed angle names a parameter the expression does not have")
    rng = random.Random("qassert-affine")
    for _ in range(3):
        binding = {p.name: rng.uniform(-2.0, 2.0) for p in parameters}
        try:
            reference = complex(expression.bind({p: binding[p.name] for p in parameters}))
        except Exception as exc:  # noqa: BLE001
            raise Declined(f"a parameter expression could not be evaluated ({type(exc).__name__})") from None
        mine = form.value(binding)
        if abs(reference - mine) > 1e-9 * (1.0 + abs(mine)):
            raise Declined(f"internal: the parsed form of the angle {expression} disagrees with Qiskit's evaluation")


# --------------------------------------------------------------------------- templates

HALF, FULL, RPHI = "half", "full", "rphi"

_leaf_tables: tuple[dict[Any, tuple[str, ...]], frozenset[Any], Any] | None = None


def _leaf_classes() -> tuple[dict[Any, tuple[str, ...]], frozenset[Any], Any]:
    """``({uncontrolled class: role of each angle}, {controlled classes}, CUGate)``.

    Roles say which powers of ``z = exp(i * angle / 2)`` the matrix entries
    hold: ``half`` ``z^-1, z^1``; ``full`` ``1, z^2``; ``rphi`` ``z^-2, 1,
    z^2``. They must agree with the matrices of
    :data:`qassert.core._exactsim._BUILDERS`, which is what is simulated.
    """
    global _leaf_tables
    if _leaf_tables is None:
        import warnings

        import qiskit.circuit.library as lib

        native = {
            lib.RZGate: (HALF,), lib.RXGate: (HALF,), lib.RYGate: (HALF,), lib.RZZGate: (HALF,),
            lib.PhaseGate: (FULL,), lib.U1Gate: (FULL,), lib.GlobalPhaseGate: (FULL,),
            lib.RGate: (HALF, RPHI), lib.UGate: (HALF, FULL, FULL), lib.U3Gate: (HALF, FULL, FULL),
            lib.U2Gate: (FULL, FULL),
        }
        names = ("CPhaseGate", "CU1Gate", "CU3Gate", "CRXGate", "CRYGate", "CRZGate", "MCPhaseGate", "MCU1Gate")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            controlled = frozenset(cls for cls in (getattr(lib, n, None) for n in names) if cls is not None)
        _leaf_tables = (native, controlled, lib.CUGate)
    return _leaf_tables


@dataclass
class _Slot:
    """One parameter-dependent leaf gate of a template."""

    position: int  # index into Template.items; -1: the circuit's global phase
    forms: list[_Affine]
    roles: tuple[str, ...]
    controlled: bool
    name: str


@dataclass
class _Template:
    circuit: Any  # the original circuit (registers, layout)
    items: list[tuple[Any, tuple[Any, ...], tuple[Any, ...]]] = field(default_factory=list)
    slots: list[_Slot] = field(default_factory=list)
    phase: float = 0.0  # numeric global phase, definitions included


def _roles(operation: Any) -> tuple[tuple[str, ...], bool] | None:
    from qiskit.circuit import ControlledGate

    if not _sim.is_standard_gate(operation):
        return None
    native, controlled, cu_class = _leaf_classes()
    cls = getattr(operation, "base_class", type(operation))
    count = len(getattr(operation, "params", []) or [])
    if cls in native and len(native[cls]) == count:
        return native[cls], False
    if cls is cu_class and count == 4 and isinstance(operation, ControlledGate):
        return (HALF, FULL, FULL, FULL), True
    if cls in controlled and isinstance(operation, ControlledGate):
        base = operation.base_gate
        base_cls = getattr(base, "base_class", type(base))
        if base is not None and _sim.is_standard_gate(base) and base_cls in native and len(native[base_cls]) == count:
            return native[base_cls], True
    return None


def _build_template(circuit: Any) -> _Template:
    from qiskit import QuantumCircuit
    from qiskit.circuit import ControlFlowOp

    template = _Template(circuit)

    def phase(value: Any, where: str) -> None:
        if _is_symbolic(value):
            template.slots.append(_Slot(-1, [_parse(value)], (FULL,), False, f"global phase of {where}"))
        else:
            template.phase += float(value)

    def add(operation: Any, qubits: tuple[Any, ...], clbits: tuple[Any, ...], depth: int, path: str) -> None:
        name = str(getattr(operation, "name", "?"))
        here = name if not path else f"{path} > {name}"
        params = list(getattr(operation, "params", []) or [])
        if not any(_is_symbolic(p) for p in params):
            template.items.append((operation, qubits, clbits))
            return
        if isinstance(operation, ControlFlowOp):
            raise Declined(f"a control-flow operation ('{here}') depends on the parameters")
        if clbits:
            raise Declined(f"the parameterised operation '{here}' uses classical bits")
        if depth > _MAX_DEPTH:
            raise Declined(f"gate definitions are nested more than {_MAX_DEPTH} deep at '{here}'")
        roles = _roles(operation)
        if roles is not None and name == "global_phase" and not qubits and len(params) == 1:
            phase(params[0], "a global_phase gate")
            return
        if roles is not None:
            template.slots.append(_Slot(len(template.items), [_parse(p) for p in params], roles[0], roles[1], here))
            template.items.append((operation, qubits, clbits))
            return
        try:
            definition = getattr(operation, "definition", None)
        except Exception as exc:  # noqa: BLE001
            raise Declined(f"the parameterised gate '{here}' has no usable definition ({type(exc).__name__})") from None
        if not isinstance(definition, QuantumCircuit):
            raise Declined(f"the parameterised gate '{here}' has no gate-level definition")
        if definition.num_qubits != len(qubits) or definition.num_clbits:
            raise Declined(f"the definition of the parameterised gate '{here}' cannot be expanded")
        position = {q: j for j, q in enumerate(definition.qubits)}
        for sub in definition.data:
            if sub.clbits:
                raise Declined(f"the definition of '{here}' uses classical bits")
            add(sub.operation, tuple(qubits[position[q]] for q in sub.qubits), (), depth + 1, here)
        phase(definition.global_phase, f"the definition of '{here}'")

    for instruction in circuit.data:
        add(instruction.operation, tuple(instruction.qubits), tuple(instruction.clbits), 0, "")
    phase(circuit.global_phase, "the circuit")
    return template


# --------------------------------------------------------------------------- the grid


@dataclass
class _Variable:
    name: str
    in_pi: bool  # coefficients are rational multiples of pi (theta itself is then a plain number)
    q: int  # common denominator of the coefficients
    exponents: list[int] = field(default_factory=list)  # E_j
    g: int = 1
    points: int = 1  # K_j
    n: int = 1  # N_j, a power of two >= K_j

    def psi_over_pi(self, t: int) -> Fraction:
        """``s * theta / pi`` at grid point ``t`` (``s`` = 1, or pi when ``in_pi``)."""
        return Fraction(4 * self.q * t, self.g * self.n)

    def theta(self, t: int) -> float:
        value = self.psi_over_pi(t)
        return float(value) if self.in_pi else math.pi * value.numerator / value.denominator


def _gate_exponents(slot: _Slot, variable: _Variable) -> set[int]:
    """Exponents of ``z`` (for ``variable``) that the entries of the slot's gate can hold."""
    out = {0}
    for form, role in zip(slot.forms, slot.roles):
        c = form.coef.get(variable.name)
        if c is None:
            continue
        n = (c[1] if variable.in_pi else c[0]) * variable.q
        if n.denominator != 1:
            raise Declined("internal: a coefficient is not an integer after scaling")
        n = int(n)
        if n == 0:
            continue
        steps = {HALF: (-n, n), FULL: (0, 2 * n), RPHI: (-2 * n, 0, 2 * n)}[role]
        out = {e + s for e in out for s in steps}
    if slot.controlled:
        out.add(0)
    return out


def _circuit_exponents(template: _Template, variable: _Variable, skip_phase: bool) -> set[int]:
    total = {0}
    for slot in template.slots:
        if skip_phase and slot.position < 0:
            continue
        gate = _gate_exponents(slot, variable)
        if gate == {0}:
            continue
        total = {e + s for e in total for s in gate}
        if max(total) - min(total) > _MAX_SPAN:
            raise Declined(
                f"parameter {variable.name!r} enters with too high a frequency for a proof on a grid "
                f"(more than {_MAX_SPAN} Fourier modes)"
            )
    return total


def _variables(templates: Sequence[_Template], skip_phase: bool, strict: bool) -> list[_Variable]:
    kinds: dict[str, set[bool]] = {}
    denominators: dict[str, int] = {}
    for template in templates:
        for slot in template.slots:
            if skip_phase and slot.position < 0:
                continue
            for form in slot.forms:
                if form.rat != 0:
                    raise Declined(
                        f"the angle of '{slot.name}' has a constant term that is not a multiple of pi "
                        f"({float(form.rat)!r} rad), so no grid point can be evaluated exactly"
                    )
                for name, (r, s) in form.coef.items():
                    if r != 0 and s != 0:
                        raise Declined(f"parameter {name!r} has a coefficient that mixes a rational and a multiple of pi")
                    kinds.setdefault(name, set()).add(s != 0)
                    value = s if s != 0 else r
                    denominators[name] = math.lcm(denominators.get(name, 1), value.denominator)
    out = []
    for name in sorted(kinds):
        if len(kinds[name]) != 1:
            raise Declined(
                f"parameter {name!r} is multiplied by rational numbers in some angles and by multiples of pi in "
                "others: the angles are not commensurate"
            )
        variable = _Variable(name, kinds[name].pop(), denominators[name])
        sets = [_circuit_exponents(t, variable, skip_phase) for t in templates]
        if strict:
            exponents = set().union(*sets)
        else:
            exponents = {0}
            for one in sets:
                exponents = {e + s for e in exponents for s in one}
        low = min(exponents)
        g = 0
        for e in exponents:
            g = math.gcd(g, e - low)
        variable.exponents = sorted(exponents)
        variable.g = g or 1
        variable.points = (max(exponents) - low) // variable.g + 1
        if variable.points > _MAX_SPAN:
            raise Declined(f"parameter {name!r} needs {variable.points} grid points on its own")
        variable.n = 1 << (variable.points - 1).bit_length()
        out.append(variable)
    return out


def _dyadic(value: Fraction) -> tuple[int, int]:
    """``(m, k)`` with ``value = m / 2**k`` in lowest terms; declines for any other rational."""
    den = value.denominator
    if den & (den - 1):
        raise Declined("internal: an angle at a grid point is not a dyadic multiple of pi")
    return value.numerator, den.bit_length() - 1


def _exact_angle(form: _Affine, variables: Sequence[_Variable], point: Sequence[int]) -> tuple[int, int]:
    """The angle ``form`` at a grid point as ``pi * m / 2**k`` (reduced modulo ``4 pi``)."""
    total = form.pi
    for variable, t in zip(variables, point):
        c = form.coef.get(variable.name)
        if c is not None:
            total += (c[1] if variable.in_pi else c[0]) * variable.psi_over_pi(t)
    total = total % 4
    if total > 2:
        total -= 4
    return _dyadic(total)


def _angle_float(m: int, k: int, max_k: int) -> float:
    value = math.pi * m / 2**k if m else 0.0
    if m and _cyclo.recognise_angle(value, max_k) != (m, k):
        raise Declined("internal: a grid angle is not read back as the angle that was meant")
    return value


def _instantiate(template: _Template, variables: Sequence[_Variable], point: Sequence[int], max_k: int,
                 skip_phase: bool) -> Any:
    """The template's circuit at a grid point, every parameterised angle set to the float of its exact value."""
    circuit = template.circuit.copy_empty_like()
    replaced: dict[int, Any] = {}
    phase_total = Fraction(0)
    for slot in template.slots:
        if slot.position < 0 and skip_phase:
            continue
        values = [_exact_angle(form, variables, point) for form in slot.forms]
        if slot.position < 0:
            phase_total += Fraction(values[0][0], 2 ** values[0][1])
            continue
        floats = [_angle_float(m, k, max_k) for m, k in values]
        operation = template.items[slot.position][0]
        if slot.controlled:
            new = operation.to_mutable()
            new.params = floats
        else:
            new = getattr(operation, "base_class", type(operation))(*floats)
        if any(_is_symbolic(p) for p in new.params):
            raise Declined("internal: a gate kept a parameter after its angles were set")
        replaced[slot.position] = new
    for position, (operation, qubits, clbits) in enumerate(template.items):
        circuit.append(replaced.get(position, operation), qubits, clbits)
    if skip_phase:
        circuit.global_phase = 0.0  # the comparison is up to a global phase: none is simulated
    else:
        phase_m, phase_k = _dyadic(phase_total % 2)
        circuit.global_phase = template.phase + _angle_float(phase_m, phase_k, max_k)
    if circuit.parameters:
        raise Declined("a parameter is used outside the angles of the gates (it is still unbound at a grid point)")
    return circuit


def _needed_k(templates: Sequence[_Template], variables: Sequence[_Variable], skip_phase: bool) -> int:
    """Largest ``k`` of any gate angle ``pi*m/2^k`` over the grid."""
    need = 0
    steps = [Fraction(4 * v.q, v.g * v.n) for v in variables]
    for template in templates:
        for slot in template.slots:
            if skip_phase and slot.position < 0:
                continue
            for form in slot.forms:
                if form.pi.denominator & (form.pi.denominator - 1):
                    raise Declined(
                        f"the angle of '{slot.name}' has the constant term pi*{form.pi}, which is not a multiple "
                        "of pi/2^k, so no grid point can be evaluated exactly"
                    )
                need = max(need, _dyadic(form.pi)[1])
                for variable, step in zip(variables, steps):
                    c = form.coef.get(variable.name)
                    if c is not None:
                        need = max(need, _dyadic((c[1] if variable.in_pi else c[0]) * step)[1])
    return need


def _framed(a: Any, b: Any) -> tuple[_sim.Prepared, _sim.Prepared]:
    """Both circuits in the common frame ``equiv`` compares them in (same steps as ``equiv._equiv``)."""
    prepared = []
    for label, circuit in (("a", a), ("b", b)):
        prep = _sim.prepare(circuit, allow_state_prep=False, what=f"circuit {label}")
        if prep.unsupported is not None:
            raise Declined(f"circuit {label} is not unitary ({prep.unsupported.reason})")
        prep = _sim.to_virtual_order(circuit, prep)
        if prep.unsupported is not None or _sim.hides_nonunitary(prep):
            raise Declined(f"circuit {label} is not unitary")
        prepared.append(prep)
    pa, pb = prepared
    full = max(pa.num_qubits, pb.num_qubits)
    pa.num_qubits = pb.num_qubits = full
    active = sorted(_sim.touched_qubits(pa) | _sim.touched_qubits(pb)) or [0]
    if len(active) < full:
        pa, pb = _sim.restrict_qubits(pa, active), _sim.restrict_qubits(pb, active)
    return pa, pb


def _points(variables: Sequence[_Variable]):
    import itertools

    return itertools.product(*[range(v.points) for v in variables])


# --------------------------------------------------------------------------- the check


def _sample_bindings(names: Sequence[str]) -> list[dict[str, float]]:
    out = []
    for i in range(SAMPLES):
        rng = random.Random(f"qassert-symbolic-sample-{i}")
        out.append({name: rng.uniform(-math.pi, math.pi) for name in names})
    return out


def _engine_record(reason: str, proven: bool, forced: bool = False) -> dict[str, Any]:
    """``details.engine`` of the all-values result. By default the record names the engine that evaluated the
    grid (``exact``), as it did before the proof was also an engine; with ``engine="symbolic"`` (``forced``)
    it names that engine."""
    from qassert._version import __version__

    if forced:
        return {
            "name": "symbolic",
            "version": __version__,
            "guarantee": "proven" if proven else None,
            "operation": "equivalence_proof",
            "selection": {"mode": "forced", "requested": "symbolic", "reason": reason},
        }
    return {
        "name": "exact" if proven else None,
        "version": __version__ if proven else None,
        "guarantee": "proven" if proven else None,
        "operation": "exact_unitary" if proven else None,
        "selection": {"mode": "symbolic", "reason": reason},
    }


def _same_up_to_phase(x: Any, y: Any, strict: bool) -> bool:
    import numpy as np

    if x.shape != y.shape:
        return False
    if not strict:
        pivot = np.unravel_index(int(np.argmax(np.abs(x))), x.shape)
        if abs(x[pivot]) < 1e-12 or abs(y[pivot]) < 1e-12:
            return False
        y = y * (x[pivot] / abs(x[pivot])) / (y[pivot] / abs(y[pivot]))
    return bool(np.max(np.abs(x - y)) <= _TRIPWIRE)


def symbolic_equiv(a: Any, b: Any, check: Callable[[Any, Any], CheckResult], *, up_to_global_phase: bool = True,
                   instrument: bool = False, forced: bool = False) -> CheckResult:
    """Equivalence of two parameterised circuits for all parameter values; see the module docstring.

    ``check(a_bound, b_bound)`` is the ordinary ``equiv`` with the caller's
    options. ``instrument`` says that the caller asked for an instrument
    comparison (no proof is attempted then). ``forced``: the caller asked for
    ``engine="symbolic"``; ``details.engine`` then names that engine.
    """
    tool = "equiv"
    names = sorted({p.name for c in (a, b) for p in _parameters(c)})
    symbolic: dict[str, Any] = {
        "question": "is equiv(a, b) a pass for every real value of the parameters?",
        "parameters": names,
    }

    def bound(binding: dict[str, float]) -> tuple[Any, Any]:
        return bind(a, binding, "circuit a"), bind(b, binding, "circuit b")

    def finish(result: CheckResult, record: dict[str, Any]) -> CheckResult:
        result.details["symbolic"] = symbolic
        result.details["engine"] = record
        return result

    def failed(result: CheckResult, binding: dict[str, float], how: str) -> CheckResult:
        """The ordinary check's fail at ``binding``, as the fail of the all-values question."""
        finding = Finding(
            "QA209",
            f"The circuits are not equivalent at the parameter values {_shown(binding)} ({how}).",
            hint="Reproduce with bindings=" + _shown(binding) + "; the findings that follow describe the "
                 "difference at these values.",
            data={"counterexample": {"bindings": dict(binding), "bindings_repr": _exact_text(binding),
                                     "found_by": how}},
        )
        symbolic["decided_by"] = "counterexample"
        symbolic["counterexample"] = dict(binding)
        engine = result.details.get("engine")
        out = CheckResult(
            tool, "fail", f"Not equivalent for all parameter values: at {_shown(binding)}: {result.summary}",
            confidence=result.confidence, metrics=dict(result.metrics), findings=[finding] + list(result.findings),
            details=dict(result.details),
        )
        out.details["bindings"] = dict(binding)
        out.details["bindings_repr"] = _exact_text(binding)
        out.details["symbolic"] = symbolic
        out.details["engine"] = engine
        return out

    def problem(result: CheckResult, binding: dict[str, float]) -> CheckResult:
        result.summary = f"At the parameter values {_shown(binding)}: {result.summary}"
        result.details["bindings"] = dict(binding)
        result.details["bindings_repr"] = _exact_text(binding)
        result.details["symbolic"] = symbolic
        return result

    # ---- 1. generic bindings: a concrete fail when the circuits differ
    samples: list[dict[str, Any]] = []
    symbolic["samples"] = samples
    sample_note: str | None = None
    for binding in _sample_bindings(names):
        result = check(*bound(binding))
        if result.verdict == "error":
            if any(f.code == "QA906" for f in result.findings):
                # a forced engine that cannot simulate generic angles (engine="exact"): go on without samples
                sample_note = "the chosen engine cannot check generic parameter values: " + result.summary
                break
            return problem(result, binding)
        samples.append({"bindings": dict(binding), "verdict": result.verdict, "confidence": result.confidence})
        if result.verdict == "fail":
            return failed(result, binding, "a sampled binding")
    if sample_note is not None:
        symbolic["samples_note"] = sample_note

    # ---- 2. the proof
    try:
        if instrument:
            raise Declined("an instrument comparison (input_qubits / output_qubits / output_clbits) was asked for")
        outcome = _prove(a, b, check, bound, up_to_global_phase, symbolic)
    except Declined as exc:
        outcome = None
        reason = str(exc)
    if isinstance(outcome, tuple):
        kind, payload = outcome
        if kind == "fail":
            result, binding = payload
            return failed(result, binding, "a grid point of the proof")
        if kind == "problem":
            result, binding = payload
            return problem(result, binding)
        if kind == "pass":
            reference, info = payload
            symbolic["decided_by"] = "proof"
            what = {"measured": "as measured circuits (up to a diagonal phase before measurement)",
                    "phase": "up to a global phase", "strict": "including the global phase"}[symbolic["criterion"]]
            summary = (
                f"Equivalent {what} for all values of the parameter(s) {', '.join(names)}: proved by "
                f"{symbolic['grid_points']} exact evaluation(s) on a grid."
            )
            findings = list(info)
            metrics = {k: v for k, v in reference.metrics.items() if k in ("num_qubits_a", "num_qubits_b")}
            metrics["grid_points"] = symbolic["grid_points"]
            out = CheckResult(tool, "pass", summary, confidence="proven", metrics=metrics, findings=findings,
                              details={k: v for k, v in reference.details.items()
                                       if k in ("bit_order", "num_qubits_compared", "up_to_global_phase",
                                                "layout_applied", "padding", "measurements_stripped",
                                                "measurement_map", "compare", "atol", "idle_qubits_skipped")})
            # the proof method by its name, whatever engine the record below names (`exact`, which
            # evaluated the grid, unless engine="symbolic" was asked for)
            out.details["proof"] = {
                "evidence": "symbolic",
                "engine": "symbolic",
                "scope": "all parameter values",
                "grid_points": symbolic["grid_points"],
                "evaluated_by": "exact",
            }
            return finish(out, _engine_record(
                "equivalence for all parameter values was proved by exact evaluation on a grid "
                "(qassert.core._params)", True, forced))
        reason = payload  # "undecided": a reason string

    # ---- 3. not proved
    passed = sum(1 for s in samples if s["verdict"] == "pass")
    symbolic["decided_by"] = None
    symbolic["not_proven_because"] = reason
    evidence = (
        f"The circuits agree at {passed} of {len(samples)} sampled binding(s); that is evidence, not a proof."
        if samples else "No binding could be checked."
    )
    message = f"Equivalence for all parameter values is not proven: {reason}. {evidence}"
    finding = Finding(
        "QA210", message, severity="warning",
        hint="Check specific values with bindings=[{...}, ...], or make every angle an affine function of the "
             "parameters with rational coefficients and constants that are multiples of pi/2^k.",
        data={"reason": reason, "samples": samples},
    )
    out = CheckResult(tool, "inconclusive", message, confidence="heuristic" if passed else "none",
                      findings=[finding], details={})
    return finish(out, _engine_record("no proof for all parameter values; sampled bindings only (heuristic)", False,
                                      forced))


def _prove(a: Any, b: Any, check: Callable[[Any, Any], CheckResult], bound: Callable[[dict[str, float]], tuple[Any, Any]],
           up_to_global_phase: bool, symbolic: dict[str, Any]) -> tuple[str, Any]:
    """``("pass", (reference result, info findings))``, ``("fail", (result, binding))``,
    ``("problem", (result, binding))`` or ``("undecided", reason)``; raises :class:`Declined`."""
    import numpy as np

    from qassert.core import _exactcheck
    from qassert.engines import registry
    from qassert.engines.base import EXACT_UNITARY, EngineUnsupported
    from qassert.engines.exact import ExactEngine

    templates = [_build_template(a), _build_template(b)]

    # the frame and the comparison mode come from the ordinary check at the first grid point
    def grid(skip_phase: bool, strict: bool) -> list[_Variable]:
        return _variables(templates, skip_phase, strict)

    names = symbolic["parameters"]
    zero = {name: 0.0 for name in names}
    reference = check(*bound(zero))
    if reference.verdict == "error":
        return "problem", (reference, zero)
    if reference.verdict == "fail":
        # (this includes what no unitary shows: e.g. different measurement mappings, QA205)
        return "fail", (reference, zero)
    mode = reference.details.get("compare") if isinstance(reference.details, dict) else None
    if mode not in ("unitary", "measured"):
        raise Declined("the circuits are dynamic (measurement, reset or classical control): they are compared as "
                       "instruments, for which there is no proof over all parameter values here")
    criterion = "measured" if mode == "measured" else ("phase" if up_to_global_phase else "strict")
    strict = criterion == "strict"
    variables = grid(not strict, strict)
    total = 1
    for variable in variables:
        total *= variable.points
    symbolic["criterion"] = criterion
    symbolic["grid"] = [
        {"parameter": v.name, "coefficients_are_multiples_of_pi": v.in_pi, "common_denominator": v.q,
         "exponent_range": [v.exponents[0], v.exponents[-1]], "exponent_step": v.g, "points": v.points,
         "values": [v.theta(t) for t in range(min(v.points, 16))]}
        for v in variables
    ]
    symbolic["grid_points"] = total
    if total > MAX_GRID_POINTS:
        raise Declined(
            f"the proof needs {total} exact evaluations (the product of the points per parameter: "
            + " x ".join(str(v.points) for v in variables) + f"), above the limit of {MAX_GRID_POINTS}"
        )
    try:
        registered = registry.get("exact")
    except Exception:  # noqa: BLE001 - not registered, disabled (QASSERT_DISABLE_ENGINES) or failed to load
        registered = None
    if not isinstance(registered, ExactEngine):
        raise Declined("the engine 'exact', which evaluates the grid points, is not available (it is disabled "
                       "or replaced)")
    max_k = max(registered.max_k, _needed_k(templates, variables, not strict))
    if max_k > _MAX_K:
        raise Declined(f"a grid angle needs pi/2^{max_k}, finer than the exact engine reads (2^{_MAX_K})")
    engine = ExactEngine(max_k=max_k)
    symbolic["method"] = (
        "exact unitaries (Z[1/2][zeta_N] arithmetic) at every grid point; "
        + {"strict": "equal", "phase": "proportional", "measured": "every row proportional"}[criterion]
        + " at all of them proves the identity of trigonometric polynomials for all parameter values"
    )
    symbolic["max_k"] = max_k
    interpreted = sorted({note for t in templates for slot in t.slots for form in slot.forms for note in form.notes})
    if interpreted:
        symbolic["floats_read_as"] = interpreted[:64]
    symbolic["scope"] = (
        "the circuits with every parameterised angle as the exact affine expression (integers and divisions as "
        "written; a float is read as listed in floats_read_as, else as the binary fraction it is) and every "
        "other float angle as the exact engine reads it"
    )

    all_equal = True
    work: float | None = None
    mismatch: tuple[dict[str, float], CheckResult] | None = None
    mismatch_checks = 0
    phase_example: dict[str, float] | None = None
    for point in _points(variables):
        binding = dict(zero)
        for variable, t in zip(variables, point):
            binding[variable.name] = variable.theta(t)
        ia = _instantiate(templates[0], variables, point, max_k, not strict)
        ib = _instantiate(templates[1], variables, point, max_k, not strict)
        pa, pb = _framed(ia, ib)
        if work is None:
            estimates = [engine.estimate(x, EXACT_UNITARY) for x in (pa, pb)]
            if None not in estimates:
                work = float(sum(estimates)) * total  # type: ignore[arg-type]
                symbolic["estimated_work"] = work
                if work > MAX_WORK:
                    raise Declined(
                        f"the proof needs {total} exact evaluations of two {pa.num_qubits}-qubit unitaries, more "
                        f"work than the limit allows (estimated {work:.3g} > {MAX_WORK:.3g})"
                    )
            else:
                work = 0.0
        try:
            xa, xb = engine.exact_unitary(pa), engine.exact_unitary(pb)
        except EngineUnsupported as exc:
            raise Declined(f"the exact engine cannot evaluate the circuits at a grid point: {exc}") from None
        # tripwire: the same point through Qiskit's own binding and the dense kernel
        qa, qb = bound(binding)
        fa, fb = _framed(qa, qb)
        for mine, theirs, label in ((xa, fa, "a"), (xb, fb, "b")):
            dense = _sim.unitary(theirs)
            if not isinstance(dense, np.ndarray) or not _same_up_to_phase(mine.to_dense(), dense, strict):
                return "undecided", (
                    f"internal consistency check failed for circuit {label} at {_shown(binding)}: the exact "
                    "evaluation and the bound circuit disagree (please report this)"
                )
        ca, cb, _order = _exactcheck._common(xa, xb)
        equal = bool(np.all(_cyclo.to_object(ca) * 2**xb.exponent == _cyclo.to_object(cb) * 2**xa.exponent))
        if criterion == "strict":
            good = equal
        elif criterion == "phase":
            good = equal or _exactcheck._proportional(ca, cb)[0]
        else:
            good = equal or all(_exactcheck._proportional(row_a, row_b)[0] for row_a, row_b in zip(ca, cb))
        if not equal:
            all_equal = False
            if good and phase_example is None:
                phase_example = dict(binding)
        if good:
            continue
        # not identical: a counterexample if the ordinary check fails here too
        if mismatch_checks < _MAX_MISMATCH_CHECKS:
            mismatch_checks += 1
            result = check(qa, qb)
            if result.verdict == "fail":
                return "fail", (result, binding)
            if result.verdict == "error":
                return "problem", (result, binding)
            if mismatch is None:
                mismatch = (binding, result)
    if mismatch is not None:
        return "undecided", (
            f"the circuits are not identical (they differ exactly at {_shown(mismatch[0])}), but at every grid "
            "point that was checked the difference is within atol, and no binding with a larger difference was "
            "found"
        )
    info = [f for f in reference.findings if f.severity == "info" and f.code in ("QA103", "QA206")]
    symbolic["identical_including_global_phase_on_grid"] = all_equal
    if criterion == "phase" and not all_equal:
        info.append(Finding(
            "QA204",
            "The circuits differ by a global phase, which may depend on the parameters (for example at "
            f"{_shown(phase_example or zero)}).",
            severity="info",
            data={"example_bindings": phase_example},
        ))
    return "pass", (reference, info)
