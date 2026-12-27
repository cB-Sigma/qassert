"""pytest helpers for qassert, auto-registered through the ``pytest11`` entry point.

This module is imported in every pytest run once qassert is installed, so it
imports nothing heavy (no qiskit) at module level.

Usage::

    from qassert.pytest_plugin import assert_state_ok, assert_equiv_ok, assert_function_ok

    def test_bell():
        assert_state_ok(bell_circuit(), "bell")

    def test_adder():
        assert_function_ok(adder(), lambda a, b: (a, (a + b) % 32), kind="permutation",
                           inputs={"a": [1, 2, 3, 4], "b": [5, 6, 7, 8, 9]})

    def test_rewrite(qassert):              # or via the fixture
        qassert.assert_equiv_ok(original, optimised, timeout=120)

Time limits: every helper takes ``timeout=`` (seconds; None = no limit). The
default comes from the ``qassert_timeout`` ini option or ``--qassert-timeout``
(none if unset). A check that runs longer is stopped and is "inconclusive"
(QA903), which fails the assertion unless ``allow_inconclusive=True``.

Engines: ``assert_state_ok``, ``assert_equiv_ok`` and the fixture's ``state``,
``equiv`` and ``trace`` take ``engine=`` ("auto", "cross-check" or an engine
name, see ``qassert.engines.available()``); it is passed on to the check, also
into the worker process that enforces a timeout. A "bounded" pass (e.g. from the
``mps`` engine) counts as a pass: its error bound has already been accounted for.
The proof engines ``tableau`` (Clifford circuits, up to 16384 qubits),
``phasepoly`` (x, cx, swap and diagonal gates with any angles; equivalence),
``interval`` (any angles; states up to 16 qubits, equivalence up to 8) and
``symbolic`` (exact identities in the angles; with unbound parameters the
proof for all values), and ``zx`` (a rewrite proof of an equivalence up to a
global phase: any gates, any width, pass only) decide with a proof (confidence
"proven") or not at all:
``engine="tableau"`` on a claim it cannot settle is "inconclusive" (QA908),
which fails the assertion unless ``allow_inconclusive=True``. ``engine="auto"``
uses them by itself where no other engine decides.
"""

from __future__ import annotations

from typing import Any

import pytest

__all__ = ["assert_state_ok", "assert_equiv_ok", "assert_cost_ok", "assert_function_ok", "QAssertHelpers", "qassert", "DEFAULT_TIMEOUT"]


def _failure_message(result, max_findings: int = 5) -> str:
    lines = [str(result)]
    d = result.to_dict()
    if d.get("metrics"):
        lines.append("metrics: " + ", ".join(f"{k}={v}" for k, v in d["metrics"].items()))
    for f in d.get("findings", [])[:max_findings]:
        data = f.get("data")
        if data:
            text = repr(data)
            if len(text) > 600:
                text = text[:600] + "..."
            lines.append(f"{f['code']} data: {text}")
    return "\n".join(lines)


def _check(result, allow_inconclusive: bool):
    __tracebackhide__ = True
    if result.verdict == "pass" or (allow_inconclusive and result.verdict == "inconclusive"):
        return result
    raise AssertionError(_failure_message(result))


def _load_circuit(obj: Any):
    from qassert.io import load_circuit

    return load_circuit(obj)


def _input_error(tool: str, exc):
    from qassert.convert import error_result

    return error_result(tool, exc)  # QA904, or the code of a Cirq / PennyLane conversion error


# ------------------------------------------------------------------ time limits

_UNSET: Any = object()
#: Default wall-clock limit (seconds) for every helper; None = no limit. Set by the
#: ``qassert_timeout`` ini option or ``--qassert-timeout``, or assign it directly.
DEFAULT_TIMEOUT: float | None = None
_TIMEOUT_SOURCE = ("the helper's timeout= argument (default from the qassert_timeout ini option or "
                   "--qassert-timeout)")


def _parse_timeout(raw: Any) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in ("", "none", "0", "off"):
        return None
    value = float(text)
    if not value > 0:
        raise ValueError(f"qassert timeout must be a positive number of seconds, got {raw!r}")
    return value


def pytest_addoption(parser) -> None:
    parser.addini("qassert_timeout", "default wall-clock limit in seconds for qassert helpers "
                                     "(empty or 0: no limit)", default="")
    group = parser.getgroup("qassert")
    group.addoption("--qassert-timeout", default=None, metavar="SECONDS",
                    help="default wall-clock limit for qassert helpers; overrides the qassert_timeout ini "
                         "option (0: no limit)")


def pytest_configure(config) -> None:
    global DEFAULT_TIMEOUT
    raw = config.getoption("--qassert-timeout", default=None)
    if raw is None:
        raw = config.getini("qassert_timeout")
    try:
        DEFAULT_TIMEOUT = _parse_timeout(raw)
    except ValueError as exc:
        raise pytest.UsageError(str(exc)) from exc


def _timeout(value: Any) -> float | None:
    return DEFAULT_TIMEOUT if value is _UNSET else value


def _run(name: str, timeout: Any, *args: Any, **kw: Any):
    from qassert._deadline import run_check

    return run_check(name, *args, timeout=_timeout(timeout), timeout_source=_TIMEOUT_SOURCE, **kw)


def _with_engine(kw: dict[str, Any], engine: Any) -> dict[str, Any]:
    if engine is not None:
        kw["engine"] = engine
    return kw


def _target(target: Any, circ: Any, kw: dict[str, Any]):
    from qassert.io import load_target_for

    return load_target_for(target, circ, qubits=kw.get("qubits"), clbits=kw.get("clbits"))


# ------------------------------------------------------------------ helpers

def assert_state_ok(circuit: Any, target: Any, *, allow_inconclusive: bool = False, timeout: Any = _UNSET,
                    engine: str | None = None, **kw: Any):
    """Assert ``circuit`` prepares ``target`` (see qassert.core.states.assert_state).

    ``circuit`` / ``target`` may be anything qassert.io accepts (QuantumCircuit,
    QASM text, file path, named state, amplitudes, probability dict). Returns the
    CheckResult on pass; raises AssertionError with the diagnosis otherwise
    ("inconclusive" counts as failure unless ``allow_inconclusive=True``).
    ``timeout`` (seconds, None = no limit) defaults to ``DEFAULT_TIMEOUT``; a check
    that exceeds it is inconclusive (QA903). ``engine`` (default: the check's
    own default, "auto") chooses the engine.
    """
    __tracebackhide__ = True
    from qassert.io import QAssertInputError

    _with_engine(kw, engine)
    try:
        circ = _load_circuit(circuit)
        tgt = _target(target, circ, kw)
    except QAssertInputError as exc:
        return _check(_input_error("assert_state", exc), allow_inconclusive)
    return _check(_run("assert_state", timeout, circ, tgt, **kw), allow_inconclusive)


def assert_equiv_ok(a: Any, b: Any, *, allow_inconclusive: bool = False, timeout: Any = _UNSET,
                    engine: str | None = None, **kw: Any):
    """Assert circuits ``a`` and ``b`` are equivalent (see qassert.core.equiv.equiv).

    ``timeout`` is the wall-clock limit (QCEC gets slightly less); pass
    ``qcec_timeout=`` to set QCEC's own limit separately. ``engine`` chooses the engine.
    """
    __tracebackhide__ = True
    from qassert.io import QAssertInputError

    _with_engine(kw, engine)
    try:
        ca, cb = _load_circuit(a), _load_circuit(b)
    except QAssertInputError as exc:
        return _check(_input_error("equiv", exc), allow_inconclusive)
    return _check(_run("equiv", timeout, ca, cb, **kw), allow_inconclusive)


def assert_function_ok(circuit: Any, function: Any, *, allow_inconclusive: bool = False, timeout: Any = _UNSET,
                       engine: str | None = None, **kw: Any):
    """Assert ``circuit`` implements the classical ``function`` as an oracle (see
    qassert.core.function.assert_function): ``inputs=``, ``outputs=``, ``kind=`` ("xor", "compute",
    "permutation", "phase"), ``ancillas=``, ``borrowed=``, ``garbage=``, ``bit_order=``, ...

    ``function`` is a callable, a truth table or an expression string. A check of sampled inputs
    only (too many inputs) is "inconclusive" and fails the assertion unless ``allow_inconclusive=True``.
    """
    __tracebackhide__ = True
    from qassert.io import QAssertInputError

    _with_engine(kw, engine)
    try:
        circ = _load_circuit(circuit)
    except QAssertInputError as exc:
        return _check(_input_error("assert_function", exc), allow_inconclusive)
    kw.setdefault("inline_max_qubits", 8)  # every basis input is simulated: enforce a timeout from 9 qubits on
    return _check(_run("assert_function", timeout, circ, function, **kw), allow_inconclusive)


def assert_cost_ok(circuit: Any, *, budget: dict[str, int], timeout: Any = _UNSET, **kw: Any):
    """Assert the transpiled circuit stays within ``budget`` (see qassert.core.cost.cost)."""
    __tracebackhide__ = True
    from qassert.io import QAssertInputError

    try:
        circ = _load_circuit(circuit)
    except QAssertInputError as exc:
        return _check(_input_error("cost", exc), False)
    return _check(_run("cost", timeout, circ, budget=budget, **kw), False)


def assert_lint_ok(*paths: Any, source: str | None = None, allow_inconclusive: bool = False, **options: Any):
    """Assert that ``qassert lint`` finds no Qiskit API drift (see qassert.lint, docs/lint-rules.md).

    Pass files / directories (``assert_lint_ok("src", "notebooks")``) or source text
    (``assert_lint_ok(source=code)``). ``options`` are those of ``qassert.lint.lint_paths``:
    ``qiskit_version``, ``package_versions``, ``select``, ``ignore``, ``fail_on``. The files are
    parsed, never imported or run.
    """
    __tracebackhide__ = True
    from qassert import lint

    if (source is None) == (not paths):
        raise TypeError("assert_lint_ok takes either paths or source=")
    if source is not None:
        result = lint.lint_source(source, **options)
    else:
        result = lint.lint_paths([str(p) for p in paths], **options)
    if result.verdict == "pass" or (allow_inconclusive and result.verdict == "inconclusive"):
        return result
    raise AssertionError(lint.render_text(result))


__all__.append("assert_lint_ok")


class QAssertHelpers:
    """What the ``qassert`` fixture returns."""

    assert_state_ok = staticmethod(assert_state_ok)
    assert_equiv_ok = staticmethod(assert_equiv_ok)
    assert_cost_ok = staticmethod(assert_cost_ok)
    assert_lint_ok = staticmethod(assert_lint_ok)
    assert_function_ok = staticmethod(assert_function_ok)

    @staticmethod
    def state(circuit: Any, target: Any, *, timeout: Any = _UNSET, engine: str | None = None, **kw: Any):
        """Run assert_state without asserting; returns the CheckResult."""
        _with_engine(kw, engine)
        circ = _load_circuit(circuit)
        return _run("assert_state", timeout, circ, _target(target, circ, kw), **kw)

    @staticmethod
    def equiv(a: Any, b: Any, *, timeout: Any = _UNSET, engine: str | None = None, **kw: Any):
        """Run equiv without asserting; returns the CheckResult."""
        _with_engine(kw, engine)
        return _run("equiv", timeout, _load_circuit(a), _load_circuit(b), **kw)

    @staticmethod
    def trace(circuit: Any, *, timeout: Any = _UNSET, engine: str | None = None, **kw: Any):
        """Run trace; returns the CheckResult."""
        _with_engine(kw, engine)
        return _run("trace", timeout, _load_circuit(circuit), **kw)

    @staticmethod
    def function(circuit: Any, function: Any, *, timeout: Any = _UNSET, engine: str | None = None, **kw: Any):
        """Run assert_function without asserting; returns the CheckResult."""
        _with_engine(kw, engine)
        kw.setdefault("inline_max_qubits", 8)
        return _run("assert_function", timeout, _load_circuit(circuit), function, **kw)

    @staticmethod
    def cost(circuit: Any, *, timeout: Any = _UNSET, **kw: Any):
        """Run cost without asserting; returns the CheckResult."""
        return _run("cost", timeout, _load_circuit(circuit), **kw)


@pytest.fixture
def qassert() -> QAssertHelpers:
    """qassert helpers: ``qassert.assert_state_ok(...)``, ``qassert.assert_equiv_ok(...)``, ..."""
    return QAssertHelpers()
