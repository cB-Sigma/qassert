"""pytest helpers for qassert, auto-registered through the ``pytest11`` entry point.

This module is imported in every pytest run once qassert is installed, so it
imports nothing heavy (no qiskit) at module level.

Usage::

    from qassert.pytest_plugin import assert_state_ok, assert_equiv_ok

    def test_bell():
        assert_state_ok(bell_circuit(), "bell")

    def test_rewrite(qassert):              # or via the fixture
        qassert.assert_equiv_ok(original, optimised)
"""

from __future__ import annotations

from typing import Any

import pytest

__all__ = ["assert_state_ok", "assert_equiv_ok", "assert_cost_ok", "QAssertHelpers", "qassert"]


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
    from qassert.result import input_error

    return input_error(tool, exc.message, hint=exc.hint)


def assert_state_ok(circuit: Any, target: Any, *, allow_inconclusive: bool = False, **kw: Any):
    """Assert ``circuit`` prepares ``target`` (see qassert.core.states.assert_state).

    ``circuit`` / ``target`` may be anything qassert.io accepts (QuantumCircuit,
    QASM text, file path, named state, amplitudes, probability dict). Returns the
    CheckResult on pass; raises AssertionError with the diagnosis otherwise
    ("inconclusive" counts as failure unless ``allow_inconclusive=True``).
    """
    __tracebackhide__ = True
    from qassert.core.states import assert_state
    from qassert.io import QAssertInputError, load_target

    try:
        circ = _load_circuit(circuit)
        qubits = kw.get("qubits")
        tgt = load_target(target, num_qubits=len(qubits) if qubits else circ.num_qubits)
    except QAssertInputError as exc:
        return _check(_input_error("assert_state", exc), allow_inconclusive)
    return _check(assert_state(circ, tgt, **kw), allow_inconclusive)


def assert_equiv_ok(a: Any, b: Any, *, allow_inconclusive: bool = False, **kw: Any):
    """Assert circuits ``a`` and ``b`` are equivalent (see qassert.core.equiv.equiv)."""
    __tracebackhide__ = True
    from qassert.core.equiv import equiv
    from qassert.io import QAssertInputError

    try:
        ca, cb = _load_circuit(a), _load_circuit(b)
    except QAssertInputError as exc:
        return _check(_input_error("equiv", exc), allow_inconclusive)
    return _check(equiv(ca, cb, **kw), allow_inconclusive)


def assert_cost_ok(circuit: Any, *, budget: dict[str, int], **kw: Any):
    """Assert the transpiled circuit stays within ``budget`` (see qassert.core.cost.cost)."""
    __tracebackhide__ = True
    from qassert.core.cost import cost
    from qassert.io import QAssertInputError

    try:
        circ = _load_circuit(circuit)
    except QAssertInputError as exc:
        return _check(_input_error("cost", exc), False)
    return _check(cost(circ, budget=budget, **kw), False)


class QAssertHelpers:
    """What the ``qassert`` fixture returns."""

    assert_state_ok = staticmethod(assert_state_ok)
    assert_equiv_ok = staticmethod(assert_equiv_ok)
    assert_cost_ok = staticmethod(assert_cost_ok)

    @staticmethod
    def state(circuit: Any, target: Any, **kw: Any):
        """Run assert_state without asserting; returns the CheckResult."""
        from qassert.core.states import assert_state
        from qassert.io import load_target

        circ = _load_circuit(circuit)
        qubits = kw.get("qubits")
        return assert_state(circ, load_target(target, num_qubits=len(qubits) if qubits else circ.num_qubits),
                            **kw)

    @staticmethod
    def equiv(a: Any, b: Any, **kw: Any):
        """Run equiv without asserting; returns the CheckResult."""
        from qassert.core.equiv import equiv

        return equiv(_load_circuit(a), _load_circuit(b), **kw)

    @staticmethod
    def cost(circuit: Any, **kw: Any):
        """Run cost without asserting; returns the CheckResult."""
        from qassert.core.cost import cost

        return cost(_load_circuit(circuit), **kw)


@pytest.fixture
def qassert() -> QAssertHelpers:
    """qassert helpers: ``qassert.assert_state_ok(...)``, ``qassert.assert_equiv_ok(...)``, ..."""
    return QAssertHelpers()
