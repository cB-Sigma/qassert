import os
import subprocess
import time

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Gate

import qassert
from qassert import _deadline as dl


def bell(n=2):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


def slow_circuit(n=22):
    """Non-Clifford and wide: exact statevector checks take far longer than a second."""
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
        qc.t(q)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    for q in range(n):
        qc.rx(0.1 * (q + 1), q)
    return qc


class _Popens:
    """Record every worker process started, to check none is left running."""

    def __init__(self, monkeypatch):
        self.procs = []
        real = subprocess.Popen
        outer = self

        class Recording(real):  # type: ignore[misc, valid-type]
            def __init__(self, *a, **kw):
                super().__init__(*a, **kw)
                outer.procs.append(self)

        monkeypatch.setattr(dl.subprocess, "Popen", Recording)


def _alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # pragma: no cover
        return True
    return True


def test_lazy_export():
    assert qassert.run_check is dl.run_check


def test_no_timeout_runs_inline(monkeypatch):
    monkeypatch.setattr(dl.subprocess, "Popen", lambda *a, **k: pytest.fail("no worker expected"))
    r = dl.run_check("assert_state", slow_circuit(4), "ghz")
    assert r.tool == "assert_state" and r.verdict in ("pass", "fail")


def test_small_input_runs_inline_even_with_timeout(monkeypatch):
    monkeypatch.setattr(dl.subprocess, "Popen", lambda *a, **k: pytest.fail("no worker expected"))
    assert dl.run_check("assert_state", bell(3), "ghz", timeout=5).verdict == "pass"
    assert dl.run_check("equiv", bell(3), bell(3), timeout=5).verdict == "pass"
    assert dl.run_check("trace", bell(), timeout=5).verdict == "pass"
    assert dl.run_check("cost", bell(), backend="all-to-all", timeout=5).verdict == "pass"


def test_is_small():
    assert dl.is_small((bell(14),), {})
    assert not dl.is_small((bell(15),), {})
    assert not dl.is_small((bell(2),), {"target": np.zeros(2 ** 15)})
    big = QuantumCircuit(2)
    for _ in range(dl.INLINE_MAX_OPS + 1):
        big.x(0)
    assert not dl.is_small((big,), {})
    assert dl.is_small((bell(2),), {"qubits": [0, 1], "budget": {"depth": 3}})


@pytest.mark.parametrize("name,args,kwargs", [
    ("assert_state", (bell(3), "ghz"), {}),
    ("assert_state", (bell(3), "w"), {}),
    ("equiv", (bell(3), bell(3)), {}),
    ("trace", (bell(2),), {"top_k": 2}),
    ("cost", (bell(3),), {"backend": "generic-line"}),
])
def test_worker_result_matches_inline(name, args, kwargs, monkeypatch):
    rec = _Popens(monkeypatch)
    inline = dl._call_inline(name, args, dict(kwargs))
    worker = dl.run_check(name, *args, timeout=60, inline_max_qubits=0, **kwargs)
    assert len(rec.procs) == 1 and rec.procs[0].returncode is not None
    assert type(worker) is type(inline)
    a, b = worker.to_dict(), inline.to_dict()
    if name == "equiv":  # the wall-clock limit shortens QCEC's own budget, which may be reported
        a["details"].pop("timeout", None)
        b["details"].pop("timeout", None)
    assert a == b


def test_aliases_and_unknown_name():
    assert dl.run_check("state", bell(), "bell").tool == "assert_state"
    assert dl.run_check("check_equivalence", bell(), bell()).tool == "equiv"
    with pytest.raises(ValueError, match="unknown check"):
        dl.run_check("nope", bell())


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf"), "10", True])
def test_invalid_timeout(bad):
    r = dl.run_check("trace", bell(), timeout=bad)
    assert r.verdict == "error" and r.findings[0].code == "QA904"


def test_timeout_kills_worker(monkeypatch):
    rec = _Popens(monkeypatch)
    start = time.monotonic()
    r = dl.run_check("assert_state", slow_circuit(22), "ghz", timeout=1.5, timeout_source="--timeout")
    elapsed = time.monotonic() - start
    assert elapsed < 10
    assert r.verdict == "inconclusive" and r.confidence == "none" and not r.ok
    (f,) = r.findings
    assert f.code == "QA903" and f.severity == "warning"
    assert "1.5 s" in f.message and "--timeout" in f.message and "--timeout" in f.hint
    assert r.details["timeout_seconds"] == 1.5
    (proc,) = rec.procs
    assert proc.returncode is not None  # reaped: no zombie
    assert not _alive(proc.pid)


def test_timeout_result_shape():
    d = dl.timeout_result("trace", 2.0, "the tool's `timeout` argument").to_dict()
    assert d["verdict"] == "inconclusive" and d["findings"][0]["code"] == "QA903"
    assert d["findings"][0]["data"] == {"timeout_seconds": 2.0, "limit": "the tool's `timeout` argument"}


def test_worker_exception_is_reraised():
    with pytest.raises(TypeError):
        dl.run_check("trace", bell(), timeout=30, inline_max_qubits=0, no_such_argument=1)


class _ExitOnUnpickle:
    def __reduce__(self):
        return (os._exit, (3,))


def test_worker_crash_is_an_error_result():
    r = dl.run_check("trace", bell(), _ExitOnUnpickle(), timeout=30, inline_max_qubits=0)
    assert r.verdict == "error" and "exited with code 3" in r.summary


def test_unpicklable_circuit_goes_as_qasm(monkeypatch):
    class LocalGate(Gate):  # a local class cannot be pickled
        def __init__(self):
            super().__init__("localg", 1, [])

        def _define(self):
            qc = QuantumCircuit(1)
            qc.h(0)
            self.definition = qc

    qc = QuantumCircuit(2, global_phase=0.25)
    qc.append(LocalGate(), [0])
    qc.cx(0, 1)
    rec = _Popens(monkeypatch)
    r = dl.run_check("assert_state", qc, "bell", timeout=60, inline_max_qubits=0, up_to_global_phase=False)
    assert len(rec.procs) == 1
    assert "timeout_enforced" not in r.details
    assert r.verdict == "fail" and any(f.code == "QA104" for f in r.findings)  # global phase carried over
    assert dl.run_check("assert_state", qc, "bell", timeout=60, inline_max_qubits=0).verdict == "pass"


def test_unsendable_inputs_run_inline_and_say_so(monkeypatch):
    def refuse(*a, **k):
        raise dl._Unsendable("nope")

    monkeypatch.setattr(dl, "_encode", refuse)
    r = dl.run_check("assert_state", bell(), "bell", timeout=60, inline_max_qubits=0)
    assert r.verdict == "pass" and r.details["timeout_enforced"] is False


def test_equiv_gets_inner_qcec_timeout(monkeypatch):
    seen = {}

    def fake(name, args, kwargs):
        seen.update(kwargs)
        return dl.timeout_result("equiv", 1.0)

    monkeypatch.setattr(dl, "_call_inline", fake)
    dl.run_check("equiv", bell(), bell(), timeout=60)
    assert seen["timeout"] == pytest.approx(58.0)
    seen.clear()
    dl.run_check("equiv", bell(), bell(), timeout=3)
    assert seen["timeout"] == pytest.approx(1.5)
    seen.clear()
    dl.run_check("equiv", bell(), bell(), timeout=60, qcec_timeout=5)
    assert seen["timeout"] == 5 and "qcec_timeout" not in seen
    seen.clear()
    dl.run_check("equiv", bell(), bell())
    assert "timeout" not in seen


def test_supports_kwarg():
    assert dl.supports_kwarg("assert_state", "atol")
    assert not dl.supports_kwarg("assert_state", "definitely_not_an_option")
    assert dl.supports_kwarg("equiv", "method")


def test_worker_stdout_does_not_corrupt_result(monkeypatch, capfd):
    # The worker redirects its own stdout to stderr; the parent's stdout stays clean.
    r = dl.run_check("trace", bell(), timeout=30, inline_max_qubits=0)
    assert r.verdict == "pass"
    assert capfd.readouterr().out == ""
