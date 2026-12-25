import subprocess
import sys
from pathlib import Path

import pytest

from qassert import pytest_plugin as pp

SRC = str(Path(__file__).resolve().parents[1] / "src")
BELL = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'
BELL_X = BELL + " x q[0];"


def test_plugin_import_is_cheap():
    code = ("import sys; import qassert.pytest_plugin; "
            "bad = [m for m in ('qiskit', 'numpy', 'mqt') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={"PYTHONPATH": SRC, "PATH": ""})
    assert r.returncode == 0, r.stdout + r.stderr


def test_cost_ok_and_fail():
    r = pp.assert_cost_ok(BELL, budget={"two_qubit_gates": 1}, backend="all-to-all")
    assert r.ok
    with pytest.raises(AssertionError) as e:
        pp.assert_cost_ok(BELL, budget={"two_qubit_gates": 0}, backend="all-to-all")
    assert "QA401" in str(e.value) and "[FAIL]" in str(e.value)


def test_input_error_raises_assertion():
    pytest.importorskip("qassert.core.states")
    with pytest.raises(AssertionError) as e:
        pp.assert_state_ok("garbage", "bell")
    assert "QA904" in str(e.value)


def test_state_ok():
    pytest.importorskip("qassert.core.states")
    assert pp.assert_state_ok(BELL, "bell").ok
    with pytest.raises(AssertionError) as e:
        pp.assert_state_ok(BELL_X, "bell")
    assert "QA101" in str(e.value)


def test_equiv_ok():
    pytest.importorskip("qassert.core.equiv")
    assert pp.assert_equiv_ok(BELL, BELL).ok
    with pytest.raises(AssertionError) as e:
        pp.assert_equiv_ok(BELL, BELL_X)
    assert "QA201" in str(e.value)


pytest_plugins = ["pytester"]


def test_fixture(pytester, request, monkeypatch):
    import os

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")])))
    pytester.makepyfile(
        f"""
        BELL = {BELL!r}

        def test_uses_fixture(qassert):
            assert qassert.cost(BELL, backend="all-to-all").ok
            qassert.assert_cost_ok(BELL, budget={{"depth": 10}}, backend="all-to-all")

        def test_failure_message(qassert):
            qassert.assert_cost_ok(BELL, budget={{"depth": 0}}, backend="all-to-all")
        """
    )
    args = [] if request.config.pluginmanager.has_plugin("qassert") else ["-p", "qassert.pytest_plugin"]
    result = pytester.runpytest_subprocess(*args)
    result.assert_outcomes(passed=1, failed=1)
    result.stdout.fnmatch_lines(["*QA401*"])


# ---- time limits

def _slow_qasm(n=22):
    from qiskit import QuantumCircuit, qasm2

    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
        qc.t(q)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    return qasm2.dumps(qc)


def test_helper_timeout_argument():
    with pytest.raises(AssertionError) as e:
        pp.assert_state_ok(_slow_qasm(), "ghz", timeout=1)
    assert "QA903" in str(e.value) and "INCONCLUSIVE" in str(e.value)
    r = pp.assert_state_ok(_slow_qasm(), "ghz", timeout=1, allow_inconclusive=True)
    assert r.verdict == "inconclusive"


def test_default_timeout_used(monkeypatch):
    import qassert._deadline as dl
    from qassert.result import CheckResult

    seen = {}

    def fake(name, *args, **kwargs):
        seen.update(kwargs)
        return CheckResult(dl.CHECKS[name][2], "pass", "ok")

    monkeypatch.setattr(dl, "run_check", fake)
    monkeypatch.setattr(pp, "DEFAULT_TIMEOUT", 12.0)
    pp.assert_state_ok(BELL, "bell")
    assert seen["timeout"] == 12.0
    pp.assert_equiv_ok(BELL, BELL, timeout=None)
    assert seen["timeout"] is None
    pp.QAssertHelpers.trace(BELL, timeout=3)
    assert seen["timeout"] == 3
    pp.assert_cost_ok(BELL, budget={"depth": 9})
    assert seen["timeout"] == 12.0


@pytest.mark.parametrize("raw,expected", [("", None), ("0", None), ("none", None), ("2.5", 2.5), (None, None)])
def test_parse_timeout(raw, expected):
    assert pp._parse_timeout(raw) == expected


def test_ini_timeout(pytester, request, monkeypatch):
    import os

    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [SRC, os.environ.get("PYTHONPATH")])))
    pytester.makeini("[pytest]\nqassert_timeout = 1\n")
    pytester.makepyfile(
        f"""
        SLOW = {_slow_qasm()!r}

        def test_slow(qassert):
            qassert.assert_state_ok(SLOW, "ghz")
        """
    )
    args = [] if request.config.pluginmanager.has_plugin("qassert") else ["-p", "qassert.pytest_plugin"]
    result = pytester.runpytest_subprocess(*args)
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*QA903*"])
    result = pytester.runpytest_subprocess(*args, "--qassert-timeout", "abc")
    assert result.ret != 0
