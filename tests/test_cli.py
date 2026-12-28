import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from qassert.cli import main

SRC = str(Path(__file__).resolve().parents[1] / "src")
BELL = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'
BELL_X = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1]; x q[0];'


def run(capsys, *argv):
    code = main(list(argv))
    out = capsys.readouterr().out
    return code, out


def run_json(capsys, *argv):
    code, out = run(capsys, *argv, "--format", "json")
    return code, json.loads(out)  # exactly one JSON document


def test_cost_json(capsys):
    code, d = run_json(capsys, "cost", BELL, "--backend", "all-to-all")
    assert code == 0 and d["tool"] == "cost" and d["verdict"] == "pass"
    assert d["metrics"]["two_qubit_gates_before"] == 1


def test_cost_budget_exit_1(capsys):
    code, d = run_json(capsys, "cost", BELL, "--backend", "all-to-all", "--max-2q", "0")
    assert code == 1 and d["verdict"] == "fail" and d["findings"][0]["code"] == "QA401"


def test_cost_text(capsys):
    code, out = run(capsys, "cost", BELL, "--format", "text", "--backend", "generic-line")
    assert code == 0 and out.startswith("[PASS] cost:") and "ops after" in out


def test_unknown_backend_exit_3(capsys):
    code, d = run_json(capsys, "cost", BELL, "--backend", "nope")
    assert code == 3 and d["verdict"] == "error" and d["findings"][0]["code"] == "QA904"


def test_bad_circuit_exit_3(capsys):
    code, d = run_json(capsys, "cost", "not a circuit")
    assert code == 3 and d["findings"][0]["code"] == "QA904"


def test_usage_error_still_json(capsys):
    code, d = run_json(capsys, "cost")
    assert code == 3 and d["verdict"] == "error" and d["tool"] == "cli"
    code, d = run_json(capsys, "frobnicate")
    assert code == 3


def test_codes_and_backends(capsys):
    code, d = run_json(capsys, "codes")
    assert code == 0 and "QA101" in d["details"]["codes"]
    code, d = run_json(capsys, "backends")
    assert code == 0 and "generic-heavyhex" in d["details"]["backends"]


def test_file_and_stdin(tmp_path):
    p = tmp_path / "bell.qasm"
    p.write_text(BELL)
    env = dict(os.environ, PYTHONPATH=SRC)
    r = subprocess.run([sys.executable, "-m", "qassert.cli", "cost", str(p)], capture_output=True, text=True,
                       env=env)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["verdict"] == "pass"  # not a TTY -> json by default
    r = subprocess.run([sys.executable, "-m", "qassert.cli", "cost", "-"], input=BELL, capture_output=True,
                       text=True, env=env)
    assert r.returncode == 0 and json.loads(r.stdout)["tool"] == "cost"


def test_python_file(tmp_path, capsys):
    p = tmp_path / "c.py"
    p.write_text("from qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\nqc.cx(0, 1)\n")
    code, d = run_json(capsys, "cost", f"{p}:qc", "--backend", "all-to-all")
    assert code == 0 and d["details"]["before"]["two_qubit_gates"] == 1


# ---- commands that need the core checks

def test_state_pass_and_fail(capsys):
    pytest.importorskip("qassert.core.states")
    code, d = run_json(capsys, "state", BELL, "--target", "bell")
    assert code == 0 and d["verdict"] == "pass"
    code, d = run_json(capsys, "state", BELL_X, "--target", '{"00": 0.5, "11": 0.5}')
    assert code == 1 and d["verdict"] == "fail"
    code, d = run_json(capsys, "state", BELL, "--target", "[1, 0, 0]")
    assert code == 3 and d["findings"][0]["code"] == "QA904"


def test_state_text(capsys):
    pytest.importorskip("qassert.core.states")
    code, out = run(capsys, "state", BELL, "--target", "bell", "--format", "text")
    assert code == 0 and out.startswith("[PASS]")


def test_trace(capsys):
    pytest.importorskip("qassert.core.trace")
    code, d = run_json(capsys, "trace", BELL, "--top-k", "2")
    assert code == 0 and d["verdict"] == "pass" and len(d["details"]["steps"]) == 2
    code, out = run(capsys, "trace", BELL, "--format", "text")
    assert code == 0


def test_equiv(capsys):
    pytest.importorskip("qassert.core.equiv")
    code, d = run_json(capsys, "equiv", BELL, BELL)
    assert code == 0 and d["verdict"] == "pass"
    code, d = run_json(capsys, "equiv", BELL, BELL_X, "--method", "operator")
    assert code == 1 and d["verdict"] == "fail"


# ---- time limits, QASM3 and pass-through options

def _slow_qasm(n=22):
    from qiskit import QuantumCircuit, qasm2

    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
        qc.t(q)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    return qasm2.dumps(qc)


def test_timeout_exit_2(capsys):
    code, d = run_json(capsys, "state", _slow_qasm(), "--target", "ghz", "--timeout", "1")
    assert code == 2 and d["verdict"] == "inconclusive" and d["confidence"] == "none"
    assert d["findings"][0]["code"] == "QA903" and "--timeout" in d["findings"][0]["hint"]


@pytest.mark.parametrize("bad", ["0", "-3", "soon"])
def test_bad_timeout_is_usage_error(capsys, bad):
    code, d = run_json(capsys, "trace", BELL, "--timeout", bad)
    assert code == 3 and d["tool"] == "cli"


def _capture(monkeypatch, supported=True):
    import qassert._deadline as dl
    from qassert.result import CheckResult

    seen = {}

    def fake(name, *args, **kwargs):
        seen["name"] = name
        seen.update(kwargs)
        return CheckResult(dl.CHECKS[name][2], "pass", "ok")

    monkeypatch.setattr(dl, "run_check", fake)
    monkeypatch.setattr(dl, "supports_kwarg", lambda name, kw: supported)
    return seen


def test_timeout_passed_to_run_check(capsys, monkeypatch):
    seen = _capture(monkeypatch)
    run_json(capsys, "cost", BELL, "--timeout", "7.5")
    assert seen["timeout"] == 7.5 and "--timeout" in seen["timeout_source"]
    seen.clear()
    run_json(capsys, "trace", BELL)
    assert seen["timeout"] is None  # CLI default: no limit


def test_apply_layout_and_compare_passthrough(capsys, monkeypatch):
    seen = _capture(monkeypatch)
    run_json(capsys, "state", BELL, "--target", "bell")
    assert "apply_layout" not in seen
    run_json(capsys, "state", BELL, "--target", "bell", "--no-apply-layout")
    assert seen["apply_layout"] is False
    seen.clear()
    run_json(capsys, "equiv", BELL, BELL)
    assert "compare" not in seen
    run_json(capsys, "equiv", BELL, BELL, "--compare", "measured")
    assert seen["compare"] == "measured"
    code, d = run_json(capsys, "equiv", BELL, BELL, "--compare", "sideways")
    assert code == 3


def test_options_unsupported_by_core_are_input_errors(capsys, monkeypatch):
    _capture(monkeypatch, supported=False)
    code, d = run_json(capsys, "equiv", BELL, BELL, "--compare", "unitary")
    assert code == 3 and d["findings"][0]["code"] == "QA904" and "--compare" in d["summary"]
    code, d = run_json(capsys, "state", BELL, "--target", "bell", "--no-apply-layout")
    assert code == 3 and "--no-apply-layout" in d["summary"]


def test_qasm3_input(capsys, tmp_path):
    q3 = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nbit[2] c;\nh q[0];\ncx q[0], q[1];\nc = measure q;\n'
    code, d = run_json(capsys, "state", q3, "--target", "bell")
    assert code == 0 and d["verdict"] == "pass"
    p = tmp_path / "bell.qasm3"
    p.write_text(q3)
    code, d = run_json(capsys, "equiv", str(p), BELL)
    assert code == 0, d


def test_citation_file_has_the_version_of_the_package():
    """CITATION.cff (the metadata of the archived release) names the version of _version.py."""
    import re
    from pathlib import Path

    from qassert import __version__ as version

    path = Path(__file__).resolve().parents[1] / "CITATION.cff"
    if not path.is_file():  # an installed copy of the tests without the repository
        pytest.skip("no CITATION.cff next to the tests")
    text = path.read_text(encoding="utf-8")
    assert re.search(r'^version: "?([^"\n]+)"?$', text, re.M).group(1) == version
    assert re.search(r"^date-released: \d{4}-\d{2}-\d{2}$", text, re.M)
