"""New options (per_outcome, clbits, input/output selections, apply_layout, max_branches) reach the
core through run_check, the CLI, the MCP tools and the pytest helpers; circuits arrive as OpenQASM."""

from __future__ import annotations

import json
import math

import pytest
from qiskit import QuantumCircuit

import qassert
from qassert import _deadline as dl
from qassert import pytest_plugin as pp
from qassert.cli import main
from qassert.io import load_circuit, load_target_for

TELEPORT = """OPENQASM 3.0;
include "stdgates.inc";
bit[2] c;
qubit[3] q;
ry(0.9) q[0];
h q[1];
cx q[1], q[2];
cx q[0], q[1];
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];
if (c[1]) {
  x q[2];
}
if (c[0]) {
  z q[2];
}
"""
NO_Z = TELEPORT.replace("if (c[0]) {\n  z q[2];\n}\n", "if (c[0]) {\n  id q[2];\n}\n")
TELEPORT_IN = TELEPORT.replace("ry(0.9) q[0];\n", "")
SWAP = 'OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; swap q[0], q[2];'
RUS = """OPENQASM 3.0;
include "stdgates.inc";
bit[1] c;
qubit[1] q;
h q[0];
c[0] = measure q[0];
while (!c[0]) {
  h q[0];
  c[0] = measure q[0];
}
"""
QASM2_DYNAMIC = (
    'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; creg c[1]; h q[0]; measure q[0] -> c[0]; '
    "if (c == 1) x q[1]; reset q[0];"
)
PSI = [math.cos(0.45), math.sin(0.45)]
PSI_JSON = json.dumps(PSI)
TINY = """OPENQASM 3.0;
include "stdgates.inc";
bit[1] c;
qubit[2] q;
ry(2e-5) q[0];
c[0] = measure q[0];
if (c[0]) {
  x q[1];
}
"""


def run_json(capsys, *argv):
    code = main(list(argv) + ["--format", "json"])
    return code, json.loads(capsys.readouterr().out)


def codes(d):
    return [f["code"] for f in d["findings"]]


# --------------------------------------------------------------------------- CLI


def test_cli_state_on_dynamic_qasm3(capsys):
    code, d = run_json(capsys, "state", TELEPORT, "--target", PSI_JSON, "--qubits", "2")
    assert code == 0 and d["verdict"] == "pass" and d["details"]["dynamic"] is True
    assert len(d["details"]["outcomes"]) == 4
    code, d = run_json(capsys, "state", NO_Z, "--target", PSI_JSON, "--qubits", "2")
    assert code == 1 and "QA109" in codes(d)
    failing = next(f for f in d["findings"] if f["code"] == "QA109")["data"]["outcomes"]
    assert sorted(r["clbits"] for r in failing) == ["01", "11"]


def test_cli_state_clbits_and_average_outcomes(capsys):
    quarter = json.dumps({"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25})
    code, d = run_json(capsys, "state", TELEPORT, "--target", quarter)
    assert code == 0 and d["details"]["compared"] == "classical_distribution"
    code, d = run_json(capsys, "state", TELEPORT, "--target", '{"0": 0.5, "1": 0.5}', "--clbits", "1")
    assert code == 0 and d["details"]["clbits"] == [1]
    code, d = run_json(capsys, "state", TELEPORT, "--target", '{"0": 1.0}', "--clbits", "1")
    assert code == 1 and codes(d)[0] == "QA110"
    # rare outcome: strict by default, averaged on request
    code, d = run_json(capsys, "state", TINY, "--target", "zero", "--qubits", "1")
    assert code == 1 and codes(d) == ["QA109"]
    code, d = run_json(capsys, "state", TINY, "--target", "zero", "--qubits", "1", "--average-outcomes")
    assert code == 0 and d["details"]["per_outcome"] is False


def test_cli_state_qasm2_dynamic_and_while_loop(capsys):
    # q0 measured then reset; q1 copies the result
    code, d = run_json(capsys, "state", QASM2_DYNAMIC, "--target", '{"00": 0.5, "10": 0.5}', "--qubits", "0,1")
    assert code == 0 and d["verdict"] == "pass"
    code, d = run_json(capsys, "state", RUS, "--target", "one")
    assert code == 0 and d["details"]["loop_iterations"] > 30


def test_cli_equiv_instrument_options(capsys):
    code, d = run_json(
        capsys, "equiv", TELEPORT_IN, SWAP, "--input-qubits", "0", "--output-qubits", "2", "--output-clbits", "none"
    )
    assert code == 0 and d["details"]["compare"] == "instrument"
    assert d["details"]["output_clbits"] == [] and d["details"]["input_qubits"] == [0]
    code, d = run_json(capsys, "equiv", TELEPORT_IN, SWAP, "--input-qubits", "0", "--output-qubits", "2")
    assert code == 1 and codes(d) == ["QA207", "QA208"]
    code, d = run_json(capsys, "equiv", TELEPORT_IN, TELEPORT_IN)
    assert code == 0
    code, d = run_json(capsys, "equiv", TELEPORT_IN, TELEPORT_IN, "--method", "qcec")
    assert code == 3 and codes(d) == ["QA904"]


def test_cli_trace_dynamic_text_and_options(capsys):
    code, d = run_json(capsys, "trace", TELEPORT, "--max-branches", "2")
    assert code == 0 and d["details"]["steps"][-1]["num_branches"] == 4
    assert len(d["details"]["steps"][-1]["branches"]) == 2
    code = main(["trace", TELEPORT, "--format", "text"])
    out = capsys.readouterr().out
    assert code == 0 and "c=01" in out and "branches in total" not in out
    code, d = run_json(capsys, "trace", TELEPORT, "--no-apply-layout")
    assert code == 0


# --------------------------------------------------------------------------- MCP tools


def test_mcp_tools_pass_the_new_arguments():
    pytest.importorskip("mcp")
    from qassert import mcp_server as ms

    d = ms.assert_state(TELEPORT, PSI, qubits=[2])
    assert d["verdict"] == "pass" and d["details"]["per_outcome"] is True
    d = ms.assert_state(TINY, "zero", qubits=[1])
    assert d["verdict"] == "fail"
    d = ms.assert_state(TINY, "zero", qubits=[1], per_outcome=False)
    assert d["verdict"] == "pass"
    d = ms.assert_state(TELEPORT, {"0": 0.5, "1": 0.5}, clbits=[0])
    assert d["verdict"] == "pass" and d["details"]["compared"] == "classical_distribution"
    d = ms.assert_state(TELEPORT, {"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25})
    assert d["verdict"] == "pass"
    d = ms.assert_state(TELEPORT, {"000": 1.0})
    assert d["verdict"] == "error"

    d = ms.check_equivalence(TELEPORT_IN, SWAP, input_qubits=[0], output_qubits=[2], output_clbits=[])
    assert d["verdict"] == "pass"
    d = ms.check_equivalence(TELEPORT_IN, SWAP, input_qubits=[0], output_qubits=[2])
    assert d["verdict"] == "fail" and codes(d) == ["QA207", "QA208"]

    d = ms.trace_circuit(TELEPORT, max_branches=1, apply_layout=False)
    assert d["verdict"] == "pass" and len(d["details"]["steps"][-1]["branches"]) == 1
    json.dumps(d)

    import anyio

    tools = {t.name: t for t in anyio.run(ms.build_server().list_tools)}
    assert {"per_outcome", "clbits"} <= set(tools["assert_state"].input_schema["properties"])
    assert {"input_qubits", "output_qubits", "output_clbits"} <= set(
        tools["check_equivalence"].input_schema["properties"]
    )
    assert {"apply_layout", "max_branches"} <= set(tools["trace_circuit"].input_schema["properties"])
    info = ms.qassert_info()
    assert {"QA109", "QA110", "QA207", "QA208", "QA905"} <= set(info["finding_codes"])


# --------------------------------------------------------------------------- pytest helpers, run_check


def test_pytest_helpers_pass_the_new_arguments():
    assert pp.assert_state_ok(TELEPORT, PSI, qubits=[2]).ok
    assert pp.assert_state_ok(TELEPORT, {"0": 0.5, "1": 0.5}, clbits=[1]).ok
    assert pp.assert_state_ok(TELEPORT, {"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25}).ok
    assert pp.assert_state_ok(TINY, "zero", qubits=[1], per_outcome=False).ok
    with pytest.raises(AssertionError) as info:
        pp.assert_state_ok(TINY, "zero", qubits=[1])
    assert "QA109" in str(info.value)
    assert pp.assert_equiv_ok(TELEPORT_IN, SWAP, input_qubits=[0], output_qubits=[2], output_clbits=[]).ok
    with pytest.raises(AssertionError) as info:
        pp.assert_equiv_ok(TELEPORT_IN, SWAP, input_qubits=[0], output_qubits=[2])
    assert "QA207" in str(info.value)
    helpers = pp.QAssertHelpers()
    assert helpers.trace(TELEPORT, max_branches=2).details["steps"][-1]["num_branches"] == 4


def test_run_check_passes_new_kwargs_inline_and_through_a_worker():
    qc = load_circuit(TELEPORT)
    for options in ({}, {"timeout": 60, "inline_max_qubits": 0}):  # inline, then forced into a worker process
        result = qassert.run_check("assert_state", qc, PSI, qubits=[2], per_outcome=True, **options)
        assert result.verdict == "pass" and result.details["dynamic"] is True
        result = qassert.run_check("assert_state", qc, {"0": 0.5, "1": 0.5}, clbits=[0], **options)
        assert result.verdict == "pass"
        result = qassert.run_check(
            "equiv", load_circuit(TELEPORT_IN), load_circuit(SWAP),
            input_qubits=[0], output_qubits=[2], output_clbits=[], **options
        )
        assert result.verdict == "pass"
        result = qassert.run_check("trace", qc, max_branches=1, apply_layout=True, **options)
        assert result.verdict == "pass" and len(result.details["steps"][-1]["branches"]) == 1
    for name, kwarg in (
        ("assert_state", "per_outcome"), ("assert_state", "clbits"), ("equiv", "input_qubits"),
        ("equiv", "output_qubits"), ("equiv", "output_clbits"), ("trace", "apply_layout"), ("trace", "max_branches"),
    ):
        assert dl.supports_kwarg(name, kwarg)


def test_load_target_for_leaves_classical_dict_widths_to_the_check():
    qc = load_circuit(TELEPORT)  # 3 qubits, 2 classical bits
    assert load_target_for({"01": 1.0}, qc) == {"01": 1.0}
    assert load_target_for('{"0": 1.0}', qc, clbits=[1]) == {"0": 1.0}
    assert load_target_for({"010": 1.0}, qc) == {"010": 1.0}
    from qassert.io import QAssertInputError

    with pytest.raises(QAssertInputError):
        load_target_for({"01": 1.0}, qc, qubits=[2])  # one qubit compared: keys must have one bit
    with pytest.raises(QAssertInputError):
        load_target_for([1, 0], qc)  # statevector of the wrong length
    static = QuantumCircuit(3)
    with pytest.raises(QAssertInputError):
        load_target_for({"01": 1.0}, static)  # no classical bits: must be 3 qubits wide
