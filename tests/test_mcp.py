import json
import sys
from pathlib import Path

import anyio
import pytest

pytest.importorskip("mcp")

from qassert import mcp_server as ms  # noqa: E402
from qassert.result import CODES  # noqa: E402

SRC = str(Path(__file__).resolve().parents[1] / "src")
BELL = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'
BELL_X = BELL + " x q[0];"
EXPECTED = {"assert_state", "trace_circuit", "check_equivalence", "circuit_cost", "assert_function", "qassert_info"}
EXPECTED |= {"qassert_lint"}


def test_tools_registered_with_descriptions():
    server = ms.build_server()
    tools = anyio.run(server.list_tools)
    by_name = {t.name: t for t in tools}
    assert set(by_name) == EXPECTED
    for t in tools:
        assert t.description and len(t.description) > 80
    assert "rightmost" in by_name["assert_state"].description
    props = by_name["assert_state"].input_schema["properties"]
    assert {"circuit", "target", "atol", "qubits", "up_to_global_phase"} <= set(props)
    assert "OPENQASM" in props["circuit"]["description"]
    assert by_name["check_equivalence"].input_schema["required"] == ["circuit_a", "circuit_b"]


def test_info():
    info = ms.qassert_info()
    assert info["finding_codes"] == CODES
    assert info["uses_ai"] is False
    assert "generic-heavyhex" in info["cost_backends"]
    json.dumps(info)


def test_cost_tool_direct():
    d = ms.circuit_cost(BELL, backend="all-to-all")
    assert d["verdict"] == "pass" and d["tool"] == "cost"
    d = ms.circuit_cost(BELL, backend="all-to-all", max_two_qubit_gates=0)
    assert d["verdict"] == "fail" and d["findings"][0]["code"] == "QA401"


@pytest.mark.parametrize("bad", ["", "nonsense", "OPENQASM 2.0; qreg q[1]; bogus q[0];", "/etc/passwd.qasm",
                                 "x.py", 5])
def test_bad_input_never_raises(bad):
    for fn in (lambda: ms.circuit_cost(bad), lambda: ms.trace_circuit(bad),
               lambda: ms.assert_state(bad, "bell"), lambda: ms.check_equivalence(bad, BELL)):
        d = fn()
        assert d["verdict"] == "error"
        json.dumps(d)


def test_files_not_accepted(tmp_path):
    p = tmp_path / "bell.qasm"
    p.write_text(BELL)
    d = ms.circuit_cost(str(p))
    assert d["verdict"] == "error" and d["findings"][0]["code"] == "QA904"
    py = tmp_path / "evil.py"
    marker = tmp_path / "ran"
    py.write_text(f"open({str(marker)!r}, 'w').write('x')\n")
    d = ms.circuit_cost(str(py))
    assert d["verdict"] == "error" and not marker.exists()


def test_state_and_equiv_direct():
    pytest.importorskip("qassert.core.states")
    pytest.importorskip("qassert.core.equiv")
    assert ms.assert_state(BELL, "bell")["verdict"] == "pass"
    assert ms.assert_state(BELL, [0.7071, 0, 0, 0.7071])["verdict"] == "pass"
    assert ms.assert_state(BELL, {"00": 0.5, "11": 0.5})["verdict"] == "pass"
    assert ms.assert_state(BELL_X, "bell")["verdict"] == "fail"
    assert ms.assert_state(BELL, [1, 0])["verdict"] == "error"
    assert ms.check_equivalence(BELL, BELL)["verdict"] == "pass"
    assert ms.check_equivalence(BELL, BELL_X)["verdict"] == "fail"
    assert ms.check_equivalence(BELL, BELL, method="magic")["verdict"] == "error"


def test_in_process_client():
    from mcp import Client

    async def go():
        async with Client(ms.build_server()) as c:
            r = await c.call_tool("circuit_cost", {"circuit": BELL, "backend": "generic-line"})
            assert not r.is_error
            assert r.structured_content["verdict"] == "pass"
            r = await c.call_tool("circuit_cost", {"circuit": "garbage"})
            assert r.structured_content["verdict"] == "error"
            res = await c.read_resource("qassert://codes")
            assert json.loads(res.contents[0].text) == CODES
    anyio.run(go)


def test_stdio_end_to_end():
    from mcp import Client
    from mcp.client.stdio import StdioServerParameters

    params = StdioServerParameters(command=sys.executable, args=["-m", "qassert.mcp_server"],
                                   env={"PYTHONPATH": SRC})

    async def go():
        with anyio.fail_after(60):
            async with Client(params) as c:
                tools = await c.list_tools()
                assert {t.name for t in tools.tools} == EXPECTED
                r = await c.call_tool("circuit_cost", {"circuit": BELL, "backend": "all-to-all"})
                assert r.structured_content["verdict"] == "pass"
                r = await c.call_tool("qassert_info", {})
                assert r.structured_content["finding_codes"]["QA904"] == "Invalid input"
    anyio.run(go)


# ---- time limits, QASM3, pass-through arguments

BELL3 = 'OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; cx q[0], q[1];'


def _slow_qasm(n=22):
    from qiskit import QuantumCircuit, qasm2

    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
        qc.t(q)
    for q in range(n - 1):
        qc.cx(q, q + 1)
    return qasm2.dumps(qc)


def test_every_check_tool_has_timeout_and_new_args():
    tools = {t.name: t for t in anyio.run(ms.build_server().list_tools)}
    for name in ("assert_state", "trace_circuit", "check_equivalence", "circuit_cost"):
        props = tools[name].input_schema["properties"]
        assert "timeout" in props, name
        assert "timeout" not in tools[name].input_schema.get("required", [])
    assert "apply_layout" in tools["assert_state"].input_schema["properties"]
    assert "compare" in tools["check_equivalence"].input_schema["properties"]
    assert "QA903" in ms.INSTRUCTIONS and "timeout" in ms.INSTRUCTIONS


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


def test_default_timeout_and_env_override(monkeypatch):
    monkeypatch.delenv("QASSERT_MCP_TIMEOUT", raising=False)
    seen = _capture(monkeypatch)
    ms.trace_circuit(BELL)
    assert seen["timeout"] == 60.0 and "timeout" in seen["timeout_source"]
    ms.circuit_cost(BELL, timeout=5)
    assert seen["timeout"] == 5
    monkeypatch.setenv("QASSERT_MCP_TIMEOUT", "120")
    ms.assert_state(BELL, "bell")
    assert seen["timeout"] == 120.0
    monkeypatch.setenv("QASSERT_MCP_TIMEOUT", "junk")
    ms.check_equivalence(BELL, BELL)
    assert seen["timeout"] == 60.0
    assert ms.qassert_info()["default_timeout_seconds"] == 60.0


def test_optional_args_only_passed_when_set(monkeypatch):
    seen = _capture(monkeypatch)
    ms.assert_state(BELL, "bell")
    assert "apply_layout" not in seen
    ms.assert_state(BELL, "bell", apply_layout=False)
    assert seen["apply_layout"] is False
    seen.clear()
    ms.check_equivalence(BELL, BELL)
    assert "compare" not in seen
    ms.check_equivalence(BELL, BELL, compare="unitary")
    assert seen["compare"] == "unitary"
    assert ms.check_equivalence(BELL, BELL, compare="sideways")["verdict"] == "error"


def test_optional_args_unsupported_by_core(monkeypatch):
    _capture(monkeypatch, supported=False)
    d = ms.check_equivalence(BELL, BELL, compare="measured")
    assert d["verdict"] == "error" and d["findings"][0]["code"] == "QA904"
    d = ms.assert_state(BELL, "bell", apply_layout=True)
    assert d["verdict"] == "error" and "apply_layout" in d["summary"]


def test_real_timeout_is_inconclusive():
    d = ms.assert_state(_slow_qasm(), "ghz", timeout=1)
    assert d["verdict"] == "inconclusive" and d["confidence"] == "none"
    assert d["findings"][0]["code"] == "QA903" and "`timeout`" in d["findings"][0]["message"]


def test_bad_timeout_is_error():
    assert ms.trace_circuit(BELL, timeout=-1)["verdict"] == "error"


def test_qasm3_text_accepted():
    assert ms.assert_state(BELL3, "bell")["verdict"] == "pass"
    assert ms.check_equivalence(BELL3, BELL)["verdict"] == "pass"
    assert ms.circuit_cost(BELL3, backend="all-to-all")["verdict"] == "pass"
    assert ms.trace_circuit(BELL3)["verdict"] == "pass"


def test_includes_cannot_read_server_files(tmp_path):
    secret = tmp_path / "secret.inc"
    secret.write_text("topsecret q;\n")
    for text in (f'OPENQASM 2.0; include "{secret}"; qreg q[1];', f'OPENQASM 3.0; include "{secret}"; qubit q;'):
        d = ms.trace_circuit(text)
        assert d["verdict"] == "error" and "topsecret" not in json.dumps(d)


def test_in_process_client_timeout_argument():
    from mcp import Client

    async def go():
        async with Client(ms.build_server()) as c:
            r = await c.call_tool("trace_circuit", {"circuit": BELL3, "timeout": 30})
            assert r.structured_content["verdict"] == "pass"
            r = await c.call_tool("check_equivalence", {"circuit_a": BELL3, "circuit_b": BELL, "timeout": None})
            assert r.structured_content["verdict"] == "pass"
    anyio.run(go)
