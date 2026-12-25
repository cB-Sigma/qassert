"""trace: expectations are derived by hand."""

from __future__ import annotations

import json
import math

import pytest
from qiskit import QuantumCircuit

from qassert.core.trace import trace

S2 = 1 / math.sqrt(2)


def codes(result):
    return [f.code for f in result.findings]


def marginal(step, qubit):
    return step["qubit_marginals"][qubit]


def test_bell_trace():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    result = trace(qc)
    assert result.verdict == "pass" and result.confidence == "exact"
    assert result.metrics == {"num_qubits": 2, "num_steps": 2}
    assert any("rightmost" in note for note in result.details["notes"])
    h, cx = result.details["steps"]

    assert (h["index"], h["gate"], h["qubits"], h["params"]) == (0, "h", [0], [])
    # (|00> + |01>)/sqrt2: qubit 0 is the rightmost bit
    assert [s["basis"] for s in h["top_states"]] == ["00", "01"]
    assert [s["prob"] for s in h["top_states"]] == pytest.approx([0.5, 0.5])
    assert h["top_states"][0]["amplitude"] == pytest.approx(S2)
    assert marginal(h, 0)["p1"] == pytest.approx(0.5)
    assert marginal(h, 0)["purity"] == pytest.approx(1.0)
    assert marginal(h, 0)["bloch"] == pytest.approx([1, 0, 0], abs=1e-12)
    assert marginal(h, 1)["bloch"] == pytest.approx([0, 0, 1], abs=1e-12)
    assert h["entangled_pairs"] == []

    assert (cx["index"], cx["gate"], cx["qubits"]) == (1, "cx", [0, 1])
    assert [s["basis"] for s in cx["top_states"]] == ["00", "11"]
    for q in (0, 1):
        assert marginal(cx, q)["p1"] == pytest.approx(0.5)
        assert marginal(cx, q)["purity"] == pytest.approx(0.5)
        assert marginal(cx, q)["bloch"] == pytest.approx([0, 0, 0], abs=1e-12)
    assert cx["entangled_pairs"] == [[0, 1]]


def test_bloch_vector_axes_and_little_endian_labels():
    qc = QuantumCircuit(2)
    qc.x(1)  # |10>: qubit 1 is the left bit
    qc.h(0)
    qc.s(0)  # qubit 0 -> (|0> + i|1>)/sqrt2 = +Y
    qc.rx(0.5, 1)
    steps = trace(qc).details["steps"]
    assert steps[0]["top_states"][0]["basis"] == "10"
    assert marginal(steps[0], 1)["p1"] == pytest.approx(1.0)
    assert marginal(steps[0], 1)["bloch"] == pytest.approx([0, 0, -1], abs=1e-12)
    assert marginal(steps[0], 0)["p1"] == pytest.approx(0.0)
    assert marginal(steps[2], 0)["bloch"] == pytest.approx([0, 1, 0], abs=1e-12)
    # second amplitude after S is i/sqrt2 on |11>
    amp = {s["basis"]: s["amplitude"] for s in steps[2]["top_states"]}
    assert amp["11"] == pytest.approx(1j * S2)
    assert steps[3]["params"] == [0.5]
    # RX(0.5) on |1>: P(1) = cos^2(0.25), Bloch = (0, sin 0.5, -cos 0.5)
    assert marginal(steps[3], 1)["p1"] == pytest.approx(math.cos(0.25) ** 2)
    assert marginal(steps[3], 1)["bloch"] == pytest.approx([0, math.sin(0.5), -math.cos(0.5)], abs=1e-12)
    assert steps[3]["entangled_pairs"] == []


def test_ghz_pairs_and_top_k():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    result = trace(qc, top_k=1)
    steps = result.details["steps"]
    assert [s["entangled_pairs"] for s in steps] == [[], [[0, 1]], [[0, 1], [0, 2], [1, 2]]]
    assert all(len(s["top_states"]) == 1 for s in steps)
    assert steps[-1]["top_states"][0]["basis"] == "000"  # tie broken by lower index
    assert "000" in result.summary


def test_barriers_are_skipped_but_indices_refer_to_circuit_data():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.barrier()
    qc.cx(0, 1)
    steps = trace(qc).details["steps"]
    assert [s["index"] for s in steps] == [0, 2]
    assert [s["gate"] for s in steps] == ["h", "cx"]


def test_final_measurements_are_ignored():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    result = trace(qc)
    assert result.verdict == "pass"
    assert codes(result) == ["QA103"]
    assert len(result.details["steps"]) == 2
    assert result.details["truncated"] is False


def test_trace_continues_past_a_mid_circuit_measurement():
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.cx(0, 1)
    result = trace(qc)
    assert result.verdict == "pass"
    assert codes(result) == []
    steps = result.details["steps"]
    assert [s["gate"] for s in steps] == ["h", "measure", "cx"]
    assert [s["num_branches"] for s in steps] == [1, 2, 2]
    assert result.details["truncated"] is False and result.details["dynamic"] is True
    # after the measurement: |00> with c=0 and |01> with c=1; after the CNOT the second is |11>
    after_measure = {b["clbits"]: b for b in steps[1]["branches"]}
    assert after_measure["0"]["probability"] == pytest.approx(0.5)
    assert after_measure["0"]["top_states"][0]["basis"] == "00"
    assert after_measure["1"]["top_states"][0]["basis"] == "01"
    final = {b["clbits"]: b["top_states"][0]["basis"] for b in steps[2]["branches"]}
    assert final == {"0": "00", "1": "11"}
    assert steps[2]["top_states"] == [
        {"basis": "00", "prob": pytest.approx(0.5)},
        {"basis": "11", "prob": pytest.approx(0.5)},
    ]


def test_trace_follows_classical_control():
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    result = trace(qc)
    assert result.verdict == "pass"
    assert codes(result) == []
    steps = result.details["steps"]
    assert [s["gate"] for s in steps] == ["h", "measure", "if_else"]
    assert steps[2]["clbits"] == [0]
    final = {b["clbits"]: b["top_states"][0]["basis"] for b in steps[2]["branches"]}
    assert final == {"0": "00", "1": "11"}
    assert steps[2]["qubit_marginals"][1]["p1"] == pytest.approx(0.5)
    assert steps[2]["entangled_pairs"] is None


def test_too_many_qubits_is_inconclusive():
    def busy(n):
        qc = QuantumCircuit(n)
        qc.h(range(n))
        return qc

    result = trace(busy(17))
    assert result.verdict == "inconclusive" and codes(result) == ["QA902"]
    assert trace(busy(3), max_qubits=2).verdict == "inconclusive"
    assert trace(busy(17), max_qubits=17).verdict == "pass"
    # idle qubits do not count: only the qubits that gates act on are simulated
    assert trace(QuantumCircuit(17)).verdict == "pass"


def test_pairs_only_up_to_ten_qubits():
    qc = QuantumCircuit(11)
    qc.h(0)
    qc.cx(0, 10)
    result = trace(qc)
    assert result.details["steps"][-1]["entangled_pairs"] is None
    assert any("null" in note for note in result.details["notes"])
    assert result.details["steps"][-1]["top_states"][1]["basis"] == "1" + "0" * 9 + "1"
    qc10 = QuantumCircuit(10)
    qc10.h(0)
    qc10.cx(0, 9)
    assert trace(qc10).details["steps"][-1]["entangled_pairs"] == [[0, 9]]


def test_invalid_input():
    assert codes(trace("h q[0];")) == ["QA904"]
    assert codes(trace(QuantumCircuit(1), top_k=0)) == ["QA904"]
    assert trace(QuantumCircuit(1), top_k=0).verdict == "error"


def test_json_is_deterministic():
    def run():
        qc = QuantumCircuit(3)
        qc.h(0)
        qc.ry(0.3, 1)
        qc.cx(0, 2)
        qc.cp(0.7, 1, 2)
        return trace(qc).to_json()

    first = run()
    assert first == run()
    data = json.loads(first)
    assert data["details"]["steps"][0]["top_states"][0]["amplitude"] == [0.7071067812, 0.0]
