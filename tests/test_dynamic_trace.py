"""trace on dynamic and transpiled circuits; expected states are derived by hand."""

from __future__ import annotations

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.classical import types
from qiskit.transpiler import CouplingMap

from qassert.core.trace import trace
from test_dynamic_states import teleport


def codes(result):
    return [f.code for f in result.findings]


def test_teleportation_trace_lists_all_branches_with_their_classical_bits():
    result = trace(teleport())
    assert result.verdict == "pass" and result.details["dynamic"] is True
    steps = result.details["steps"]
    assert [s["gate"] for s in steps] == ["ry", "rz", "h", "cx", "cx", "h", "measure", "measure", "if_else", "if_else"]
    assert [s["num_branches"] for s in steps] == [1, 1, 1, 1, 1, 1, 2, 4, 4, 4]
    assert steps[6]["clbits"] == [0] and steps[8]["clbits"] == [1]
    # before any measurement the usual pure-state fields are there
    assert "amplitude" in steps[3]["top_states"][0] and steps[3]["entangled_pairs"] == [[1, 2]]
    # at the end every branch has probability 1/4 and Bob's qubit (2) has P(1) = sin^2(theta/2) on average
    assert sorted(b["clbits"] for b in steps[-1]["branches"]) == ["00", "01", "10", "11"]
    assert all(b["probability"] == pytest.approx(0.25) for b in steps[-1]["branches"])
    assert steps[-1]["qubit_marginals"][2]["p1"] == pytest.approx(math.sin(0.45) ** 2)
    assert steps[-1]["qubit_marginals"][2]["purity"] == pytest.approx(1.0)
    # before the corrections Bob's qubit is maximally mixed on average
    assert steps[7]["qubit_marginals"][2]["purity"] == pytest.approx(0.5)
    assert result.metrics["num_branches"] == 4
    assert any("dynamic" in note for note in result.details["notes"])


def test_branch_listing_is_capped_but_counted():
    qc = QuantumCircuit(4, 4)
    qc.h(range(4))
    qc.measure(range(4), range(4))
    with qc.if_test((qc.clbits[0], 1)):
        qc.z(1)
    result = trace(qc, max_branches=3, top_k=1)
    last = result.details["steps"][-1]
    assert last["num_branches"] == 16 and len(last["branches"]) == 3
    assert [b["clbits"] for b in last["branches"]] == ["0000", "0001", "0010"]  # ties: lower classical value first
    assert trace(qc, max_branches=0).verdict == "error"


def test_final_measurements_are_still_ignored_in_a_dynamic_trace():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    qc.measure(1, 1)
    result = trace(qc)
    assert codes(result) == ["QA103"]
    assert [s["gate"] for s in result.details["steps"]] == ["h", "measure", "if_else"]
    assert result.details["measurements_stripped"] == 1


def test_trace_through_a_while_loop_and_reset():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    qc.reset(0)
    result = trace(qc)
    steps = result.details["steps"]
    assert [s["gate"] for s in steps] == ["h", "measure", "while_loop", "reset"]
    assert steps[2]["num_branches"] == 1 and steps[2]["branches"][0]["clbits"] == "1"
    assert steps[2]["top_states"][0]["basis"] == "1"
    assert steps[3]["top_states"][0]["basis"] == "0" and steps[3]["branches"][0]["clbits"] == "1"


def test_trace_stops_only_at_unsupported_constructs():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    flag = qc.add_input("flag", types.Bool())
    with qc.if_test(flag):
        qc.x(0)
    result = trace(qc)
    assert result.verdict == "pass" and codes(result) == ["QA301"]
    assert result.findings[0].severity == "warning"
    assert result.details["truncated"] is True

    forever = QuantumCircuit(1, 1)
    forever.h(0)
    with forever.while_loop((forever.clbits[0], 0)):
        forever.x(0)
    result = trace(forever)
    assert result.verdict == "inconclusive" and codes(result) == ["QA905"]
    assert [s["gate"] for s in result.details["steps"]] == ["h"]
    assert result.details["truncated"] is True


def test_trace_of_a_transpiled_circuit_reports_original_qubits():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 2)
    qc.cx(2, 1)
    transpiled = transpile(
        qc,
        coupling_map=CouplingMap.from_line(5),
        basis_gates=["cx", "rz", "sx", "x"],
        initial_layout=[3, 0, 1],
        optimization_level=1,
        seed_transpiler=1,
    )
    initial = transpiled.layout.initial_index_layout(filter_ancillas=True)
    assert initial == [3, 0, 1]
    result = trace(transpiled)
    assert result.verdict == "pass"
    assert result.details["layout"] == {"applied": True, "logical_qubits": 3, "physical_qubits": 5}
    assert result.metrics["num_qubits"] == 3 and result.metrics["num_qubits_physical"] == 5
    steps = result.details["steps"]
    # the first gates act on physical qubit 3, which holds logical qubit 0
    first = transpiled.data[0]
    assert [transpiled.find_bit(q).index for q in first.qubits] == [3]
    assert steps[0]["qubits"] == [0]
    # last step: routing permutation undone; the logical qubits are in the GHZ state, ancillas in |0>
    last = steps[-1]
    traced = result.details.get("qubits_traced", list(range(5)))
    width = len(traced)
    ghz = {"0" * width: 0.5, "0" * (width - 3) + "111": 0.5}
    assert {s["basis"]: pytest.approx(s["prob"]) for s in last["top_states"]} == ghz
    if transpiled.layout.final_index_layout() != initial:
        assert last["gate"] == "layout_permutation" and last["index"] is None
    assert any("layout" in note and "undone" in note for note in result.details["notes"])

    # apply_layout=False: physical qubits as they are
    physical = trace(transpiled, apply_layout=False)
    assert physical.details["layout"] == {"applied": False, "physical_qubits": 5}
    assert physical.details["steps"][0]["qubits"] == [3]
    assert all(s["gate"] != "layout_permutation" for s in physical.details["steps"])
    final_phys = transpiled.layout.final_index_layout()
    expected = sum(1 << p for p in final_phys)
    assert {s["basis"] for s in physical.details["steps"][-1]["top_states"]} == {"00000", format(expected, "05b")}


def test_trace_of_a_transpiled_dynamic_circuit():
    qc = QuantumCircuit(3, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(2)
    transpiled = transpile(
        qc,
        coupling_map=CouplingMap.from_line(4),
        basis_gates=["cx", "rz", "sx", "x"],
        initial_layout=[2, 3, 0],
        optimization_level=1,
        seed_transpiler=1,
    )
    result = trace(transpiled)
    assert result.verdict == "pass" and result.details["dynamic"] is True
    last = result.details["steps"][-1]
    # logical qubits (q2 q1 q0): 000 with c=0, 101 with c=1
    final = {b["clbits"]: b["top_states"][0]["basis"][-3:] for b in last["branches"]}
    assert final == {"0": "000", "1": "101"}
    measure = next(s for s in result.details["steps"] if s["gate"] == "measure")
    assert measure["qubits"] == [0]  # physical qubit 2 is reported as logical qubit 0
