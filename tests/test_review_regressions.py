"""Regression tests for bugs found in the independent correctness review."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit.transpiler import CouplingMap

from qassert import assert_state, equiv, trace
from qassert import io as qio

WIDE = 26  # above the statevector limit: stabilizer path


def _ghz(n: int) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(1, n):
        qc.cx(0, i)
    return qc


def _codes(result) -> list[str]:
    return [f.code for f in result.findings]


# ---------------------------------------------------------------- stabilizer path: qubits= order with a dict target


def test_stabilizer_probabilities_respect_permuted_full_qubit_list():
    qc = QuantumCircuit(WIDE)
    qc.x(0)  # |0...01>
    key = "0" * (WIDE - 1) + "1"
    reverse = list(range(WIDE - 1, -1, -1))
    assert assert_state(qc, {key: 1.0}).verdict == "pass"
    # with qubits reversed, circuit qubit 0 is the *leftmost* bit of the compared state
    assert assert_state(qc, {key[::-1]: 1.0}, qubits=reverse).verdict == "pass"
    wrong = assert_state(qc, {key: 1.0}, qubits=reverse)
    assert wrong.verdict == "fail"  # was a false pass
    assert wrong.metrics["trace_distance"] == pytest.approx(1.0)


def test_stabilizer_probabilities_agree_with_statevector_path_on_ordering():
    # same check on 3 qubits goes through the statevector path: both paths must agree
    small = QuantumCircuit(3)
    small.x(0)
    assert assert_state(small, {"100": 1.0}, qubits=[2, 1, 0]).verdict == "pass"
    assert assert_state(small, {"001": 1.0}, qubits=[2, 1, 0]).verdict == "fail"
    rotated = list(range(1, WIDE)) + [0]  # circuit qubit 0 becomes the last (leftmost) compared qubit
    qc = QuantumCircuit(WIDE)
    qc.x(0)
    assert assert_state(qc, {"1" + "0" * (WIDE - 1): 1.0}, qubits=rotated).verdict == "pass"
    assert assert_state(qc, {"0" * (WIDE - 1) + "1": 1.0}, qubits=rotated).verdict == "fail"


# ---------------------------------------------------------------- stabilizer path: near-Clifford rotations


@pytest.mark.parametrize("gate", ["rx", "ry"])
def test_stabilizer_path_does_not_round_near_clifford_rotations(gate):
    # qiskit's Clifford accepts rx(pi + 1e-5) as X; the true state is 5e-6 away (> atol = 1e-6)
    qc = _ghz(WIDE)
    getattr(qc, gate)(math.pi + 1e-5, 3)
    getattr(qc, gate)(-math.pi, 3)
    result = assert_state(qc, "ghz")
    assert result.verdict == "inconclusive"  # was a false "pass (exact stabilizer comparison)"
    assert _codes(result) == ["QA902"]
    # the same construction on few qubits is checked exactly and fails
    small = _ghz(4)
    getattr(small, gate)(math.pi + 1e-5, 3)
    getattr(small, gate)(-math.pi, 3)
    assert assert_state(small, "ghz").verdict == "fail"


def test_stabilizer_path_rounding_respects_atol():
    qc = _ghz(WIDE)
    qc.rz(1e-7, 3)  # trace distance 5e-8
    assert assert_state(qc, "ghz").verdict == "pass"  # within the default atol of 1e-6
    assert assert_state(qc, "ghz", atol=1e-9).verdict == "inconclusive"  # was "pass"
    assert assert_state(qc, {"0" * WIDE: 0.5, "1" * WIDE: 0.5}, atol=1e-9).verdict == "inconclusive"


def test_stabilizer_path_near_clifford_target_circuit():
    target = _ghz(WIDE)
    target.rx(1e-5, 0)
    assert assert_state(_ghz(WIDE), target).verdict == "inconclusive"


def test_stabilizer_path_exact_clifford_rotations_still_pass():
    qc = _ghz(WIDE)
    qc.rz(math.pi / 2, 5)
    qc.sdg(5)
    qc.rx(math.pi, 7)
    qc.x(7)
    qc.cp(math.pi, 1, 2)
    qc.cz(1, 2)
    result = assert_state(qc, "ghz")
    assert result.verdict == "pass"
    assert result.details["clifford_rounding_error_bound"] < 1e-12
    bad = _ghz(WIDE)
    bad.rz(math.pi / 2, 5)
    assert assert_state(bad, "ghz").verdict == "fail"


# ---------------------------------------------------------------- wide gates (multi-controlled X etc.)


@pytest.mark.parametrize("n", [5, 12, 14])
def test_wide_mcx_is_simulated_quickly_and_correctly(n):
    qc = QuantumCircuit(n)
    qc.x(range(n - 1))
    qc.mcx(list(range(n - 1)), n - 1)
    start = time.perf_counter()
    assert assert_state(qc, {"1" * n: 1.0}).verdict == "pass"
    assert assert_state(qc, {"0" + "1" * (n - 1): 1.0}).verdict == "fail"
    not_all = QuantumCircuit(n)
    not_all.x(range(n - 2))
    not_all.mcx(list(range(n - 1)), n - 1)  # one control is 0: target must not flip
    assert assert_state(not_all, {"00" + "1" * (n - 2): 1.0}).verdict == "pass"
    assert time.perf_counter() - start < 30  # 12 qubits took ~100 s, 13+ never finished


def test_wide_mcx_above_dense_limit_is_not_reported_as_non_unitary():
    n = 16
    qc = QuantumCircuit(n)
    qc.x(range(n - 1))
    qc.mcx(list(range(n - 1)), n - 1)
    result = assert_state(qc, {"1" * n: 1.0})  # was: error QA901 "operation 'mcx' ... is not unitary"
    assert result.verdict == "pass"
    traced = trace(qc, top_k=1)
    assert traced.details["truncated"] is False
    assert traced.details["steps"][-1]["top_states"][0]["basis"] == "1" * n


def test_wide_gate_expansion_matches_statevector_reference():
    inner = QuantumCircuit(5, global_phase=0.4)
    inner.h(0)
    inner.cx(0, 3)
    inner.ry(0.3, 4)
    inner.mcx([0, 1, 2, 3], 4)
    inner.cp(0.7, 2, 1)
    qc = QuantumCircuit(6)
    qc.h(range(6))
    qc.append(inner.to_gate(), [5, 0, 3, 1, 4])
    qc.mcp(0.9, [0, 1, 2, 4], 5)
    expected = Statevector(qc)
    assert assert_state(qc, expected, up_to_global_phase=False).verdict == "pass"
    wrong = qc.copy()
    wrong.t(2)
    assert assert_state(wrong, expected).verdict == "fail"
    assert equiv(qc, qc.decompose(), up_to_global_phase=False).verdict == "pass"
    assert equiv(qc, wrong).verdict == "fail"


# ---------------------------------------------------------------- equiv: counterexample that is not one


def test_small_difference_is_not_reported_with_a_fidelity_one_counterexample():
    a = QuantumCircuit(2)
    a.h(0)
    a.cx(0, 1)
    b = a.copy()
    b.rx(1e-6, 1)
    result = equiv(a, b)
    assert result.verdict == "fail"
    finding = result.findings[0]
    assert finding.code == "QA201"
    assert "Counterexample" not in finding.message  # was: "Counterexample: on input |00> ... fidelity 1"
    assert finding.data["counterexample"]["separates_outputs"] is False


# ---------------------------------------------------------------- QA106 with a leading reset


def test_no_start_gate_suggestion_on_a_qubit_the_circuit_resets():
    qc = QuantumCircuit(2)
    qc.reset(0)
    qc.cx(0, 1)
    result = assert_state(qc, {"11": 1.0})
    assert result.verdict == "fail"
    # "X on qubit 0 at the start" would be undone by the reset, so it must not be suggested
    for finding in result.findings:
        if finding.code == "QA106":
            assert {"gate": "x", "qubit": 0, "position": "start"} not in finding.data["all_matches"]
    fixed = QuantumCircuit(2)
    fixed.x(0)
    fixed.reset(0)
    fixed.cx(0, 1)
    assert assert_state(fixed, {"11": 1.0}).verdict != "pass"


# ---------------------------------------------------------------- transpiled circuits in assert_state


def test_assert_state_undoes_a_transpiler_layout_and_says_so():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(2)
    transpiled = transpile(
        qc,
        basis_gates=["cx", "rz", "sx", "x"],
        coupling_map=CouplingMap.from_line(3),
        initial_layout=[2, 1, 0],
        optimization_level=1,
        seed_transpiler=1,
    )
    assert equiv(qc, transpiled).verdict == "pass"
    # was: a fail, because the physical qubit order differs from the original circuit's
    result = assert_state(transpiled, Statevector(qc))
    assert result.verdict == "pass"
    assert result.details["layout"]["applied"] is True
    assert "undone" in result.details["layout_note"]
    # opting out compares the physical qubits as they are, and the result must say why it differs
    physical = assert_state(transpiled, Statevector(qc), apply_layout=False)
    assert physical.verdict == "fail"
    assert "apply_layout=False" in physical.details["layout_note"]
    assert "layout" in physical.findings[0].hint
    assert "layout_note" not in assert_state(qc, Statevector(qc)).details


# ---------------------------------------------------------------- inputs


@pytest.mark.parametrize("name", ["one", "minus", "phi+", "phi-", "psi+", "psi-"])
def test_io_accepts_every_named_state_the_core_knows(name):
    assert qio.load_target(name) == name
    assert qio.load_target(name.upper()) == name


def test_numpy_float32_tolerances_are_accepted():
    qc = QuantumCircuit(1)
    assert assert_state(qc, "zero", atol=np.float32(1e-6)).verdict == "pass"
    assert equiv(qc, qc, atol=np.float32(1e-6), timeout=np.float32(5)).verdict == "pass"
