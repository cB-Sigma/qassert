"""assert_state on dynamic circuits. Expected values are derived by hand (see the comments)
or come from the independent reference in tests/dynref.py, never from qassert itself."""

from __future__ import annotations

import math

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.classical import expr
from qiskit.transpiler import CouplingMap

import dynref
from qassert.core.states import assert_state
from test_dynamic_sim import random_dynamic_circuit

THETA, PHI = 0.9, 0.4
#: |psi> = rz(PHI) ry(THETA) |0> = (cos(T/2) e^{-iP/2}, sin(T/2) e^{+iP/2})
PSI = np.array([math.cos(THETA / 2) * np.exp(-0.5j * PHI), math.sin(THETA / 2) * np.exp(0.5j * PHI)])
EXP_X = math.sin(THETA) * math.cos(PHI)  # <psi|X|psi>
EXP_Y = math.sin(THETA) * math.sin(PHI)
EXP_Z = math.cos(THETA)


def codes(result):
    return [f.code for f in result.findings]


def finding(result, code):
    return next(f for f in result.findings if f.code == code)


def teleport(x_on=("c1", 1), z_on=("c0", 1), prepare=True):
    """Teleport qubit 0 onto qubit 2. c0 = Bell-measurement result of q0, c1 = of q1.

    After outcomes (m0, m1) Bob's qubit holds X^m1 Z^m0 |psi>, so the correct
    program applies X when c1 = 1 and then Z when c0 = 1.
    """
    qc = QuantumCircuit(3, 2)
    if prepare:
        qc.ry(THETA, 0)
        qc.rz(PHI, 0)
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    bits = {"c0": qc.clbits[0], "c1": qc.clbits[1]}
    if x_on is not None:
        with qc.if_test((bits[x_on[0]], x_on[1])):
            qc.x(2)
    if z_on is not None:
        with qc.if_test((bits[z_on[0]], z_on[1])):
            qc.z(2)
    return qc


# --------------------------------------------------------------------------- teleportation


def test_teleportation_delivers_the_state_for_all_four_outcomes():
    result = assert_state(teleport(), PSI, qubits=[2])
    assert result.verdict == "pass" and result.confidence == "exact"
    assert result.details["dynamic"] is True and result.details["per_outcome"] is True
    assert result.details["method"] == "branch_enumeration"
    outcomes = {row["clbits"]: row for row in result.details["outcomes"]}
    assert sorted(outcomes) == ["00", "01", "10", "11"]
    for row in outcomes.values():
        assert row["probability"] == pytest.approx(0.25)
        assert row["fidelity"] == pytest.approx(1.0)
        assert row["trace_distance"] < 1e-9 and row["matches"] is True
    assert result.metrics["num_outcomes"] == 4 and result.metrics["num_outcomes_failing"] == 0
    assert result.metrics["fidelity"] == pytest.approx(1.0)
    assert result.metrics["min_outcome_fidelity"] == pytest.approx(1.0)


def test_teleportation_with_named_and_circuit_targets():
    qc = QuantumCircuit(3, 2)
    qc.h(0)
    qc.compose(teleport(prepare=False), inplace=True)
    assert assert_state(qc, "plus", qubits=[2]).verdict == "pass"
    assert assert_state(qc, "zero", qubits=[2]).verdict == "fail"
    target = QuantumCircuit(1)
    target.ry(THETA, 0)
    target.rz(PHI, 0)
    assert assert_state(teleport(), target, qubits=[2]).verdict == "pass"


def test_teleportation_without_corrections_fails():
    # Without corrections Bob holds I, X, Z or XZ applied to psi with probability 1/4 each: the average
    # is the maximally mixed state, fidelity 1/2 with any pure target.
    result = assert_state(teleport(x_on=None, z_on=None), PSI, qubits=[2])
    assert result.verdict == "fail"
    assert result.metrics["fidelity"] == pytest.approx(0.5)
    assert "QA101" in codes(result)


def test_teleportation_with_corrections_that_do_nothing_fails_per_outcome():
    # Feed-forward is present (so the Bell measurements are mid-circuit, not final) but the corrections
    # are identities. Outcome (m0, m1) leaves Bob with X^m1 Z^m0 |psi>; keys are "c1 c0":
    #   "00": psi (fidelity 1)      "01": Z psi (<Z>^2)
    #   "10": X psi (<X>^2)         "11": XZ psi = -iY psi (<Y>^2)
    # The average over the four outcomes is I/2: fidelity 1/2 with any pure target.
    qc = teleport(x_on=None, z_on=None)
    for bit in qc.clbits:
        with qc.if_test((bit, 1)):
            qc.id(2)
    for per_outcome in (None, True, False):
        result = assert_state(qc, PSI, qubits=[2], per_outcome=per_outcome)
        assert result.verdict == "fail", per_outcome
        assert result.metrics["fidelity"] == pytest.approx(0.5)
        assert result.metrics["trace_distance"] == pytest.approx(0.5)
    result = assert_state(qc, PSI, qubits=[2])
    assert codes(result)[:2] == ["QA101", "QA109"]
    rows = {row["clbits"]: row for row in result.details["outcomes"]}
    assert rows["00"]["matches"] is True and rows["00"]["fidelity"] == pytest.approx(1.0)
    expected = {"01": (EXP_Z**2, "z"), "10": (EXP_X**2, "x"), "11": (EXP_Y**2, "y")}
    failing = {row["clbits"]: row for row in finding(result, "QA109").data["outcomes"]}
    assert sorted(failing) == ["01", "10", "11"]
    for key, (fid, gate) in expected.items():
        assert rows[key]["matches"] is False
        assert failing[key]["probability"] == pytest.approx(0.25)
        assert failing[key]["fidelity"] == pytest.approx(fid)
        assert failing[key]["fix"] == {"gate": gate, "qubit": 2}
    assert result.metrics["num_outcomes_failing"] == 3


def test_teleportation_without_any_feed_forward_compares_the_state_before_the_final_measurements():
    # Without corrections the Bell measurements are final, so (as for any static circuit) they are
    # stripped and qubit 2's reduced state before them is compared: it is I/2, fidelity 1/2.
    result = assert_state(teleport(x_on=None, z_on=None), PSI, qubits=[2])
    assert result.verdict == "fail" and result.details["measurements_stripped"] == 2
    assert result.metrics["fidelity"] == pytest.approx(0.5)


def test_missing_z_correction_fails_exactly_for_outcomes_with_c0_set():
    # Only X is corrected: outcomes with c0 = 1 ("01" and "11", c0 rightmost) are left with Z|psi>,
    # fidelity <psi|Z|psi>^2 = cos(THETA)^2. A Z on qubit 2 repairs them.
    result = assert_state(teleport(z_on=None), PSI, qubits=[2])
    assert result.verdict == "fail"
    assert codes(result)[:2] == ["QA101", "QA109"]
    assert result.metrics["fidelity"] == pytest.approx((1 + EXP_Z**2) / 2)
    assert result.metrics["num_outcomes_failing"] == 2
    data = finding(result, "QA109").data
    assert sorted(row["clbits"] for row in data["outcomes"]) == ["01", "11"]
    for row in data["outcomes"]:
        assert row["probability"] == pytest.approx(0.25)
        assert row["fidelity"] == pytest.approx(EXP_Z**2)
        assert row["fix"] == {"gate": "z", "qubit": 2}
    good = [row for row in result.details["outcomes"] if row["matches"]]
    assert sorted(row["clbits"] for row in good) == ["00", "10"]


def test_wrong_condition_value_fails_for_every_outcome_and_names_the_gate():
    # X applied when c1 == 0 instead of 1: every outcome ends in X|psi> (up to a phase).
    result = assert_state(teleport(x_on=("c1", 0)), PSI, qubits=[2])
    assert result.verdict == "fail"
    assert result.metrics["fidelity"] == pytest.approx(EXP_X**2)
    assert result.metrics["num_outcomes_failing"] == 4
    rows = finding(result, "QA109").data["outcomes"]
    assert all(row["fidelity"] == pytest.approx(EXP_X**2) and row["fix"] == {"gate": "x", "qubit": 2} for row in rows)
    fix = finding(result, "QA106").data
    assert (fix["gate"], fix["qubit"]) == ("x", 2)


def test_swapped_classical_bits_fail_for_the_two_mixed_outcomes():
    # X conditioned on c0 and Z on c1: (0,0) and (1,1) still work; "01" and "10" end in XZ|psi> = -iY|psi>,
    # fidelity <psi|Y|psi>^2, repaired by a Y.
    result = assert_state(teleport(x_on=("c0", 1), z_on=("c1", 1)), PSI, qubits=[2])
    assert result.verdict == "fail"
    rows = finding(result, "QA109").data["outcomes"]
    assert sorted(row["clbits"] for row in rows) == ["01", "10"]
    for row in rows:
        assert row["fidelity"] == pytest.approx(EXP_Y**2)
        assert row["fix"] == {"gate": "y", "qubit": 2}
    assert result.metrics["fidelity"] == pytest.approx((1 + EXP_Y**2) / 2)


def test_wrong_correction_gate_fails():
    qc = teleport(z_on=None)
    with qc.if_test((qc.clbits[0], 1)):
        qc.s(2)  # S instead of Z
    result = assert_state(qc, PSI, qubits=[2])
    assert result.verdict == "fail"
    assert sorted(row["clbits"] for row in finding(result, "QA109").data["outcomes"]) == ["01", "11"]


def test_teleported_state_then_measured_gives_the_right_counts():
    qc = QuantumCircuit(3, 3)
    qc.compose(teleport(), qubits=[0, 1, 2], clbits=[0, 1], inplace=True)
    qc.measure(2, 2)
    p1 = math.sin(THETA / 2) ** 2
    target = {}
    for c in range(4):
        target[f"0{c:02b}"] = (1 - p1) / 4
        target[f"1{c:02b}"] = p1 / 4
    result = assert_state(qc, target)
    assert result.verdict == "pass"
    assert result.details["compared"] == "classical_distribution"
    assert result.metrics["total_variation_distance"] < 1e-12
    assert result.metrics["num_outcomes"] == 8
    # only the data bit: its marginal is the teleported qubit's distribution
    assert assert_state(qc, {"0": 1 - p1, "1": p1}, clbits=[2]).verdict == "pass"
    assert assert_state(qc, {"0": p1, "1": 1 - p1}, clbits=[2]).verdict == "fail"
    # the state before the final measurement is still the teleported state
    assert assert_state(qc, PSI, qubits=[2]).verdict == "pass"


# --------------------------------------------------------------------------- per_outcome


def rare_outcome_circuit():
    # P(c0 = 1) = sin^2(1e-5) ~ 1e-10; in that case qubit 1 is flipped.
    qc = QuantumCircuit(2, 1)
    qc.ry(2e-5, 0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    return qc


def test_per_outcome_catches_a_rare_outcome_that_the_average_hides():
    # averaged state of qubit 1: (1 - 1e-10)|0><0| + 1e-10 |1><1|, trace distance 1e-10 <= atol = 1e-6
    strict = assert_state(rare_outcome_circuit(), "zero", qubits=[1])
    assert strict.verdict == "fail"
    assert codes(strict) == ["QA109"]
    row = finding(strict, "QA109").data["outcomes"][0]
    assert row["clbits"] == "1" and row["probability"] == pytest.approx(1e-10, rel=1e-6)
    assert row["fidelity"] == pytest.approx(0.0, abs=1e-12)
    assert row["fix"] == {"gate": "x", "qubit": 1}
    assert strict.metrics["trace_distance"] == pytest.approx(1e-10, rel=1e-4)

    averaged = assert_state(rare_outcome_circuit(), "zero", qubits=[1], per_outcome=False)
    assert averaged.verdict == "pass"
    assert codes(averaged) == ["QA109"] and averaged.findings[0].severity == "warning"
    assert averaged.details["per_outcome"] is False


def test_per_outcome_catches_likely_outcomes_that_are_off_by_sqrt_atol():
    # c0 is a fair coin; qubit 1 is left in ry(+2e)|0> for c0 = 1 and ry(-2e)|0> for c0 = 0, i.e.
    # cos(e)|0> +- sin(e)|1>. Each outcome is at trace distance sin(e) ~ 1e-3 from |0>, but the cross
    # terms cancel in the average cos^2(e)|0><0| + sin^2(e)|1><1|, at trace distance sin^2(e) ~ 1e-6.
    e = 1e-3
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)) as else_:
        qc.ry(2 * e, 1)
    with else_:
        qc.ry(-2 * e, 1)
    atol = 1.5e-6  # above the average's distance, far below each outcome's
    averaged = assert_state(qc, "zero", qubits=[1], atol=atol, per_outcome=False)
    assert averaged.verdict == "pass"
    assert averaged.metrics["trace_distance"] == pytest.approx(math.sin(e) ** 2, rel=1e-6)
    assert averaged.metrics["max_outcome_trace_distance"] == pytest.approx(math.sin(e), rel=1e-6)
    assert codes(averaged) == ["QA109"] and averaged.findings[0].severity == "warning"
    strict = assert_state(qc, "zero", qubits=[1], atol=atol)
    assert strict.verdict == "fail" and codes(strict) == ["QA109"]
    assert strict.metrics["num_outcomes_failing"] == 2
    # within atol = 1.5e-3 both outcomes are fine
    assert assert_state(qc, "zero", qubits=[1], atol=1.5e-3).verdict == "pass"


def test_outcomes_below_atol_squared_are_ignored():
    # P(c0 = 1) = sin^2(1e-7) ~ 1e-14 < atol^2 = 1e-12
    qc = QuantumCircuit(2, 1)
    qc.ry(2e-7, 0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    result = assert_state(qc, "zero", qubits=[1])
    assert result.verdict == "pass"
    ignored = [row for row in result.details["outcomes"] if row.get("ignored")]
    assert [row["clbits"] for row in ignored] == ["1"]
    assert assert_state(qc, "zero", qubits=[1], atol=1e-8).verdict == "fail"  # 1e-14 > atol^2 = 1e-16


def test_per_outcome_argument_is_validated():
    result = assert_state(teleport(), PSI, qubits=[2], per_outcome="yes")
    assert result.verdict == "error" and codes(result) == ["QA904"]


# --------------------------------------------------------------------------- repeat until success


def repeat_until_one():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)  # the qubit is |0> here
        qc.measure(0, 0)
    return qc


def test_repeat_until_success_while_loop():
    result = assert_state(repeat_until_one(), "one")
    assert result.verdict == "pass"
    assert result.details["loop_iterations"] > 30
    assert result.details["outcomes"] == [
        {"clbits": "1", "probability": pytest.approx(1.0), "fidelity": pytest.approx(1.0),
         "trace_distance": pytest.approx(0.0, abs=1e-9), "matches": True}
    ]
    assert assert_state(repeat_until_one(), {"1": 1.0}).verdict == "pass"
    assert assert_state(repeat_until_one(), "zero").verdict == "fail"


def test_repeat_until_success_state_preparation_by_postselection():
    # |++> has odd parity with probability 1/2; given odd parity the state is (|01> + |10>)/sqrt(2).
    q = QuantumRegister(3)
    c = ClassicalRegister(1)
    qc = QuantumCircuit(q, c)
    with qc.while_loop((c[0], 0)):
        qc.reset([0, 1, 2])
        qc.h([0, 1])
        qc.cx(0, 2)
        qc.cx(1, 2)
        qc.measure(2, c[0])
    result = assert_state(qc, "psi+", qubits=[0, 1])
    assert result.verdict == "pass"
    assert assert_state(qc, "phi+", qubits=[0, 1]).verdict == "fail"
    assert assert_state(qc, [0, 0, 0, 0, 0, 1 / math.sqrt(2), 1 / math.sqrt(2), 0]).verdict == "pass"  # q2 = 1


def test_loop_that_does_not_terminate_is_inconclusive():
    qc = QuantumCircuit(1, 1)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
    result = assert_state(qc, "zero")
    assert result.verdict == "inconclusive" and result.confidence == "none"
    assert codes(result) == ["QA905"]
    assert result.findings[0].location == {"instruction": 0}
    assert result.findings[0].data["remaining_probability"] == pytest.approx(1.0)


# --------------------------------------------------------------------------- bit-flip code


ALPHA, BETA = PSI


def bit_flip(error=None, partial=None, swap_cases=False, with_expr=False, decode=False):
    """3-qubit bit-flip code on d0..d2 with syndrome qubits a0 = d0^d1, a1 = d1^d2 measured into s.

    X on d0 gives (a1 a0) = 01 = 1, X on d1 gives 11 = 3, X on d2 gives 10 = 2.
    """
    d = QuantumRegister(3, "d")
    a = QuantumRegister(2, "a")
    s = ClassicalRegister(2, "s")
    qc = QuantumCircuit(d, a, s)
    qc.ry(THETA, 0)
    qc.rz(PHI, 0)
    qc.cx(0, 1)
    qc.cx(0, 2)
    if error is not None:
        qc.x(error)
    if partial is not None:
        qc.rx(partial[1], partial[0])
    qc.cx(0, 3)
    qc.cx(1, 3)
    qc.cx(1, 4)
    qc.cx(2, 4)
    qc.measure(3, s[0])
    qc.measure(4, s[1])
    table = {1: 0, 3: 1, 2: 2}
    if swap_cases:
        table = {1: 2, 3: 1, 2: 0}
    for value, qubit in table.items():
        if with_expr:
            b0 = s[0] if value & 1 else expr.logic_not(s[0])
            b1 = s[1] if value & 2 else expr.logic_not(s[1])
            condition = expr.logic_and(b0, b1)
        else:
            condition = (s, value)
        with qc.if_test(condition):
            qc.x(qubit)
    if decode:
        qc.cx(0, 2)
        qc.cx(0, 1)
    return qc


ENCODED = np.zeros(8, dtype=complex)
ENCODED[0b000], ENCODED[0b111] = ALPHA, BETA
SYNDROME = {None: "00", 0: "01", 1: "11", 2: "10"}


@pytest.mark.parametrize("with_expr", [False, True])
@pytest.mark.parametrize("error", [None, 0, 1, 2])
def test_bit_flip_code_corrects_any_single_x_error(error, with_expr):
    qc = bit_flip(error, with_expr=with_expr)
    result = assert_state(qc, ENCODED, qubits=[0, 1, 2])
    assert result.verdict == "pass"
    assert [(row["clbits"], row["probability"]) for row in result.details["outcomes"]] == [
        (SYNDROME[error], pytest.approx(1.0))
    ]
    assert assert_state(qc, {SYNDROME[error]: 1.0}).verdict == "pass"
    wrong = {"00": "01", "01": "00", "11": "10", "10": "11"}[SYNDROME[error]]
    assert assert_state(qc, {wrong: 1.0}).verdict == "fail"
    # decoded, the logical qubit is |psi> again and the other data qubits are |00>
    decoded = bit_flip(error, with_expr=with_expr, decode=True)
    assert assert_state(decoded, PSI, qubits=[0]).verdict == "pass"
    assert assert_state(decoded, "zero", qubits=[1, 2]).verdict == "pass"


def test_bit_flip_code_corrects_a_coherent_error_in_both_branches():
    # rx(g) = cos(g/2) I - i sin(g/2) X on d1: no error with probability cos^2(g/2), X with sin^2(g/2)
    g = 0.7
    result = assert_state(bit_flip(partial=(1, g)), ENCODED, qubits=[0, 1, 2])
    assert result.verdict == "pass"
    rows = {row["clbits"]: row for row in result.details["outcomes"]}
    assert rows["00"]["probability"] == pytest.approx(math.cos(g / 2) ** 2)
    assert rows["11"]["probability"] == pytest.approx(math.sin(g / 2) ** 2)
    assert all(row["fidelity"] == pytest.approx(1.0) for row in rows.values())


def test_bit_flip_code_with_wrong_correction_table_fails():
    # syndrome 01 (X on d0) is "corrected" with X on d2: the result X0 X2 |code> is orthogonal to the code state
    result = assert_state(bit_flip(0, swap_cases=True), ENCODED, qubits=[0, 1, 2])
    assert result.verdict == "fail"
    assert result.metrics["fidelity"] == pytest.approx(0.0, abs=1e-12)
    assert finding(result, "QA109").data["outcomes"][0]["clbits"] == "01"
    # an error on d1 is still corrected by this table
    assert assert_state(bit_flip(1, swap_cases=True), ENCODED, qubits=[0, 1, 2]).verdict == "pass"
    # coherent error on d0: the no-error branch passes, the error branch fails
    mixed = assert_state(bit_flip(partial=(0, 0.7), swap_cases=True), ENCODED, qubits=[0, 1, 2])
    assert mixed.verdict == "fail"
    rows = {row["clbits"]: row["matches"] for row in mixed.details["outcomes"]}
    assert rows == {"00": True, "01": False}


def test_transpiled_dynamic_circuit_is_checked_on_the_original_qubits():
    qc = bit_flip(2)
    transpiled = transpile(
        qc,
        coupling_map=CouplingMap.from_line(7),
        basis_gates=["cx", "rz", "sx", "x"],
        optimization_level=1,
        seed_transpiler=5,
    )
    assert transpiled.layout is not None and transpiled.num_qubits == 7
    result = assert_state(transpiled, ENCODED, qubits=[0, 1, 2])
    assert result.verdict == "pass"
    assert result.details["layout"]["applied"] is True and result.metrics["num_qubits"] == 5
    assert result.metrics["num_qubits_physical"] == 7
    assert assert_state(transpiled, {"10": 1.0}).verdict == "pass"
    wrong = np.zeros(8, dtype=complex)
    wrong[0b001], wrong[0b110] = ALPHA, BETA
    assert assert_state(transpiled, wrong, qubits=[0, 1, 2]).verdict == "fail"


# --------------------------------------------------------------------------- reset, overlapping bits


def test_reset_in_the_middle_of_a_circuit():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.reset(0)
    # q0 is |0>; q1 is left maximally mixed
    assert assert_state(qc, "zero", qubits=[0]).verdict == "pass"
    full = assert_state(qc, [1, 0, 0, 0])
    assert full.verdict == "fail" and full.metrics["fidelity"] == pytest.approx(0.5)
    assert full.details["compared"] == "density_matrix"
    assert assert_state(qc, {"0": 0.5, "1": 0.5}, qubits=[1]).verdict == "pass"
    assert assert_state(qc, {"00": 0.5, "10": 0.5}).verdict == "pass"  # no classical bits: qubit probabilities
    assert assert_state(qc, {"00": 0.5, "11": 0.5}).verdict == "fail"

    # reset then re-prepare: a pure state again
    qc.reset(1)
    qc.h(0)
    qc.cx(0, 1)
    assert assert_state(qc, "bell").verdict == "pass"

    # reset of a qubit that is not entangled does not disturb the rest
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(1)
    qc.t(1)
    qc.reset(0)
    target = QuantumCircuit(2)
    target.h(1)
    target.t(1)
    assert assert_state(qc, target).verdict == "pass"


def test_overlapping_measurements_into_one_classical_bit():
    qc = QuantumCircuit(3, 2)
    qc.x(0)
    qc.measure(0, 0)  # c0 = 1
    qc.h(1)
    qc.measure(1, 0)  # c0 = result of q1, the earlier value is gone
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(2)
    qc.measure(2, 1)
    # c1 always equals c0
    assert assert_state(qc, {"00": 0.5, "11": 0.5}).verdict == "pass"
    assert assert_state(qc, {"01": 0.5, "11": 0.5}).verdict == "fail"
    # final measurements into the same bit: the last one wins
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.measure(0, 1)
    with qc.if_test((qc.clbits[1], 1)):
        qc.z(0)
    qc.x(1)
    qc.measure(0, 0)
    qc.measure(1, 0)
    result = assert_state(qc, {"01": 0.5, "11": 0.5})
    assert result.verdict == "pass"


def test_multi_bit_register_and_expression_conditions():
    q = QuantumRegister(3)
    c = ClassicalRegister(2, "c")
    qc = QuantumCircuit(q, c)
    qc.h(0)
    qc.h(1)
    qc.measure([0, 1], [0, 1])
    with qc.if_test((c, 2)):  # only when c1 = 1, c0 = 0
        qc.x(2)
    with qc.if_test(expr.greater(c, 2)):  # only c = 3
        qc.h(2)
    result = assert_state(qc, "zero", qubits=[2])
    assert result.verdict == "fail"
    rows = {row["clbits"]: row for row in result.details["outcomes"]}
    assert {k: v["matches"] for k, v in rows.items()} == {"00": True, "01": True, "10": False, "11": False}
    assert rows["10"]["fidelity"] == pytest.approx(0.0, abs=1e-12)  # |1>
    assert rows["11"]["fidelity"] == pytest.approx(0.5)  # |+>
    fixes = {row["clbits"]: row.get("fix") for row in finding(result, "QA109").data["outcomes"]}
    assert fixes == {"10": {"gate": "x", "qubit": 2}, "11": {"gate": "h", "qubit": 2}}
    # averaged probabilities of qubit 2: P(1) = 1/4 * 1 + 1/4 * 1/2
    assert assert_state(qc, {"0": 0.625, "1": 0.375}, qubits=[2]).verdict == "pass"


# --------------------------------------------------------------------------- classical distributions


def test_classical_distribution_keys_and_orders():
    c = ClassicalRegister(2, "c")
    d = ClassicalRegister(1, "d")
    qc = QuantumCircuit(QuantumRegister(3), c, d)
    qc.x(0)
    qc.measure(0, c[0])
    with qc.if_test((c[0], 1)):
        qc.h(1)
    qc.measure(1, c[1])
    qc.measure(2, d[0])
    # clbit order (d0 c1 c0): c0 = 1 always, c1 random, d0 = 0
    assert assert_state(qc, {"001": 0.5, "011": 0.5}).verdict == "pass"
    assert assert_state(qc, {"0 01": 0.5, "0 11": 0.5}).verdict == "pass"  # Qiskit counts format
    reversed_ = assert_state(qc, {"100": 0.5, "110": 0.5})
    assert reversed_.verdict == "fail" and codes(reversed_) == ["QA110", "QA102"]
    assert finding(reversed_, "QA102").data["kind"] == "reversed_clbits"
    top = finding(reversed_, "QA110").data["top_differences"]
    assert {row["clbits"] for row in top} == {"001", "011", "100", "110"}
    permuted = assert_state(qc, {"010": 0.5, "011": 0.5})  # c0 and c1 exchanged
    assert codes(permuted) == ["QA110", "QA102"]
    assert finding(permuted, "QA102").data["circuit_clbit_to_target_clbit"] == {0: 1, 1: 0}
    # subsets, in the order given: clbits[0] is the rightmost character
    assert assert_state(qc, {"01": 0.5, "11": 0.5}, clbits=[0, 1]).verdict == "pass"  # keys are (c1 c0)
    assert assert_state(qc, {"10": 0.5, "11": 0.5}, clbits=[1, 0]).verdict == "pass"  # keys are (c0 c1)
    assert assert_state(qc, {"10": 0.5, "11": 0.5}, clbits=[0, 1]).verdict == "fail"
    assert assert_state(qc, {"0": 1.0}, clbits=[2]).verdict == "pass"
    assert result_details(assert_state(qc, {"0": 1.0}, clbits=[2]))["classical_registers"] == [
        {"name": "c", "clbits": [0, 1]},
        {"name": "d", "clbits": [2]},
    ]


def result_details(result):
    return result.details


def test_classical_distribution_input_errors():
    qc = teleport()
    bad_width = assert_state(qc, {"000": 1.0})
    assert bad_width.verdict == "error" and codes(bad_width) == ["QA904"]
    assert "qubits=[...]" in bad_width.findings[0].hint  # 3 = number of qubits: say how to compare qubits
    both = assert_state(qc, {"00": 1.0}, qubits=[0, 1], clbits=[0, 1])
    assert both.verdict == "error" and "cannot be combined" in both.summary
    assert assert_state(qc, PSI, clbits=[0]).verdict == "error"
    assert assert_state(qc, {"0": 1.0}, clbits=[5]).verdict == "error"
    assert assert_state(QuantumCircuit(1), {"0": 1.0}, clbits=[0]).verdict == "error"
    assert assert_state(qc, {"00": 0.7, "11": 0.7}).verdict == "error"  # does not sum to 1


def test_clbits_on_a_static_circuit_uses_the_measurement_map():
    qc = QuantumCircuit(3, 3)
    qc.x(0)
    qc.h(1)
    qc.measure(0, 2)
    qc.measure(1, 0)
    # c2 = q0 = 1, c0 = q1 random, c1 never written
    assert assert_state(qc, {"100": 0.5, "101": 0.5}, clbits=[0, 1, 2]).verdict == "pass"
    assert assert_state(qc, {"1": 1.0}, clbits=[2]).verdict == "pass"
    assert assert_state(qc, {"0": 1.0}, clbits=[1]).verdict == "pass"
    # without clbits= a static circuit's dict target is still about qubits (q2 q1 q0)
    assert assert_state(qc, {"001": 0.5, "011": 0.5}).verdict == "pass"

    ghz = QuantumCircuit(12, 12)
    ghz.h(0)
    for i in range(11):
        ghz.cx(i, i + 1)
    ghz.measure(range(12), range(12))
    assert assert_state(ghz, {"0" * 12: 0.5, "1" * 12: 0.5}, clbits=list(range(12))).verdict == "pass"
    assert assert_state(ghz, {"00": 0.5, "11": 0.5}, clbits=[3, 9]).verdict == "pass"


@pytest.mark.parametrize("chunk", range(3))
def test_classical_distribution_matches_the_reference_on_random_circuits(chunk):
    for seed in range(400 + 15 * chunk, 415 + 15 * chunk):
        qc = random_dynamic_circuit(seed)
        m = qc.num_clbits
        extra = ClassicalRegister(qc.num_qubits, "f")
        qc.add_register(extra)
        qc.measure(range(qc.num_qubits), extra)
        width = m + qc.num_qubits
        expected = {format(k, f"0{width}b"): float(np.real(np.trace(v))) for k, v in dynref.run(qc).items()}
        expected = {k: v for k, v in expected.items() if v > 1e-13}
        result = assert_state(qc, expected, atol=1e-9)
        assert result.verdict == "pass", seed
        if len(expected) > 1:
            keys = sorted(expected)
            shifted = dict(expected)
            delta = min(shifted[keys[0]], 1e-3)
            shifted[keys[0]] -= delta
            shifted[keys[1]] += delta
            assert assert_state(qc, shifted, atol=1e-6).verdict == "fail", seed


@pytest.mark.parametrize("chunk", range(2))
def test_per_outcome_states_match_the_reference_on_random_circuits(chunk):
    """For every outcome, the conditional state from the reference, purified when it is pure."""
    checked = 0
    for seed in range(500 + 20 * chunk, 520 + 20 * chunk):
        qc = random_dynamic_circuit(seed)
        # a classical no-op at the end: no measurement is "final", so nothing is stripped
        qc.store(qc.clbits[0], expr.lift(qc.clbits[0]))
        reference = dynref.run(qc)
        total = sum(v for v in reference.values())
        evals, evecs = np.linalg.eigh(total)
        result = assert_state(qc, evecs[:, -1], atol=1e-7)
        if evals[-1] > 1 - 1e-12:  # the averaged state is pure: every outcome must carry it
            assert result.verdict == "pass", seed
            checked += 1
        else:
            assert result.verdict == "fail", seed
            assert result.metrics["fidelity"] == pytest.approx(evals[-1], abs=1e-9), seed
        probs = {format(k, f"0{qc.num_clbits}b"): float(np.real(np.trace(v))) for k, v in reference.items()}
        got = {row["clbits"]: row["probability"] for row in result.details["outcomes"]}
        assert got == pytest.approx({k: v for k, v in probs.items() if v > 1e-12}, abs=1e-9), seed
    assert checked >= 1


# --------------------------------------------------------------------------- limits and fallbacks


def test_density_fallback_is_used_and_reported():
    qc = QuantumCircuit(2, 13)
    for i in range(13):
        qc.h(0)
        qc.measure(0, i)
    with qc.if_test((qc.clbits[12], 1)):
        qc.x(1)
    # qubit 1 copies the last coin; qubit 0 holds it too
    result = assert_state(qc, {"00": 0.5, "11": 0.5}, qubits=[0, 1])
    assert result.verdict == "pass" and result.details["method"] == "density_matrix"
    marginal = assert_state(qc, {"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25}, clbits=[0, 12])
    assert marginal.verdict == "pass"


def test_too_large_dynamic_circuits_are_inconclusive():
    wide = QuantumCircuit(25, 1)
    wide.h(range(25))
    wide.measure(0, 0)
    with wide.if_test((wide.clbits[0], 1)):
        wide.x(1)
    result = assert_state(wide, "zero")
    assert result.verdict == "inconclusive" and codes(result) == ["QA902"]

    many = QuantumCircuit(13, 13)
    many.h(range(13))
    many.measure(range(13), range(13))
    with many.if_test((many.clbits[0], 1)):
        many.x(0)
    result = assert_state(many, "zero")
    assert result.verdict == "inconclusive" and codes(result) == ["QA902"]


def test_unsupported_construct_is_an_error_with_location():
    from qiskit.circuit.classical import types

    qc = QuantumCircuit(1, 1)
    qc.h(0)
    flag = qc.add_input("flag", types.Bool())
    with qc.if_test(flag):
        qc.x(0)
    result = assert_state(qc, "zero")
    assert result.verdict == "error" and codes(result) == ["QA901"]
    assert "input variables" in result.summary


def test_wide_dynamic_circuit_full_register_comparison_without_dense_matrices():
    # 14 qubits: GHZ on all, then measure qubit 0 and undo the entanglement conditioned on the result
    n = 14
    qc = QuantumCircuit(n, 1)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(range(n))
    assert assert_state(qc, "zero").verdict == "pass"
    result = assert_state(qc, "one")
    assert result.verdict == "fail" and result.metrics["fidelity"] == pytest.approx(0.0, abs=1e-12)
    # without the correction: |0...0> or |1...1> with probability 1/2
    qc2 = QuantumCircuit(n, 1)
    qc2.h(0)
    for i in range(n - 1):
        qc2.cx(i, i + 1)
    qc2.measure(0, 0)
    with qc2.if_test((qc2.clbits[0], 1)):
        qc2.z(1)
    result = assert_state(qc2, "zero")
    assert result.verdict == "fail" and result.metrics["fidelity"] == pytest.approx(0.5)
    assert result.metrics["trace_distance"] == pytest.approx(0.5)
    assert {row["clbits"]: row["matches"] for row in result.details["outcomes"]} == {"0": True, "1": False}


# --------------------------------------------------------------------------- leftover gap: transpiled targets


def test_transpiled_target_circuit_has_its_layout_undone():
    logical = QuantumCircuit(3)
    logical.h(0)
    logical.cx(0, 2)
    logical.t(2)
    logical.cx(2, 1)
    transpiled = transpile(
        logical,
        coupling_map=CouplingMap.from_line(6),
        basis_gates=["cx", "rz", "sx", "x"],
        initial_layout=[4, 0, 2],
        optimization_level=1,
        seed_transpiler=2,
    )
    assert transpiled.num_qubits == 6 and transpiled.layout is not None
    result = assert_state(logical, transpiled)
    assert result.verdict == "pass"
    assert "layout undone" in result.details["target"]
    assert assert_state(transpiled, transpiled).verdict == "pass"
    other = logical.copy()
    other.x(1)
    assert assert_state(other, transpiled).verdict == "fail"
    # apply_layout=False: the target is the 6-qubit physical state, so widths no longer agree
    physical = assert_state(logical, transpiled, apply_layout=False)
    assert physical.verdict == "error" and "6 qubit(s)" in physical.summary
    assert assert_state(transpiled, transpiled, apply_layout=False).verdict == "pass"
