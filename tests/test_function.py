"""assert_function: oracles, adders, comparators, phase oracles, and buggy versions of each."""

from __future__ import annotations

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.circuit.library import UnitaryGate

import funclib as L
import qassert
from qassert import assert_function
from qassert.core import function as F
from qassert.result import CODES


def codes(result):
    return [f.code for f in result.findings]


def finding(result, code):
    return next(f for f in result.findings if f.code == code)


def passes(result, method=None, confidence="exact"):
    assert result.verdict == "pass", str(result)
    assert result.confidence == confidence
    if method is not None:
        assert result.details["method"] == method
    return result


def fails(result, *expected_codes):
    assert result.verdict == "fail", str(result)
    for code in expected_codes:
        assert code in codes(result), (code, codes(result), str(result))
    return result


# --------------------------------------------------------------------------- the four kinds


def toffoli():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    return qc


@pytest.mark.parametrize("spec", [
    lambda x: (x & 1) & (x >> 1),
    lambda x: x == 3,
    "x == 3",
    "x[0] and x[1]",
    "popcount(x) == 2",
    [0, 0, 0, 1],
    (0, 0, 0, 1),
    np.array([0, 0, 0, 1]),
    {0: 0, 1: 0, 2: 0, 3: 1},
    {"00": 0, "01": 0, "10": 0, "11": 1},
    {"0": "0", "1": "0", "2": "0", "3": "1"},
    {(0,): 0, (1,): 0, (2,): False, (3,): True},
])
def test_xor_oracle_spec_forms(spec):
    r = passes(assert_function(toffoli(), spec, inputs=[0, 1], outputs=[2]), "bitstring")
    assert r.metrics["num_basis_inputs_checked"] == 8  # every x and every y
    assert r.metrics["operator_distance_upper_bound"] == 0
    assert r.details["engine"]["name"] is None and r.details["engine"]["guarantee"] == "exact"
    assert r.details["exhaustive"] is True


def test_xor_oracle_wrong_function():
    r = fails(assert_function(toffoli(), "x[0] or x[1]", inputs=[0, 1], outputs=[2]), "QA501")
    f = finding(r, "QA501")
    ex = f.data["counterexamples"][0]
    assert ex["input"] == {"x": 1} and ex["input_bits"] == {"x": "01"}
    assert ex["expected"] == {"y": 1} and ex["observed"][0]["outputs"] == {"y": 0}
    assert ex["observed"][0]["probability"] == 1.0
    assert f.data["num_failing"] == 4 and f.data["num_checked"] == 8
    assert r.metrics["num_failing_inputs"] == 4
    assert r.metrics["operator_distance_lower_bound"] == pytest.approx(math.sqrt(0.5))


def test_compute_kind_only_requires_zero_output():
    # "set" the output: right from |0>, not a XOR for y = 1
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    qc.ccx(0, 2, 1, ctrl_state=2)  # x0 = 0 and y' = 1: flips x1; never fires when y started in 0
    passes(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], kind="compute"))
    r = fails(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], kind="xor"), "QA502", "QA505")
    assert "starts in |0>" in finding(r, "QA505").message
    assert finding(r, "QA505").data["first_failing_output_register_value"] == {"y": 1}
    ex = finding(r, "QA502").data["counterexamples"][0]
    assert ex["output_register_before"] == {"y": 1}


def test_permutation_kind_increment():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    qc.cx(0, 1)
    qc.x(0)
    passes(assert_function(qc, "(x + 1) % 8", inputs=[0, 1, 2], kind="permutation"))
    r = fails(assert_function(qc, "(x + 2) % 8", inputs=[0, 1, 2], kind="permutation"), "QA501", "QA507")
    assert finding(r, "QA507").data["additive_offset"] == {"x": -1}
    r = fails(assert_function(qc, "(x - 1) % 8", inputs=[0, 1, 2], kind="permutation"), "QA501")
    assert finding(r, "QA507").data["additive_offset"] == {"x": 2}


def test_permutation_must_be_injective():
    r = assert_function(toffoli(), "x & 3", inputs=[0, 1, 2], kind="permutation")
    assert r.verdict == "error" and codes(r) == ["QA904"] and "not injective" in r.summary


def test_phase_oracle_cz():
    qc = QuantumCircuit(2)
    qc.cz(0, 1)
    passes(assert_function(qc, "x == 3", inputs=[0, 1], kind="phase"), "bitstring")
    r = passes(assert_function(qc, "x != 3", inputs=[0, 1], kind="phase"))  # global phase -1: the complement
    f = finding(r, "QA508")
    assert f.severity == "info" and "1 - f" in f.message
    assert abs(abs(r.metrics["global_phase"]) - math.pi) < 1e-9
    r = fails(assert_function(qc, "x != 3", inputs=[0, 1], kind="phase", up_to_global_phase=False), "QA508")
    assert finding(r, "QA508").severity == "error"
    r = fails(assert_function(qc, "x == 2", inputs=[0, 1], kind="phase"), "QA501")
    assert "marks the wrong inputs" in r.summary


def test_phase_oracle_with_s_instead_of_z():
    qc = QuantumCircuit(2)
    qc.cs(0, 1)
    r = fails(assert_function(qc, "x == 3", inputs=[0, 1], kind="phase"), "QA504")
    assert "not (-1)^f(x)" in finding(r, "QA504").message
    assert finding(r, "QA504").data["phases_are_signs"] is False


def test_phase_oracle_that_is_not_diagonal():
    qc = QuantumCircuit(2)
    qc.cz(0, 1)
    qc.x(0)
    r = fails(assert_function(qc, "x == 3", inputs=[0, 1], kind="phase"), "QA502")
    assert "Not diagonal" in finding(r, "QA502").message


# --------------------------------------------------------------------------- phases


def test_input_dependent_phase_fails_bitstring_and_dense():
    qc = QuantumCircuit(3)
    qc.rccx(0, 1, 2)  # relative-phase Toffoli: right on every basis state, wrong phases
    for kw in ({}, {"method": "simulate"}, {"engine": "statevector"}):
        r = fails(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], **kw), "QA504")
        assert r.metrics["num_failing_inputs"] == 0
        f = finding(r, "QA504")
        assert "phase that depends on the input" in f.message and f.data["num_deviating"] == 3
        assert r.metrics["operator_distance_lower_bound"] > 0.7
    assert assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2]).details["method"] == "bitstring"


def test_relative_phase_that_cancels_passes():
    qc = QuantumCircuit(4)  # compute with RCCX, use, uncompute with its inverse
    qc.rccx(0, 1, 3)
    qc.cx(3, 2)
    qc.append(qc.data[0].operation.inverse(), [0, 1, 3])
    passes(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], ancillas=[3]), "bitstring")
    qc = QuantumCircuit(4)
    L.margolus(qc, 0, 1, 3)
    qc.cx(3, 2)
    qc.compose(_inverse_margolus(), [0, 1, 3], inplace=True)
    passes(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], ancillas=[3]), "statevector")


def _inverse_margolus():
    qc = QuantumCircuit(3)
    L.margolus(qc, 0, 1, 2)
    return qc.inverse()


def test_decomposed_toffoli_and_margolus():
    good = QuantumCircuit(3)
    L.toffoli_clifford_t(good, 0, 1, 2)
    r = passes(assert_function(good, "x == 3", inputs=[0, 1], outputs=[2]), "statevector")
    assert r.metrics["operator_distance_upper_bound"] < 1e-13
    assert "not a permutation" in r.details["bitstring_not_used"]
    bad = QuantumCircuit(3)
    L.margolus(bad, 0, 1, 2)
    fails(assert_function(bad, "x == 3", inputs=[0, 1], outputs=[2]), "QA504")


def test_global_phase_option():
    qc = QuantumCircuit(3, global_phase=0.3)
    qc.ccx(0, 1, 2)
    r = passes(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2]))
    assert r.metrics["global_phase"] == pytest.approx(0.3)
    assert finding(r, "QA508").severity == "info"
    r = fails(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], up_to_global_phase=False), "QA508")
    assert r.metrics["operator_distance_lower_bound"] == pytest.approx(2 * math.sin(0.15))
    for kw in ({"method": "simulate"},):
        fails(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], up_to_global_phase=False, **kw), "QA508")
        passes(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], **kw))


def test_small_rotation_and_the_inconclusive_band():
    def circuit(eps):
        qc = QuantumCircuit(3)
        qc.ccx(0, 1, 2)
        qc.ry(eps, 2)
        return qc

    passes(assert_function(circuit(1e-10), "x == 3", inputs=[0, 1], outputs=[2]), "statevector")
    r = fails(assert_function(circuit(1e-3), "x == 3", inputs=[0, 1], outputs=[2]), "QA501")
    assert "not certain" in finding(r, "QA501").message
    assert r.metrics["num_failing_inputs"] == 0
    assert r.metrics["operator_distance_lower_bound"] == pytest.approx(5e-4, rel=1e-3)
    passes(assert_function(circuit(1e-3), "x == 3", inputs=[0, 1], outputs=[2], atol=1e-2))
    # 8 columns each off by 0.6e-8: the largest column is below atol, the Frobenius bound above
    r = assert_function(circuit(1.2e-8), "x == 3", inputs=[0, 1], outputs=[2])
    assert r.verdict == "inconclusive" and codes(r) == ["QA903"] and r.confidence == "none"
    assert r.metrics["operator_distance_lower_bound"] < 1e-8 < r.metrics["operator_distance_upper_bound"]


def test_small_phase_error():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    qc.rz(1e-4, 0)
    for kw in ({}, {"method": "simulate"}):
        r = fails(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], **kw), "QA504")
        assert r.metrics["operator_distance_lower_bound"] == pytest.approx(5e-5, rel=1e-3)  # 2 sin(arc / 4)
        passes(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], atol=1e-3, **kw))


# --------------------------------------------------------------------------- ancillas, borrowed, garbage


def test_dirty_ancilla():
    qc = L.and_ladder(5, uncompute=False)
    r = fails(assert_function(qc, "x == 31", inputs="x", outputs="out"), "QA503")
    assert codes(r)[0] == "QA503"
    f = finding(r, "QA503")
    ex = f.data["counterexamples"][0]
    assert ex["input"] == {"x": 3} and ex["observed"][0]["ancilla_qubits_not_zero"] == [5]
    assert "garbage=" in f.hint
    passes(assert_function(L.and_ladder(5), "x == 31", inputs="x", outputs="out"))


def test_garbage_allows_leftovers_and_skips_phases():
    qc = L.and_ladder(5, uncompute=False)
    r = passes(assert_function(qc, "x == 31", inputs="x", outputs="out", garbage="anc"))
    assert r.details["phases_compared"] is False and "phases were not compared" in r.summary
    assert "global_phase" not in r.metrics
    r = passes(assert_function(qc, "x == 31", inputs="x", outputs="out", garbage="anc", method="simulate"))
    fails(assert_function(qc, "x == 30", inputs="x", outputs="out", garbage="anc"), "QA501")
    fails(assert_function(qc, "x == 30", inputs="x", outputs="out", garbage="anc", method="simulate"), "QA501")
    # garbage in a superposition (not a basis state) is still garbage
    qc2 = qc.copy()
    qc2.h(qc2.qregs[1][0])
    passes(assert_function(qc2, "x == 31", inputs="x", outputs="out", garbage="anc"), "statevector")


def test_implicit_ancillas_are_reported():
    qc = L.and_ladder(4)
    r = passes(assert_function(qc, "x == 15", inputs=[0, 1, 2, 3], outputs=[6]))
    assert r.details["registers"]["implicit_ancillas"] == [4, 5]
    r = passes(assert_function(qc, "x == 15", inputs=[0, 1, 2, 3], outputs=[6], ancillas=[4, 5]))
    assert r.details["registers"]["ancillas"] == [4, 5] and r.details["registers"]["implicit_ancillas"] == []


def test_ancilla_that_must_start_in_zero_is_not_borrowed():
    qc = L.and_ladder(4)
    r = fails(assert_function(qc, "x == 15", inputs="x", outputs="out", borrowed="anc"), "QA501")
    assert finding(r, "QA501").data["counterexamples"][0]["borrowed_before"] != "00"


def test_borrowed_qubit():
    # out(4) ^= x0 x1 x2 from four Toffolis that borrow qubit 3 in any state
    qc = QuantumCircuit(5)
    for _ in range(2):
        qc.ccx(2, 3, 4)
        qc.ccx(0, 1, 3)
    r = passes(assert_function(qc, "x == 7", inputs=[0, 1, 2], outputs=[4], borrowed=[3]))
    assert r.metrics["num_basis_inputs_checked"] == 32  # x, y and the borrowed qubit
    bad = QuantumCircuit(5)
    bad.ccx(0, 1, 3)
    bad.ccx(2, 3, 4)
    r = fails(assert_function(bad, "x == 7", inputs=[0, 1, 2], outputs=[4], borrowed=[3]), "QA502")
    assert "borrowed" in finding(r, "QA502").message or "borrowed" in str(finding(r, "QA502").data)


# --------------------------------------------------------------------------- Grover oracles


@pytest.mark.parametrize("style,method", [("hmcxh", "statevector"), ("mcp", "bitstring")])
def test_grover_phase_oracle(style, method):
    n, marked = 5, 19
    qc = L.grover_phase(n, marked, style=style)
    r = passes(assert_function(qc, lambda x: x == marked, inputs=range(n), kind="phase"), method)
    assert r.metrics["num_basis_inputs"] == 32
    r = fails(assert_function(qc, "x == 20", inputs=range(n), kind="phase"), "QA501", "QA507")
    assert finding(r, "QA507").data["input_offset"] == 1
    r = fails(assert_function(qc, "x == 18", inputs=range(n), kind="phase"), "QA501", "QA507")
    assert finding(r, "QA507").data["input_offset"] == -1
    r = fails(assert_function(qc, "x == 25", inputs=range(n), kind="phase"), "QA501", "QA506")  # 10011 reversed
    assert finding(r, "QA506").data == {"bit_order": {"x": "big"}}
    passes(assert_function(qc, "x == 25", inputs=range(n), kind="phase", bit_order="big"))
    passes(assert_function(qc, "x == 25", inputs=list(reversed(range(n))), kind="phase"))
    fails(assert_function(qc, "x == 7", inputs=range(n), kind="phase"), "QA501")


def test_grover_oracle_forgot_to_undo_x_gates():
    n, marked = 4, 5
    qc = L.grover_phase(n, marked, style="mcp")
    for q in (1, 3):
        qc.x(q)  # the X gates around the zero bits applied once more: no longer diagonal
    fails(assert_function(qc, lambda x: x == marked, inputs=range(n), kind="phase"), "QA502")


def test_grover_bitflip_oracle():
    n, marked = 5, 19
    qc = L.grover_bitflip(n, marked)
    passes(assert_function(qc, lambda x: x == marked, inputs=range(n), outputs=[n]), "bitstring")
    r = fails(assert_function(qc, "x == 25", inputs=range(n), outputs=[n]), "QA501", "QA506")
    assert "opposite bit order" in finding(r, "QA506").message
    # negated oracle: an X too many on the output
    qc.x(n)
    r = fails(assert_function(qc, lambda x: x == marked, inputs=range(n), outputs=[n]), "QA501", "QA507")
    assert finding(r, "QA507").data["xor_mask"] == 1 and finding(r, "QA507").data["qubits"] == [n]


def test_multi_marked_phase_oracle_truth_table():
    qc = QuantumCircuit(3)
    qc.cz(0, 1)
    qc.ccz(0, 1, 2)
    table = [0, 0, 0, 1, 0, 0, 0, 0]  # 011 gets -1; 111 gets (-1)(-1) = +1
    passes(assert_function(qc, table, inputs=[0, 1, 2], kind="phase"))
    fails(assert_function(qc, [0, 0, 0, 1, 0, 0, 0, 1], inputs=[0, 1, 2], kind="phase"), "QA501")


# --------------------------------------------------------------------------- adders and comparators


@pytest.mark.parametrize("n", [1, 2, 3, 5])
def test_cuccaro_adder(n):
    add = lambda a, b: (a, (a + b) % 2 ** (n + 1))  # noqa: E731
    r = passes(assert_function(L.cuccaro(n), add, inputs=L.cuccaro_registers(n), kind="permutation"), "bitstring")
    assert r.metrics["num_basis_inputs"] == 2 ** (2 * n + 1)
    assert r.details["registers"]["implicit_ancillas"] == [0]


def test_cuccaro_adder_as_compute_with_carry_out():
    n = 3
    qc = L.cuccaro(n)
    regs = {"a": [1, 2, 3], "b": [4, 5, 6]}
    # the sum overwrites b, so "inputs preserved" does not hold: say so
    r = fails(assert_function(qc, "(a + b) >> 3", inputs=regs, outputs=[7], kind="compute"), "QA502")
    assert finding(r, "QA502").data["counterexamples"][0]["input"] == {"a": 1, "b": 0}
    # with don't-care for the carry-out qubit set, the in-place form covers it
    spec = lambda a, b: (a, (a + b) % 16) if b < 8 else None  # noqa: E731
    r = passes(assert_function(qc, spec, inputs=L.cuccaro_registers(n), kind="permutation"))
    assert r.metrics["num_basis_inputs"] == 64


def test_cuccaro_bugs():
    n = 4
    regs = L.cuccaro_registers(n)
    add = "(a, (a + b) % 32)"
    r = fails(assert_function(L.cuccaro(n, bug="carry_in"), add, inputs=regs, kind="permutation"), "QA501", "QA507")
    assert finding(r, "QA507").data["additive_offset"] == {"b": 1}
    r = fails(assert_function(L.cuccaro(n, bug="no_carry_out"), add, inputs=regs, kind="permutation"), "QA501")
    ex = finding(r, "QA501").data["counterexamples"][0]
    assert ex["input"] == {"a": 15, "b": 1} and ex["expected"] == {"a": 15, "b": 16}
    assert ex["observed"][0]["inputs"] == {"a": 15, "b": 0}
    r = fails(assert_function(L.cuccaro(n, bug="no_uncompute"), add, inputs=regs, kind="permutation"),
              "QA501", "QA503")
    assert finding(r, "QA503").data["ancilla_qubits"] == [0]
    r = fails(assert_function(L.cuccaro(n), add, inputs=regs, kind="permutation", bit_order="big"), "QA501", "QA506")
    assert finding(r, "QA506").data == {"bit_order": {"a": "little", "b": "little"}}
    r = fails(assert_function(L.cuccaro(n), add, inputs=regs, kind="permutation", bit_order={"b": "big"}), "QA506")
    assert finding(r, "QA506").data == {"bit_order": {"b": "little"}}


def test_adder_with_exchanged_registers():
    n = 3
    qc = L.cuccaro(n)
    regs = {"a": [4, 5, 6], "b": [1, 2, 3]}
    r = fails(assert_function(qc, "(a, (a + b) % 8)", inputs=regs, kind="permutation", garbage=[7]),
              "QA501", "QA506")
    assert finding(r, "QA506").data == {"swap_registers": ["a", "b"]}


@pytest.mark.parametrize("n", [1, 2, 4])
def test_comparator(n):
    regs = {"a": list(range(1, n + 1)), "b": list(range(n + 1, 2 * n + 1))}
    out = [2 * n + 1]
    passes(assert_function(L.comparator(n), lambda a, b: a < b, inputs=regs, outputs=out), "bitstring")
    passes(assert_function(L.comparator(n), "a < b", inputs=regs, outputs=out))
    r = fails(assert_function(L.comparator(n), "a <= b", inputs=regs, outputs=out), "QA501")
    assert finding(r, "QA501").data["num_failing"] == 2 * 2**n  # a == b, for y = 0 and y = 1
    ex = finding(r, "QA501").data["counterexamples"][0]
    assert ex["input"] == {"a": 0, "b": 0}
    fails(assert_function(L.comparator(n, bug="less_equal"), "a < b", inputs=regs, outputs=out), "QA501")
    passes(assert_function(L.comparator(n, bug="less_equal"), "a <= b", inputs=regs, outputs=out))
    r = fails(assert_function(L.comparator(n, bug="a_left_inverted"), "a < b", inputs=regs, outputs=out), "QA502")
    assert codes(r)[0] == "QA502"


def test_comparator_with_exchanged_operands():
    n = 3
    regs = {"a": [1, 2, 3], "b": [4, 5, 6]}
    r = fails(assert_function(L.comparator(n), "b < a", inputs=regs, outputs=[7]), "QA501", "QA506")
    assert finding(r, "QA506").data == {"swap_registers": ["a", "b"]}


# --------------------------------------------------------------------------- large classical circuits


def test_forty_qubit_adder_is_sampled_never_passed():
    n = 19
    qc = L.cuccaro(n)
    assert qc.num_qubits == 40
    add = lambda a, b: (a, (a + b) % 2 ** (n + 1))  # noqa: E731
    r = assert_function(qc, add, inputs=L.cuccaro_registers(n), kind="permutation")
    assert r.verdict == "inconclusive" and r.confidence == "heuristic" and codes(r) == ["QA509"]
    assert r.details["exhaustive"] is False and r.details["sampled"] is True
    assert r.metrics["num_basis_inputs_checked"] == F.SAMPLES_BITSTRING
    assert "operator_distance_upper_bound" not in r.metrics
    assert finding(r, "QA509").data["num_basis_inputs_log2"] == 39
    assert not r  # a sample never passes
    # a bug is found by the sample and is a definite fail
    for bug in ("carry_in", "no_carry_out", "no_uncompute"):
        r = fails(assert_function(L.cuccaro(n, bug=bug), add, inputs=L.cuccaro_registers(n), kind="permutation"))
        assert r.confidence == "exact" and r.details["sampled"] is True


def test_two_hundred_qubit_adder_sampled():
    n = 100
    add = lambda a, b: (a, (a + b) % 2 ** (n + 1))  # noqa: E731
    r = assert_function(L.cuccaro(n), add, inputs=L.cuccaro_registers(n), kind="permutation")
    assert r.verdict == "inconclusive" and codes(r) == ["QA509"]
    r = fails(assert_function(L.cuccaro(n, bug="no_carry_out"), add, inputs=L.cuccaro_registers(n),
                              kind="permutation"), "QA501")
    assert r.to_json()  # 100-bit integers serialise


def test_forty_qubit_circuit_checked_exhaustively():
    n = 14
    qc = L.and_ladder(n)  # 14 inputs, 12 ancillas, 1 output
    wide = QuantumCircuit(40)
    wide.compose(qc, range(qc.num_qubits), inplace=True)
    for q in range(qc.num_qubits, 40):  # more work qubits, computed and uncomputed
        wide.cx(0, q)
    for q in range(qc.num_qubits, 40):
        wide.cx(0, q)
    r = passes(assert_function(wide, lambda x: x == 2**n - 1, inputs=range(n), outputs=[qc.num_qubits - 1]),
               "bitstring")
    assert r.metrics["num_qubits"] == 40 and r.metrics["num_basis_inputs"] == 2 ** (n + 1)
    wide.cx(1, 39)  # garbage in the last work qubit
    r = fails(assert_function(wide, lambda x: x == 2**n - 1, inputs=range(n), outputs=[qc.num_qubits - 1]), "QA503")
    assert finding(r, "QA503").data["counterexamples"][0]["observed"][0]["ancilla_qubits_not_zero"] == [39]
    assert finding(r, "QA503").data["num_failing"] == 2**n


def test_max_basis_states_switches_to_sampling():
    qc = L.cuccaro(4)
    add = "(a, (a + b) % 32)"
    r = assert_function(qc, add, inputs=L.cuccaro_registers(4), kind="permutation", max_basis_states=100)
    assert r.verdict == "inconclusive" and codes(r) == ["QA509"]
    assert r.metrics["num_basis_inputs_checked"] == 512  # all of them were sampled, and it still does not pass
    r = assert_function(L.cuccaro(4, bug="carry_in"), add, inputs=L.cuccaro_registers(4), kind="permutation",
                        max_basis_states=100)
    assert r.verdict == "fail"


def test_engine_work_budget_switches_to_sampling(monkeypatch):
    qc = L.grover_phase(8, 77)
    monkeypatch.setattr(F, "DENSE_WORK_BUDGET", 2**16)
    r = assert_function(qc, "x == 77", inputs=range(8), kind="phase")
    assert r.verdict == "inconclusive" and r.confidence == "heuristic" and codes(r) == ["QA509"]
    assert "work budget" in r.summary
    r = assert_function(qc, "x != 0", inputs=range(8), kind="phase")
    assert r.verdict == "fail"
    monkeypatch.setattr(F, "DENSE_WORK_BUDGET", 16)
    r = assert_function(qc, "x == 77", inputs=range(8), kind="phase")
    assert r.verdict == "inconclusive" and codes(r) == ["QA902"]


def test_too_wide_for_any_engine():
    qc = QuantumCircuit(30)
    for q in range(29):
        qc.cx(q, q + 1)
    qc.h(0)
    qc.h(0)
    r = assert_function(qc, "x", inputs=[0], outputs=[29], garbage=range(1, 29))
    assert r.verdict == "inconclusive" and codes(r) == ["QA902"]
    assert r.details["engine"]["name"] is None


# --------------------------------------------------------------------------- differential tests


def _random_classical(rng, n, depth):
    qc = QuantumCircuit(n)
    for _ in range(depth):
        kind = rng.integers(0, 5)
        qs = [int(q) for q in rng.permutation(n)]
        if kind == 0:
            qc.x(qs[0])
        elif kind == 1:
            qc.cx(qs[0], qs[1])
        elif kind == 2 and n >= 3:
            qc.ccx(qs[0], qs[1], qs[2], ctrl_state=int(rng.integers(0, 4)))
        elif kind == 3:
            qc.swap(qs[0], qs[1])
        elif n >= 4:
            k = int(rng.integers(3, min(n, 6)))
            qc.mcx(qs[:k], qs[k], ctrl_state=int(rng.integers(0, 2**k)))
    return qc


@pytest.mark.parametrize("seed", range(12))
def test_bitstring_agrees_with_dense_on_random_reversible_circuits(seed):
    from qiskit.quantum_info import Operator

    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 8))
    qc = _random_classical(rng, n, int(rng.integers(1, 25)))
    perm = np.argmax(np.abs(Operator(qc).data), axis=0)  # the permutation, from Qiskit's own matrix
    table = [int(v) for v in perm]
    for kw in ({}, {"engine": "statevector"}):
        passes(assert_function(qc, table, inputs=range(n), kind="permutation", **kw))
    # as an XOR oracle on a split of the qubits: take f from the y = 0 column, then both methods must agree
    n_in = n - 2
    ins, outs = list(range(n_in)), [n_in, n_in + 1]
    f = [int(perm[x]) >> n_in for x in range(2**n_in)]
    a = assert_function(qc, f, inputs=ins, outputs=outs)
    b = assert_function(qc, f, inputs=ins, outputs=outs, engine="statevector")
    assert a.details["method"] == "bitstring" and b.details["method"] == "statevector"
    assert a.verdict == b.verdict and codes(a) == codes(b)
    assert a.metrics["num_failing_inputs"] == b.metrics["num_failing_inputs"]
    # reference: the oracle holds iff U |x, y> = |x, y ^ f(x)> for all x, y
    ok = all(int(perm[x | (y << n_in)]) == (x | ((y ^ f[x]) << n_in)) for x in range(2**n_in) for y in range(4))
    assert (a.verdict == "pass") == ok
    # a perturbed table must fail in both
    wrong = list(table)
    wrong[0], wrong[1] = wrong[1], wrong[0]
    for kw in ({}, {"engine": "statevector"}):
        r = fails(assert_function(qc, wrong, inputs=range(n), kind="permutation", **kw), "QA501")
        assert r.metrics["num_failing_inputs"] == 2


@pytest.mark.parametrize("seed", range(8))
def test_bitstring_phases_agree_with_dense(seed):
    from qiskit.quantum_info import Operator

    rng = np.random.default_rng(100 + seed)
    n = int(rng.integers(2, 6))
    qc = QuantumCircuit(n)
    for _ in range(int(rng.integers(1, 20))):
        qs = [int(q) for q in rng.permutation(n)]
        gate = rng.choice(["z", "s", "t", "cz", "cp", "x", "cx", "y", "rz", "ccz", "mcp"])
        if gate in ("z", "s", "t", "x", "y"):
            getattr(qc, gate)(qs[0])
        elif gate in ("cz", "cx"):
            getattr(qc, gate)(qs[0], qs[1])
        elif gate == "cp":
            qc.cp(math.pi, qs[0], qs[1])
        elif gate == "rz":
            qc.rz(math.pi / 2, qs[0])
        elif gate == "ccz" and n >= 3:
            qc.ccz(*qs[:3])
        elif gate == "mcp" and n >= 4:
            qc.mcp(math.pi, qs[:3], qs[3])
    u = Operator(qc).data
    perm = np.argmax(np.abs(u), axis=0)
    phases = u[perm, np.arange(2**n)]
    table = [int(v) for v in perm]
    uniform = bool(np.allclose(phases, phases[0]))
    a = assert_function(qc, table, inputs=range(n), kind="permutation")
    b = assert_function(qc, table, inputs=range(n), kind="permutation", engine="statevector")
    assert a.details["method"] == "bitstring" and b.details["method"] == "statevector"
    assert a.verdict == b.verdict == ("pass" if uniform else "fail")
    assert a.metrics["operator_distance_lower_bound"] == pytest.approx(
        b.metrics["operator_distance_lower_bound"], abs=1e-9)
    if not uniform:
        assert codes(a) == codes(b) == ["QA504"]
        assert finding(a, "QA504").data["num_deviating"] == finding(b, "QA504").data["num_deviating"]


def test_enumeration_covers_every_input_exactly_once():
    # the bit-vectors of the free bits must be the binary counter 0 .. 2**k - 1
    for k, n_in in ((3, 1), (3, 3), (5, 2), (11, 7), (13, 13)):
        s = F._Samples(list(range(k)), n_in, None)
        index = np.arange(2**k)
        for i in range(k):
            assert np.array_equal(s.unpack(s.init_wire(i)), ((index >> i) & 1).astype(bool))
        bits = np.random.default_rng(k).integers(0, 2, 2**n_in).astype(bool)
        assert np.array_equal(s.unpack(s.spread(bits)), bits[index & (2**n_in - 1)])
        assert s.state(5) == 5 and s.entry(2**n_in + 1) == 1 % 2**n_in + (0 if n_in > 0 else 0)
    explicit = F._Samples([4, 2, 7], 2, [5, 0, 3, 6, 1, 1, 1, 1])
    assert explicit.full(0) == (1 << 4) | (1 << 7) and explicit.domain() == [1, 0, 3, 2, 1, 1, 1, 1]
    assert list(explicit.unpack(explicit.init_wire(1))) == [False, False, True, True, False, False, False, False]


def test_sampling_is_deterministic_and_covers_corners():
    from qassert.core._funcspec import resolve_roles

    roles = resolve_roles(QuantumCircuit(60), 60, "permutation", {"a": range(30), "b": range(30, 60)}, None, None,
                          None, None, "little")
    a = F._sample_states(roles, [30, 30], 500)
    assert a == F._sample_states(roles, [30, 30], 500) and len(set(a)) == 500
    top = 2**30 - 1
    for corner in (0, 2**60 - 1, top, top << 30, 1, 1 << 30, (top - 1) << 30 | top):
        assert corner in a


# --------------------------------------------------------------------------- how gates are read


def test_gates_are_read_by_matrix_and_class_not_by_name():
    # a user-defined gate called "cx" that is really a CZ: bitstring simulation must not take its name
    fake = QuantumCircuit(2, name="cx")
    fake.cz(0, 1)
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    qc.append(fake.to_gate(), [0, 1])
    a = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2])
    b = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], engine="statevector")
    assert a.details["method"] == "bitstring" and a.verdict == b.verdict == "fail"
    assert codes(a) == codes(b) == ["QA504"]
    # and one called "z" that is an X
    fake = QuantumCircuit(1, name="z")
    fake.x(0)
    qc = QuantumCircuit(2)
    qc.append(fake.to_gate(), [1])
    passes(assert_function(qc, "1", inputs=[0], outputs=[1]), "bitstring")


def test_user_defined_classical_gates_are_expanded():
    maj = QuantumCircuit(3, name="maj")
    L.maj(maj, 0, 1, 2)
    big = QuantumCircuit(5, name="five")
    big.append(maj.to_gate(), [0, 1, 2])
    big.mcx([0, 1, 2, 3], 4)
    qc = QuantumCircuit(5)
    qc.append(big.to_gate(), range(5))
    qc.append(big.to_gate().inverse(), range(5))
    r = passes(assert_function(qc, "x", inputs=range(5), kind="permutation"), "bitstring")
    assert r.metrics["operator_distance_upper_bound"] == 0


def test_unitary_gate_permutation_matrix_and_non_monomial_matrix():
    swap = np.eye(4)[[0, 2, 1, 3]]
    qc = QuantumCircuit(2)
    qc.append(UnitaryGate(swap), [0, 1])
    passes(assert_function(qc, [0, 2, 1, 3], inputs=[0, 1], kind="permutation"), "bitstring")
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(h), [0])
    qc.append(UnitaryGate(h), [0])
    r = passes(assert_function(qc, [0, 1], inputs=[0], kind="permutation"), "statevector")
    assert "bitstring_not_used" in r.details


@pytest.mark.parametrize("controls", [3, 4, 5, 7])
def test_wide_mcx_with_open_controls_matches_qiskit(controls):
    from qiskit.quantum_info import Operator

    for state in (0, 1, 2**controls - 1, 5 % 2**controls):
        qc = QuantumCircuit(controls + 1)
        qc.mcx(list(range(controls)), controls, ctrl_state=state)
        expected = [int(v) for v in np.argmax(np.abs(Operator(qc).data), axis=0)]
        passes(assert_function(qc, expected, inputs=range(controls + 1), kind="permutation"), "bitstring")
        passes(assert_function(qc, lambda x: x == state, inputs=range(controls), outputs=[controls]))


def test_mcx_with_ancillas_variant_is_not_taken_structurally():
    from qiskit.circuit.library import MCXVChain

    with pytest.warns(DeprecationWarning):
        gate = MCXVChain(4)  # 4 controls, 1 target, 2 ancillas
    qc = QuantumCircuit(gate.num_qubits)
    qc.append(gate, range(gate.num_qubits))
    r = assert_function(qc, "x == 15", inputs=range(4), outputs=[4])
    assert r.verdict == "pass"  # clean ancillas 5, 6: whatever the decomposition, the oracle holds


def test_final_measurements_are_ignored_and_dynamic_circuits_rejected():
    qc = QuantumCircuit(3, 3)
    qc.ccx(0, 1, 2)
    qc.measure(range(3), range(3))
    r = passes(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2]))
    assert "QA103" in codes(r) and r.details["measurements_stripped"] == 3
    qc = QuantumCircuit(3, 1)
    qc.measure(0, 0)
    qc.ccx(0, 1, 2)
    r = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2])
    assert r.verdict == "error" and codes(r) == ["QA901"]
    qc = QuantumCircuit(3)
    qc.reset(2)  # a reset is not unitary, even at the start: the oracle must work for every y
    qc.ccx(0, 1, 2)
    r = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2])
    assert r.verdict == "error" and codes(r) == ["QA901"]


def test_transpiled_circuit_with_layout():
    qc = QuantumCircuit(4)
    qc.ccx(0, 1, 3)
    qc.cx(2, 3)
    t = transpile(qc, basis_gates=["rz", "sx", "cx"], coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]],
                  optimization_level=1, seed_transpiler=7)
    assert t.layout is not None and t.num_qubits == 6
    r = passes(assert_function(t, "(x[0] & x[1]) ^ x[2]", inputs=[0, 1, 2], outputs=[3], atol=1e-7), "statevector")
    assert r.details["layout"]["applied"] is True and r.metrics["num_qubits"] == 4
    fails(assert_function(t, "(x[0] & x[1]) ^ x[2]", inputs=[2, 1, 0], outputs=[3], atol=1e-7), "QA501")
    r = assert_function(t, "x", inputs="q", outputs=[3])
    assert r.verdict == "error" and "transpiled" in r.summary


# --------------------------------------------------------------------------- registers and bit order


def test_register_forms():
    a, b, out = QuantumRegister(2, "a"), QuantumRegister(2, "b"), QuantumRegister(1, "out")
    qc = QuantumCircuit(a, b, out)
    qc.ccx(a[1], b[0], out[0])
    spec = lambda a, b: (a >> 1) & (b & 1)  # noqa: E731
    for inputs, outputs in (
        ({"a": [0, 1], "b": [2, 3]}, [4]),
        (["a", "b"], "out"),
        ([a, b], out),
        ({"a": a, "b": "b"}, out[0]),
        ({"a": [a[0], a[1]], "b": b}, [out[0]]),
    ):
        r = passes(assert_function(qc, spec, inputs=inputs, outputs=outputs))
        assert [x["name"] for x in r.details["registers"]["inputs"]] == ["a", "b"]
    passes(assert_function(qc, "(a >> 1) & (b & 1)", inputs=["a", "b"], outputs="out"))
    r = passes(assert_function(qc, "(x0 >> 1) & (x1 & 1)", inputs=[[0, 1], [2, 3]], outputs=[4]))
    assert [x["name"] for x in r.details["registers"]["inputs"]] == ["x0", "x1"]
    passes(assert_function(qc, {(2, 1): 1, (2, 3): 1, (3, 1): 1, (3, 3): 1, **{
        (i, j): 0 for i in range(4) for j in range(4) if not (i >= 2 and j % 2)}},
        inputs=["a", "b"], outputs="out"))
    passes(assert_function(qc, {f"{i},{j}": int(i >= 2 and j % 2 == 1) for i in range(4) for j in range(4)},
                           inputs=["a", "b"], outputs="out"))
    passes(assert_function(qc, [int((x & 3) >= 2 and (x >> 2) % 2 == 1) for x in range(16)],
                           inputs=["a", "b"], outputs="out"))


def test_bit_order_big():
    qc = QuantumCircuit(4)
    qc.cx(0, 3)  # y ^= qubit 0
    passes(assert_function(qc, "x & 1", inputs=[0, 1, 2], outputs=[3]))
    passes(assert_function(qc, "x >> 2", inputs=[0, 1, 2], outputs=[3], bit_order="big"))
    passes(assert_function(qc, "x >> 2", inputs=[2, 1, 0], outputs=[3]))
    r = fails(assert_function(qc, "x >> 2", inputs=[0, 1, 2], outputs=[3]), "QA501", "QA506")
    assert finding(r, "QA506").data == {"bit_order": {"x": "big"}}
    r = passes(assert_function(qc, "x >> 2", inputs=[0, 1, 2], outputs=[3], bit_order={"x": "big"}))
    reg = r.details["registers"]["inputs"][0]
    assert reg["bit_order"] == "big" and reg["least_significant_qubit"] == 2


def test_multi_bit_output_and_output_bit_order():
    qc = QuantumCircuit(4)
    qc.cx(0, 2)
    qc.cx(1, 3)  # copies x into y
    passes(assert_function(qc, "x", inputs=[0, 1], outputs=[2, 3]))
    r = fails(assert_function(qc, "x", inputs=[0, 1], outputs=[3, 2]), "QA501", "QA506")
    assert "output register" in finding(r, "QA506").message or "input register" in finding(r, "QA506").message
    passes(assert_function(qc, "(x & 1, x >> 1)", inputs=[0, 1], outputs={"lo": [2], "hi": [3]}))
    passes(assert_function(qc, lambda x: (x & 1, x >> 1), inputs=[0, 1], outputs=[[2], [3]]))


@pytest.mark.parametrize("kwargs,text", [
    (dict(inputs=None), "inputs= is required"),
    (dict(inputs=[0, 1]), "needs outputs="),
    (dict(inputs=[0, 1], outputs=[1]), "qubit 1 is listed"),
    (dict(inputs=[0, 1], outputs=[5]), "out of range"),
    (dict(inputs=[0, 0], outputs=[2]), "twice"),
    (dict(inputs=[], outputs=[2]), "is empty"),
    (dict(inputs=[0, 1], outputs=[2], ancillas=[2]), "qubit 2 is listed"),
    (dict(inputs=[0, 1], outputs=[2], kind="nope"), "unknown kind"),
    (dict(inputs=[0, 1], outputs=[2], kind="phase"), "no output register"),
    (dict(inputs=[0, 1], outputs=[2], bit_order="middle"), "bit_order"),
    (dict(inputs=[0, 1], outputs=[2], bit_order={"z": "big"}), "unknown register"),
    (dict(inputs="nope", outputs=[2]), "no quantum register named"),
    (dict(inputs=[0, 1.5], outputs=[2]), "qubit indices"),
    (dict(inputs=[0, [1]], outputs=[2]), "mixes"),
    (dict(inputs=[0, 1], outputs=[2], atol=0), "atol"),
    (dict(inputs=[0, 1], outputs=[2], atol=0.6), "atol"),
    (dict(inputs=[0, 1], outputs=[2], atol=float("nan")), "atol"),
    (dict(inputs=[0, 1], outputs=[2], method="magic"), "unknown method"),
    (dict(inputs=[0, 1], outputs=[2], max_basis_states=0), "max_basis_states"),
    (dict(inputs=[0, 1], outputs=[2], engine="nope"), "unknown engine"),
    (dict(inputs=[0, 1], outputs=[2], method="bitstring", engine="statevector"), "cannot be combined"),
    (dict(inputs=[0, 1], outputs=[2], certificate=5), "certificate"),
])
def test_invalid_arguments(kwargs, text):
    r = assert_function(toffoli(), "x == 3", **kwargs)
    assert r.verdict == "error" and codes(r) == ["QA904"], str(r)
    assert text in r.summary, r.summary
    assert r.details["engine"]["name"] is None
    r.to_json()


@pytest.mark.parametrize("spec,text", [
    ("x +", "not valid"),
    ("y == 3", "unknown name"),
    ("x / 2", "not an integer operation"),
    ("__import__('os')", "calls something other than"),
    ("__import__", "unknown name"),
    ("x.real", "unsupported syntax"),
    ("(lambda: 1)()", "calls something other than"),
    ("lambda: 1", "unsupported syntax"),
    ("x if (y := 1) else 0", "unsupported syntax"),
    ("f'{x}'", "unsupported syntax"),
    ("x.__class__", "unsupported syntax"),
    ("[x]", "unsupported syntax"),
    ("x ** 99999", "too large"),
    ("1 << 99999", "too large"),
    ("x // 0", "division by zero"),
    ("x + 1", "does not fit"),
    ("-1", "does not fit"),
    ("(x, x)", "2 value(s) for 1 register"),
    ("1.5", "not an integer"),
    ("'a'", "not an integer"),
    ("popcount()", "arguments"),
    ("popcount", "is a function"),
    (lambda x: 7, "does not fit"),
    (lambda x: 0.0, "expected an integer"),
    (lambda x: 1 // 0, "raised ZeroDivisionError"),
    (lambda x, y: 0, "raised TypeError"),
    ([0, 0, 1], "needs 2**2 = 4 entries"),
    ({0: 0, 1: 0, 2: 0}, "no entry for x=3"),
    ({0: 0, 1: 0, 2: 0, 3: 1, 4: 0}, "does not fit"),
    ({"00": 0, "0": 0, 1: 0, 2: 0, 3: 1}, "twice"),
    ({"00": 0, "01": 0, "10": 0, "11": "2"}, "does not fit"),
    ({"00": 0, "01": 0, "1 0": 0, "11": 1}, "cannot read"),
    ({"00": 0, "01": 0, "010": 0, "11": 1}, "cannot read"),
    ([None, None, None, None], "nothing to check"),
    (5, "must be a callable"),
])
def test_invalid_functions(spec, text):
    r = assert_function(toffoli(), spec, inputs=[0, 1], outputs=[2])
    assert r.verdict == "error" and codes(r) == ["QA904"], str(r)
    assert text in r.summary, r.summary


def test_text_values_binary_or_decimal():
    from qassert.core._funcspec import SpecError, _parse_text

    assert _parse_text("011", 3, "v") == 3 and _parse_text("3", 3, "v") == 3
    assert _parse_text("10", 2, "v") == 2  # two digits for a 2-bit register: binary
    assert _parse_text("10", 4, "v") == 10  # not 4 digits: decimal
    assert _parse_text("0b10", 4, "v") == 2 and _parse_text("0x1f", 8, "v") == 31
    assert _parse_text("1", 1, "v") == 1 and _parse_text("0", 1, "v") == 0
    for bad in ("010", "", "2a", "-1", "0b", "1.0"):
        with pytest.raises(SpecError):
            _parse_text(bad, 4, "v")


def test_expression_semantics():
    from qassert.core._funcspec import Expression

    e = Expression("(a + b) % 8 if a != b else None", ["a", "b"])
    assert e(3, 6) == 1 and e(2, 2) is None
    assert Expression("x[2] ^ x[0]", ["x"])(5) == 0
    assert Expression("parity(x) and not x & 8", ["x"])(7) is True
    assert Expression("min(a, b, 3) + max(a, b) + abs(a - b) + bit(a, 1)", ["a", "b"])(2, 5) == 2 + 5 + 3 + 1
    assert Expression("1 < x <= 3", ["x"])(3) is True and Expression("1 < x <= 3", ["x"])(4) is False
    assert Expression("(x >> 1, x & 1)", ["x"])(5) == (2, 1)
    assert Expression("~x & 7", ["x"])(5) == 2 and Expression("2 ** x", ["x"])(5) == 32


def test_dont_care_inputs():
    # modular increment mod 5 on 3 qubits: only defined for x < 5
    qc = QuantumCircuit(3)
    # x -> x + 1 for x < 4, 4 -> 0 ; on 5, 6, 7 anything: here the cycle (0 1 2 3 4) and (5 6 7) fixed
    perm = [1, 2, 3, 4, 0, 5, 6, 7]
    mat = np.zeros((8, 8))
    for x, y in enumerate(perm):
        mat[y, x] = 1
    qc.append(UnitaryGate(mat), [0, 1, 2])
    spec = lambda x: (x + 1) % 5 if x < 5 else None  # noqa: E731
    r = passes(assert_function(qc, spec, inputs=[0, 1, 2], kind="permutation"))
    assert r.metrics["num_basis_inputs"] == 5 and r.metrics["num_basis_inputs_checked"] == 5
    passes(assert_function(qc, "(x + 1) % 5 if x < 5 else None", inputs=[0, 1, 2], kind="permutation",
                           method="simulate"))
    passes(assert_function(qc, [1, 2, 3, 4, 0, None, None, None], inputs=[0, 1, 2], kind="permutation"))
    r = fails(assert_function(qc, [1, 2, 3, 4, 0, 6, None, None], inputs=[0, 1, 2], kind="permutation"), "QA501")
    assert finding(r, "QA501").data["counterexamples"][0]["input"] == {"x": 5}
    # an x-dependent phase on a don't-care input does not matter
    qc.append(UnitaryGate(np.diag([1, 1, 1, 1, 1, 1j, 1, 1])), [0, 1, 2])
    passes(assert_function(qc, spec, inputs=[0, 1, 2], kind="permutation"))
    fails(assert_function(qc, perm, inputs=[0, 1, 2], kind="permutation"), "QA504")


# --------------------------------------------------------------------------- engines


def test_forced_engine_and_cross_check():
    qc = toffoli()
    r = passes(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], engine="statevector"), "statevector")
    assert r.details["engine"]["name"] == "statevector" and r.details["engine"]["selection"]["mode"] == "forced"
    r = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], engine="stabilizer")
    assert r.verdict == "error" and codes(r) == ["QA906"]
    r = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], engine="cross-check")
    assert r.verdict == "inconclusive" and codes(r)[0] == "QA908"  # only one independent engine is built in
    assert r.details["engine"]["cross_check"]["status"] == "single_engine"


@pytest.mark.bundled_engines
def test_cross_check_with_bundled_engines():
    qc = toffoli()
    r = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], engine="cross-check")
    assert r.verdict == "pass" and r.details["engine"]["cross_check"]["agree"] is True
    r = assert_function(qc, "x == 2", inputs=[0, 1], outputs=[2], engine="cross-check")
    assert r.verdict == "fail" and r.details["engine"]["cross_check"]["agree"] is True


@pytest.mark.bundled_engines
def test_exact_engine_proves_pass_and_fail():
    good = QuantumCircuit(3)
    L.toffoli_clifford_t(good, 0, 1, 2)
    r = passes(assert_function(good, "x == 3", inputs=[0, 1], outputs=[2], engine="exact"), "exact", "proven")
    assert r.details["exact"]["decision"] == "exact_arithmetic" and r.details["exact"]["states"] == 8
    assert r.details["engine"]["name"] == "exact" and r.details["engine"]["guarantee"] == "proven"
    r = fails(assert_function(good, "x == 2", inputs=[0, 1], outputs=[2], engine="exact"), "QA501")
    assert r.confidence == "proven"
    bad = QuantumCircuit(3)
    L.margolus(bad, 0, 1, 2)
    r = fails(assert_function(bad, "x == 3", inputs=[0, 1], outputs=[2], engine="exact"), "QA504")
    assert r.confidence == "proven" and r.details["exact"]["decision"] == "exact_arithmetic"
    # phase oracle, with the global phase and without
    g = L.grover_phase(4, 9)
    passes(assert_function(g, "x == 9", inputs=range(4), kind="phase", engine="exact"), "exact", "proven")
    passes(assert_function(g, "x != 9", inputs=range(4), kind="phase", engine="exact"), "exact", "proven")
    r = fails(assert_function(g, "x != 9", inputs=range(4), kind="phase", engine="exact", up_to_global_phase=False),
              "QA508")
    assert r.confidence == "proven"
    r = fails(assert_function(g, "x == 8", inputs=range(4), kind="phase", engine="exact"), "QA501")
    assert r.confidence == "proven"
    # ancillas and garbage
    ladder = L.and_ladder(4)
    passes(assert_function(ladder, "x == 15", inputs="x", outputs="out", engine="exact"), "exact", "proven")
    dirty = L.and_ladder(4, uncompute=False)
    r = fails(assert_function(dirty, "x == 15", inputs="x", outputs="out", engine="exact"), "QA503")
    assert r.confidence == "proven"
    passes(assert_function(dirty, "x == 15", inputs="x", outputs="out", garbage="anc", engine="exact"),
           "exact", "proven")


@pytest.mark.bundled_engines
def test_exact_engine_declines_other_angles_and_small_errors_stay_floating_point():
    qc = toffoli()
    qc.rz(0.3, 0)
    r = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], engine="exact")
    assert r.verdict == "error" and codes(r) == ["QA906"]
    # exactly simulated, but neither exactly the oracle nor provably far: a huge atol leaves it to floats
    qc = toffoli()
    qc.rz(math.pi / 512, 0)
    r = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], engine="exact", atol=0.4)
    assert r.verdict == "pass" and r.confidence == "exact"
    assert r.details["exact"]["decision"] == "floating_point"
    r = fails(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], engine="exact"), "QA504")
    assert r.confidence == "proven"


@pytest.mark.bundled_engines
def test_bounded_engine_reports_its_error_bound():
    qc = L.grover_phase(4, 9)
    r = assert_function(qc, "x == 9", inputs=range(4), kind="phase", engine="mps")
    assert r.verdict == "pass" and r.confidence == "bounded"
    r = assert_function(qc, "x == 8", inputs=range(4), kind="phase", engine="mps")
    assert r.verdict == "fail" and r.confidence == "bounded"


@pytest.mark.bundled_engines
def test_auto_is_unchanged_by_bundled_engines():
    qc = L.grover_phase(4, 9)
    r = passes(assert_function(qc, "x == 9", inputs=range(4), kind="phase"), "statevector")
    assert r.details["engine"]["name"] == "statevector"


# --------------------------------------------------------------------------- certificates


@pytest.mark.bundled_engines
def test_certificate_for_xor_and_phase_oracles(tmp_path):
    good = QuantumCircuit(3)
    L.toffoli_clifford_t(good, 0, 1, 2)
    path = tmp_path / "f.qucert.json"
    r = passes(assert_function(good, "x == 3", inputs=[0, 1], outputs=[2], engine="exact", certificate=str(path)),
               "exact", "proven")
    info = r.details["certificate"]
    assert info["emitted"] is True and info["path"] == str(path) and path.is_file()
    assert info["truth_table"] == [0, 0, 0, 1] and "reference circuit" in info["claim"]
    cert = r.certificate
    assert cert["claim"]["type"] == "equivalence" and cert["claim"]["verdict"] == "pass"
    assert set(cert["circuits"]) == {"a", "b"}
    # the reference circuit in the certificate is the truth table: a single doubly-controlled X
    assert cert["circuits"]["b"]["gates"] == [{"g": "x", "q": [2], "c": [[0, 1], [1, 1]]}]
    jsonschema = pytest.importorskip("jsonschema")
    import json
    from pathlib import Path

    # by default the certificate carries the program text of both circuits (a 1.1 file)
    assert cert["qucert_version"] == "1.1" and info["source_text"] == ["a", "b"]
    schema = json.loads((Path(__file__).resolve().parents[1] / "schemas" / "qucert-v1.1.schema.json").read_text())
    jsonschema.Draft202012Validator(schema).validate(cert)
    assert json.loads(path.read_text()) == cert
    r = fails(assert_function(good, "x == 2", inputs=[0, 1], outputs=[2], engine="exact", certificate=True), "QA501")
    assert r.certificate["claim"]["verdict"] == "fail" and r.details["certificate"]["emitted"] is True
    g = L.grover_phase(3, 5)
    r = passes(assert_function(g, "x == 5", inputs=range(3), kind="phase", engine="exact", certificate=True),
               "exact", "proven")
    assert r.certificate is not None and r.details["certificate"]["truth_table"] == [0, 0, 0, 0, 0, 1, 0, 0]


@pytest.mark.bundled_engines
def test_reference_circuit_matches_the_truth_table():
    from qiskit.quantum_info import Operator

    from qassert.core._funcspec import resolve_roles

    rng = np.random.default_rng(3)
    for kind in ("xor", "phase"):
        for _ in range(5):
            n_in = int(rng.integers(1, 4))
            m = int(rng.integers(1, 3)) if kind == "xor" else 0
            qubits = [int(q) for q in rng.permutation(n_in + m)]
            ins, outs = qubits[:n_in], qubits[n_in:]
            values = rng.integers(0, 2 ** max(m, 1), 2**n_in)
            qc = QuantumCircuit(n_in + m)
            roles = resolve_roles(qc, n_in + m, kind, ins, outs or None, None, None, None, "little")
            table = F._Table(values.astype(np.uint64), np.ones(2**n_in, dtype=bool), max(m, 1))
            ref = F.reference_circuit(roles, table, n_in + m)
            r = assert_function(ref, [int(v) for v in values], inputs=ins, outputs=outs or None, kind=kind)
            assert r.verdict == "pass" and r.details["method"] in ("bitstring", "statevector")
            u = Operator(ref).data
            assert np.allclose(np.abs(u) ** 2, np.round(np.abs(u) ** 2))


@pytest.mark.bundled_engines
def test_certificate_unsupported_cases_say_why():
    ladder = L.and_ladder(3)
    r = passes(assert_function(ladder, "x == 7", inputs="x", outputs="out", engine="exact", certificate=True),
               "exact", "proven")
    assert r.certificate is None and r.details["certificate"]["emitted"] is False
    assert "must start in |0>" in r.details["certificate"]["reason"]
    inc = QuantumCircuit(2)
    inc.cx(0, 1)
    inc.x(0)
    r = passes(assert_function(inc, "(x + 1) % 4", inputs=[0, 1], kind="permutation", engine="exact",
                               certificate=True), "exact", "proven")
    assert "kind 'permutation'" in r.details["certificate"]["reason"]
    r = assert_function(toffoli(), "x == 3", inputs=[0, 1], outputs=[2], certificate=True)  # bitstring: exact
    assert r.verdict == "pass" and r.certificate is None
    assert "confidence 'exact'" in r.details["certificate"]["reason"]


# --------------------------------------------------------------------------- front ends


def test_public_api_and_codes():
    assert qassert.assert_function is assert_function
    assert "assert_function" in dir(qassert)
    for code in ("QA501", "QA502", "QA503", "QA504", "QA505", "QA506", "QA507", "QA508", "QA509"):
        assert code in CODES
    from qassert._deadline import run_check

    r = run_check("assert_function", toffoli(), "x == 3", inputs=[0, 1], outputs=[2])
    assert r.verdict == "pass" and r.tool == "assert_function"
    r = run_check("function", toffoli(), [0, 0, 0, 1], inputs=[0, 1], outputs=[2], timeout=30)
    assert r.verdict == "pass"


def test_result_is_deterministic_json():
    qc = L.cuccaro(3, bug="no_uncompute")
    a = assert_function(qc, "(a, (a + b) % 16)", inputs=L.cuccaro_registers(3), kind="permutation").to_json()
    b = assert_function(qc, "(a, (a + b) % 16)", inputs=L.cuccaro_registers(3), kind="permutation").to_json()
    assert a == b


def test_timeout_runs_in_a_worker_process():
    from qassert._deadline import run_check

    qc = L.cuccaro(8)  # 18 qubits: above the inline limit
    r = run_check("assert_function", qc, "(a, (a + b) % 512)", inputs=L.cuccaro_registers(8), kind="permutation",
                  timeout=120)
    assert r.verdict == "pass" and r.metrics["num_basis_inputs"] == 2**17
    assert "timeout_enforced" not in r.details
    # a lambda cannot be sent to the worker: the check runs in-process and says so
    r = run_check("assert_function", qc, lambda a, b: (a, (a + b) % 512), inputs=L.cuccaro_registers(8),
                  kind="permutation", timeout=120)
    assert r.verdict == "pass" and r.details["timeout_enforced"] is False


def test_pytest_helpers():
    from qassert.pytest_plugin import QAssertHelpers, assert_function_ok

    r = assert_function_ok(toffoli(), "x == 3", inputs=[0, 1], outputs=[2])
    assert r.verdict == "pass"
    qasm = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[3]; ccx q[0],q[1],q[2];'
    assert_function_ok(qasm, [0, 0, 0, 1], inputs=[0, 1], outputs=[2], engine="statevector")
    with pytest.raises(AssertionError) as exc:
        assert_function_ok(toffoli(), "x == 2", inputs=[0, 1], outputs=[2])
    assert "QA501" in str(exc.value) and "counterexamples" in str(exc.value)
    with pytest.raises(AssertionError):
        assert_function_ok("nonsense", "x", inputs=[0], outputs=[1])
    big = L.cuccaro(19)
    add = lambda a, b: (a, (a + b) % 2**20)  # noqa: E731
    with pytest.raises(AssertionError):
        assert_function_ok(big, add, inputs=L.cuccaro_registers(19), kind="permutation")
    r = assert_function_ok(big, add, inputs=L.cuccaro_registers(19), kind="permutation", allow_inconclusive=True)
    assert r.verdict == "inconclusive"
    assert QAssertHelpers.function(toffoli(), "x == 3", inputs=[0, 1], outputs=[2]).verdict == "pass"
    assert QAssertHelpers.assert_function_ok is assert_function_ok


# --------------------------------------------------------------------------- CLI and MCP

ADDER_QASM = """OPENQASM 2.0;
include "qelib1.inc";
qreg cin[1]; qreg a[2]; qreg b[2]; qreg cout[1];
cx a[0],b[0]; cx a[0],cin[0]; ccx cin[0],b[0],a[0];
cx a[1],b[1]; cx a[1],a[0]; ccx a[0],b[1],a[1];
cx a[1],cout[0];
ccx a[0],b[1],a[1]; cx a[1],a[0]; cx a[0],b[1];
ccx cin[0],b[0],a[0]; cx a[0],cin[0]; cx cin[0],b[0];
"""
TOFFOLI_QASM = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[3]; ccx q[0],q[1],q[2];'


def run_cli(capsys, *argv):
    import json

    from qassert.cli import main

    code = main(list(argv) + ["--format", "json"])
    return code, json.loads(capsys.readouterr().out)


def test_cli_function(capsys, tmp_path):
    path = tmp_path / "adder.qasm"
    path.write_text(ADDER_QASM)
    code, d = run_cli(capsys, "function", str(path), "--expr", "(a, (a + b) % 8)", "--kind", "permutation",
                      "--inputs", "a=1-2", "--inputs", "b=3-5")
    assert code == 0 and d["verdict"] == "pass" and d["tool"] == "assert_function"
    assert d["details"]["method"] == "bitstring" and d["metrics"]["num_basis_inputs"] == 32
    # registers of the circuit by name, sum mod 4 into b, the carry as don't-care by leaving cout out
    code, d = run_cli(capsys, "function", str(path), "--expr", "(a, (a + b) % 4)", "--kind", "permutation",
                      "--inputs", "a", "--inputs", "b", "--garbage", "5")
    assert code == 0, d["summary"]
    code, d = run_cli(capsys, "function", str(path), "--expr", "(a, (a + b + 1) % 8)", "--kind", "permutation",
                      "--inputs", "a=1-2", "--inputs", "b=3-5")
    assert code == 1 and d["verdict"] == "fail"
    assert [f["code"] for f in d["findings"]] == ["QA501", "QA507"]
    assert d["findings"][1]["data"]["additive_offset"] == {"b": -1}
    code, d = run_cli(capsys, "function", str(path), "--expr", "(a, (a + b) % 8)", "--kind", "permutation",
                      "--inputs", "a=2-1", "--inputs", "b=3-5")
    assert code == 1 and "QA506" in [f["code"] for f in d["findings"]]
    code, d = run_cli(capsys, "function", str(path), "--expr", "(a, (a + b) % 8)", "--kind", "permutation",
                      "--inputs", "a=2-1", "--inputs", "b=3-5", "--bit-order", "a=big")
    assert code == 0


def test_cli_function_truth_table_and_options(capsys, tmp_path):
    code, d = run_cli(capsys, "function", TOFFOLI_QASM, "--truth-table", "[0,0,0,1]", "--inputs", "0,1",
                      "--outputs", "2")
    assert code == 0 and d["metrics"]["num_basis_inputs_checked"] == 8
    table = tmp_path / "tt.json"
    table.write_text('{"00": 0, "01": 0, "10": 0, "11": 1}')
    code, d = run_cli(capsys, "function", TOFFOLI_QASM, "--truth-table", str(table), "--inputs", "0-1",
                      "--outputs", "2", "--engine", "statevector", "--exact-phase", "--atol", "1e-9")
    assert code == 0 and d["details"]["method"] == "statevector" and d["details"]["up_to_global_phase"] is False
    table.write_text('{"00": 0, "01": 0, "10": 1, "11": null}')
    code, d = run_cli(capsys, "function", TOFFOLI_QASM, "--truth-table", str(table), "--inputs", "0-1",
                      "--outputs", "2")
    assert code == 1 and d["findings"][0]["data"]["counterexamples"][0]["input"] == {"x": 2}
    code, d = run_cli(capsys, "function", TOFFOLI_QASM, "--expr", "x == 3", "--inputs", "0-1", "--outputs", "2",
                      "--max-basis-states", "4")
    assert code == 2 and d["verdict"] == "inconclusive" and d["findings"][0]["code"] == "QA509"
    code, d = run_cli(capsys, "function", 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; cz q[0],q[1];',
                      "--expr", "x == 3", "--inputs", "0-1", "--kind", "phase", "--method", "bitstring")
    assert code == 0
    code, d = run_cli(capsys, "function", 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0];',
                      "--expr", "x == 3", "--inputs", "0-1", "--kind", "phase", "--method", "bitstring")
    assert code == 3 and "method='bitstring'" in d["summary"]


@pytest.mark.parametrize("argv,text", [
    (["--inputs", "0-1", "--outputs", "2"], "exactly one of --truth-table and --expr"),
    (["--expr", "x", "--truth-table", "[0]", "--inputs", "0-1", "--outputs", "2"], "exactly one"),
    (["--expr", "x == 3", "--inputs", "0-", "--outputs", "2"], "cannot read"),
    (["--expr", "x == 3", "--inputs", "a=0", "--inputs", "1", "--outputs", "2"], "name every register"),
    (["--expr", "x == 3", "--inputs", "a=0", "--inputs", "a=1", "--outputs", "2"], "distinct"),
    (["--truth-table", "{oops", "--inputs", "0-1", "--outputs", "2"], "not valid JSON"),
    (["--truth-table", "3", "--inputs", "0-1", "--outputs", "2"], "JSON object or array"),
    (["--truth-table", "missing.json", "--inputs", "0-1", "--outputs", "2"], "cannot read truth table file"),
    (["--expr", "x == 3", "--inputs", "0-1", "--outputs", "2", "--bit-order", "sideways"], "bit_order"),
    (["--expr", "x == 3", "--outputs", "2"], "--inputs"),
])
def test_cli_function_errors(capsys, argv, text):
    code, d = run_cli(capsys, "function", TOFFOLI_QASM, *argv)
    assert code == 3 and d["verdict"] == "error" and text in d["summary"], d["summary"]


def test_cli_text_output_shows_counterexamples(capsys):
    from qassert.cli import main

    code = main(["function", TOFFOLI_QASM, "--expr", "x == 2", "--inputs", "0-1", "--outputs", "2",
                 "--format", "text"])
    out = capsys.readouterr().out
    assert code == 1 and "[FAIL] assert_function" in out and "QA501 counterexamples" in out


def test_qubit_and_register_parsing():
    from qassert import _function_io as fio
    from qassert.io import QAssertInputError

    assert fio.parse_qubits("0-3") == [0, 1, 2, 3] and fio.parse_qubits("3-0") == [3, 2, 1, 0]
    assert fio.parse_qubits("0, 2,5-6") == [0, 2, 5, 6] and fio.parse_qubits("7") == [7]
    assert fio.registers(["0-2"], "i") == [0, 1, 2]
    assert fio.registers(["a=0-1", "b=2"], "i") == {"a": [0, 1], "b": [2]}
    assert fio.registers(["0-1", "2"], "i") == [[0, 1], [2]]
    assert fio.registers(["areg"], "i") == "areg" and fio.registers(None, "i") is None
    assert fio.flat(["0", "4-5"], "a") == [0, 4, 5]
    assert fio.bit_order("big") == "big" and fio.bit_order("a=big, b=little") == {"a": "big", "b": "little"}
    for bad in ("a-b", "1-", "", "0;1"):
        with pytest.raises(QAssertInputError):
            fio.parse_qubits(bad)


@pytest.mark.bundled_engines
def test_cli_certificate(capsys, tmp_path):
    from qassert.cli import EXIT_NO_CERTIFICATE, main

    out = tmp_path / "c.json"
    code, d = run_cli(capsys, "function", TOFFOLI_QASM, "--expr", "x == 3", "--inputs", "0-1", "--outputs", "2",
                      "--certificate", str(out))
    assert code == 0 and d["confidence"] == "proven" and out.is_file()
    assert d["details"]["certificate"]["path"] == str(out) and "certificate" not in d
    # an oracle with an ancilla is proven, but has no certificate: exit code 4
    ladder = ('OPENQASM 2.0; include "qelib1.inc"; qreg q[5]; ccx q[0],q[1],q[3]; ccx q[2],q[3],q[4]; '
              "ccx q[0],q[1],q[3];")
    missing = tmp_path / "none.json"
    code = main(["function", ladder, "--expr", "x == 7", "--inputs", "0-2", "--outputs", "4", "--certificate",
                 str(missing), "--format", "json"])
    captured = capsys.readouterr()
    assert code == EXIT_NO_CERTIFICATE and not missing.exists() and "no certificate written" in captured.err


def test_mcp_tool():
    pytest.importorskip("mcp")
    import json

    from qassert import mcp_server as ms

    d = ms.assert_function(TOFFOLI_QASM, inputs=[0, 1], outputs=[2], expression="x == 3")
    assert d["verdict"] == "pass" and d["tool"] == "assert_function" and d["details"]["method"] == "bitstring"
    d = ms.assert_function(TOFFOLI_QASM, inputs=[0, 1], outputs=[2], truth_table={"00": 0, "01": 0, "10": 0, "11": 1})
    assert d["verdict"] == "pass"
    d = ms.assert_function(TOFFOLI_QASM, inputs=[0, 1], outputs=[2], truth_table=[0, 1, 1, 1])
    assert d["verdict"] == "fail" and d["findings"][0]["code"] == "QA501"
    json.dumps(d)
    d = ms.assert_function(ADDER_QASM, inputs={"a": [1, 2], "b": [3, 4, 5]}, kind="permutation",
                           expression="(a, (a + b) % 8)")
    assert d["verdict"] == "pass"
    d = ms.assert_function(ADDER_QASM, inputs=[[1, 2], [3, 4, 5]], kind="permutation",
                           expression="(x0, (x0 + x1) % 8)", bit_order={"x0": "big"}, engine="statevector")
    assert d["verdict"] == "fail" and "QA506" in [f["code"] for f in d["findings"]]
    for bad in (dict(), dict(expression="x", truth_table=[0, 0, 0, 1])):
        d = ms.assert_function(TOFFOLI_QASM, inputs=[0, 1], outputs=[2], **bad)
        assert d["verdict"] == "error" and "exactly one" in d["summary"]
    d = ms.assert_function("nonsense", inputs=[0], outputs=[1], expression="x")
    assert d["verdict"] == "error"
    d = ms.assert_function(TOFFOLI_QASM, inputs=[0, 1], outputs=[2], expression="x == 3", kind="sideways")
    assert d["verdict"] == "error" and d["findings"][0]["code"] == "QA904"
    assert "assert_function" in ms.TOOLS and "QA504" in ms._DESCRIPTIONS["assert_function"]
    assert ms.qassert_info()["finding_codes"]["QA501"] == "Function mismatch"


def test_mcp_tool_schema():
    pytest.importorskip("mcp")
    import anyio

    from qassert import mcp_server as ms

    tools = {t.name: t for t in anyio.run(ms.build_server().list_tools)}
    schema = tools["assert_function"].input_schema
    assert schema["required"] == ["circuit", "inputs"]
    assert {"kind", "outputs", "truth_table", "expression", "ancillas", "borrowed", "garbage", "bit_order", "atol",
            "up_to_global_phase", "method", "max_basis_states", "engine", "timeout", "certificate"} <= set(
        schema["properties"])


# --------------------------------------------------------------------------- review regressions


def test_phase_oracle_with_garbage_is_rejected():
    # with garbage no phases are compared, so a "phase" check would pass anything diagonal
    qc = QuantumCircuit(3)
    r = assert_function(qc, "x == 3", inputs=[0, 1], kind="phase", garbage=[2])
    assert r.verdict == "error" and codes(r) == ["QA904"] and "garbage" in r.summary


def test_listed_but_untouched_garbage_still_means_no_phases():
    qc = QuantumCircuit(4)
    qc.rccx(0, 1, 2)
    r = passes(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], garbage=[3]))
    assert r.details["phases_compared"] is False
    fails(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], ancillas=[3]), "QA504")


def test_non_finite_circuits_are_errors_not_verdicts():
    qc = QuantumCircuit(3, global_phase=float("nan"))
    qc.ccx(0, 1, 2)
    for kw in ({}, {"up_to_global_phase": False}, {"method": "simulate"}):
        r = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], **kw)
        assert r.verdict == "error" and codes(r) == ["QA904"] and "NaN" in r.summary


def test_deep_or_long_expressions_are_rejected_cleanly():
    r = assert_function(toffoli(), "+".join(["x"] * 3000) + " == 3", inputs=[0, 1], outputs=[2])
    assert r.verdict == "error" and codes(r) == ["QA904"]
    r = assert_function(toffoli(), "(" * 3000 + "x" + ")" * 3000, inputs=[0, 1], outputs=[2])
    assert r.verdict == "error" and codes(r) == ["QA904"]
    r = assert_function(toffoli(), "x == 3" + " " * 30000, inputs=[0, 1], outputs=[2])
    assert r.verdict == "error" and "too long" in r.summary


def test_unlisted_work_qubits_are_named_in_the_summary():
    r = passes(assert_function(L.and_ladder(5), "x == 31", inputs=[0, 1, 2, 3, 4], outputs=[8]))
    assert "Qubit(s) [5, 6, 7] have no role" in r.summary
    r = passes(assert_function(L.and_ladder(5), "x == 31", inputs=[0, 1, 2, 3, 4], outputs=[8], ancillas=[5, 6, 7]))
    assert "no role" not in r.summary


def test_forgotten_input_qubit_is_an_ancilla_fixed_to_zero():
    # the user lists two of three controls: the third is an ancilla in |0>, so the gate never fires
    qc = QuantumCircuit(4)
    qc.mcx([0, 1, 2], 3)
    r = fails(assert_function(qc, "x == 3", inputs=[0, 1], outputs=[3]), "QA501")
    r = passes(assert_function(qc, "0", inputs=[0, 1], outputs=[3]))
    assert r.details["registers"]["implicit_ancillas"] == [2] and "no role" in r.summary


def test_same_gate_class_on_different_widths_is_not_confused():
    # MCPhaseGate with one and with two controls: same class, same angle, different matrices
    from qiskit.circuit.library import MCPhaseGate

    qc = QuantumCircuit(3)
    qc.append(MCPhaseGate(math.pi, 1), [0, 1])
    qc.append(MCPhaseGate(math.pi, 2), [0, 1, 2])
    table = [0, 0, 0, 1, 0, 0, 0, 0]  # 011: one flip; 111: two flips
    for kw in ({}, {"engine": "statevector"}):
        passes(assert_function(qc, table, inputs=[0, 1, 2], kind="phase", **kw))
    qc = QuantumCircuit(3)
    qc.append(MCPhaseGate(math.pi, 2), [0, 1, 2])
    qc.append(MCPhaseGate(math.pi, 1), [0, 1])
    passes(assert_function(qc, table, inputs=[0, 1, 2], kind="phase"), "bitstring")


@pytest.mark.bundled_engines
def test_certificate_disagreement_is_an_error(monkeypatch):
    # if the reference circuit did not match the truth table, two exact decisions would disagree
    def wrong_reference(roles, table, num_qubits):
        qc = QuantumCircuit(num_qubits)
        qc.cx(0, 2)
        return qc

    monkeypatch.setattr(F, "reference_circuit", wrong_reference)
    r = assert_function(toffoli(), "x == 3", inputs=[0, 1], outputs=[2], engine="exact", certificate=True)
    assert r.verdict == "error" and codes(r) == ["QA907"] and r.certificate is None
    assert r.details["certificate"]["emitted"] is False
