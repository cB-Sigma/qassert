"""assert_state: expectations below are derived by hand, not from qassert output."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector

from qassert.core.states import assert_state

S2 = 1 / math.sqrt(2)


def codes(result):
    return [f.code for f in result.findings]


def finding(result, code):
    return next(f for f in result.findings if f.code == code)


def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


def w3():
    """sqrt(1/3)(|001> + |010> + |100>), derived gate by gate in the comments."""
    qc = QuantumCircuit(3)
    qc.ry(2 * math.acos(1 / math.sqrt(3)), 0)  # sqrt(1/3)|0> + sqrt(2/3)|1> on q0
    qc.ch(0, 1)  # q0=1 branch: q1 -> |+>
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.x(0)
    return qc


def qft(n, swaps=True):
    """Textbook QFT in Qiskit's little-endian convention."""
    qc = QuantumCircuit(n)
    for j in reversed(range(n)):
        qc.h(j)
        for k in reversed(range(j)):
            qc.cp(math.pi / 2 ** (j - k), k, j)
    if swaps:
        for i in range(n // 2):
            qc.swap(i, n - 1 - i)
    return qc


def grover3(iterations):
    """Grover search for |101> (q2=1, q1=0, q0=1) on 3 qubits."""
    qc = QuantumCircuit(3)
    qc.h([0, 1, 2])
    for _ in range(iterations):
        qc.x(1)
        qc.ccz(0, 1, 2)
        qc.x(1)
        qc.h([0, 1, 2])
        qc.x([0, 1, 2])
        qc.ccz(0, 1, 2)
        qc.x([0, 1, 2])
        qc.h([0, 1, 2])
    return qc


# ----------------------------------------------------------------- correct circuits


@pytest.mark.parametrize(
    "target",
    ["bell", "phi+", [S2, 0, 0, S2], np.array([S2, 0, 0, S2]), Statevector([S2, 0, 0, S2]), bell()],
    ids=["named", "alias", "list", "array", "Statevector", "circuit"],
)
def test_bell_passes_for_every_target_form(target):
    result = assert_state(bell(), target)
    assert result.verdict == "pass", str(result)
    assert result.confidence == "exact"
    assert result.metrics["fidelity"] == pytest.approx(1.0, abs=1e-12)
    assert result.metrics["trace_distance"] == pytest.approx(0.0, abs=1e-7)
    assert result.metrics["num_qubits"] == 2
    assert result.findings == []
    assert result.details["compared"] == "statevector"
    assert "rightmost" in result.details["bit_order"]


@pytest.mark.parametrize("n", [3, 5])
def test_ghz(n):
    vec = np.zeros(2**n)
    vec[0] = vec[-1] = S2
    assert assert_state(ghz(n), vec).verdict == "pass"
    assert assert_state(ghz(n), "ghz").verdict == "pass"
    assert assert_state(ghz(n), {"0" * n: 0.5, "1" * n: 0.5}).verdict == "pass"


def test_w3():
    vec = np.zeros(8)
    vec[0b001] = vec[0b010] = vec[0b100] = 1 / math.sqrt(3)
    assert assert_state(w3(), vec).verdict == "pass"
    assert assert_state(w3(), "w").verdict == "pass"
    third = 1 / 3
    assert assert_state(w3(), {"001": third, "010": third, "100": third}).verdict == "pass"
    assert assert_state(ghz(3), "w").verdict == "fail"


def test_qft_of_basis_state_matches_dft_definition():
    # QFT|5> = (1/sqrt 8) sum_k exp(2 pi i 5 k / 8) |k>
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.x(2)  # |101> = |5>
    qc.compose(qft(3), inplace=True)
    target = np.exp(2j * np.pi * 5 * np.arange(8) / 8) / math.sqrt(8)
    result = assert_state(qc, target)
    assert result.verdict == "pass", str(result)
    # without the final swaps the output is bit-reversed
    qc2 = QuantumCircuit(3)
    qc2.x(0)
    qc2.x(2)
    qc2.compose(qft(3, swaps=False), inplace=True)
    result = assert_state(qc2, target)
    assert result.verdict == "fail"
    assert finding(result, "QA102").data["kind"] == "reversed"


def test_grover_2_qubits_finds_marked_item_with_certainty():
    qc = QuantumCircuit(2)
    qc.h([0, 1])
    qc.cz(0, 1)  # oracle for |11>
    qc.h([0, 1])
    qc.x([0, 1])
    qc.cz(0, 1)
    qc.x([0, 1])
    qc.h([0, 1])
    assert assert_state(qc, {"11": 1.0}).verdict == "pass"
    assert assert_state(qc, {"00": 1.0}).verdict == "fail"


def test_grover_3_qubits_probabilities():
    # sin(theta) = 1/sqrt(8); success after r rounds is sin^2((2r+1) theta):
    # r=1 -> 25/32, r=2 -> 121/128, the rest is spread evenly over the other 7 states.
    others = [format(i, "03b") for i in range(8) if i != 0b101]
    one = {"101": 25 / 32, **{b: 1 / 32 for b in others}}
    two = {"101": 121 / 128, **{b: 1 / 128 for b in others}}
    r1 = assert_state(grover3(1), one)
    assert r1.verdict == "pass", str(r1)
    assert r1.details["compared"] == "probabilities"
    assert assert_state(grover3(2), two).verdict == "pass"
    wrong = assert_state(grover3(2), one)
    assert wrong.verdict == "fail"
    # total variation distance = 121/128 - 25/32 = 21/128
    assert wrong.metrics["trace_distance"] == pytest.approx(21 / 128, abs=1e-9)
    # one round does not find the item with certainty
    assert assert_state(grover3(1), {"101": 1.0}).verdict == "fail"


def test_matches_qiskit_statevector_on_random_circuits():
    for seed in range(12):
        n = 1 + seed % 5
        qc = random_circuit(n, 6, seed=seed)
        qc.global_phase = 0.37 * seed
        result = assert_state(qc, Statevector(qc), up_to_global_phase=False)
        assert result.verdict == "pass", (seed, str(result))


# ----------------------------------------------------------------- common mistakes


def test_reversed_endianness_target_is_diagnosed():
    qc = QuantumCircuit(3)
    qc.x(0)  # Qiskit: |001>, statevector index 1
    big_endian = np.zeros(8)
    big_endian[0b100] = 1  # what a big-endian reader would write
    result = assert_state(qc, big_endian)
    assert result.verdict == "fail"
    assert codes(result)[:2] == ["QA101", "QA102"]
    f = finding(result, "QA102")
    assert f.data["kind"] == "reversed"
    assert f.data["permutation"] == [2, 1, 0]
    assert "little-endian" in f.hint
    assert result.metrics["fidelity"] == pytest.approx(0.0, abs=1e-12)
    top = finding(result, "QA101").data["top_differences"]
    assert {row["basis"] for row in top} == {"001", "100"}
    # the correct little-endian target passes
    good = np.zeros(8)
    good[0b001] = 1
    assert assert_state(qc, good).verdict == "pass"
    assert assert_state(qc, {"001": 1.0}).verdict == "pass"
    rev = assert_state(qc, {"100": 1.0})
    assert rev.verdict == "fail" and "QA102" in codes(rev)


def test_non_reversal_permutation_is_named():
    qc = QuantumCircuit(3)
    qc.x(0)
    qc.h(1)
    # target wants |1> on qubit 1 and |+> on qubit 2 (qubit 0 stays |0>)
    tgt = QuantumCircuit(3)
    tgt.x(1)
    tgt.h(2)
    result = assert_state(qc, tgt)
    assert result.verdict == "fail"
    f = finding(result, "QA102")
    assert f.data["kind"] == "permutation"
    assert f.data["permutation"] == [1, 2, 0]
    assert f.data["circuit_qubit_to_target_qubit"] == {0: 1, 1: 2, 2: 0}


def test_missing_h_at_start_is_diagnosed():
    qc = QuantumCircuit(2)
    qc.cx(0, 1)  # forgot the H
    result = assert_state(qc, "bell")
    assert result.verdict == "fail"
    assert result.metrics["fidelity"] == pytest.approx(0.5)
    assert codes(result) == ["QA101", "QA106"]
    f = finding(result, "QA106")
    assert (f.data["gate"], f.data["qubit"], f.data["position"]) == ("h", 0, "start")


def test_missing_h_at_end_is_diagnosed():
    qc = QuantumCircuit(2)
    qc.x(1)  # forgot H on qubit 0
    target = [0, 0, S2, S2]  # |1>_q1 (x) |+>_q0 -> indices 0b10 and 0b11
    result = assert_state(qc, target)
    assert result.verdict == "fail"
    f = finding(result, "QA106")
    assert (f.data["gate"], f.data["qubit"], f.data["position"]) == ("h", 0, "end")
    qc.h(0)
    assert assert_state(qc, target).verdict == "pass"


def test_wrong_cx_direction():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(1, 0)  # control and target swapped: state stays |0>|+> = (|00> + |01>)/sqrt2
    result = assert_state(qc, "bell")
    assert result.verdict == "fail"
    assert result.metrics["fidelity"] == pytest.approx(0.25)  # |<bell|psi>|^2 = (1/2)^2
    assert codes(result) == ["QA101"]
    assert assert_state(qc, [S2, S2, 0, 0]).verdict == "pass"


def test_wrong_phase_sign_phi_minus_vs_phi_plus():
    qc = bell()
    qc.z(0)  # Phi- = (|00> - |11>)/sqrt2
    result = assert_state(qc, "bell")
    assert result.verdict == "fail"
    assert result.metrics["fidelity"] == pytest.approx(0.0, abs=1e-12)
    assert codes(result)[:2] == ["QA101", "QA105"]
    rows = finding(result, "QA105").data["phases_radians"]
    assert rows[0]["basis"] == "11"
    assert rows[0]["expected_phase"] == pytest.approx(0.0)
    assert abs(rows[0]["actual_phase"]) == pytest.approx(math.pi)
    assert finding(result, "QA106").data["gate"] == "z"
    # probabilities alone cannot see the sign
    assert assert_state(qc, {"00": 0.5, "11": 0.5}).verdict == "pass"
    assert assert_state(qc, "phi-").verdict == "pass"
    assert assert_state(qc, [S2, 0, 0, -S2]).verdict == "pass"


def test_global_phase_only():
    qc = bell()
    qc.global_phase = math.pi / 2
    assert assert_state(qc, "bell").verdict == "pass"
    strict = assert_state(qc, "bell", up_to_global_phase=False)
    assert strict.verdict == "fail"
    assert codes(strict) == ["QA101", "QA104"]
    assert finding(strict, "QA104").data["global_phase_radians"] == pytest.approx(math.pi / 2)
    assert assert_state(qc, [1j * S2, 0, 0, 1j * S2], up_to_global_phase=False).verdict == "pass"
    # a phase produced by gates: Z X Z X = -1
    gates = bell()
    for _ in range(2):
        gates.z(0)
        gates.x(0)
    assert assert_state(gates, "bell").verdict == "pass"
    strict = assert_state(gates, "bell", up_to_global_phase=False)
    assert strict.verdict == "fail" and "QA104" in codes(strict)
    assert abs(finding(strict, "QA104").data["global_phase_radians"]) == pytest.approx(math.pi)


def test_small_rotation_error_is_not_hidden_by_fidelity():
    qc = bell()
    qc.rz(1e-3, 0)  # fidelity 1 - 2.5e-7, but the state is wrong at atol=1e-6
    result = assert_state(qc, "bell")
    assert result.verdict == "fail"
    assert result.metrics["trace_distance"] == pytest.approx(5e-4, rel=1e-3)
    assert "atol" in finding(result, "QA101").hint
    assert assert_state(qc, "bell", atol=1e-2).verdict == "pass"


def test_probability_dict_targets():
    result = assert_state(bell(), {"00": 0.5, "11": 0.5})
    assert result.verdict == "pass"
    assert result.details["compared"] == "probabilities"
    wrong = assert_state(bell(), {"01": 0.5, "10": 0.5})
    assert wrong.verdict == "fail"
    assert wrong.metrics["trace_distance"] == pytest.approx(1.0)
    assert wrong.metrics["fidelity"] == pytest.approx(0.0)
    assert codes(wrong)[0] == "QA101"
    assert finding(wrong, "QA106").data["gate"] == "x"
    skew = assert_state(bell(), {"00": 0.6, "11": 0.4})
    assert skew.verdict == "fail"
    assert skew.metrics["trace_distance"] == pytest.approx(0.1)
    top = finding(skew, "QA101").data["top_differences"]
    assert [r["basis"] for r in top] == ["00", "11"]
    assert [r["expected"] for r in top] == pytest.approx([0.6, 0.4])
    assert [r["actual"] for r in top] == pytest.approx([0.5, 0.5])


def test_subset_of_qubits():
    # GHZ(3) restricted to two qubits is a classical mixture, not a Bell state
    probs = assert_state(ghz(3), {"00": 0.5, "11": 0.5}, qubits=[0, 1])
    assert probs.verdict == "pass"
    mixed = assert_state(ghz(3), "bell", qubits=[0, 1])
    assert mixed.verdict == "fail"
    assert mixed.details["compared"] == "reduced_density_matrix"
    assert mixed.metrics["fidelity"] == pytest.approx(0.5)
    assert mixed.metrics["trace_distance"] == pytest.approx(0.5)
    assert "QA105" in codes(mixed)  # same probabilities, missing coherence

    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 2)
    qc.x(1)
    assert assert_state(qc, "bell", qubits=[0, 2]).verdict == "pass"
    assert assert_state(qc, "bell", qubits=[2, 0]).verdict == "pass"
    assert assert_state(qc, "one", qubits=[1]).verdict == "pass"
    assert assert_state(qc, "zero", qubits=[1]).verdict == "fail"
    assert assert_state(qc, "bell", qubits=[0, 1]).verdict == "fail"


def test_subset_order_follows_the_qubits_argument():
    qc = QuantumCircuit(3)
    qc.x(2)
    qc.h(0)
    # qubits=[2, 0]: compared qubit 0 is circuit qubit 2 (|1>), compared qubit 1 is circuit qubit 0 (|+>)
    target = [0, S2, 0, S2]  # bit0 = 1 always; bit1 in superposition
    assert assert_state(qc, target, qubits=[2, 0]).verdict == "pass"
    swapped = assert_state(qc, target, qubits=[0, 2])
    assert swapped.verdict == "fail"
    assert finding(swapped, "QA102").data["kind"] == "reversed"
    # all qubits in a different order is still a pure-state comparison
    full = np.zeros(8)
    full[0b001] = full[0b101] = S2  # order [2, 1, 0]: bit0 = q2 = 1, bit1 = q1 = 0, bit2 = q0 = +
    r = assert_state(qc, full, qubits=[2, 1, 0])
    assert r.verdict == "pass" and r.details["compared"] == "statevector"


def test_final_measurements_are_stripped():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.barrier()
    qc.measure([0, 1], [0, 1])
    result = assert_state(qc, "bell")
    assert result.verdict == "pass"
    assert codes(result) == ["QA103"]
    assert finding(result, "QA103").severity == "info"
    assert result.details["measurements_stripped"] == 2
    m = bell()
    m.measure_all()
    assert codes(assert_state(m, "bell")) == ["QA103"]
    # measuring one qubit early is still "final" for that qubit
    early = QuantumCircuit(2, 1)
    early.h(0)
    early.cx(0, 1)
    early.measure(0, 0)
    early.z(1)
    assert assert_state(early, "phi-").verdict == "pass"


def test_mid_circuit_measurement_is_simulated_over_both_outcomes():
    # h, measure, h: outcome 0 leaves |+>, outcome 1 leaves |->; neither is |0> (fidelity 1/2 each)
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.h(0)
    result = assert_state(qc, "zero")
    assert result.verdict == "fail"
    assert codes(result) == ["QA101", "QA109"]
    assert result.metrics["fidelity"] == pytest.approx(0.5)
    assert result.metrics["num_outcomes"] == 2 and result.metrics["num_outcomes_failing"] == 2
    assert result.details["dynamic"] is True
    # the averaged state is maximally mixed
    assert assert_state(qc, {"0": 0.5, "1": 0.5}, qubits=[0]).verdict == "pass"
    # a dict target without qubits= is the distribution of the classical bit
    assert assert_state(qc, {"0": 0.5, "1": 0.5}).details["compared"] == "classical_distribution"


def test_classical_control_and_reset_are_simulated():
    # measure q0 of |+>, copy the result onto q1: (|00> or |11>), each with probability 1/2, never Bell
    qc = QuantumCircuit(2, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    result = assert_state(qc, "bell")
    assert result.verdict == "fail" and result.metrics["fidelity"] == pytest.approx(0.5)
    assert assert_state(qc, {"00": 0.5, "11": 0.5}, qubits=[0, 1]).verdict == "pass"

    reset = QuantumCircuit(1)
    reset.h(0)
    reset.reset(0)
    assert assert_state(reset, "zero").verdict == "pass"
    assert assert_state(reset, "plus").verdict == "fail"


def test_state_preparation_on_fresh_qubits_is_allowed():
    qc = QuantumCircuit(2)
    qc.reset(0)
    qc.initialize([S2, 0, 0, S2], [0, 1])
    assert assert_state(qc, "bell").verdict == "pass"


@pytest.mark.parametrize(
    "circuit, target, kwargs, fragment",
    [
        (bell(), [1, 0, 0], {}, "amplitudes"),
        (bell(), [1, 0, 0, 0, 0, 0, 0, 1], {}, "amplitudes"),
        (bell(), [1, 0, 0, 1], {}, "not normalised"),
        (bell(), [0, 0, 0, 0], {}, "not normalised"),
        (bell(), [[1, 0], [0, 0]], {}, "one-dimensional"),
        (bell(), "cat", {}, "unknown named state"),
        (ghz(3), "bell", {}, "2-qubit"),
        (bell(), {"0": 1.0}, {}, "bitstring"),
        (bell(), {"0a": 1.0}, {}, "bitstring"),
        (bell(), {"00": 0.7, "11": 0.7}, {}, "sum to"),
        (bell(), {"00": -0.5, "11": 1.5}, {}, ">= 0"),
        (bell(), {}, {}, "empty"),
        (bell(), ghz(3), {}, "target circuit"),
        (bell(), None, {}, "statevector"),
        (bell(), "bell", {"qubits": [0, 5]}, "qubits"),
        (bell(), "bell", {"qubits": [0, 0]}, "qubits"),
        (bell(), "bell", {"atol": 0}, "atol"),
        ("OPENQASM 2.0;", "bell", {}, "QuantumCircuit"),
        (bell(), [S2, 0, 0, S2], {"qubits": [0]}, "amplitudes"),
    ],
)
def test_invalid_input(circuit, target, kwargs, fragment):
    result = assert_state(circuit, target, **kwargs)
    assert result.verdict == "error", str(result)
    assert result.confidence == "none"
    assert codes(result) == ["QA904"]
    assert fragment in result.findings[0].message


def test_invalid_input_hints():
    hint = assert_state(bell(), [1, 0, 0, 1]).findings[0].hint
    assert "norm" in hint
    hint = assert_state(bell(), {"00": S2, "11": S2}).findings[0].hint
    assert "amplitudes" in hint
    theta = Parameter("theta")
    qc = QuantumCircuit(1)
    qc.rx(theta, 0)
    result = assert_state(qc, "zero")
    assert codes(result) == ["QA904"] and "theta" in result.findings[0].message


def test_rounded_target_is_renormalised():
    result = assert_state(bell(), [0.7071, 0, 0, 0.7071])
    assert result.verdict == "pass"
    assert result.details["target_renormalised_from"] == pytest.approx(0.7071 * math.sqrt(2))


# ----------------------------------------------------------------- large circuits


def test_large_clifford_ghz_uses_stabilizer_path():
    n = 30
    result = assert_state(ghz(n), "ghz")
    assert result.verdict == "pass", str(result)
    assert result.confidence == "exact"
    assert result.details["method"] == "stabilizer"
    assert result.metrics["num_qubits"] == n
    assert assert_state(ghz(n), ghz(n)).verdict == "pass"
    assert assert_state(ghz(n), {"0" * n: 0.5, "1" * n: 0.5}).verdict == "pass"
    assert assert_state(ghz(n), {"00": 0.5, "11": 0.5}, qubits=[0, 29]).verdict == "pass"
    assert assert_state(ghz(n), "plus", qubits=[3]).verdict == "fail"


def test_large_clifford_mismatches_fail():
    n = 30
    broken = ghz(n)
    broken.data.pop()  # last CX missing: qubit 29 stays |0>
    result = assert_state(broken, "ghz")
    assert result.verdict == "fail" and codes(result) == ["QA101"]
    minus = ghz(n)
    minus.z(7)  # (|0..0> - |1..1>)/sqrt2: same probabilities, different state
    assert assert_state(minus, "ghz").verdict == "fail"
    assert assert_state(minus, {"0" * n: 0.5, "1" * n: 0.5}).verdict == "pass"
    wrong = assert_state(ghz(n), {"0" * n: 1.0})
    assert wrong.verdict == "fail"
    assert wrong.metrics["trace_distance"] == pytest.approx(0.5)
    assert assert_state(ghz(n), "zero", qubits=[0]).verdict == "fail"
    assert assert_state(ghz(n), "ghz", qubits=list(range(29))).verdict == "fail"


def test_large_non_clifford_is_inconclusive():
    qc = ghz(30)
    qc.t(0)
    result = assert_state(qc, "ghz")
    assert result.verdict == "inconclusive"
    assert result.confidence == "none"
    assert codes(result) == ["QA902"]
    # Clifford circuit but a target that is not a stabilizer state
    assert codes(assert_state(ghz(30), "w")) == ["QA902"]
    assert assert_state(ghz(30), "ghz", up_to_global_phase=False).verdict == "inconclusive"


def test_width_just_above_statevector_limit_switches_method():
    assert assert_state(ghz(25), "ghz").details["method"] == "stabilizer"
    assert assert_state(ghz(12), "ghz").details["method"] == "statevector"


# ----------------------------------------------------------------- output


def test_json_is_deterministic_and_serialisable():
    def run():
        qc = QuantumCircuit(3)
        qc.x(0)
        qc.h(1)
        qc.t(1)
        tgt = QuantumCircuit(3)
        tgt.x(1)
        tgt.h(2)
        return assert_state(qc, tgt).to_json()

    first, second = run(), run()
    assert first == second
    data = json.loads(first)
    assert data["tool"] == "assert_state" and data["verdict"] == "fail"
    row = data["findings"][0]["data"]["top_differences"][0]
    assert isinstance(row["expected"], list) and len(row["expected"]) == 2  # complex -> [re, im]
