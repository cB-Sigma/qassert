"""Regression tests for the gaps closed after the second review of the core.

Every expectation is derived by hand in the comments or re-computed with plain
Qiskit / numpy, never taken from qassert's own output.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import CouplingMap

from qassert import assert_state, equiv, trace
from qassert.core import _sim
from qassert.core import equiv as equiv_module

BASIS = ["cx", "rz", "sx", "x"]
WIDE = 30  # above the statevector limit: stabilizer path


def codes(result):
    return [f.code for f in result.findings]


def finding(result, code):
    return next(f for f in result.findings if f.code == code)


def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(1, n):
        qc.cx(0, i)
    return qc


def asymmetric3():
    """A 3-qubit state with no qubit symmetry, so any layout mistake changes it."""
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(1, 2)
    qc.t(2)
    qc.cx(0, 2)
    qc.ry(0.4, 1)
    return qc


# ============================================================================ 1. assert_state and layouts


def routed_through_ancillas():
    original = asymmetric3()
    routed = transpile(
        original,
        coupling_map=CouplingMap.from_line(5),
        initial_layout=[0, 4, 2],
        basis_gates=BASIS,
        optimization_level=1,
        seed_transpiler=11,
    )
    return original, routed


def test_assert_state_applies_initial_and_final_layout():
    original, routed = routed_through_ancillas()
    layout = routed.layout
    # the case is not trivial: qubits are placed away from 0,1,2, routing moved them, ancillas are used
    assert layout.initial_index_layout(filter_ancillas=True) == [0, 4, 2]
    assert layout.final_index_layout(filter_ancillas=True) != [0, 4, 2]
    touched = {routed.find_bit(q).index for inst in routed.data for q in inst.qubits}
    assert touched - {0, 4, 2}
    result = assert_state(routed, Statevector(original))
    assert result.verdict == "pass", str(result)
    assert result.metrics["num_qubits"] == 3 and result.metrics["num_qubits_physical"] == 5
    info = result.details["layout"]
    assert info["applied"] is True and info["logical_qubits"] == 3 and info["ancillas"] == 2
    assert info["initial_physical_qubit_of_logical"] == [0, 4, 2]
    assert info["final_physical_qubit_of_logical"] == layout.final_index_layout(filter_ancillas=True)
    # a target circuit and a subset of logical qubits work too
    assert assert_state(routed, original).verdict == "pass"
    sub = assert_state(routed, {"0": 0.5, "1": 0.5}, qubits=[0])  # qubit 0 of a GHZ-like state is maximally mixed
    assert sub.verdict == "pass"
    # the wrong state still fails
    wrong = original.copy()
    wrong.x(1)
    assert assert_state(routed, Statevector(wrong)).verdict == "fail"


def test_assert_state_layout_qubit_indices_are_logical():
    # X on logical qubit 0, which the layout places on physical qubit 2 of 3.
    qc = QuantumCircuit(3)
    qc.x(0)
    placed = transpile(qc, coupling_map=CouplingMap.from_line(3), initial_layout=[2, 1, 0], optimization_level=0)
    assert [placed.find_bit(q).index for q in placed.data[0].qubits] == [2]
    # logical view: |001> (qubit 0 set). Physical view: |100> (physical qubit 2 set).
    assert assert_state(placed, {"001": 1.0}).verdict == "pass"
    assert assert_state(placed, {"100": 1.0}).verdict == "fail"
    assert assert_state(placed, {"100": 1.0}, apply_layout=False).verdict == "pass"
    assert assert_state(placed, {"001": 1.0}, apply_layout=False).verdict == "fail"
    assert assert_state(placed, {"1": 1.0}, qubits=[0]).verdict == "pass"
    assert assert_state(placed, {"1": 1.0}, qubits=[2]).verdict == "fail"
    assert assert_state(placed, {"1": 1.0}, qubits=[2], apply_layout=False).verdict == "pass"


def test_assert_state_on_a_circuit_transpiled_for_a_large_device():
    # 27 physical qubits is above the statevector limit, and the circuit has a T gate (not Clifford):
    # without dropping the 24 idle ancillas this could only be "inconclusive".
    original = asymmetric3()
    backend = GenericBackendV2(27, seed=1)
    routed = transpile(original, backend=backend, optimization_level=2, seed_transpiler=1)
    assert routed.num_qubits == 27
    result = assert_state(routed, Statevector(original))
    assert result.verdict == "pass", str(result)
    assert result.details["method"] == "statevector"
    assert result.metrics["num_qubits"] == 3 and result.metrics["num_qubits_physical"] == 27
    # qubits= refers to the 3 logical qubits; a physical index is rejected with an explanation
    bad = assert_state(routed, "zero", qubits=[20])
    assert bad.verdict == "error" and codes(bad) == ["QA904"]
    assert "apply_layout=False" in bad.findings[0].hint


def test_assert_state_fails_when_an_ancilla_is_not_returned_to_zero():
    original, routed = routed_through_ancillas()
    final = routed.layout.final_index_layout(filter_ancillas=True)
    ancilla = next(p for p in range(5) if p not in final)  # a physical qubit that ends up holding an ancilla
    dirty = routed.copy()
    dirty.x(ancilla)  # the ancilla now ends in |1> with certainty
    result = assert_state(dirty, Statevector(original))
    assert result.verdict == "fail"
    assert codes(result) == ["QA108"]
    assert result.metrics["ancilla_leakage"] == pytest.approx(1.0)
    assert max(row["p1"] for row in result.findings[0].data["ancillas_used_by_gates"]) == pytest.approx(1.0)
    # physically, the logical qubits still hold the right state: only the ancilla check objects
    logical_only = assert_state(dirty, Statevector(original), apply_layout=False, qubits=final)
    assert logical_only.verdict == "pass"


def test_assert_state_layout_on_the_stabilizer_path():
    n = 26
    original = ghz(n)
    routed = transpile(
        original,
        coupling_map=CouplingMap.from_line(n + 2),
        basis_gates=["cx", "h", "swap", "x", "z", "s", "sdg"],
        optimization_level=1,
        seed_transpiler=3,
    )
    assert routed.num_qubits == n + 2
    result = assert_state(routed, "ghz")
    assert result.verdict == "pass", str(result)
    assert result.details["method"] == "stabilizer"
    assert result.metrics["num_qubits"] == n
    # an X on a physical qubit that holds an ancilla at the end leaves that ancilla in |1>
    final = routed.layout.final_index_layout(filter_ancillas=True)
    dirty = routed.copy()
    dirty.x(next(p for p in range(n + 2) if p not in final))
    bad = assert_state(dirty, "ghz")
    assert bad.verdict == "fail" and codes(bad) == ["QA108"]


def test_relative_phase_hint_mentions_measurements_when_they_were_stripped():
    qc = QuantumCircuit(2, 2)
    qc.h(0)
    qc.cx(0, 1)
    qc.measure([0, 1], [0, 1])
    result = assert_state(qc, [1 / math.sqrt(2), 0, 0, -1 / math.sqrt(2)])  # Phi- instead of Phi+
    assert result.verdict == "fail"
    assert "removed" in finding(result, "QA105").hint and "probabilities" in finding(result, "QA105").hint
    # the probabilities are indeed the same
    assert assert_state(qc, {"00": 0.5, "11": 0.5}).verdict == "pass"


# ============================================================================ 2. equiv and measurements


def measured(circuit, pairs):
    qc = QuantumCircuit(circuit.num_qubits, max(c for _, c in pairs) + 1)
    qc.compose(circuit, inplace=True)
    for q, c in pairs:
        qc.measure(q, c)
    return qc


def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def test_equal_measurement_maps_pass_and_are_reported():
    a = measured(bell(), [(0, 0), (1, 1)])
    result = equiv(a, a.copy())
    assert result.verdict == "pass"
    assert result.details["measurement_map"]["a"] == {0: 0, 1: 1}
    assert result.details["measurement_map"]["b"] == {0: 0, 1: 1}
    assert result.details["compare"] == "measured"
    assert codes(result) == ["QA103"]


def test_different_measurement_maps_fail_with_qa205():
    a = measured(bell(), [(0, 0), (1, 1)])
    b = measured(bell(), [(0, 1), (1, 0)])  # same gates, classical bits swapped
    result = equiv(a, b)
    assert result.verdict == "fail" and result.confidence == "exact"
    assert codes(result) == ["QA205", "QA103"]
    f = finding(result, "QA205")
    assert f.data["differences"] == [
        {"clbit": 0, "qubit_a": 0, "qubit_b": 1},
        {"clbit": 1, "qubit_a": 1, "qubit_b": 0},
    ]
    assert "classical bit 0 holds qubit 0 in a but qubit 1 in b" in f.message
    # Renaming b's qubits gives h(1); cx(1,0), which is not the same measured program as h(0); cx(0,1):
    # e.g. input |01> gives outcomes {00, 11} in a but {01, 10} in the renamed b.
    assert f.data["equivalent_after_renaming_qubits"] is False
    # the mismatch is a fail in every compare mode and method
    assert equiv(a, b, compare="unitary").verdict == "fail"
    assert equiv(a, b, method="qcec").verdict == "fail"
    assert "QA205" in codes(equiv(a, b, method="qcec"))


def test_measurement_map_difference_explained_by_renamed_qubits():
    # a: X on qubit 0, measured into bit 0.  b: X on qubit 1, measured into bit 0. Both always give bit 0 = 1.
    gate_a = QuantumCircuit(2)
    gate_a.x(0)
    gate_b = QuantumCircuit(2)
    gate_b.x(1)
    a = measured(gate_a, [(0, 0), (1, 1)])
    b = measured(gate_b, [(1, 0), (0, 1)])
    result = equiv(a, b)
    assert result.verdict == "fail"
    f = finding(result, "QA205")
    assert f.data["equivalent_after_renaming_qubits"] is True
    assert f.data["renaming_b_to_a"] == {0: 1, 1: 0}
    assert "Renaming b's qubits" in f.hint
    assert result.findings[0].code == "QA205"


def test_only_one_circuit_measured_compares_unitaries_with_an_info_finding():
    a = measured(bell(), [(0, 0), (1, 1)])
    result = equiv(a, bell())
    assert result.verdict == "pass"
    assert result.details["compare"] == "unitary"
    assert codes(result) == ["QA103"]
    assert "Only circuit a has final measurements" in result.findings[0].message
    # so a phase before the (one-sided) measurement still counts
    b = bell()
    b.z(1)
    assert equiv(a, b).verdict == "fail"


def test_diagonal_gate_before_measurement_measured_vs_unitary():
    plain = QuantumCircuit(1)
    plain.h(0)
    with_s = QuantumCircuit(1)
    with_s.h(0)
    with_s.s(0)  # diagonal, directly in front of the measurement: unobservable
    a, b = measured(plain, [(0, 0)]), measured(with_s, [(0, 0)])
    auto = equiv(a, b)
    assert auto.verdict == "pass" and auto.details["compare"] == "measured"
    assert codes(auto) == ["QA206", "QA103"]
    assert finding(auto, "QA206").severity == "info"
    strict = equiv(a, b, compare="unitary")
    assert strict.verdict == "fail"
    assert codes(strict) == ["QA201", "QA203", "QA206", "QA103"]
    assert finding(strict, "QA203").data["all_matches"][0] == {"gate": "s", "qubit": 0, "position": "end"}
    # without measurements "auto" compares unitaries; "measured" can be asked for explicitly
    assert equiv(plain, with_s).verdict == "fail"
    assert "QA206" in codes(equiv(plain, with_s))
    assert equiv(plain, with_s, compare="measured").verdict == "pass"
    # a global phase can never matter for a measured comparison
    assert equiv(a, b, up_to_global_phase=False).verdict == "pass"


def test_phase_before_a_hadamard_is_not_measured_equivalent():
    # a = H, b = H.S (S first). On |0> and |1> both give a uniform outcome, but on |+> = (|0>+|1>)/sqrt(2):
    #   a: H|+> = |0>                         -> outcome 0 with probability 1
    #   b: H S|+> = H(|0>+i|1>)/sqrt(2)       -> outcomes 0 and 1 with probability 1/2 each
    # so the distributions differ by 1/2 in total variation, and only a superposition input shows it.
    plain = QuantumCircuit(1)
    plain.h(0)
    s_first = QuantumCircuit(1)
    s_first.s(0)
    s_first.h(0)
    result = equiv(measured(plain, [(0, 0)]), measured(s_first, [(0, 0)]))
    assert result.verdict == "fail" and result.details["compare"] == "measured"
    cex = finding(result, "QA201").data["counterexample"]
    assert cex["input_kind"] == "superposition"
    assert cex["input"] == "(|0> + |1>)/sqrt(2)"
    assert cex["output_distribution_distance"] == pytest.approx(0.5)
    assert finding(result, "QA203").data["all_matches"][0] == {"gate": "s", "qubit": 0, "position": "start"}


def transpiled_with_measurements(level):
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.cx(0, 1)
    qc.cx(0, 2)
    qc.rz(0.3, 2)
    qc.cz(0, 1)
    qc.t(0)
    qc.measure([0, 1, 2], [2, 0, 1])
    routed = transpile(
        qc,
        coupling_map=CouplingMap.from_line(5),
        basis_gates=BASIS,
        optimization_level=level,
        seed_transpiler=3,
        initial_layout=[4, 0, 2],
    )
    return qc, routed


@pytest.mark.parametrize("method", ["operator", "qcec"])
def test_transpiler_removing_diagonal_gates_before_measurement(method):
    qc, routed = transpiled_with_measurements(3)
    # the level-3 transpiler drops rz/cz/t in front of the measurements, so the unitaries differ ...
    stripped = routed.copy()
    for index in reversed([i for i, inst in enumerate(stripped.data) if inst.operation.name == "measure"]):
        del stripped.data[index]
    reference = Operator(np.eye(4)).tensor(Operator(qc.remove_final_measurements(inplace=False)))
    assert not Operator.from_circuit(stripped).equiv(reference)
    result = equiv(qc, routed, method=method)
    assert result.verdict == "pass", str(result)
    assert result.details["compare"] == "measured"
    assert "QA206" in codes(result)
    # measure(q0->c2, q1->c0, q2->c1): bit 0 holds qubit 1, bit 1 holds qubit 2, bit 2 holds qubit 0,
    # and the routed circuit's measurements follow the logical qubits through the layout
    assert result.details["measurement_map"]["a"] == {0: 1, 1: 2, 2: 0}
    assert result.details["measurement_map"]["b"] == {0: 1, 1: 2, 2: 0}
    # ... which a unitary comparison reports, together with the reason
    unitary = equiv(qc, routed, method=method, compare="unitary")
    assert unitary.verdict == "fail"
    assert "QA206" in codes(unitary)
    # the level-1 transpiler keeps the gates: equivalent as unitaries too
    qc1, routed1 = transpiled_with_measurements(1)
    assert equiv(qc1, routed1, method=method, compare="unitary").verdict == "pass"


def test_measurement_remapped_after_transpiling_is_caught():
    qc, routed = transpiled_with_measurements(3)
    broken = routed.copy()
    first, second = [i for i, inst in enumerate(broken.data) if inst.operation.name == "measure"][:2]
    c1, c2 = broken.data[first].clbits, broken.data[second].clbits
    broken.data[first] = broken.data[first].replace(clbits=c2)
    broken.data[second] = broken.data[second].replace(clbits=c1)
    result = equiv(qc, broken)
    assert result.verdict == "fail"
    assert result.findings[0].code == "QA205"
    assert len(finding(result, "QA205").data["differences"]) == 2
    assert "QA201" not in codes(result)  # the gates themselves are fine (as measured circuits)


def test_measured_comparison_above_the_operator_limit():
    n = 13
    a = QuantumCircuit(n, n)
    a.h(range(n))
    for i in range(n - 1):
        a.cx(i, i + 1)
    a.rx(0.4, 3)
    b = a.copy()
    for i in range(n):
        b.rz(0.1 * i + 0.05, i)  # diagonal gates in front of the measurements
    b.cz(0, 5)
    different = a.copy()
    different.z(2)
    different.h(2)  # not diagonal: changes the outcome distribution
    for qc in (a, b, different):
        qc.measure(range(n), range(n))
    same = equiv(a, b)
    assert same.details["method"] == "qcec" and same.details["compare"] == "measured"
    assert same.verdict == "pass" and same.confidence == "formal"
    assert codes(same) == ["QA206", "QA103"]
    assert equiv(a, b, compare="unitary").verdict == "fail"
    bad = equiv(a, different)
    assert bad.verdict == "fail"
    cex = finding(bad, "QA201").data["counterexample"]
    assert cex["separates_outputs"] is True
    # verify the reported input independently
    assert cex["input_kind"] == "basis"
    start = Statevector.from_label(cex["input"])
    pa = start.evolve(a.remove_final_measurements(inplace=False)).probabilities()
    pb = start.evolve(different.remove_final_measurements(inplace=False)).probabilities()
    assert 0.5 * np.abs(pa - pb).sum() == pytest.approx(cex["output_distribution_distance"], abs=1e-9)
    assert cex["output_distribution_distance"] > 0.1


# ============================================================================ 3. one tolerance


def test_operator_distance_matches_hand_computed_values():
    # U_a = identity, U_b = diag(1, 1, 1, e^{i eps}): eigenphases {0, 0, 0, eps}, smallest arc = eps,
    # so min_theta ||U_b - e^{i theta}|| = 2 sin(eps/4); without phase freedom |e^{i eps} - 1| = 2 sin(eps/2).
    eps = 1.0
    ua = np.eye(4, dtype=complex)
    ub = np.diag([1, 1, 1, np.exp(1j * eps)])
    d_phase, d_strict = 2 * math.sin(eps / 4), 2 * math.sin(eps / 2)
    assert not equiv_module._distance(ua, ub, d_phase - 1e-6, "phase").within
    assert equiv_module._distance(ua, ub, d_phase + 1e-6, "phase").within
    assert not equiv_module._distance(ua, ub, d_strict - 1e-6, "strict").within
    assert equiv_module._distance(ua, ub, d_strict + 1e-6, "strict").within
    assert equiv_module._distance(ua, ub, 1e-12, "measured").within  # a diagonal difference
    # rx(t) has eigenphases -t/2 and +t/2: arc t, distance 2 sin(t/4) on any number of qubits
    t = 1e-3
    c, s = math.cos(t / 2), math.sin(t / 2)
    rx = np.array([[c, -1j * s], [-1j * s, c]])
    for extra in (0, 3):
        big_a = np.eye(2 ** (1 + extra), dtype=complex)
        big_b = np.kron(np.eye(2**extra), rx)
        target = 2 * math.sin(t / 4)
        assert not equiv_module._distance(big_a, big_b, target * (1 - 1e-6), "phase").within
        assert equiv_module._distance(big_a, big_b, target * (1 + 1e-6), "phase").within
        assert not equiv_module._distance(big_a, big_b, target * (1 - 1e-6), "measured").within


def spread(n):
    """A circuit whose unitary has all entries of size 2**(-n/2): entrywise differences shrink with n."""
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for i in range(n - 1):
        qc.cx(i, i + 1)
    qc.t(3)
    qc.rx(0.3, 5)
    return qc


@pytest.mark.parametrize("atol", [1e-8, 1e-6, 1e-4])
@pytest.mark.parametrize("eps", [1e-7, 1e-5])
def test_same_small_error_same_verdict_on_both_sides_of_the_method_boundary(eps, atol):
    # An extra rz(eps) is at operator distance 2 sin(eps/4) = eps/2 from the original, whatever the width.
    expected = "pass" if 2 * math.sin(eps / 4) <= atol else "fail"
    verdicts = {}
    for n in (9, 13):
        a = spread(n)
        b = a.copy()
        b.rz(eps, 4)
        result = equiv(a, b, atol=atol)
        assert result.details["method"] == ("operator" if n == 9 else "qcec")
        verdicts[n] = result.verdict
        if n == 9:
            # the exact distance eps/2 lies between the reported bounds
            assert result.metrics["operator_distance_lower_bound"] <= eps / 2 * (1 + 1e-6)
            assert result.metrics["operator_distance_upper_bound"] >= eps / 2 * (1 - 1e-6)
            if expected == "fail":
                assert result.metrics["operator_distance_lower_bound"] == pytest.approx(eps / 2, rel=1e-3)
        elif expected == "fail":
            assert result.metrics["operator_distance_lower_bound"] == pytest.approx(eps / 2, rel=0.05)
    assert verdicts == {9: expected, 13: expected}


@pytest.mark.parametrize("n", [9, 13])
def test_small_rotation_is_caught_at_any_width(n):
    # rx(1e-6): distance 5e-7, far above the default atol of 1e-8, but far below anything a fidelity shows
    a = spread(n)
    b = a.copy()
    b.rx(1e-6, 4)
    result = equiv(a, b)
    assert result.verdict == "fail" and result.confidence == "exact"
    cex = finding(result, "QA201").data["counterexample"]
    assert cex["separates_outputs"] is False  # fidelity differs from 1 by ~1e-13 only: stated truthfully
    assert equiv(a, b, atol=1e-5).verdict == "pass"


def test_unitary_entries_alone_do_not_decide():
    # The largest matrix-entry difference of an rz(1e-7) error on 9 qubits is 5e-8 / sqrt(512) = 2.2e-9,
    # below atol = 1e-8, yet the circuits are not equivalent within atol: some input state is moved by 5e-8.
    a = spread(9)
    b = a.copy()
    b.rz(1e-7, 4)
    result = equiv(a, b)
    assert result.metrics["max_entry_difference"] < 1e-8 < result.metrics["operator_distance_lower_bound"]
    assert result.verdict == "fail"


def wide_identity_pair():
    a = QuantumCircuit(13)
    a.h(range(13))
    return a, a.copy()


def test_qcec_difference_comparable_to_atol_is_inconclusive(monkeypatch):
    calls = []

    def fake(a, b, timeout, **options):
        calls.append(options["trace_threshold"])
        return ("not_equivalent" if len(calls) == 1 else "equivalent"), None

    monkeypatch.setattr(equiv_module, "_run_qcec", fake)
    a, b = wide_identity_pair()
    result = equiv(a, b, atol=1e-7)
    assert calls == [1e-7, 4e-7]  # QCEC's tolerance follows atol; the second run is the looser re-check
    assert result.verdict == "inconclusive" and codes(result) == ["QA903"]
    assert "comparable to atol" in result.summary


def test_qcec_difference_without_a_simulated_witness_stays_a_formal_fail(monkeypatch):
    monkeypatch.setattr(equiv_module, "_run_qcec", lambda a, b, timeout, **options: ("not_equivalent", None))
    a, b = wide_identity_pair()
    result = equiv(a, b)
    assert result.verdict == "fail" and result.confidence == "formal"
    cex = finding(result, "QA201").data["counterexample"]
    assert cex["separates_outputs"] is False  # the circuits are identical: no input can separate them
    assert "Counterexample:" not in finding(result, "QA201").message


def test_simulated_witness_overrides_an_undecided_or_wrong_qcec(monkeypatch):
    a, _ = wide_identity_pair()
    b = a.copy()
    b.rz(1e-3, 0)  # distance 5e-4: too small for the "checkers disagree" alarm, far above atol
    for raw in ("equivalent", "timeout", "no_information", "probably_equivalent"):
        monkeypatch.setattr(equiv_module, "_run_qcec", lambda x, y, timeout, raw=raw, **options: (raw, "msg"))
        result = equiv(a, b)
        assert result.verdict == "fail" and result.confidence == "exact", raw
        assert result.details["decided_by"] == "simulation"
        assert result.metrics["operator_distance_lower_bound"] == pytest.approx(5e-4, rel=1e-3)


# ============================================================================ 4. counterexamples above 10 qubits


def test_counterexample_for_a_difference_hidden_on_one_classical_input():
    # a applies a 13-control Toffoli, b forgets control 0. They differ on exactly the inputs that reach the
    # big gate with qubit 0 = 0 and qubits 1..12 = 1. The gates before it are x(3); cx(3,4), so that means
    # input qubit 3 = 0 (the X sets it) and qubit 4 = 0 (the CX then sets it); the target qubit 13 is free.
    n = 14
    a = QuantumCircuit(n)
    a.x(3)
    a.cx(3, 4)
    a.mcx(list(range(n - 1)), n - 1)
    b = QuantumCircuit(n)
    b.x(3)
    b.cx(3, 4)
    b.mcx(list(range(1, n - 1)), n - 1)
    result = equiv(a, b)
    assert result.verdict == "fail"
    cex = finding(result, "QA201").data["counterexample"]
    assert cex["input_kind"] == "basis" and cex["separates_outputs"] is True
    bits = cex["input"][::-1]  # bits[q] = value of qubit q
    assert bits[0] == "0" and bits[3] == "0" and bits[4] == "0"
    assert all(bits[q] == "1" for q in (1, 2, 5, 6, 7, 8, 9, 10, 11, 12))
    assert cex["output_fidelity"] == pytest.approx(0.0, abs=1e-12)
    # independent check: only b flips the target qubit
    start = Statevector.from_label(cex["input"])
    out_a, out_b = start.evolve(a), start.evolve(b)
    assert abs(np.vdot(out_a.data, out_b.data)) == pytest.approx(0.0, abs=1e-12)
    flipped = "1" if bits[13] == "0" else "0"
    assert cex["output_a"][0]["basis"] == bits[13] + "1" * 12 + "0"
    assert cex["output_b"][0]["basis"] == flipped + "1" * 12 + "0"


def test_counterexample_above_sixteen_qubits_is_real():
    n = 18
    a = spread(n)
    b = a.copy()
    b.cz(2, 9)
    result = equiv(a, b)
    assert result.verdict == "fail"
    cex = finding(result, "QA201").data["counterexample"]
    assert cex["separates_outputs"] is True and cex["input_kind"] == "basis"
    start = Statevector.from_label(cex["input"])
    fidelity = abs(np.vdot(start.evolve(a).data, start.evolve(b).data)) ** 2
    assert fidelity == pytest.approx(cex["output_fidelity"], abs=1e-9)
    assert fidelity < 0.9


def test_phase_only_difference_gets_a_superposition_counterexample():
    # Classical circuit plus rz(0.4) on qubit 5 at the start: every basis input gives the same output up to
    # a phase, e^{-0.2i} if qubit 5 is 0 and e^{+0.2i} if it is 1. The superposition of one input of each
    # kind comes out with overlap (e^{-0.2i} + e^{0.2i})/2 = cos(0.2), fidelity cos(0.2)**2.
    n = 13
    a = QuantumCircuit(n)
    for i in range(n - 1):
        a.cx(i, i + 1)
    a.x(range(n))
    b = QuantumCircuit(n)
    b.rz(0.4, 5)
    b.compose(a, inplace=True)
    result = equiv(a, b)
    assert result.verdict == "fail"
    cex = finding(result, "QA201").data["counterexample"]
    assert cex["input_kind"] == "superposition" and cex["separates_outputs"] is True
    assert cex["output_fidelity"] == pytest.approx(math.cos(0.2) ** 2, abs=1e-9)
    x1, x2 = (int(label, 2) for label in cex["input_basis_states"])
    assert ((x1 >> 5) & 1) != ((x2 >> 5) & 1)
    assert abs(cex["phase_difference_radians"]) == pytest.approx(0.4, abs=1e-9)


def test_probe_results_are_deterministic():
    a = spread(13)
    b = a.copy()
    b.cz(2, 9)
    first = equiv(a, b).to_json()
    assert first == equiv(a, b).to_json()
    data = json.loads(first)
    assert data["verdict"] == "fail" and data["details"]["probes"]["inputs_simulated"] > 10


# ============================================================================ 5. stabilizer-path diagnoses


def test_stabilizer_single_pauli_error_is_named():
    qc = ghz(WIDE)
    qc.x(7)
    result = assert_state(qc, "ghz")
    assert result.verdict == "fail" and result.details["method"] == "stabilizer"
    assert codes(result) == ["QA101", "QA106"]
    assert finding(result, "QA106").data["all_matches"] == [{"gate": "x", "qubit": 7, "position": "end"}]
    assert result.findings[0].data["pauli_correction"] == {"x": [7], "y": [], "z": []}
    qc.x(7)  # apply the suggested fix
    assert assert_state(qc, "ghz").verdict == "pass"


def test_stabilizer_sign_error_is_a_relative_phase():
    # GHZ with a Z anywhere is (|0..0> - |1..1>)/sqrt(2): same probabilities, wrong sign. A Z on any single
    # qubit repairs it; the lowest qubit is reported first.
    qc = ghz(WIDE)
    qc.z(11)
    result = assert_state(qc, "ghz")
    assert codes(result) == ["QA101", "QA105", "QA106"]
    assert finding(result, "QA105").data["z_correction_qubits"] == [0]
    matches = finding(result, "QA106").data["all_matches"]
    assert matches == [{"gate": "z", "qubit": q, "position": "end"} for q in range(WIDE)]
    assert assert_state(qc, {"0" * WIDE: 0.5, "1" * WIDE: 0.5}).verdict == "pass"


def test_stabilizer_clifford_corrections():
    # H on one qubit of a GHZ state is undone only by H on that same qubit.
    qc = ghz(WIDE)
    qc.h(7)
    result = assert_state(qc, "ghz")
    assert finding(result, "QA106").data["all_matches"] == [{"gate": "h", "qubit": 7, "position": "end"}]
    assert "pauli_correction" not in result.findings[0].data  # not a Pauli error
    # S on one qubit gives (|0..0> + i|1..1>)/sqrt(2); Sdg on any qubit removes the i.
    qc = ghz(WIDE)
    qc.s(7)
    result = assert_state(qc, "ghz")
    matches = finding(result, "QA106").data["all_matches"]
    assert matches == [{"gate": "sdg", "qubit": q, "position": "end"} for q in range(WIDE)]


def test_stabilizer_multi_qubit_pauli_correction_is_verified():
    qc = ghz(WIDE)
    qc.x(3)
    qc.x(5)
    result = assert_state(qc, "ghz")
    assert "QA106" not in codes(result)  # no single gate repairs two flipped qubits
    fix = result.findings[0].data["pauli_correction"]
    assert fix["x"] or fix["y"] or fix["z"]
    for name in ("x", "y", "z"):
        for q in fix[name]:
            getattr(qc, name)(q)
    assert assert_state(qc, "ghz").verdict == "pass"


def test_stabilizer_qubit_reversal_and_swap():
    target = QuantumCircuit(WIDE)
    target.x(0)
    target.h(1)
    reversed_circuit = QuantumCircuit(WIDE)
    reversed_circuit.x(WIDE - 1)
    reversed_circuit.h(WIDE - 2)
    result = assert_state(reversed_circuit, target)
    assert codes(result) == ["QA101", "QA102"]
    assert finding(result, "QA102").data["kind"] == "reversed"
    assert assert_state(reversed_circuit.reverse_bits(), target).verdict == "pass"
    # X prepared on qubit 5 instead of qubit 0: swapping the roles of qubits 0 and 5 gives the target
    swapped = QuantumCircuit(WIDE)
    swapped.x(5)
    swapped.h(1)
    result = assert_state(swapped, target)
    f = finding(result, "QA102")
    assert f.data["kind"] == "permutation"
    assert f.data["circuit_qubit_to_target_qubit"] == {0: 5, 5: 0}
    # two misplaced gates: no reversal or single swap explains it
    other = QuantumCircuit(WIDE)
    other.x(5)
    other.h(9)
    assert "QA102" not in codes(assert_state(other, target))


def test_gf2_solver():
    rng = np.random.default_rng(5)
    for _ in range(20):
        m = rng.integers(0, 2, size=(7, 7)).astype(bool)
        v = rng.integers(0, 2, size=7).astype(bool)
        from qassert.core.states import _solve_gf2

        solution = _solve_gf2(m, (m.astype(int) @ v.astype(int) % 2).astype(bool))
        assert solution is not None
        assert np.array_equal(m.astype(int) @ solution.astype(int) % 2, m.astype(int) @ v.astype(int) % 2)
    # x + y = 0 and x + y = 1 has no solution
    from qassert.core.states import _solve_gf2

    assert _solve_gf2(np.array([[1, 1], [1, 1]], dtype=bool), np.array([0, 1], dtype=bool)) is None


# ============================================================================ 6. target normalisation


def test_four_decimal_target_is_renormalised_with_an_info_finding():
    # sqrt(0.7071**2 * 2) = 0.7071 * 1.41421356... = 0.99999041; renormalising moves each entry by 6.8e-6
    result = assert_state(bell(), [0.7071, 0, 0, 0.7071])
    assert result.verdict == "pass"
    assert codes(result) == ["QA107"]
    f = result.findings[0]
    assert f.severity == "info"
    assert f.data["original_norm"] == pytest.approx(0.7071 * math.sqrt(2), abs=1e-12)
    assert f.data["largest_entry_change"] == pytest.approx(1 / math.sqrt(2) - 0.7071, abs=1e-9)
    assert result.details["target_renormalised_from"] == pytest.approx(0.99999041, abs=1e-8)


def test_three_decimal_target_is_rejected():
    # 0.707 is 1.07e-4 away from 1/sqrt(2): more than rounding to 4 decimals explains (5e-5)
    result = assert_state(bell(), [0.707, 0, 0, 0.707])
    assert result.verdict == "error" and codes(result) == ["QA904"]
    assert "not normalised" in result.summary
    # previously anything within 1e-3 of norm 1 was silently renormalised, e.g. this non-state:
    assert assert_state(bell(), [0.7075, 0, 0, 0.7075]).verdict == "error"


def test_norm_within_atol_is_renormalised_silently():
    result = assert_state(bell(), [0.70710678, 0, 0, 0.70710678])  # norm 1 - 1.2e-9
    assert result.verdict == "pass" and result.findings == []
    exact = assert_state(bell(), [1 / math.sqrt(2), 0, 0, 1 / math.sqrt(2)])
    assert exact.verdict == "pass" and "target_renormalised_from" not in exact.details


def test_probability_targets_follow_the_same_rule():
    # Uniform over 00, 01, 10: qubit 1 is 1 with probability 1/3; if it is 0, qubit 0 gets an H.
    qc = QuantumCircuit(2)
    qc.ry(2 * math.asin(math.sqrt(1 / 3)), 1)
    qc.x(1)
    qc.ch(1, 0)
    qc.x(1)
    # 3 * 0.3333 = 0.9999; dividing by the sum gives exactly 1/3 each (each entry moves by 3.3e-5)
    rounded = assert_state(qc, {"00": 0.3333, "01": 0.3333, "10": 0.3333})
    assert rounded.verdict == "pass" and codes(rounded) == ["QA107"]
    assert rounded.findings[0].data["original_sum"] == pytest.approx(0.9999)
    # 0.6666 is not 2/3 rounded to 4 decimals (that is 0.6667): renormalising would move it by 6.7e-5
    assert assert_state(qc, {"00": 0.3333, "01": 0.6666}).verdict == "error"
    crude = assert_state(qc, {"00": 0.33, "01": 0.33, "10": 0.33})
    assert crude.verdict == "error" and codes(crude) == ["QA904"]
    # stabilizer path
    wide = assert_state(ghz(WIDE), {"0" * WIDE: 0.49996, "1" * WIDE: 0.49996})
    assert wide.verdict == "pass" and codes(wide) == ["QA107"]
    assert assert_state(ghz(WIDE), {"0" * WIDE: 0.499, "1" * WIDE: 0.499}).verdict == "error"


# ============================================================================ 7. tidy-ups


def test_idle_qubits_do_not_limit_equiv():
    # a 3-qubit circuit transpiled for a 27-qubit device is compared exactly, with full-width labels
    original = asymmetric3()
    backend = GenericBackendV2(27, seed=1)
    routed = transpile(original, backend=backend, optimization_level=2, seed_transpiler=1)
    result = equiv(original, routed)
    assert result.verdict == "pass" and result.confidence == "exact"
    assert result.details["method"] == "operator"
    assert result.details["idle_qubits_skipped"] >= 20
    broken = routed.copy()
    index = next(i for i, inst in enumerate(broken.data) if inst.operation.name == "cx")
    del broken.data[index]
    bad = equiv(original, broken)
    assert bad.verdict == "fail"
    cex = finding(bad, "QA201").data["counterexample"]
    assert len(cex["input"]) == 27
    assert set(cex["input"][:-3]) == {"0"}  # only the 3 logical qubits can be set; idle qubits are 0
    assert cex["output_fidelity"] < 1 - 1e-6
    # check the fidelity on the 3 logical qubits plus whatever ancillas the routed circuit uses
    out_a = Statevector.from_label(cex["input"][-3:]).evolve(original).data
    prepared = _sim.to_virtual_order(broken, _sim.prepare(broken))
    used = sorted(_sim.touched_qubits(prepared) | {0, 1, 2})
    start = np.zeros(2 ** len(used), dtype=complex)
    start[int(cex["input"][-3:], 2)] = 1.0
    out_b = _sim.simulate(_sim.restrict_qubits(prepared, used), start)
    padded = np.zeros(2 ** len(used), dtype=complex)
    padded[:8] = out_a
    assert abs(np.vdot(padded, out_b)) ** 2 == pytest.approx(cex["output_fidelity"], abs=1e-9)


def test_trace_of_a_wide_circuit_with_few_active_qubits():
    qc = QuantumCircuit(20)
    qc.h(3)
    qc.cx(3, 17)
    result = trace(qc)
    assert result.verdict == "pass"
    assert result.details["qubits_traced"] == [3, 17]
    assert result.metrics == {"num_qubits": 20, "num_steps": 2, "num_qubits_traced": 2}
    last = result.details["steps"][-1]
    assert last["qubits"] == [3, 17]
    assert [m["qubit"] for m in last["qubit_marginals"]] == [3, 17]
    assert last["entangled_pairs"] == [[3, 17]]
    assert [s["basis"] for s in last["top_states"]] == ["00", "11"]  # bit 0 = qubit 3, bit 1 = qubit 17
    busy = QuantumCircuit(17)
    busy.h(range(17))
    assert trace(busy).verdict == "inconclusive"


# ============================================================================ distance maths against brute force


def _random_unitary(rng, dim):
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    return q * (np.diagonal(r) / np.abs(np.diagonal(r)))


def test_distance_decisions_match_brute_force_operator_norms():
    rng = np.random.default_rng(11)
    for trial in range(60):
        dim = 2 ** int(rng.integers(1, 4))
        ua = _random_unitary(rng, dim)
        h = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
        h = np.diag(rng.normal(size=dim)) if trial % 3 == 0 else (h + h.conj().T) / 2
        w, v = np.linalg.eigh(h)
        eps = 10 ** rng.uniform(-8, 0)
        ub = ((v * np.exp(1j * eps * w)) @ v.conj().T) @ ua * np.exp(1j * rng.uniform(0, 6))
        # brute force: eigenphases of U_a^dagger U_b on the circle -> smallest covering arc
        phases = np.sort(np.angle(np.linalg.eigvals(ua.conj().T @ ub)))
        gaps = np.diff(np.concatenate([phases, phases[:1] + 2 * np.pi]))
        expected = {
            "phase": 2 * math.sin((2 * np.pi - gaps.max()) / 4),
            "strict": np.linalg.norm(ub - ua, 2),
        }
        rows = np.einsum("yx,yx->y", ua.conj(), ub)
        expected["measured"] = np.linalg.norm(ub - (rows / np.abs(rows))[:, None] * ua, 2)
        for mode, value in expected.items():
            assert not equiv_module._distance(ua, ub, value * 0.98, mode).within, (trial, mode)
            assert equiv_module._distance(ua, ub, value * 1.02, mode).within, (trial, mode)
            bounds = equiv_module._distance(ua, ub, value * 1.02, mode, full=True)
            assert bounds.lower <= value * (1 + 1e-6) + 1e-13 and bounds.upper >= value * (1 - 1e-6) - 1e-13


def test_joint_phase_bound_never_exceeds_the_true_minimum():
    rng = np.random.default_rng(3)
    for _ in range(40):
        dim, count = 8, int(rng.integers(1, 6))
        a = rng.normal(size=(dim, count)) + 1j * rng.normal(size=(dim, count))
        a /= np.linalg.norm(a, axis=0)
        b = a * np.exp(1j * (0.7 + 10 ** rng.uniform(-9, -1) * rng.normal(size=count)))
        b += 10 ** rng.uniform(-9, -2) * (rng.normal(size=(dim, count)) + 1j * rng.normal(size=(dim, count)))
        rho = np.exp(0.7j)
        delta = b - rho * a
        nd = np.sum(np.abs(delta) ** 2, axis=0)
        na = np.sum(np.abs(a) ** 2, axis=0)
        c = np.einsum("yx,yx->x", delta.conj(), a) * rho
        thetas = 0.7 + np.linspace(-0.5, 0.5, 200001)
        # brute force over theta, from the same closed form the columns satisfy
        true = min(np.sqrt(np.max(np.sum(np.abs(b - np.exp(1j * t) * a) ** 2, axis=0))) for t in thetas[::400])
        for atol in (1e-9, 1e-6, 1e-3):
            assert equiv_module._joint_phase_bound(nd, na, c, atol) <= true * (1 + 1e-9) + 1e-15


def test_layout_maps_measurements_to_logical_qubits():
    # logical qubit i is placed on physical qubit 2 - i and nothing is routed, so the measurement of
    # physical qubit p reads logical qubit 2 - p
    qc = QuantumCircuit(3, 3)
    qc.x(0)
    qc.measure([0, 1, 2], [0, 1, 2])
    placed = transpile(qc, coupling_map=CouplingMap.from_line(3), initial_layout=[2, 1, 0], optimization_level=0)
    physical = _sim.prepare(placed)
    assert sorted(physical.measurements) == [(0, 2), (1, 1), (2, 0)]  # (physical qubit, clbit)
    logical = _sim.to_virtual_order(placed, physical)
    assert logical.measurement_map() == {0: 0, 1: 1, 2: 2}
    assert logical.logical_qubits == 3
    assert equiv(qc, placed).verdict == "pass"
