"""equiv: expectations are derived by hand or checked against independent Qiskit maths."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import UnitaryGate
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import CouplingMap

from qassert.core import equiv as equiv_module
from qassert.core.equiv import equiv

BASIS = ["cx", "rz", "sx", "x"]


def codes(result):
    return [f.code for f in result.findings]


def finding(result, code):
    return next(f for f in result.findings if f.code == code)


def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def workload(n):
    """A circuit with all-to-all two-qubit gates, so a line coupling map needs routing."""
    qc = QuantumCircuit(n)
    qc.h(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            qc.cp(0.3 * (i + 1) + 0.1 * j, i, j)
    qc.t(0)
    qc.rx(0.7, n - 1)
    qc.cx(0, n - 1)
    qc.s(1)
    return qc


def route(qc, physical, seed, **kwargs):
    return transpile(
        qc,
        coupling_map=CouplingMap.from_line(physical),
        basis_gates=BASIS,
        optimization_level=3,
        seed_transpiler=seed,
        **kwargs,
    )


def qft(n, swaps=True):
    qc = QuantumCircuit(n)
    for j in reversed(range(n)):
        qc.h(j)
        for k in reversed(range(j)):
            qc.cp(math.pi / 2 ** (j - k), k, j)
    if swaps:
        for i in range(n // 2):
            qc.swap(i, n - 1 - i)
    return qc


# ----------------------------------------------------------------- basics


def test_identical_and_rewritten_circuits_pass():
    result = equiv(bell(), bell())
    assert result.verdict == "pass" and result.confidence == "exact"
    assert result.findings == []
    assert result.metrics["process_fidelity"] == pytest.approx(1.0)
    assert result.metrics["num_qubits_a"] == 2 and result.metrics["num_qubits_b"] == 2
    assert result.details["method"] == "operator"
    hzh = QuantumCircuit(1)
    hzh.h(0)
    hzh.z(0)
    hzh.h(0)
    x = QuantumCircuit(1)
    x.x(0)
    assert equiv(hzh, x).verdict == "pass"


def test_global_phase_handling():
    ident = QuantumCircuit(1)
    minus = QuantumCircuit(1)  # Z X Z X = -1
    for _ in range(2):
        minus.z(0)
        minus.x(0)
    result = equiv(ident, minus)
    assert result.verdict == "pass"
    assert codes(result) == ["QA204"]
    assert finding(result, "QA204").severity == "info"
    assert abs(finding(result, "QA204").data["global_phase_radians"]) == pytest.approx(math.pi)
    strict = equiv(ident, minus, up_to_global_phase=False)
    assert strict.verdict == "fail"
    assert codes(strict) == ["QA204"]
    assert finding(strict, "QA204").severity == "error"
    # RZ(t) = e^{-it/2} P(t)
    rz = QuantumCircuit(1)
    rz.rz(0.8, 0)
    p = QuantumCircuit(1)
    p.p(0.8, 0)
    r = equiv(rz, p)
    assert r.verdict == "pass"
    assert finding(r, "QA204").data["global_phase_radians"] == pytest.approx(0.4)


def test_relative_phase_is_not_equivalence():
    ident = QuantumCircuit(1)
    z = QuantumCircuit(1)
    z.z(0)
    result = equiv(ident, z)
    assert result.verdict == "fail"
    assert result.metrics["process_fidelity"] == pytest.approx(0.0, abs=1e-12)  # |tr Z / 2|^2
    cex = finding(result, "QA201").data["counterexample"]
    # no basis input tells I and Z apart; |+> does
    assert cex["input_kind"] == "superposition"
    assert cex["input_basis_states"] == ["0", "1"]
    assert cex["output_fidelity"] == pytest.approx(0.0, abs=1e-12)
    assert finding(result, "QA203").data["gate"] == "z"

    s = QuantumCircuit(1)
    s.s(0)
    t = QuantumCircuit(1)
    t.t(0)
    st = equiv(s, t)
    assert st.verdict == "fail"
    # |tr(S^dag T)/2|^2 = cos^2(pi/8)
    assert st.metrics["process_fidelity"] == pytest.approx(math.cos(math.pi / 8) ** 2)
    assert finding(st, "QA203").data["gate"] == "tdg"


def test_wrong_cx_direction_is_a_qubit_permutation():
    a = QuantumCircuit(2)
    a.cx(0, 1)
    b = QuantumCircuit(2)
    b.cx(1, 0)
    result = equiv(a, b)
    assert result.verdict == "fail"
    assert codes(result) == ["QA201", "QA202"]
    assert finding(result, "QA202").data["permutation"] == [1, 0]
    cex = finding(result, "QA201").data["counterexample"]
    # CX(0,1) flips qubit 1 when qubit 0 is set: |01> -> |11>; CX(1,0) leaves |01> alone
    assert cex["input"] == "01"
    assert cex["output_a"][0]["basis"] == "11"
    assert cex["output_b"][0]["basis"] == "01"
    assert cex["output_fidelity"] == pytest.approx(0.0)


def test_permuted_qubits_are_named():
    a = QuantumCircuit(3)
    a.h(0)
    a.cx(0, 1)
    a.t(2)
    b = QuantumCircuit(3)  # same circuit with qubits 0->1, 1->2, 2->0
    b.h(1)
    b.cx(1, 2)
    b.t(0)
    result = equiv(a, b)
    assert result.verdict == "fail"
    f = finding(result, "QA202")
    assert f.data["kind"] == "permutation"
    assert f.data["permutation"] == [1, 2, 0]
    rev = equiv(a, a.reverse_bits())
    assert finding(rev, "QA202").data["kind"] == "reversed"


def test_single_extra_gate_is_named():
    a = workload(3)
    b = QuantumCircuit(3)
    b.h(1)
    b.compose(a, inplace=True)
    result = equiv(a, b)
    assert result.verdict == "fail"
    f = finding(result, "QA203")
    assert (f.data["gate"], f.data["qubit"], f.data["position"]) == ("h", 1, "start")
    c = a.copy()
    c.sdg(2)
    f = finding(equiv(a, c), "QA203")
    assert (f.data["gate"], f.data["qubit"], f.data["position"]) == ("sdg", 2, "end")


def test_qft_matches_its_definition_matrix():
    n = 3
    dim = 2**n
    omega = np.exp(2j * np.pi / dim)
    dft = np.array([[omega ** (j * k) for k in range(dim)] for j in range(dim)]) / math.sqrt(dim)
    definition = QuantumCircuit(n)
    definition.append(UnitaryGate(dft), range(n))
    result = equiv(qft(n), definition)
    assert result.verdict == "pass", str(result)
    assert result.findings == []
    no_swaps = equiv(qft(n, swaps=False), definition)
    assert no_swaps.verdict == "fail"
    assert codes(no_swaps)[0] == "QA201"
    wrong_sign = QuantumCircuit(n)
    wrong_sign.append(UnitaryGate(dft.conj()), range(n))
    assert equiv(qft(n), wrong_sign).verdict == "fail"
    assert equiv(qft(n).inverse(), wrong_sign).verdict == "pass"


def test_agrees_with_qiskit_operator_on_random_pairs():
    for seed in range(10):
        n = 1 + seed % 4
        a = random_circuit(n, 5, seed=seed)
        same = transpile(a, basis_gates=["u", "cx"], optimization_level=1, seed_transpiler=seed)
        other = random_circuit(n, 5, seed=seed + 100)
        assert equiv(a, same).verdict == "pass", seed
        expected = Operator(a).equiv(Operator(other))
        assert (equiv(a, other).verdict == "pass") == expected, seed


# ----------------------------------------------------------------- transpiled circuits


@pytest.mark.parametrize("method", ["operator", "qcec"])
@pytest.mark.parametrize("n, physical, seed", [(3, 3, 0), (4, 4, 2), (5, 5, 1), (4, 6, 3), (3, 5, 0), (5, 7, 3)])
def test_transpiled_circuit_is_equivalent_to_original(n, physical, seed, method):
    original = workload(n)
    routed = route(original, physical, seed)
    layout = routed.layout
    # make sure the case is not trivial: qubits were placed and permuted by routing
    assert layout.initial_index_layout() != list(range(physical))
    assert layout.initial_index_layout() != layout.final_index_layout(filter_ancillas=False)
    result = equiv(original, routed, method=method)
    assert result.verdict == "pass", str(result)
    assert result.confidence == ("exact" if method == "operator" else "formal")
    assert result.metrics["num_qubits_a"] == n and result.metrics["num_qubits_b"] == physical
    assert result.details["layout_applied"] == {"a": False, "b": True}
    assert equiv(routed, original, method=method).verdict == "pass"
    # ignoring the layout must not pass: the physical circuit alone is a different unitary
    bare = QuantumCircuit(physical)
    bare.compose(routed, inplace=True)
    assert equiv(original, bare, method=method).verdict == "fail"


def test_routing_through_ancillas():
    original = QuantumCircuit(3)
    original.h(0)
    original.cx(0, 1)
    original.cx(1, 2)
    original.cx(0, 2)
    original.t(2)
    routed = transpile(
        original,
        coupling_map=CouplingMap.from_line(5),
        initial_layout=[0, 4, 2],
        basis_gates=BASIS + ["swap"],
        optimization_level=1,
        seed_transpiler=11,
    )
    touched = {routed.find_bit(q).index for inst in routed.data for q in inst.qubits}
    assert touched - {0, 4, 2}, "expected routing to use an ancilla qubit"
    for method in ("operator", "qcec"):
        assert equiv(original, routed, method=method).verdict == "pass", method


@pytest.mark.parametrize("method", ["operator", "qcec"])
def test_transpiled_with_one_gate_deleted_fails_with_counterexample(method):
    original = workload(4)
    routed = route(original, 6, 3)
    broken = routed.copy()
    index = next(i for i, inst in enumerate(broken.data) if inst.operation.name == "cx")
    del broken.data[index]
    result = equiv(original, broken, method=method)
    assert result.verdict == "fail", str(result)
    assert codes(result)[0] == "QA201"
    cex = finding(result, "QA201").data["counterexample"]
    assert cex["input_kind"] == "basis"
    assert cex["output_fidelity"] < 1 - 1e-6
    # verify the counterexample independently with Qiskit (original qubits + 2 ancillas)
    label = cex["input"]
    assert len(label) == 6
    out_a = Statevector.from_label(label).evolve(Operator(original), qargs=[0, 1, 2, 3])
    out_b = Statevector.from_label(label).evolve(Operator.from_circuit(broken))
    assert abs(np.vdot(out_a.data, out_b.data)) ** 2 == pytest.approx(cex["output_fidelity"], abs=1e-9)
    # and it is the worst basis input
    ua = np.kron(np.eye(4), Operator(original).data)
    ub = Operator.from_circuit(broken).data
    fids = np.abs(np.einsum("yx,yx->x", ua.conj(), ub)) ** 2
    assert cex["output_fidelity"] == pytest.approx(fids.min(), abs=1e-9)
    assert int(label, 2) == int(np.flatnonzero(np.round(fids, 12) == np.round(fids, 12).min())[0])


def test_extra_qubits_must_be_left_alone():
    wide = QuantumCircuit(3)
    wide.h(0)
    wide.cx(0, 1)
    result = equiv(bell(), wide)
    assert result.verdict == "pass"
    assert "padded" in result.details["padding"]
    wide.x(2)
    touched = equiv(bell(), wide)
    assert touched.verdict == "fail"
    assert finding(touched, "QA203").data == {
        "gate": "x",
        "qubit": 2,
        "position": "start",
        "all_matches": [
            {"gate": "x", "qubit": 2, "position": "start"},
            {"gate": "x", "qubit": 2, "position": "end"},
        ],
    }
    assert equiv(bell(), wide, method="qcec").verdict == "fail"


# ----------------------------------------------------------------- measurements, bad input


def test_final_measurements_are_stripped():
    a = bell()
    a.measure_all()
    b = bell()
    b.measure_all()
    result = equiv(a, b)
    assert result.verdict == "pass"
    assert codes(result) == ["QA103"]
    assert result.details["measurements_stripped"] == {"a": 2, "b": 2}
    assert equiv(a, bell()).verdict == "pass"


def test_non_unitary_circuits_are_compared_as_instruments():
    mid = QuantumCircuit(1, 1)
    mid.h(0)
    mid.measure(0, 0)
    mid.h(0)
    result = equiv(mid, mid)
    assert result.verdict == "pass" and result.details["compare"] == "instrument"
    reset = QuantumCircuit(1)
    reset.reset(0)
    # reset is not the identity: it maps |1> to |0>
    result = equiv(QuantumCircuit(1), reset)
    assert result.verdict == "fail" and codes(result) == ["QA207"]
    assert result.findings[0].data["counterexample"]["input"] == "1"


def test_invalid_input():
    assert codes(equiv("OPENQASM 2.0;", bell())) == ["QA904"]
    assert codes(equiv(bell(), None)) == ["QA904"]
    assert codes(equiv(bell(), bell(), method="magic")) == ["QA904"]
    assert codes(equiv(bell(), bell(), timeout=0)) == ["QA904"]
    assert equiv(bell(), bell(), method="magic").verdict == "error"
    assert codes(equiv(bell(), bell(), compare="magic")) == ["QA904"]
    wide = QuantumCircuit(13)
    wide.h(range(13))
    too_big = equiv(wide, wide, method="operator")
    assert too_big.verdict == "inconclusive" and codes(too_big) == ["QA902"]
    # qubits that no gate touches are not part of the computation, so this is exact at any width
    idle = equiv(QuantumCircuit(13), QuantumCircuit(13), method="operator")
    assert idle.verdict == "pass" and idle.details["idle_qubits_skipped"] == 12


# ----------------------------------------------------------------- QCEC path


def test_small_circuits_via_qcec_agree_with_operator():
    result = equiv(bell(), bell(), method="qcec")
    assert result.verdict == "pass" and result.confidence == "formal"
    assert result.details["method"] == "qcec"
    b = bell()
    b.rz(0.3, 0)
    bad = equiv(bell(), b, method="qcec")
    assert bad.verdict == "fail" and bad.confidence == "formal"
    assert "counterexample" in finding(bad, "QA201").data
    phased = bell()
    phased.global_phase = 1.0
    r = equiv(bell(), phased, method="qcec")
    assert r.verdict == "pass"
    assert finding(r, "QA204").data["global_phase_radians"] == pytest.approx(1.0)
    strict = equiv(bell(), phased, method="qcec", up_to_global_phase=False)
    assert strict.verdict == "fail" and codes(strict) == ["QA204"]


def test_auto_uses_qcec_above_ten_qubits():
    n = 14
    a = random_circuit(n, 6, seed=5, max_operands=2)
    b = transpile(a, basis_gates=BASIS, optimization_level=2, seed_transpiler=5)
    result = equiv(a, b)
    assert result.details["method"] == "qcec"
    assert result.verdict == "pass", str(result)
    assert result.confidence == "formal"


def test_same_state_different_unitary_fails_at_scale():
    n = 14
    chain = QuantumCircuit(n)  # both prepare GHZ from |0..0>, but they are different unitaries
    chain.h(0)
    for i in range(n - 1):
        chain.cx(i, i + 1)
    star = QuantumCircuit(n)
    star.h(0)
    for i in range(1, n):
        star.cx(0, i)
    result = equiv(chain, star)
    # decided by the exact simulated counterexample, whatever QCEC reports
    assert result.verdict == "fail" and result.confidence == "exact"
    assert result.details["decided_by"] == "simulation"
    cex = finding(result, "QA201").data["counterexample"]
    # Input |0...010> (qubit 1 set). After H on qubit 0:
    #   chain: q0=0 branch keeps q1=1 and sets every higher qubit -> |1...10>;
    #          q0=1 branch clears q1, nothing propagates           -> |0...01>
    #   star:  q0=0 branch is untouched                            -> |0...010>;
    #          q0=1 branch flips every other qubit                 -> |1...101>
    assert cex["input"] == "0" * (n - 2) + "10"
    assert cex["output_fidelity"] == pytest.approx(0.0, abs=1e-12)
    assert [s["basis"] for s in cex["output_a"]] == ["0" * (n - 1) + "1", "1" * (n - 1) + "0"]
    assert [s["basis"] for s in cex["output_b"]] == ["0" * (n - 2) + "10", "1" * (n - 2) + "01"]
    assert all(s["prob"] == pytest.approx(0.5) for s in cex["output_a"] + cex["output_b"])


def test_timeout_is_inconclusive():
    big = random_circuit(28, 40, seed=1, max_operands=2)
    other = transpile(big, basis_gates=BASIS, optimization_level=1, seed_transpiler=1)
    result = equiv(big, other, timeout=0.5)
    assert result.verdict == "inconclusive"
    assert result.confidence in ("none", "heuristic")
    assert codes(result) == ["QA903"]


@pytest.mark.parametrize(
    "raw, verdict, confidence, code",
    [
        ("equivalent", "pass", "formal", None),
        ("equivalent_up_to_global_phase", "pass", "formal", None),
        ("not_equivalent", "fail", "formal", "QA201"),
        ("equivalent_up_to_phase", "inconclusive", "heuristic", "QA903"),
        ("probably_equivalent", "inconclusive", "heuristic", "QA903"),
        ("probably_not_equivalent", "inconclusive", "heuristic", "QA903"),
        ("no_information", "inconclusive", "none", "QA903"),
        ("timeout", "inconclusive", "none", "QA903"),
        ("error", "inconclusive", "none", "QA903"),
        ("some_future_value", "inconclusive", "none", "QA903"),
    ],
)
def test_every_qcec_outcome_is_mapped(monkeypatch, raw, verdict, confidence, code):
    monkeypatch.setattr(equiv_module, "_run_qcec", lambda a, b, timeout, **options: (raw, "details"))
    b = bell() if verdict != "fail" else bell().reverse_bits()
    result = equiv(bell(), b, method="qcec")
    assert result.verdict == verdict
    assert result.confidence == confidence
    assert (codes(result)[0] if result.findings else None) == code


def test_qcec_enum_names_are_the_ones_we_map():
    from mqt.qcec.pyqcec import EquivalenceCriterion

    assert set(EquivalenceCriterion.__members__) == set(equiv_module.QCEC_OUTCOMES)


def test_disagreement_between_qcec_and_simulation_is_not_a_pass(monkeypatch):
    monkeypatch.setattr(equiv_module, "_run_qcec", lambda a, b, timeout, **options: ("equivalent", None))
    other = QuantumCircuit(2)
    other.x(0)
    result = equiv(bell(), other, method="qcec")
    assert result.verdict == "inconclusive" and codes(result) == ["QA903"]


def test_strict_phase_above_measurement_limit_is_inconclusive(monkeypatch):
    monkeypatch.setattr(equiv_module, "_run_qcec", lambda a, b, timeout, **options: ("equivalent", None))
    monkeypatch.setattr(equiv_module, "MAX_PROBE_QUBITS", 1)
    assert equiv(bell(), bell(), method="qcec").verdict == "pass"
    strict = equiv(bell(), bell(), method="qcec", up_to_global_phase=False)
    assert strict.verdict == "inconclusive" and codes(strict) == ["QA902"]


# ----------------------------------------------------------------- output


def test_json_is_deterministic_and_serialisable():
    def run(method):
        original = workload(4)
        broken = route(original, 6, 3)
        del broken.data[3]
        return equiv(original, broken, method=method).to_json()

    for method in ("operator", "qcec"):
        first = run(method)
        assert first == run(method)
        data = json.loads(first)
        assert data["tool"] == "equiv" and data["verdict"] == "fail"
