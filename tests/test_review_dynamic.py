"""Regression tests from the independent review of dynamic-circuit support.

The first part pins the bugs that review found; the second part pins verdicts whose expected
values were derived by hand (they agreed with the code, and must keep doing so).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Clbit, Gate, Qubit

from qassert import _deadline as dl
from qassert import assert_state, equiv, trace


def _codes(result) -> list[str]:
    return [f.code for f in result.findings]


def _finding(result, code):
    return next(f for f in result.findings if f.code == code)


# ---------------------------------------------------------------- worker fallback through OpenQASM renumbered bits


def _loose_bit_circuit(gate=None) -> QuantumCircuit:
    """Classical bit 0 is in register r, classical bit 1 is in no register."""
    qc = QuantumCircuit(QuantumRegister(2, "q"), ClassicalRegister(1, "r"), [Clbit()])
    if gate is None:
        qc.x(0)
    else:
        qc.append(gate, [0])
    qc.measure(0, 0)  # always 1
    with qc.if_test((qc.clbits[0], 1)):
        qc.h(1)
    qc.measure(1, 1)  # 0 or 1
    return qc


def test_qasm_encoding_refuses_circuits_whose_bits_it_would_renumber():
    # qasm3.dumps declares loose bits before registers: the circuit would come back with
    # classical bits 0 and 1 exchanged, and every statement about classical bits with it.
    with pytest.raises(ValueError, match="outside its registers"):
        dl._qasm_encode(_loose_bit_circuit())
    loose_qubits = QuantumCircuit(QuantumRegister(1, "a"), [Qubit()], ClassicalRegister(1, "c"))
    with pytest.raises(ValueError, match="outside its registers"):
        dl._qasm_encode(loose_qubits)


def test_qasm_encoding_still_carries_register_only_dynamic_circuits():
    qc = QuantumCircuit(QuantumRegister(2, "q"), ClassicalRegister(1, "r"), ClassicalRegister(1, "s"))
    qc.x(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.h(1)
    qc.measure(1, 1)
    back = dl._qasm_decode(dl._qasm_encode(qc))
    target = {"01": 0.5, "11": 0.5}
    assert assert_state(qc, target).verdict == "pass"
    assert assert_state(back, target).verdict == "pass"
    assert equiv(qc, back).verdict == "pass"


def test_worker_fallback_keeps_the_verdict_for_loose_classical_bits():
    class Local(Gate):  # cannot be pickled: the worker would be sent OpenQASM instead
        def __init__(self):
            super().__init__("local_x", 1, [])

        def _define(self):
            body = QuantumCircuit(1)
            body.x(0)
            self.definition = body

    qc = _loose_bit_circuit(Local())
    target = {"01": 0.5, "11": 0.5}  # classical bit 0 (rightmost) is always 1
    inline = assert_state(qc, target)
    assert inline.verdict == "pass"
    limited = dl.run_check("assert_state", qc, target, timeout=120, inline_max_qubits=0, inline_max_ops=0)
    assert limited.verdict == "pass", limited.summary
    assert limited.details.get("timeout_enforced") is False
    wrong = dl.run_check(
        "assert_state", qc, {"10": 0.5, "11": 0.5}, timeout=120, inline_max_qubits=0, inline_max_ops=0
    )
    assert wrong.verdict == "fail"


# ---------------------------------------------------------------- differences below 1e-12 with a smaller atol


def test_equiv_fail_with_a_difference_below_1e_12_does_not_crash():
    a = QuantumCircuit(1, 1)
    a.measure(0, 0)
    a.ry(1e-12, 0)
    b = QuantumCircuit(1, 1)
    b.measure(0, 0)
    result = equiv(a, b, atol=1e-13)  # Choi distance 2.5e-13 per outcome: above atol, below 1e-12
    assert result.verdict == "fail"
    rows = _finding(result, "QA207").data["outcomes"]
    assert rows and rows[0]["distance"] == pytest.approx(2.5e-13, rel=1e-3)


def test_classical_distribution_fail_with_a_difference_below_1e_12_does_not_crash():
    qc = QuantumCircuit(1, 1)
    qc.ry(1.4e-6, 0)  # outcome 1 with probability 4.9e-13
    qc.measure(0, 0)
    qc.reset(0)
    result = assert_state(qc, {"0": 1.0}, atol=1e-13)
    assert result.verdict == "fail"
    top = _finding(result, "QA110").data["top_differences"]
    assert top and top[0]["expected"] == 1.0


# ---------------------------------------------------------------- QA208 without output qubits


def _two_bit_writer(swapped: bool) -> QuantumCircuit:
    qc = QuantumCircuit(2, 2)
    qc.x(0)
    qc.measure(0, 1 if swapped else 0)
    qc.measure(1, 0 if swapped else 1)
    qc.reset(0)
    return qc


def test_qa208_is_not_reported_when_no_output_qubits_are_compared():
    # With output_qubits=[] nothing is left once the classical bits are ignored: "same quantum
    # channel, pass output_clbits=[]" would send the user to a comparison of nothing.
    result = equiv(_two_bit_writer(False), _two_bit_writer(True), output_qubits=[])
    assert result.verdict == "fail"
    assert "QA208" not in _codes(result)
    assert _finding(result, "QA205").data["clbit_b_to_clbit_a"] == {0: 1, 1: 0}
    full = equiv(_two_bit_writer(False), _two_bit_writer(True))
    assert full.verdict == "fail" and "QA208" in _codes(full) and "QA205" in _codes(full)


# ---------------------------------------------------------------- QA101 wording when only coherences differ


def _teleport(*, x_fix: bool = True, z_fix: bool = True, x_bit: int = 1, z_bit: int = 0, x_gate: str = "x",
              prepare: bool = True) -> QuantumCircuit:
    qc = QuantumCircuit(3, 2)
    if prepare:
        qc.ry(2 * math.asin(0.8), 0)  # 0.6|0> + 0.8|1>
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    if x_fix:
        with qc.if_test((qc.clbits[x_bit], 1)):
            getattr(qc, x_gate)(2)
    if z_fix:
        with qc.if_test((qc.clbits[z_bit], 1)):
            qc.z(2)
    return qc


def test_qa101_does_not_name_a_basis_state_when_the_probabilities_agree():
    # Without the Z correction the averaged state is diag(0.36, 0.64): right probabilities, no coherence.
    result = assert_state(_teleport(z_fix=False), [0.6, 0.8], qubits=[2])
    assert result.verdict == "fail"
    message = _finding(result, "QA101").message
    assert "Largest difference" not in message
    assert "probabilities agree" in message
    # with different probabilities the basis state is still named
    result = assert_state(_teleport(x_fix=False), [0.6, 0.8], qubits=[2])
    assert "Largest difference at |0>: expected probability 0.36, got 0.5" in _finding(result, "QA101").message


def test_trace_summary_of_a_stopped_trace_is_one_sentence(monkeypatch):
    from qassert.core import _dynamic as dyn

    monkeypatch.setitem(dyn.simulate.__kwdefaults__, "max_branches", 2)
    n = 11  # above the density-matrix fallback: the branch limit stops the trace
    qc = QuantumCircuit(n, n)
    for q in range(3):
        qc.h(q)
        qc.measure(q, q)
    for q in range(3):
        qc.h(q)  # so that no measurement is a final one
    result = trace(qc)
    assert result.verdict == "inconclusive" and "QA902" in _codes(result)
    assert len(result.details["steps"]) == 3 and result.details["truncated"] is True
    assert ".." not in result.summary


# ================================================================ hand-derived verdicts


PSI = [0.6, 0.8]


@pytest.mark.parametrize(
    "kwargs, failing, fix",
    [
        ({"x_fix": False}, ["10", "11"], "x"),  # outcomes with c1 = 1 are left in X|psi>
        ({"z_fix": False}, ["01", "11"], "z"),  # outcomes with c0 = 1 are left in Z|psi>
        ({"x_bit": 0, "z_bit": 1}, ["01", "10"], "y"),  # corrections on the wrong bits: XZ|psi> left over
        ({"x_gate": "y"}, ["10", "11"], "z"),  # Y instead of X: Z|psi> up to a phase
    ],
)
def test_teleport_variants_fail_per_outcome_with_a_verified_fix(kwargs, failing, fix):
    qc = _teleport(**kwargs)
    result = assert_state(qc, PSI, qubits=[2])
    assert result.verdict == "fail"
    rows = _finding(result, "QA109").data["outcomes"]
    assert sorted(r["clbits"] for r in rows) == failing
    assert all(r["probability"] == pytest.approx(0.25) for r in rows)
    assert {r["fix"]["gate"] for r in rows} == {fix} and {r["fix"]["qubit"] for r in rows} == {2}
    # apply the claimed fix on exactly the listed outcomes: the circuit must then pass
    repaired = qc.copy()
    for value in failing:
        with repaired.if_test((repaired.cregs[0], int(value, 2))):
            getattr(repaired, fix)(2)
    assert assert_state(repaired, PSI, qubits=[2]).verdict == "pass"
    # and the channel differs from a swap
    swap = QuantumCircuit(3)
    swap.swap(0, 2)
    scope = {"input_qubits": [0], "output_qubits": [2], "output_clbits": []}
    assert equiv(_teleport(prepare=False, **kwargs), swap, **scope).verdict == "fail"
    assert equiv(_teleport(prepare=False), swap, **scope).verdict == "pass"


def test_wrong_syndrome_table_fails_only_for_the_errors_it_mishandles():
    def code(table: dict[int, int], error: int | None) -> QuantumCircuit:
        data, anc, syn = QuantumRegister(3, "d"), QuantumRegister(2, "a"), ClassicalRegister(2, "s")
        qc = QuantumCircuit(data, anc, syn)
        qc.ry(1.1, 0)
        qc.cx(0, 1)
        qc.cx(0, 2)
        if error is not None:
            qc.x(error)
        qc.cx(0, 3)
        qc.cx(1, 3)
        qc.cx(1, 4)
        qc.cx(2, 4)
        qc.measure(3, 0)
        qc.measure(4, 1)
        for value, qubit in table.items():
            with qc.if_test((syn, value)):
                qc.x(qubit)
        return qc

    encoded = QuantumCircuit(3)
    encoded.ry(1.1, 0)
    encoded.cx(0, 1)
    encoded.cx(0, 2)

    def verdicts(table):
        return [assert_state(code(table, e), encoded, qubits=[0, 1, 2]).verdict for e in (None, 0, 1, 2)]

    # syndrome s = (q0 xor q1) + 2 (q1 xor q2): error on 0 -> 1, on 1 -> 3, on 2 -> 2
    assert verdicts({1: 0, 3: 1, 2: 2}) == ["pass", "pass", "pass", "pass"]
    assert verdicts({1: 0, 2: 1, 3: 2}) == ["pass", "pass", "fail", "fail"]
    assert verdicts({1: 0, 3: 1}) == ["pass", "pass", "pass", "fail"]


@pytest.mark.parametrize(
    "angle, atol, verdict",
    [
        (2.2e-6, 1e-6, "fail"),  # outcome probability 1.21e-12 > atol**2: checked, and wrong
        (1.8e-6, 1e-6, "pass"),  # 8.1e-13 <= atol**2: ignored (and the average is within atol)
        (0.02, 1e-2, "pass"),  # 1e-4 <= atol**2
        (0.25, 1e-2, "fail"),  # 1.5e-2: the average fails too
    ],
)
def test_rare_outcome_is_checked_exactly_above_the_documented_floor(angle, atol, verdict):
    qc = QuantumCircuit(2, 1)
    qc.ry(angle, 0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)  # the rare outcome leaves qubit 1 in |1>
    result = assert_state(qc, [1, 0], qubits=[1], atol=atol)
    assert result.verdict == verdict
    rare = next(r for r in result.details["outcomes"] if r["clbits"] == "1")
    assert rare["probability"] == pytest.approx(math.sin(angle / 2) ** 2, rel=1e-6)
    assert rare.get("ignored", False) is (verdict == "pass")


@pytest.mark.parametrize("angle, verdict", [(1e-3, "fail"), (1e-4, "pass")])
def test_equiv_on_a_rare_outcome_follows_the_choi_distance(angle, verdict):
    # The circuits differ only when qubit 0 is measured as 1 (probability p = sin(angle/2)**2);
    # then qubit 1 is flipped in a and not in b: Choi distance p for an arbitrary input on qubit 1.
    a = QuantumCircuit(2, 1)
    a.ry(angle, 0)
    a.measure(0, 0)
    with a.if_test((a.clbits[0], 1)):
        a.x(1)
    b = QuantumCircuit(2, 1)
    b.ry(angle, 0)
    b.measure(0, 0)
    result = equiv(a, b, input_qubits=[1])
    assert result.verdict == verdict
    assert result.metrics["choi_trace_distance"] == pytest.approx(math.sin(angle / 2) ** 2, rel=1e-6)


def test_repeat_until_success_with_a_slow_loop_is_inconclusive_not_decided():
    # The loop is left with probability sin(0.15)**2 per iteration: after 1000 iterations it is still
    # running with probability cos(0.15)**2000 = 1.5e-10, more than any allowed tail.
    qc = QuantumCircuit(1, 1)
    qc.x(0)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 1)):
        qc.ry(0.3, 0)
        qc.measure(0, 0)
    for atol in (1e-6, 1e-3):
        result = assert_state(qc, [1, 0], atol=atol)
        assert result.verdict == "inconclusive" and _codes(result) == ["QA905"]
        remaining = result.findings[0].data["remaining_probability"]
        assert remaining == pytest.approx(math.cos(0.15) ** 2000, rel=1e-6)


def test_counts_keys_follow_qiskit_register_order():
    a, b = ClassicalRegister(2, "a"), ClassicalRegister(1, "b")
    qc = QuantumCircuit(QuantumRegister(3), a, b)
    qc.x(0)
    qc.h(2)
    qc.measure(0, a[0])
    qc.measure(1, a[1])
    qc.measure(2, b[0])
    with qc.if_test((b[0], 1)):
        qc.x(1)
    # Qiskit counts keys list the last register first: "b a"
    assert assert_state(qc, {"0 01": 0.5, "1 01": 0.5}).verdict == "pass"
    assert assert_state(qc, {"001": 0.5, "101": 0.5, "111": 0.0}).verdict == "pass"
    wrong = assert_state(qc, {"01 0": 0.5, "01 1": 0.5})  # registers the other way round
    assert wrong.verdict == "fail"
    mapping = _finding(wrong, "QA102").data["circuit_clbit_to_target_clbit"]
    assert mapping == {0: 1, 1: 2, 2: 0}
    assert assert_state(qc, {"10": 0.5, "11": 0.5}, clbits=[2, 0]).verdict == "pass"
    assert assert_state(qc, {"01": 0.5, "11": 0.5}, clbits=[2, 0]).verdict == "fail"
    assert assert_state(qc, {"0 01": 1.0}).verdict == "fail"  # a missing outcome
    assert assert_state(qc, {"01": 1.0}).verdict == "error"  # wrong key width


def test_reset_equals_measure_and_flip_only_without_the_classical_bit():
    reset = QuantumCircuit(1, 1)
    reset.reset(0)
    measured = QuantumCircuit(1, 1)
    measured.measure(0, 0)
    with measured.if_test((measured.clbits[0], 1)):
        measured.x(0)
    full = equiv(reset, measured)
    assert full.verdict == "fail" and "QA208" in _codes(full)
    assert full.metrics["choi_trace_distance"] == pytest.approx(0.5)
    assert equiv(reset, measured, output_clbits=[]).verdict == "pass"


def test_branch_phases_are_not_observable_but_branch_rotations_are():
    plain = QuantumCircuit(2, 1)
    plain.h(0)
    plain.cx(0, 1)
    plain.measure(0, 0)
    phased = plain.copy()
    with phased.if_test((phased.clbits[0], 1)):
        phased.rz(1.0, 0)  # qubit 0 is |1> in this branch: a global phase of the branch
    assert equiv(plain, phased).verdict == "pass"
    rotated = plain.copy()
    with rotated.if_test((rotated.clbits[0], 1)):
        rotated.rx(1e-3, 0)
    result = equiv(plain, rotated)
    assert result.verdict == "fail"
    # the branch has probability 1/2 and its state moves by sin(5e-4)
    assert result.metrics["choi_trace_distance"] == pytest.approx(0.5 * math.sin(5e-4), rel=1e-6)


def test_density_fallback_matches_branch_enumeration(monkeypatch):
    from qassert.core import _dynamic as dyn

    qc = QuantumCircuit(3, 3)
    for q in range(3):
        qc.ry(0.4 + 0.37 * q, q)
        qc.cx(q, (q + 1) % 3)
        qc.measure(q, q)
    with qc.if_test((qc.clbits[2], 1)):
        qc.x(0)
    target = np.array([1.0, 0.0])
    pure = assert_state(qc, target, qubits=[0])
    assert pure.details["method"] == "branch_enumeration"
    monkeypatch.setitem(dyn.simulate.__kwdefaults__, "max_branches", 1)
    mixed = assert_state(qc, target, qubits=[0])
    assert mixed.details["method"] == "density_matrix"
    assert mixed.verdict == pure.verdict == "fail"
    assert mixed.metrics["trace_distance"] == pytest.approx(pure.metrics["trace_distance"], abs=1e-12)
    rows = {r["clbits"]: r for r in pure.details["outcomes"]}
    for row in mixed.details["outcomes"]:
        assert row["probability"] == pytest.approx(rows[row["clbits"]]["probability"], abs=1e-12)
        assert row["trace_distance"] == pytest.approx(rows[row["clbits"]]["trace_distance"], abs=1e-9)
    assert equiv(qc, qc).details["method"] == "choi_density_matrix"
    assert equiv(qc, qc).verdict == "pass"


# ---------------------------------------------------------------- for_loop bodies are temporaries: no id() reuse


def _two_loops_in_a_block() -> QuantumCircuit:
    """if c0: { for a in 1,2: rx(0.3 a) q1 ; for b in 1,2: ry(0.5 b) q1 }, with c0 = 1."""
    qc = QuantumCircuit(2, 1)
    qc.x(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        with qc.for_loop(range(1, 3)) as a:
            qc.rx(0.3 * a, 1)
        with qc.for_loop(range(1, 3)) as b:
            qc.ry(0.5 * b, 1)
    qc.store(qc.clbits[0], qc.clbits[0])  # classical no-op: the measurement is not final
    return qc


def _two_loops_state() -> np.ndarray:
    """ry(1.5) rx(0.9) |0> on qubit 1, qubit 0 in |1>."""
    rx = np.array([[math.cos(0.45), -1j * math.sin(0.45)], [-1j * math.sin(0.45), math.cos(0.45)]])
    ry = np.array([[math.cos(0.75), -math.sin(0.75)], [math.sin(0.75), math.cos(0.75)]])
    return np.kron(ry @ rx @ np.array([1.0, 0.0]), np.array([0.0, 1.0]))


def test_qiskit_rebuilds_the_operations_of_a_block_on_every_access():
    """Why a loop body may not be remembered by its id(): it does not outlive its for_loop operation."""
    block = _two_loops_in_a_block().data[2].operation.blocks[0]
    first, again = block.data[0].operation, block.data[0].operation
    if first is again and first.params[2] is again.params[2]:
        pytest.skip("this qiskit keeps the operations of a block")
    assert first.params[2] is not again.params[2]


def test_for_loop_bodies_are_not_confused_when_an_id_is_reused(monkeypatch):
    """Two loops whose (temporary) bodies get the same id() must each run their own body.

    The bound bodies were cached under ``(id(body), value)`` only: when the first body had been
    collected and the second was allocated at its address, the second loop ran the first loop's
    gates and a correct circuit failed (seen once in a full test run, garbage-collector dependent).
    """
    from qassert.core import _dynamic as dyn

    monkeypatch.setattr(dyn, "id", lambda _obj: 7, raising=False)  # every object "at the same address"
    qc = _two_loops_in_a_block()
    ensemble = dyn.simulate(qc)
    assert [c for c, _s in ensemble.branches] == [1]
    assert abs(abs(np.vdot(_two_loops_state(), ensemble.branches[0][1])) - 1) < 1e-12
    assert assert_state(qc, _two_loops_state(), atol=1e-9).verdict == "pass"
    wrong = _two_loops_state()[[0, 3, 2, 1]]  # ry(1.5) rx(0.9) |0> replaced by its bit flip
    assert assert_state(qc, wrong, atol=1e-9).verdict == "fail"


@pytest.mark.parametrize("seed, threshold", [(167, (700, 10, 10)), (406, (50, 2, 2)), (406, (1, 1, 1))])
def test_random_circuits_do_not_depend_on_the_garbage_collector(seed, threshold):
    """The two circuits (and collector settings) with which the id() reuse above was reproduced."""
    import gc

    import dynref
    from test_dynamic_sim import random_dynamic_circuit

    from qassert.core import _dynamic as dyn

    qc = random_dynamic_circuit(seed)
    expected = dynref.run(qc)
    old = gc.get_threshold()
    gc.set_threshold(*threshold)
    try:
        ensemble = dyn.simulate(qc)
    finally:
        gc.set_threshold(*old)
    assert dynref.distance(dynref.from_branches(ensemble), expected) < 1e-9


def test_opaque_parameters_are_compared_by_identity_not_by_id():
    from qassert.core.equiv import _Same

    a, b = object(), object()
    assert _Same(a) == _Same(a) and _Same(a) != _Same(b)
    assert hash(_Same(a)) == hash(_Same(a))
    key = _Same(object())  # the wrapper keeps its object, so the address cannot be handed out again
    assert all(_Same(object()) != key for _ in range(100))
