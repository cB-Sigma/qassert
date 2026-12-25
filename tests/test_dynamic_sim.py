"""The dynamic-circuit simulator: differential tests against an independent reference
(tests/dynref.py, density matrices built with qiskit.quantum_info.Operator) and
hand-derived cases for classical semantics, limits and merging."""

from __future__ import annotations

import math

import numpy as np
import pytest
from qiskit import ClassicalRegister, QuantumCircuit, QuantumRegister
from qiskit.circuit import Parameter
from qiskit.circuit.classical import expr, types

import dynref
from qassert.core import _dynamic as dyn


# --------------------------------------------------------------------------- random dynamic circuits


def _gate(rng, qc, qubits):
    kind = rng.integers(0, 9)
    q = int(rng.choice(qubits))
    others = [x for x in qubits if x != q]
    if kind == 0:
        qc.h(q)
    elif kind == 1:
        qc.x(q)
    elif kind == 2:
        qc.t(q)
    elif kind == 3:
        qc.rx(float(rng.uniform(0, 2 * math.pi)), q)
    elif kind == 4:
        qc.ry(float(rng.uniform(0, 2 * math.pi)), q)
    elif kind == 5:
        qc.s(q)
    elif kind == 6 and others:
        qc.cx(q, int(rng.choice(others)))
    elif kind == 7 and others:
        qc.cz(q, int(rng.choice(others)))
    elif kind == 8 and len(others) >= 2:
        a, b = rng.choice(others, size=2, replace=False)
        qc.ccx(q, int(a), int(b))
    else:
        qc.sx(q)


def _condition(rng, qc, creg):
    kind = rng.integers(0, 7)
    bit = creg[int(rng.integers(0, len(creg)))]
    if kind == 0:
        return (bit, int(rng.integers(0, 2)))
    if kind == 1:
        return (creg, int(rng.integers(0, 2 ** len(creg))))
    if kind == 2:
        return expr.logic_not(bit)
    if kind == 3:
        other = creg[int(rng.integers(0, len(creg)))]
        return expr.logic_or(bit, expr.logic_not(other))
    if kind == 4:
        return expr.less(creg, int(rng.integers(1, 2 ** len(creg))))
    if kind == 5:
        return expr.equal(expr.bit_and(creg, int(rng.integers(0, 2 ** len(creg)))), int(rng.integers(0, 2)))
    other = creg[int(rng.integers(0, len(creg)))]
    return expr.bit_xor(bit, other)


def _block(rng, qc, qubits, creg, depth):
    for _ in range(int(rng.integers(1, 4))):
        _statement(rng, qc, qubits, creg, depth)


def _statement(rng, qc, qubits, creg, depth):
    kind = rng.integers(0, 14) if depth < 2 else rng.integers(0, 8)
    if kind <= 4:
        _gate(rng, qc, qubits)
    elif kind <= 6:
        qc.measure(int(rng.choice(qubits)), creg[int(rng.integers(0, len(creg)))])
    elif kind == 7:
        qc.reset(int(rng.choice(qubits)))
    elif kind in (8, 9):
        if rng.integers(0, 2):
            with qc.if_test(_condition(rng, qc, creg)):
                _block(rng, qc, qubits, creg, depth + 1)
        else:
            with qc.if_test(_condition(rng, qc, creg)) as else_:
                _block(rng, qc, qubits, creg, depth + 1)
            with else_:
                _block(rng, qc, qubits, creg, depth + 1)
    elif kind == 10:
        values = list(range(2 ** len(creg)))
        rng.shuffle(values)
        with qc.switch(creg) as case:
            with case(int(values[0])):
                _block(rng, qc, qubits, creg, depth + 1)
            if len(values) > 2:
                with case(int(values[1]), int(values[2])):
                    _block(rng, qc, qubits, creg, depth + 1)
            if rng.integers(0, 2):
                with case(case.DEFAULT):
                    _block(rng, qc, qubits, creg, depth + 1)
    elif kind == 11:
        # repeat until the measured bit is 0: terminates with probability 1 (each round is a fresh coin)
        q = int(rng.choice(qubits))
        bit = creg[int(rng.integers(0, len(creg)))]
        qc.h(q)
        qc.measure(q, bit)
        with qc.while_loop((bit, 1)):
            _gate(rng, qc, [x for x in qubits if x != q] or qubits)
            qc.reset(q)
            qc.h(q)
            qc.measure(q, bit)
    elif kind == 12:
        with qc.for_loop(range(int(rng.integers(1, 4)))) as i:
            qc.rz(i * 0.37 + 0.1, int(rng.choice(qubits)))
            _statement(rng, qc, qubits, creg, depth + 1)
            if rng.integers(0, 2):
                with qc.if_test((creg[0], 1)):
                    if rng.integers(0, 2):
                        qc.break_loop()
                    else:
                        qc.continue_loop()
                _gate(rng, qc, qubits)
    else:
        bit = creg[int(rng.integers(0, len(creg)))]
        qc.store(bit, _condition_expr(rng, creg))


def _condition_expr(rng, creg):
    a = creg[int(rng.integers(0, len(creg)))]
    b = creg[int(rng.integers(0, len(creg)))]
    return [expr.logic_not(a), expr.bit_xor(a, b), expr.logic_and(a, expr.logic_not(b)), expr.lift(a)][
        int(rng.integers(0, 4))
    ]


def random_dynamic_circuit(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 5))
    m = int(rng.integers(1, 4))
    q = QuantumRegister(n, "q")
    c = ClassicalRegister(m, "c")
    qc = QuantumCircuit(q, c)
    qubits = list(range(n))
    for _ in range(int(rng.integers(4, 11))):
        _statement(rng, qc, qubits, c, 0)
    return qc


@pytest.mark.parametrize("chunk", range(12))
def test_random_dynamic_circuits_match_the_reference(chunk):
    """240 random circuits: branch enumeration == qassert density mode == independent reference."""
    for seed in range(chunk * 20, chunk * 20 + 20):
        qc = random_dynamic_circuit(seed)
        expected = dynref.run(qc)
        branches = dyn.simulate(qc)
        assert dynref.distance(dynref.from_branches(branches), expected) < 1e-9, seed
        dense = dyn.simulate(qc, density=True)
        assert dense.density
        assert dynref.distance(dynref.from_branches(dense), expected) < 1e-9, seed
        # forcing the fallback (tiny branch limit) must give the same ensemble
        forced = dyn.simulate(qc, max_branches=1)
        assert dynref.distance(dynref.from_branches(forced), expected) < 1e-9, seed
        assert abs(branches.total_probability() - 1) < 1e-9
        assert branches.slack < 1e-11


def test_random_circuits_do_exercise_control_flow():
    names = set()
    multi = 0
    for seed in range(240):
        qc = random_dynamic_circuit(seed)
        names.update(inst.operation.name for inst in qc.data)
        multi += len(dyn.simulate(qc).branches) > 1
    assert {"measure", "reset", "if_else", "switch_case", "while_loop", "for_loop", "store"} <= names
    assert multi > 100


def test_random_initial_states_match_the_reference():
    rng = np.random.default_rng(7)
    for seed in range(300, 330):
        qc = random_dynamic_circuit(seed)
        n = qc.num_qubits
        psi = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        psi /= np.linalg.norm(psi)
        expected = dynref.run(qc, np.outer(psi, psi.conj()))
        got = dynref.from_branches(dyn.simulate(qc, initial=psi))
        assert dynref.distance(got, expected) < 1e-9, seed


def test_qubit_map_relabels_wires():
    qc = QuantumCircuit(2, 1)
    qc.x(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.h(1)
    # circuit qubit 0 -> wire 2, circuit qubit 1 -> wire 0, wire 1 idle
    out = dyn.simulate(qc, qubit_map=[2, 0], num_wires=3)
    assert [c for c, _s in out.branches] == [1]
    state = out.branches[0][1]
    expected = np.zeros(8, dtype=complex)
    expected[0b100] = expected[0b101] = 1 / math.sqrt(2)  # wire 2 = |1>, wire 0 = |+>
    assert np.allclose(state, expected)


# --------------------------------------------------------------------------- hand-derived semantics


def probabilities(ensemble):
    out = {}
    for clbits, state in ensemble.branches:
        out[clbits] = out.get(clbits, 0.0) + dyn.probability(state)
    return out


def test_measurement_splits_with_born_weights_and_collapses():
    qc = QuantumCircuit(1, 1)
    qc.ry(2 * math.asin(math.sqrt(0.3)), 0)  # P(1) = 0.3
    qc.measure(0, 0)
    qc.h(0)
    qc.h(0)
    out = dyn.simulate(qc)
    assert probabilities(out) == pytest.approx({0: 0.7, 1: 0.3})
    by = dict(out.branches)
    assert np.allclose(np.abs(by[0]), [math.sqrt(0.7), 0])
    assert np.allclose(np.abs(by[1]), [0, math.sqrt(0.3)])


def test_reset_is_measure_then_flip_and_merges_equal_branches():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.reset(0)
    out = dyn.simulate(qc)
    # q0 = |0>; q1 is |0> or |1> with probability 1/2 each: two distinct pure branches, no classical record
    assert [c for c, _s in out.branches] == [0, 0]
    rho = sum(np.outer(s, s.conj()) for _c, s in out.branches)
    assert np.allclose(rho, np.diag([0.5, 0, 0.5, 0]))  # index = q1 q0
    # resetting a product state gives ONE branch (both outcomes lead to the same state and are merged)
    qc2 = QuantumCircuit(2)
    qc2.h(0)
    qc2.h(1)
    qc2.reset(0)
    out2 = dyn.simulate(qc2)
    assert len(out2.branches) == 1
    assert np.allclose(np.abs(out2.branches[0][1]), [math.sqrt(0.5), 0, math.sqrt(0.5), 0])
    assert out2.merge_error < 1e-14


def test_merging_keeps_branch_count_bounded_in_a_long_loop():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.h(0)
        qc.measure(0, 0)
    out = dyn.simulate(qc)
    assert len(out.branches) == 1 and out.branches[0][0] == 1
    assert dyn.probability(out.branches[0][1]) == pytest.approx(1.0, abs=1e-12)
    assert 30 < out.loop_iterations <= dyn.MAX_LOOP_ITERATIONS
    assert out.slack < 1e-12


def test_while_loop_that_never_exits_is_reported_not_guessed():
    qc = QuantumCircuit(1, 1)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.x(0)
    with pytest.raises(dyn.LoopNotTerminated) as info:
        dyn.simulate(qc)
    assert info.value.remaining == pytest.approx(1.0)
    assert info.value.index == 0


def test_slowly_decaying_loop_is_inconclusive_at_the_bound():
    # stays in the loop with probability cos^2(0.01) ~ 0.9999 per round: 0.9999**1000 ~ 0.905
    qc = QuantumCircuit(1, 1)
    with qc.while_loop((qc.clbits[0], 0)):
        qc.reset(0)
        qc.ry(0.02, 0)
        qc.measure(0, 0)
    with pytest.raises(dyn.LoopNotTerminated) as info:
        dyn.simulate(qc)
    assert info.value.remaining == pytest.approx(math.cos(0.01) ** (2 * dyn.MAX_LOOP_ITERATIONS), rel=1e-6)


def test_for_loop_binds_its_parameter_and_break_continue_work():
    qc = QuantumCircuit(1, 1)
    with qc.for_loop(range(1, 4)) as i:
        qc.rx(i * math.pi / 6, 0)  # pi/6 + 2pi/6 + 3pi/6 = pi
    out = dyn.simulate(qc)
    assert np.allclose(np.abs(out.branches[0][1]), [0, 1])

    # break after the first iteration: only one X is applied although the loop has three iterations
    qc = QuantumCircuit(2, 1)
    qc.x(1)
    qc.measure(1, 0)
    with qc.for_loop(range(3)):
        qc.x(0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.break_loop()
        qc.x(0)
    out = dyn.simulate(qc)
    assert np.allclose(np.abs(out.branches[0][1]), [0, 0, 0, 1])  # q1 = 1, q0 = 1

    # continue skips the second X in every iteration: three X in total -> |1>
    qc = QuantumCircuit(2, 1)
    qc.x(1)
    qc.measure(1, 0)
    with qc.for_loop(range(3)):
        qc.x(0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.continue_loop()
        qc.x(0)
    out = dyn.simulate(qc)
    assert np.allclose(np.abs(out.branches[0][1]), [0, 0, 0, 1])


def test_switch_picks_the_matching_case_then_default_then_nothing():
    def build(value, with_default):
        q = QuantumRegister(3)
        c = ClassicalRegister(2, "c")
        qc = QuantumCircuit(q, c)
        if value & 1:
            qc.x(0)
        if value & 2:
            qc.x(1)
        qc.measure([0, 1], [0, 1])
        with qc.switch(c) as case:
            with case(1, 2):
                qc.x(2)
            if with_default:
                with case(case.DEFAULT):
                    qc.h(2)
        return qc

    for value, with_default, expected in [
        (1, True, [0, 1]),
        (2, True, [0, 1]),
        (0, True, [math.sqrt(0.5)] * 2),
        (3, True, [math.sqrt(0.5)] * 2),
        (3, False, [1, 0]),
        (2, False, [0, 1]),
    ]:
        out = dyn.simulate(build(value, with_default))
        assert len(out.branches) == 1 and out.branches[0][0] == value
        q2 = np.abs(out.branches[0][1].reshape(2, 4)).sum(axis=1)  # amplitude magnitudes of qubit 2
        assert np.allclose(q2, expected), (value, with_default)


def test_register_conditions_use_the_register_value_not_one_bit():
    q = QuantumRegister(3)
    c = ClassicalRegister(2, "c")
    for value in range(4):
        qc = QuantumCircuit(q, c)
        if value & 1:
            qc.x(0)
        if value & 2:
            qc.x(1)
        qc.measure([0, 1], [0, 1])
        with qc.if_test((c, 2)):  # c[1] = 1 and c[0] = 0
            qc.x(2)
        out = dyn.simulate(qc)
        flipped = abs(out.branches[0][1][value | 4]) > 0.5
        assert flipped == (value == 2)


def test_measuring_twice_into_one_classical_bit_keeps_the_last_result():
    qc = QuantumCircuit(3, 1)
    qc.x(0)
    qc.measure(0, 0)  # c0 = 1
    qc.measure(1, 0)  # overwritten: c0 = 0
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(2)
    out = dyn.simulate(qc)
    assert len(out.branches) == 1 and out.branches[0][0] == 0
    assert abs(out.branches[0][1][0b001]) == pytest.approx(1.0)  # q2 not flipped


def _evaluate(node, bits=0, registers=None):
    machine = dyn._ClassicalMachine()
    scope = dyn._Scope({}, registers or {})
    return machine.evaluate(node, scope, (bits, ()))


def test_classical_expression_semantics():
    c = ClassicalRegister(3, "c")
    clmap = {bit: i for i, bit in enumerate(c)}
    reg = expr.lift(c)
    u3 = types.Uint(3)
    cases = [
        (reg, 0b101, 5),
        (expr.lift(c[0]), 0b101, True),
        (expr.lift(c[1]), 0b101, False),
        (expr.bit_and(reg, 3), 0b101, 1),
        (expr.bit_or(reg, 2), 0b101, 7),
        (expr.bit_xor(reg, 7), 0b101, 2),
        (expr.bit_not(reg), 0b101, 2),  # 3-bit complement
        (expr.bit_not(c[0]), 0b101, False),
        (expr.logic_not(reg), 0b000, True),  # register cast to Bool: non-zero is true
        (expr.logic_not(reg), 0b100, False),
        (expr.logic_and(c[0], c[2]), 0b101, True),
        (expr.logic_or(c[1], c[1]), 0b101, False),
        (expr.equal(reg, 5), 0b101, True),
        (expr.not_equal(reg, 5), 0b101, False),
        (expr.less(reg, 5), 0b101, False),
        (expr.less_equal(reg, 5), 0b101, True),
        (expr.greater(reg, 4), 0b101, True),
        (expr.greater_equal(reg, 6), 0b101, False),
        (expr.shift_left(reg, 1), 0b101, 0b010),  # 1010 truncated to 3 bits
        (expr.shift_right(reg, 2), 0b101, 1),
        (expr.index(reg, 2), 0b101, True),
        (expr.index(reg, 1), 0b101, False),
        (expr.add(reg, expr.lift(5, u3)), 0b101, 2),  # 10 mod 8
        (expr.sub(reg, expr.lift(6, u3)), 0b101, 7),  # -1 mod 8
        (expr.mul(reg, expr.lift(3, u3)), 0b101, 7),  # 15 mod 8
        (expr.div(reg, expr.lift(2, u3)), 0b101, 2),
        (expr.cast(reg, types.Bool()), 0b010, True),
        (expr.cast(expr.lift(c[2]), types.Uint(4)), 0b100, 1),
    ]
    for node, bits, expected in cases:
        value = _evaluate(node, bits, clmap)
        assert value == expected and type(value) is type(expected), (node, value, expected)
    with pytest.raises(dyn.DynamicUnsupported):
        _evaluate(expr.div(reg, expr.lift(0, u3)), 0b101, clmap)


def test_variables_store_and_scope():
    qc = QuantumCircuit(2, 2)
    count = qc.add_var("count", expr.lift(0, types.Uint(2)))
    with qc.for_loop(range(5)):
        qc.store(count, expr.add(count, expr.lift(1, types.Uint(2))))  # 5 mod 4 = 1
    with qc.if_test(expr.equal(count, 1)):
        qc.x(0)
    with qc.if_test(expr.equal(count, 3)):
        qc.x(1)
    qc.store(qc.cregs[0], expr.lift(2, types.Uint(2)))  # c1 = 1, c0 = 0
    out = dyn.simulate(qc)
    assert len(out.branches) == 1 and out.branches[0][0] == 0b10
    assert abs(out.branches[0][1][0b01]) == pytest.approx(1.0)

    # a variable declared inside a block is forgotten at its end, so equal states merge again
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test(expr.lift(True)):
        flag = qc.add_var("flag", expr.lift(qc.clbits[0]))
        with qc.if_test(flag):
            qc.x(0)
    qc.measure(0, 0)
    qc.h(0)
    out = dyn.simulate(qc)
    assert len(out.branches) == 1 and out.branches[0][0] == 0


def test_unsupported_constructs_raise_instead_of_guessing():
    qc = QuantumCircuit(1, 1)
    a = qc.add_input("a", types.Bool())
    with qc.if_test(a):
        qc.x(0)
    with pytest.raises(dyn.DynamicUnsupported, match="input variables"):
        dyn.simulate(qc)

    qc = QuantumCircuit(1, 1)
    v = qc.add_uninitialized_var(expr.Var.new("v", types.Bool())) if hasattr(qc, "add_uninitialized_var") else None
    if v is None:
        v = next(iter(qc.iter_declared_vars()))
    with qc.if_test(v):
        qc.x(0)
    with pytest.raises(dyn.DynamicUnsupported, match="before it is given a value"):
        dyn.simulate(qc)


def test_composite_instructions_with_measurement_and_initialize_run_through_their_definition():
    inner = QuantumCircuit(2, 1, name="meas_reset")
    inner.cx(0, 1)
    inner.measure(0, 0)
    inner.reset(0)
    qc = QuantumCircuit(3, 2)
    qc.x(2)
    qc.append(inner.to_instruction(), [2, 0], [1])  # q0 ^= q2, measure q2 -> c1, reset q2
    qc.initialize([0, 1], 1)  # reset q1 then put it in |1>
    out = dyn.simulate(qc)
    assert len(out.branches) == 1 and out.branches[0][0] == 0b10
    assert abs(out.branches[0][1][0b011]) == pytest.approx(1.0)  # q2 = 0, q1 = 1, q0 = 1


def test_trailing_measurement_rule():
    qc = QuantumCircuit(3, 3)
    qc.h(0)
    qc.measure(0, 0)  # read by the condition below: not final
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(1)
    qc.measure(1, 1)  # final
    qc.h(2)  # a gate on another qubit after a final measurement is fine
    qc.measure(2, 2)  # final
    assert dyn.trailing_measurements(qc) == {3: (1, 1), 5: (2, 2)}

    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    qc.x(0)  # the qubit is used again: mid-circuit
    qc.measure(1, 1)
    qc.reset(0)
    assert dyn.trailing_measurements(qc) == {2: (1, 1)}

    qc = QuantumCircuit(2, 2)
    qc.measure(0, 0)
    qc.store(qc.clbits[1], expr.lift(qc.clbits[0]))  # a classical read without clbit arguments
    assert dyn.trailing_measurements(qc) == {}


# --------------------------------------------------------------------------- limits


def test_too_many_branches_falls_back_to_density_matrices_up_to_ten_qubits():
    # 13 recorded coin flips on one qubit: 8192 classical outcomes > MAX_BRANCHES
    qc = QuantumCircuit(1, 13)
    for i in range(13):
        qc.h(0)
        qc.measure(0, i)
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(0)
    out = dyn.simulate(qc)
    assert out.density and len(out.branches) == 2**13
    assert all(dyn.probability(s) == pytest.approx(2**-13) for _c, s in out.branches)


def test_too_many_branches_on_a_wide_circuit_is_too_large():
    qc = QuantumCircuit(13, 13)
    qc.h(range(13))
    qc.measure(range(13), range(13))
    with qc.if_test((qc.clbits[0], 1)):
        qc.x(0)
    with pytest.raises(dyn.DynamicTooLarge):
        dyn.simulate(qc)


def test_resets_of_entangled_qubits_use_the_density_fallback_without_a_classical_record():
    # every round entangles the data qubit with a fresh |+> and resets the helper: the number of
    # distinct pure branches doubles each round, but there is only one classical state
    qc = QuantumCircuit(2)
    rng = np.random.default_rng(3)
    qc.ry(0.9, 0)
    for _ in range(10):
        qc.h(1)
        qc.crx(float(rng.uniform(0.3, 1.2)), 1, 0)  # with probability 1/2 the data qubit is rotated
        qc.rz(float(rng.uniform(0.3, 1.2)), 0)
        qc.reset(1)
    assert len(dyn.simulate(qc).branches) == 2**10
    out = dyn.simulate(qc, max_branches=64)
    assert out.density and len(out.branches) == 1
    expected = dynref.run(qc)
    assert dynref.distance(dynref.from_branches(out), expected) < 1e-9


def test_half_trace_norm_matches_dense_eigenvalues():
    rng = np.random.default_rng(11)
    for dim, ra, rb in [(8, 1, 1), (16, 2, 3), (16, 9, 9), (32, 3, 1)]:
        a = rng.normal(size=(dim, ra)) + 1j * rng.normal(size=(dim, ra))
        b = rng.normal(size=(dim, rb)) + 1j * rng.normal(size=(dim, rb))
        dense = a @ a.conj().T - b @ b.conj().T
        expected = 0.5 * np.abs(np.linalg.eigvalsh(dense)).sum()
        assert dyn.half_trace_norm(("factor", a), ("factor", b)) == pytest.approx(expected, rel=1e-10)
        assert dyn.half_trace_norm(("dense", a @ a.conj().T), ("factor", b)) == pytest.approx(expected, rel=1e-10)
    v = rng.normal(size=(64, 1)) + 0j
    v /= np.linalg.norm(v)
    w = v + 1e-9 * rng.normal(size=(64, 1))
    w /= np.linalg.norm(w)
    exact = math.sqrt(max(0.0, 1 - abs(np.vdot(v, w)) ** 2))
    got = dyn.half_trace_norm(("factor", v), ("factor", w))
    assert got == pytest.approx(np.linalg.norm(w - v * np.vdot(v, w)), rel=1e-6)  # ~1e-9, resolved without cancellation
    assert abs(got - exact) < 1e-7
    assert dyn.half_trace_norm(("factor", v), ("factor", np.exp(0.3j) * v)) < 1e-15  # global phase is nothing
    assert dyn.half_trace_norm(None, ("factor", v)) == pytest.approx(0.5)
