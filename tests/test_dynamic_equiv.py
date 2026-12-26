"""equiv on dynamic circuits (quantum instruments). Expectations are derived by hand or taken
from qiskit.quantum_info (Choi, SuperOp, Kraus) and the independent reference in tests/dynref.py."""

from __future__ import annotations

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Choi, Kraus, SuperOp, partial_trace, DensityMatrix
from qiskit.transpiler import CouplingMap

import dynref
from qassert.core import _dynamic as dyn
from qassert.core import _dynequiv
from qassert.core.equiv import equiv
from test_dynamic_sim import random_dynamic_circuit
from test_dynamic_states import bit_flip, teleport


def codes(result):
    return [f.code for f in result.findings]


def finding(result, code):
    return next(f for f in result.findings if f.code == code)


# --------------------------------------------------------------------------- the Choi construction


def my_choi_blocks(qc):
    n = qc.num_qubits
    ensemble = dyn.simulate(qc, num_wires=2 * n, initial=_dynequiv._choi_input(n, list(range(n))))
    return dynref.from_branches(ensemble)


def reference_choi_blocks(qc):
    """J_c = 1/d sum_ij |i><j| (x) E_c(|i><j|), index = reference * d + system, from the reference simulator."""
    n = qc.num_qubits
    d = 2**n
    blocks: dict[int, np.ndarray] = {}
    for i in range(d):
        for j in range(d):
            unit = np.zeros((d, d), dtype=complex)
            unit[i, j] = 1.0
            for c, out in dynref.run(qc, unit).items():
                block = blocks.setdefault(c, np.zeros((d * d, d * d), dtype=complex))
                block[i * d : (i + 1) * d, j * d : (j + 1) * d] += out / d
    return blocks


def test_choi_state_of_circuits_with_resets_equals_qiskits_choi():
    rng = np.random.default_rng(5)
    for _ in range(12):
        n = int(rng.integers(1, 4))
        qc = QuantumCircuit(n)
        for _ in range(8):
            kind = rng.integers(0, 5)
            q = int(rng.integers(0, n))
            if kind == 0:
                qc.h(q)
            elif kind == 1:
                qc.rx(float(rng.uniform(0, 6)), q)
            elif kind == 2:
                qc.t(q)
            elif kind == 3 and n > 1:
                qc.cx(q, (q + 1) % n)
            else:
                qc.reset(q)
        blocks = my_choi_blocks(qc)
        assert list(blocks) == [0]
        assert np.abs(blocks[0] - Choi(qc).data / 2**n).max() < 1e-12


@pytest.mark.parametrize("chunk", range(3))
def test_instrument_choi_blocks_match_the_reference(chunk):
    done = 0
    seed = 600 + 100 * chunk
    while done < 12:
        qc = random_dynamic_circuit(seed)
        seed += 1
        if qc.num_qubits > 2:
            continue
        assert dynref.distance(my_choi_blocks(qc), reference_choi_blocks(qc)) < 1e-9, seed
        done += 1


def reference_distance(a, b):
    ja, jb = reference_choi_blocks(a), reference_choi_blocks(b)
    total = 0.0
    for key in set(ja) | set(jb):
        diff = ja.get(key, 0) - jb.get(key, 0)
        total += 0.5 * np.abs(np.linalg.eigvalsh((diff + diff.conj().T) / 2)).sum()
    return total


def test_choi_trace_distance_and_verdict_match_the_reference_on_random_pairs():
    rng = np.random.default_rng(9)
    done = failed = 0
    seed = 900
    while done < 30:
        a = random_dynamic_circuit(seed)
        seed += 1
        if a.num_qubits > 2:
            continue
        b = a.copy()
        change = int(rng.integers(0, 4))
        q = int(rng.integers(0, a.num_qubits))
        if change == 0:
            b.rx(float(rng.uniform(0.2, 2.0)), q)
        elif change == 1:
            b.measure(q, int(rng.integers(0, a.num_clbits)))
        elif change == 2:
            b.reset(q)
        else:
            b.rz(float(rng.uniform(0.2, 2.0)), q)
        expected = reference_distance(a, b)
        result = equiv(a, b)
        assert result.metrics["choi_trace_distance"] == pytest.approx(expected, abs=1e-9), seed
        assert result.verdict == ("fail" if expected > 1e-7 else "pass"), seed
        failed += result.verdict == "fail"
        assert equiv(a, a.copy()).verdict == "pass", seed
        done += 1
    assert 5 < failed < 30  # some appended operations are invisible (e.g. rz or a measurement after a measurement)


# --------------------------------------------------------------------------- hand-derived equivalences


def test_deferred_measurement_principle():
    # measure-then-classically-controlled X  ==  CNOT-then-measure, as instruments on every input
    a = QuantumCircuit(2, 1)
    a.measure(0, 0)
    with a.if_test((a.clbits[0], 1)):
        a.x(1)
    b = QuantumCircuit(2, 1)
    b.cx(0, 1)
    b.measure(0, 0)
    result = equiv(a, b)
    assert result.verdict == "pass" and result.confidence == "exact"
    assert result.details["compare"] == "instrument"
    assert result.metrics["diamond_distance_upper_bound"] < 1e-12
    # with the roles of the qubits exchanged in b they differ
    c = QuantumCircuit(2, 1)
    c.cx(1, 0)
    c.measure(0, 0)
    assert equiv(a, c).verdict == "fail"

    # controlled-Z version, and a conditional on the value 0
    a = QuantumCircuit(2, 1)
    a.h(0)
    a.measure(0, 0)
    with a.if_test((a.clbits[0], 0)):
        a.z(1)
    b = QuantumCircuit(2, 1)
    b.h(0)
    b.x(0)
    b.cz(0, 1)
    b.x(0)
    b.measure(0, 0)
    assert equiv(a, b).verdict == "pass"


def test_teleportation_is_a_swap_onto_the_target_qubit():
    swap = QuantumCircuit(3)
    swap.swap(0, 2)
    tele = teleport(prepare=False)
    result = equiv(tele, swap, input_qubits=[0], output_qubits=[2], output_clbits=[])
    assert result.verdict == "pass"
    assert result.details["input_qubits"] == [0] and result.details["output_qubits"] == [2]
    # identity wire from qubit 0 to qubit 2, written as a 3-qubit circuit with two CNOT-swaps
    wire = QuantumCircuit(3)
    wire.cx(0, 2)
    wire.cx(2, 0)
    wire.cx(0, 2)
    assert equiv(tele, wire, input_qubits=[0], output_qubits=[2], output_clbits=[]).verdict == "pass"

    # the classical record differs (teleportation produces two uniformly random bits)
    with_bits = equiv(tele, swap, input_qubits=[0], output_qubits=[2])
    assert with_bits.verdict == "fail" and codes(with_bits) == ["QA207", "QA208"]
    rows = {row["clbits"]: row for row in finding(with_bits, "QA207").data["outcomes"]}
    assert rows["00"]["probability_a"] == pytest.approx(0.25) and rows["00"]["probability_b"] == pytest.approx(1.0)
    assert with_bits.metrics["choi_trace_distance"] == pytest.approx(0.75)

    # all inputs arbitrary: the Bell pair is only correct when qubits 1 and 2 start in |0>
    assert equiv(tele, swap, output_qubits=[2], output_clbits=[]).verdict == "fail"
    # and the measured qubits do not end like a swap's
    assert equiv(tele, swap, input_qubits=[0], output_clbits=[]).verdict == "fail"


def test_teleportation_bugs_are_not_equivalent_to_a_swap():
    swap = QuantumCircuit(3)
    swap.swap(0, 2)
    options = dict(input_qubits=[0], output_qubits=[2], output_clbits=[])
    for broken in (
        teleport(prepare=False, x_on=None, z_on=None),  # no corrections: fully depolarising
        teleport(prepare=False, z_on=None),  # missing Z: dephasing
        teleport(prepare=False, x_on=("c1", 0)),  # wrong condition value: an extra X
        teleport(prepare=False, x_on=("c0", 1), z_on=("c1", 1)),  # swapped classical bits
    ):
        result = equiv(broken, swap, **options)
        assert result.verdict == "fail" and codes(result)[0] == "QA207"
        cex = finding(result, "QA207").data["counterexample"]
        assert cex["separates_outputs"] is True and cex["distance"] > 0.4

    # exact numbers: without corrections the channel on qubit 2 is the completely depolarising one,
    # whose normalised Choi state I/4 is at trace distance 3/4 from the identity channel's
    none = equiv(teleport(prepare=False, x_on=None, z_on=None), swap, **options)
    assert none.metrics["choi_trace_distance"] == pytest.approx(0.75)
    # missing Z: the dephasing channel rho -> (rho + Z rho Z)/2, Choi distance 1/2
    no_z = equiv(teleport(prepare=False, z_on=None), swap, **options)
    assert no_z.metrics["choi_trace_distance"] == pytest.approx(0.5)
    # an extra X is a unitary channel orthogonal to the identity: distance 1
    extra_x = equiv(teleport(prepare=False, x_on=("c1", 0)), swap, **options)
    assert extra_x.metrics["choi_trace_distance"] == pytest.approx(1.0)


def test_teleportation_channel_matches_qiskit_superop():
    # channel from qubit 0 to qubit 2 with the classical bits traced out, from qiskit's Kraus/SuperOp algebra
    def channel_choi(x_bit, z_bit):
        # Kraus operators of the corrected teleportation: sum over outcomes of (correction * X^m1 Z^m0) / 2
        x = np.array([[0, 1], [1, 0]], dtype=complex)
        z = np.diag([1, -1]).astype(complex)
        ops = []
        for m0 in (0, 1):
            for m1 in (0, 1):
                bob = np.linalg.matrix_power(x, m1) @ np.linalg.matrix_power(z, m0)
                fix = np.linalg.matrix_power(z, m0 if z_bit == "c0" else m1) @ np.linalg.matrix_power(
                    x, m1 if x_bit == "c1" else m0
                )
                ops.append(0.5 * fix @ bob)
        return Choi(Kraus(ops)).data / 2

    for x_bit, z_bit in (("c1", "c0"), ("c0", "c1")):
        tele = teleport(prepare=False, x_on=(x_bit, 1), z_on=(z_bit, 1))
        ensemble = dyn.simulate(tele, num_wires=4, initial=_dynequiv._choi_input(3, [0]))
        # reduce to (qubit 2, reference): index = reference * 2 + qubit 2
        mine = sum(dyn.group_density([s], [2, 3], 4, False) for _c, s in ensemble.branches)
        assert np.abs(mine - channel_choi(x_bit, z_bit)).max() < 1e-12
    assert np.abs(channel_choi("c1", "c0") - Choi(SuperOp(np.eye(4))).data / 2).max() < 1e-12


def test_reset_equals_measure_and_flip_up_to_the_classical_record():
    a = QuantumCircuit(1)
    a.reset(0)
    b = QuantumCircuit(1, 1)
    b.measure(0, 0)
    with b.if_test((b.clbits[0], 1)):
        b.x(0)
    assert equiv(a, b, output_clbits=[]).verdict == "pass"
    result = equiv(a, b)
    assert result.verdict == "fail" and codes(result) == ["QA207", "QA208"]
    assert result.metrics["choi_trace_distance"] == pytest.approx(0.5)  # b reports 1 half of the time
    # reset is not the identity, and not an X
    assert equiv(a, QuantumCircuit(1)).verdict == "fail"
    assert equiv(a, a.copy()).verdict == "pass"
    x = QuantumCircuit(1)
    x.x(0)
    assert equiv(a, x).verdict == "fail"
    # starting from |0> (no arbitrary input) reset does nothing
    assert equiv(a, QuantumCircuit(1), input_qubits=[]).verdict == "pass"


def test_phases_conditioned_on_the_outcome_are_not_observable():
    a = QuantumCircuit(1, 1)
    a.measure(0, 0)
    b = QuantumCircuit(1, 1)
    b.z(0)  # a diagonal gate before a measurement changes nothing
    b.measure(0, 0)
    b.z(0)  # after it, the post-measurement state |m> only gets a phase (-1)^m
    assert equiv(a, b).verdict == "pass"
    c = QuantumCircuit(1, 1)
    c.measure(0, 0)
    c.h(0)
    assert equiv(a, c).verdict == "fail"
    # a measurement whose result is discarded is still not the identity (it dephases)
    dephase = equiv(a, QuantumCircuit(1, 1), output_clbits=[])
    assert dephase.verdict == "fail"
    assert dephase.metrics["choi_trace_distance"] == pytest.approx(0.5)
    # ... unless only classical outcomes on computational-basis statistics are compared from |0>
    assert equiv(a, QuantumCircuit(1, 1), input_qubits=[]).verdict == "pass"


def test_swapped_classical_bits_are_diagnosed():
    a = QuantumCircuit(2, 2)
    a.h(0)
    a.measure(0, 0)
    a.measure(1, 1)
    with a.if_test((a.clbits[0], 1)):
        a.x(1)
    b = QuantumCircuit(2, 2)
    b.h(0)
    b.measure(0, 1)
    b.measure(1, 0)
    with b.if_test((b.clbits[1], 1)):
        b.x(1)
    result = equiv(a, b)
    assert result.verdict == "fail"
    assert codes(result) == ["QA207", "QA208", "QA205"]
    assert finding(result, "QA205").data["clbit_b_to_clbit_a"] == {0: 1, 1: 0}
    assert equiv(a, b, output_clbits=[]).verdict == "pass"


def test_wrong_condition_value_and_wrong_correction_fail():
    a = QuantumCircuit(2, 1)
    a.h(0)
    a.measure(0, 0)
    with a.if_test((a.clbits[0], 1)):
        a.x(1)
    wrong_value = QuantumCircuit(2, 1)
    wrong_value.h(0)
    wrong_value.measure(0, 0)
    with wrong_value.if_test((wrong_value.clbits[0], 0)):
        wrong_value.x(1)
    wrong_gate = QuantumCircuit(2, 1)
    wrong_gate.h(0)
    wrong_gate.measure(0, 0)
    with wrong_gate.if_test((wrong_gate.clbits[0], 1)):
        wrong_gate.y(1)  # Y = iXZ: differs from X by a Z, visible on superposition inputs only
    result = equiv(a, wrong_value)
    assert result.verdict == "fail" and "QA208" not in codes(result)
    assert finding(result, "QA207").data["counterexample"]["separates_outputs"] is True
    result = equiv(a, wrong_gate)
    assert result.verdict == "fail"
    cex = finding(result, "QA207").data["counterexample"]
    assert cex["separates_outputs"] is True and cex["input_kind"] in ("plus", "plus_i")


def test_repeat_until_success_loop_is_equivalent_to_reset_and_flip():
    loop = QuantumCircuit(1, 1)
    loop.h(0)
    loop.measure(0, 0)
    with loop.while_loop((loop.clbits[0], 0)):
        loop.h(0)
        loop.measure(0, 0)
    direct = QuantumCircuit(1, 1)
    direct.reset(0)
    direct.x(0)
    direct.measure(0, 0)
    assert equiv(loop, direct).verdict == "pass"
    direct2 = QuantumCircuit(1, 1)
    direct2.reset(0)
    direct2.x(0)
    assert equiv(loop, direct2).verdict == "fail"  # the classical bit ends as 1 in the loop version
    assert equiv(loop, direct2, output_clbits=[]).verdict == "pass"

    forever = QuantumCircuit(1, 1)
    with forever.while_loop((forever.clbits[0], 0)):
        forever.h(0)
    result = equiv(loop, forever)
    assert result.verdict == "inconclusive" and codes(result) == ["QA905"]
    assert result.findings[0].location == {"circuit": "b", "instruction": 0}


@pytest.mark.parametrize("error", [None, 0, 1, 2])
def test_bit_flip_code_round_is_the_identity_on_the_logical_qubit(error):
    # encode, optional X error, syndrome measurement, correction, decode: identity on qubit 0
    def cycle(swap_cases=False):
        full = bit_flip(error, swap_cases=swap_cases, decode=True)
        # drop the state preparation (ry, rz at the front): the input is arbitrary
        qc = QuantumCircuit(*full.qregs, *full.cregs)
        for inst in list(full.data)[2:]:
            qc.append(inst)
        return qc

    identity = QuantumCircuit(5)
    result = equiv(cycle(), identity, input_qubits=[0], output_qubits=[0, 1, 2], output_clbits=[])
    assert result.verdict == "pass"
    broken = equiv(cycle(swap_cases=True), identity, input_qubits=[0], output_qubits=[0, 1, 2], output_clbits=[])
    assert broken.verdict == ("pass" if error in (None, 1) else "fail")


def test_static_circuits_with_instrument_options():
    cx = QuantumCircuit(2)
    cx.cx(0, 1)
    idle = QuantumCircuit(2)
    assert equiv(cx, idle).verdict == "fail"
    # with the control fixed to |0> the CNOT does nothing
    assert equiv(cx, idle, input_qubits=[1]).verdict == "pass"
    assert equiv(cx, idle, input_qubits=[0]).verdict == "fail"
    # the control's own output is unchanged as a classical bit but not as a quantum channel (it is dephased)
    result = equiv(cx, idle, output_qubits=[0])
    assert result.verdict == "fail"
    assert result.metrics["choi_trace_distance"] == pytest.approx(0.5)
    reference = Choi(Kraus([np.diag([1, 0]), np.diag([0, 1])])).data / 2  # dephasing channel
    assert 0.5 * np.abs(np.linalg.eigvalsh(reference - Choi(SuperOp(np.eye(4))).data / 2)).sum() == pytest.approx(0.5)

    # final measurements are part of the instrument: same measured circuit, different measured bit
    a = QuantumCircuit(2, 1)
    a.h(0)
    a.cx(0, 1)
    a.measure(0, 0)
    b = QuantumCircuit(2, 1)
    b.h(0)
    b.cx(0, 1)
    b.measure(1, 0)
    assert equiv(a, b, input_qubits=[]).verdict == "pass"  # from |00> both bits of a Bell pair agree
    assert equiv(a, b).verdict == "fail"  # (the unitary path reports the differing measurement map)
    assert equiv(a, b, input_qubits=[0, 1]).verdict == "fail"  # on other inputs the two qubits differ


def test_tolerance_zones():
    def circuit(angle):
        qc = QuantumCircuit(1, 1)
        qc.h(0)
        qc.measure(0, 0)
        qc.ry(angle, 0)
        return qc

    base = circuit(0.0)
    # ry(e) after the measurement moves each post-measurement state by trace distance sin(e/2)
    big = equiv(base, circuit(1e-3))
    assert big.verdict == "fail"
    assert big.metrics["choi_trace_distance"] == pytest.approx(math.sin(5e-4), rel=1e-6)
    tiny = equiv(base, circuit(1e-10))
    assert tiny.verdict == "pass"
    assert tiny.metrics["diamond_distance_upper_bound"] == pytest.approx(2 * math.sin(5e-11), rel=1e-3)
    # D = sin(0.75e-8) ~ 7.5e-9 <= atol = 1e-8 < 2 * D: neither bound settles it
    middle = equiv(base, circuit(1.5e-8))
    assert middle.verdict == "inconclusive" and codes(middle) == ["QA903"]
    assert middle.metrics["diamond_distance_lower_bound"] <= 1e-8 < middle.metrics["diamond_distance_upper_bound"]
    assert equiv(base, circuit(1.5e-8), atol=1e-6).verdict == "pass"
    assert equiv(base, circuit(1.5e-8), atol=1e-9).verdict == "fail"


def test_size_limit_and_argument_errors():
    def big(n):
        qc = QuantumCircuit(n, 1)
        qc.h(range(n))
        qc.measure(0, 0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.x(1)
        return qc

    result = equiv(big(9), big(9))
    assert result.verdict == "inconclusive" and codes(result) == ["QA902"]
    assert equiv(big(9), big(9), input_qubits=[0, 1]).verdict == "pass"

    a = big(2)
    assert equiv(a, a, method="qcec").verdict == "error"
    assert equiv(a, a, compare="measured").verdict == "error"
    assert equiv(a, a, compare="unitary").verdict == "error"
    assert equiv(a, a, input_qubits=[2]).verdict == "error"
    assert equiv(a, a, output_qubits=[0, 0]).verdict == "error"
    assert equiv(a, a, output_clbits=[1]).verdict == "error"
    assert equiv(a, a, output_clbits="x").verdict == "error"
    assert all(codes(equiv(a, a, **kw)) == ["QA904"] for kw in ({"method": "qcec"}, {"input_qubits": [2]}))
    assert equiv(a, a, method="operator").verdict == "pass"

    from qiskit.circuit.classical import types

    bad = QuantumCircuit(2, 1)
    flag = bad.add_input("flag", types.Bool())
    with bad.if_test(flag):
        bad.x(0)
    result = equiv(a, bad)
    assert result.verdict == "error" and codes(result) == ["QA901"]
    assert result.findings[0].location["circuit"] == "b"


def test_padding_and_idle_qubits():
    a = QuantumCircuit(2, 1)
    a.measure(0, 0)
    with a.if_test((a.clbits[0], 1)):
        a.x(1)
    b = QuantumCircuit(6, 1)  # same on qubits 0 and 1, four idle qubits
    b.cx(0, 1)
    b.measure(0, 0)
    result = equiv(a, b)
    assert result.verdict == "pass"
    assert result.details["idle_qubits_skipped"] == 4
    c = b.copy()
    c.h(5)  # the extra qubit is no longer left alone
    assert equiv(a, c).verdict == "fail"
    assert equiv(a, c, output_qubits=[0, 1]).verdict == "pass"


def test_transpiled_dynamic_circuit_is_equivalent_to_the_original():
    original = bit_flip(None, decode=True)
    transpiled = transpile(
        original,
        coupling_map=CouplingMap.from_line(6),
        basis_gates=["cx", "rz", "sx", "x"],
        optimization_level=1,
        seed_transpiler=11,
    )
    assert transpiled.layout is not None
    result = equiv(original, transpiled, input_qubits=[0])
    assert result.verdict == "pass"
    assert result.details["layout_applied"] == {"a": False, "b": True}
    # the transpiled circuit on its physical qubits is a different instrument unless the layout is trivial
    broken = transpiled.copy()
    broken.x(transpiled.layout.final_index_layout()[0])
    assert equiv(original, broken, input_qubits=[0]).verdict == "fail"


def test_composite_with_reset_inside_is_compared_as_an_instrument():
    inner = QuantumCircuit(1, name="rst")
    inner.reset(0)
    a = QuantumCircuit(1)
    a.append(inner.to_instruction(), [0])
    b = QuantumCircuit(1)
    b.reset(0)
    assert equiv(a, b).verdict == "pass"
    assert equiv(a, QuantumCircuit(1)).verdict == "fail"


def test_partial_trace_reference_for_output_qubits():
    # a = h(0); cx(0,1); measure 0.  Output on qubit 1 only, classical bit ignored: the channel
    # rho_in(2 qubits) -> state of qubit 1, computed independently with qiskit DensityMatrix.
    a = QuantumCircuit(2, 1)
    a.h(0)
    a.cx(0, 1)
    a.measure(0, 0)
    unitary_part = QuantumCircuit(2)
    unitary_part.h(0)
    unitary_part.cx(0, 1)
    assert equiv(a, unitary_part, output_qubits=[1], output_clbits=[]).verdict == "pass"
    assert equiv(a, unitary_part, output_clbits=[]).verdict == "fail"
    rng = np.random.default_rng(1)
    psi = rng.normal(size=4) + 1j * rng.normal(size=4)
    psi /= np.linalg.norm(psi)
    expected = partial_trace(DensityMatrix(psi).evolve(unitary_part), [0]).data
    out = dyn.simulate(a, initial=psi)
    mine = sum(dyn.group_density([s], [1], 2, False) for _c, s in out.branches)
    assert np.abs(mine - expected).max() < 1e-12


def test_wide_composite_with_reset_inside_is_routed_to_the_instrument_comparison():
    # 12 qubits would go to QCEC, which cannot handle a reset hidden inside a custom instruction;
    # it is recognised up front and compared as an instrument instead.
    inner = QuantumCircuit(1, name="rst")
    inner.reset(0)
    a = QuantumCircuit(12)
    a.h(range(12))
    a.append(inner.to_instruction(), [0])
    b = QuantumCircuit(12)
    b.h(range(12))
    b.reset(0)
    c = QuantumCircuit(12)
    c.h(range(12))
    # all 12 inputs arbitrary: 12 + 12 reference wires, above the limit
    wide = equiv(a, b)
    assert wide.verdict == "inconclusive" and codes(wide) == ["QA902"]
    # only qubit 0 arbitrary: 13 wires. After the reset qubit 0 is |0> in a and b, |+>-rotated in c.
    assert equiv(a, b, input_qubits=[0]).verdict == "pass"
    assert equiv(a, c, input_qubits=[0]).verdict == "fail"
