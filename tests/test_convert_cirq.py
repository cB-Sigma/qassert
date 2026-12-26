"""Cirq -> Qiskit conversion (qassert.convert.from_cirq). Skipped without cirq-core."""

from __future__ import annotations

import math

import numpy as np
import pytest

cirq = pytest.importorskip("cirq")
sympy = pytest.importorskip("sympy")

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Operator, Statevector  # noqa: E402

import qassert  # noqa: E402
from qassert import convert  # noqa: E402
from qassert.convert import ConversionError, from_cirq  # noqa: E402
from qassert.io import load_circuit, load_target  # noqa: E402

Q = cirq.LineQubit.range(4)
ATOL = 1e-12


def big_endian_unitary(qc: QuantumCircuit) -> np.ndarray:
    """The converted circuit's unitary in Cirq's convention (qiskit qubit 0 most significant)."""
    return Operator(qc).reverse_qargs().data


def assert_same_unitary(circuit, qubit_order=None):
    qc = from_cirq(circuit, qubit_order=qubit_order)
    order = qubit_order if qubit_order is not None else cirq.QubitOrder.DEFAULT
    expected = cirq.unitary(circuit) if qubit_order is None else circuit.unitary(qubit_order=order)
    got = big_endian_unitary(qc)
    assert got.shape == expected.shape
    # Global phase included: no up-to-phase comparison anywhere in this file.
    assert np.max(np.abs(got - expected)) < ATOL, (circuit, qc)
    return qc


rng = np.random.default_rng(1234)

SINGLE = [
    cirq.I, cirq.X, cirq.Y, cirq.Z, cirq.H, cirq.S, cirq.T, cirq.S**-1, cirq.T**-1,
    cirq.X**0.5, cirq.X**-0.5, cirq.X**0.25, cirq.X**0.3, cirq.X**3, cirq.X**-1.75,
    cirq.Y**0.5, cirq.Y**-0.3, cirq.Y**2.5, cirq.Z**0.3, cirq.Z**-0.125, cirq.Z**5.5,
    cirq.H**0.5, cirq.H**-0.3, cirq.H**3,
    cirq.XPowGate(exponent=0.25, global_shift=0.3), cirq.YPowGate(exponent=1, global_shift=-0.5),
    cirq.ZPowGate(exponent=0.5, global_shift=0.25), cirq.HPowGate(exponent=0.7, global_shift=0.1),
    cirq.XPowGate(exponent=3.5, global_shift=-0.5),
    cirq.rx(0.4), cirq.ry(-1.1), cirq.rz(2.0), cirq.rx(7.0), cirq.rz(-12.5),
    cirq.PhasedXPowGate(phase_exponent=0.3, exponent=0.6),
    cirq.PhasedXPowGate(phase_exponent=0.25, exponent=0.5, global_shift=0.1),
    cirq.PhasedXZGate(x_exponent=0.2, z_exponent=0.4, axis_phase_exponent=-0.3),
    cirq.PhasedXZGate(x_exponent=0.5, z_exponent=-0.5, axis_phase_exponent=0.25),
    cirq.MatrixGate(cirq.testing.random_unitary(2, random_state=3)),
    cirq.GlobalPhaseGate(1j), cirq.GlobalPhaseGate(np.exp(0.3j)), cirq.GlobalPhaseGate(-1),
]
TWO = [
    cirq.CZ, cirq.CNOT, cirq.CZ**0.5, cirq.CZ**0.3, cirq.CZ**-1.25, cirq.CNOT**0.5, cirq.CNOT**0.7,
    cirq.CZPowGate(exponent=0.5, global_shift=-0.5), cirq.CXPowGate(exponent=0.25, global_shift=0.2),
    cirq.SWAP, cirq.SWAP**0.5, cirq.SWAP**-0.3, cirq.SwapPowGate(exponent=1, global_shift=0.5),
    cirq.ISWAP, cirq.ISWAP**0.5, cirq.ISWAP**-1, cirq.ISWAP**-1.3, cirq.ISWAP**3,
    cirq.ISwapPowGate(exponent=0.5, global_shift=0.25), cirq.SQRT_ISWAP, cirq.SQRT_ISWAP_INV,
    cirq.FSimGate(theta=0.3, phi=0.7), cirq.FSimGate(theta=math.pi / 2, phi=math.pi / 6), cirq.FSimGate(0, 0.2),
    cirq.PhasedISwapPowGate(phase_exponent=0.2, exponent=0.3), cirq.PhasedFSimGate(0.1, 0.2, 0.3, 0.4, 0.5),
    cirq.XX**0.2, cirq.YY**0.3, cirq.ZZ**0.3, cirq.XX, cirq.riswap(0.3), cirq.givens(0.4),
    cirq.MatrixGate(cirq.testing.random_unitary(4, random_state=5)),
    cirq.ControlledGate(cirq.Y**0.3), cirq.ControlledGate(cirq.rx(0.3)), cirq.ControlledGate(cirq.H),
    cirq.ControlledGate(cirq.XPowGate(exponent=0.5, global_shift=0.3), control_values=[0]),
    cirq.ControlledGate(cirq.GlobalPhaseGate(np.exp(0.7j)), num_controls=2),
    cirq.ops.DiagonalGate([0.1, 0.2, 0.3, 0.4]), cirq.IdentityGate(2),
]
THREE = [
    cirq.CCZ, cirq.CCX, cirq.CCX**0.5, cirq.CCX**0.4, cirq.CCZ**0.3, cirq.CCZ**-0.5, cirq.CSWAP,
    cirq.CCZPowGate(exponent=1, global_shift=0.5), cirq.CCXPowGate(exponent=0.5, global_shift=-0.25),
    cirq.ControlledGate(cirq.X**0.5, num_controls=2, control_values=[0, 1]),
    cirq.ControlledGate(cirq.ISWAP**0.5), cirq.ControlledGate(cirq.CZ**0.25, control_values=[0]),
    cirq.ControlledGate(cirq.ControlledGate(cirq.Z**0.3), control_values=[0]),
    cirq.QuantumFourierTransformGate(3), cirq.QubitPermutationGate([2, 0, 1]),
    cirq.MatrixGate(cirq.testing.random_unitary(8, random_state=7)), cirq.ops.ThreeQubitDiagonalGate(list(rng.random(8))),
]


@pytest.mark.parametrize("gate", SINGLE + TWO + THREE, ids=lambda g: repr(g)[:60])
def test_every_gate_matches_cirq_unitary_including_global_phase(gate):
    n = cirq.num_qubits(gate)
    ops = [gate.on(*Q[:n])] if n else [gate.on()]
    circuit = cirq.Circuit(ops)
    if n == 0:
        circuit.append(cirq.I(Q[0]))
    assert_same_unitary(circuit)


@pytest.mark.parametrize("gate", SINGLE + TWO + THREE, ids=lambda g: repr(g)[:60])
def test_every_gate_on_permuted_qubits(gate):
    n = cirq.num_qubits(gate)
    if n == 0:
        return
    targets = [Q[3], Q[0], Q[2]][:n]
    circuit = cirq.Circuit(gate.on(*targets), cirq.I.on_each(*Q))
    assert_same_unitary(circuit)


def test_named_gates_for_whole_and_half_turns():
    c = cirq.Circuit(cirq.X(Q[0]), cirq.Z(Q[0])**0.5, cirq.Z(Q[0])**0.25, cirq.X(Q[0])**0.5, cirq.Z(Q[0])**-0.25,
                     cirq.CNOT(Q[0], Q[1]), cirq.CZ(Q[0], Q[1]), cirq.SWAP(Q[0], Q[1]), cirq.ISWAP(Q[0], Q[1]),
                     cirq.CCX(*Q[:3]), cirq.CCZ(*Q[:3]), cirq.H(Q[2]), cirq.Y(Q[1]), cirq.S(Q[1])**-1)
    qc = from_cirq(c)
    assert [i.operation.name for i in qc.data] == [
        "x", "s", "t", "sx", "tdg", "cx", "cz", "swap", "iswap", "ccx", "ccz", "h", "y", "sdg"]
    assert qc.global_phase == 0


def test_exponents_become_exact_multiples_of_pi():
    c = cirq.Circuit(cirq.Z(Q[0])**0.125, cirq.X(Q[0])**0.25, cirq.Z(Q[0])**-0.375, cirq.Y(Q[0])**0.75)
    qc = from_cirq(c)
    angles = [float(i.operation.params[0]) for i in qc.data]
    assert angles == [math.pi / 8, math.pi / 4, -3 * math.pi / 8, 3 * math.pi / 4]
    # X**0.25 = exp(i pi/8) RX(pi/4), Y**0.75 = exp(i 3pi/8) RY(3pi/4)
    assert math.isclose(qc.global_phase, math.pi / 8 + 3 * math.pi / 8, abs_tol=1e-15)


def test_rx_radians_are_kept_unchanged():
    qc = from_cirq(cirq.Circuit(cirq.rx(0.123456789)(Q[0]), cirq.rz(-2.5)(Q[0])))
    assert [i.operation.name for i in qc.data] == ["rx", "rz"]
    assert [float(i.operation.params[0]) for i in qc.data] == [0.123456789, -2.5]
    assert qc.global_phase == 0


def test_global_phase_of_x_power_is_kept():
    # cirq.X**0.5 is SX; cirq.X**0.3 is exp(i 0.15 pi) RX(0.3 pi): not the same as qiskit's rx alone.
    qc = from_cirq(cirq.Circuit(cirq.X(Q[0])**0.3))
    assert math.isclose(qc.global_phase, 0.15 * math.pi, rel_tol=0, abs_tol=1e-15)
    plain = QuantumCircuit(1)
    plain.rx(0.3 * math.pi, 0)
    assert qassert.equiv(cirq.Circuit(cirq.X(Q[0])**0.3), plain).verdict == "pass"
    strict = qassert.equiv(cirq.Circuit(cirq.X(Q[0])**0.3), plain, up_to_global_phase=False)
    assert strict.verdict == "fail"


@pytest.mark.parametrize("seed", range(12))
def test_random_circuits(seed):
    circuit = cirq.testing.random_circuit(qubits=4, n_moments=12, op_density=0.9, random_state=seed)
    assert_same_unitary(circuit)


@pytest.mark.parametrize("seed", range(6))
def test_random_circuits_with_powers_and_shifts(seed):
    r = np.random.default_rng(seed)
    families = [cirq.XPowGate, cirq.YPowGate, cirq.ZPowGate, cirq.HPowGate, cirq.CZPowGate, cirq.CXPowGate,
                cirq.SwapPowGate, cirq.ISwapPowGate, cirq.CCZPowGate, cirq.CCXPowGate]
    ops = []
    for _ in range(30):
        cls = families[r.integers(len(families))]
        exponent = float(r.choice([0.25, 0.5, -0.5, 1.0, 1.5, 0.125, r.normal() * 2]))
        shift = float(r.choice([0.0, -0.5, 0.25, r.normal()]))
        gate = cls(exponent=exponent, global_shift=shift)
        ops.append(gate.on(*[Q[i] for i in r.permutation(4)[:gate.num_qubits()]]))
    assert_same_unitary(cirq.Circuit(ops))


def test_every_converted_gate_is_checked_against_cirq(monkeypatch):
    """A wrong mapping (here: the X**t phase dropped) is refused, never returned."""
    real = convert._xpow

    def broken(t, s):
        sub = real(t, s)
        sub.phase = 0.0
        return sub

    monkeypatch.setattr(convert, "_xpow", broken)
    with pytest.raises(ConversionError, match="internal check failed"):
        from_cirq(cirq.Circuit(cirq.X(Q[0])**0.3))


# ------------------------------------------------------------------ ordering

def test_default_order_is_sorted_qubits_little_endian():
    a, b = cirq.LineQubit(5), cirq.LineQubit(2)
    c = cirq.Circuit(cirq.X(a))  # only a is flipped
    c.append(cirq.I(b))
    qc = from_cirq(c)
    assert qc.metadata["qassert_conversion"]["qubit_order"] == ["q(2)", "q(5)"]
    # LineQubit(5) is the second qubit -> qiskit qubit 1 -> little-endian index 2
    assert np.allclose(Statevector(qc).data, [0, 0, 1, 0])


def test_big_endian_matches_cirq_state_vector():
    circuit = cirq.testing.random_circuit(qubits=3, n_moments=8, op_density=1, random_state=3)
    order = sorted(circuit.all_qubits())
    expected = cirq.final_state_vector(circuit, qubit_order=order, dtype=np.complex128)
    qc = from_cirq(circuit, big_endian=True)
    assert np.max(np.abs(Statevector(qc).data - expected)) < ATOL
    little = Statevector(from_cirq(circuit)).data
    n = len(order)
    reindexed = np.array([expected[int(format(i, f"0{n}b")[::-1], 2)] for i in range(2 ** n)])
    assert np.max(np.abs(little - reindexed)) < ATOL
    # Through the checks: a Cirq-convention vector needs big_endian=True ...
    assert qassert.assert_state(from_cirq(circuit, big_endian=True), expected, up_to_global_phase=False).verdict == "pass"
    # ... and against the default (little-endian) conversion qassert diagnoses the reversal.
    wrong = qassert.assert_state(circuit, expected)
    if wrong.verdict == "fail":
        assert any(f.code == "QA102" for f in wrong.findings)


def test_explicit_qubit_order_and_idle_qubits():
    g = [cirq.GridQubit(0, 1), cirq.GridQubit(1, 0), cirq.GridQubit(0, 0)]
    c = cirq.Circuit(cirq.H(g[0]), cirq.CNOT(g[0], g[1]), cirq.T(g[2]))
    assert_same_unitary(c, qubit_order=g)
    extra = cirq.NamedQubit("idle")
    qc = from_cirq(c, qubit_order=g + [extra])
    assert qc.num_qubits == 4
    with pytest.raises(ConversionError, match="does not list"):
        from_cirq(c, qubit_order=g[:2])
    with pytest.raises(ConversionError, match="more than once"):
        from_cirq(c, qubit_order=[g[0], g[0], g[1], g[2]])
    qc = from_cirq(c, qubit_order=cirq.QubitOrder.explicit(g))
    assert qc.metadata["qassert_conversion"]["qubit_order"] == [str(q) for q in g]


def test_named_and_mixed_qubits_sort_like_cirq():
    qs = [cirq.NamedQubit("b"), cirq.NamedQubit("a"), cirq.LineQubit(0), cirq.GridQubit(0, 0)]
    c = cirq.Circuit(cirq.X.on_each(*qs))
    qc = from_cirq(c)
    assert qc.metadata["qassert_conversion"]["qubit_order"] == [str(q) for q in sorted(qs)]


# ------------------------------------------------------------------ measurements and dynamic circuits

def test_measurements_become_registers_per_key():
    c = cirq.Circuit(cirq.H(Q[0]), cirq.CNOT(Q[0], Q[1]), cirq.measure(Q[0], Q[1], key="ab"))
    c.append(cirq.X(Q[2]), strategy=cirq.InsertStrategy.NEW)
    c.append(cirq.measure(Q[2], key="c"))
    qc = from_cirq(c)
    # Registers in order of first measurement (Cirq's moment order); bit j = the key's j-th qubit.
    assert [(r.name, r.size) for r in qc.cregs] == [("ab", 2), ("c", 1)]
    meas = [(qc.find_bit(i.qubits[0]).index, qc.find_bit(i.clbits[0]).index) for i in qc.data if i.operation.name == "measure"]
    assert meas == [(0, 0), (1, 1), (2, 2)]
    r = qassert.assert_state(c, {"100": 0.5, "111": 0.5}, clbits=[0, 1, 2])
    assert r.verdict == "pass"


def test_invert_mask_flips_the_record_not_the_state():
    c = cirq.Circuit(cirq.X(Q[0]), cirq.measure(Q[0], Q[1], key="m", invert_mask=(True, True)),
                     cirq.X(Q[2]).with_classical_controls("m"))
    # Q0 = 1, Q1 = 0 -> record (0, 1): non-zero, so Q2 is flipped; the qubits keep their values.
    r = qassert.assert_state(c, [0, 0, 0, 0, 0, 1, 0, 0])
    assert r.verdict == "pass", r.summary
    assert qassert.assert_state(c, {"10": 1.0}, clbits=[0, 1]).verdict == "pass"


def test_teleportation_end_to_end():
    theta = 0.7
    c = cirq.Circuit(
        cirq.ry(theta)(Q[0]), cirq.H(Q[1]), cirq.CNOT(Q[1], Q[2]), cirq.CNOT(Q[0], Q[1]), cirq.H(Q[0]),
        cirq.measure(Q[0], key="a"), cirq.measure(Q[1], key="b"),
        cirq.X(Q[2]).with_classical_controls("b"), cirq.Z(Q[2]).with_classical_controls("a"),
    )
    good = [math.cos(theta / 2), math.sin(theta / 2)]
    assert qassert.assert_state(c, good, qubits=[2]).verdict == "pass"
    assert qassert.assert_state(c, [good[0], -good[1]], qubits=[2]).verdict == "fail"
    ref = QuantumCircuit(3)
    ref.ry(theta, 2)
    broken = cirq.Circuit(c.moments[:-1])  # drop the Z correction
    assert qassert.equiv(c, from_cirq(c)).verdict == "pass"
    assert qassert.equiv(c, broken).verdict == "fail"


def test_conditions_multi_bit_and_sympy():
    c = cirq.Circuit(cirq.H(Q[0]), cirq.H(Q[1]), cirq.measure(Q[0], Q[1], key="m"),
                     cirq.X(Q[2]).with_classical_controls(sympy.Eq(sympy.Symbol("m"), 1)),
                     cirq.measure(Q[2], key="z"))
    # m = 1 in Cirq's big-endian value means Q0 = 0, Q1 = 1 (register bits m[0]=0, m[1]=1)
    r = qassert.assert_state(c, {"000": 0.25, "001": 0.25, "110": 0.25, "011": 0.25}, clbits=[0, 1, 2])
    assert r.verdict == "pass", r.summary
    c2 = cirq.Circuit(cirq.H(Q[0]), cirq.H(Q[1]), cirq.measure(Q[0], Q[1], key="m"),
                      cirq.X(Q[2]).with_classical_controls("m"), cirq.measure(Q[2], key="z"))
    r = qassert.assert_state(c2, {"000": 0.25, "101": 0.25, "110": 0.25, "111": 0.25}, clbits=[0, 1, 2])
    assert r.verdict == "pass", r.summary


def test_reset_and_classically_controlled_global_phase():
    c = cirq.Circuit(cirq.X(Q[0]), cirq.measure(Q[0], key="a"), cirq.ResetChannel()(Q[0]),
                     cirq.XPowGate(exponent=1, global_shift=0.5)(Q[1]).with_classical_controls("a"))
    qc = from_cirq(c)
    assert [i.operation.name for i in qc.data] == ["x", "measure", "reset", "if_else"]
    assert qassert.assert_state(c, [0, 0, 1, 0]).verdict == "pass"


def test_sub_circuits_are_flattened():
    sub = cirq.FrozenCircuit(cirq.H(Q[0]), cirq.CNOT(Q[0], Q[1]))
    c = cirq.Circuit(cirq.CircuitOperation(sub), cirq.CircuitOperation(sub, repetitions=2))
    assert_same_unitary(c)


# ------------------------------------------------------------------ refused input

@pytest.mark.parametrize("op, match", [
    (cirq.depolarize(0.1)(Q[0]), "not a unitary"),
    (cirq.amplitude_damp(0.2)(Q[0]), "not a unitary"),
    (cirq.X(Q[0])**sympy.Symbol("t"), "unresolved parameters"),
    (cirq.MeasurementGate(1, key="m", confusion_map={(0,): np.array([[0.9, 0.1], [0.1, 0.9]])})(Q[0]), "confusion"),
    (cirq.PauliMeasurementGate([cirq.X], key="p")(Q[0]), "not a unitary"),
])
def test_unsupported_operations_are_refused(op, match):
    with pytest.raises(ConversionError, match=match) as info:
        from_cirq(cirq.Circuit(cirq.H(Q[0]), op))
    assert info.value.code == "QA901"


def test_repeated_measurement_key_and_unmeasured_condition_are_refused():
    with pytest.raises(ConversionError, match="more than once"):
        from_cirq(cirq.Circuit(cirq.measure(Q[0], key="m"), cirq.X(Q[0]), cirq.measure(Q[0], key="m")))
    with pytest.raises(ConversionError, match="not measured before"):
        c = cirq.Circuit(cirq.X(Q[1]).with_classical_controls("later"))
        c.append(cirq.measure(Q[0], key="later"))
        from_cirq(c)


def test_qudits_are_refused():
    qid = cirq.LineQid(0, dimension=3)
    with pytest.raises(ConversionError, match="qudit"):
        from_cirq(cirq.Circuit(cirq.IdentityGate(qid_shape=(3,))(qid)))


def test_wide_unknown_gate_is_refused():
    gate = cirq.MatrixGate(np.eye(2 ** 11))
    with pytest.raises(ConversionError, match="could not\\s+be checked|has no direct"):
        from_cirq(cirq.Circuit(cirq.QuantumFourierTransformGate(11)(*cirq.LineQubit.range(11))))
    del gate


def test_wide_known_gates_are_converted_without_a_matrix():
    qs = cirq.LineQubit.range(12)
    c = cirq.Circuit(cirq.ControlledGate(cirq.X, num_controls=11)(*qs), cirq.CCZ(*qs[:3]))
    qc = from_cirq(c)
    assert qc.count_ops() == {"mcx": 1, "ccz": 1}


def test_errors_become_results_in_the_checks():
    c = cirq.Circuit(cirq.H(Q[0]), cirq.depolarize(0.1)(Q[0]))
    for result in (qassert.assert_state(c, "plus"), qassert.equiv(c, c), qassert.trace(c), qassert.cost(c),
                   qassert.run_check("assert_state", c, "plus", timeout=5)):
        assert result.verdict == "error"
        assert result.findings[0].code == "QA901"
        assert "engine" in result.details
    bad_target = qassert.assert_state(cirq.Circuit(cirq.H(Q[0])), cirq.Circuit(cirq.depolarize(0.1)(Q[0])))
    assert bad_target.verdict == "error" and bad_target.findings[0].code == "QA901"


# ------------------------------------------------------------------ integration

def test_cirq_circuit_accepted_everywhere():
    a, b = cirq.LineQubit.range(2)
    bell = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b))
    ref = QuantumCircuit(2)
    ref.h(0)
    ref.cx(0, 1)
    assert qassert.assert_state(bell, "bell").verdict == "pass"
    assert qassert.assert_state(ref, bell).verdict == "pass"  # target circuit
    assert qassert.equiv(bell, ref).verdict == "pass"
    swapped = cirq.Circuit(cirq.H(b), cirq.CNOT(b, a))
    r = qassert.equiv(swapped, ref)
    assert r.verdict == "fail" and any(f.code == "QA202" for f in r.findings)
    assert qassert.trace(bell).verdict == "pass"
    assert qassert.cost(bell).verdict == "pass"
    assert isinstance(load_circuit(bell), QuantumCircuit)
    assert isinstance(load_target(bell), QuantumCircuit)
    assert qassert.run_check("equiv", bell, ref, timeout=30, inline_max_qubits=0).verdict == "pass"


@pytest.mark.bundled_engines
def test_exact_engine_proves_converted_clifford_t():
    c = cirq.Circuit(cirq.H(Q[0]), cirq.T(Q[0]), cirq.X(Q[1])**0.25, cirq.CNOT(Q[0], Q[1]), cirq.CZ(Q[1], Q[2])**0.5,
                     cirq.Z(Q[2])**-0.125, cirq.ISWAP(Q[0], Q[2])**0.5, cirq.H(Q[1])**0.5,
                     cirq.XPowGate(exponent=0.75, global_shift=-0.25)(Q[2]), cirq.CCX(*Q[:3])**0.5,
                     cirq.PhasedXPowGate(phase_exponent=0.25, exponent=0.5)(Q[1]))
    qc = from_cirq(c)
    r = qassert.equiv(c, qc, engine="exact", up_to_global_phase=False)
    assert r.verdict == "pass" and r.confidence == "proven", r.to_json()
    angles = r.details["exact"]["interpreted_angles"]
    assert angles and all(a["k"] <= 4 for a in angles)
    target = from_cirq(c, big_endian=True)
    r = qassert.assert_state(from_cirq(c, big_endian=True), target, engine="exact", up_to_global_phase=False)
    assert r.verdict == "pass" and r.confidence == "proven"
    # A non-dyadic exponent is not on the exact engine's grid: it declines.
    off = qassert.equiv(cirq.Circuit(cirq.X(Q[0])**0.3), cirq.Circuit(cirq.X(Q[0])**0.3), engine="exact")
    assert off.verdict == "error" and off.findings[0].code == "QA906"


def test_python_file_with_cirq_circuit(tmp_path):
    f = tmp_path / "bell.py"
    f.write_text("import cirq\na, b = cirq.LineQubit.range(2)\nbell = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b))\n")
    qc = load_circuit(str(f))
    assert isinstance(qc, QuantumCircuit) and qc.count_ops() == {"h": 1, "cx": 1}
    g = tmp_path / "build.py"
    g.write_text("import cirq\ndef build():\n    q = cirq.LineQubit(0)\n    return cirq.Circuit(cirq.X(q)**0.5)\n")
    assert load_circuit(str(g)).count_ops() == {"sx": 1}
    from qassert.io import QAssertInputError

    with pytest.raises(QAssertInputError, match="disabled"):
        load_circuit(str(f), allow_python=False)


def test_cli_with_cirq_file(tmp_path, capsys):
    from qassert.cli import main

    f = tmp_path / "bell.py"
    f.write_text("import cirq\na, b = cirq.LineQubit.range(2)\nbell = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b))\n")
    assert main(["state", str(f), "--target", "bell", "--format", "json"]) == 0
    noisy = tmp_path / "noisy.py"
    noisy.write_text("import cirq\nq = cirq.LineQubit(0)\nc = cirq.Circuit(cirq.H(q), cirq.depolarize(0.1)(q))\n")
    capsys.readouterr()
    main(["state", str(noisy), "--target", "plus", "--format", "json"])
    out = capsys.readouterr().out
    assert '"QA901"' in out


def test_pytest_helpers_accept_cirq():
    from qassert.pytest_plugin import assert_equiv_ok, assert_state_ok

    a, b = cirq.LineQubit.range(2)
    bell = cirq.Circuit(cirq.H(a), cirq.CNOT(a, b))
    assert_state_ok(bell, "bell")
    assert_equiv_ok(bell, bell)


# ------------------------------------------------------------ with parameterised circuits / bindings

def _bell_with_param():
    from qiskit.circuit import Parameter

    t = Parameter("t")
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(t, 0)
    qc.rz(-t, 0)
    return qc


@pytest.mark.bundled_engines
def test_cirq_circuit_against_parameterised_qiskit_circuit():
    """A Cirq circuit is converted before the all-parameter-values path looks at it."""
    bell = cirq.Circuit([cirq.H(Q[0]), cirq.CNOT(Q[0], Q[1])])
    for a, b in ((bell, _bell_with_param()), (_bell_with_param(), bell)):
        result = qassert.equiv(a, b)
        assert (result.verdict, result.confidence) == ("pass", "proven"), result.findings
    result = qassert.equiv(bell, _bell_with_param(), bindings=[{"t": 0.2}, {"t": 1.0}])
    assert result.verdict == "pass", result.findings
    wrong = cirq.Circuit([cirq.H(Q[0]), cirq.CNOT(Q[0], Q[1]), cirq.X(Q[0])])
    assert qassert.equiv(wrong, _bell_with_param()).verdict == "fail"


def test_cirq_target_circuit_with_bindings():
    bell = cirq.Circuit([cirq.H(Q[0]), cirq.CNOT(Q[0], Q[1])])
    result = qassert.assert_state(_bell_with_param(), bell, bindings={"t": 0.3})
    assert result.verdict == "pass", result.findings


@pytest.mark.parametrize("check", ["equiv", "assert_state", "trace", "cost"])
def test_unresolved_sympy_with_bindings_is_a_conversion_error(check):
    """bindings do not resolve sympy symbols: every check reports the conversion refusal (QA901)."""
    circuit = cirq.Circuit([cirq.rx(sympy.Symbol("t"))(Q[0])])
    args = {"equiv": (circuit, circuit), "assert_state": (circuit, np.array([1, 0])),
            "trace": (circuit,), "cost": (circuit,)}[check]
    result = getattr(qassert, check)(*args, bindings={"t": 0.1})
    assert result.verdict == "error"
    assert [f.code for f in result.findings] == ["QA901"]
    assert "unresolved parameters: t" in result.findings[0].message


def test_assert_function_accepts_cirq():
    """assert_function converts its circuit like the other checks, also when called directly."""
    q = cirq.LineQubit.range(3)
    toffoli = cirq.Circuit(cirq.CCX(q[0], q[1], q[2]))
    assert qassert.assert_function(toffoli, "x[0] & x[1]", inputs=[0, 1], outputs=[2]).verdict == "pass"
    r = qassert.assert_function(toffoli, "x[0] | x[1]", inputs=[0, 1], outputs=[2])
    assert r.verdict == "fail" and r.findings[0].code == "QA501"
    via_worker = qassert.run_check("assert_function", toffoli, "x[0] & x[1]", inputs=[0, 1], outputs=[2],
                                   timeout=30, inline_max_qubits=0)
    assert via_worker.verdict == "pass"
    bad = cirq.Circuit(cirq.rx(sympy.Symbol("t"))(q[0]))
    r = qassert.assert_function(bad, "x", inputs=[0], outputs=[1])
    assert r.verdict == "error" and [f.code for f in r.findings] == ["QA901"]
