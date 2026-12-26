"""PennyLane -> Qiskit conversion (qassert.convert.from_pennylane). Skipped without pennylane."""

from __future__ import annotations

import math

import numpy as np
import pytest

qml = pytest.importorskip("pennylane")

from qiskit import QuantumCircuit  # noqa: E402
from qiskit.quantum_info import Operator, Statevector  # noqa: E402

import qassert  # noqa: E402
from qassert import convert  # noqa: E402
from qassert.convert import ConversionError, from_pennylane  # noqa: E402
from qassert.io import load_circuit, load_target  # noqa: E402

ATOL = 1e-12


def _random_unitary(dim, seed):
    r = np.random.default_rng(seed)
    z = (r.normal(size=(dim, dim)) + 1j * r.normal(size=(dim, dim))) / math.sqrt(2)
    q, rr = np.linalg.qr(z)
    return q * (np.diag(rr) / np.abs(np.diag(rr)))


def _cqu(u, controls, targets, control_values=None):
    """ControlledQubitUnitary (its signature changed in PennyLane 0.41)."""
    try:
        return qml.ControlledQubitUnitary(u, wires=list(controls) + list(targets), control_values=control_values)
    except TypeError:
        return qml.ControlledQubitUnitary(u, control_wires=controls, wires=targets, control_values=control_values)


U2 = _random_unitary(2, 1)
U4 = _random_unitary(4, 2)
U8 = _random_unitary(8, 3)


def check(op, wire_order=None):
    wires = list(wire_order if wire_order is not None else op.wires) or [0]
    qc = from_pennylane(qml.tape.QuantumScript([op]), wires=wires)
    got = Operator(qc).reverse_qargs().data  # PennyLane's convention: first wire most significant
    expected = qml.matrix(op, wire_order=wires)
    assert np.max(np.abs(got - expected)) < ATOL, (op, qc)  # global phase included
    return qc


OPS = [
    lambda: qml.Identity(0), lambda: qml.PauliX(0), lambda: qml.PauliY(0), lambda: qml.PauliZ(0),
    lambda: qml.Hadamard(0), lambda: qml.S(0), lambda: qml.T(0), lambda: qml.SX(0),
    lambda: qml.CNOT([0, 1]), lambda: qml.CZ([0, 1]), lambda: qml.CY([0, 1]), lambda: qml.CH([0, 1]),
    lambda: qml.SWAP([0, 1]), lambda: qml.ISWAP([0, 1]), lambda: qml.SISWAP([0, 1]), lambda: qml.ECR([0, 1]),
    lambda: qml.CSWAP([0, 1, 2]), lambda: qml.Toffoli([0, 1, 2]), lambda: qml.CCZ([0, 1, 2]),
    lambda: qml.RX(0.3, 0), lambda: qml.RY(-0.4, 0), lambda: qml.RZ(2.5, 0), lambda: qml.PhaseShift(0.6, 0),
    lambda: qml.U1(0.2, 0), lambda: qml.U2(0.1, 0.2, 0), lambda: qml.U3(0.1, 0.2, 0.3, 0),
    lambda: qml.Rot(0.1, 0.2, 0.3, 0), lambda: qml.CRX(0.3, [0, 1]), lambda: qml.CRY(0.3, [0, 1]),
    lambda: qml.CRZ(0.3, [0, 1]), lambda: qml.CRot(0.1, 0.2, 0.3, [0, 1]),
    lambda: qml.ControlledPhaseShift(0.3, [0, 1]), lambda: qml.CPhase(-0.7, [0, 1]),
    lambda: qml.IsingXX(0.3, [0, 1]), lambda: qml.IsingYY(0.3, [0, 1]), lambda: qml.IsingZZ(0.3, [0, 1]),
    lambda: qml.IsingXY(0.3, [0, 1]), lambda: qml.MultiRZ(0.3, [0, 1, 2]), lambda: qml.MultiRZ(0.3, [0]),
    lambda: qml.MultiRZ(-1.2, [0, 1, 2, 3]),
    lambda: qml.PauliRot(0.3, "XYZ", [0, 1, 2]), lambda: qml.PauliRot(0.3, "YIX", [0, 1, 2]),
    lambda: qml.PauliRot(0.5, "Y", [0]), lambda: qml.PauliRot(0.5, "II", [0, 1]),
    lambda: qml.QubitUnitary(U2, 0), lambda: qml.QubitUnitary(U4, [0, 1]), lambda: qml.QubitUnitary(U8, [0, 1, 2]),
    lambda: qml.DiagonalQubitUnitary(np.exp(1j * np.array([0.1, 0.2, 0.3, 0.4])), [0, 1]),
    lambda: _cqu(U2, [0], [1], control_values=[0]),
    lambda: _cqu(U4, [2], [0, 1]),
    lambda: qml.ctrl(qml.RY(0.2, wires=2), control=[0, 1], control_values=[0, 1]),
    lambda: qml.ctrl(qml.Hadamard(2), control=[1, 0]), lambda: qml.ctrl(qml.Rot(0.1, 0.2, 0.3, 1), control=0),
    lambda: qml.ctrl(qml.ISWAP([1, 2]), control=0, control_values=[0]),
    lambda: qml.ctrl(qml.GlobalPhase(0.3, wires=[1]), control=0),
    lambda: qml.ctrl(qml.ctrl(qml.PauliX(2), 1), 0, control_values=[0]),
    lambda: qml.adjoint(qml.S(0)), lambda: qml.adjoint(qml.T(0)), lambda: qml.adjoint(qml.SX(0)),
    lambda: qml.adjoint(qml.Rot(0.1, 0.2, 0.3, 0)), lambda: qml.adjoint(qml.QubitUnitary(U4, [0, 1])),
    lambda: qml.adjoint(qml.ctrl(qml.S(1), 0)),
    lambda: qml.MultiControlledX(wires=[0, 1, 2], control_values=[1, 0]),
    lambda: qml.MultiControlledX(wires=[0, 1, 2, 3]),
    lambda: qml.MultiControlledX(wires=[0, 1, 3], work_wires=[2]),
    lambda: qml.ctrl(qml.RX(0.3, 3), control=[2, 0], work_wires=[1]),
    lambda: qml.GlobalPhase(0.3, wires=[0]), lambda: qml.GlobalPhase(-1.1, wires=[0, 1]),
    lambda: qml.PSWAP(0.3, [0, 1]), lambda: qml.CPhaseShift01(0.3, [0, 1]), lambda: qml.CPhaseShift10(0.3, [0, 1]),
    lambda: qml.SingleExcitation(0.3, [0, 1]), lambda: qml.DoubleExcitation(0.3, [0, 1, 2, 3]),
    lambda: qml.OrbitalRotation(0.2, [0, 1, 2, 3]), lambda: qml.QFT(wires=[0, 1, 2]),
    lambda: qml.pow(qml.S(0), 3), lambda: qml.pow(qml.RX(0.2, 0), 0.5), lambda: qml.pow(qml.T(0), -1),
    lambda: qml.prod(qml.PauliX(0), qml.Hadamard(1)), lambda: qml.exp(qml.PauliZ(0) @ qml.PauliX(1), -0.5j),
]


@pytest.mark.parametrize("make", OPS, ids=lambda f: f.__code__.co_consts[1:3].__repr__()[:50])
def test_every_operation_matches_qml_matrix_including_global_phase(make):
    check(make())


@pytest.mark.parametrize("make", OPS, ids=lambda f: f.__code__.co_consts[1:3].__repr__()[:50])
def test_every_operation_on_permuted_wires(make):
    op = make()
    wires = list(op.wires)
    if not wires:
        return
    perm = {w: f"w{3 - i}" for i, w in enumerate(wires)}
    mapped = qml.map_wires(op, perm)
    order = sorted(set(perm.values()) | {"spare"})
    check(mapped, order)


def test_named_gates_and_exact_angles_are_kept():
    tape = qml.tape.QuantumScript([qml.Hadamard(0), qml.T(0), qml.adjoint(qml.T(0)), qml.RZ(math.pi / 8, 1),
                                   qml.CNOT([0, 1]), qml.Toffoli([0, 1, 2])])
    qc = from_pennylane(tape)
    assert [i.operation.name for i in qc.data] == ["h", "t", "tdg", "rz", "cx", "ccx"]
    assert float(qc.data[3].operation.params[0]) == math.pi / 8
    assert qc.global_phase == 0


@pytest.mark.parametrize("seed", range(10))
def test_random_circuits(seed):
    r = np.random.default_rng(seed)
    makers = [
        lambda w: qml.RX(r.normal(), w[0]), lambda w: qml.RY(r.normal(), w[0]), lambda w: qml.RZ(r.normal(), w[0]),
        lambda w: qml.Hadamard(w[0]), lambda w: qml.S(w[0]), lambda w: qml.T(w[0]), lambda w: qml.SX(w[0]),
        lambda w: qml.Rot(*r.normal(size=3), w[0]), lambda w: qml.U3(*r.normal(size=3), w[0]),
        lambda w: qml.PhaseShift(r.normal(), w[0]), lambda w: qml.CNOT(w[:2]), lambda w: qml.CZ(w[:2]),
        lambda w: qml.CRX(r.normal(), w[:2]), lambda w: qml.CRot(*r.normal(size=3), w[:2]),
        lambda w: qml.IsingXY(r.normal(), w[:2]), lambda w: qml.IsingZZ(r.normal(), w[:2]),
        lambda w: qml.ISWAP(w[:2]), lambda w: qml.Toffoli(w[:3]), lambda w: qml.MultiRZ(r.normal(), w[:3]),
        lambda w: qml.GlobalPhase(r.normal()), lambda w: qml.ctrl(qml.RY(r.normal(), w[2]), w[:2], [1, 0]),
        lambda w: qml.adjoint(qml.Rot(*r.normal(size=3), w[0])), lambda w: qml.PauliRot(r.normal(), "XYZ", w[:3]),
    ]
    ops = []
    for _ in range(40):
        wires = [int(x) for x in r.permutation(4)]
        ops.append(makers[r.integers(len(makers))](wires))
    tape = qml.tape.QuantumScript(ops)
    qc = from_pennylane(tape, wires=range(4))
    expected = qml.matrix(tape, wire_order=range(4))
    assert np.max(np.abs(Operator(qc).reverse_qargs().data - expected)) < 1e-11


def test_every_converted_operation_is_checked_against_pennylane(monkeypatch):
    real = convert._pauli_rotation

    def broken(theta, word):
        return real(-theta, word)

    monkeypatch.setattr(convert, "_pauli_rotation", broken)
    with pytest.raises(ConversionError, match="internal check failed"):
        from_pennylane(qml.tape.QuantumScript([qml.MultiRZ(0.3, [0, 1, 2])]))


# ------------------------------------------------------------------ wire order

def test_wire_orders():
    tape = qml.tape.QuantumScript([qml.PauliX(2), qml.Hadamard(0)])
    qc = from_pennylane(tape)  # integer wires: sorted
    assert qc.metadata["qassert_conversion"]["qubit_order"] == ["0", "2"]
    assert np.allclose(Statevector(qc).data, np.kron([0, 1], [1, 1]) / math.sqrt(2))
    tape = qml.tape.QuantumScript([qml.PauliX("b"), qml.Hadamard("a")])
    assert from_pennylane(tape).metadata["qassert_conversion"]["qubit_order"] == ["b", "a"]  # first use
    qc = from_pennylane(tape, wires=["a", "b", "c"])
    assert qc.num_qubits == 3
    with pytest.raises(ConversionError, match="does not list"):
        from_pennylane(tape, wires=["a"])


def test_qnode_uses_device_wires_and_big_endian_matches_qml_state():
    dev = qml.device("default.qubit", wires=["x", "y", "z"])

    @qml.qnode(dev)
    def circuit(theta):
        qml.RY(theta, "z")
        qml.CNOT(["z", "x"])
        qml.Hadamard("y")
        qml.T("y")
        return qml.state()

    qc = from_pennylane(circuit, args=(0.4,))
    assert qc.metadata["qassert_conversion"]["qubit_order"] == ["x", "y", "z"]
    expected = np.asarray(circuit(0.4))
    big = from_pennylane(circuit, args=(0.4,), big_endian=True)
    assert np.max(np.abs(Statevector(big).data - expected)) < ATOL
    assert qassert.assert_state(big, expected, up_to_global_phase=False).verdict == "pass"


def test_quantum_function_with_arguments():
    def qfunc(a, b=0.0):
        qml.RX(a, 0)
        qml.RY(b, 1)

    qc = from_pennylane(qfunc, args=(0.1,), kwargs={"b": 0.2})
    assert [float(i.operation.params[0]) for i in qc.data] == [0.1, 0.2]


# ------------------------------------------------------------------ measurements

def test_mid_circuit_measurement_reset_and_cond():
    def teleport(theta):
        qml.RY(theta, 0)
        qml.Hadamard(1)
        qml.CNOT([1, 2])
        qml.CNOT([0, 1])
        qml.Hadamard(0)
        m0 = qml.measure(0)
        m1 = qml.measure(1, reset=True)
        qml.cond(m1, qml.PauliX)(2)
        qml.cond(m0, qml.PauliZ)(2)
        return qml.probs(wires=[2])

    tape = qml.tape.make_qscript(teleport)(0.7)
    qc = from_pennylane(tape)
    names = [i.operation.name for i in qc.data]
    assert names.count("measure") == 3 and "reset" in names and names.count("if_else") == 2
    good = [math.cos(0.35), math.sin(0.35)]
    assert qassert.assert_state(tape, good, qubits=[2]).verdict == "pass"
    assert qassert.assert_state(tape, [good[0], -good[1]], qubits=[2]).verdict == "fail"
    assert qassert.assert_state(tape, [1, 0], qubits=[1]).verdict == "pass"  # reset


def test_cond_with_else_and_expressions():
    def f():
        qml.Hadamard(0)
        qml.Hadamard(1)
        a = qml.measure(0)
        b = qml.measure(1)
        qml.cond(a & ~b, qml.PauliX, qml.Identity)(2)
        qml.cond(a + b == 2, qml.PauliX)(3)
        qml.cond(a, qml.PauliX, qml.PauliZ)(4)
        return qml.state()

    tape = qml.tape.make_qscript(f)()
    # clbits: m0 = a, m1 = b. Wires 2, 3, 4 are qubits 2, 3, 4.
    # a=1,b=0 -> X on 2, X on 4. a=b=1 -> X on 3, X on 4. a=0 -> Z on 4 (no effect on |0>)
    r = qassert.assert_state(tape, {"00000": 0.25, "00010": 0.25, "10101": 0.25, "11011": 0.25}, qubits=[0, 1, 2, 3, 4])
    assert r.verdict == "pass", r.summary


def test_terminal_measurements():
    def f():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        return qml.probs(wires=[1, 0]), qml.expval(qml.PauliZ(0))

    qc = from_pennylane(f)
    assert [r.name for r in qc.cregs] == ["meas"]
    meas = [(qc.find_bit(i.qubits[0]).index, qc.find_bit(i.clbits[0]).index) for i in qc.data if i.operation.name == "measure"]
    assert meas == [(1, 0), (0, 1)]
    assert qc.metadata["qassert_conversion"]["ignored"] == ["expval(Z(0))"]
    assert from_pennylane(f, measurements=False).num_clbits == 0
    assert qassert.assert_state(qml.tape.make_qscript(f)(), "bell").verdict == "pass"


# ------------------------------------------------------------------ refused input

@pytest.mark.parametrize("make, match", [
    (lambda: [qml.Hadamard(0), qml.measure(0, postselect=1).measurements[0]], "post-selects"),
    (lambda: [qml.RX(np.array([0.1, 0.2]), 0)], "broadcast"),
    (lambda: [qml.PauliX(0), qml.StatePrep(np.array([0.6, 0.8]), 0)], "no earlier operation"),
    (lambda: [qml.Hadamard(0), qml.measure(0).measurements[0], qml.QubitDensityMatrix(np.eye(2) / 2, 1)],
     "not an operation|not supported"),
    (lambda: [qml.QFT(wires=range(11))], "could not be checked"),
])
def test_unsupported_operations_are_refused(make, match):
    with pytest.raises(ConversionError, match=match):
        from_pennylane(qml.tape.QuantumScript(make()))


def test_state_prep_on_fresh_wires():
    vec = np.array([0.6, 0, 0, 0.8j])
    tape = qml.tape.QuantumScript([qml.Hadamard(2), qml.StatePrep(vec, wires=[1, 0])])
    qc = from_pennylane(tape, wires=[0, 1, 2], big_endian=True)
    expected = np.kron(vec[[0, 2, 1, 3]], [1, 1]) / math.sqrt(2)  # wire order 0, 1, 2 (big-endian)
    assert np.max(np.abs(Statevector(qc).data - expected)) < ATOL
    assert qassert.assert_state(qc, expected, up_to_global_phase=False).verdict == "pass"


def test_basis_state_only_on_fresh_wires():
    qc = from_pennylane(qml.tape.QuantumScript([qml.BasisState(np.array([1, 0, 1]), [0, 1, 2])]))
    assert np.allclose(Statevector(qc).data[0b101], 1)
    with pytest.raises(ConversionError, match="no earlier"):
        from_pennylane(qml.tape.QuantumScript([qml.PauliX(0), qml.BasisState(np.array([1]), [0])]))


def test_wide_known_operations_convert_without_a_matrix():
    tape = qml.tape.QuantumScript([qml.MultiControlledX(wires=range(12)), qml.MultiRZ(0.3, wires=range(12))])
    qc = from_pennylane(tape)
    assert qc.count_ops()["mcx"] == 1


def test_errors_become_results_in_the_checks():
    tape = qml.tape.QuantumScript([qml.PauliX(0), qml.StatePrep(np.array([0.6, 0.8]), 0)])
    r = qassert.assert_state(tape, [0.6, 0.8])
    assert r.verdict == "error" and r.findings[0].code == "QA901" and "engine" in r.details


# ------------------------------------------------------------------ integration

def test_pennylane_accepted_everywhere():
    dev = qml.device("default.qubit", wires=2)

    @qml.qnode(dev)
    def bell():
        qml.Hadamard(0)
        qml.CNOT([0, 1])
        return qml.probs()

    ref = QuantumCircuit(2)
    ref.h(0)
    ref.cx(0, 1)
    tape = qml.workflow.construct_tape(bell)()
    for obj in (bell, tape):
        assert qassert.assert_state(obj, "bell").verdict == "pass"
        assert qassert.equiv(obj, ref).verdict == "pass"
        assert qassert.trace(obj).verdict == "pass"
        assert qassert.cost(obj).verdict == "pass"
        assert isinstance(load_circuit(obj), QuantumCircuit)
        assert isinstance(load_target(obj), QuantumCircuit)
    assert qassert.run_check("assert_state", bell, "bell", timeout=30, inline_max_qubits=0).verdict == "pass"
    # PennyLane arrays as targets are amplitudes, not circuits
    from pennylane import numpy as pnp

    assert qassert.assert_state(ref, pnp.array([1, 0, 0, 1]) / math.sqrt(2)).verdict == "pass"


def test_cirq_and_pennylane_agree():
    cirq = pytest.importorskip("cirq")
    q = cirq.LineQubit.range(3)
    c = cirq.Circuit(cirq.H(q[0]), cirq.CNOT(q[0], q[1]), cirq.X(q[2])**0.5, cirq.CZ(q[1], q[2])**0.25)
    tape = qml.tape.QuantumScript([qml.Hadamard(0), qml.CNOT([0, 1]), qml.SX(2), qml.ControlledPhaseShift(math.pi / 4, [1, 2])])
    assert qassert.equiv(c, tape, up_to_global_phase=False).verdict == "pass"


def test_python_file_with_pennylane(tmp_path):
    f = tmp_path / "qfunc.py"
    f.write_text("import pennylane as qml\ndef circuit():\n    qml.Hadamard(0)\n    qml.CNOT([0, 1])\n"
                 "    return qml.state()\n")
    assert load_circuit(str(f)).count_ops() == {"h": 1, "cx": 1}
    g = tmp_path / "qnode.py"
    g.write_text("import pennylane as qml\ndev = qml.device('default.qubit', wires=2)\n"
                 "@qml.qnode(dev)\ndef bell():\n    qml.Hadamard(0)\n    qml.CNOT([0, 1])\n    return qml.probs()\n")
    qc = load_circuit(str(g))
    assert qc.count_ops() == {"h": 1, "cx": 1, "measure": 2}
    assert qassert.assert_state(qc, "bell").verdict == "pass"
    # A qiskit build() keeps working when PennyLane is loaded.
    h = tmp_path / "qiskit_build.py"
    h.write_text("from qiskit import QuantumCircuit\ndef build():\n    qc = QuantumCircuit(1)\n    qc.x(0)\n    return qc\n")
    assert load_circuit(str(h)).count_ops() == {"x": 1}


def test_assert_function_accepts_pennylane_tape():
    tape = qml.tape.QuantumScript([qml.Toffoli(wires=[0, 1, 2])])
    assert qassert.assert_function(tape, "x[0] & x[1]", inputs=[0, 1], outputs=[2]).verdict == "pass"
