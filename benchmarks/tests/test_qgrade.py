"""The grader library is itself validated: its numpy gate definitions are checked
against qiskit.quantum_info, and its assertions are checked on known cases."""
import math

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

import qgrade as g

ONE_Q = ["id", "h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx"]
ONE_Q_PARAM = ["rx", "ry", "rz", "p"]
TWO_Q = ["cx", "cy", "cz", "ch", "swap"]
TWO_Q_PARAM = ["crx", "cry", "crz", "cp"]


@pytest.mark.parametrize("name", ONE_Q + TWO_Q + ["ccx", "ccz", "cswap"])
def test_fixed_gate_matrices_match_qiskit(name):
    n = {1: 1, 2: 2, 3: 3}[int(math.log2(g.gate_matrix(name).shape[0]))]
    qc = QuantumCircuit(n)
    getattr(qc, name)(*range(n))
    assert np.allclose(Operator(qc).data, g.gate_matrix(name), atol=1e-12)   # exact, global phase included


@pytest.mark.parametrize("name", ONE_Q_PARAM + TWO_Q_PARAM)
@pytest.mark.parametrize("theta", [0.37, -1.9, math.pi])
def test_parametric_gate_matrices_match_qiskit(name, theta):
    n = 1 if name in ONE_Q_PARAM else 2
    qc = QuantumCircuit(n)
    getattr(qc, name)(theta, *range(n))
    assert np.allclose(Operator(qc).data, g.gate_matrix(name, [theta]), atol=1e-12)


def test_np_unitary_matches_qiskit_on_mixed_circuit():
    ops = [("h", [2]), ("cx", [2, 0]), ("rz", [1], [0.3]), ("ccx", [3, 0, 1]), ("swap", [1, 3]), ("cry", [0, 2], [1.1]),
           ("t", [3]), ("cz", [1, 2]), ("cp", [3, 0], [-0.7]), ("sx", [1]), ("y", [0])]
    assert np.allclose(Operator(g.circuit_from_ops(4, ops)).data, g.np_unitary(4, ops), atol=1e-12)


def test_embed_is_little_endian():
    # X on qubit 0 of 2 qubits maps index 0 -> 1 (qubit 0 is the least significant bit)
    u = g.embed(2, g.gate_matrix("x"), [0])
    assert u[1, 0] == 1 and u[3, 2] == 1 and u[2, 0] == 0


def test_perm_unitary_rejects_non_bijection():
    with pytest.raises(AssertionError):
        g.perm_unitary(2, lambda i: 0)


def test_assert_state_global_phase_and_relative_phase():
    plus = np.array([1, 1]) / math.sqrt(2)
    g.assert_state(1j * plus, plus)                                   # global phase accepted
    with pytest.raises(AssertionError):
        g.assert_state(1j * plus, plus, global_phase_ok=False)        # ... unless exactness is asked for
    with pytest.raises(AssertionError):
        g.assert_state(np.array([1, -1]) / math.sqrt(2), plus)        # relative phase is never accepted
    with pytest.raises(AssertionError):
        g.assert_state(np.array([1, 1]), plus)                        # unnormalised


def test_assert_unitary_global_phase_and_relative_phase():
    rz, p = g.gate_matrix("rz", [0.8]), g.gate_matrix("p", [0.8])
    g.assert_unitary(rz, p)
    with pytest.raises(AssertionError):
        g.assert_unitary(rz, p, global_phase_ok=False)
    with pytest.raises(AssertionError):
        g.assert_unitary(g.gate_matrix("crz", [0.8]), g.gate_matrix("cp", [0.8]))
    with pytest.raises(AssertionError):
        g.assert_unitary(g.gate_matrix("x"), g.gate_matrix("z"))      # trace of product is zero


def test_tolerance_is_tight_but_not_brittle():
    target = np.array([1, 1]) / math.sqrt(2)
    off = np.array([math.cos(math.pi / 4 + 1e-9), math.sin(math.pi / 4 + 1e-9)])
    g.assert_state(off, target)                                       # float noise passes
    off = np.array([math.cos(math.pi / 4 + 1e-2), math.sin(math.pi / 4 + 1e-2)])
    with pytest.raises(AssertionError):
        g.assert_state(off, target)                                   # a 0.01 rad error does not


def test_built_from_gates_finds_nested_loaders():
    inner = QuantumCircuit(2)
    inner.initialize([0, 1, 0, 0], [0, 1])
    outer = QuantumCircuit(2)
    outer.append(inner.to_instruction(), [0, 1])
    with pytest.raises(AssertionError):
        g.assert_built_from_gates(outer)
    ok = QuantumCircuit(3)
    ok.h(0)
    ok.mcx([0, 1], 2)
    ok.cry(0.3, 0, 1)
    g.assert_built_from_gates(ok)


def test_clbit_distribution_order_and_mapping():
    qc = QuantumCircuit(3, 2)
    qc.x(0)
    qc.h(2)
    qc.measure(0, 1)      # qubit 0 (=1) -> clbit 1 (left character of a 2-bit key)
    qc.measure(2, 0)      # qubit 2 (50/50) -> clbit 0 (right character)
    dist = g.clbit_distribution(qc)
    assert set(dist) == {"10", "11"}
    assert abs(dist["10"] - 0.5) < 1e-12 and abs(dist["11"] - 0.5) < 1e-12


def test_clbit_distribution_rejects_gate_after_measure():
    qc = QuantumCircuit(1, 1)
    qc.measure(0, 0)
    qc.x(0)
    with pytest.raises(AssertionError):
        g.clbit_distribution(qc)
