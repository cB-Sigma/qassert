"""Regressions for wrong Qiskit Aer results (qassert 0.3.1).

qiskit-aer (seen in 0.17.2 and 0.18.4) applies a one-qubit matrix that is exactly ``diag(i, 1)`` or
``diag(-i, 1)`` with its two entries swapped. Gate fusion, on by default from 15 qubits, produces such
matrices from ordinary gates (``x; sdg; x`` is ``diag(-i, 1)``), so qassert 0.3.0's ``aer`` engine
returned wrong states for Clifford circuits of 15+ qubits, and ``assert_state`` reported a wrong "fail"
(confidence exact) for 25..28-qubit Clifford circuits under ``engine="auto"``. The adapter now runs Aer
without fusion and never hands it the two matrices; ``auto`` tries the stabilizer engine first for wide
Clifford circuits.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
from qiskit import QuantumCircuit, qpy
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Operator, Pauli, StabilizerState, Statevector

import qassert
import qassert.engines as engines
from qassert.core import _sim
from qassert.engines.base import STATEVECTOR

pytestmark = pytest.mark.bundled_engines

HAS_AER = True
try:  # noqa: SIM105
    import qiskit_aer  # noqa: F401
except ImportError:  # pragma: no cover - the no-extras CI job
    HAS_AER = False
needs_aer = pytest.mark.skipif(not HAS_AER, reason="qiskit-aer is not installed")

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def _circuit(n, gates):
    qc = QuantumCircuit(n)
    for name, *args in gates:
        getattr(qc, name)(*args)
    return qc


def _aer_state(qc):
    return engines.get("aer").statevector(_sim.prepare(qc))


def _needs_width(n):
    if engines.get("aer").capabilities[STATEVECTOR].max_qubits < n:
        pytest.skip(f"not enough memory for a {n}-qubit statevector here")


@needs_aer
def test_every_aer_simulator_runs_without_fusion():
    from qassert.engines import aer as aer_module

    assert aer_module.SIMULATOR_OPTIONS["fusion_enable"] is False
    engine = engines.get("aer")
    for method in ("statevector", "unitary"):
        assert engine._simulator(method).options.fusion_enable is False


@needs_aer
@pytest.mark.parametrize("n", [15, 16, 20])
@pytest.mark.parametrize(
    "gates",
    [
        [("x", 1), ("sdg", 1), ("x", 1)],  # diag(-i, 1): only the global phase was wrong
        [("sxdg", 0), ("swap", 1, 0), ("x", 1), ("sdg", 1), ("x", 1)],  # a relative phase: fidelity 0
        [("h", 0), ("y", 1), ("s", 1), ("y", 1)],
    ],
    ids=["x-sdg-x", "sxdg-swap-x-sdg-x", "h-y-s-y"],
)
def test_fusion_patterns_are_simulated_exactly(n, gates):
    qc = _circuit(n, gates)
    assert np.max(np.abs(_aer_state(qc) - Statevector(qc).data)) <= 1e-12
    result = qassert.assert_state(qc, Statevector(qc).data, up_to_global_phase=False, engine="aer")
    assert result.verdict == "pass", result.summary


@needs_aer
@pytest.mark.parametrize("entry", [1j, -1j])
def test_matrices_the_aer_kernel_misapplies_are_avoided(entry):
    """diag(+-i, 1) as a custom gate, a UnitaryGate and a definition's global phase, at any width."""
    matrix = np.diag([entry, 1])
    custom = QuantumCircuit(1, name="phase_on_zero")
    custom.x(0)
    custom.p(-np.pi / 2 if entry == 1j else np.pi / 2, 0)
    custom.x(0)
    custom.global_phase = 0.0
    for n in (2, 15):
        qc = QuantumCircuit(n)
        qc.h(range(n))
        qc.append(UnitaryGate(matrix), [0])
        qc.append(UnitaryGate(matrix), [n - 1])
        qc.append(custom.to_gate(), [1])
        assert np.max(np.abs(_aer_state(qc) - Statevector(qc).data)) <= 1e-12
    qc = QuantumCircuit(3)
    qc.append(UnitaryGate(matrix), [1])
    qc.h(0)
    assert np.max(np.abs(engines.get("aer").unitary(_sim.prepare(qc)) - Operator(qc).data)) <= 1e-12


@needs_aer
def test_unitaries_of_8_to_12_qubits_are_exact():
    """Fusion of unitaries starts at 8 qubits: the same pattern broke engine='aer' in equiv."""
    for n in (8, 10):
        qc = _circuit(n, [("sxdg", 0), ("swap", 1, 0), ("x", 1), ("sdg", 1), ("x", 1)])
        assert np.max(np.abs(engines.get("aer").unitary(_sim.prepare(qc)) - Operator(qc).data)) <= 1e-12
        assert qassert.equiv(qc, qc.copy(), engine="aer").verdict == "pass"


def _load_repro():
    with open(os.path.join(DATA, "aer_clifford_25q.qpy"), "rb") as handle:
        return qpy.load(handle)[0]


@needs_aer
def test_the_25_qubit_clifford_repro_passes_with_aer_and_auto():
    circuit = _load_repro()
    assert circuit.num_qubits == 25
    _needs_width(25)
    forced = qassert.assert_state(circuit, circuit.copy(), engine="aer")
    assert forced.verdict == "pass" and forced.details["engine"]["name"] == "aer", forced.summary
    assert forced.metrics["fidelity"] == pytest.approx(1.0, abs=1e-9)
    auto = qassert.assert_state(circuit, circuit.copy())
    assert auto.verdict == "pass" and auto.confidence == "exact", auto.summary
    assert auto.details["engine"]["name"] == "stabilizer"


@needs_aer
def test_auto_prefers_the_stabilizer_engine_for_wide_clifford_circuits():
    n = _sim.MAX_STATEVECTOR_QUBITS + 1
    _needs_width(n)
    good = _circuit(n, [("h", 0)] + [("cx", 0, i) for i in range(1, n)] + [("x", 1), ("sdg", 1), ("x", 1)])
    target = good.copy()
    result = qassert.assert_state(good, target)
    assert result.verdict == "pass" and result.details["engine"]["name"] == "stabilizer"
    assert "tried before 'aer'" in result.details["engine"]["selection"]["reason"]
    bad = good.copy()
    bad.z(3)
    result = qassert.assert_state(bad, target)
    assert result.verdict == "fail" and result.details["engine"]["name"] == "stabilizer"
    # what the stabilizer comparison cannot decide still goes to the dense engine, now correct
    result = qassert.assert_state(good, target, up_to_global_phase=False)
    assert result.verdict == "pass" and result.details["engine"]["name"] == "aer", result.summary


CLIFFORD_1Q = ["h", "s", "sdg", "x", "y", "z", "sx", "sxdg", "id"]
CLIFFORD_2Q = ["cx", "cz", "cy", "swap", "iswap", "ecr", "dcx"]
QUARTER = [0.0, np.pi / 2, np.pi, -np.pi / 2]


def random_clifford_t(n, size, seed, t_gates):
    """Random circuit of Clifford gates (and T / Tdg when ``t_gates``), with runs that fusion merges."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(size):
        kind = rng.random()
        if kind < 0.45:
            getattr(qc, CLIFFORD_1Q[rng.integers(len(CLIFFORD_1Q))])(int(rng.integers(n)))
        elif kind < 0.6:
            q = int(rng.integers(n))
            getattr(qc, ["rz", "p", "rx", "ry"][rng.integers(4)])(QUARTER[rng.integers(4)], q)
        elif kind < 0.7:  # a conjugated phase on one qubit, the pattern behind the Aer defect
            q = int(rng.integers(n))
            outer = ["x", "y", "h"][rng.integers(3)]
            getattr(qc, outer)(q)
            getattr(qc, ["s", "sdg", "z"][rng.integers(3)])(q)
            getattr(qc, outer)(q)
        elif t_gates and kind < 0.8:
            getattr(qc, ["t", "tdg"][rng.integers(2)])(int(rng.integers(n)))
        else:
            a, b = (int(x) for x in rng.choice(n, size=2, replace=False))
            getattr(qc, CLIFFORD_2Q[rng.integers(len(CLIFFORD_2Q))])(a, b)
    return qc


@needs_aer
@pytest.mark.parametrize("seed", range(36))
def test_aer_agrees_with_the_dense_and_stabilizer_engines_on_wide_random_circuits(seed):
    """Seeded differential test, 15-20 qubits: Clifford circuits (even seeds) and Clifford+T (odd)."""
    n = 15 + seed % 6
    t_gates = seed % 2 == 1
    qc = random_clifford_t(n, 40 + 3 * (seed % 5), 1000 + seed, t_gates)
    prepared = _sim.prepare(qc)
    aer_state = engines.get("aer").statevector(prepared)
    dense = engines.get("statevector").statevector(prepared)
    assert np.max(np.abs(aer_state - dense)) <= 1e-10, seed
    result = qassert.assert_state(qc, qc.copy(), engine="aer")
    assert result.verdict == "pass", (seed, result.summary)
    if not t_gates:
        stabilizer = qassert.assert_state(qc, qc.copy(), engine="stabilizer")
        assert stabilizer.verdict == "pass", (seed, stabilizer.summary)
        # Aer's state is stabilised by every stabilizer of the state the stabilizer engine computes
        state = Statevector(aer_state)
        for label in StabilizerState(qc).clifford.to_labels(mode="S"):
            assert abs(state.expectation_value(Pauli(label)) - 1.0) <= 1e-9, (seed, label)
