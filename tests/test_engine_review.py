"""Adversarial tests of the engine system: every one of them pins a way a wrong verdict (or a crash)
could be produced, by an engine, by the verdict rule or by a circuit built to mislead.

The tests run with the bundled adapters (``aer``, ``mps``) enabled.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import get_standard_gate_name_mapping
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector

import qassert
from qassert.core import _mps, _sim
from qassert.engines import qcec as qcec_engine
from qassert.engines import registry
from qassert.engines.base import (
    EQUIVALENCE,
    QUERY_STATE,
    STATEVECTOR,
    TRAJECTORY,
    UNITARY,
    Bounded,
    Capability,
    Engine,
    EquivalenceOutcome,
)
from qassert.engines.mps import MpsEngine

pytestmark = pytest.mark.bundled_engines

HAS_AER = True
try:  # noqa: SIM105
    import qiskit_aer  # noqa: F401
except ImportError:  # pragma: no cover - the no-extras CI job
    HAS_AER = False
needs_aer = pytest.mark.skipif(not HAS_AER, reason="qiskit-aer is not installed")


@pytest.fixture
def register():
    added = []

    def add(engine):
        registry.register(engine)
        added.append(engine.name)
        return engine

    yield add
    for name in added:
        registry.unregister(name)


class Crafted(Engine):
    """An engine whose single operation returns whatever ``fn`` returns."""

    version = "1"
    implementation = "crafted"

    def __init__(self, name, guarantee, fn, operation=STATEVECTOR):
        self.name = name
        self.fn = fn
        self.capabilities = {operation: Capability(operation, guarantee)}

    def estimate(self, circuit, operation, *, num_qubits=None):
        return 1.0 if operation in self.capabilities else None

    def statevector(self, prepared, initial=None):
        return self.fn(prepared)

    def unitary(self, prepared):
        return self.fn(prepared)

    def trajectory(self, prepared):
        return self.fn(prepared)

    def equivalence(self, a, b, *, atol, timeout, tolerance_factor=1.0):
        return self.fn(a)


class QueryOnlyMps(MpsEngine):
    """The MPS engine with only ``query_state``: the wide path of ``assert_state`` on small circuits."""

    def __init__(self, max_bond, name):
        super().__init__(name=name, max_bond=max_bond)
        self.capabilities = {QUERY_STATE: self.capabilities[QUERY_STATE]}


def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def chain(n, gate=None):
    """GHZ-like chain with ``gate`` (default: S) on qubit 0 after the Hadamard."""
    qc = QuantumCircuit(n)
    qc.h(0)
    if gate is None:
        qc.s(0)
    else:
        qc.append(gate, [0])
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


def fake_gate(name, build):
    """A user-defined one-qubit gate called ``name`` whose definition is ``build(circuit)``."""
    inner = QuantumCircuit(1)
    build(inner)
    gate = inner.to_gate()
    gate.name = name
    return gate


# --------------------------------------------------------------------------- mps: gate matrices


def nested_gate_circuit(seed, n=6):
    """Gates on three and four qubits, standard and user-defined: all are expanded through their
    definitions, whose operations qiskit creates anew on every access."""
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(12):
        q = [int(x) for x in rng.permutation(n)[:4]]
        kind = int(rng.integers(5))
        if kind == 0:
            qc.ccx(*q[:3])
        elif kind == 1:
            qc.mcx(q[:3], q[3])
        elif kind == 2:
            qc.cswap(*q[:3])
        elif kind == 3:
            qc.rccx(*q[:3])
        else:
            sub = random_circuit(3, 3, max_operands=2, seed=int(rng.integers(10**6)))
            qc.append(sub.to_gate(), q[:3])
        qc.ry(float(rng.uniform(0, 3)), q[0])
    return qc


def test_mps_applies_the_right_matrix_to_every_gate_of_a_definition():
    """The simulator cached gate matrices by ``id()`` of operations that are temporaries; a collected
    operation's id is reused by the next one, which then got the matrix of a different gate (a wrong
    state with an error bound of 1e-14, or a spurious "not unitary")."""
    for seed in range(40):
        qc = nested_gate_circuit(seed)
        prepared = _sim.prepare(qc)
        run = _mps.Simulator(max_bond=1024).run(prepared)
        error = float(np.linalg.norm(run.state.to_dense() - Statevector(qc).data))
        assert error <= 1e-10 and run.error_bound <= 1e-10, (seed, error, run.error_bound)


def test_forced_mps_never_contradicts_the_dense_engine_on_composite_gates():
    for seed in range(12):
        qc = nested_gate_circuit(100 + seed, n=5)
        target = Statevector(qc).data
        same = qassert.assert_state(qc, target, engine="mps")
        assert same.verdict == "pass", (seed, str(same))
        wrong = qc.copy()
        wrong.rz(0.3, 0)
        wrong.rx(0.2, 1)
        assert qassert.assert_state(wrong, target).verdict == "fail"
        other = qassert.assert_state(wrong, target, engine="mps")
        assert other.verdict == "fail", (seed, str(other))


# --------------------------------------------------------------------------- gates named like standard gates


def test_a_user_gate_named_like_a_clifford_gate_is_not_simulated_as_that_gate():
    """A gate that is a T but is called "s": qiskit's stabilizer simulation goes by the name."""
    impostor = fake_gate("s", lambda c: c.t(0))
    assert not _sim.is_standard_gate(impostor) and _sim.is_standard_gate(chain(2).data[1].operation)
    small, reference = chain(3, impostor), chain(3)
    for engine in ("auto", "statevector", "mps", "cross-check") + (("aer",) if HAS_AER else ()):
        result = qassert.assert_state(small, reference, engine=engine)
        assert result.verdict == "fail", (engine, str(result))
    forced = qassert.assert_state(small, reference, engine="stabilizer")
    assert forced.verdict != "pass", str(forced)
    # the honest circuit is still a stabilizer pass
    assert qassert.assert_state(chain(3), reference, engine="stabilizer").verdict == "pass"


def test_a_wide_circuit_with_an_impostor_gate_never_passes(monkeypatch):
    impostor = fake_gate("s", lambda c: c.t(0))
    wrapped = QuantumCircuit(1)
    wrapped.append(impostor, [0])
    nested = wrapped.to_gate()
    nested.name = "wrapped"
    for gate in (impostor, nested):
        wide, reference = chain(30, gate), chain(30)
        assert _sim.impersonated_gate(_sim.prepare(wide)) == "s"
        result = qassert.assert_state(wide, reference)
        assert result.verdict == "fail", str(result)  # the mps engine simulates the gate that is there
        monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer,mps")
        registry.refresh()
        result = qassert.assert_state(wide, reference)
        assert result.verdict == "inconclusive", str(result)
        result = qassert.assert_state(wide, reference, engine="stabilizer")
        assert result.verdict != "pass", str(result)
        equal = qassert.equiv(wide, reference, timeout=20)
        assert equal.verdict == "inconclusive" and "named 's'" in equal.summary, str(equal)
        monkeypatch.delenv("QASSERT_DISABLE_ENGINES")
        registry.refresh()
    assert _sim.impersonated_gate(_sim.prepare(chain(30))) is None
    assert qassert.equiv(chain(30), chain(30), timeout=60).verdict == "pass"


def test_qcec_is_not_given_gates_it_would_identify_by_name():
    impostor = fake_gate("h", lambda c: c.rx(0.3, 0))
    a = QuantumCircuit(12)
    a.h(range(12))
    b = QuantumCircuit(12)
    for q in range(12):
        b.append(impostor, [q])
    result = qassert.equiv(a, b, method="qcec", timeout=20)
    assert result.verdict == "inconclusive" and result.details["engine"]["name"] is None, str(result)
    assert qassert.equiv(a, b, method="operator").verdict == "fail"
    # library gates under their own names, open controls and user gates with their own names are fine
    c = QuantumCircuit(12)
    c.h(range(12))
    c.mcx([0, 1, 2, 3, 4, 5], 6)
    c.append(fake_gate("my_gate", lambda g: g.t(0)).control(1, ctrl_state=0), [3, 4])
    c.cx(0, 1, ctrl_state=0)
    assert _sim.impersonated_gate(_sim.prepare(c)) is None
    assert qassert.equiv(c, c.copy(), method="qcec", timeout=60).verdict == "pass"


def test_two_user_gates_with_one_name_are_judged_separately():
    """The bound on what qiskit's stabilizer simulation gets wrong was cached by (name, width,
    parameters): a second, different gate of the same name inherited the first one's bound of zero."""
    honest = QuantumCircuit(1)
    honest.s(0)
    first = honest.to_gate()
    first.name = "phase_gate"
    hidden = QuantumCircuit(1)
    hidden.append(fake_gate("s", lambda c: c.t(0)), [0])
    second = hidden.to_gate()
    second.name = "phase_gate"
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.h(1)
    qc.append(first, [1])
    qc.append(second, [0])
    qc.cx(0, 1)
    target = QuantumCircuit(2)
    target.h(0)
    target.h(1)
    target.s(1)
    target.s(0)
    target.cx(0, 1)
    assert qassert.assert_state(qc, target).verdict == "fail"
    result = qassert.assert_state(qc, target, engine="stabilizer")
    assert result.verdict != "pass", str(result)


# --------------------------------------------------------------------------- verdict rule and misbehaving engines


def routed_bell(ancilla_angle):
    """A transpiled Bell circuit on three wires whose ancilla is rotated by ``ancilla_angle``."""
    routed = transpile(bell(), coupling_map=[[0, 1], [1, 2]], initial_layout=[0, 1], basis_gates=["cx", "u"],
                       optimization_level=0)
    assert routed.num_qubits == 3 and routed.layout is not None
    routed.ry(2 * ancilla_angle, 2)
    return routed


def test_a_bounded_pass_needs_the_ancilla_leakage_to_clear_the_bound_too(register):
    """A pass says that the ancillas end in |0> *and* that the state matches. The engine's state has a
    leakage norm of 0.09 <= atol and an error bound of 0.05; the true circuit leaks 0.13 > atol."""
    atol = 0.1
    seen, truth = routed_bell(0.09), routed_bell(0.13)
    stand_in = _sim.simulate(_sim.prepare(seen))
    assert float(np.linalg.norm(Statevector(truth).data - Statevector(seen).data)) < 0.05

    register(Crafted("approx", "bounded", lambda prepared: Bounded(stand_in, 0.05)))
    assert qassert.assert_state(truth, "bell", atol=atol, engine="statevector").verdict == "fail"
    result = qassert.assert_state(truth, "bell", atol=atol, engine="approx")
    assert result.verdict == "inconclusive" and result.findings[0].code == "QA908", str(result)
    # with a bound that leaves room it is a pass
    register(Crafted("tight", "bounded", lambda prepared: Bounded(_sim.simulate(prepared), 0.005)))
    assert qassert.assert_state(seen, "bell", atol=atol, engine="tight").verdict == "pass"


def test_an_error_bound_from_an_engine_that_declares_exact_is_honoured(register):
    """A single result can be weaker than the declared guarantee, never stronger."""
    for name, bound in (("loose", 0.5), ("unbounded", math.inf)):
        register(Crafted(name, "exact", lambda prepared, e=bound: Bounded(_sim.simulate(prepared), e)))
        result = qassert.assert_state(bell(), "bell", engine=name)
        assert result.verdict == "inconclusive" and result.findings[0].code == "QA908", str(result)
        assert result.details["engine"]["guarantee"] == "bounded"
    register(Crafted("zero-bound", "exact", lambda prepared: Bounded(_sim.simulate(prepared), 0.0)))
    result = qassert.assert_state(bell(), "bell", engine="zero-bound")
    assert result.verdict == "pass" and result.confidence == "exact"
    register(Crafted("loose-u", "exact", lambda prepared: Bounded(_sim.unitary(prepared), 0.5), UNITARY))
    assert qassert.equiv(bell(), bell(), engine="loose-u").verdict == "inconclusive"


@pytest.mark.parametrize(
    "make",
    [
        lambda prepared: np.zeros(2**prepared.num_qubits, dtype=complex),
        lambda prepared: 5.0 * _sim.simulate(prepared),
        lambda prepared: Bounded(0.5 * _sim.simulate(prepared), 0.1),
    ],
    ids=["zero-vector", "norm-5", "norm-outside-its-bound"],
)
def test_a_statevector_that_is_not_normalised_is_an_engine_fault(register, make):
    """The comparison up to a global phase measures the part of the state orthogonal to the target:
    it is zero for the zero vector, which therefore "matched" every target."""
    register(Crafted("broken", "exact" if make(_sim.prepare(bell())).__class__ is not Bounded else "bounded", make))
    for target in ("bell", [1, 0, 0, 0], {"00": 0.5, "11": 0.5}):
        result = qassert.assert_state(bell(), target, engine="broken")
        assert result.verdict == "error" and result.findings[0].code == "QA906", str(result)


def test_garbage_from_an_engine_is_an_error_and_never_a_traceback(register):
    a = QuantumCircuit(12)
    a.h(range(12))
    b = a.copy()
    b.z(0)
    for i, value in enumerate((None, "equivalent", 1)):
        register(Crafted(f"eq{i}", "formal", lambda circuit, v=value: v, EQUIVALENCE))
        result = qassert.equiv(a, b, engine=f"eq{i}")
        assert result.verdict == "error" and result.findings[0].code == "QA906", str(result)
    register(Crafted("eq-unknown", "formal", lambda circuit: EquivalenceOutcome("certainly"), EQUIVALENCE))
    assert qassert.equiv(a, a.copy(), engine="eq-unknown").verdict == "inconclusive"

    qc = bell()
    steps = [state for _op, state in registry.get("statevector").trajectory(_sim.prepare(qc))]
    bad_trajectories = (
        lambda prepared: [1, 2],
        lambda prepared: [(None, steps[0]), (None, steps[1])],
        lambda prepared: [(prepared.ops[0], steps[0])],  # stops early
        lambda prepared: [(prepared.ops[1], steps[1]), (prepared.ops[0], steps[0])],
        lambda prepared: [(prepared.ops[0], steps[0]), (prepared.ops[1], 0 * steps[1])],
    )
    for i, make in enumerate(bad_trajectories):
        register(Crafted(f"tr{i}", "exact", make, TRAJECTORY))
        result = qassert.trace(qc, engine=f"tr{i}")
        assert result.verdict == "error" and result.findings[0].code == "QA906", (i, str(result))
    register(Crafted("tr-ok", "exact", lambda prepared: list(zip(prepared.ops, steps)), TRAJECTORY))
    good = qassert.trace(qc, engine="tr-ok")
    assert good.verdict == qassert.trace(qc).verdict and good.details["steps"] == qassert.trace(qc).details["steps"]

    register(Crafted("u-zero", "exact", lambda prepared: np.zeros((4, 4), dtype=complex), UNITARY))
    result = qassert.equiv(qc, qc.copy(), engine="u-zero")
    assert result.verdict == "error" and result.findings[0].code == "QA906", str(result)


def test_an_approximate_engine_that_gives_up_is_inconclusive_not_a_dynamic_circuit(register):
    """The MPS engine stops once its error bound exceeds 1. That used to be handled like "the
    circuit is not unitary", and ended in QA906 "this input needs 'dynamic'"."""
    register(MpsEngine(name="mps1", max_bond=1))
    qc = random_circuit(10, 16, max_operands=2, seed=4)
    with pytest.raises(_mps.MpsUnsupported, match="error bound exceeded"):
        _mps.Simulator(max_bond=1).run(_sim.prepare(qc))
    result = qassert.assert_state(qc, Statevector(qc).data, engine="mps1")
    assert result.verdict == "inconclusive" and result.findings[0].code == "QA902", str(result)
    assert "could not simulate" in result.summary and result.details["engine"]["name"] == "mps1"


# --------------------------------------------------------------------------- mps: soundness of verdicts


def _marginal(state, n, qubits):
    return np.sum(np.abs(_sim.select_qubits(state, list(qubits), n)) ** 2, axis=1)


def test_mps_verdicts_with_tiny_bond_caps_agree_with_exact_simulation(register):
    """Forced truncation (bond dimension 1-4) on both paths of ``assert_state``: marginal
    probabilities of qubit subsets in any order, and states with and without the global phase.
    A pass or a fail must be what the exact state gives; anything else is "inconclusive"."""
    for chi in (1, 2, 3, 4):
        register(QueryOnlyMps(chi, f"q{chi}"))
        register(MpsEngine(name=f"d{chi}", max_bond=chi))
    rng = np.random.default_rng(11)
    counts = {"pass": 0, "fail": 0, "inconclusive": 0}

    def check(result, truth, atol, what):
        assert result.verdict in counts, (what, str(result))
        assert not (result.verdict == "pass" and truth > atol + 1e-9), (what, truth, str(result))
        assert not (result.verdict == "fail" and truth <= atol - 1e-9), (what, truth, str(result))
        counts[result.verdict] += 1

    for seed in range(48):
        n = 3 + seed % 7
        chi = 1 + seed % 4
        qc = random_circuit(n, 2 + seed % 4, max_operands=3, seed=9000 + seed)
        qc.global_phase = 0.3 * seed
        exact = Statevector(qc).data
        atol = (1e-6, 0.02, 0.1, 0.3)[seed % 4]
        k = int(rng.integers(1, min(n, 4) + 1))
        sel = [int(x) for x in rng.permutation(n)[:k]]
        q = _marginal(exact, n, sel)
        shift = min(float(rng.uniform(0, 1)) * atol * float(rng.choice([0, 0.5, 1.5, 3])), float(np.max(q)))
        q[int(np.argmax(q))] -= shift
        q[int(np.argmin(q))] += shift
        probs = {format(x, f"0{k}b"): float(v) for x, v in enumerate(q) if v > 0}
        tv = 0.5 * float(np.sum(np.abs(_marginal(exact, n, sel) - q)))
        other = qc.copy()
        other.rz(float(rng.uniform(0, 3)) * atol, int(rng.integers(n)))
        other.global_phase += float(rng.choice([0, atol / 2, 0.5]))
        t = Statevector(other).data
        free = min(1.0, float(np.linalg.norm(exact - t * np.vdot(t, exact))))
        strict = float(np.linalg.norm(exact - t))
        for engine in (f"q{chi}", f"d{chi}"):
            result = qassert.assert_state(qc, probs, qubits=sel, engine=engine, atol=atol)
            check(result, tv, atol, (seed, engine, "probabilities", sel))
            for target in (other, t):
                check(qassert.assert_state(qc, target, engine=engine, atol=atol), free, atol, (seed, engine, "state"))
                check(
                    qassert.assert_state(qc, target, engine=engine, atol=atol, up_to_global_phase=False),
                    strict, atol, (seed, engine, "strict"),
                )
    assert counts["pass"] >= 100 and counts["fail"] >= 40 and counts["inconclusive"] >= 40, counts


# --------------------------------------------------------------------------- aer


@needs_aer
def test_aer_agrees_with_the_dense_engine_on_every_standard_gate():
    """Each Qiskit standard gate with random parameters on permuted qubits, plus gates that only look
    standard: statevector (also from a random initial state), unitary and trajectory, phase included."""
    aer, dense = registry.get("aer"), registry.get("statevector")
    rng = np.random.default_rng(3)
    circuits = []
    for name, gate in sorted(get_standard_gate_name_mapping().items()):
        if name in ("measure", "reset", "delay"):
            continue
        k = gate.num_qubits
        qc = QuantumCircuit(k + 2, global_phase=0.7)
        for q in range(k + 2):
            qc.ry(0.3 + q, q)
            qc.rz(0.2 * q + 0.1, q)
        qc.append(gate, [int(x) for x in rng.permutation(k + 2)[:k]])
        qc = qc.assign_parameters({p: float(rng.uniform(-3, 3)) for p in qc.parameters})
        circuits.append((name, qc))
    for name in ("cx", "h", "swap", "unitary", "global_phase", "pauli", "diagonal", "kraus", "set_statevector"):
        k = 2 if name in ("cx", "swap") else 1
        inner = QuantumCircuit(k, global_phase=0.4)
        inner.ry(0.7, 0)
        inner.t(0)
        if k == 2:
            inner.cry(0.3, 0, 1)
        gate = inner.to_gate()
        gate.name = name
        qc = QuantumCircuit(k + 1, global_phase=0.1)
        qc.h(range(k + 1))
        qc.append(gate, list(range(1, k + 1)))
        qc.append(gate, list(range(k)))
        circuits.append(("user gate named " + name, qc))
    assert len(circuits) > 50
    for label, qc in circuits:
        prepared = _sim.prepare(qc)
        n = qc.num_qubits
        reference = Statevector(qc).data
        assert np.linalg.norm(aer.statevector(prepared) - reference) <= 1e-12, label
        assert np.linalg.norm(dense.statevector(prepared) - reference) <= 1e-12, label
        start = rng.normal(size=2**n) + 1j * rng.normal(size=2**n)
        start /= np.linalg.norm(start)
        assert np.linalg.norm(aer.statevector(prepared, start) - dense.statevector(prepared, start)) <= 1e-12, label
        assert np.linalg.norm(aer.unitary(prepared) - dense.unitary(prepared)) <= 1e-11, label
        for (_op, mine), (_same, theirs) in zip(aer.trajectory(prepared), dense.trajectory(prepared)):
            assert np.linalg.norm(mine - theirs) <= 1e-12, label


# --------------------------------------------------------------------------- qcec


def test_a_timing_dependent_no_information_from_qcec_is_retried_without_the_zx_checker(monkeypatch):
    """QCEC stops with "no_information" when its two incomplete checkers (ZX, random simulation)
    finish before the complete one and disagree; whether they do depends on the load of the machine.
    The engine then asks once more with the ZX checker off."""
    import mqt.qcec

    real = mqt.qcec.verify_with_hard_timeout
    calls = []

    def racing(a, b, deadline, **options):
        calls.append(dict(options))
        if options.get("run_zx_checker", True):
            return {"equivalence": "no_information"}
        return real(a, b, deadline, **options)

    monkeypatch.setattr(mqt.qcec, "verify_with_hard_timeout", racing)
    a = random_circuit(3, 4, seed=12)
    b = transpile(a, basis_gates=["rz", "sx", "cx"], optimization_level=1, seed_transpiler=1)
    b = QuantumCircuit(3, global_phase=b.global_phase).compose(b)
    options = qcec_engine.qcec_options(1e-8)
    assert qcec_engine.run_qcec(a, b, 30.0, **options)[0] in ("equivalent", "equivalent_up_to_global_phase")
    assert [c.get("run_zx_checker", True) for c in calls] == [True, False]
    assert all(c["seed"] == qcec_engine.QCEC_SEED and c["trace_threshold"] == options["trace_threshold"] for c in calls)
    different = a.copy()
    different.t(0)
    assert qcec_engine.run_qcec(a, different, 30.0, **options)[0] == "not_equivalent"
    result = qassert.equiv(a, b, method="qcec")
    assert result.verdict == "pass" and result.confidence == "formal", str(result)

    # a retry that says nothing either leaves the answer as it was; no third attempt
    calls.clear()
    monkeypatch.setattr(mqt.qcec, "verify_with_hard_timeout",
                        lambda a, b, deadline, **options: calls.append(options) or {"equivalence": "no_information"})
    assert qcec_engine.run_qcec(a, b, 30.0, **options) == ("no_information", None)
    assert len(calls) == 2
    assert qassert.equiv(a, b, method="qcec", engine="qcec").verdict in ("pass", "inconclusive")
