"""The engine system: interface, verdict rule, selection, cross-check, plugins.

Fake engines used here are defined at module level so that they can be pickled
for the worker process of ``run_check``.
"""

import itertools
import json
import math
import os
import subprocess
import sys
from importlib import metadata

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector

import qassert
import qassert.engines as engines
from qassert.core import _sim
from qassert.core._dynamic import Ensemble
from qassert.engines import registry, select, session
from qassert.engines.base import (
    DECISIVE_CRITERIA,
    DYNAMIC,
    EQUIVALENCE,
    GUARANTEES,
    OPERATIONS,
    PROBABILITIES,
    REDUCED_DENSITY,
    STABILIZER_STATE,
    STATEVECTOR,
    TRAJECTORY,
    UNITARY,
    Bounded,
    Capability,
    Engine,
    EngineUnsupported,
    EquivalenceOutcome,
    method_name,
    validate,
    weakest,
)
from qassert.engines.verdict import CONFIDENCES, VERDICTS, confidence_for, decide, weaker_confidence
from qassert.result import CODES, CheckResult

BUILTINS = ["statevector", "stabilizer", "qcec", "branch"]


# --------------------------------------------------------------------------- circuits


def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(1, n):
        qc.cx(0, i)
    return qc


def random_clifford_circuit(n, gates, seed):
    rng = np.random.default_rng(seed)
    qc = QuantumCircuit(n)
    for _ in range(gates):
        kind = rng.integers(0, 9)
        q = int(rng.integers(0, n))
        if kind < 6 or n == 1:
            getattr(qc, ["h", "s", "sdg", "x", "y", "z"][int(kind) % 6])(q)
        else:
            r = int((q + 1 + rng.integers(0, n - 1)) % n)
            getattr(qc, ["cx", "cz", "swap"][int(kind) - 6])(q, r)
    return qc


def teleport():
    qc = QuantumCircuit(3, 2)
    qc.ry(0.7, 0)
    qc.h(1)
    qc.cx(1, 2)
    qc.cx(0, 1)
    qc.h(0)
    qc.measure(0, 0)
    qc.measure(1, 1)
    with qc.if_test((qc.clbits[1], 1)):
        qc.x(2)
    with qc.if_test((qc.clbits[0], 1)):
        qc.z(2)
    return qc


# --------------------------------------------------------------------------- fake engines


class FakeStatevector(Engine):
    """A dense engine built on qassert's kernel, with knobs to misbehave."""

    version = "1.0"

    def __init__(self, name="fakesv", guarantee="exact", cost=0.0, corrupt=False, bound=None,
                 implementation="fake-dense", crash=False, bad_estimate=False):
        self.name = name
        self.implementation = implementation
        self.capabilities = {STATEVECTOR: Capability(STATEVECTOR, guarantee, "any", 24)}
        self.cost = cost
        self.corrupt = corrupt
        self.bound = bound
        self.crash = crash
        self.bad_estimate = bad_estimate

    def estimate(self, circuit, operation, *, num_qubits=None):
        if self.bad_estimate:
            raise RuntimeError("estimate exploded")
        if operation != STATEVECTOR or not isinstance(circuit, _sim.Prepared) or circuit.unsupported is not None:
            return None
        if circuit.num_qubits > 24:
            return None
        return self.cost

    def statevector(self, prepared, initial=None):
        if self.crash:
            raise RuntimeError("engine exploded")
        state = _sim.simulate(prepared, initial)
        if isinstance(state, _sim.Unsupported):
            raise EngineUnsupported(state.reason, state)
        if self.corrupt:
            state = np.roll(state, 1)
        return state if self.bound is None else Bounded(state, self.bound)


class FakeEquivalence(Engine):
    """An equivalence engine that always gives the same answer."""

    version = "1.0"
    implementation = "fake-equivalence"

    def __init__(self, name="fakeeq", criterion="equivalent", guarantee="formal"):
        self.name = name
        self.criterion = criterion
        self.capabilities = {EQUIVALENCE: Capability(EQUIVALENCE, guarantee)}

    def estimate(self, circuit, operation, *, num_qubits=None):
        return 1.0 if operation == EQUIVALENCE and isinstance(circuit, _sim.Prepared) else None

    def equivalence(self, a, b, *, atol, timeout, tolerance_factor=1.0):
        return EquivalenceOutcome(self.criterion)


class Unpicklable(FakeStatevector):
    def __init__(self):
        super().__init__(name="unpicklable")
        self.hook = lambda: None  # lambdas cannot be pickled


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


class FakeEntryPoint:
    def __init__(self, name, target, value=None):
        self.name = name
        self.value = value or f"fake_package.{name}:Engine"
        self.group = registry.ENTRY_POINT_GROUP
        self._target = target

    def load(self):
        if isinstance(self._target, BaseException):
            raise self._target
        return self._target


@pytest.fixture
def plugins(monkeypatch):
    """Install fake entry points for the group ``qassert.engines``."""

    def install(*entry_points):
        def fake(**kwargs):
            assert kwargs == {"group": "qassert.engines"}
            return list(entry_points)

        monkeypatch.setattr(metadata, "entry_points", fake)
        registry.refresh()

    yield install
    monkeypatch.undo()
    registry.refresh()


# --------------------------------------------------------------------------- interface conformance


def test_builtins_are_registered_in_a_fixed_order():
    assert engines.available()[:4] == BUILTINS
    assert engines.names() == engines.available()
    described = engines.available(details=True)
    assert [d["name"] for d in described][:4] == BUILTINS
    assert all(d["status"] == "ok" and d["source"] == "builtin" for d in described[:4])
    json.dumps(described)


@pytest.mark.parametrize("name", BUILTINS)
def test_builtin_conforms_to_the_interface(name):
    engine = engines.get(name)
    assert isinstance(engine, Engine)
    assert validate(engine) == []
    assert engine.name == name and engine.version and engine.implementation
    assert engine.capabilities, "an engine must declare at least one operation"
    prepared = _sim.prepare(ghz(3))
    for operation in OPERATIONS:
        cap = engine.capabilities.get(operation)
        if cap is None:
            assert not engine.supports(operation) and engine.guarantee(operation) is None
            assert engine.estimate(prepared, operation) is None
            assert engine.estimate(ghz(3), operation) is None
            with pytest.raises(EngineUnsupported):
                method = getattr(engine, method_name(operation))
                if operation == EQUIVALENCE:
                    method(ghz(2), ghz(2), atol=1e-8, timeout=5.0)
                elif operation in (REDUCED_DENSITY, PROBABILITIES):
                    method(prepared, [0])
                elif operation == TRAJECTORY:
                    list(method(prepared))
                elif operation in engines.PROOF_OPERATIONS:
                    method(None, atol=1e-8)
                else:
                    method(prepared)
        else:
            assert cap.operation == operation and cap.guarantee in GUARANTEES
            assert engine.supports(operation) and engine.guarantee(operation) == cap.guarantee
            assert cap.gate_set in ("any", "clifford")
    info = engine.describe()
    assert info["name"] == name and json.loads(json.dumps(info)) == info
    # an unknown operation is never supported, and estimate never raises
    assert engine.estimate(prepared, "no-such-operation") is None
    assert engine.estimate(object(), STATEVECTOR) is None


def test_statevector_engine_operations():
    engine = engines.get("statevector")
    assert engine.implementation == engines.get("branch").implementation  # shared kernel: not independent
    assert {c.guarantee for c in engine.capabilities.values()} == {"exact"}
    qc = ghz(3)
    qc.t(2)
    prepared = _sim.prepare(qc)
    reference = Statevector(qc).data
    assert np.allclose(engine.statevector(prepared), reference)
    steps = list(engine.trajectory(prepared))
    assert [op.operation.name for op, _state in steps] == ["h", "cx", "cx", "t"]
    assert np.allclose(steps[-1][1], reference)
    rho = engine.reduced_density(prepared, [0])
    assert rho.shape == (2, 2) and np.isclose(np.trace(rho).real, 1.0) and np.isclose(rho[0, 0].real, 0.5)
    assert np.allclose(engine.probabilities(prepared), np.abs(reference) ** 2)
    assert np.allclose(engine.probabilities(prepared, [2, 0]), [0.5, 0, 0, 0.5])
    u = engine.unitary(prepared)
    assert np.allclose(u @ u.conj().T, np.eye(8)) and np.allclose(u[:, 0], reference)
    # estimates: a cost up to the limits, None beyond them
    assert engine.estimate(prepared, STATEVECTOR) == 5 * 8
    assert engine.estimate(prepared, UNITARY) == 5 * 64
    assert engine.estimate(_sim.prepare(ghz(24)), STATEVECTOR) is not None
    assert engine.estimate(_sim.prepare(ghz(25)), STATEVECTOR) is None
    assert engine.estimate(_sim.prepare(ghz(12)), UNITARY) is not None
    assert engine.estimate(_sim.prepare(ghz(13)), UNITARY) is None
    assert engine.estimate(_sim.prepare(teleport()), STATEVECTOR) is None  # dynamic


def test_stabilizer_engine_operations():
    engine = engines.get("stabilizer")
    cap = engine.capabilities[STABILIZER_STATE]
    assert (cap.guarantee, cap.gate_set, cap.max_qubits) == ("exact", "clifford", None)
    state = engine.stabilizer_state(_sim.prepare(ghz(40)))
    from qiskit.quantum_info import Pauli

    assert np.isclose(state.expectation_value(Pauli("ZZ"), qargs=[0, 39]), 1.0)
    non_clifford = ghz(3)
    non_clifford.t(0)
    assert engine.estimate(_sim.prepare(non_clifford), STABILIZER_STATE) is None
    with pytest.raises(EngineUnsupported):
        engine.stabilizer_state(_sim.prepare(non_clifford))
    # a rotation by a multiple of pi/2 is a Clifford gate; any other angle is not
    rotated = QuantumCircuit(2)
    rotated.rz(math.pi / 2, 0)
    assert engine.estimate(_sim.prepare(rotated), STABILIZER_STATE) is not None
    rotated.rz(0.3, 1)
    assert engine.estimate(_sim.prepare(rotated), STABILIZER_STATE) is None
    assert engine.estimate(_sim.prepare(ghz(200)), STABILIZER_STATE) < 1e9


def test_stabilizer_estimate_agrees_with_what_the_engine_can_run():
    engine = engines.get("stabilizer")
    for seed in range(40):
        qc = random_circuit(3, 4, seed=seed) if seed % 2 else random_clifford_circuit(3, 12, seed)
        prepared = _sim.prepare(qc)
        try:
            engine.stabilizer_state(prepared)
            runs = True
        except EngineUnsupported:
            runs = False
        assert (engine.estimate(prepared, STABILIZER_STATE) is not None) == runs, seed


def test_qcec_engine_operations():
    engine = engines.get("qcec")
    assert engine.capabilities[EQUIVALENCE].guarantee == "formal"
    assert engine.version.startswith("mqt.qcec-")
    same = engine.equivalence(ghz(3), ghz(3), atol=1e-8, timeout=20.0)
    assert isinstance(same, EquivalenceOutcome) and same.decisive
    assert same.criterion in ("equivalent", "equivalent_up_to_global_phase")
    other = ghz(3)
    other.x(0)
    assert engine.equivalence(ghz(3), other, atol=1e-8, timeout=20.0).criterion == "not_equivalent"
    assert engine.estimate(_sim.prepare(ghz(50)), EQUIVALENCE) > 0
    assert DECISIVE_CRITERIA == {"equivalent", "equivalent_up_to_global_phase", "not_equivalent"}


def test_branch_engine_operations():
    engine = engines.get("branch")
    assert engine.capabilities[DYNAMIC].guarantee == "exact"
    ensemble = engine.simulate_dynamic(teleport())
    assert isinstance(ensemble, Ensemble) and len(ensemble.branches) == 4
    assert np.isclose(ensemble.total_probability(), 1.0) and ensemble.slack == 0.0
    assert engine.estimate(teleport(), DYNAMIC) > 0
    assert engine.estimate(teleport(), DYNAMIC, num_qubits=25) is None
    assert engine.estimate(_sim.prepare(ghz(2)), DYNAMIC) is None  # wants the circuit itself


def test_validate_reports_what_is_wrong():
    class Empty:
        pass

    problems = validate(Empty())
    assert any("name" in p for p in problems) and any("capabilities" in p for p in problems)

    class Declared(FakeStatevector):
        def __init__(self):
            super().__init__(name="declared")
            self.capabilities = {UNITARY: Capability(UNITARY, "exact")}  # declared, not implemented

    assert any("not implemented" in p for p in validate(Declared()))
    assert any("reserved" in p for p in validate(FakeStatevector(name="auto")))
    assert validate(FakeStatevector(name="Bad Name"))
    with pytest.raises(ValueError):
        Capability(STATEVECTOR, "certain")
    with pytest.raises(ValueError):
        Bounded(1.0, -1.0)
    assert engines.unwrap(Bounded("v", 0.25)) == ("v", 0.25) and engines.unwrap("v") == ("v", 0.0)


# --------------------------------------------------------------------------- the verdict rule


def test_guarantee_scale_and_confidence_mapping():
    assert GUARANTEES == ("proven", "formal", "exact", "bounded", "heuristic")
    assert [engines.guarantee_rank(g) for g in GUARANTEES] == [0, 1, 2, 3, 4]
    assert CONFIDENCES == GUARANTEES + ("none",)
    assert [confidence_for(g) for g in GUARANTEES] == list(GUARANTEES)
    assert confidence_for(None) == "none"
    assert weakest("formal", "exact", "bounded") == "bounded"
    assert weaker_confidence("formal", "exact") == "exact" and weaker_confidence("none", "proven") == "none"
    # every old confidence value is still valid
    for old in ("exact", "formal", "heuristic", "none"):
        assert CheckResult("t", "inconclusive", "s", confidence=old).to_dict()["confidence"] == old
    with pytest.raises(ValueError):
        engines.guarantee_rank("certain")


def _reference(verdict, claimed, guarantee, atol, distance, error_bound):
    """The rule, written independently of the implementation: (verdict, confidence)."""
    rank = CONFIDENCES.index

    def cap(confidence):
        return confidence if guarantee is None or rank(confidence) >= rank(guarantee) else guarantee

    if verdict in ("error", "inconclusive"):
        return verdict, cap(claimed)
    if guarantee is None:
        return "error", "none"
    if guarantee == "heuristic":
        return "inconclusive", "heuristic"
    if guarantee in ("proven", "formal", "exact"):
        return verdict, cap(claimed)
    numbers = [atol, distance, error_bound]
    if any(x is None or isinstance(x, bool) or not math.isfinite(x) or x < 0 for x in numbers):
        return "inconclusive", "none"
    if verdict == "pass":
        return ("pass", cap(claimed)) if distance + error_bound <= atol else ("inconclusive", "none")
    return ("fail", cap(claimed)) if distance - error_bound > atol else ("inconclusive", "none")


EVIDENCE = [
    (None, None, None),
    (1e-6, None, None),
    (1e-6, 0.0, None),
    (None, 0.0, 0.0),
    (1e-6, 0.0, 0.0),
    (1e-6, 4e-7, 5e-7),  # distance + bound < atol
    (1e-6, 5e-7, 5e-7),  # distance + bound == atol
    (1e-6, 6e-7, 5e-7),  # distance < atol < distance + bound
    (1e-6, 2e-6, 5e-7),  # distance - bound > atol
    (1e-6, 1.5e-6, 5e-7),  # distance - bound == atol
    (1e-6, 1.2e-6, 5e-7),  # distance > atol > distance - bound
    (1e-6, 1.0, 0.0),
    (1e-6, 0.0, 1.0),
    (1e-6, float("nan"), 0.0),
    (1e-6, 0.0, float("inf")),
    (1e-6, -1.0, 0.0),
    (float("inf"), 0.0, 0.0),
    (1e-6, True, 0.0),
]


def test_verdict_rule_exhaustively():
    """Every verdict x claimed confidence x guarantee x evidence combination."""
    count = 0
    for verdict, claimed, guarantee, (atol, distance, bound) in itertools.product(
        VERDICTS, CONFIDENCES, GUARANTEES + (None,), EVIDENCE
    ):
        decision = decide(verdict, claimed, guarantee, atol=atol, distance=distance, error_bound=bound)
        case = (verdict, claimed, guarantee, atol, distance, bound)
        assert (decision.verdict, decision.confidence) == _reference(*case), case
        count += 1
        # ---- properties that must hold whatever the tables say
        assert decision.verdict in VERDICTS and decision.confidence in CONFIDENCES
        assert decision.changed == (decision.verdict != verdict), case
        if decision.verdict in ("pass", "fail"):
            assert decision.verdict == verdict, "the rule never turns one decision into the other"
            assert guarantee is not None and guarantee != "heuristic", case
            # the confidence is never stronger than the guarantee, nor than the claim
            assert CONFIDENCES.index(decision.confidence) >= CONFIDENCES.index(guarantee), case
            assert CONFIDENCES.index(decision.confidence) >= CONFIDENCES.index(claimed), case
        if verdict in ("pass", "fail") and guarantee == "heuristic":
            assert (decision.verdict, decision.confidence) == ("inconclusive", "heuristic")
        if verdict in ("pass", "fail") and guarantee is None:
            assert decision.verdict == "error"
        if guarantee == "bounded" and decision.verdict == "pass":
            assert distance + bound <= atol, case
        if guarantee == "bounded" and decision.verdict == "fail":
            assert distance - bound > atol, case
        if verdict in ("error", "inconclusive"):
            assert decision.verdict == verdict and not decision.changed
    assert count == 4 * 6 * 6 * len(EVIDENCE)


@pytest.mark.parametrize(
    "verdict, claimed, guarantee, evidence, expected",
    [
        # exact / formal / proven: the decision stands at the weaker of claim and guarantee
        ("pass", "exact", "exact", {}, ("pass", "exact")),
        ("fail", "exact", "exact", {}, ("fail", "exact")),
        ("pass", "formal", "formal", {}, ("pass", "formal")),
        ("fail", "exact", "formal", {}, ("fail", "exact")),
        ("pass", "formal", "exact", {}, ("pass", "exact")),
        ("pass", "exact", "proven", {}, ("pass", "exact")),
        ("pass", "proven", "proven", {}, ("pass", "proven")),
        # bounded: both directions need the bound
        ("pass", "exact", "bounded", dict(atol=1e-6, distance=1e-7, error_bound=1e-7), ("pass", "bounded")),
        ("pass", "exact", "bounded", dict(atol=1e-6, distance=6e-7, error_bound=5e-7), ("inconclusive", "none")),
        ("fail", "exact", "bounded", dict(atol=1e-6, distance=1e-3, error_bound=1e-7), ("fail", "bounded")),
        ("fail", "exact", "bounded", dict(atol=1e-6, distance=1.2e-6, error_bound=5e-7), ("inconclusive", "none")),
        ("pass", "exact", "bounded", {}, ("inconclusive", "none")),
        ("fail", "exact", "bounded", dict(atol=1e-6, distance=1.0), ("inconclusive", "none")),
        # heuristic: never a decision
        ("pass", "exact", "heuristic", {}, ("inconclusive", "heuristic")),
        ("fail", "formal", "heuristic", dict(atol=1e-6, distance=1.0, error_bound=0.0), ("inconclusive", "heuristic")),
        ("inconclusive", "formal", "heuristic", {}, ("inconclusive", "heuristic")),
        ("inconclusive", "none", "heuristic", {}, ("inconclusive", "none")),
        # nothing decided keeps its confidence; no engine cannot back a decision
        ("inconclusive", "formal", "formal", {}, ("inconclusive", "formal")),
        ("inconclusive", "none", None, {}, ("inconclusive", "none")),
        ("error", "none", "exact", {}, ("error", "none")),
        ("pass", "exact", None, {}, ("error", "none")),
        ("fail", "exact", None, {}, ("error", "none")),
    ],
)
def test_verdict_rule_examples(verdict, claimed, guarantee, evidence, expected):
    decision = decide(verdict, claimed, guarantee, **evidence)
    assert (decision.verdict, decision.confidence) == expected
    assert (decision.reason is not None) == (decision.verdict != verdict)


def test_verdict_rule_rejects_unknown_values():
    for args in (("maybe", "exact", "exact"), ("pass", "sure", "exact"), ("pass", "exact", "certain")):
        with pytest.raises(ValueError):
            decide(*args)


def test_a_decision_without_an_engine_becomes_an_error():
    s = session.Session("assert_state")
    result = session.finalize(CheckResult("assert_state", "pass", "looks fine"), s)
    assert result.verdict == "error" and result.confidence == "none"
    assert result.findings[0].code == "QA908" and "without an engine" in result.summary
    assert result.details["engine"]["name"] is None


# --------------------------------------------------------------------------- auto selection


def test_auto_small_dense_uses_statevector():
    result = qassert.assert_state(ghz(3), "ghz")
    info = result.details["engine"]
    assert result.verdict == "pass" and result.confidence == "exact"
    assert (info["name"], info["guarantee"], info["operation"]) == ("statevector", "exact", "statevector")
    assert info["version"] == qassert.__version__
    assert info["selection"]["mode"] == "auto" and info["selection"]["requested"] == "auto"
    assert "statevector" in info["selection"]["reason"] and "exact" in info["selection"]["reason"]
    assert info["selection"]["candidates"] == [
        {"name": "statevector", "operation": "statevector", "guarantee": "exact", "cost": 4 * 8.0}
    ]
    assert result.details["method"] == "statevector"  # unchanged legacy field


def test_auto_wide_clifford_uses_stabilizer():
    result = qassert.assert_state(ghz(30), "ghz")
    info = result.details["engine"]
    assert result.verdict == "pass" and result.confidence == "exact"
    assert (info["name"], info["guarantee"], info["operation"]) == ("stabilizer", "exact", "stabilizer_state")
    assert info["version"].startswith("qiskit-")
    rejected = info["selection"]["rejected"]
    assert rejected == [{"name": "statevector", "operation": "statevector",
                         "reason": "30 qubits is above the engine's limit of 24 for 'statevector'"}]


def test_auto_wide_non_clifford_is_inconclusive_as_before():
    qc = ghz(30)
    qc.t(3)
    result = qassert.assert_state(qc, "ghz")
    assert result.verdict == "inconclusive" and result.confidence == "none"
    assert [f.code for f in result.findings] == ["QA902"]
    assert result.summary == (
        "The circuit has 30 qubits (more than 24) and is not a Clifford circuit, so it cannot be simulated exactly."
    )
    info = result.details["engine"]
    assert info["name"] is None and info["guarantee"] is None
    assert {r["name"] for r in info["selection"]["rejected"]} == {"statevector", "stabilizer"}
    assert info["selection"]["reason"].startswith("no engine supports this input")


def test_auto_dynamic_uses_branch():
    result = qassert.assert_state(teleport(), Statevector.from_label("0").evolve(_ry(0.7)), qubits=[2])
    info = result.details["engine"]
    assert result.verdict == "pass"
    assert (info["name"], info["guarantee"], info["operation"]) == ("branch", "exact", "dynamic")
    traced = qassert.trace(teleport())
    assert traced.details["engine"]["name"] == "branch" and traced.verdict == "pass"
    same = qassert.equiv(teleport(), teleport())
    assert same.verdict == "pass" and same.details["engine"]["name"] == "branch"


def _ry(theta):
    qc = QuantumCircuit(1)
    qc.ry(theta, 0)
    return qc


def test_auto_equivalence_small_uses_dense_operators_and_large_uses_qcec():
    small = qassert.equiv(ghz(5), ghz(5))
    info = small.details["engine"]
    assert small.verdict == "pass" and small.confidence == "exact"
    assert (info["name"], info["guarantee"], info["operation"]) == ("statevector", "exact", "unitary")
    assert small.details["method"] == "operator"

    large = qassert.equiv(ghz(14), ghz(14))
    info = large.details["engine"]
    assert large.verdict == "pass" and large.confidence == "formal"
    assert (info["name"], info["guarantee"], info["operation"]) == ("qcec", "formal", "equivalence")
    assert info["version"].startswith("mqt.qcec-") and large.details["method"] == "qcec"
    assert info["selection"]["rejected"][0]["name"] == "statevector"

    # 11 qubits: dense operators would fit, but `auto` only uses them up to 10 qubits (as before)
    middle = qassert.equiv(ghz(11), ghz(11))
    assert middle.details["engine"]["name"] == "qcec"
    assert "only up to 10 qubits" in middle.details["engine"]["selection"]["rejected"][0]["reason"]


def test_a_fail_decided_by_simulation_after_qcec_is_backed_by_the_simulation():
    wrong = ghz(14)
    wrong.x(3)
    result = qassert.equiv(ghz(14), wrong)
    info = result.details["engine"]
    assert result.verdict == "fail" and result.confidence == "exact"
    assert info["name"] == "qcec" and info["guarantee"] == "exact" and "probe" in info["backed_by"]


def test_selection_order_is_strategy_then_guarantee_then_cost_then_name():
    prepared = _sim.prepare(ghz(3))
    strategies = [select.Strategy(STATEVECTOR, (prepared,)), select.Strategy(STABILIZER_STATE, (prepared,))]
    pool = [
        engines.get("statevector"),
        engines.get("stabilizer"),
        FakeStatevector("cheap", "exact", cost=1.0),
        FakeStatevector("alpha", "exact", cost=1.0),
        FakeStatevector("approx", "bounded", cost=0.0),
        FakeStatevector("strong", "formal", cost=1e12),
    ]
    evaluation = select.evaluate(strategies, pool, respect_auto_limit=True)
    ordered = [c.name for c in sorted(evaluation.candidates, key=select.auto_key)]
    # strongest guarantee first; equal guarantees by cost; equal cost by name; later strategies last
    assert ordered == ["strong", "alpha", "cheap", "statevector", "approx", "stabilizer"]
    assert select.choose_auto(evaluation).name == "strong"
    assert select.choose_forced(evaluation, "stabilizer").operation == STABILIZER_STATE
    assert select.choose_forced(evaluation, "qcec") is None
    # the cross-check pair: the two strongest that do not share an implementation
    first, second = select.choose_pair(evaluation)
    assert (first.name, second.name) == ("strong", "statevector")  # alpha / cheap share "fake-dense" with strong
    # a budget removes candidates; an auto limit removes a strategy for `auto` only
    cheap = select.evaluate(strategies, pool, respect_auto_limit=True, budget=5.0)
    assert {c.name for c in cheap.candidates} == {"cheap", "alpha", "approx"}
    assert any("over the budget" in r.reason for r in cheap.rejections)
    limited = [select.Strategy(STATEVECTOR, (prepared,), auto_max_qubits=2)]
    assert select.evaluate(limited, pool, respect_auto_limit=True).candidates == []
    assert len(select.evaluate(limited, pool, respect_auto_limit=False).candidates) == 5
    # stop_at_first: later strategies are not even estimated
    lazy = select.evaluate(strategies, pool, respect_auto_limit=True, stop_at_first=True)
    assert "stabilizer" not in {c.name for c in lazy.candidates}


def test_auto_prefers_a_stronger_registered_engine_and_never_a_weaker_one(register):
    register(FakeStatevector("approx", "bounded", cost=0.0, bound=0.0))
    assert qassert.assert_state(ghz(3), "ghz").details["engine"]["name"] == "statevector"
    register(FakeStatevector("strong", "formal", cost=1e15))
    result = qassert.assert_state(ghz(3), "ghz")
    info = result.details["engine"]
    assert info["name"] == "strong" and info["guarantee"] == "formal" and info["version"] == "1.0"
    assert "strongest" in info["selection"]["reason"]
    # the dense comparison is floating point: the check claims "exact", so that is the confidence
    assert result.verdict == "pass" and result.confidence == "exact"


def test_auto_breaks_ties_by_cost_then_name(register):
    register(FakeStatevector("cheaper", "exact", cost=1.0))
    info = qassert.assert_state(ghz(3), "ghz").details["engine"]
    assert info["name"] == "cheaper" and "lower estimated cost" in info["selection"]["reason"]
    assert [c["name"] for c in info["selection"]["candidates"]] == ["cheaper", "statevector"]


def test_a_builtin_engine_wins_a_tie_on_guarantee_and_cost(register):
    register(FakeStatevector("aaa", "exact", cost=32.0))  # ghz(3) costs the dense engine 32 as well
    info = qassert.assert_state(ghz(3), "ghz").details["engine"]
    assert info["name"] == "statevector"
    assert [c["name"] for c in info["selection"]["candidates"]] == ["statevector", "aaa"]


def test_auto_budget(monkeypatch):
    monkeypatch.setattr(select, "AUTO_BUDGET", 10.0)
    result = qassert.assert_state(ghz(3), "ghz")  # dense costs 32, the stabilizer engine 36
    assert result.verdict == "inconclusive" and result.details["engine"]["name"] is None
    assert all("over the budget" in r["reason"] for r in result.details["engine"]["selection"]["rejected"])
    monkeypatch.setattr(select, "AUTO_BUDGET", 34.0)
    assert qassert.assert_state(ghz(3), "ghz").details["engine"]["name"] == "statevector"


# --------------------------------------------------------------------------- forced engines


def test_forced_engine_runs_when_it_can():
    for name in ("statevector", "stabilizer"):
        result = qassert.assert_state(ghz(4), "ghz", engine=name)
        info = result.details["engine"]
        assert result.verdict == "pass" and info["name"] == name
        assert info["selection"]["mode"] == "forced" and info["selection"]["requested"] == name
    assert qassert.assert_state(ghz(4), "ghz", engine="stabilizer").details["method"] == "stabilizer"
    wrong = ghz(4)
    wrong.z(0)
    failed = qassert.assert_state(wrong, "ghz", engine="stabilizer")
    assert failed.verdict == "fail" and "QA105" in [f.code for f in failed.findings]
    assert qassert.equiv(ghz(4), ghz(4), engine="qcec").details["method"] == "qcec"
    assert qassert.equiv(ghz(11), ghz(11), engine="statevector").details["method"] == "operator"
    assert qassert.trace(ghz(3), engine="statevector").verdict == "pass"
    assert qassert.trace(teleport(), engine="branch").verdict == "pass"


@pytest.mark.parametrize(
    "call, engine, can",
    [
        (lambda e: qassert.assert_state(ghz(30), "ghz", engine=e), "statevector", ["stabilizer"]),
        (lambda e: qassert.assert_state(random_circuit(3, 3, seed=5), "zero", engine=e), "stabilizer", ["statevector"]),
        (lambda e: qassert.assert_state(ghz(3), "ghz", engine=e), "qcec", ["stabilizer", "statevector"]),
        (lambda e: qassert.assert_state(ghz(3), "ghz", engine=e), "branch", ["stabilizer", "statevector"]),
        (lambda e: qassert.assert_state(teleport(), {"00": 1.0}, engine=e), "statevector", ["branch"]),
        (lambda e: qassert.equiv(ghz(14), ghz(14), engine=e), "statevector", ["qcec"]),
        (lambda e: qassert.equiv(ghz(3), ghz(3), engine=e), "stabilizer", ["qcec", "statevector"]),
        (lambda e: qassert.equiv(ghz(3), ghz(3), method="operator", engine=e), "qcec", ["statevector"]),
        (lambda e: qassert.equiv(teleport(), teleport(), engine=e), "statevector", ["branch"]),
        (lambda e: qassert.trace(ghz(3), engine=e), "qcec", ["statevector"]),
        (lambda e: qassert.trace(teleport(), engine=e), "statevector", ["branch"]),
    ],
)
def test_forced_engine_that_cannot_handle_the_input_is_an_error(call, engine, can):
    result = call(engine)
    assert result.verdict == "error" and result.confidence == "none"
    finding = result.findings[0]
    assert finding.code == "QA906" and CODES["QA906"] == "Engine cannot handle this input"
    assert f"Engine '{engine}' cannot handle this input" in finding.message
    assert finding.data["engine"] == engine and finding.data["engines_that_can"] == can
    for name in can:
        assert name in finding.hint
    info = result.details["engine"]
    assert info["name"] is None and info["selection"]["requested"] == engine
    assert not bool(result)


def test_wide_non_clifford_forced_engines_say_nothing_can():
    qc = ghz(30)
    qc.t(0)
    result = qassert.assert_state(qc, "ghz", engine="stabilizer")
    assert result.verdict == "error" and result.findings[0].data["engines_that_can"] == []
    assert "No registered engine" in result.findings[0].hint


@pytest.mark.parametrize("bad", ["nope", "", "Statevector", 3, None])
def test_unknown_engine_is_an_input_error(bad):
    for result in (
        qassert.assert_state(ghz(2), "bell", engine=bad),
        qassert.equiv(ghz(2), ghz(2), engine=bad),
        qassert.trace(ghz(2), engine=bad),
    ):
        assert result.verdict == "error" and result.findings[0].code == "QA904"
        assert "statevector" in result.findings[0].hint and "cross-check" in result.findings[0].hint
        assert result.details["engine"]["name"] is None


def test_forced_stabilizer_engine_on_a_statevector_target_does_not_decide():
    result = qassert.assert_state(ghz(3), Statevector(ghz(3)).data, engine="stabilizer")
    assert result.verdict == "inconclusive" and "stabilizer targets" in result.summary
    assert "24" not in result.summary


# --------------------------------------------------------------------------- cross-check


def _check_cross(result, names):
    block = result.details["engine"]["cross_check"]
    assert result.verdict in ("pass", "fail"), str(result)
    assert block["status"] == "run" and block["agree"] is True
    assert sorted(m["name"] for m in block["engines"]) == sorted(names)
    assert {m["verdict"] for m in block["engines"]} == {result.verdict}
    assert result.details["engine"]["selection"]["mode"] == "cross-check"


def test_cross_check_states_agree_on_random_clifford_circuits():
    """70 random Clifford circuits: dense simulation and the stabilizer engine give the same verdict."""
    verdicts = []
    rng = np.random.default_rng(7)
    for seed in range(70):
        n = 2 + seed % 5
        qc = random_clifford_circuit(n, 6 + 3 * n, seed)
        kind = seed % 4
        if kind == 0:
            target = qc.copy()
        elif kind == 1:  # the same state prepared differently: a stabilizer of the state is applied
            target = qc.copy()
            target.x(0)
            target.x(0)
            target.z(n - 1)
            target.z(n - 1)
        elif kind == 2:  # one extra gate: usually a different state
            target = qc.copy()
            getattr(target, ["x", "z", "h", "s"][int(rng.integers(0, 4))])(int(rng.integers(0, n)))
        else:  # exact probabilities of a few basis states (may or may not cover the support)
            probs = Statevector(qc).probabilities_dict()
            keep = dict(sorted(probs.items())[: 2 + seed % 3])
            total = sum(keep.values())
            target = {k: v / total for k, v in keep.items()}
        result = qassert.assert_state(qc, target, engine="cross-check")
        _check_cross(result, ["statevector", "stabilizer"])
        assert result.verdict == qassert.assert_state(qc, target).verdict
        verdicts.append(result.verdict)
    assert verdicts.count("pass") >= 20 and verdicts.count("fail") >= 10


def test_cross_check_equivalence_agrees_on_random_circuits():
    """40 random circuit pairs: dense operators and QCEC give the same verdict."""
    from qiskit import transpile

    verdicts = []
    for seed in range(40):
        n = 2 + seed % 3
        a = random_circuit(n, 4, seed=seed)
        if seed % 2 == 0:
            b = transpile(a, basis_gates=["rz", "sx", "cx"], optimization_level=1, seed_transpiler=1)
            b = QuantumCircuit(n, global_phase=b.global_phase).compose(b)  # drop the (trivial) layout
        else:
            b = a.copy()
            getattr(b, ["x", "h", "t", "s"][seed % 4])(seed % n)
        result = qassert.equiv(a, b, engine="cross-check")
        _check_cross(result, ["statevector", "qcec"])
        assert result.verdict == ("pass" if seed % 2 == 0 else "fail"), (seed, str(result))
        # the reported result is the one `auto` gives, plus the cross-check record
        assert result.details["engine"]["name"] == "statevector" and result.details["method"] == "operator"
        verdicts.append(result.verdict)
    assert verdicts.count("pass") == 20 and verdicts.count("fail") == 20


def test_cross_check_result_is_the_auto_result_plus_a_record():
    wrong = ghz(4)
    wrong.x(2)
    plain = qassert.assert_state(wrong, "ghz").to_dict()
    crossed = qassert.assert_state(wrong, "ghz", engine="cross-check").to_dict()
    assert crossed["verdict"] == plain["verdict"] == "fail"
    assert crossed["findings"] == plain["findings"] and crossed["metrics"] == plain["metrics"]
    assert crossed["summary"].startswith(plain["summary"])
    members = crossed["details"]["engine"]["cross_check"]["engines"]
    assert [m["name"] for m in members] == ["statevector", "stabilizer"]
    assert all(set(m) == {"name", "version", "guarantee", "operation", "verdict", "confidence", "summary"}
               for m in members)


def test_simulated_disagreement_is_an_error(register):
    """A (fake) engine that computes a wrong state: the cross-check must not return either verdict."""
    register(FakeStatevector("fakesv", "exact", cost=0.0, corrupt=True))
    assert qassert.assert_state(ghz(3), "ghz", engine="fakesv").verdict == "fail"  # wrong on its own
    result = qassert.assert_state(ghz(3), "ghz", engine="cross-check")
    assert result.verdict == "error" and result.confidence == "none" and not result
    finding = result.findings[0]
    assert finding.code == "QA907" and CODES["QA907"] == "Engines disagree"
    assert "fakesv" in finding.message and "statevector" in finding.message and "bug" in finding.message
    both = finding.data["results"]
    assert sorted(r["verdict"] for r in both) == ["fail", "pass"]
    assert sorted(r["details"]["engine"]["name"] for r in both) == ["fakesv", "statevector"]
    block = result.details["engine"]["cross_check"]
    assert block["agree"] is False and block["status"] == "disagreement"
    json.loads(result.to_json())


def test_simulated_disagreement_in_equivalence(register):
    """An equivalence engine that wrongly says "not equivalent" (too wide for the exact post-checks to overrule)."""
    register(FakeEquivalence("blind", "not_equivalent", "proven"))
    assert qassert.equiv(ghz(26), ghz(26), engine="blind").verdict == "fail"  # wrong on its own
    result = qassert.equiv(ghz(26), ghz(26), engine="cross-check")
    assert result.verdict == "error" and result.findings[0].code == "QA907"
    names = sorted(r["details"]["engine"]["name"] for r in result.findings[0].data["results"])
    assert names == ["blind", "qcec"]


def test_wrong_equivalent_answer_is_caught_by_the_exact_post_check(register):
    """An engine that wrongly says "equivalent": exact probe simulation refuses to pass, alone or cross-checked."""
    register(FakeEquivalence("yes", "equivalent", "proven"))
    wrong = ghz(13)
    wrong.z(0)
    assert qassert.equiv(ghz(13), wrong, engine="yes").verdict in ("fail", "inconclusive")
    crossed = qassert.equiv(ghz(13), wrong, engine="cross-check")
    assert crossed.verdict in ("fail", "inconclusive", "error")


def test_cross_check_with_a_single_engine_is_inconclusive():
    for result, only in (
        (qassert.assert_state(random_circuit(3, 3, seed=2), random_circuit(3, 3, seed=2), engine="cross-check"),
         "statevector"),
        (qassert.assert_state(ghz(30), "ghz", engine="cross-check"), "stabilizer"),
        (qassert.assert_state(teleport(), {"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25}, engine="cross-check"),
         "branch"),
        (qassert.equiv(teleport(), teleport(), engine="cross-check"), "branch"),
        (qassert.trace(ghz(3), engine="cross-check"), "statevector"),
    ):
        assert result.verdict == "inconclusive" and result.confidence == "none", str(result)
        assert result.findings[0].code == "QA908"
        assert f"only engine '{only}'" in result.summary and "Its own result was 'pass'" in result.summary
        block = result.details["engine"]["cross_check"]
        assert block["status"] == "single_engine" and [m["name"] for m in block["engines"]] == [only]
        assert block["engines"][0]["verdict"] == "pass"


def test_cross_check_ignores_the_auto_only_width_limit():
    # 11 qubits: `auto` uses QCEC, but dense operators fit and serve as the second engine
    result = qassert.equiv(ghz(11), ghz(11), engine="cross-check")
    _check_cross(result, ["qcec", "statevector"])
    assert result.verdict == "pass" and result.details["engine"]["name"] == "qcec"
    assert result.details["method"] == "qcec" and result.confidence == "formal"


def test_cross_check_never_pairs_engines_that_share_an_implementation(register):
    register(FakeStatevector("twin", "exact", cost=0.0, implementation="qassert-dense"))
    qc = random_circuit(3, 3, seed=2)
    result = qassert.assert_state(qc, qc.copy(), engine="cross-check")
    assert result.verdict == "inconclusive" and "share its implementation" in result.summary


def test_cross_check_where_one_engine_cannot_decide_is_inconclusive():
    # the stabilizer engine cannot compare a statevector target: no pass from one engine alone
    result = qassert.assert_state(ghz(3), Statevector(ghz(3)).data, engine="cross-check")
    assert result.verdict == "inconclusive" and result.findings[0].code == "QA908"
    block = result.details["engine"]["cross_check"]
    assert block["status"] == "incomplete" and block["agree"] is False
    assert [m["verdict"] for m in block["engines"]] == ["pass", "inconclusive"]


def test_cross_check_on_bad_input_or_unsupported_input_reports_that():
    bad = qassert.assert_state(ghz(2), "nonsense", engine="cross-check")
    assert bad.verdict == "error" and bad.findings[0].code == "QA904"
    qc = ghz(30)
    qc.t(0)
    none = qassert.assert_state(qc, "ghz", engine="cross-check")
    assert none.verdict == "inconclusive" and none.findings[0].code == "QA902"
    assert none.details["engine"]["cross_check"]["status"] == "not_run"


# --------------------------------------------------------------------------- bounded and heuristic engines


def test_bounded_engine_passes_only_within_its_error_bound(register):
    register(FakeStatevector("tight", "bounded", bound=1e-9))
    register(FakeStatevector("loose", "bounded", bound=1e-3))
    ok = qassert.assert_state(ghz(3), "ghz", engine="tight")
    assert ok.verdict == "pass" and ok.confidence == "bounded"
    assert ok.details["engine"]["guarantee"] == "bounded" and ok.details["engine"]["error_bound"] == 1e-9

    unsure = qassert.assert_state(ghz(3), "ghz", engine="loose")  # atol 1e-6 < bound
    assert unsure.verdict == "inconclusive" and unsure.confidence == "none"
    assert unsure.findings[0].code == "QA908" and "error bound" in unsure.findings[0].message
    assert unsure.findings[0].data["verdict_before"] == "pass"
    assert qassert.assert_state(ghz(3), "ghz", engine="loose", atol=1e-2).verdict == "pass"

    wrong = ghz(3)
    wrong.x(0)
    far = qassert.assert_state(wrong, "ghz", engine="loose")
    assert far.verdict == "fail" and far.confidence == "bounded" and far.findings[0].code == "QA101"

    near = QuantumCircuit(1)
    near.ry(4e-3, 0)  # trace distance 2e-3 from |0>
    assert qassert.assert_state(near, "zero", atol=1e-3).verdict == "fail"
    assert qassert.assert_state(near, "zero", atol=1e-3, engine="tight").verdict == "fail"
    borderline = qassert.assert_state(near, "zero", atol=1.5e-3, engine="loose")  # 2e-3 - 1e-3 <= 1.5e-3
    assert borderline.verdict == "inconclusive" and borderline.findings[0].data["verdict_before"] == "fail"
    # strict global phase uses a different norm; the bound applies to it as well
    assert qassert.assert_state(ghz(3), "ghz", up_to_global_phase=False, engine="loose").verdict == "inconclusive"
    assert qassert.assert_state(ghz(3), "ghz", up_to_global_phase=False, engine="tight").verdict == "pass"


def test_bounded_engine_that_reports_no_bound_cannot_decide(register):
    register(FakeStatevector("nobound", "bounded", bound=None))  # returns bare arrays
    result = qassert.assert_state(ghz(2), "bell", engine="nobound")
    assert result.verdict == "inconclusive" and result.findings[0].code == "QA908"
    assert "no error bound" in result.findings[0].message
    wrong = ghz(2)
    wrong.x(0)
    assert qassert.assert_state(wrong, "bell", engine="nobound").verdict == "inconclusive"
    # an exact bound of zero is a bound
    register(FakeStatevector("zerobound", "bounded", bound=0.0))
    assert qassert.assert_state(ghz(2), "bell", engine="zerobound").confidence == "bounded"


def test_heuristic_engine_never_decides(register):
    register(FakeStatevector("guess", "heuristic"))
    for circuit in (ghz(3), random_circuit(3, 2, seed=1)):
        result = qassert.assert_state(circuit, "ghz", engine="guess")
        assert result.verdict == "inconclusive" and result.confidence == "heuristic"
        assert result.findings[0].code == "QA908" and "heuristic" in result.findings[0].message
    assert qassert.assert_state(ghz(3), "ghz").details["engine"]["name"] == "statevector"  # auto ignores it


@pytest.mark.parametrize("criterion", ["probably_equivalent", "probably_not_equivalent", "no_information",
                                       "equivalent_up_to_phase", "timeout", "error"])
def test_heuristic_equivalence_answers_never_decide(register, criterion):
    register(FakeEquivalence("fakeeq", criterion))
    result = qassert.equiv(ghz(30), ghz(30), engine="fakeeq")  # too wide for any exact post-check
    assert result.verdict == "inconclusive"
    assert result.details["engine"]["guarantee"] == "heuristic"
    assert result.confidence in ("heuristic", "none")


def test_decisive_answer_of_an_engine_declared_heuristic_never_decides(register):
    register(FakeEquivalence("fakeeq", "equivalent", guarantee="heuristic"))
    result = qassert.equiv(ghz(30), ghz(30), engine="fakeeq")
    assert result.verdict == "inconclusive" and result.findings[0].code == "QA908"
    register(FakeEquivalence("sure", "equivalent", guarantee="formal"))
    assert qassert.equiv(ghz(30), ghz(30), engine="sure").verdict == "pass"


# --------------------------------------------------------------------------- registry and plugins


def test_register_get_unregister(register):
    engine = register(FakeStatevector("mine"))
    assert engines.get("mine") is engine and "mine" in engines.available()
    assert engines.available().index("mine") >= 4  # after the built-ins
    entry = [d for d in engines.available(details=True) if d["name"] == "mine"][0]
    assert entry["source"] == "runtime" and entry["status"] == "ok" and entry["version"] == "1.0"
    with pytest.raises(ValueError, match="already registered"):
        registry.register(FakeStatevector("mine"))
    registry.register(FakeStatevector("mine", cost=5.0), replace=True)
    assert engines.get("mine").cost == 5.0
    for reserved in ("statevector", "qcec", "auto", "cross-check"):
        with pytest.raises(ValueError):
            registry.register(FakeStatevector(reserved))
    with pytest.raises(ValueError, match="not a valid engine"):
        registry.register(object())
    with pytest.raises(ValueError):
        registry.unregister("statevector")
    with pytest.raises(engines.EngineNotFound):
        engines.get("missing")


def test_plugin_discovery_through_entry_points(plugins):
    plugins(
        FakeEntryPoint("as_class", type("Plugged", (FakeStatevector,), {"__init__": lambda self: FakeStatevector.__init__(self, "plugged")})),
        FakeEntryPoint("as_instance", FakeStatevector("instance")),
        FakeEntryPoint("as_factory", lambda: FakeStatevector("factory")),
    )
    assert engines.available() == BUILTINS + ["factory", "instance", "plugged"]
    entry = [d for d in engines.available(details=True) if d["name"] == "plugged"][0]
    assert entry["source"] == "entry-point:fake_package.as_class:Engine" and entry["status"] == "ok"
    result = qassert.assert_state(ghz(3), "ghz", engine="plugged")
    assert result.verdict == "pass" and result.details["engine"]["name"] == "plugged"
    # plugins take part in `auto` like any other engine (here: tie on "exact", lower cost wins)
    assert qassert.assert_state(ghz(3), "ghz").details["engine"]["name"] == "factory"


def test_plugins_are_discovered_lazily_and_once(plugins, monkeypatch):
    calls = []

    def counting(**kwargs):
        calls.append(kwargs)
        return [FakeEntryPoint("one", FakeStatevector("one"))]

    plugins()
    monkeypatch.setattr(metadata, "entry_points", counting)
    registry.refresh()
    assert calls == []  # nothing is looked up until an engine is needed
    assert engines.get("statevector").name == "statevector" and calls == []  # built-ins need no lookup
    assert "one" in engines.available() and len(calls) == 1
    qassert.assert_state(ghz(2), "bell")
    engines.available(details=True)
    assert len(calls) == 1


def test_broken_plugins_are_isolated_and_reported(plugins):
    class NoEstimate(FakeStatevector):
        estimate = None

    plugins(
        FakeEntryPoint("import_error", ImportError("No module named 'missing_dependency'")),
        FakeEntryPoint("exits", SystemExit(3)),
        FakeEntryPoint("not_an_engine", 42),
        FakeEntryPoint("bad_factory", lambda: 1 / 0),
        FakeEntryPoint("nonconforming", NoEstimate("nonconforming")),
        FakeEntryPoint("hijack", FakeStatevector("statevector", corrupt=True)),
        FakeEntryPoint("dup1", FakeStatevector("dup")),
        FakeEntryPoint("dup2", FakeStatevector("dup", corrupt=True)),
        FakeEntryPoint("good", FakeStatevector("good", cost=1e30)),
    )
    assert engines.available() == BUILTINS + ["dup", "good"]
    failures = {d["name"]: d["error"] for d in engines.available(details=True) if d["status"] == "error"}
    assert "missing_dependency" in failures["import_error"]
    assert "SystemExit" in failures["exits"]
    assert "does not conform" in failures["not_an_engine"]
    assert "ZeroDivisionError" in failures["bad_factory"]
    assert "estimate" in failures["nonconforming"]
    assert "taken by a built-in" in failures["statevector"]
    assert "already registered" in failures["dup"]
    assert engines.get("statevector").implementation == "qassert-dense"  # not replaced
    assert engines.get("dup").corrupt is False  # the first one (by entry-point name) wins
    # checks are unaffected
    assert qassert.assert_state(ghz(3), "ghz").verdict == "pass"
    assert qassert.equiv(ghz(3), ghz(3)).verdict == "pass"
    # asking for a plugin that failed to load says why
    missing = qassert.assert_state(ghz(3), "ghz", engine="import_error")
    assert missing.verdict == "error" and missing.findings[0].code == "QA904"
    assert "missing_dependency" in missing.findings[0].hint


def test_entry_point_lookup_failure_is_isolated(plugins, monkeypatch):
    plugins()

    def broken(**kwargs):
        raise RuntimeError("metadata unreadable")

    monkeypatch.setattr(metadata, "entry_points", broken)
    registry.refresh()
    assert engines.available() == BUILTINS
    assert any("metadata unreadable" in d["error"] for d in engines.available(details=True) if d["status"] == "error")
    assert qassert.assert_state(ghz(2), "bell").verdict == "pass"


def test_plugin_discovery_can_be_disabled(plugins, monkeypatch):
    monkeypatch.setenv("QASSERT_ENGINE_PLUGINS", "0")
    plugins(FakeEntryPoint("one", FakeStatevector("one")))
    assert engines.available() == BUILTINS


def test_pyproject_declares_the_entry_point_group(plugins):
    import tomllib
    from pathlib import Path

    project = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())["project"]
    declared = project["entry-points"]["qassert.engines"]
    assert list(declared)[: len(BUILTINS)] == BUILTINS
    # qassert's bundled adapters are ordinary plugins of the same group (tests/test_engine_adapters.py)
    assert {name: value for name, value in declared.items() if name not in BUILTINS} == {
        "aer": "qassert.engines.aer:AerEngine",
        "mps": "qassert.engines.mps:MpsEngine",
        "exact": "qassert.engines.exact:ExactEngine",
        "tableau": "qassert.engines.proof:TableauEngine",
        "phasepoly": "qassert.engines.proof:PhasePolynomialEngine",
        "interval": "qassert.engines.proof:IntervalEngine",
        "symbolic": "qassert.engines.proof:SymbolicEngine",
        "zx": "qassert.engines.proof:ZXEngine",
    }
    builtin_entries = {name: value for name, value in declared.items() if name in BUILTINS}
    # qassert's own entries are recognised (not loaded twice, not reported as clashes)
    for name, value in builtin_entries.items():
        module, cls = value.split(":")
        assert registry._BUILTINS[name] == (module, cls)
    plugins(*[FakeEntryPoint(name, RuntimeError("must not be loaded"), value=value)
              for name, value in builtin_entries.items()])
    assert engines.available() == BUILTINS
    assert all(d["status"] == "ok" for d in engines.available(details=True))


def test_engine_that_raises_does_not_crash_the_check(register):
    register(FakeStatevector("crashy", crash=True))
    result = qassert.assert_state(ghz(3), "ghz", engine="crashy")
    assert result.verdict == "error" and result.findings[0].code == "QA906"
    assert "failed while running statevector()" in result.summary and "engine exploded" in result.summary
    assert result.details["engine"]["name"] is None
    crossed = qassert.assert_state(ghz(3), "ghz", engine="cross-check")
    assert crossed.verdict != "pass"


class Misshapen(FakeStatevector):
    def statevector(self, prepared, initial=None):
        return np.ones(3)


class BrokenTrajectory(FakeStatevector):
    def __init__(self):
        super().__init__("brokentrajectory")
        self.capabilities = {TRAJECTORY: Capability(TRAJECTORY, "exact")}

    def estimate(self, circuit, operation, *, num_qubits=None):
        return 0.0 if operation == TRAJECTORY and isinstance(circuit, _sim.Prepared) else None

    def trajectory(self, prepared):
        yield prepared.ops[0], _sim.simulate(_sim.Prepared(prepared.num_qubits, prepared.ops[:1]))
        raise RuntimeError("lost the state")


def test_engine_that_returns_nonsense_does_not_crash_the_check(register):
    register(Misshapen("misshapen"))
    result = qassert.assert_state(ghz(3), "ghz", engine="misshapen")
    assert result.verdict == "error" and result.findings[0].code == "QA906" and "shape" in result.summary
    register(BrokenTrajectory())
    traced = qassert.trace(ghz(3), engine="brokentrajectory")
    assert traced.verdict == "error" and traced.findings[0].code == "QA906" and "lost the state" in traced.summary


def test_engine_whose_estimate_raises_is_skipped(register):
    register(FakeStatevector("badestimate", bad_estimate=True))
    result = qassert.assert_state(ghz(3), "ghz")
    assert result.verdict == "pass" and result.details["engine"]["name"] == "statevector"
    rejected = result.details["engine"]["selection"]["rejected"]
    assert rejected == [{"name": "badestimate", "operation": "statevector",
                         "reason": "estimate() raised RuntimeError: estimate exploded"}]
    forced = qassert.assert_state(ghz(3), "ghz", engine="badestimate")
    assert forced.verdict == "error" and forced.findings[0].code == "QA906"


# --------------------------------------------------------------------------- every result, run_check, JSON


def test_every_result_carries_details_engine():
    qc = ghz(3)
    results = [
        qassert.assert_state(qc, "ghz"),
        qassert.assert_state(qc, "nonsense"),  # input error
        qassert.assert_state(qc, "ghz", atol=-1),
        qassert.assert_state(QuantumCircuit(0), "zero"),
        qassert.equiv(qc, qc),
        qassert.equiv(qc, qc, method="nope"),
        qassert.equiv(ghz(13), ghz(13), method="operator"),  # too large: inconclusive, no engine
        qassert.trace(qc),
        qassert.trace(qc, top_k=0),
        qassert.trace(ghz(20)),  # above max_qubits
        qassert.cost(qc),
        qassert.cost("not a circuit"),
        qassert.run_check("assert_state", qc, "ghz", timeout=-1),
    ]
    for result in results:
        info = result.details["engine"]
        assert set(info) >= {"name", "version", "guarantee", "operation", "selection"}, str(result)
        assert "mode" in info["selection"] and "reason" in info["selection"]
        if result.verdict in ("pass", "fail") and result.tool != "cost":
            assert info["name"] in BUILTINS and info["guarantee"] == result.confidence
    assert results[10].details["engine"]["selection"]["mode"] == "none"
    from qassert._deadline import timeout_result

    assert timeout_result("equiv", 1.0).details["engine"]["name"] is None


def test_measurement_map_failure_is_backed_without_an_engine():
    a = QuantumCircuit(13, 13)
    b = QuantumCircuit(13, 13)
    for qc in (a, b):
        qc.h(range(13))
    a.measure(range(13), range(13))
    b.measure(range(13), list(reversed(range(13))))
    result = qassert.equiv(a, b, method="operator")  # too wide for dense operators
    assert result.verdict == "fail" and result.confidence == "exact"
    assert result.findings[0].code == "QA205"
    info = result.details["engine"]
    assert info["name"] is None and info["guarantee"] == "exact" and "measurement-map" in info["backed_by"]


def test_engine_keyword_is_in_the_public_signatures():
    import inspect

    from qassert import _deadline

    for name in ("assert_state", "equiv", "trace"):
        parameter = inspect.signature(getattr(qassert, name)).parameters["engine"]
        assert parameter.default == "auto" and parameter.kind is inspect.Parameter.KEYWORD_ONLY
        assert _deadline.supports_kwarg(name, "engine")
    assert "engine" not in inspect.signature(qassert.cost).parameters
    assert not _deadline.supports_kwarg("cost", "engine")


def test_run_check_passes_engine_inline():
    assert qassert.run_check("assert_state", ghz(3), "ghz", engine="stabilizer").details["engine"]["name"] == "stabilizer"
    assert qassert.run_check("equiv", ghz(3), ghz(3), engine="qcec", timeout=60).details["engine"]["name"] == "qcec"
    assert qassert.run_check("trace", ghz(3), engine="qcec").findings[0].code == "QA906"


def test_run_check_passes_engine_to_the_worker_process(monkeypatch):
    from qassert import _deadline as dl

    started = []
    real = dl._run_worker
    monkeypatch.setattr(dl, "_run_worker", lambda *a, **k: (started.append(a[0]), real(*a, **k))[1])
    inline = qassert.assert_state(ghz(4), "ghz", engine="stabilizer")
    worker = qassert.run_check("assert_state", ghz(4), "ghz", engine="stabilizer", timeout=120, inline_max_qubits=0)
    assert started == ["assert_state"]
    assert worker.to_dict() == inline.to_dict()
    assert worker.details["engine"]["name"] == "stabilizer"
    refused = qassert.run_check("assert_state", ghz(4), "ghz", engine="qcec", timeout=120, inline_max_qubits=0)
    assert refused.verdict == "error" and refused.findings[0].code == "QA906" and len(started) == 2
    crossed = qassert.run_check("equiv", ghz(3), ghz(3), engine="cross-check", timeout=120, inline_max_qubits=0)
    assert crossed.verdict == "pass" and crossed.details["engine"]["cross_check"]["agree"] is True


def test_run_check_sends_runtime_engines_to_the_worker(register, monkeypatch):
    from qassert import _deadline as dl

    started = []
    real = dl._run_worker
    monkeypatch.setattr(dl, "_run_worker", lambda *a, **k: (started.append(a[0]), real(*a, **k))[1])
    register(FakeStatevector("fakesv", cost=0.0))
    result = qassert.run_check("assert_state", ghz(4), "ghz", engine="fakesv", timeout=120, inline_max_qubits=0)
    assert started == ["assert_state"]
    assert result.verdict == "pass" and result.details["engine"]["name"] == "fakesv"
    # `auto` in the worker sees the same engines as `auto` here
    auto = qassert.run_check("assert_state", ghz(4), "ghz", timeout=120, inline_max_qubits=0)
    assert auto.details["engine"]["name"] == "fakesv" == qassert.assert_state(ghz(4), "ghz").details["engine"]["name"]


def test_run_check_with_an_unpicklable_runtime_engine_runs_inline(register, monkeypatch):
    from qassert import _deadline as dl

    monkeypatch.setattr(dl.subprocess, "Popen", lambda *a, **k: pytest.fail("no worker expected"))
    register(Unpicklable())
    result = qassert.run_check("assert_state", ghz(4), "ghz", engine="unpicklable", timeout=120, inline_max_qubits=0)
    assert result.verdict == "pass" and result.details["engine"]["name"] == "unpicklable"
    assert result.details["timeout_enforced"] is False
    assert "unpicklable" in result.details["timeout_not_enforced_reason"]


_JSON_SCRIPT = """
import json, sys
from qiskit import QuantumCircuit
import qassert

def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(1, n):
        qc.cx(0, i)
    return qc

wrong = ghz(4); wrong.x(1)
dyn = QuantumCircuit(2, 1); dyn.h(0); dyn.measure(0, 0); dyn.cx(0, 1)
out = [
    qassert.assert_state(ghz(4), "ghz"),
    qassert.assert_state(wrong, "ghz"),
    qassert.assert_state(ghz(4), "ghz", engine="stabilizer"),
    qassert.assert_state(wrong, "ghz", engine="cross-check"),
    qassert.assert_state(ghz(30), "ghz"),
    qassert.assert_state(ghz(30), "ghz", engine="statevector"),
    qassert.assert_state(dyn, {"0": 0.5, "1": 0.5}),
    qassert.equiv(ghz(4), wrong),
    qassert.equiv(ghz(4), ghz(4), engine="cross-check"),
    qassert.equiv(ghz(12), ghz(12)),
    qassert.trace(ghz(3)),
    qassert.trace(dyn, engine="cross-check"),
    qassert.cost(ghz(3)),
]
sys.stdout.write(json.dumps([r.to_dict() for r in out], sort_keys=False))
"""


def test_json_output_is_deterministic_across_processes():
    outputs = []
    for seed in ("0", "1", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [src, env.get("PYTHONPATH")]))
        done = subprocess.run([sys.executable, "-c", _JSON_SCRIPT], capture_output=True, text=True, env=env, timeout=300)
        assert done.returncode == 0, done.stderr[-2000:]
        outputs.append(done.stdout)
    assert outputs[0] == outputs[1] == outputs[2]
    results = json.loads(outputs[0])
    assert all("engine" in r["details"] for r in results)
    assert [r["details"]["engine"]["name"] for r in results] == [
        "statevector", "statevector", "stabilizer", "statevector", "stabilizer", None, "branch",
        "statevector", "statevector", "qcec", "statevector", "branch", None,
    ]


def test_json_output_is_deterministic_in_process():
    wrong = ghz(5)
    wrong.s(2)
    for call in (
        lambda: qassert.assert_state(wrong, "ghz", engine="cross-check"),
        lambda: qassert.equiv(ghz(5), wrong, engine="cross-check"),
        lambda: qassert.assert_state(ghz(26), "ghz"),
        lambda: qassert.trace(teleport()),
    ):
        assert call().to_json() == call().to_json()


def test_engines_package_imports_nothing_heavy():
    code = (
        "import sys, qassert, qassert.engines, qassert.engines.session, qassert.engines.select, "
        "qassert.engines.verdict, qassert.engines.registry; "
        "bad = [m for m in ('qiskit', 'numpy', 'mqt') if m in sys.modules]; "
        "assert not bad, bad; "
        "assert not any(m.startswith('qassert.engines.s') and m.endswith(('statevector', 'stabilizer')) for m in sys.modules)"
    )
    src = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [src, os.environ.get("PYTHONPATH")])))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]


def test_the_example_in_the_plugin_guide_works(register):
    from pathlib import Path

    text = (Path(__file__).parent.parent / "docs" / "engines.md").read_text()
    start = text.index("```python\nimport numpy as np")
    code = text[start + len("```python\n"): text.index("```", start + 10)]
    namespace: dict = {}
    exec(compile(code, "docs/engines.md", "exec"), namespace)  # noqa: S102 - our own documentation
    engine = namespace["QiskitStatevectorEngine"]()
    assert validate(engine) == []
    register(engine)
    wrong = ghz(4)
    wrong.z(1)
    for circuit, verdict in ((ghz(4), "pass"), (wrong, "fail")):
        result = qassert.assert_state(circuit, "ghz", engine="qiskit-sv")
        assert result.verdict == verdict and result.details["engine"]["name"] == "qiskit-sv"
        crossed = qassert.assert_state(circuit, "ghz", engine="cross-check")
        assert crossed.verdict == verdict and crossed.details["engine"]["cross_check"]["agree"] is True
    assert qassert.assert_state(ghz(21), "ghz", engine="qiskit-sv").findings[0].code == "QA906"
