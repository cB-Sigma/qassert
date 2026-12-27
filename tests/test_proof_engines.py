"""The proof engines ``tableau``, ``phasepoly``, ``interval`` and ``symbolic`` (``qassert.engines.proof``).

* unit tests per engine: pass, fail, not decided, out of scope;
* differential tests against ``statevector`` / ``stabilizer`` / ``exact`` on seeded random circuits;
* wide circuits (hundreds to thousands of qubits) against Qiskit's stabilizer simulator or a ground
  truth that is known by construction;
* checks that were "inconclusive" without the proof engines and are decided with them;
* selection: ``auto`` is unchanged where another engine decides, forced engines, cross-check, QA907;
* certificates: built from the evidence of the decision, and valid.

Every certificate produced here is checked: by the independent checker ``qucert`` when it can be
imported (installed, or its source directory in ``QUCERT_SRC``), else by re-deciding the file with
``tests/test_certificates_v11.decide``.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import UnitaryGate
from qiskit.quantum_info import Clifford, StabilizerState, Statevector

import qassert
import qassert.engines as engines
from qassert.core import _cert11
from qassert.engines import registry
from qassert.engines.base import (
    EQUIVALENCE_PROOF,
    STATE_PROOF,
    Capability,
    Engine,
    EquivalenceClaim,
    ProofOutcome,
    StateClaim,
    validate,
)

pytestmark = pytest.mark.bundled_engines

# (the engine `zx`, whose proof is a search and which `auto` keeps for the end, has its own tests: test_zx.py)
PROOF_ENGINES = ("tableau", "phasepoly", "interval", "symbolic")

# --------------------------------------------------------------------------- checking certificates

if os.environ.get("QUCERT_SRC"):
    sys.path.insert(0, os.environ["QUCERT_SRC"])
try:
    import qucert
except ImportError:  # the checker is a separate package
    qucert = None

CHECKED = {"qucert": 0, "redecided": 0}


def assert_valid(certificate):
    """The certificate is one a checker accepts."""
    assert isinstance(certificate, dict)
    json.dumps(certificate)
    if qucert is not None:
        report = qucert.check(certificate)
        assert report.status == "valid", (report.status, getattr(report, "reason", None), getattr(report, "message", None))
        CHECKED["qucert"] += 1
    else:
        from test_certificates_v11 import decide

        assert decide(certificate) is True
        CHECKED["redecided"] += 1


def certified(result, evidence=None):
    """A decided proof result: confidence ``proven`` and a valid certificate of the same verdict."""
    assert result.verdict in ("pass", "fail"), result.summary
    assert result.confidence == "proven", (result.confidence, result.summary)
    info = result.details["certificate"]
    assert info["emitted"], info
    certificate = result.certificate
    assert certificate["qucert_version"] == "1.1"
    assert certificate["claim"]["verdict"] == result.verdict
    assert certificate["evidence"]["type"] == result.details["proof"]["evidence"]
    if evidence is not None:
        assert certificate["evidence"]["type"] == evidence
    assert_valid(certificate)
    return certificate


# --------------------------------------------------------------------------- circuits


def clifford_circuit(rng, n, gates, wide=False):
    qc = QuantumCircuit(n)
    names = ["h", "s", "sdg", "x", "y", "z", "sx", "sxdg", "cx", "cz", "cy", "swap", "h", "cx"]
    if not wide:
        names += ["iswap", "rz", "rx", "ry", "p", "rzz", "ocx"]
    for _ in range(gates):
        name = rng.choice(names)
        q = rng.sample(range(n), 2) if n > 1 else [0, 0]
        quarter = rng.choice([math.pi / 2, -math.pi / 2, math.pi, 0.0, 3 * math.pi / 2])
        if name in ("h", "s", "sdg", "x", "y", "z", "sx", "sxdg"):
            getattr(qc, name)(q[0])
        elif name in ("rz", "rx", "ry", "p"):
            getattr(qc, name)(quarter, q[0])
        elif n == 1:
            qc.s(0)
        elif name == "ocx":
            qc.cx(q[0], q[1], ctrl_state=0)
        elif name == "rzz":
            qc.rzz(quarter, q[0], q[1])
        else:
            getattr(qc, name)(q[0], q[1])
    return qc


ANGLES = [0.3, 0.4, -0.7, 1.1, math.pi / 4, math.pi / 2, -math.pi / 8, math.pi, 2.5, 1e-3, 1 / 3, 123.456]


def diagonal_circuit(rng, n, gates, dyadic=False):
    """x, cx, swap and diagonal gates: the phase-polynomial gate set."""
    qc = QuantumCircuit(n)
    names = ["x", "cx", "cx", "swap", "z", "s", "sdg", "t", "tdg", "p", "rz", "rzz", "cz", "cp", "crz", "ccz", "gp"]
    for _ in range(gates):
        name = rng.choice(names)
        q = rng.sample(range(n), min(n, 3))
        angle = rng.choice([math.pi / 4, -math.pi / 2, math.pi / 8, math.pi]) if dyadic else rng.choice(ANGLES)
        if name in ("x", "z", "s", "sdg", "t", "tdg"):
            getattr(qc, name)(q[0])
        elif name in ("p", "rz"):
            getattr(qc, name)(angle, q[0])
        elif name == "gp":
            qc.global_phase += angle
        elif len(q) < 2:
            qc.t(q[0])
        elif name in ("cx", "swap", "cz"):
            getattr(qc, name)(q[0], q[1])
        elif name in ("rzz", "cp", "crz"):
            getattr(qc, name)(angle, q[0], q[1])
        elif len(q) < 3:
            qc.cz(q[0], q[1])
        else:
            qc.ccz(*q)
    return qc


def generic_circuit(rng, n, gates, dyadic=False):
    qc = QuantumCircuit(n)
    names = ["h", "s", "t", "x", "y", "sx", "cx", "cz", "swap", "rz", "rx", "ry", "p", "rzz", "u", "cp", "crx", "ch",
             "ccx"]
    for _ in range(gates):
        name = rng.choice(names)
        q = rng.sample(range(n), min(n, 3))

        def angle():
            return rng.choice([math.pi / 4, -math.pi / 2, math.pi / 8, math.pi]) if dyadic else rng.choice(ANGLES)

        if name in ("h", "s", "t", "x", "y", "sx"):
            getattr(qc, name)(q[0])
        elif name in ("rz", "rx", "ry", "p"):
            getattr(qc, name)(angle(), q[0])
        elif name == "u":
            qc.u(angle(), angle(), angle(), q[0])
        elif len(q) < 2:
            qc.h(q[0])
        elif name in ("cx", "cz", "swap", "ch"):
            getattr(qc, name)(q[0], q[1])
        elif name in ("rzz", "cp", "crx"):
            getattr(qc, name)(angle(), q[0], q[1])
        elif len(q) < 3:
            qc.cx(q[0], q[1])
        else:
            qc.ccx(*q)
    return qc


def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    return qc


def without_proof_engines(monkeypatch):
    """qassert as it was before the proof engines (the other bundled engines stay)."""
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", ",".join(PROOF_ENGINES + ("zx",)))
    registry.refresh()


def with_all_engines(monkeypatch):
    monkeypatch.delenv("QASSERT_DISABLE_ENGINES", raising=False)
    registry.refresh()


# --------------------------------------------------------------------------- the interface


def test_the_proof_engines_are_registered_plugins():
    names = engines.available()
    described = {d["name"]: d for d in engines.available(details=True)}
    for name in PROOF_ENGINES:
        assert name in names
        engine = engines.get(name)
        assert validate(engine) == []
        assert registry.source(name).startswith("entry-point:")
        info = described[name]
        assert info["status"] == "ok"
        json.dumps(info)
        for capability in info["capabilities"]:
            assert capability["guarantee"] == "proven"
            assert capability["operation"] in (STATE_PROOF, EQUIVALENCE_PROOF)
            assert capability["auto_max_cost"] == 2**28
    assert set(engines.get("tableau").capabilities) == {STATE_PROOF, EQUIVALENCE_PROOF}
    assert set(engines.get("interval").capabilities) == {STATE_PROOF, EQUIVALENCE_PROOF}
    assert set(engines.get("phasepoly").capabilities) == {EQUIVALENCE_PROOF}
    assert set(engines.get("symbolic").capabilities) == {EQUIVALENCE_PROOF}
    limits = {(n, c.operation): c.max_qubits for n in PROOF_ENGINES for c in engines.get(n).capabilities.values()}
    assert limits == {
        ("tableau", STATE_PROOF): 16384, ("tableau", EQUIVALENCE_PROOF): 16384,
        ("phasepoly", EQUIVALENCE_PROOF): 16384,
        ("interval", STATE_PROOF): 16, ("interval", EQUIVALENCE_PROOF): 8,
        ("symbolic", EQUIVALENCE_PROOF): 7,
    }
    # the three that share the lowering and the procedures are never cross-checked against each other
    assert {engines.get(n).implementation for n in ("tableau", "phasepoly", "interval")} == {"qassert-certprove"}
    assert engines.get("symbolic").implementation == engines.get("exact").implementation


def test_a_proof_outcome_is_pass_fail_or_not_decided():
    assert ProofOutcome("pass", "x", "float").decided and not ProofOutcome(None, "x", reason="why").decided
    with pytest.raises(ValueError):
        ProofOutcome("inconclusive", "x")
    with pytest.raises(ValueError):
        ProofOutcome("pass", "x")  # a decision states its scope
    with pytest.raises(ValueError):
        Capability(STATE_PROOF, "proven", auto_max_cost=-1)


def test_estimates_are_definite_and_explained():
    tableau, phasepoly, interval, symbolic = (engines.get(n) for n in PROOF_ENGINES)
    clifford, generic = ghz(5), QuantumCircuit(5)
    generic.t(0)
    generic.h(1)
    claim = EquivalenceClaim(clifford, clifford.copy())
    assert tableau.estimate(claim, EQUIVALENCE_PROOF) > 0
    assert tableau.estimate(claim, "statevector") is None
    assert tableau.estimate(clifford, EQUIVALENCE_PROOF) is None  # not a claim
    assert tableau.estimate(EquivalenceClaim(generic, generic), EQUIVALENCE_PROOF) is None
    assert "Clifford form" in tableau.explain(EquivalenceClaim(generic, generic), EQUIVALENCE_PROOF)
    assert phasepoly.estimate(claim, EQUIVALENCE_PROOF) is None
    assert "phase-polynomial gate set" in phasepoly.explain(claim, EQUIVALENCE_PROOF)
    assert interval.estimate(claim, EQUIVALENCE_PROOF) > tableau.estimate(claim, EQUIVALENCE_PROOF)
    assert interval.estimate(EquivalenceClaim(clifford, clifford, True, True), EQUIVALENCE_PROOF) is None
    assert "measured" in interval.explain(EquivalenceClaim(clifford, clifford, True, True), EQUIVALENCE_PROOF)
    assert interval.estimate(EquivalenceClaim(ghz(9), ghz(9)), EQUIVALENCE_PROOF) is None
    assert interval.estimate(StateClaim(ghz(16), "ghz"), STATE_PROOF) > 0
    assert interval.estimate(StateClaim(ghz(17), "ghz"), STATE_PROOF) is None
    assert "limit of 16" in interval.explain(StateClaim(ghz(17), "ghz"), STATE_PROOF)
    assert symbolic.estimate(claim, EQUIVALENCE_PROOF) is None
    assert "no angle to treat as a symbol" in symbolic.explain(claim, EQUIVALENCE_PROOF)
    assert tableau.estimate(StateClaim(clifford, [1, 0]), STATE_PROOF) is None  # a statevector target
    assert tableau.estimate(StateClaim(clifford, "w"), STATE_PROOF) is None  # W on 5 qubits is not a stabilizer state
    assert interval.estimate(StateClaim(clifford, "w"), STATE_PROOF) is None
    layout = QuantumCircuit(2)
    layout.h(0)
    from qiskit import transpile

    mapped = transpile(layout, coupling_map=[[0, 1], [1, 2]], initial_layout=[2, 1], optimization_level=0)
    assert tableau.estimate(StateClaim(mapped, "zero"), STATE_PROOF) is None
    assert "layout" in tableau.explain(StateClaim(mapped, "zero"), STATE_PROOF)


# --------------------------------------------------------------------------- tableau


def test_tableau_equivalence_pass_fail_and_measured():
    a = ghz(6)
    b = a.copy()
    b.h(2); b.s(2); b.s(2); b.h(2); b.x(2)  # noqa: E702 - HZH X = identity
    b.global_phase = 0.4
    result = qassert.equiv(a, b, engine="tableau", certificate=True)
    assert result.verdict == "pass" and result.details["engine"]["name"] == "tableau"
    assert result.details["engine"]["operation"] == EQUIVALENCE_PROOF
    assert result.details["engine"]["guarantee"] == "proven" and result.details["method"] == "tableau"
    assert result.details["proof"]["evidence"] == "stabilizer-tableau"
    assert "global_phase_radians" in result.details  # measured on the probe inputs, like the QCEC method
    certified(result, "stabilizer-tableau")

    c = a.copy()
    c.z(3)
    result = qassert.equiv(a, c, engine="tableau", certificate=True)
    assert result.verdict == "fail"
    assert [f.code for f in result.findings] == ["QA201"]
    assert "counterexample" in result.findings[0].data  # the diagnosis of the probe inputs
    certified(result, "stabilizer-tableau")

    d = a.copy()
    d.s(1)
    assert qassert.equiv(a, d, engine="tableau").verdict == "fail"
    result = qassert.equiv(a, d, engine="tableau", compare="measured", certificate=True)
    assert result.verdict == "pass" and "as measured circuits" in result.summary
    certified(result)
    d.h(1)
    result = qassert.equiv(a, d, engine="tableau", compare="measured")
    assert result.verdict == "inconclusive"  # a measured fail is not something a tableau proves


def test_tableau_with_the_global_phase_counting():
    a = ghz(4)
    b = a.copy()
    b.global_phase = 0.25
    # equal tableaux: a pass needs the phase, which a tableau does not hold; not a fail either
    result = qassert.equiv(a, b, engine="tableau", up_to_global_phase=False)
    assert result.verdict == "inconclusive" and result.confidence == "none"
    assert [f.code for f in result.findings][0] == "QA908"
    assert result.details["engine"]["name"] == "tableau"
    assert result.details["engine"]["selection"]["undecided"][0]["name"] == "tableau"
    # different tableaux: not equivalent whether the phase counts or not
    c = a.copy()
    c.x(0)
    result = qassert.equiv(a, c, engine="tableau", up_to_global_phase=False, certificate=True)
    assert result.verdict == "fail"
    assert certified(result)["claim"]["up_to_global_phase"] is False


def test_tableau_fail_needs_a_tolerance_below_the_clifford_gap():
    a = QuantumCircuit(2)
    b = QuantumCircuit(2)
    b.s(0)
    assert qassert.equiv(a, b, engine="tableau", atol=0.7).verdict == "fail"
    # sqrt(2 - sqrt(2)) = 0.765: above it different tableaux prove nothing
    result = qassert.equiv(a, b, engine="tableau", atol=0.8)
    assert result.verdict == "inconclusive"
    assert qassert.equiv(a, b, engine="statevector", atol=0.8).verdict == "pass"  # (and the truth is a pass)


def test_tableau_out_of_scope_is_an_error():
    a = QuantumCircuit(3)
    a.t(0)
    result = qassert.equiv(a, a.copy(), engine="tableau")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]
    assert "Clifford form" in result.summary
    assert "statevector" in result.findings[0].data["engines_that_can"]
    result = qassert.assert_state(a, "zero", engine="tableau")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]
    result = qassert.assert_state(ghz(3), [1, 0, 0, 0, 0, 0, 0, 1], engine="tableau")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]
    result = qassert.equiv(ghz(3), ghz(3), engine="tableau", method="qcec")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]
    result = qassert.trace(ghz(3), engine="tableau")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]


def test_tableau_states():
    qc = ghz(5)
    result = qassert.assert_state(qc, "ghz", engine="tableau", certificate=True)
    assert result.verdict == "pass" and result.details["engine"]["operation"] == STATE_PROOF
    assert result.details["method"] == "tableau" and result.details["compared"] == "state"
    certified(result, "stabilizer-tableau")
    result = qassert.assert_state(qc, "plus", engine="tableau", certificate=True)
    assert result.verdict == "fail" and [f.code for f in result.findings] == ["QA101"]
    certified(result)
    # a target circuit, a subset, probabilities
    certified(qassert.assert_state(qc, ghz(5), engine="tableau", certificate=True))
    result = qassert.assert_state(qc, {"00": 0.5, "11": 0.5}, qubits=[0, 4], engine="tableau", certificate=True)
    assert result.verdict == "pass" and result.details["compared"] == "probabilities"
    certified(result)
    result = qassert.assert_state(qc, {"00": 0.5, "01": 0.5}, qubits=[0, 4], engine="tableau", certificate=True)
    assert result.verdict == "fail"
    certified(result)
    result = qassert.assert_state(qc, "bell", qubits=[0, 1], engine="tableau", certificate=True)
    assert result.verdict == "fail"  # the reduced state of two GHZ qubits is mixed
    certified(result)
    # final measurements are ignored, as everywhere
    measured = qc.copy()
    measured.measure_all()
    assert qassert.assert_state(measured, "ghz", engine="tableau").verdict == "pass"


def test_tableau_state_not_decided():
    qc = ghz(3)
    # the phase counts: nothing a tableau can say about a pass
    result = qassert.assert_state(qc, "ghz", engine="tableau", up_to_global_phase=False)
    assert result.verdict == "inconclusive" and [f.code for f in result.findings][0] == "QA908"
    # probabilities that are not exact numbers summing to exactly 1
    result = qassert.assert_state(qc, {"000": 1 / 3, "111": 2 / 3}, engine="tableau")
    assert result.verdict == "inconclusive"
    assert "sum to exactly 1" in result.summary
    # a subset: between 1 - F > atol (fail) and sqrt(1 - F) <= atol (pass) nothing is proven
    result = qassert.assert_state(qc, "zero", qubits=[0], engine="tableau", atol=0.6)
    assert result.verdict == "inconclusive"  # F = 1/2: 1 - F = 0.5 <= 0.6 < sqrt(0.5)
    assert qassert.assert_state(qc, "zero", qubits=[0], engine="tableau", atol=0.4).verdict == "fail"
    assert qassert.assert_state(qc, "zero", qubits=[0], engine="tableau", atol=0.8).verdict == "pass"
    # a bad target is the same input error as with any engine
    result = qassert.assert_state(qc, "bell", engine="tableau")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA904"]
    result = qassert.assert_state(qc, {"0": 1.0}, engine="tableau")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA904"]


# --------------------------------------------------------------------------- phasepoly


def test_phasepoly_pass_fail_and_phases():
    a = QuantumCircuit(4)
    a.cx(0, 1); a.rz(0.3, 1); a.cx(1, 2); a.cp(1.1, 2, 3); a.t(0); a.x(3)  # noqa: E702
    b = a.copy()
    b.rz(0.7, 2); b.rz(-0.7, 2)  # noqa: E702
    result = qassert.equiv(a, b, engine="phasepoly", certificate=True)
    assert result.verdict == "pass" and result.details["engine"]["name"] == "phasepoly"
    certified(result, "phase-polynomial")
    result = qassert.equiv(a, b, engine="phasepoly", up_to_global_phase=False, certificate=True)
    assert result.verdict == "pass" and "global phase included" in result.summary
    certified(result)

    c = a.copy()
    c.rz(1e-3, 0)
    result = qassert.equiv(a, c, engine="phasepoly", certificate=True)
    assert result.verdict == "fail"
    assert "witness" in certified(result)["evidence"] and "witness" in result.details["proof"]

    d = a.copy()
    d.global_phase = 0.5
    assert qassert.equiv(a, d, engine="phasepoly").verdict == "pass"
    result = qassert.equiv(a, d, engine="phasepoly", up_to_global_phase=False, certificate=True)
    assert result.verdict == "fail" and "differ by a global phase" in result.summary
    assert [f.code for f in result.findings] == ["QA204"]
    certified(result)

    e = a.copy()
    e.cx(0, 3)  # another linear part
    result = qassert.equiv(a, e, engine="phasepoly", certificate=True)
    assert result.verdict == "fail" and "witness" not in certified(result)["evidence"]
    # measured: only the linear parts count
    result = qassert.equiv(a, c, engine="phasepoly", compare="measured", certificate=True)
    assert result.verdict == "pass"
    certified(result)
    assert qassert.equiv(a, e, engine="phasepoly", compare="measured").verdict == "inconclusive"


def test_phasepoly_recognises_identities_between_parities():
    # z(0) z(1) = cx(0,1) z(1) cx(0,1): different coefficients, equal functions (section 21.3)
    a = QuantumCircuit(2)
    a.z(0)
    a.z(1)
    b = QuantumCircuit(2)
    b.cx(0, 1); b.z(1); b.cx(0, 1)  # noqa: E702
    certified(qassert.equiv(a, b, engine="phasepoly", up_to_global_phase=False, certificate=True))
    # ccz from t gates on parities (the usual 7-T decomposition without the hadamards)
    a = QuantumCircuit(3)
    a.ccz(0, 1, 2)
    b = QuantumCircuit(3)
    b.cx(1, 2); b.tdg(2); b.cx(0, 2); b.t(2); b.cx(1, 2); b.tdg(2); b.cx(0, 2)  # noqa: E702
    b.t(1); b.t(2); b.cx(0, 1); b.t(0); b.tdg(1); b.cx(0, 1)  # noqa: E702
    result = qassert.equiv(a, b, engine="phasepoly", up_to_global_phase=False, certificate=True)
    assert result.verdict == "pass"
    certified(result)
    assert qassert.equiv(a, b, engine="statevector", up_to_global_phase=False).verdict == "pass"
    b.t(0)
    result = qassert.equiv(a, b, engine="phasepoly", certificate=True)
    assert result.verdict == "fail"  # found by the smallest monomial with an odd coefficient
    certified(result)


def test_phasepoly_not_decided_and_out_of_scope():
    a = QuantumCircuit(3)
    a.cx(0, 1)
    a.rz(0.3, 1)
    b = a.copy()
    b.rz(1e-12, 2)  # a difference far below atol: no exact identity, and no witness of a violation
    result = qassert.equiv(a, b, engine="phasepoly")
    assert result.verdict == "inconclusive" and [f.code for f in result.findings][0] == "QA908"
    assert qassert.equiv(a, b, engine="statevector").verdict == "pass"
    h = QuantumCircuit(3)
    h.h(0)
    result = qassert.equiv(h, h.copy(), engine="phasepoly")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]
    assert "phase-polynomial gate set" in result.summary
    result = qassert.assert_state(a, "zero", engine="phasepoly")  # no state claims
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]


# --------------------------------------------------------------------------- interval


def test_interval_states():
    rng = random.Random(11)
    qc = generic_circuit(rng, 6, 30)
    result = qassert.assert_state(qc, qc.copy(), engine="interval", certificate=True)
    assert result.verdict == "pass" and result.details["engine"]["name"] == "interval"
    assert result.details["proof"]["precision"] == 128
    certified(result, "interval")
    other = qc.copy()
    other.rz(0.2, 0)
    result = qassert.assert_state(qc, other, engine="interval", certificate=True)
    assert result.verdict == "fail"
    certified(result)
    # the global phase, a subset, exact probabilities
    shifted = qc.copy()
    shifted.global_phase += 0.3
    assert qassert.assert_state(qc, shifted, engine="interval").verdict == "pass"
    result = qassert.assert_state(qc, shifted, engine="interval", up_to_global_phase=False, certificate=True)
    assert result.verdict == "fail"
    certified(result)
    w = QuantumCircuit(3)  # an arbitrary-angle preparation of W
    w.ry(2 * math.acos(math.sqrt(1 / 3)), 0)
    w.ch(0, 1)
    w.cx(1, 2)
    w.cx(0, 1)
    w.x(0)
    assert qassert.assert_state(w, "w", engine="statevector").verdict == "pass"
    result = qassert.assert_state(w, {"00": 0.5, "01": 0.25, "10": 0.25}, qubits=[0, 1], engine="interval", atol=0.2,
                                  certificate=True)
    assert result.verdict == "pass"  # the marginal is (1/3, 1/3, 1/3, 0): total variation 1/6
    certified(result)
    result = qassert.assert_state(w, {"00": 0.5, "01": 0.25, "10": 0.25}, qubits=[0, 1], engine="interval", atol=0.1,
                                  certificate=True)
    assert result.verdict == "fail"
    certified(result)
    plus = QuantumCircuit(2)
    plus.h(0)
    result = qassert.assert_state(w, plus, qubits=[0, 1], engine="interval", certificate=True)
    assert result.verdict == "fail"
    certified(result)


def test_interval_equivalence():
    rng = random.Random(12)
    a = generic_circuit(rng, 4, 25)
    b = a.copy()
    b.rx(0.37, 1); b.rx(-0.37, 1)  # noqa: E702
    result = qassert.equiv(a, b, engine="interval", certificate=True)
    assert result.verdict == "pass"
    assert "phase" in certified(result, "interval")["evidence"]
    result = qassert.equiv(a, b, engine="interval", up_to_global_phase=False, certificate=True)
    assert result.verdict == "pass"
    certified(result)
    c = a.copy()
    c.ry(1e-3, 2)
    result = qassert.equiv(a, c, engine="interval", certificate=True)
    assert result.verdict == "fail" and "witness" in result.details["proof"]
    certified(result)
    d = a.copy()
    d.global_phase += 1e-3
    assert qassert.equiv(a, d, engine="interval").verdict == "pass"
    result = qassert.equiv(a, d, engine="interval", up_to_global_phase=False, certificate=True)
    assert result.verdict == "fail" and "differ by a global phase" in result.summary
    certified(result)
    # different widths: the narrower circuit is padded, as the check does
    narrow = QuantumCircuit(2)
    narrow.rx(0.3, 0)
    wide = QuantumCircuit(3)
    wide.rx(0.3, 0)
    result = qassert.equiv(narrow, wide, engine="interval", certificate=True)
    assert result.verdict == "pass"
    assert certified(result)["circuits"]["a"]["num_qubits"] == 3


def test_interval_decides_only_outside_its_bound():
    # operator distance 0.075 < atol = 0.1, but the pass test bounds it by the Frobenius norm (0.21): no
    # proof of a pass; and there is no violation to witness. Not decided.
    a = QuantumCircuit(3)
    a.h(0)
    a.cx(0, 1)
    b = a.copy()
    b.rz(0.15, 2)
    result = qassert.equiv(a, b, engine="interval", atol=0.1)
    assert result.verdict == "inconclusive" and result.confidence == "none"
    assert [f.code for f in result.findings][0] == "QA908"
    assert "bounds do not prove" in result.summary
    assert qassert.equiv(a, b, engine="statevector", atol=0.1).verdict == "pass"
    # with room for the Frobenius bound it is a proven pass, and beyond the tolerance a proven fail
    assert qassert.equiv(a, b, engine="interval", atol=0.3).verdict == "pass"
    assert qassert.equiv(a, b, engine="interval", atol=0.05).verdict == "fail"


def test_interval_out_of_scope():
    result = qassert.assert_state(ghz(17), "ghz", engine="interval")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]
    assert "limit of 16" in result.summary
    result = qassert.equiv(ghz(9), ghz(9), engine="interval")
    assert result.verdict == "error" and "limit of 8" in result.summary
    result = qassert.equiv(ghz(3), ghz(3), engine="interval", compare="measured")
    assert result.verdict == "error" and "measured" in result.summary
    matrix = QuantumCircuit(1)
    matrix.append(UnitaryGate([[0, 1], [1, 0]]), [0])
    result = qassert.equiv(matrix, matrix.copy(), engine="interval")
    assert result.verdict == "error" and "floating-point matrix" in result.summary
    long = QuantumCircuit(1)
    for _ in range(40):
        long.rx(0.1, 0)
    assert qassert.equiv(long, long.copy(), engine="interval").verdict == "pass"


def test_interval_takes_what_the_emitter_declines(monkeypatch):
    """16-qubit states (and 8-qubit equivalences) beyond what qassert spends on a certificate after a check."""
    rng = random.Random(13)
    qc = generic_circuit(rng, 16, 70)
    target = qc.copy()
    declined = qassert.assert_state(qc, target, certificate=True)
    assert declined.verdict == "pass" and declined.confidence == "exact"
    assert declined.details["certificate"]["emitted"] is False
    assert "engine='interval'" in declined.details["certificate"]["reason"]
    result = qassert.assert_state(qc, target, engine="interval", certificate=True)
    assert result.verdict == "pass"
    certified(result, "interval")


# --------------------------------------------------------------------------- symbolic


def test_symbolic_bound_circuits():
    a = QuantumCircuit(2)
    a.rz(0.3, 0)
    a.cx(0, 1)
    a.rx(0.7, 1)
    b = QuantumCircuit(2)
    b.rz(0.15, 0); b.rz(0.15, 0); b.cx(0, 1); b.rx(0.7, 1)  # noqa: E702
    result = qassert.equiv(a, b, engine="symbolic", certificate=True)
    assert result.verdict == "pass" and result.details["engine"]["name"] == "symbolic"
    assert result.details["proof"]["symbols"] == 2 and result.details["proof"]["grid_points"] >= 4
    certified(result, "symbolic")
    certified(qassert.equiv(a, b, engine="symbolic", up_to_global_phase=False, certificate=True))
    certified(qassert.equiv(a, b, engine="symbolic", compare="measured", certificate=True))
    # p(x) and rz(x) differ by a phase that depends on x
    p = QuantumCircuit(1)
    p.p(0.3, 0)
    rz = QuantumCircuit(1)
    rz.rz(0.3, 0)
    assert qassert.equiv(p, rz, engine="symbolic").verdict == "pass"
    result = qassert.equiv(p, rz, engine="symbolic", up_to_global_phase=False)
    assert result.verdict == "inconclusive"  # not an identity; a fail is not something this engine proves
    c = b.copy()
    c.rz(0.1, 1)
    result = qassert.equiv(a, c, engine="symbolic")
    assert result.verdict == "inconclusive" and [f.code for f in result.findings][0] == "QA908"
    assert "not exactly equivalent" in result.summary
    result = qassert.equiv(ghz(3), ghz(3), engine="symbolic")
    assert result.verdict == "error" and "no angle to treat as a symbol" in result.summary
    wide = QuantumCircuit(8)
    wide.rz(0.3, 0)
    result = qassert.equiv(wide, wide.copy(), engine="symbolic")
    assert result.verdict == "error" and "limit of 7" in result.summary


def test_symbolic_with_unbound_parameters_is_the_all_values_proof():
    from qiskit.circuit import Parameter

    t = Parameter("t")
    a = QuantumCircuit(2)
    a.rz(t, 0)
    a.cx(0, 1)
    b = QuantumCircuit(2)
    b.rz(t / 2, 0); b.rz(t / 2, 0); b.cx(0, 1)  # noqa: E702
    forced = qassert.equiv(a, b, engine="symbolic")
    assert forced.verdict == "pass" and forced.confidence == "proven"
    assert forced.details["engine"]["name"] == "symbolic"
    assert forced.details["engine"]["operation"] == EQUIVALENCE_PROOF
    assert forced.details["symbolic"]["decided_by"] == "proof"
    auto = qassert.equiv(a, b)  # unchanged: the record names the engine that evaluated the grid
    assert auto.verdict == "pass" and auto.details["engine"]["name"] == "exact"
    assert auto.summary == forced.summary
    c = QuantumCircuit(2)
    c.rz(t, 0)
    c.cx(1, 0)
    result = qassert.equiv(a, c, engine="symbolic")
    assert result.verdict == "fail" and [f.code for f in result.findings][0] == "QA209"


# --------------------------------------------------------------------------- differential tests


ATOLS = [1e-8, 1e-8, 1e-6, 0.1, 0.5]


def variant(rng, a, make, small):
    """A circuit to compare ``a`` with, and how it was made."""
    n = a.num_qubits
    b = a.copy()
    choice = rng.random()
    q = rng.randrange(n)
    if choice < 0.25:
        return b, "same"
    if choice < 0.45:
        small["identity"](b, q)
        return b, "identity"
    if choice < 0.6:
        b.global_phase += rng.choice([math.pi / 2, math.pi, 0.7])
        return b, "global phase"
    if choice < 0.85:
        small["gate"](b, q)
        return b, "one more gate"
    return make(rng, n, rng.randint(1, 3 * n)), "another circuit"


def agree(reference, proof, label):
    """A proof engine's verdict is the reference's, or it did not decide. Returns whether it decided."""
    assert reference.verdict in ("pass", "fail"), (label, reference.summary)
    assert proof.verdict in (reference.verdict, "inconclusive"), (label, proof.verdict, reference.summary, proof.summary)
    if proof.verdict == "inconclusive":
        assert proof.confidence == "none"
        return False
    assert proof.confidence == "proven"
    return True


def equivalence_cases(seed, count, make, small, widths):
    rng = random.Random(seed)
    for index in range(count):
        n = rng.choice(widths)
        a = make(rng, n, rng.randint(1, 5 * n))
        b, how = variant(rng, a, make, small)
        mode = rng.choice([{}, {}, {"up_to_global_phase": False}, {"compare": "measured"}])
        yield index, a, b, {"atol": rng.choice(ATOLS), **mode}, how


CLIFFORD_SMALL = {
    "identity": lambda b, q: (b.h(q), b.s(q), b.s(q), b.h(q), b.x(q)),
    "gate": lambda b, q: getattr(b, random.Random(q + b.size()).choice(["z", "x", "s", "h"]))(q),
}
DIAGONAL_SMALL = {
    "identity": lambda b, q: (b.rz(0.3, q), b.rz(-0.3, q)),
    "gate": lambda b, q: b.rz(random.Random(q + b.size()).choice([0.25, 1e-3, 2.0, math.pi / 4]), q),
}
GENERIC_SMALL = {
    "identity": lambda b, q: (b.rx(0.3, q), b.rx(-0.3, q)),
    "gate": lambda b, q: b.ry(random.Random(q + b.size()).choice([0.25, 1e-3, 2.0]), q),
}


def test_differential_tableau_equivalence():
    decided = 0
    cases = list(equivalence_cases(101, 150, clifford_circuit, CLIFFORD_SMALL, [1, 2, 3, 4, 5]))
    for index, a, b, kw, how in cases:
        reference = qassert.equiv(a, b, engine="statevector", **kw)
        proof = qassert.equiv(a, b, engine="tableau", certificate=True, **kw)
        if agree(reference, proof, (index, how, kw)):
            decided += 1
            certified(proof, "stabilizer-tableau")
    assert decided >= 0.6 * len(cases)  # not decided: a pass with the phase counting, a measured fail


def test_differential_phasepoly_equivalence():
    decided = 0
    cases = list(equivalence_cases(102, 150, diagonal_circuit, DIAGONAL_SMALL, [1, 2, 3, 4, 5]))
    for index, a, b, kw, how in cases:
        reference = qassert.equiv(a, b, engine="statevector", **kw)
        proof = qassert.equiv(a, b, engine="phasepoly", certificate=True, **kw)
        if agree(reference, proof, (index, how, kw)):
            decided += 1
            certified(proof, "phase-polynomial")
    assert decided >= 0.8 * len(cases)


def test_differential_phasepoly_against_exact_arithmetic():
    decided = 0
    rng = random.Random(103)
    for index in range(80):
        n = rng.choice([2, 3, 4])
        a = diagonal_circuit(rng, n, rng.randint(1, 5 * n), dyadic=True)
        b, how = variant(rng, a, lambda r, m, g: diagonal_circuit(r, m, g, dyadic=True),
                         {"identity": lambda c, q: (c.t(q), c.tdg(q)), "gate": lambda c, q: c.t(q)})
        kw = {"up_to_global_phase": rng.random() < 0.6}
        reference = qassert.equiv(a, b, engine="exact", **kw)
        if reference.verdict == "error":  # an angle the exact engine does not read (a global phase of 0.7)
            continue
        assert reference.confidence == "proven"
        if agree(reference, qassert.equiv(a, b, engine="phasepoly", **kw), (index, how, kw)):
            decided += 1
    assert decided >= 60


def test_differential_interval_equivalence():
    decided = 0
    cases = [case for case in equivalence_cases(104, 120, generic_circuit, GENERIC_SMALL, [1, 2, 3, 4])
             if "compare" not in case[3]]
    for index, a, b, kw, how in cases:
        reference = qassert.equiv(a, b, engine="statevector", **kw)
        proof = qassert.equiv(a, b, engine="interval", certificate=True, **kw)
        if agree(reference, proof, (index, how, kw)):
            decided += 1
            certified(proof, "interval")
    assert decided >= 0.8 * len(cases)  # not decided: a pass at a large atol that the Frobenius bound misses


def test_differential_interval_against_exact_arithmetic():
    rng = random.Random(105)
    decided = 0
    for index in range(40):
        n = rng.choice([2, 3])
        a = generic_circuit(rng, n, rng.randint(1, 4 * n), dyadic=True)
        b, how = variant(rng, a, lambda r, m, g: generic_circuit(r, m, g, dyadic=True),
                         {"identity": lambda c, q: (c.t(q), c.tdg(q)), "gate": lambda c, q: c.t(q)})
        reference = qassert.equiv(a, b, engine="exact")
        if reference.verdict == "error":  # a ring too large for the exact engine at this width
            continue
        assert reference.confidence == "proven"
        if agree(reference, qassert.equiv(a, b, engine="interval"), (index, how)):
            decided += 1
        reference = qassert.assert_state(a, b, engine="exact")
        assert agree(reference, qassert.assert_state(a, b, engine="interval"), (index, how, "state"))
    assert decided >= 30


def state_targets(rng, a, make):
    """Targets for ``assert_state(a, ...)``: ``(target, qubits)``."""
    n = a.num_qubits
    k = rng.randint(1, n)
    qubits = None if rng.random() < 0.4 else rng.sample(range(n), k)
    width = n if qubits is None else k
    kind = rng.random()
    if kind < 0.35:
        if qubits is None and rng.random() < 0.6:
            target = a.copy()
            if rng.random() < 0.5:
                target.z(rng.randrange(n))
            return target, qubits
        return make(rng, width, rng.randint(0, 2 * width)), qubits
    if kind < 0.55:
        names = ["zero", "plus", "ghz", "one", "minus"]
        if width == 2:
            names += ["bell", "phi-", "psi+", "psi-", "w"]
        return rng.choice(names), qubits
    # exact probabilities: the true marginal rounded to 1/64, or a wrong distribution
    probabilities = Statevector(a).probabilities(qubits)
    if rng.random() < 0.3:
        probabilities = probabilities[::-1]
    weights = [round(float(p) * 64) for p in probabilities]
    weights[weights.index(max(weights))] += 64 - sum(weights)
    return {format(i, f"0{width}b"): w / 64 for i, w in enumerate(weights) if w > 0}, qubits


def test_differential_tableau_states():
    rng = random.Random(106)
    decided = total = 0
    for index in range(160):
        n = rng.choice([1, 2, 3, 4, 5])
        a = clifford_circuit(rng, n, rng.randint(0, 4 * n))
        target, qubits = state_targets(rng, a, clifford_circuit)
        kw = {"atol": rng.choice(ATOLS), "qubits": qubits}
        reference = qassert.assert_state(a, target, engine="statevector", **kw)
        if reference.verdict == "error":
            assert qassert.assert_state(a, target, engine="tableau", **kw).verdict == "error"
            continue
        total += 1
        proof = qassert.assert_state(a, target, engine="tableau", certificate=True, **kw)
        if agree(reference, proof, (index, kw, target if not isinstance(target, QuantumCircuit) else "circuit")):
            decided += 1
            certified(proof, "stabilizer-tableau")
        if isinstance(target, (str, QuantumCircuit)) and qubits is not None and len(qubits) <= 5:
            # the built-in stabilizer engine is a third opinion for stabilizer targets
            third = qassert.assert_state(a, target, engine="stabilizer", **kw)
            if third.verdict in ("pass", "fail") and proof.verdict in ("pass", "fail"):
                assert third.verdict == proof.verdict
    assert total >= 140 and decided >= 0.85 * total


def test_differential_interval_states():
    rng = random.Random(107)
    decided = total = 0
    for index in range(140):
        n = rng.choice([1, 2, 3, 4, 5])
        a = generic_circuit(rng, n, rng.randint(0, 4 * n))
        target, qubits = state_targets(rng, a, generic_circuit)
        kw = {"atol": rng.choice(ATOLS), "qubits": qubits, "up_to_global_phase": rng.random() < 0.7}
        reference = qassert.assert_state(a, target, engine="statevector", **kw)
        if reference.verdict == "error":
            assert qassert.assert_state(a, target, engine="interval", **kw).verdict == "error"
            continue
        total += 1
        proof = qassert.assert_state(a, target, engine="interval", certificate=True, **kw)
        if agree(reference, proof, (index, kw, target if not isinstance(target, QuantumCircuit) else "circuit")):
            decided += 1
            certified(proof, "interval")
    assert total >= 120 and decided >= 0.9 * total


# --------------------------------------------------------------------------- at the tolerance


def test_verdicts_next_to_the_tolerance_are_never_wrong():
    """`atol` a hair above and a hair below the true distance (numpy and Qiskit decide what is true): a proof
    engine says the true verdict or nothing."""
    import numpy as np
    from qiskit.quantum_info import Operator

    rng = random.Random(108)
    hair = 1e-7
    decided = {"pass": 0, "fail": 0}

    def check(result, truth, label):
        assert result.verdict in (truth, "inconclusive"), (label, result.verdict, truth, result.summary)
        if result.verdict == truth:
            assert result.confidence == "proven"
            decided[truth] += 1

    for index in range(30):
        n = rng.choice([1, 2, 3])
        theta = rng.choice([0.2, 1e-3, 1.0, 2.5])
        q = rng.randrange(n)
        # ---- equivalence: b = rz(theta) a. V = U_a^dagger U_b has eigenphases -+theta/2
        for engine, make in (("interval", generic_circuit), ("phasepoly", diagonal_circuit)):
            a = make(rng, n, 3 * n)
            b = a.copy()
            b.rz(theta, q)
            v = Operator(a).data.conj().T @ Operator(b).data
            phases = np.angle(np.linalg.eigvals(v))
            strict = float(np.max(np.abs(np.exp(1j * phases) - 1)))
            spread = float(np.max(phases) - np.min(phases))
            assert spread < math.pi
            free = 2 * math.sin(spread / 4)
            for distance, kw in ((free, {}), (strict, {"up_to_global_phase": False})):
                above = qassert.equiv(a, b, engine=engine, atol=distance * (1 + hair), **kw)
                below = qassert.equiv(a, b, engine=engine, atol=distance * (1 - hair), **kw)
                check(above, "pass", (index, engine, kw, "above"))
                check(below, "fail", (index, engine, kw, "below"))
        # ---- states: D = sqrt(1 - |<t|a>|^2), and ||a - t|| with the phase
        a = generic_circuit(rng, n, 3 * n)
        t = a.copy()
        t.ry(theta, q)
        if rng.random() < 0.5:
            t.global_phase += 0.3
        va, vt = Statevector(a).data, Statevector(t).data
        free = math.sqrt(max(0.0, 1 - abs(np.vdot(vt, va)) ** 2))
        strict = float(np.linalg.norm(va - vt))
        for distance, kw in ((free, {}), (strict, {"up_to_global_phase": False})):
            check(qassert.assert_state(a, t, engine="interval", atol=distance * (1 + hair), **kw), "pass", (index, kw))
            check(qassert.assert_state(a, t, engine="interval", atol=distance * (1 - hair), **kw), "fail", (index, kw))
        # ---- Clifford states: fidelities are 0 or 2^-j
        c = clifford_circuit(rng, n, 3 * n)
        d = clifford_circuit(rng, n, 3 * n)
        fidelity = abs(np.vdot(Statevector(d).data, Statevector(c).data)) ** 2
        distance = math.sqrt(max(0.0, 1 - fidelity))
        if distance > 1e-6:
            check(qassert.assert_state(c, d, engine="tableau", atol=distance * (1 + hair)), "pass", (index, "tableau"))
            check(qassert.assert_state(c, d, engine="tableau", atol=distance * (1 - hair)), "fail", (index, "tableau"))
    # states are decided on both sides; an equivalence pass next to the tolerance is beyond the Frobenius
    # bound (interval) and not an exact identity (phasepoly), so only its fails are decided
    assert decided["fail"] >= 150 and decided["pass"] >= 60


# --------------------------------------------------------------------------- wide circuits


@pytest.mark.parametrize("n", [100, 300, 1000])
def test_wide_clifford_equivalence_against_qiskit(n):
    rng = random.Random(200 + n)
    reps = 6 if n <= 300 else 2
    for rep in range(reps):
        a = clifford_circuit(rng, n, 3 * n, wide=True)
        q = rng.randrange(n)
        same = a.copy()
        same.h(q); same.s(q); same.s(q); same.h(q); same.x(q)  # noqa: E702
        other = a.copy()
        getattr(other, rng.choice(["z", "x", "s", "h"]))(q)
        reference = Clifford(a)
        for b in (same, other, clifford_circuit(rng, n, 3 * n, wide=True)):
            truth = "pass" if Clifford(b) == reference else "fail"
            result = qassert.equiv(a, b, certificate=rep == 0)
            assert result.verdict == truth and result.confidence == "proven"
            assert result.details["engine"]["name"] == "tableau"
            assert result.details["engine"]["selection"]["mode"] == "auto"
            if rep == 0:
                certified(result, "stabilizer-tableau")
        # measured: a diagonal Clifford in front of the measurements is not seen
        diagonal = a.copy()
        diagonal.s(q)
        diagonal.cz(q, (q + 1) % n)
        result = qassert.equiv(a, diagonal, compare="measured")
        assert result.verdict == "pass" and result.confidence == "proven"


def test_clifford_equivalence_at_the_width_limit():
    n = 16384
    rng = random.Random(216384)
    a = clifford_circuit(rng, n, 3000, wide=True)
    for q in range(0, n, 97):  # touch qubits all over the register
        a.h(q)
        a.cx(q, (q * 7 + 1) % n)
    b = a.copy()
    b.sx(5); b.sx(5); b.x(5)  # noqa: E702
    result = qassert.equiv(a, b, certificate=True)
    assert result.verdict == "pass" and result.details["engine"]["name"] == "tableau"
    certificate = certified(result, "stabilizer-tableau")
    assert certificate["circuits"]["a"]["num_qubits"] == n and "wide" in certificate["requires"]
    c = a.copy()
    c.z(n - 1)
    result = qassert.equiv(a, c)
    assert result.verdict == "fail" and result.confidence == "proven"
    result = qassert.equiv(QuantumCircuit(n + 1), QuantumCircuit(n + 1), engine="tableau")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]


@pytest.mark.parametrize("n", [60, 250])
def test_wide_clifford_states_against_qiskit(n):
    rng = random.Random(300 + n)
    for rep in range(4):
        a = clifford_circuit(rng, n, 3 * n, wide=True)
        state = StabilizerState(a)
        # a target circuit on all qubits
        b = a.copy()
        if rep % 2:
            b.z(rng.randrange(n))
        truth = "pass" if state.equiv(StabilizerState(b)) else "fail"
        result = qassert.assert_state(a, b, engine="tableau", certificate=rep == 0)
        assert result.verdict == truth and result.confidence == "proven"
        if rep == 0:
            certified(result)
        assert qassert.assert_state(a, b, engine="stabilizer").verdict == truth
        # marginal probabilities of a few qubits
        qubits = rng.sample(range(n), 3)
        exact = state.probabilities_dict(qubits)
        result = qassert.assert_state(a, exact, qubits=qubits, engine="tableau", certificate=rep == 0)
        assert result.verdict == "pass"
        if rep == 0:
            certified(result)
        wrong = {"000": 0.5, "111": 0.5} if exact != {"000": 0.5, "111": 0.5} else {"000": 1.0}
        truth = 0.5 * (sum(abs(exact.get(k, 0) - wrong.get(k, 0)) for k in set(exact) | set(wrong)))
        result = qassert.assert_state(a, wrong, qubits=qubits, engine="tableau")
        assert result.verdict == ("pass" if truth <= 1e-6 else "fail")


@pytest.mark.parametrize("n", [65, 300, 2000])
def test_wide_phase_polynomials_against_a_structural_ground_truth(n):
    """The second circuit is the first with its diagonal gates moved, split or merged: equal by construction."""
    rng = random.Random(400 + n)
    for rep in range(3):
        a = QuantumCircuit(n)
        b = QuantumCircuit(n)
        pending = []  # diagonal gates of `b` that are held back and applied later (they commute with diagonals)
        phase = 0.0
        for _ in range(3 * n):
            kind = rng.choice(["cx", "rz", "p", "cp", "x", "t", "swap"])
            x, y = rng.sample(range(n), 2)
            angle = rng.choice(ANGLES)
            if kind in ("cx", "x", "swap"):
                for gate in pending:  # flush before the linear part changes
                    gate(b)
                pending = []
                for qc in (a, b):
                    getattr(qc, kind)(*((x, y) if kind != "x" else (x,)))
            elif kind == "rz":
                a.rz(angle, x)
                # rz(t) = e^(-it/2) p(t), or two halves
                if rng.random() < 0.5:
                    pending.append(lambda qc, t=angle, q=x: qc.p(t, q))
                    phase -= angle / 2
                else:
                    pending.append(lambda qc, t=angle, q=x: (qc.rz(t / 2, q), qc.rz(t / 2, q)))
            elif kind == "p":
                a.p(angle, x)
                pending.insert(0, lambda qc, t=angle, q=x: qc.p(t, q))
            elif kind == "cp":
                a.cp(angle, x, y)
                pending.insert(0, lambda qc, t=angle, c=x, q=y: qc.cp(t, q, c))  # cp is symmetric
            else:
                a.t(x)
                pending.append(lambda qc, q=x: (qc.s(q), qc.tdg(q)))
        for gate in pending:
            gate(b)
        result = qassert.equiv(a, b, certificate=rep == 0)
        assert result.verdict == "pass" and result.confidence == "proven"
        assert result.details["engine"]["name"] == "phasepoly"
        if rep == 0:
            certified(result, "phase-polynomial")
        # the global phase is known by construction
        strict = qassert.equiv(a, b, up_to_global_phase=False)
        expected = "pass" if abs(complex(math.cos(phase), math.sin(phase)) - 1) <= 1e-8 else "fail"
        assert strict.verdict == expected and strict.confidence == "proven"
        b.global_phase += phase  # every p(t) that stands for an rz(t) put e^(it/2) in front of b
        assert qassert.equiv(a, b, up_to_global_phase=False).verdict == "pass"
        # one more diagonal gate anywhere is a difference, whatever the angle (above atol)
        c = b.copy()
        q = rng.randrange(n)
        if rep % 2:
            c.rz(rng.choice([1e-3, 0.25, 2.0]), q)
        else:
            c.cp(rng.choice([1e-3, 0.25]), q, (q + 1) % n)
        result = qassert.equiv(a, c, certificate=rep == 0)
        assert result.verdict == "fail" and result.confidence == "proven"
        if rep == 0:
            certified(result, "phase-polynomial")
        # and another linear part
        c = b.copy()
        c.cx(q, (q + 1) % n)
        assert qassert.equiv(a, c).verdict == "fail"


# --------------------------------------------------------------------------- inconclusive before, decided now


def test_wide_clifford_equivalence_was_inconclusive(monkeypatch):
    rng = random.Random(501)
    a = clifford_circuit(rng, 200, 600, wide=True)  # (QCEC does not finish such a pair in 30 s, let alone 1)
    b = a.copy()
    b.h(7); b.s(7); b.s(7); b.h(7); b.x(7)  # noqa: E702
    c = a.copy()
    c.z(30)
    without_proof_engines(monkeypatch)
    before = [qassert.equiv(a, b, timeout=1.0), qassert.equiv(a, c, timeout=1.0)]
    with_all_engines(monkeypatch)
    after = [qassert.equiv(a, b, timeout=1.0), qassert.equiv(a, c, timeout=1.0)]
    assert [r.verdict for r in after] == ["pass", "fail"] and all(r.confidence == "proven" for r in after)
    # QCEC decides such pairs only when it happens to finish; whatever it said, it did not say the opposite
    for old, new in zip(before, after):
        assert old.verdict in (new.verdict, "inconclusive") and old.confidence != "proven"
        assert old.details["engine"]["name"] == "qcec"
    assert "inconclusive" in [r.verdict for r in before]


def test_wide_cnot_rz_equivalence_was_inconclusive(monkeypatch):
    rng = random.Random(502)
    a = diagonal_circuit(rng, 80, 240)
    b = a.copy()
    b.rz(0.3, 9); b.rz(-0.3, 9)  # noqa: E702
    b.global_phase += 0.7
    c = a.copy()
    c.rz(1e-3, 40)
    without_proof_engines(monkeypatch)
    before = [qassert.equiv(a, b, timeout=1.0), qassert.equiv(a, c, timeout=1.0),
              qassert.equiv(a, b, up_to_global_phase=False, timeout=1.0)]
    with_all_engines(monkeypatch)
    after = [qassert.equiv(a, b, timeout=1.0), qassert.equiv(a, c, timeout=1.0),
             qassert.equiv(a, b, up_to_global_phase=False, timeout=1.0)]
    assert [r.verdict for r in after] == ["pass", "fail", "fail"]
    assert all(r.confidence == "proven" and r.details["engine"]["name"] == "phasepoly" for r in after)
    for old, new in zip(before, after):
        assert old.verdict in (new.verdict, "inconclusive")
    # above 24 qubits the global phase was never decided
    assert before[2].verdict == "inconclusive"


def test_a_gate_named_like_a_standard_gate_was_inconclusive(monkeypatch):
    """A user-defined gate called 'h' (an X inside): the engines that go by the name decline the circuit."""
    n = 14
    fake = QuantumCircuit(1, name="h")
    fake.x(0)
    a = QuantumCircuit(n)
    a.append(fake.to_gate(), [3])
    for i in range(n - 1):
        a.cx(i, i + 1)
    b = QuantumCircuit(n)
    b.x(3)
    for i in range(n - 1):
        b.cx(i, i + 1)
    c = QuantumCircuit(n)
    c.h(3)
    for i in range(n - 1):
        c.cx(i, i + 1)
    without_proof_engines(monkeypatch)
    before = qassert.equiv(a, b)
    assert before.verdict == "inconclusive" and before.details["engine"]["name"] is None
    with_all_engines(monkeypatch)
    after = qassert.equiv(a, b, certificate=True)
    assert after.verdict == "pass" and after.details["engine"]["name"] == "tableau"
    certified(after)
    assert qassert.equiv(a, c).verdict == "fail"  # it is not the standard gate of that name


def test_wide_marginal_probabilities_were_inconclusive(monkeypatch):
    n, k = 60, 30
    rng = random.Random(503)
    qubits = rng.sample(range(n), k)
    rest = [q for q in range(n) if q not in qubits]
    qc = QuantumCircuit(n)
    for q in rest:
        qc.h(q)
    for x, y in zip(rest, rest[1:]):
        qc.cx(x, y)
    for q in qubits:
        qc.x(q); qc.s(q); qc.sdg(q); qc.x(q)  # noqa: E702
    entangled = clifford_circuit(rng, n, 3 * n, wide=True)
    target = {"0" * k: 1.0}
    without_proof_engines(monkeypatch)
    before = [qassert.assert_state(qc, target, qubits=qubits), qassert.assert_state(entangled, target, qubits=qubits)]
    assert [r.verdict for r in before] == ["inconclusive", "inconclusive"]
    assert all(r.details["engine"]["name"] == "stabilizer" for r in before)
    with_all_engines(monkeypatch)
    after = [qassert.assert_state(qc, target, qubits=qubits, certificate=True),
             qassert.assert_state(entangled, target, qubits=qubits, certificate=True)]
    assert [r.verdict for r in after] == ["pass", "fail"]
    for result in after:
        assert result.details["engine"]["name"] == "tableau"
        assert result.details["engine"]["selection"]["mode"] == "auto"
        certified(result, "stabilizer-tableau")
    marginal = StabilizerState(entangled).probabilities_dict(qubits[:3])
    assert marginal != {"000": 1.0}  # (the ground truth of the fail)


def test_a_reduced_state_on_many_qubits_was_inconclusive(monkeypatch):
    """12 of 14 qubits: too many for the dense comparison of reduced density matrices; `auto` then asks for a
    proof, and the fixed-point simulation is cheap enough at this size."""
    rng = random.Random(504)
    qc = generic_circuit(rng, 14, 30)
    qubits = list(range(12))
    without_proof_engines(monkeypatch)
    before = qassert.assert_state(qc, QuantumCircuit(12), qubits=qubits)
    assert before.verdict == "inconclusive" and before.details["engine"]["name"] == "statevector"
    with_all_engines(monkeypatch)
    after = qassert.assert_state(qc, QuantumCircuit(12), qubits=qubits, certificate=True)
    assert after.verdict == "fail" and after.details["engine"]["name"] == "interval"
    assert after.details["engine"]["selection"]["mode"] == "auto"
    certified(after, "interval")
    full = Statevector(qc).probabilities(qubits)
    assert full[0] < 0.5  # the ground truth: the 12 qubits are far from |0...0>


def test_what_stays_inconclusive_is_reported_as_before(monkeypatch):
    """A proof engine that does not decide changes nothing but the record of the attempt."""
    qc = ghz(30)
    qc.t(3)  # not Clifford, too wide for a dense simulation or a fixed-point one
    without_proof_engines(monkeypatch)
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", ",".join(PROOF_ENGINES + ("mps", "zx")))
    registry.refresh()
    before = qassert.assert_state(qc, "ghz")
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "mps")
    registry.refresh()
    after = qassert.assert_state(qc, "ghz")
    assert before.verdict == after.verdict == "inconclusive"
    assert (before.summary, [f.to_dict() for f in before.findings]) == (after.summary, [f.to_dict() for f in after.findings])
    assert after.details["engine"]["name"] is None
    # a Clifford circuit whose phase counts: the tableau cannot say, and the stabilizer path's answer stands
    wide = ghz(40)
    after = qassert.assert_state(wide, ghz(40), up_to_global_phase=False)
    assert after.verdict == "inconclusive" and after.details["engine"]["name"] == "stabilizer"
    assert after.summary == "Stabilizer simulation does not track the global phase."
    assert after.details["engine"]["selection"]["undecided"] == [
        {"name": "tableau", "operation": STATE_PROOF,
         "reason": "stabilizer-tableau: a tableau does not hold the global phase"}]


# --------------------------------------------------------------------------- selection


def stripped(result):
    data = result.to_dict()
    json.dumps(data)
    return data


def test_auto_is_unchanged_where_another_engine_decides(monkeypatch):
    """Dense widths and Clifford states: the result is the same object, byte for byte, with or without the
    proof engines."""
    rng = random.Random(601)
    calls = []
    for _ in range(12):
        n = rng.choice([2, 3, 5, 8])
        a = generic_circuit(rng, n, 3 * n)
        b = a.copy()
        if rng.random() < 0.5:
            b.rz(0.2, 0)
        calls.append((qassert.equiv, (a, b), {}))
        calls.append((qassert.equiv, (a, b), {"up_to_global_phase": False}))
        calls.append((qassert.assert_state, (a, b), {}))
        calls.append((qassert.assert_state, (a, "ghz"), {}))
        c = clifford_circuit(rng, n, 3 * n)
        calls.append((qassert.equiv, (c, c.copy()), {"compare": "measured"}))
    wide = clifford_circuit(rng, 40, 120, wide=True)
    calls.append((qassert.assert_state, (wide, wide.copy()), {}))
    calls.append((qassert.assert_state, (wide, "ghz"), {}))
    calls.append((qassert.assert_state, (wide, {"000": 1.0}), {"qubits": [0, 1, 2]}))
    calls.append((qassert.assert_state, (ghz(30), "ghz"), {}))
    calls.append((qassert.trace, (ghz(4),), {}))
    without_proof_engines(monkeypatch)
    before = [stripped(fn(*args, **kw)) for fn, args, kw in calls]
    with_all_engines(monkeypatch)
    after = [stripped(fn(*args, **kw)) for fn, args, kw in calls]
    assert all(b["verdict"] in ("pass", "fail") for b in before)
    assert before == after


def test_equivalence_above_the_dense_widths_is_never_weaker(monkeypatch):
    """11 to 14 qubits, where QCEC (with the probe inputs) decided before: the same verdict, a confidence at
    least as strong, the same kind of diagnosis."""
    from qassert.engines import guarantee_rank

    rng = random.Random(602)
    calls = []
    for make, small in ((lambda r, n, g: clifford_circuit(r, n, g, wide=True), CLIFFORD_SMALL),
                        (diagonal_circuit, DIAGONAL_SMALL), (generic_circuit, GENERIC_SMALL)):
        for _ in range(5):
            n = rng.choice([11, 12, 14])
            a = make(rng, n, 2 * n)
            for q in range(n - 1):  # touch every qubit, so that none is left out as idle
                a.cx(q, q + 1)
            b, how = variant(rng, a, make, small)
            calls.append(((a, b), {"up_to_global_phase": rng.random() < 0.7}))
    without_proof_engines(monkeypatch)
    before = [qassert.equiv(*args, **kw) for args, kw in calls]
    with_all_engines(monkeypatch)
    after = [qassert.equiv(*args, **kw) for args, kw in calls]
    proven = 0
    for old, new in zip(before, after):
        if old.verdict in ("pass", "fail"):
            assert new.verdict == old.verdict, (old.summary, new.summary)
            assert guarantee_rank(new.confidence) <= guarantee_rank(old.confidence)
            assert [f.code for f in new.findings if f.severity != "info"] == \
                [f.code for f in old.findings if f.severity != "info"]
            if old.verdict == "fail" and "counterexample" in (old.findings[0].data or {}):
                assert "counterexample" in new.findings[0].data
            assert new.details.get("global_phase_radians") == pytest.approx(old.details.get("global_phase_radians"))
        else:
            assert new.verdict in ("pass", "fail", "inconclusive")
        proven += new.confidence == "proven"
    assert sum(r.verdict in ("pass", "fail") for r in before) >= 9
    assert proven >= 6  # the Clifford and the CNOT+phase pairs, but for a Clifford pass with the phase counting


def test_auto_prefers_a_cheap_proof_to_the_equivalence_checker_and_falls_back(monkeypatch):
    a = ghz(14)
    b = ghz(14)
    result = qassert.equiv(a, b)
    info = result.details["engine"]
    assert info["name"] == "tableau" and info["guarantee"] == "proven" and info["selection"]["mode"] == "auto"
    assert "tableau" in info["selection"]["reason"]
    # the phase counts: the tableau does not decide, and QCEC (with the probe inputs) answers as before
    result = qassert.equiv(a, b, up_to_global_phase=False)
    info = result.details["engine"]
    assert result.verdict == "pass" and result.confidence == "formal" and info["name"] == "qcec"
    assert [entry["name"] for entry in info["selection"]["undecided"]] == ["tableau"]
    without_proof_engines(monkeypatch)
    old = qassert.equiv(a, b, up_to_global_phase=False)
    assert (old.verdict, old.confidence, old.summary) == (result.verdict, result.confidence, result.summary)
    with_all_engines(monkeypatch)
    # not Clifford, not diagonal, more than 8 qubits: no proof engine applies, QCEC as before
    t = ghz(12)
    t.t(0)
    t.h(1)
    result = qassert.equiv(t, t.copy())
    assert result.details["engine"]["name"] == "qcec" and result.confidence == "formal"
    assert "undecided" not in result.details["engine"]["selection"]
    # method= still restricts the strategies
    assert qassert.equiv(a, b, method="qcec").details["engine"]["name"] == "qcec"
    assert qassert.equiv(ghz(4), ghz(4), method="operator").details["engine"]["name"] == "statevector"


def test_auto_leaves_expensive_proofs_alone(monkeypatch):
    from qassert.engines import proof

    a = ghz(14)
    monkeypatch.setattr(proof, "AUTO_MAX_COST", 10.0)
    monkeypatch.setitem(engines.get("tableau").capabilities, EQUIVALENCE_PROOF,
                        Capability(EQUIVALENCE_PROOF, "proven", "clifford-form", 16384, auto_max_cost=10.0))
    result = qassert.equiv(a, a.copy())
    info = result.details["engine"]
    assert info["name"] == "qcec"
    rejected = {r["name"]: r["reason"] for r in info["selection"]["rejected"]}
    assert "above what 'auto' and 'cross-check' spend" in rejected["tableau"]
    assert qassert.equiv(a, a.copy(), engine="tableau").verdict == "pass"  # a forced engine is not held back


class WrongProof(Engine):
    """A proof engine that "proves" whatever it is told to."""

    version = "1.0"
    implementation = "wrong-proof"

    def __init__(self, verdict, name="wrongproof"):
        self.name = name
        self.verdict = verdict
        self.capabilities = {
            STATE_PROOF: Capability(STATE_PROOF, "proven"),
            EQUIVALENCE_PROOF: Capability(EQUIVALENCE_PROOF, "proven"),
        }

    def estimate(self, circuit, operation, *, num_qubits=None):
        return 1.0 if isinstance(circuit, (StateClaim, EquivalenceClaim)) else None

    def _outcome(self):
        if self.verdict is None:
            return ProofOutcome(None, "none", reason="it never decides")
        if self.verdict == "crash":
            raise RuntimeError("proof exploded")
        if self.verdict == "nonsense":
            return "pass"
        return ProofOutcome(self.verdict, "none", "float")

    def prove_state(self, claim, *, atol):
        return self._outcome()

    def prove_equivalence(self, claim, *, atol):
        return self._outcome()


class SlowProof(WrongProof):
    """One whose estimate is far above what ``run_check`` runs inline."""

    def estimate(self, circuit, operation, *, num_qubits=None):
        return 2.0**40 if isinstance(circuit, (StateClaim, EquivalenceClaim)) else None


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


def test_cross_check_pairs_a_proof_engine_where_there_was_a_single_engine(monkeypatch):
    wide = ghz(40)
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", ",".join(PROOF_ENGINES + ("aer", "mps", "exact", "zx")))
    registry.refresh()
    before = qassert.assert_state(wide, "ghz", engine="cross-check")
    assert before.verdict == "inconclusive"
    assert before.details["engine"]["cross_check"]["status"] == "single_engine"
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer,mps,exact")
    registry.refresh()
    result = qassert.assert_state(wide, "ghz", engine="cross-check")
    block = result.details["engine"]["cross_check"]
    assert result.verdict == "pass" and block["status"] == "run" and block["agree"] is True
    assert [m["name"] for m in block["engines"]] == ["stabilizer", "tableau"]
    assert [m["guarantee"] for m in block["engines"]] == ["exact", "proven"]
    assert result.details["engine"]["name"] == "stabilizer" and result.confidence == "exact"
    bad = ghz(40)
    bad.z(3)
    result = qassert.assert_state(bad, "ghz", engine="cross-check")
    assert result.verdict == "fail" and result.details["engine"]["cross_check"]["agree"] is True
    # equivalence above the dense widths: tableau with QCEC
    result = qassert.equiv(ghz(14), ghz(14), engine="cross-check")
    block = result.details["engine"]["cross_check"]
    assert result.verdict == "pass" and {m["name"] for m in block["engines"]} == {"tableau", "qcec"}
    assert result.details["engine"]["name"] == "tableau" and result.confidence == "proven"


def test_cross_check_pairs_are_unchanged_where_two_engines_computed(monkeypatch):
    """A proof engine is a partner only where there was none: the pairs of the dense widths stay."""
    a = ghz(4)
    result = qassert.assert_state(a, "ghz", engine="cross-check")
    assert [m["name"] for m in result.details["engine"]["cross_check"]["engines"]][0] == "statevector"
    assert not {m["name"] for m in result.details["engine"]["cross_check"]["engines"]} & set(PROOF_ENGINES)
    result = qassert.equiv(a, a.copy(), engine="cross-check")
    assert not {m["name"] for m in result.details["engine"]["cross_check"]["engines"]} & set(PROOF_ENGINES)
    without_proof_engines(monkeypatch)
    old = qassert.equiv(a, a.copy(), engine="cross-check")
    assert old.details["engine"]["cross_check"]["engines"] == result.details["engine"]["cross_check"]["engines"]


def test_cross_check_disagreement_with_a_proof_engine_is_qa907(register, monkeypatch):
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", ",".join(PROOF_ENGINES + ("aer", "mps", "exact", "zx")))
    registry.refresh()
    register(WrongProof("fail"))
    wide = ghz(40)
    result = qassert.assert_state(wide, "ghz", engine="cross-check")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA907"]
    assert result.details["engine"]["cross_check"]["status"] == "disagreement"
    verdicts = {r["details"]["engine"]["name"]: r["verdict"] for r in result.findings[0].data["results"]}
    assert verdicts == {"stabilizer": "pass", "wrongproof": "fail"}


def test_cross_check_replaces_a_proof_engine_that_does_not_decide(register, monkeypatch):
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", ",".join(PROOF_ENGINES + ("aer", "mps", "exact", "zx")))
    registry.refresh()
    register(WrongProof(None))
    wide = ghz(40)
    result = qassert.assert_state(wide, "ghz", engine="cross-check")
    block = result.details["engine"]["cross_check"]
    # as without it: a single engine
    assert result.verdict == "inconclusive" and block["status"] == "single_engine"
    assert [entry["name"] for entry in block["undecided"]] == ["wrongproof"]
    assert "its own result was 'pass'" in result.summary.lower()
    # with the real tableau as well, the pair is stabilizer + tableau whatever the undecided one says
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer,mps,exact,phasepoly,interval,symbolic")
    registry.refresh()
    result = qassert.assert_state(wide, "ghz", engine="cross-check")
    assert result.verdict == "pass"
    assert {m["name"] for m in result.details["engine"]["cross_check"]["engines"]} == {"stabilizer", "tableau"}


def test_a_faulty_third_party_proof_engine_is_an_error_not_a_verdict(register):
    register(WrongProof("crash", name="crashproof"))
    result = qassert.equiv(ghz(3), ghz(3), engine="crashproof")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]
    register(WrongProof("nonsense", name="nonsenseproof"))
    for check in (lambda: qassert.equiv(ghz(3), ghz(3), engine="nonsenseproof"),
                  lambda: qassert.assert_state(ghz(3), "ghz", engine="nonsenseproof")):
        result = check()
        assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]


def test_a_proven_pass_that_a_simulated_input_contradicts_is_an_error(register):
    """The probe inputs are a tripwire for an equivalence proof, as the dense kernel is for the exact engine."""
    register(WrongProof("pass"))
    a = ghz(3)
    b = ghz(3)
    b.x(1)
    result = qassert.equiv(a, b, engine="wrongproof")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]
    assert "contradicted by the exact simulation" in result.summary
    assert qassert.equiv(a, a.copy(), engine="wrongproof").verdict == "pass"


def test_a_proof_engine_without_a_certificate_says_so(register):
    register(WrongProof("pass"))
    # the emitter then looks for evidence itself, as after any check (and finds it here)
    result = qassert.equiv(ghz(3), ghz(3), engine="wrongproof", certificate=True)
    assert result.verdict == "pass" and result.confidence == "proven"
    assert result.details["certificate"]["emitted"] is True
    assert_valid(result.certificate)
    t = ghz(9)
    t.t(0)
    t.h(0)
    from qassert.certificate import Request

    result = qassert.equiv(t, t.copy(), engine="wrongproof", certificate=Request(version_1_2=False))
    assert result.verdict == "pass" and result.certificate is None
    assert result.details["certificate"]["emitted"] is False
    assert "does not provide a certificate" in result.details["certificate"]["reason"]
    # (with the rewrite proofs of version 1.2 the emitter finds evidence for this pair as well)
    result = qassert.equiv(t, t.copy(), engine="wrongproof", certificate=True)
    assert result.certificate["evidence"]["type"] == "zx-rewrite" and result.certificate["qucert_version"] == "1.2"


# --------------------------------------------------------------------------- certificates


def test_the_certificate_is_the_evidence_of_the_decision(monkeypatch):
    """One search: the certificate of a proof engine's verdict is not looked for a second time."""
    searches = []
    real = _cert11.prove_equivalence

    def counting(*args, **kwargs):
        searches.append(kwargs.get("methods"))
        return real(*args, **kwargs)

    monkeypatch.setattr(_cert11, "prove_equivalence", counting)
    monkeypatch.setattr(_cert11, "equivalence", lambda *a, **k: pytest.fail("a second search for evidence"))
    a = ghz(14)
    result = qassert.equiv(a, a.copy(), certificate=True)
    assert searches == [("stabilizer-tableau",)]
    certified(result, "stabilizer-tableau")


def test_certificates_of_engine_and_of_the_emitter_are_the_same_file(monkeypatch):
    a = QuantumCircuit(3)
    a.h(0); a.cx(0, 1); a.s(2); a.cx(1, 2)  # noqa: E702
    b = a.copy()
    b.z(0); b.z(0)  # noqa: E702
    by_engine = qassert.equiv(a, b, engine="tableau", certificate=True)
    after_the_check = qassert.equiv(a, b, engine="statevector", certificate=True)
    assert after_the_check.confidence == "exact"
    assert by_engine.certificate == after_the_check.certificate
    assert "note" not in by_engine.details["certificate"] and "note" in after_the_check.details["certificate"]
    state = qassert.assert_state(a, a.copy(), engine="tableau", certificate=True)
    assert state.certificate == qassert.assert_state(a, a.copy(), engine="statevector", certificate=True).certificate


def test_certificate_carries_the_callers_program_text(tmp_path):
    from qassert.certificate import Request, source_info

    text_a = ('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[12];\nh q[0];\n'
              + "".join(f"cx q[{i}],q[{i + 1}];\n" for i in range(11)))
    text_b = text_a + "z q[5];\nz q[5];\n"
    a, b = QuantumCircuit.from_qasm_str(text_a), QuantumCircuit.from_qasm_str(text_b)
    path = tmp_path / "proof.json"
    request = Request(path=str(path), sources={"a": source_info(text_a, "openqasm2", "a.qasm"),
                                               "b": source_info(text_b, "openqasm2", "b.qasm")})
    result = qassert.equiv(a, b, certificate=request)
    assert result.details["engine"]["name"] == "tableau"
    certificate = certified(result)
    assert certificate["circuits"]["a"]["source"]["text"] == text_a
    assert certificate["circuits"]["b"]["source"]["text"] == text_b
    assert result.details["certificate"]["source_text"] == ["a", "b"]
    assert json.loads(path.read_text()) == certificate


def test_cli_and_mcp_reach_the_proof_engines(tmp_path, capsys):
    from qassert import cli

    rng = random.Random(701)
    a = clifford_circuit(rng, 30, 90, wide=True)
    b = a.copy()
    b.z(4)
    from qiskit import qasm2

    pa, pb, out = tmp_path / "a.qasm", tmp_path / "b.qasm", tmp_path / "c.json"
    pa.write_text(qasm2.dumps(a))
    pb.write_text(qasm2.dumps(b))
    code = cli.main(["equiv", str(pa), str(pb), "--format", "json", "--certificate", str(out)])
    data = json.loads(capsys.readouterr().out)
    assert code == 1 and data["verdict"] == "fail" and data["confidence"] == "proven", data
    assert data["details"]["engine"]["name"] == "tableau"
    assert_valid(json.loads(out.read_text()))
    code = cli.main(["equiv", str(pa), str(pa), "--format", "json", "--engine", "tableau"])
    data = json.loads(capsys.readouterr().out)
    assert code == 0 and data["details"]["engine"]["selection"]["mode"] == "forced"
    code = cli.main(["engines", "--format", "json"])
    listed = {e["name"]: e for e in json.loads(capsys.readouterr().out)["details"]["engines"]}
    assert set(PROOF_ENGINES) <= set(listed)
    code = cli.main(["engines", "--format", "text"])
    text = capsys.readouterr().out
    for name in PROOF_ENGINES:
        assert name in text
    assert "state_proof" in text and "equivalence_proof" in text


def test_a_changed_circuit_object_is_read_again():
    """The lowering is remembered between an engine's estimate and its run, never between two checks."""
    a = ghz(14)
    b = ghz(14)
    assert qassert.equiv(a, b).verdict == "pass"
    b.data[0] = b.data[0].replace(operation=__import__("qiskit").circuit.library.XGate())  # same length
    result = qassert.equiv(a, b)
    assert result.verdict == "fail" and result.details["engine"]["name"] == "tableau"


# --------------------------------------------------------------------------- review: the reading of a circuit


def _matrix_and_definition_disagree():
    """A gate class whose matrix (``to_matrix``, no ``__array__``) is Z and whose definition is X."""
    import numpy as np
    from qiskit.circuit import Gate

    class Disagreeing(Gate):
        def __init__(self):
            super().__init__("disagreeing", 1, [])

        def _define(self):
            body = QuantumCircuit(1)
            body.x(0)
            self.definition = body

        def to_matrix(self):
            return np.diag([1, -1]).astype(complex)

    return Disagreeing()


def _evolution():
    """A circuit with a ``PauliEvolutionGate`` (its matrix is the exact exponential, its definition a product
    formula: 0.83 apart in operator norm here) and the circuit of that definition."""
    from qiskit.circuit.library import PauliEvolutionGate
    from qiskit.quantum_info import SparsePauliOp

    qc = QuantumCircuit(2)
    qc.append(PauliEvolutionGate(SparsePauliOp(["XI", "ZZ", "IY"]), time=0.7), [0, 1])
    return qc, qc.decompose(reps=4)


def test_a_gate_with_a_matrix_of_its_own_is_not_read_through_its_definition():
    """``Operator`` and the dense engines take a gate's own ``to_matrix``; a proof about its definition is a
    proof about another circuit (it was a proven pass for a state the dense engine fails at fidelity 0.71)."""
    evolved, formula = _evolution()
    assert qassert.assert_state(evolved, formula).verdict == "fail"
    assert qassert.equiv(evolved, formula).verdict == "fail"
    for name in ("interval", "tableau"):
        result = qassert.assert_state(evolved, formula, engine=name)
        assert result.verdict == "error" and result.findings[0].code == "QA906", result
    for name in PROOF_ENGINES:
        result = qassert.equiv(evolved, formula, engine=name)
        assert result.verdict == "error" and result.findings[0].code == "QA906", result
        assert "floating-point matrix" in result.summary
    # the same for a user class, in both directions (its matrix is Z, its definition X)
    gate = _matrix_and_definition_disagree()
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    z = QuantumCircuit(1)
    z.z(0)
    x = QuantumCircuit(1)
    x.x(0)
    assert qassert.equiv(qc, z).verdict == "pass" and qassert.equiv(qc, x).verdict == "fail"
    for name in PROOF_ENGINES + ("exact",):
        for other in (z, x):
            assert qassert.equiv(qc, other, engine=name).verdict == "error"
    for name in ("interval", "tableau", "exact"):
        assert qassert.assert_state(qc, "zero", engine=name).verdict == "error"
    with pytest.raises(_cert11.Declined, match="floating-point matrix"):
        _cert11.lower(qc, "the circuit")
    # wide enough for `auto` to come to the proof engines: they are not used
    wide = ghz(14)
    wide.append(gate, [3])
    result = qassert.equiv(wide, ghz(14), timeout=20)
    assert result.confidence != "proven" and result.details["engine"]["name"] not in PROOF_ENGINES


def test_library_gates_that_are_their_definition_are_still_read():
    """The rule above leaves the gates alone whose matrix *is* their definition's: the standard gates, the
    gates of an OpenQASM 2 program, ``QFTGate``."""
    from qiskit import qasm2
    from qiskit.circuit.library import CCZGate, DCXGate, ECRGate, QFTGate, RXXGate, RZXGate, XXPlusYYGate

    for gate in (ECRGate(), DCXGate(), CCZGate(), RXXGate(0.3), RZXGate(1.1), XXPlusYYGate(0.4, 0.2), QFTGate(3)):
        qc = QuantumCircuit(gate.num_qubits)
        qc.append(gate, range(gate.num_qubits))
        result = qassert.equiv(qc, qc.decompose(), engine="interval")
        assert result.verdict == "pass" and result.confidence == "proven", (gate.name, result)
    program = qasm2.loads('OPENQASM 2.0; include "qelib1.inc"; gate mine a, b { h a; cx a, b; } qreg q[2]; mine q[0], q[1];')
    assert qassert.equiv(program, ghz(2), engine="tableau").verdict == "pass"


def test_barrier_and_measure_are_recognised_by_class_when_a_circuit_is_read():
    """A gate that is merely *called* ``barrier`` or ``measure`` is a gate. The checks refuse such a circuit
    before any engine sees it; an engine that is called directly reads it itself."""
    def named(name):
        body = QuantumCircuit(1)
        body.x(0)
        gate = body.to_gate()
        gate.name = name
        qc = QuantumCircuit(1)
        qc.append(gate, [0])
        return qc

    idle = QuantumCircuit(1)
    fake = named("barrier")
    assert _cert11.lower(fake, "the circuit") == (1, [{"g": "x", "q": [0]}])
    for name in ("tableau", "interval"):
        engine = registry.get(name)
        assert engine.prove_equivalence(EquivalenceClaim(fake, idle), atol=1e-8).verdict == "fail"
        assert engine.prove_state(StateClaim(fake, "zero"), atol=1e-8).verdict == "fail"
        assert engine.prove_state(StateClaim(fake, "one"), atol=1e-8).verdict == "pass"
    fake = named("measure")
    with pytest.raises(_cert11.Declined):
        _cert11.lower(fake, "the circuit")
    for name in ("tableau", "interval"):
        with pytest.raises(engines.EngineUnsupported):
            registry.get(name).prove_equivalence(EquivalenceClaim(fake, idle), atol=1e-8)
    for circuit in (named("barrier"), named("measure")):
        assert qassert.equiv(circuit, idle, engine="tableau").verdict == "error"
        assert qassert.assert_state(idle, circuit, engine="tableau").verdict == "error"
    # the real ones are what they were
    real = QuantumCircuit(1, 1)
    real.x(0)
    real.barrier()
    real.measure(0, 0)
    assert _cert11.lower(real, "the circuit") == (1, [{"g": "x", "q": [0]}])


def test_an_engine_called_directly_reads_a_changed_circuit_again():
    """Nothing is remembered about a circuit object outside a check (it was: the second call below reported
    the pass of the circuit as it had been)."""
    from qiskit.circuit.library import ZGate

    a = QuantumCircuit(1)
    a.x(0)
    b = QuantumCircuit(1)
    b.x(0)
    engine = registry.get("tableau")
    claim = EquivalenceClaim(a, b)
    assert engine.estimate(claim, EQUIVALENCE_PROOF) is not None
    assert engine.prove_equivalence(claim, atol=1e-8).verdict == "pass"
    a.data[0] = a.data[0].replace(operation=ZGate())  # same length, width and phase
    assert engine.prove_equivalence(claim, atol=1e-8).verdict == "fail"
    assert _cert11._LOWERED == []
    assert qassert.equiv(ghz(12), ghz(12)).details["engine"]["name"] == "tableau"
    assert _cert11._LOWERED == []  # and a check leaves nothing behind


def test_a_wide_parity_with_another_phase_is_told_apart_without_the_large_monomials(monkeypatch):
    """T on the parity of 200 qubits against nothing: the monomials of one variable already differ. Expanding
    the 1.3 million of three variables first made `auto` take a minute where QCEC took a second."""
    from qassert.core import _certprove

    n = 200

    def ladder(extra):
        qc = QuantumCircuit(n)
        for i in range(n - 1):
            qc.cx(i, i + 1)
        if extra:
            qc.p(math.pi / 4, n - 1)
        for i in reversed(range(n - 1)):
            qc.cx(i, i + 1)
        return qc

    sizes = []
    expand = _certprove._residue_monomials

    def spy(residue, size):
        sizes.append(size)
        return expand(residue, size)

    monkeypatch.setattr(_certprove, "_residue_monomials", spy)
    for phase in (True, False):
        result = qassert.equiv(ladder(True), ladder(False), up_to_global_phase=phase)
        assert result.verdict == "fail" and result.details["engine"]["name"] == "phasepoly"
    assert sizes and set(sizes) == {1}


def test_the_residue_test_is_the_full_expansion():
    """Expanding by size and stopping at the first odd coefficient gives what the full expansion gives."""
    from fractions import Fraction
    from itertools import combinations

    from qassert.core import _certprove

    def full(residue):
        acc = {}
        for mask, d in residue.items():
            k = d.denominator.bit_length() - 1
            support = [1 << i for i in range(mask.bit_length()) if (mask >> i) & 1]
            for size in range(1, min(len(support), k + 1) + 1):
                for chosen in combinations(support, size):
                    key = sum(chosen)
                    acc[key] = (acc.get(key, Fraction(0)) + d * (-2) ** (size - 1)) % 2
        return all(value == 0 for value in acc.values())

    rng = random.Random(20261227)
    seen = set()
    for _ in range(3000):
        residue = {}
        for _ in range(rng.randint(1, 6)):
            mask = rng.randrange(1, 64)
            d = Fraction(rng.randrange(1, 16), rng.choice([1, 2, 4, 8])) % 2
            if d:
                residue[mask] = d
        # identities: d on p, d on q, -d on p xor q, and 2d on p and q (d (p + q - p xor q) = 2 d p q)
        if rng.random() < 0.5:
            p, q = rng.sample([1, 2, 4, 8, 16, 32], 2)
            residue = {p: Fraction(1), q: Fraction(1), p ^ q: Fraction(1)}
        answer = _certprove._residue_trivial(residue)
        assert answer == full(residue), residue
        seen.add(answer)
    assert seen == {True, False}


def test_an_operation_with_a_boolean_matrix_parameter_does_not_break_the_probes():
    """``LinearFunction`` holds a boolean matrix; the probe inputs of ``equiv`` rounded it (an exception out
    of ``equiv`` above 10 qubits, with and without the proof engines)."""
    from qiskit.circuit.library import LinearFunction

    a = QuantumCircuit(12)
    a.append(LinearFunction([[1, 1], [0, 1]]), [0, 1])
    for i in range(11):
        a.cx(i, i + 1)
    b = QuantumCircuit(12)
    b.cx(1, 0)
    for i in range(11):
        b.cx(i, i + 1)
    for engine in ("auto", "qcec"):
        result = qassert.equiv(a, b, engine=engine, timeout=20)
        assert result.verdict == "pass", result
    b.z(5)
    assert qassert.equiv(a, b, timeout=20).verdict == "fail"


def test_a_measured_pass_decided_by_a_proof_says_when_the_unitaries_differ(monkeypatch):
    """QA206 (DESIGN.md: "a pass that holds only as measured circuits carries QA206"): as with QCEC before."""
    a = ghz(14)
    b = ghz(14)
    b.s(13)
    without_proof_engines(monkeypatch)
    before = qassert.equiv(a, b, compare="measured", timeout=30)
    with_all_engines(monkeypatch)
    after = qassert.equiv(a, b, compare="measured")
    assert before.verdict == after.verdict == "pass" and after.confidence == "proven"
    assert [f.code for f in before.findings] == [f.code for f in after.findings] == ["QA206"]
    assert after.findings[0].severity == "info" and "differ only by phases before measurement" in after.summary
    same = qassert.equiv(a, ghz(14), compare="measured")
    assert same.verdict == "pass" and same.findings == [] and "phases before" not in same.summary
    # phasepoly as well, and a certificate is that of the measured claim
    c = QuantumCircuit(14)
    for i in range(13):
        c.cx(i, i + 1)
    d = c.copy()
    d.rz(0.3, 5)
    result = qassert.equiv(c, d, compare="measured", certificate=True)
    assert result.details["engine"]["name"] == "phasepoly" and [f.code for f in result.findings] == ["QA206"]
    assert certified(result)["claim"]["compare"] == "measured"


# --------------------------------------------------------------------------- a decision has a certificate


def test_a_forced_proof_engine_decision_always_has_a_valid_certificate():
    """Whatever a proof engine that was asked for by name decides, the certificate of that decision exists and
    a checker accepts it (the engines take on no more work than a checker does: section 23)."""
    rng = random.Random(20261228)
    decided = {name: 0 for name in PROOF_ENGINES}
    makers = [(clifford_circuit, CLIFFORD_SMALL), (diagonal_circuit, DIAGONAL_SMALL), (generic_circuit, GENERIC_SMALL)]
    for index in range(60):
        make, small = makers[index % 3]
        n = rng.choice([1, 2, 3, 4])
        a = make(rng, n, rng.randint(1, 4 * n))
        b, _ = variant(rng, a, make, small)
        kw = {"atol": rng.choice(ATOLS),
              **rng.choice([{}, {"up_to_global_phase": False}, {"compare": "measured"}])}
        for engine in PROOF_ENGINES:
            result = qassert.equiv(a, b, engine=engine, certificate=True, **kw)
            if result.verdict in ("pass", "fail"):
                certified(result)
                decided[engine] += 1
            else:
                assert result.certificate is None and result.confidence == "none", (index, engine, result.summary)
        target, qubits = state_targets(rng, a, make)
        for engine in ("tableau", "interval"):
            result = qassert.assert_state(a, target, engine=engine, qubits=qubits, certificate=True,
                                          atol=kw["atol"], up_to_global_phase=rng.random() < 0.7)
            if result.verdict in ("pass", "fail"):
                certified(result)
                decided[engine] += 1
    assert all(count >= 10 for count in decided.values()), decided


def many_symbols(n, uses):
    """One angle, used ``uses`` times: the grid of the proof has ``4 * uses + 1`` points (for a pair)."""
    qc = QuantumCircuit(n)
    for i in range(uses):
        qc.rz(0.3, i % n)
        if n > 1:
            qc.cx(i % n, (i + 1) % n)
    return qc


def test_symbolic_takes_on_no_proof_a_checker_would_not_check(monkeypatch):
    """63 uses of an angle on 5 qubits: 253 grid points in the ring of order 256 are within the engine's grid
    (256) but the work of checking them (1.7e10) is above the 2^32 of section 23. The engine declines; it used
    to evaluate the grid and report a proven pass that has no certificate."""
    from qassert.core import _params  # noqa: F401 - (the all-values proof is not involved: no parameters)

    a = many_symbols(5, 63)
    plan = _cert11.symbolic_plan(*[_cert11.lower(c, "c")[1] for c in (many_symbols(2, 5), many_symbols(2, 5))], 2,
                                 False, 256)
    assert plan["points"] == 21 and plan["work"] == _cert11.symbolic_work(2, 10, 10, 21, plan["order"])
    evaluations = []
    exact = qassert.equiv

    def spy(*args, **kwargs):
        if kwargs.get("engine") == "exact":
            evaluations.append(1)
        return exact(*args, **kwargs)

    monkeypatch.setattr(qassert, "equiv", spy)
    result = spy(a, a.copy(), engine="symbolic", certificate=True)
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]
    assert "above the 2^32 a certificate checker accepts" in result.summary and not evaluations
    engine = registry.get("symbolic")
    claim = EquivalenceClaim(a, a.copy())
    assert engine.estimate(claim, EQUIVALENCE_PROOF) is None
    outcome = engine.prove_equivalence(claim, atol=1e-8)  # called directly as well
    assert outcome.verdict is None and "above the 2^32" in outcome.reason and not evaluations
    # within the budget: decided and certified
    small = many_symbols(2, 5)
    certified(spy(small, small.copy(), engine="symbolic", certificate=True), "symbolic")
    assert evaluations


def test_the_estimates_use_the_work_of_the_certificate(monkeypatch):
    """Tableau, phase polynomial and interval: the work the estimate holds against 2^32 is the ``W`` the
    certificate of the decision has (section 23), and a proof above it is not a decision."""
    from qassert.engines import proof as proof_module

    cases = [
        ("tableau", lambda: qassert.equiv(ghz(5), ghz(5), engine="tableau", certificate=True)),
        ("tableau", lambda: qassert.assert_state(ghz(5), {"00000": 0.5, "11111": 0.5}, engine="tableau",
                                                 certificate=True)),
        ("phasepoly", lambda: qassert.equiv(t_identity(2), QuantumCircuit(8), engine="phasepoly", certificate=True)),
        ("interval", lambda: qassert.assert_state(ghz(4), {"0000": 0.5, "1111": 0.5}, engine="interval",
                                                  certificate=True)),
        ("interval", lambda: qassert.equiv(ghz(3), ghz(3), engine="interval", certificate=True)),
    ]
    limits = []
    real = proof_module._work_limit

    def spy(work, what):
        limits.append(work)
        return real(work, what)

    monkeypatch.setattr(proof_module, "_work_limit", spy)
    for name, run in cases:
        del limits[:]
        result = run()
        certificate = certified(result)
        extra = None
        if certificate["evidence"]["type"] == "phase-polynomial":
            forms = _cert11.phase_forms(certificate["circuits"]["a"]["gates"], certificate["circuits"]["b"]["gates"], 8)
            from qassert.core import _certprove

            extra = {"terms": forms[0].terms + forms[1].terms, "monomials": _certprove._residue(*forms)[2]}
            assert extra["monomials"] > 0
        assert limits and max(limits) >= _cert11.estimated_work(certificate, extra), (name, limits)
    # a proof whose certificate would be above the budget is reported as not decided, also when the engine
    # is called without its estimate
    monkeypatch.setattr(_cert11, "WORK_BUDGET", 100)
    outcome = registry.get("tableau").prove_equivalence(EquivalenceClaim(ghz(5), ghz(5)), atol=1e-8)
    assert outcome.verdict is None and "above the 2^32" in outcome.reason
    monkeypatch.setattr(proof_module, "WORK_BUDGET", 100)
    result = qassert.equiv(ghz(5), ghz(5), engine="tableau")
    assert result.verdict == "error" and "above the 2^32" in result.summary


def test_a_certificate_too_large_with_its_program_text_is_written_without(monkeypatch):
    """The file limit of section 11 (64 MiB): the program text is what goes first; a proof whose gate lists
    alone are above the limit is not a decision of the engine."""
    from qassert import certificate as certificate_module

    a = ghz(6)
    full = certified(qassert.equiv(a, a.copy(), engine="tableau", certificate=True))
    assert "text" in full["circuits"]["a"]["source"]
    size = len(certificate_module.dumps(full).encode())
    monkeypatch.setattr(certificate_module, "LIMIT_FILE_BYTES", size - 1)
    result = qassert.equiv(a, a.copy(), engine="tableau", certificate=True)
    bare = certified(result)
    assert "text" not in bare["circuits"]["a"].get("source", {}) and "source-text" not in bare["requires"]
    assert "larger than 64 MiB" in bare["context"]["sources"]["a"]
    assert bare["circuits"]["a"]["gates"] == full["circuits"]["a"]["gates"]
    monkeypatch.setattr(certificate_module, "LIMIT_FILE_BYTES", 200)
    result = qassert.equiv(a, a.copy(), engine="tableau", certificate=True)
    assert result.verdict == "inconclusive" and [f.code for f in result.findings] == ["QA908"]
    assert "larger than 64 MiB" in result.summary and result.certificate is None


# --------------------------------------------------------------------------- time limits


def test_run_check_enforces_the_time_limit_for_a_forced_proof_engine(monkeypatch, register):
    """``run_check`` (the CLI, the MCP server, the pytest helpers): small circuits run inline, but not with
    engine="interval" or engine="symbolic", whose run time the size of the circuits does not bound, nor with
    a proof engine whose estimate is large."""
    from qassert import _deadline

    sent = []

    def worker(name, payload, timeout, engines_=None):
        sent.append(name)
        return "timeout", None, timeout

    monkeypatch.setattr(_deadline, "_run_worker", worker)
    a = ghz(3)
    for engine, tool, second, to_worker in [
        ("interval", "equiv", a.copy(), True),
        ("symbolic", "equiv", a.copy(), True),
        ("interval", "assert_state", "ghz", True),
        ("symbolic", "assert_state", "ghz", False),  # no such operation: the error is reported at once
        ("tableau", "equiv", a.copy(), False),
        ("tableau", "assert_state", "ghz", False),
        ("phasepoly", "equiv", a.copy(), False),
        ("auto", "equiv", a.copy(), False),
        ("cross-check", "equiv", a.copy(), False),
        ("statevector", "equiv", a.copy(), False),
        ("no-such-engine", "equiv", a.copy(), False),
    ]:
        del sent[:]
        result = qassert.run_check(tool, a, second, engine=engine, timeout=5)
        assert bool(sent) is to_worker, (engine, tool)
        if to_worker:
            assert result.verdict == "inconclusive" and [f.code for f in result.findings] == ["QA903"]
        # without a time limit nothing changes
        del sent[:]
        qassert.run_check(tool, a, second, engine=engine)
        assert not sent

    register(SlowProof("pass", name="slowproof"))
    register(WrongProof("pass", name="quickproof"))
    for engine, to_worker in (("slowproof", True), ("quickproof", False)):
        del sent[:]
        qassert.run_check("equiv", a, a.copy(), engine=engine, timeout=5)
        assert bool(sent) is to_worker, engine


def test_a_forced_interval_proof_stops_at_the_time_limit():
    """8 qubits, 150 gates: 256 fixed-point simulations of each circuit take minutes; the limit is 2 s."""
    import time

    rng = random.Random(3)
    a = generic_circuit(rng, 8, 150)
    b = a.copy()
    b.h(0)
    b.h(0)
    started = time.monotonic()
    result = qassert.run_check("equiv", a, b, engine="interval", timeout=2)
    elapsed = time.monotonic() - started
    assert result.verdict == "inconclusive" and [f.code for f in result.findings] == ["QA903"]
    assert elapsed < 15, elapsed
    # the limit is no obstacle to a proof that is done in time
    small = generic_circuit(rng, 2, 6)
    result = qassert.run_check("equiv", small, small.copy(), engine="interval", timeout=120)
    assert result.verdict == "pass" and result.confidence == "proven"
    assert "timeout_enforced" not in result.details


# --------------------------------------------------------------------------- the monomials of a pass


def t_identity(block, extra=None):
    """T on every non-zero parity of four blocks of ``block`` qubits: the identity (every input lies in 0
    or 8 of the 15 parities, and T^8 = 1). The parities have up to ``4 * block`` qubits, and telling the
    circuit from the identity takes every monomial of up to three variables of each (section 21.3)."""
    from itertools import combinations

    qc = QuantumCircuit(4 * block)
    blocks = [list(range(i * block, (i + 1) * block)) for i in range(4)]
    for size in range(1, 5):
        for chosen in combinations(range(4), size):
            qubits = [q for i in chosen for q in blocks[i]]
            for q in qubits[:-1]:
                qc.cx(q, qubits[-1])
            qc.t(qubits[-1])
            for q in reversed(qubits[:-1]):
                qc.cx(q, qubits[-1])
    if extra is not None:
        extra(qc)
    return qc


def test_the_parities_of_t_identity_are_the_identity():
    for block in (1, 2):
        a = t_identity(block)
        reference = qassert.equiv(a, QuantumCircuit(4 * block), engine="statevector", up_to_global_phase=False)
        assert reference.verdict == "pass"
        proof = qassert.equiv(a, QuantumCircuit(4 * block), engine="phasepoly", up_to_global_phase=False,
                              certificate=True)
        certified(proof, "phase-polynomial")
        assert proof.verdict == "pass"
    wrong = t_identity(2, lambda qc: qc.t(3))
    assert qassert.equiv(wrong, QuantumCircuit(8), engine="phasepoly").verdict == "fail"
    # at 40 qubits: 15 parities of up to 40 qubits, 22,000 monomials
    proof = qassert.equiv(t_identity(10), QuantumCircuit(40), engine="phasepoly", certificate=True)
    certified(proof, "phase-polynomial")
    assert proof.verdict == "pass"


def test_the_residue_test_stops_at_its_cap():
    from fractions import Fraction

    from qassert.core import _certprove

    wide = (1 << 60) - 1
    residue = {wide: Fraction(1, 4)}  # 60 + 1770 + 34220 monomials; the ones of one variable are odd
    assert _certprove._residue_sizes(residue) == [0, 60, 1770, 34220]
    assert _certprove._residue_trivial(residue) is False
    assert _certprove._residue_trivial(residue, 60) is False and _certprove._residue_trivial(residue, 59) is None
    # an identity: every size has to be expanded
    p, q = (1 << 30) - 1, ((1 << 30) - 1) << 30
    identity = {p: Fraction(1), q: Fraction(1), p ^ q: Fraction(1)}
    assert _certprove._residue_sizes(identity) == [0, 120]
    assert _certprove._residue_trivial(identity) is True and _certprove._residue_trivial(identity, 120) is True
    assert _certprove._residue_trivial(identity, 119) is None


def test_auto_does_not_expand_the_monomials_of_a_wide_identity(monkeypatch):
    """Timing regression. 160 qubits, T on 15 parities of up to 160 qubits that make the identity: the pass
    test of the phase polynomials expands 2.4 million monomials (several seconds; the estimate of the engine
    did not count them, so `auto` chose it). `auto` now gives the engine the monomials that fit in what it
    spends on a proof engine, the engine stops there without a decision, and QCEC decides as in 0.3.0."""
    import time

    from qassert.core import _certprove
    from qassert.engines import proof as proof_module

    a = t_identity(40)
    b = QuantumCircuit(160)
    expanded = []
    expand = _certprove._residue_monomials

    def spy(residue, size):
        found = expand(residue, size)
        expanded.append(len(found))
        return found

    monkeypatch.setattr(_certprove, "_residue_monomials", spy)
    spent = []
    prove = proof_module.PhasePolynomialEngine.prove_equivalence

    def timed(self, claim, *, atol):
        started = time.perf_counter()
        try:
            return prove(self, claim, atol=atol)
        finally:
            spent.append(time.perf_counter() - started)

    monkeypatch.setattr(proof_module.PhasePolynomialEngine, "prove_equivalence", timed)
    result = qassert.equiv(a, b, timeout=60)
    assert result.verdict == "pass" and result.details["engine"]["name"] == "qcec", result.summary
    undecided = result.details["engine"]["selection"]["undecided"]
    assert [entry["name"] for entry in undecided] == ["phasepoly"]
    assert "2390400 monomials" in undecided[0]["reason"] and "engine='phasepoly' runs it" in undecided[0]["reason"]
    cap = int(proof_module.AUTO_MAX_COST / proof_module._COST_MONOMIAL)
    assert 0 < sum(expanded) <= cap < 2390400
    assert len(spent) == 1 and spent[0] < 5.0, spent  # (it was 6 s and more for the expansion alone)
    # the estimate: within what `auto` spends for `auto`, the whole expansion for the engine asked for by name
    engine = registry.get("phasepoly")
    bounded = engine.estimate(EquivalenceClaim(a, b, within_auto_cost=True), EQUIVALENCE_PROOF)
    forced = engine.estimate(EquivalenceClaim(a, b), EQUIVALENCE_PROOF)
    assert bounded < proof_module.AUTO_MAX_COST < 2390400 * proof_module._COST_MONOMIAL < forced
    # a circuit that differs is still told apart by the engine, by its small monomials
    del expanded[:]
    wrong = t_identity(40, lambda qc: qc.t(7))
    result = qassert.equiv(wrong, b, timeout=60)
    assert result.verdict == "fail" and result.details["engine"]["name"] == "phasepoly"
    assert sum(expanded) <= cap


# --------------------------------------------------------------------------- reading only what a proof can use


def test_a_circuit_no_wide_proof_takes_is_not_read_to_its_end(monkeypatch):
    """`auto` above the dense widths asks tableau and phasepoly. A circuit with a gate that is in neither
    gate set is read up to that gate, not lowered whole for an estimate that is None anyway."""
    from qassert.engines import session

    rng = random.Random(5)
    a = QuantumCircuit(30)
    a.h(0)
    a.cx(0, 1)
    a.rx(0.3, 2)  # not Clifford form, not diagonal
    for _ in range(3000):
        a.cx(*rng.sample(range(30), 2))
        a.t(rng.randrange(30))
    b = a.copy()
    lowered = []
    lower_operation = _cert11._lower_operation

    def spy(operation, *args):
        lowered.append(operation.name)
        return lower_operation(operation, *args)

    monkeypatch.setattr(_cert11, "_lower_operation", spy)
    claim = EquivalenceClaim(a, b, within_auto_cost=True)
    monkeypatch.setattr(session, "_running", 1)  # as inside a check: what is read is remembered
    try:
        reasons = {name: registry.get(name).explain(claim, EQUIVALENCE_PROOF) for name in ("tableau", "phasepoly")}
        assert all(registry.get(name).estimate(claim, EQUIVALENCE_PROOF) is None for name in reasons)
        assert "circuit a is not in Clifford form" in reasons["tableau"]
        assert "circuit a has the gate 'h'" in reasons["phasepoly"]
        assert lowered == ["h", "cx", "x", "rx"] * 2  # both circuits, once (cx is read as a controlled x)
        # a state claim: only the Clifford form matters
        del lowered[:]
        state_claim = StateClaim(b, "ghz")
        assert "the circuit is not in Clifford form" in registry.get("tableau").explain(state_claim, STATE_PROOF)
        assert lowered == []  # (b was read as far as it had to be)
        # whoever needs the whole gate list afterwards gets it
        n, gates = _cert11.lowered(a, "circuit a")
        assert n == 30 and len(gates) == 6003 and lowered.count("t") == 3000
        profile = _cert11.scouted(a, "circuit a", (_cert11.CLIFFORD, _cert11.PHASE_POLYNOMIAL))
        assert profile.why_outside(_cert11.CLIFFORD, "circuit a") == reasons["tableau"]
    finally:
        _cert11.forget_lowered()
    # a circuit that one of the two takes is read to the end, once, and the other engine's reason is kept
    del lowered[:]
    c = QuantumCircuit(30)
    c.t(0)
    for _ in range(200):
        c.cx(*rng.sample(range(30), 2))
    c.h(3)
    try:
        profile = _cert11.scouted(c, "circuit a", (_cert11.CLIFFORD, _cert11.PHASE_POLYNOMIAL))
        assert profile.gates is None and lowered.count("cx") == 200 and lowered[-1] == "h"
        assert "not in Clifford form" in profile.why_outside(_cert11.CLIFFORD, "circuit a")
        assert "has the gate 'h'" in profile.why_outside(_cert11.PHASE_POLYNOMIAL, "circuit a")
    finally:
        _cert11.forget_lowered()


def test_auto_on_a_wide_generic_pair_reads_a_few_gates_and_decides_as_before(monkeypatch):
    rng = random.Random(6)
    a = generic_circuit(rng, 14, 400)
    a.rx(0.2, 0)
    b = a.copy()
    lowered = []
    lower_operation = _cert11._lower_operation

    def spy(operation, *args):
        lowered.append(operation.name)
        return lower_operation(operation, *args)

    monkeypatch.setattr(_cert11, "_lower_operation", spy)
    result = qassert.equiv(a, b, timeout=60)
    assert result.verdict == "pass" and result.details["engine"]["name"] == "qcec"
    rejected = {r["name"]: r["reason"] for r in result.details["engine"]["selection"]["rejected"]}
    assert "not in Clifford form" in rejected["tableau"] and "phase-polynomial gate set" in rejected["phasepoly"]
    assert len(lowered) < 100, len(lowered)


# --------------------------------------------------------------------------- cross-check keeps a proof


def test_cross_check_keeps_the_proof_that_auto_decided_with(monkeypatch):
    """11 and 12 qubits: `auto` decides with a proof engine, and two other engines (QCEC, the dense operator)
    support the input as well. The proof is a member of the pair; it used to be set aside for those two."""
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer,mps,exact")
    registry.refresh()
    a = ghz(11)
    b = ghz(11)
    b.z(4)
    for second, verdict in ((ghz(11), "pass"), (b, "fail")):
        auto = qassert.equiv(a, second, timeout=30)
        assert auto.details["engine"]["name"] == "tableau" and auto.confidence == "proven"
        result = qassert.equiv(a, second, engine="cross-check", timeout=30)
        block = result.details["engine"]["cross_check"]
        assert result.verdict == verdict and result.confidence == "proven"
        assert [m["name"] for m in block["engines"]] == ["tableau", "qcec"] and block["agree"] is True
        assert result.details["engine"]["name"] == "tableau"
    # where no proof engine decides, the pair is what it is without them
    c = ghz(11)
    c.rx(0.3, 2)
    pairs = []
    for disabled in ("aer,mps,exact", "aer,mps,exact,zx," + ",".join(PROOF_ENGINES)):
        monkeypatch.setenv("QASSERT_DISABLE_ENGINES", disabled)
        registry.refresh()
        result = qassert.equiv(c, c.copy(), engine="cross-check", timeout=30)
        assert result.verdict == "pass"
        pairs.append([m["name"] for m in result.details["engine"]["cross_check"]["engines"]])
    assert pairs[0] == pairs[1] == ["qcec", "statevector"]


def test_choose_pair_with_a_lead():
    from qassert.engines import select

    class Fake(Engine):
        version = "1"

        def __init__(self, name, implementation):
            self.name, self.implementation = name, implementation
            self.capabilities = {}

        def estimate(self, circuit, operation, *, num_qubits=None):
            return 1.0

    def candidate(name, implementation, operation, guarantee):
        return select.Candidate(Fake(name, implementation), operation, guarantee, 1.0, 0)

    pool = select.Evaluation()
    pool.candidates = [candidate("qcec", "qcec", "equivalence", "formal"),
                       candidate("dense", "dense", "unitary", "exact"),
                       candidate("proof", "certprove", EQUIVALENCE_PROOF, "proven"),
                       candidate("proof2", "certprove", EQUIVALENCE_PROOF, "proven")]
    assert [c.name for c in select.choose_pair(pool)] == ["qcec", "dense"]
    assert [c.name for c in select.choose_pair(pool, lead=("proof", EQUIVALENCE_PROOF))] == ["proof", "qcec"]
    assert [c.name for c in select.choose_pair(pool, lead=("proof2", EQUIVALENCE_PROOF), without=["qcec"])] == [
        "proof2", "dense"]
    assert [c.name for c in select.choose_pair(pool, lead=("absent", EQUIVALENCE_PROOF))] == ["qcec", "dense"]


# --------------------------------------------------------------------------- the dense simulation next to a state proof


def test_a_state_proof_is_checked_against_the_dense_simulation(register):
    """Up to 24 qubits the state is simulated as well; it never decides, but a proof it contradicts is an
    engine fault (QA906), as for an equivalence."""
    result = qassert.assert_state(ghz(5), "ghz", engine="tableau")
    assert result.verdict == "pass" and result.confidence == "proven"
    check = result.details["dense_check"]
    assert check["simulated"] is True and check["distance"] < 1e-12
    wrong = ghz(5)
    wrong.z(2)
    result = qassert.assert_state(wrong, {"00": 0.5, "11": 0.5}, engine="interval", qubits=[0, 1])
    assert result.verdict == "pass" and result.details["dense_check"]["distance"] < 1e-12
    result = qassert.assert_state(wrong, {"00000": 0.5, "11111": 0.5}, engine="tableau")
    assert result.verdict == "pass" and result.details["dense_check"]["simulated"] is True
    result = qassert.assert_state(wrong, "ghz", engine="tableau")
    assert result.verdict == "fail" and result.details["dense_check"]["distance"] == pytest.approx(1.0)
    # a proof engine that is wrong, in either direction
    register(WrongProof("pass", name="yes"))
    register(WrongProof("fail", name="no"))
    for engine, circuit, target, qubits in (("yes", wrong, "ghz", None), ("no", ghz(5), "ghz", None),
                                            ("yes", ghz(5), {"00": 1.0}, [0, 1]), ("no", ghz(5), ghz(5), None),
                                            ("no", wrong, {"00": 0.5, "11": 0.5}, [0, 4])):
        result = qassert.assert_state(circuit, target, engine=engine, qubits=qubits)
        assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"], (engine, target)
        assert "contradicted by the dense simulation" in result.summary
    assert qassert.assert_state(ghz(5), "ghz", engine="yes").verdict == "pass"
    assert qassert.assert_state(wrong, "ghz", engine="no").verdict == "fail"
    # next to the tolerance the proof decides and the simulation does not object
    for factor, verdict in ((1 + 1e-7, "pass"), (1 - 1e-7, "fail")):
        t = QuantumCircuit(2)
        t.ry(0.4, 0)
        result = qassert.assert_state(QuantumCircuit(2), t, engine="interval", atol=math.sin(0.2) * factor)
        assert result.verdict == verdict and result.details["dense_check"]["simulated"] is True


def test_the_dense_simulation_is_left_out_when_it_costs_more_than_the_proof(register):
    import time

    wide = ghz(23)
    started = time.perf_counter()
    result = qassert.assert_state(wide, "ghz", engine="tableau")
    elapsed = time.perf_counter() - started
    assert result.verdict == "pass" and result.confidence == "proven"
    check = result.details["dense_check"]
    assert check == {"simulated": False, "reason": "the dense simulation would cost more than the proof"}
    assert elapsed < 5, elapsed
    assert qassert.assert_state(ghz(40), "ghz", engine="tableau").details["dense_check"]["simulated"] is False
    # 18 qubits, few gates: within what is always spent
    result = qassert.assert_state(ghz(18), "ghz", engine="tableau")
    assert result.details["dense_check"]["simulated"] is True
    # an engine that is wrong where nothing simulates is not caught (as before); the cross-check is for that
    register(WrongProof("fail", name="no"))
    assert qassert.assert_state(ghz(40), "ghz", engine="no").verdict == "fail"


# --------------------------------------------------------------------------- the all-values proof by its name


def test_the_all_values_proof_names_its_method():
    from qiskit.circuit import Parameter

    t = Parameter("t")
    a = QuantumCircuit(2)
    a.rz(t, 0)
    a.cx(0, 1)
    b = QuantumCircuit(2)
    b.rz(t / 2, 0); b.rz(t / 2, 0); b.cx(0, 1)  # noqa: E702
    for engine, name in (("auto", "exact"), ("symbolic", "symbolic")):
        result = qassert.equiv(a, b, engine=engine)
        assert result.verdict == "pass" and result.confidence == "proven"
        assert result.details["engine"]["name"] == name
        proof = result.details["proof"]
        assert proof["evidence"] == "symbolic" and proof["engine"] == "symbolic" and proof["evaluated_by"] == "exact"
        assert proof["grid_points"] == result.details["symbolic"]["grid_points"]
    # nothing was proved: no such record
    c = QuantumCircuit(2)
    c.rz(t, 0)
    c.cx(1, 0)
    assert "proof" not in qassert.equiv(a, c).details


def test_zz_every_certificate_was_checked():
    """(the last test of this file) the helpers above did check certificates.

    With ``QASSERT_REQUIRE_QUCERT=1`` (the CI job that installs the independent checker ``qucert``) this test
    fails unless ``qucert`` checked them: a run in which the checker is missing, or in which no certificate
    reached it, does not pass for one in which it accepted them all."""
    required = os.environ.get("QASSERT_REQUIRE_QUCERT", "") not in ("", "0")
    if required:
        assert qucert is not None, "QASSERT_REQUIRE_QUCERT is set but the package qucert cannot be imported"
    if CHECKED["qucert"] + CHECKED["redecided"] == 0:
        if required:
            pytest.fail("QASSERT_REQUIRE_QUCERT is set but no test that builds a certificate was selected")
        pytest.skip("no test that builds a certificate was selected")
    if required:
        assert CHECKED["qucert"] > 0 and CHECKED["redecided"] == 0, CHECKED
    print(f"certificates checked: {CHECKED}")
