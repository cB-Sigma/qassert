"""The bundled engine adapters: ``aer`` (Qiskit Aer) and ``mps`` (matrix-product states).

Every test here runs with the adapters enabled (``bundled_engines`` marker, see
``conftest.py``). Aer tests are skipped when qiskit-aer is not installed; the
graceful-absence tests simulate a missing qiskit-aer.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.random import random_circuit
from qiskit.quantum_info import Statevector

import qassert
import qassert.engines as engines
from qassert.core import _mps, _sim
from qassert.engines import registry, select
from qassert.engines.base import (
    QUERY_STATE,
    STATEVECTOR,
    Bounded,
    Capability,
    EngineUnsupported,
    QueryState,
    validate,
)
from qassert.engines.mps import MpsEngine

pytestmark = pytest.mark.bundled_engines

HAS_AER = True
try:  # noqa: SIM105
    import qiskit_aer  # noqa: F401
except ImportError:  # pragma: no cover - the no-extras CI job
    HAS_AER = False
needs_aer = pytest.mark.skipif(not HAS_AER, reason="qiskit-aer is not installed")

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")


def ghz(n, chain=False):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(1, n):
        qc.cx(i - 1 if chain else 0, i)
    return qc


def ghz_padded(n):
    """The same unitary as ghz(n), written differently."""
    qc = ghz(n)
    qc.h(n - 1)
    qc.z(n - 1)
    qc.h(n - 1)
    qc.x(n - 1)
    return qc


def ghz_t(n, mistake=None):
    """GHZ with a T on qubit 0 before the CNOT chain: (|0..0> + e^{i pi/4} |1..1>) / sqrt 2."""
    qc = QuantumCircuit(n)
    qc.h(0)
    qc.t(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    if mistake == "x":
        qc.x(n // 2)
    elif mistake == "s":
        qc.s(n - 1)  # a relative phase pi/2 on |1..1>: wrong phase
    return qc


def ghz_t_target(n):
    """The same state, prepared differently (long-range CNOTs, phase gate at the end)."""
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(1, n):
        qc.cx(0, i)
    qc.p(math.pi / 4, n - 1)
    return qc


def unitary_random(n, depth, seed, max_operands=3):
    qc = random_circuit(n, depth, max_operands=min(max_operands, n), seed=seed)
    qc.global_phase = 0.37 * seed
    return qc


def env(**values):
    out = dict(os.environ)
    out["PYTHONPATH"] = os.pathsep.join(filter(None, [SRC, out.get("PYTHONPATH")]))
    out.pop("QASSERT_DISABLE_ENGINES", None)
    out.update(values)
    return out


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


# --------------------------------------------------------------------------- registration


def test_adapters_are_plugins_of_the_entry_point_group():
    names = engines.available()
    assert names[:4] == ["statevector", "stabilizer", "qcec", "branch"]
    assert "mps" in names and (("aer" in names) == HAS_AER)
    details = {d["name"]: d for d in engines.available(details=True)}
    assert details["mps"]["source"] == "entry-point:qassert.engines.mps:MpsEngine"
    assert details["mps"]["status"] == "ok" and details["mps"]["implementation"] == "qassert-mps"
    for name in ("mps",) + (("aer",) if HAS_AER else ()):
        engine = engines.get(name)
        assert validate(engine) == []
        assert registry.source(name).startswith("entry-point:")
        json.dumps(engine.describe())
    if HAS_AER:
        assert details["aer"]["implementation"] == "qiskit-aer" and details["aer"]["version"].startswith("qiskit-aer-")


def test_adapters_can_be_disabled(monkeypatch):
    proof = "tableau, phasepoly, interval, symbolic, zx"
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer, mps, " + proof)
    registry.refresh()
    assert engines.available() == ["statevector", "stabilizer", "qcec", "branch", "exact"]
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer, mps, exact")
    registry.refresh()
    assert engines.available() == ["statevector", "stabilizer", "qcec", "branch", "interval", "phasepoly",
                                   "symbolic", "tableau", "zx"]
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer, mps, exact, " + proof)
    registry.refresh()
    assert engines.available() == ["statevector", "stabilizer", "qcec", "branch"]
    assert all(d["status"] == "ok" for d in engines.available(details=True))
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "statevector")  # built-ins cannot be disabled
    registry.refresh()
    assert engines.available()[:4] == ["statevector", "stabilizer", "qcec", "branch"]


_NO_AER = r"""
import json, sys
sys.modules["qiskit_aer"] = None  # what an environment without qiskit-aer looks like
from qiskit import QuantumCircuit
import qassert, qassert.engines as engines
qc = QuantumCircuit(3); qc.h(0); qc.cx(0, 1); qc.cx(1, 2)
wide = QuantumCircuit(30); wide.h(0); wide.t(0)
for i in range(29): wide.cx(i, i + 1)
failed = {d["name"]: d for d in engines.available(details=True) if d["status"] == "error"}
out = {
    "names": engines.available(),
    "aer_error": failed["aer"]["error"],
    "auto": qassert.assert_state(qc, "ghz").to_dict(),
    "forced": qassert.assert_state(qc, "ghz", engine="aer").to_dict(),
    "cross": qassert.assert_state(qc, "ghz", engine="cross-check").to_dict(),
    "wide": qassert.assert_state(wide, {"0" * 30: 0.5, "1" * 30: 0.5}).to_dict(),
}
print(json.dumps(out))
"""


def test_qassert_works_without_qiskit_aer():
    done = subprocess.run([sys.executable, "-c", _NO_AER], capture_output=True, text=True, env=env(), timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    out = json.loads(done.stdout)
    assert "aer" not in out["names"] and "mps" in out["names"]
    assert "qiskit-aer is not installed" in out["aer_error"] and "qassert[aer]" in out["aer_error"]
    assert out["auto"]["verdict"] == "pass" and out["auto"]["details"]["engine"]["name"] == "statevector"
    forced = out["forced"]
    assert forced["verdict"] == "error" and forced["findings"][0]["code"] == "QA904"
    assert "failed to load" in forced["findings"][0]["hint"] and "qassert[aer]" in forced["findings"][0]["hint"]
    assert out["cross"]["verdict"] == "pass"
    # (the partner is the bundled `exact` engine, guarantee "proven", which precedes `stabilizer`)
    assert {m["name"] for m in out["cross"]["details"]["engine"]["cross_check"]["engines"]} == {"statevector",
                                                                                               "exact"}
    assert out["wide"]["verdict"] == "pass" and out["wide"]["details"]["engine"]["name"] == "mps"


def test_cli_engines_lists_a_missing_extra_as_unavailable():
    code = "import sys; sys.modules['qiskit_aer'] = None; sys.argv = ['qassert', 'engines', '--format', 'text']; " \
           "from qassert.cli import main; sys.exit(main())"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env(), timeout=120)
    assert done.returncode == 0, done.stderr[-2000:]
    assert "aer  unavailable" in done.stdout and "qassert[aer]" in done.stdout
    assert "mps  qassert-mps" in done.stdout


def test_aer_absence_in_process(monkeypatch):
    monkeypatch.setitem(sys.modules, "qiskit_aer", None)
    registry.refresh()
    assert "aer" not in engines.available()
    result = qassert.assert_state(ghz(3), "ghz", engine="aer")
    assert result.verdict == "error" and result.findings[0].code == "QA904"
    assert qassert.assert_state(ghz(3), "ghz").verdict == "pass"


# --------------------------------------------------------------------------- aer


@needs_aer
def test_aer_matches_the_dense_engine_on_random_circuits():
    """220 random circuits (1-10 qubits, gates on up to 4 qubits, global phases): every amplitude,
    every trajectory step and (up to 6 qubits) every unitary entry within 1e-12 of the dense kernel."""
    aer = engines.get("aer")
    dense = engines.get("statevector")
    checked = 0
    for seed in range(220):
        n = 1 + seed % 10
        qc = unitary_random(n, 3 + seed % 6, seed, max_operands=4)
        prepared = _sim.prepare(qc)
        assert prepared.unsupported is None
        assert aer.estimate(prepared, STATEVECTOR) is not None
        a, d = aer.statevector(prepared), dense.statevector(prepared)
        assert a.shape == d.shape and np.max(np.abs(a - d)) <= 1e-12, seed
        if seed % 4 == 0:
            ref = list(dense.trajectory(prepared))
            got = list(aer.trajectory(prepared))
            assert [op.index for op, _ in got] == [op.index for op, _ in ref]
            assert max((np.max(np.abs(x - y)) for (_, x), (_, y) in zip(got, ref)), default=0.0) <= 1e-12
        if n <= 6 and seed % 3 == 0:
            assert np.max(np.abs(aer.unitary(prepared) - dense.unitary(prepared))) <= 1e-12
        checked += 1
    assert checked == 220


@needs_aer
def test_aer_handles_custom_gates_initial_states_and_idle_qubits():
    aer = engines.get("aer")
    fake = QuantumCircuit(2, name="cx")  # a custom gate that is *called* cx but is not a CNOT
    fake.h(0)
    fake.cz(0, 1)
    sub = QuantumCircuit(3, global_phase=0.4)
    sub.ccx(0, 1, 2)
    sub.rzz(0.3, 0, 2)
    wide = QuantumCircuit(12)
    wide.h(range(12))
    wide.mcx(list(range(11)), 11)  # 12-qubit gate: expanded through its definition
    qc = QuantumCircuit(14)
    qc.h(0)
    qc.append(fake.to_gate(), [0, 3])
    qc.append(sub.to_gate(label="sub"), [3, 4, 5])
    qc.append(wide.to_gate(), list(range(12)))
    qc.global_phase = 1.1  # qubits 12, 13 are idle
    prepared = _sim.prepare(qc)
    assert np.max(np.abs(aer.statevector(prepared) - _sim.simulate(prepared))) <= 1e-12
    start = np.random.default_rng(3).normal(size=2**14) + 1j * np.random.default_rng(4).normal(size=2**14)
    start /= np.linalg.norm(start)
    assert np.max(np.abs(aer.statevector(prepared, start) - _sim.simulate(prepared, start))) <= 1e-12
    hidden = QuantumCircuit(1)
    hidden.reset(0)
    bad = QuantumCircuit(2)
    bad.h(0)
    bad.append(hidden.to_instruction(), [1])
    assert aer.estimate(_sim.prepare(bad), STATEVECTOR) is None


@needs_aer
def test_aer_is_deterministic():
    aer = engines.get("aer")
    prepared = _sim.prepare(unitary_random(16, 8, 11))
    first = aer.statevector(prepared)
    for _ in range(2):
        assert np.array_equal(aer.statevector(prepared), first)


@needs_aer
def test_auto_results_up_to_24_qubits_do_not_change_when_the_adapters_are_installed(monkeypatch):
    """engine="auto" results up to 24 qubits are byte-for-byte what they are without the adapters
    (a forced engine and cross-check list, or use, every engine that can run the input)."""
    wrong = ghz(4)
    wrong.s(2)
    non_clifford = ghz(5)
    non_clifford.t(1)
    def over_budget():
        saved = select.AUTO_BUDGET
        select.AUTO_BUDGET = 10.0  # nothing fits: the dense and stabilizer engines are both rejected
        try:
            return qassert.assert_state(non_clifford, "ghz")
        finally:
            select.AUTO_BUDGET = saved

    calls = [
        over_budget,
        lambda: qassert.assert_state(ghz(4), "ghz"),
        lambda: qassert.assert_state(wrong, "ghz"),
        lambda: qassert.assert_state(non_clifford, Statevector(non_clifford).data),
        lambda: qassert.assert_state(non_clifford, {"00000": 0.5, "11111": 0.5}),
        lambda: qassert.assert_state(non_clifford, "ghz", qubits=[0, 1]),
        lambda: qassert.assert_state(ghz(20), "ghz"),
        lambda: qassert.equiv(ghz(4), wrong),
        lambda: qassert.equiv(ghz(11), ghz_padded(11)),
        lambda: qassert.trace(non_clifford),
    ]
    with_adapters = [call().to_json() for call in calls]
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer,mps")
    registry.refresh()
    without = [call().to_json() for call in calls]
    for index, (a, b) in enumerate(zip(with_adapters, without)):
        assert a == b, index
    # above 24 qubits a Clifford circuit beyond Aer's limit still goes to the stabilizer engine
    wide = qassert.assert_state(ghz(30), "ghz")
    registry.refresh()
    monkeypatch.delenv("QASSERT_DISABLE_ENGINES")
    registry.refresh()
    assert qassert.assert_state(ghz(30), "ghz").details["engine"]["name"] == "stabilizer" == wide.details["engine"]["name"]


@needs_aer
def test_auto_uses_aer_above_the_dense_limit():
    n = _sim.MAX_STATEVECTOR_QUBITS + 1
    if engines.get("aer").capabilities[STATEVECTOR].max_qubits < n:
        pytest.skip("not enough memory for a 25-qubit statevector here")
    good = qassert.assert_state(ghz_t(n), ghz_t_target(n))
    info = good.details["engine"]
    assert good.verdict == "pass" and good.confidence == "exact"
    assert (info["name"], info["operation"]) == ("aer", "statevector")
    assert good.details["method"] == "statevector"
    bad = qassert.assert_state(ghz_t(n, "s"), ghz_t_target(n))
    assert bad.verdict == "fail" and bad.details["engine"]["name"] == "aer"
    assert "QA105" in [f.code for f in bad.findings]  # the full dense diagnoses are available


@needs_aer
def test_aer_limit_follows_the_environment_and_the_memory(monkeypatch):
    from qassert.engines import aer as aer_module

    monkeypatch.setenv("QASSERT_AER_MAX_QUBITS", "21")
    engine = aer_module.AerEngine()
    assert engine.capabilities[STATEVECTOR].max_qubits == 21
    assert engine.estimate(_sim.prepare(ghz(22)), STATEVECTOR) is None
    assert engine.estimate(_sim.prepare(ghz(21)), STATEVECTOR) is not None
    monkeypatch.delenv("QASSERT_AER_MAX_QUBITS")
    monkeypatch.setattr(aer_module, "_physical_memory", lambda: 16 * 2**30)
    assert aer_module.max_qubits() == 27  # 16 GiB / (16 bytes * 8 copies) = 2**27 amplitudes
    monkeypatch.setattr(aer_module, "_physical_memory", lambda: 2**50)
    assert aer_module.max_qubits() == aer_module.DEFAULT_MAX_QUBITS
    monkeypatch.setattr(aer_module, "_physical_memory", lambda: None)
    assert aer_module.max_qubits() == aer_module.FALLBACK_MAX_QUBITS


@needs_aer
def test_cross_check_pairs_the_dense_engine_with_aer():
    for seed in range(12):
        qc = unitary_random(2 + seed % 5, 5, 100 + seed)
        target = Statevector(qc).data
        wrong = qc.copy()
        wrong.rx(0.3, 0)
        for circuit, verdict in ((qc, "pass"), (wrong, "fail")):
            result = qassert.assert_state(circuit, target, engine="cross-check")
            block = result.details["engine"]["cross_check"]
            assert result.verdict == verdict and block["agree"] is True, str(result)
            assert sorted(m["name"] for m in block["engines"]) == ["aer", "statevector"]
    traced = qassert.trace(ghz_t(3), engine="cross-check")
    assert traced.verdict == "pass"
    assert sorted(m["name"] for m in traced.details["engine"]["cross_check"]["engines"]) == ["aer", "statevector"]


@needs_aer
def test_forced_aer_in_every_check():
    wrong = ghz_t(4, "x")
    assert qassert.assert_state(ghz_t(4), ghz_t_target(4), engine="aer").verdict == "pass"
    assert qassert.assert_state(wrong, ghz_t_target(4), engine="aer").verdict == "fail"
    same = qassert.equiv(ghz(5), ghz_padded(5), engine="aer")
    assert same.verdict == "pass" and same.details["engine"]["operation"] == "unitary"
    diff = qassert.equiv(ghz(5), ghz_t(5), engine="aer")
    assert diff.verdict == "fail"
    dense = qassert.trace(ghz_t(4))
    forced = qassert.trace(ghz_t(4), engine="aer")
    assert forced.verdict == "pass" and forced.details["engine"]["name"] == "aer"
    assert json.dumps(forced.to_dict()["details"]["steps"]) == json.dumps(dense.to_dict()["details"]["steps"])


# --------------------------------------------------------------------------- mps: the simulator and its bound


def test_mps_error_bound_holds_on_random_circuits():
    """240 random circuits on 2-20 qubits with the bond dimension capped at 1-8 (truncation forced):
    the exact 2-norm error never exceeds the reported bound, and the discarded weight is the lost norm."""
    truncated = informative = 0
    for seed in range(240):
        n = 2 + seed % 19
        qc = unitary_random(n, 2 + seed % 5, 1000 + seed)
        prepared = _sim.prepare(qc)
        exact = _sim.simulate(prepared)
        chi = (1, 2, 3, 4, 8)[seed % 5]
        run = _mps.Simulator(max_bond=chi, abandon=math.inf).run(prepared)
        approx = run.state.to_dense()
        error = float(np.linalg.norm(exact - approx))
        assert error <= run.error_bound + 1e-11, (seed, chi, error, run.error_bound)
        assert abs(run.discarded_weight - (1.0 - float(np.linalg.norm(approx)) ** 2)) <= 1e-10
        assert run.error_bound + 1e-12 >= math.sqrt(run.discarded_weight)
        truncated += run.error_bound > 0
        informative += 0 < run.error_bound < 0.5
    assert truncated >= 120 and informative >= 30  # the bound is exercised, and not only when it is useless


def test_mps_without_truncation_is_exact_with_a_negligible_bound():
    for seed in range(40):
        prepared = _sim.prepare(unitary_random(2 + seed % 8, 4, 2000 + seed))
        run = _mps.Simulator(max_bond=2**10).run(prepared)
        # only numerically-zero Schmidt values are dropped (they still count, and stay negligible)
        assert run.error_bound <= 1e-12 and run.discarded_weight <= 1e-24
        assert np.max(np.abs(run.state.to_dense() - _sim.simulate(prepared))) <= 1e-12


def test_mps_queries_agree_with_dense_linear_algebra():
    rng = np.random.default_rng(5)
    for seed in range(20):
        n = 3 + seed % 6
        a = _mps.Simulator().run(_sim.prepare(unitary_random(n, 4, 3000 + seed))).state
        b = _mps.Simulator().run(_sim.prepare(unitary_random(n, 4, 4000 + seed))).state
        da, db = a.to_dense(), b.to_dense()
        c = complex(rng.normal(), rng.normal())
        assert abs(a.overlap(b) - np.vdot(da, db)) <= 1e-12
        assert abs(a.difference_norm(b, c) - np.linalg.norm(da - c * db)) <= 1e-12
        assert a.difference_norm(a, 1.0) <= 1e-13
        qubits = sorted(rng.choice(n, size=2, replace=False).tolist(), reverse=bool(seed % 2))
        probs = a.probabilities(range(4), qubits)
        ref = np.sum(np.abs(_sim.select_qubits(da, qubits, n)) ** 2, axis=1)
        assert np.max(np.abs(np.array(probs) - ref)) <= 1e-12
        kept = a.project_zero([n - 2, n - 1], drop=True)
        assert np.max(np.abs(kept.to_dense() - da[: 2 ** (n - 2)])) <= 1e-12
        zeroed = a.project_zero([1], drop=False).to_dense()
        expected = da.copy()
        expected[[i for i in range(2**n) if (i >> 1) & 1]] = 0
        assert np.max(np.abs(zeroed - expected)) <= 1e-12
        assert np.max(np.abs(_mps.MPS.from_dense(da).to_dense() - da)) <= 1e-12
    for n in (1, 2, 3, 7):
        assert np.allclose(_mps.MPS.ghz(n).to_dense(), _sim.simulate(_sim.prepare(ghz(n))))
        w = np.zeros(2**n)
        w[[1 << i for i in range(n)]] = 1 / math.sqrt(n)
        assert np.allclose(_mps.MPS.w(n).to_dense(), w)


def test_named_targets_on_the_query_path_are_the_named_states():
    from qassert.core.states import _named_vector, _nearest_neighbour_named_circuit

    for name in ("zero", "one", "plus", "minus", "ghz", "w"):
        for k in (1, 2, 3, 6):
            prepared = _sim.prepare(_nearest_neighbour_named_circuit(name, k))
            assert np.allclose(_sim.simulate(prepared), _named_vector(name, k), atol=1e-12), (name, k)
            assert _mps.Simulator(max_bond=2).run(prepared).error_bound == 0.0


# --------------------------------------------------------------------------- mps: wide assert_state


def test_ghz_40_with_a_t_gate_passes():
    target = ghz_t_target(40)
    for spec in (target, {"0" * 40: 0.5, "1" * 40: 0.5}):
        result = qassert.assert_state(ghz_t(40), spec)
        info = result.details["engine"]
        assert result.verdict == "pass" and result.confidence == "bounded", str(result)
        assert (info["name"], info["guarantee"], info["operation"]) == ("mps", "bounded", "query_state")
        assert result.details["method"] == "query_state"
        assert result.details["query_state"]["error_bound"] == 0.0
    strict = qassert.assert_state(ghz_t(40), target, up_to_global_phase=False)
    assert strict.verdict == "pass"
    shifted = ghz_t(40)
    shifted.global_phase = 0.5
    phase = qassert.assert_state(shifted, target, up_to_global_phase=False)
    assert phase.verdict == "fail" and [f.code for f in phase.findings][:2] == ["QA101", "QA104"]
    assert qassert.assert_state(shifted, target).verdict == "pass"
    subset = qassert.assert_state(ghz_t(40), {"00": 0.5, "11": 0.5}, qubits=[3, 30])
    assert subset.verdict == "pass"


@pytest.mark.parametrize("mistake", ["x", "s"])
def test_ghz_40_with_a_mistake_fails(mistake):
    result = qassert.assert_state(ghz_t(40, mistake), ghz_t_target(40))
    assert result.verdict == "fail" and result.confidence == "bounded"
    assert result.findings[0].code == "QA101" and result.details["engine"]["name"] == "mps"
    probs = qassert.assert_state(ghz_t(40, mistake), {"0" * 40: 0.5, "1" * 40: 0.5})
    assert probs.verdict == ("fail" if mistake == "x" else "pass")  # an S changes no probability
    assert qassert.assert_state(ghz_t(40), "ghz").verdict == "fail"  # the T gate is not in a plain GHZ


def test_entangled_30_qubit_circuit_with_a_small_bond_cap_is_never_a_pass(monkeypatch):
    monkeypatch.setenv("QASSERT_MPS_MAX_BOND", "4")
    qc = random_circuit(30, 10, max_operands=2, seed=17)
    wrong = qc.copy()
    wrong.x(3)
    for circuit in (qc, wrong):
        for target in (qc, {"0" * 30: 1.0}, "ghz"):
            result = qassert.assert_state(circuit, target)
            # never a pass; a fail is possible only when the distance exceeds atol by more than the bound
            assert result.verdict in ("inconclusive", "fail"), str(result)
            if result.verdict == "fail":
                bound = result.details["distance_error_bound"]
                assert result.metrics["trace_distance"] - bound > 1e-6
            assert result.details["engine"]["name"] in ("mps", None)
    assert qassert.assert_state(qc, qc).verdict == "inconclusive"
    # weakly entangled: the run completes, with a bound that is too large to decide at bond dimension 2
    shallow = QuantumCircuit(30)
    shallow.h(range(30))
    for layer in range(4):
        for q in range(layer % 2, 29, 2):
            shallow.rzz(0.2, q, q + 1)
        shallow.rx(0.3, range(30))
    monkeypatch.setenv("QASSERT_MPS_MAX_BOND", "2")
    result = qassert.assert_state(shallow, shallow)
    assert result.verdict == "inconclusive" and result.findings[0].code == "QA908", str(result)
    assert 1e-3 < result.details["query_state"]["error_bound"] < 1
    monkeypatch.setenv("QASSERT_MPS_MAX_BOND", "64")
    assert qassert.assert_state(shallow, shallow).verdict == "pass"


class QueryOnlyMps(MpsEngine):
    """The MPS engine with only ``query_state``, so that the wide path can be tested on small circuits."""

    def __init__(self, max_bond, name="mpsq"):
        super().__init__(name=name, max_bond=max_bond)
        self.capabilities = {QUERY_STATE: self.capabilities[QUERY_STATE]}


def _exact_distance(state, target, up_to_global_phase=True):
    if isinstance(target, dict):
        n = int(round(math.log2(state.size)))
        p = np.abs(state) ** 2
        q = np.zeros(2**n)
        for key, value in target.items():
            q[int(key, 2)] = value
        return 0.5 * float(np.sum(np.abs(p - q)))
    t = target / np.linalg.norm(target)
    if not up_to_global_phase:
        return float(np.linalg.norm(state - t))
    return min(1.0, float(np.linalg.norm(state - t * np.vdot(t, state))))


def test_query_path_distances_and_verdicts_are_sound(register):
    """On circuits small enough to simulate exactly, the query path's reported distance is within its
    reported bound of the exact one, and a pass or fail always agrees with the exact comparison."""
    decided = undecided = 0
    for chi in (2, 3, 4):
        register(QueryOnlyMps(chi, name=f"mpsq{chi}"))
    for seed in range(90):
        n = 3 + seed % 8
        chi = 2 + seed % 3
        qc = unitary_random(n, 3 + seed % 4, 5000 + seed, max_operands=2)
        exact = Statevector(qc).data
        other = qc.copy()
        other.ry(0.05 * (1 + seed % 7), seed % n)
        probs = {format(i, f"0{n}b"): float(abs(a) ** 2) for i, a in enumerate(exact) if abs(a) ** 2 > 1e-3}
        total = sum(probs.values())
        probs = {k: v / total for k, v in probs.items()}
        for target, phase_free in ((qc, True), (other, True), (other, False), (probs, True)):
            reference = target if isinstance(target, dict) else Statevector(target).data
            truth = _exact_distance(exact, reference, phase_free)
            atol = (0.02, 0.1, 0.3)[seed % 3]
            result = qassert.assert_state(qc, target, engine=f"mpsq{chi}", atol=atol,
                                          up_to_global_phase=phase_free)
            assert result.details["engine"]["operation"] == "query_state", str(result)
            if result.verdict == "inconclusive" and "could not simulate" in result.summary:
                undecided += 1
                continue
            bound = result.details["distance_error_bound"]
            if phase_free:
                assert abs(result.metrics["trace_distance"] - truth) <= bound + 1e-9, (seed, str(result))
            if result.verdict == "pass":
                assert truth <= atol + 1e-9, (seed, truth, str(result))
                decided += 1
            elif result.verdict == "fail":
                assert truth > atol - 1e-9, (seed, truth, str(result))
                decided += 1
            else:
                assert result.verdict == "inconclusive", str(result)
                undecided += 1
    assert decided >= 100 and undecided >= 10


def test_query_path_statevector_targets_and_ancillas(register):
    register(QueryOnlyMps(64))
    qc = unitary_random(5, 4, 77)
    vector = Statevector(qc).data
    assert qassert.assert_state(qc, vector, engine="mpsq").verdict == "pass"
    assert qassert.assert_state(qc, vector, engine="mpsq", up_to_global_phase=False).verdict == "pass"
    assert qassert.assert_state(qc, np.roll(vector, 1), engine="mpsq").verdict == "fail"
    # a transpiled circuit with ancillas: they are projected out after checking they end in |0>
    logical = ghz_t(3)
    routed = transpile(logical, basis_gates=["cx", "u"], coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]],
                       initial_layout=[4, 2, 0], seed_transpiler=1, optimization_level=1)
    assert routed.num_qubits == 5
    ok = qassert.assert_state(routed, ghz_t_target(3), engine="mpsq")
    assert ok.verdict == "pass", str(ok)
    ancilla = [p for p in range(5) if p not in routed.layout.final_index_layout()][0]
    leaky = routed.copy()
    leaky.x(ancilla)
    bad = qassert.assert_state(leaky, ghz_t_target(3), engine="mpsq")
    assert bad.verdict == "fail" and bad.findings[0].code == "QA108"
    sub = qassert.assert_state(qc, "plus", qubits=[0], engine="mpsq")
    assert sub.verdict == "inconclusive" and "subset" in sub.summary


def test_query_path_rejects_bad_targets_as_input_errors(register):
    register(QueryOnlyMps(8))
    for target in ("nonsense", "bell", {"0101": 1.0}):
        result = qassert.assert_state(ghz_t(3), target, engine="mpsq")
        assert result.verdict == "error" and result.findings[0].code == "QA904"


def test_cross_check_pairs_the_dense_engine_with_mps_when_aer_is_absent(monkeypatch):
    # (`exact` would be preferred to `mps` for this Clifford+T circuit: see tests/test_exact_engine.py)
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer,exact")
    registry.refresh()
    for circuit, verdict in ((ghz_t(5), "pass"), (ghz_t(5, "s"), "fail")):
        result = qassert.assert_state(circuit, ghz_t_target(5), engine="cross-check")
        block = result.details["engine"]["cross_check"]
        assert result.verdict == verdict and block["agree"] is True, str(result)
        assert {m["name"]: m["guarantee"] for m in block["engines"]} == {"statevector": "exact", "mps": "bounded"}
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer")
    registry.refresh()
    for circuit, verdict in ((ghz_t(5), "pass"), (ghz_t(5, "s"), "fail")):
        result = qassert.assert_state(circuit, ghz_t_target(5), engine="cross-check")
        block = result.details["engine"]["cross_check"]
        assert result.verdict == verdict and block["agree"] is True, str(result)
        assert {m["name"]: m["guarantee"] for m in block["engines"]} == {"statevector": "exact", "exact": "proven"}


def test_forced_mps_below_the_dense_limit_uses_a_bounded_dense_vector():
    result = qassert.assert_state(ghz_t(6), ghz_t_target(6), engine="mps")
    info = result.details["engine"]
    assert result.verdict == "pass" and result.confidence == "bounded"
    assert (info["name"], info["operation"]) == ("mps", "statevector")
    assert result.details["method"] == "statevector"


def test_faulty_query_state_is_an_engine_error(register):
    class Broken(QueryState):
        num_qubits = 30

        def norm_squared(self):
            return 1.0

        def overlap(self, other):
            raise RuntimeError("overlap exploded")

        def difference_norm(self, other, coefficient=1.0):
            return float("nan")

        def probabilities(self, outcomes, qubits):
            return [0.5]

        def project_zero(self, qubits, *, drop):
            return self

    class BrokenEngine(MpsEngine):
        def __init__(self):
            super().__init__(name="broken")
            self.capabilities = {QUERY_STATE: Capability(QUERY_STATE, "exact")}

        def query_state(self, prepared):
            return Broken()

    register(BrokenEngine())
    for target in ("ghz", {"0" * 30: 0.5, "1" * 30: 0.5}):
        result = qassert.assert_state(ghz_t(30), target, engine="broken")
        assert result.verdict == "error" and result.findings[0].code == "QA906", str(result)


def test_mps_estimate_declines_what_it_cannot_run():
    engine = engines.get("mps")
    hidden = QuantumCircuit(1)
    hidden.reset(0)
    bad = QuantumCircuit(30)
    bad.h(0)
    bad.append(hidden.to_instruction(), [1])
    assert engine.estimate(_sim.prepare(bad), QUERY_STATE) is None
    assert engine.estimate(_sim.prepare(ghz(25)), STATEVECTOR) is None
    assert engine.estimate(_sim.prepare(ghz(25)), QUERY_STATE) > 0
    assert engine.estimate(object(), QUERY_STATE) is None
    with pytest.raises(EngineUnsupported):
        engine.statevector(_sim.prepare(ghz(2)), initial=np.ones(4) / 2)
    capped = MpsEngine(name="capped", max_bond=1)
    with pytest.raises(EngineUnsupported, match="too entangled"):
        capped.query_state(_sim.prepare(unitary_random(8, 6, 9)))
    result = capped.query_state(_sim.prepare(ghz(4, chain=True)))
    assert isinstance(result, Bounded) and result.error_bound > 0


def test_wide_results_are_deterministic():
    calls = (
        lambda: qassert.assert_state(ghz_t(40), ghz_t_target(40)),
        lambda: qassert.assert_state(ghz_t(40, "s"), {"0" * 40: 0.5, "1" * 40: 0.5}),
    )
    for call in calls:
        assert call().to_json() == call().to_json()


# --------------------------------------------------------------------------- front ends


def test_cli_engine_flag_and_engines_command(capsys):
    from qassert.cli import main

    bell = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'

    def run(*argv):
        code = main(list(argv) + ["--format", "json"])
        return code, json.loads(capsys.readouterr().out)

    code, d = run("state", bell, "--target", "bell", "--engine", "stabilizer")
    assert code == 0 and d["details"]["engine"]["name"] == "stabilizer"
    code, d = run("equiv", bell, bell, "--engine", "qcec")
    assert code == 0 and d["details"]["engine"]["name"] == "qcec"
    code, d = run("trace", bell, "--engine", "cross-check")
    status = d["details"]["engine"]["cross_check"]["status"]
    assert (code, status) in ((0, "run"), (2, "single_engine"))
    code, d = run("state", bell, "--target", "bell", "--engine", "nope")
    assert code == 3 and d["findings"][0]["code"] == "QA904" and "cross-check" in d["summary"]
    code, d = run("engines")
    names = [e["name"] for e in d["details"]["engines"] if e["status"] == "ok"]
    assert code == 0 and names[:4] == ["statevector", "stabilizer", "qcec", "branch"] and "mps" in names
    assert d["details"]["guarantees"] == ["proven", "formal", "exact", "bounded", "heuristic"]
    assert main(["engines", "--format", "text"]) == 0
    text = capsys.readouterr().out
    assert "query_state: bounded" in text and "statevector: exact" in text


def test_mcp_engine_argument_and_info():
    ms = pytest.importorskip("qassert.mcp_server")
    bell = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[2]; h q[0]; cx q[0],q[1];'
    assert ms.assert_state(bell, "bell", engine="stabilizer")["details"]["engine"]["name"] == "stabilizer"
    assert ms.check_equivalence(bell, bell, engine="qcec")["details"]["engine"]["name"] == "qcec"
    assert ms.trace_circuit(bell, engine="statevector")["details"]["engine"]["name"] == "statevector"
    bad = ms.assert_state(bell, "bell", engine="nope")
    assert bad["verdict"] == "error" and bad["findings"][0]["code"] == "QA904"
    info = ms.qassert_info()
    assert set(info["confidence"]) == {"proven", "formal", "exact", "bounded", "heuristic", "none"}
    assert "mps" in [e["name"] for e in info["engines"]]
    json.dumps(info)
    for text in (ms.VERDICTS, ms.INSTRUCTIONS, ms._DESCRIPTIONS["assert_state"]):
        for word in ("proven", "formal", "exact", "bounded", "heuristic"):
            assert word in text


def test_pytest_helpers_take_engine():
    from qassert.pytest_plugin import QAssertHelpers, assert_equiv_ok, assert_state_ok

    assert assert_state_ok(ghz(3), "ghz", engine="stabilizer").details["engine"]["name"] == "stabilizer"
    assert assert_state_ok(ghz_t(40), ghz_t_target(40), engine="mps").confidence == "bounded"
    assert assert_equiv_ok(ghz(3), ghz_padded(3), engine="qcec").details["engine"]["name"] == "qcec"
    with pytest.raises(AssertionError):
        assert_state_ok(ghz(3), "ghz", engine="qcec")  # QA906: not an engine for states
    helpers = QAssertHelpers()
    assert helpers.trace(ghz(2), engine="statevector").details["engine"]["name"] == "statevector"
    assert helpers.state(ghz(2), "bell", engine="mps").details["engine"]["name"] == "mps"
    assert helpers.equiv(ghz(2), ghz(2), engine="cross-check").verdict == "pass"
    worker = assert_state_ok(ghz_t(40), ghz_t_target(40), engine="mps", timeout=120)
    assert worker.details["engine"]["name"] == "mps"


def test_auto_budget_from_the_environment(monkeypatch):
    monkeypatch.setattr(select, "AUTO_BUDGET", None)
    monkeypatch.setenv("QASSERT_AUTO_BUDGET", "10")
    result = qassert.assert_state(ghz(3), "ghz")
    assert result.verdict == "inconclusive"
    assert all("over the budget" in r["reason"] for r in result.details["engine"]["selection"]["rejected"])
    for ignored in ("", "zero", "-1", "inf", "nan"):
        monkeypatch.setenv("QASSERT_AUTO_BUDGET", ignored)
        assert select.auto_budget() is None
    monkeypatch.setenv("QASSERT_AUTO_BUDGET", "1e3")
    assert select.auto_budget() == 1000.0
    monkeypatch.setattr(select, "AUTO_BUDGET", 34.0)  # the module setting wins
    assert select.auto_budget() == 34.0


def test_auto_min_qubits_hides_an_engine_from_auto_only(register):
    class Late(MpsEngine):
        def __init__(self):
            super().__init__(name="late")
            self.capabilities = {STATEVECTOR: Capability(STATEVECTOR, "exact", "any", 24, auto_min_qubits=5)}

        def statevector(self, prepared, initial=None):
            return _sim.simulate(prepared)

    register(Late())
    auto = qassert.assert_state(ghz(3), "ghz").details["engine"]
    assert "late" not in [c["name"] for c in auto["selection"]["candidates"]]
    assert "late" not in [r["name"] for r in auto["selection"].get("rejected", [])]
    assert qassert.assert_state(ghz(3), "ghz", engine="late").details["engine"]["name"] == "late"
    wider = qassert.assert_state(ghz(6), "ghz").details["engine"]
    assert "late" in [c["name"] for c in wider["selection"]["candidates"]]
    with pytest.raises(ValueError):
        Capability(STATEVECTOR, "exact", auto_min_qubits=-1)


def test_equivalence_summaries_name_the_engine_that_decided(register):
    from qassert.engines.base import EQUIVALENCE, Engine, EquivalenceOutcome

    class Other(Engine):
        name = "othereq"
        version = "1"
        implementation = "other-eq"
        capabilities = {EQUIVALENCE: Capability(EQUIVALENCE, "formal")}

        def estimate(self, circuit, operation, *, num_qubits=None):
            return 1.0 if operation == EQUIVALENCE and isinstance(circuit, _sim.Prepared) else None

        def equivalence(self, a, b, *, atol, timeout, tolerance_factor=1.0):
            return EquivalenceOutcome("equivalent")

    register(Other())
    mine = qassert.equiv(ghz(14), ghz_padded(14), engine="othereq")
    assert mine.verdict == "pass" and "(engine 'othereq')" in mine.summary and "QCEC" not in mine.summary
    assert mine.details["equivalence_outcome"].startswith("equivalent")
    assert not any(key.startswith("qcec_") for key in mine.details)
    qcec = qassert.equiv(ghz(14), ghz_padded(14), engine="qcec")
    assert qcec.verdict == "pass" and "(QCEC)" in qcec.summary
    assert "qcec_outcome" in qcec.details and "qcec_tolerance" in qcec.details
