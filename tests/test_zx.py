"""ZX rewrite proofs: qucert 1.2, evidence ``zx-rewrite`` (docs/certificates.md part III), engine ``zx``.
(The rule ``pp`` of qucert 1.3, part IV, is in ``tests/test_zx13.py``.)

* the translation of section 31 against ``Operator``, for every gate of the vocabulary and for circuits;
* every rule of section 32 against numpy on random small diagrams: the map before a step is the stated
  non-zero factor times the map after it (``tests/zxref.py``);
* ``qassert.core._zx`` against a second implementation written from the text of the specification
  (``tests/zxspec.py``): diagrams, vertex numbers, steps, work and results;
* the search: circuits against optimised, rearranged and decomposed versions of themselves, hundreds of
  qubits wide; pairs that are not equivalent are never proven;
* certificates: the examples, tampered and hostile files, the limits;
* the engine: forced, in ``auto`` (only where nothing else decides), in a cross-check.

Every certificate built here is checked by the reference checker ``qassert.core._zxcheck`` and replayed
by ``tests/zxspec.py``; by the independent checker ``qucert`` as well when the installed one reads
version 1.2.
"""

from __future__ import annotations

import cmath
import copy
import itertools
import json
import math
import os
import random
import sys
import time
from fractions import Fraction as F
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from qiskit import QuantumCircuit, qasm2, transpile
from qiskit.circuit.library import (
    CUGate, GlobalPhaseGate, HGate, PhaseGate, RGate, RXGate, RYGate, RZGate, RZZGate, SdgGate, SGate, SwapGate,
    SXdgGate, SXGate, TdgGate, TGate, UGate, XGate, YGate, ZGate, iSwapGate,
)
from qiskit.quantum_info import Operator

import qassert
import qassert.engines as engines
from qassert import certificate as fmt
from qassert.certificate import Request
from qassert.core import _cert11, _zx, _zxcheck, _zxprove
from qassert.engines import registry
from qassert.engines.base import EQUIVALENCE_PROOF, EquivalenceClaim

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zxref  # noqa: E402
import zxspec  # noqa: E402

pytestmark = pytest.mark.bundled_engines

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs" / "examples" / "v1.2"
DATA = ROOT / "tests" / "data" / "zx"
SCHEMA = json.loads((ROOT / "schemas" / "qucert-v1.2.schema.json").read_text(encoding="utf-8"))
SCHEMA_13 = json.loads((ROOT / "schemas" / "qucert-v1.3.schema.json").read_text(encoding="utf-8"))

if os.environ.get("QUCERT_SRC"):
    sys.path.insert(0, os.environ["QUCERT_SRC"])
try:
    import qucert
except ImportError:  # the checker is a separate package
    qucert = None

CHECKED = {"reference": 0, "spec": 0, "qucert": 0}


# --------------------------------------------------------------------------- helpers


def rehash(certificate):
    for circuit in certificate["circuits"].values():
        circuit["sha256"] = fmt.sha256({"gates": circuit["gates"], "num_qubits": circuit["num_qubits"]})
    certificate.pop("sha256", None)
    certificate["sha256"] = fmt.sha256(certificate)
    return certificate


def spec_result(certificate):
    """Section 33 by the second implementation (the claim and the file are taken as well formed)."""
    a, b = certificate["circuits"]["a"], certificate["circuits"]["b"]
    claim = certificate["claim"]
    atol = F(fmt.integer_value(claim["atol"][0]), fmt.integer_value(claim["atol"][1]))
    delta = fmt.shift_bound(a["gates"]) + fmt.shift_bound(b["gates"])
    tau = atol if claim["scope"] == "interpreted" else atol - delta
    minor = int(certificate["qucert_version"].split(".")[1])  # (41: the rule `pp` is of minor version 3)
    return zxspec.check(a["num_qubits"], a["gates"], b["gates"], certificate["evidence"]["steps"], tau, minor=minor)


def uses_pp(certificate) -> bool:
    return any(step[0] == "pp" for step in certificate["evidence"]["steps"])


def assert_valid(certificate):
    """The certificate is one a checker accepts: the reference checker, the second implementation, the
    schema, and ``qucert`` when it reads the version of the file."""
    jsonschema.Draft202012Validator(SCHEMA_13).validate(certificate)
    if uses_pp(certificate):  # a 1.3 file: the schema of 1.2 does not have the rule
        assert certificate["qucert_version"] == "1.3" and "zx-pp" in certificate["requires"]
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(SCHEMA).validate(certificate)
    else:
        assert "zx-pp" not in certificate["requires"]
        jsonschema.Draft202012Validator(SCHEMA).validate(certificate)
    result = _zxcheck.check_bytes(fmt.dumps(certificate).encode("utf-8"))
    assert result.status == "valid", (result.status, result.reason, result.message)
    CHECKED["reference"] += 1
    status, code, work = spec_result(certificate)
    assert (status, code) == ("valid", None) and work == result.report["work"]
    CHECKED["spec"] += 1
    if qucert is not None:
        report = qucert.check(certificate)
        if report.status == "unsupported" and getattr(report, "reason", None) == "feature":
            return result  # a checker for an older version: the file is not for it (29.1, 39.1)
        assert report.status == "valid", (report.status, getattr(report, "reason", None))
        CHECKED["qucert"] += 1
        if uses_pp(certificate):  # a 1.3 file that the independent checker decided
            CHECKED["qucert-pp"] = CHECKED.get("qucert-pp", 0) + 1
    return result


def proven(a, b, **kw):
    """``equiv(a, b, engine="zx")`` proves a pass, with a valid certificate."""
    result = qassert.equiv(a, b, engine="zx", certificate=True, **kw)
    assert result.verdict == "pass" and result.confidence == "proven", result.summary
    assert result.details["engine"]["name"] == "zx" and result.details["proof"]["evidence"] == "zx-rewrite"
    info = result.details["certificate"]
    certificate = result.certificate
    version = "1.3" if uses_pp(certificate) else "1.2"  # (43: 1.3 only for a derivation with the rule `pp`)
    assert info["emitted"] and info["version"] == version and info["evidence"] == "zx-rewrite", info
    assert certificate["qucert_version"] == version and "zx-rewrite" in certificate["requires"]
    assert result.details["proof"]["format"] == f"qucert {version}"
    checked = assert_valid(certificate)
    assert checked.report["work"] == result.details["proof"]["work"]
    assert checked.report["steps"] == result.details["proof"]["steps"] == len(certificate["evidence"]["steps"])
    return result


def undecided(a, b, **kw):
    result = qassert.equiv(a, b, engine="zx", **kw)
    assert result.verdict == "inconclusive" and result.confidence == "none", result.summary
    return result


def same_up_to_phase(a, b) -> bool:
    return zxref.proportional(Operator(a).data, Operator(b).data) is not None


def clifford_t(rng, n, gates, t=0.2):
    qc = QuantumCircuit(n)
    for _ in range(gates):
        r = rng.random()
        q = rng.randrange(n)
        if r < t:
            (qc.t if rng.random() < 0.5 else qc.tdg)(q)
        elif r < t + 0.2:
            qc.h(q)
        elif r < t + 0.3:
            qc.s(q)
        elif n > 1:
            p = rng.randrange(n - 1)
            p += p >= q
            (qc.cx if rng.random() < 0.7 else qc.cz)(q, p)
    return qc


def rearranged(rng, qc, rounds):
    """``qc`` rewritten by ``rounds`` exact identities: inverse pairs inserted, ``cz = h cx h``, the direction
    of a ``cx`` turned with four ``h``, ``s = t t``, ``z = s s``, ``t = s tdg``, and gates on different
    qubits exchanged. Equal to ``qc`` exactly, by construction (no optimiser is involved)."""
    n = qc.num_qubits
    ops = [(inst.operation.name, [qc.find_bit(q).index for q in inst.qubits]) for inst in qc.data]
    for _ in range(rounds):
        i = rng.randrange(len(ops) + 1)
        kind = rng.randrange(6)
        if kind == 0:
            q = [rng.randrange(n)]
            first, second = rng.choice([("h", "h"), ("s", "sdg"), ("t", "tdg"), ("x", "x"), ("tdg", "t")])
            ops[i:i] = [(first, q), (second, q)]
        elif kind == 1 and n > 1:
            q = rng.sample(range(n), 2)
            name = rng.choice(["cx", "cz"])
            ops[i:i] = [(name, q), (name, q)]
        elif i < len(ops):
            name, q = ops[i]
            if kind == 2 and name == "cz":
                ops[i:i + 1] = [("h", [q[1]]), ("cx", q), ("h", [q[1]])]
            elif kind == 2 and name == "cx":
                ops[i:i + 1] = [("h", [q[0]]), ("h", [q[1]]), ("cx", [q[1], q[0]]), ("h", [q[0]]), ("h", [q[1]])]
            elif kind == 3 and name in ("s", "z", "t"):
                ops[i:i + 1] = {"s": [("t", q), ("t", q)], "z": [("s", q), ("s", q)],
                                "t": [("s", q), ("tdg", q)]}[name]
            elif i + 1 < len(ops) and not set(q) & set(ops[i + 1][1]):
                ops[i], ops[i + 1] = ops[i + 1], ops[i]
    out = QuantumCircuit(n)
    for name, q in ops:
        getattr(out, name)(*q)
    return out


ANGLES = [0.3, -1.7, math.pi / 4, math.pi / 2, math.pi, 2 * math.pi, 3 * math.pi, 0.0, 5.123, -math.pi / 8, 1e-3]


def any_circuit(rng, n, gates):
    """Every gate of the vocabulary, some under controls."""
    qc = QuantumCircuit(n)
    plain = [XGate, YGate, ZGate, HGate, SGate, SdgGate, TGate, TdgGate, SXGate, SXdgGate]
    angled = [(PhaseGate, 1), (RZGate, 1), (RXGate, 1), (RYGate, 1), (RGate, 2), (UGate, 3)]
    for _ in range(gates):
        kind = rng.randrange(8)
        if kind == 0 and n >= 2:
            op = rng.choice([SwapGate(), iSwapGate(), RZZGate(rng.choice(ANGLES))])
        elif kind == 1:
            cls, count = rng.choice(angled)
            op = cls(*[rng.choice(ANGLES) for _ in range(count)])
        elif kind == 2:
            op = GlobalPhaseGate(rng.choice(ANGLES))
        else:
            op = rng.choice(plain)()
        controls = rng.choice([0, 0, 0, 1, 1, 2])
        if op.num_qubits + controls > n:
            controls = max(0, n - op.num_qubits)
        if controls:
            op = op.control(controls, ctrl_state=rng.randrange(2**controls), annotated=False)
        if op.num_qubits:
            qc.append(op, rng.sample(range(n), op.num_qubits))
        else:
            qc.append(op, [])
    return qc


def lowered(qc):
    return _cert11.lower(qc, "the circuit")


# --------------------------------------------------------------------------- the translation (section 31)

PLAIN_GATES = [XGate, YGate, ZGate, HGate, SGate, SdgGate, TGate, TdgGate, SXGate, SXdgGate, SwapGate, iSwapGate]
ANGLED_GATES = [(PhaseGate, 1), (RZGate, 1), (RXGate, 1), (RYGate, 1), (RZZGate, 1), (RGate, 2), (UGate, 3),
                (GlobalPhaseGate, 1)]


def _gate_cases():
    rng = random.Random(31)
    for controls in (0, 1, 2):
        states = [None] if controls == 0 else range(2**controls)
        for cls in PLAIN_GATES:
            for state in states:
                yield cls.__name__, cls(), controls, state
        for cls, count in ANGLED_GATES:
            for trial in range(3):
                values = [rng.choice(ANGLES) for _ in range(count)]
                for state in ([None] if controls == 0 else [2**controls - 1, 0, 1][:controls + 1]):
                    yield f"{cls.__name__}{values}", cls(*values), controls, state
    yield "CUGate", CUGate(0.3, 1.1, -0.4, 0.7), 0, None
    yield "CUGate", CUGate(math.pi / 2, 0.0, math.pi, 0.0), 1, 1
    for cls in (XGate, ZGate, HGate, SwapGate, PhaseGate):  # more controls: up to six qubits in a product
        gate = cls(0.3) if cls is PhaseGate else cls()
        for controls in (3, 4):
            yield cls.__name__, gate, controls, 2**controls - 1 if controls == 3 else 5


@pytest.mark.parametrize("name,gate,controls,state", list(_gate_cases()),
                         ids=lambda v: v if isinstance(v, str) else None)
def test_translation_of_every_gate_is_the_gate_up_to_a_factor(name, gate, controls, state):
    op = gate if controls == 0 else gate.control(controls, ctrl_state=state, annotated=False)
    n = max(op.num_qubits, 1)
    rng = random.Random(f"{name}-{controls}-{state}")
    qubits = rng.sample(range(n), op.num_qubits)
    qc = QuantumCircuit(n)
    qc.append(op, qubits)
    width, gates = lowered(qc)
    diagram = _zx.translate(width, gates)
    assert zxref.proportional(zxref.matrix(diagram), Operator(qc).data) is not None
    # the gate list is the one the certificate holds: the same holds for the circuit it denotes
    assert zxref.proportional(zxref.matrix(diagram), Operator(_cert11.to_qiskit(width, gates)).data) is not None
    # and the second implementation builds the same diagram, vertex for vertex
    assert zxspec.translate(width, gates, []).state() == _state(diagram)


def _state(diagram):
    assert diagram.size == len(diagram.edges())  # the count of edges that section 34 limits is kept exactly
    return (diagram.n, diagram.next, dict(diagram.phase), diagram.edges(), diagram.work)


@pytest.mark.parametrize("seed", range(40))
def test_translation_of_circuits(seed):
    rng = random.Random(seed)
    n = rng.randint(1, 4)
    qc = any_circuit(rng, n, rng.randint(1, 9))
    width, gates = lowered(qc)
    diagram = _zx.translate(width, gates)
    assert zxref.proportional(zxref.matrix(diagram), Operator(qc).data) is not None
    assert zxspec.translate(width, gates, []).state() == _state(diagram)


@pytest.mark.parametrize("seed", range(30))
def test_the_diagram_of_a_claim_is_a_then_the_inverse_of_b(seed):
    rng = random.Random(1000 + seed)
    n = rng.randint(1, 3)
    a, b = any_circuit(rng, n, rng.randint(0, 6)), any_circuit(rng, n, rng.randint(0, 6))
    (_, ga), (_, gb) = lowered(a), lowered(b)
    diagram = _zx.translate(n, _zx.composed(ga, gb))
    expected = Operator(b).data.conj().T @ Operator(a).data
    assert zxref.proportional(zxref.matrix(diagram), expected) is not None
    assert zxspec.translate(n, ga, gb).state() == _state(diagram)


def test_translation_numbers_vertices_as_the_specification_says():
    """The third and fourth examples of section 36, vertex by vertex."""
    cx = lambda c, t: {"g": "x", "q": [t], "c": [[c, 1]]}  # noqa: E731
    d = _zx.translate(2, [cx(0, 1), cx(1, 0), cx(0, 1), {"g": "swap", "q": [0, 1]}])
    assert d.next == 10 and d.work == 14 and all(p == _zx.ZERO for p in d.phase.values())
    assert d.edges() == [(0, 4, 0), (1, 5, 1), (2, 9, 1), (3, 8, 0), (4, 5, 1), (4, 7, 1), (5, 6, 1), (6, 7, 1),
                         (6, 9, 1), (7, 8, 1), (8, 9, 1)]
    theta = {"rad": [5404319552844595, "18014398509481984"]}
    minus = {"rad": [-5404319552844595, "18014398509481984"]}
    d = _zx.translate(2, [{"g": "rzz", "q": [0, 1], "a": [theta]}, cx(0, 1), {"g": "rz", "q": [1], "a": [minus]},
                          cx(0, 1)])
    th = F(5404319552844595, 2**54)
    assert d.work == 15 and d.phase[7] == (th, 0) and d.phase[9] == (-th, 0) and d.phase[6] == _zx.ZERO
    assert d.edges() == [(0, 4, 0), (1, 5, 0), (2, 4, 0), (3, 10, 1), (4, 6, 1), (4, 8, 1), (4, 10, 1), (5, 6, 1),
                         (5, 8, 1), (6, 7, 1), (8, 9, 1), (9, 10, 1)]
    # a Toffoli gate: three Z, three gadgets on pairs, one on the triple, between two Hadamards
    d = _zx.translate(3, [{"g": "x", "q": [2], "c": [[0, 1], [1, 1]]}])
    quarter, back = (0, F(1, 4)), (0, F(7, 4))
    # (in the order of 31.2: wire 0, wire 1, the pair {0, 1}, wire 2, {0, 2}, {1, 2}, {0, 1, 2})
    assert [d.phase[v] for v in (6, 7, 10)] == [quarter] * 3  # the spiders of the three wires
    assert {v: d.phase[v] for v in (9, 12, 14, 16)} == {9: back, 12: back, 14: back, 16: quarter}  # the leaves
    assert all(d.phase[h] == _zx.ZERO and d.adj[h] >= {h + 1} for h in (8, 11, 13, 15))  # their hubs
    assert d.adj[15] == {6, 7, 10, 16} and d.adj[11] == {6, 10, 12}
    assert d.bnd[2] == (10, 1) and d.bnd[5] == (10, 1) and d.bnd[0] == (6, 0)
    assert d.work == 6 + 1 + (1 + 1 + 4 + 1 + 4 + 4 + 5) + 1


def test_angle_values_are_scaled_before_they_are_reduced():
    """``rz(2 pi)`` is ``-1``: under a control it is a ``z`` on the control (30.2)."""
    qc = QuantumCircuit(2)
    qc.crz(2 * math.pi, 0, 1)
    width, gates = lowered(qc)
    assert gates[0]["a"][0][:2] == [2, 0]
    diagram = _zx.translate(width, gates)
    assert zxref.proportional(zxref.matrix(diagram), np.diag([1, -1, 1, -1])) is not None
    z = QuantumCircuit(2)
    z.z(0)
    proven(qc, z)


def test_gates_beyond_six_qubits_per_product_are_outside_the_gate_set():
    assert _zx.factors({"g": "x", "q": [5], "c": [[q, 1] for q in range(5)]}) == 6
    _zx.translate(6, [{"g": "x", "q": [5], "c": [[q, 1] for q in range(5)]}])
    for gate in ({"g": "x", "q": [6], "c": [[q, 1] for q in range(6)]},
                 {"g": "swap", "q": [5, 6], "c": [[q, 1] for q in range(5)]},
                 {"g": "gphase", "q": [], "c": [[q, 1] for q in range(7)], "a": [[1, 2]]}):
        assert _zx.factors(gate) == 7
        with pytest.raises(_zx.GateSet):
            _zx.translate(7, [gate])
        with pytest.raises(zxspec.Invalid, match="gate_set"):
            zxspec.translate(7, [gate], [])
    qc = QuantumCircuit(7)
    qc.mcx(list(range(6)), 6)
    result = qassert.equiv(qc, qc.copy(), engine="zx")
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA906"]
    assert "more than 6 qubits" in result.summary


# --------------------------------------------------------------------------- the rules (section 32)

PHASES = [(F(0), F(0)), (F(0), F(1)), (F(0), F(1, 2)), (F(0), F(3, 2)), (F(0), F(1, 4)), (F(0), F(7, 4)),
          (F(3, 10), F(0)), (F(-3, 10), F(1, 2)), (F(0), F(1, 8))]


def random_diagram(rng, gadgets=0):
    n = rng.choice([0, 1, 1, 2])
    d = _zx.Diagram(n)
    vs = [d._new(rng.choice(PHASES[:4]) if rng.random() < 0.6 else rng.choice(PHASES))
          for _ in range(rng.randint(1, 6))]
    p = rng.choice([0.2, 0.4, 0.7])
    for a, b in itertools.combinations(vs, 2):
        if rng.random() < p:
            d._toggle(a, b)
    for _ in range(gadgets):
        targets = rng.sample(vs, rng.randint(0, min(3, len(vs))))
        for _ in range(rng.choice([1, 2])):
            hub = d._new(rng.choice(PHASES[:2]) if rng.random() < 0.3 else _zx.ZERO)
            leaf = d._new(rng.choice(PHASES))
            d._toggle(hub, leaf)
            for t in targets:
                d._toggle(hub, t)
    bs = list(range(2 * n))
    rng.shuffle(bs)
    while bs:
        b = bs.pop()
        if bs and rng.random() < 0.1:
            c, kind = bs.pop(), rng.randint(0, 1)
            d.bnd[b], d.bnd[c] = (c, kind), (b, kind)
            d.size += 1
        else:
            d._attach(b, rng.choice(vs), rng.randint(0, 1))
    return d


def candidate_steps(d, rng=None):
    vs = sorted(d.phase)
    for v in vs:
        yield ["id", v]
        yield ["lc", v]
        yield ["neg", v]
        yield ["copy", v]
        around = sorted(d.adj[v]) + sorted(d.ends.get(v, {}))
        for size in range(min(2, len(around)) + 1):
            for subset in itertools.combinations(around, size):
                for flag in (0, 1):
                    if rng is None or rng.random() < 0.2:
                        yield ["unfuse", v, sorted(subset), flag]
    for u in vs:
        for v in vs:
            if u != v:
                yield ["pivot", u, v]
                yield ["gf", u, v]


def stated_factor(d, step):
    """The factor ``c`` of section 32 for ``step`` on ``d`` (before the step)."""
    name, root2 = step[0], math.sqrt(2)
    if name == "id":
        v = step[1]
        if d.ends.get(v):
            return 1.0
        a, b = sorted(d.adj[v])
        return 0.5 ** len((d.adj[a] & d.adj[b]) - {v}) * root2 ** -(1 if b in d.adj[a] else 0)
    if name == "lc":
        u = step[1]
        around = d.adj[u]
        k = len(around)
        m = sum(1 for x in around for y in around if x < y and y in d.adj[x])
        sign = 1 if d.phase[u][1] == F(1, 2) else -1
        return cmath.exp(1j * sign * math.pi / 4) * 2.0 ** ((k - 1) * (k - 2) / 4 - m)
    if name == "pivot":
        u, v = step[1], step[2]
        C = d.adj[u] & d.adj[v]
        A, B = d.adj[u] - C - {v}, d.adj[v] - C - {u}
        m = sum(1 for X, Y in ((A, B), (A, C), (B, C)) for x in X for y in Y if y in d.adj[x])
        a, b, c = len(A), len(B), len(C)
        sign = -1 if d.phase[u][1] == 1 and d.phase[v][1] == 1 else 1
        return sign * 2.0 ** ((a * b + a * c + b * c - a - b - 2 * c + 1) / 2 - m)
    if name == "unfuse":
        return 1.0
    hub = next(iter(d.adj[step[1]]))
    k = len(d.adj[hub]) - 1
    if name == "gf":
        return root2 ** (1 - k)
    if name == "neg":
        return cmath.exp(1j * zxref.angle(d.phase[step[1]]))
    a = int(d.phase[step[1]][1])
    return root2 ** (1 - k) * cmath.exp(1j * a * zxref.angle(d.phase[hub]))


def spec_copy(d):
    """The diagram ``d`` of ``_zx`` as a diagram of the second implementation."""
    other = zxspec.Diagram(d.n)
    other.next, other.work = d.next, d.work
    other.phase = dict(d.phase)
    for a, b, kind in d.edges():
        other.edge[frozenset((a, b))] = kind
    return other


def test_every_rule_keeps_the_map_up_to_its_stated_factor():
    rng = random.Random(32)
    applied = dict.fromkeys(_zx.RULES_1_2, 0)  # (the rule `pp` of format 1.3: tests/test_zx13.py)
    zero_maps = 0
    for trial in range(700):
        d = random_diagram(rng, gadgets=rng.choice([0, 0, 1, 2]))
        before = zxref.tensor(d)
        is_zero = np.linalg.norm(before) < 1e-9
        zero_maps += is_zero
        for step in candidate_steps(d, rng):
            after, mirror = d.copy(), spec_copy(d)
            try:
                after.apply(step)
            except _zx.BadStep:
                with pytest.raises(zxspec.Invalid, match="rewrite_step"):  # the text rejects it too
                    zxspec.apply(mirror, step)
                continue
            zxspec.apply(mirror, step)
            assert mirror.state() == _state(after), step  # the same diagram, the same work
            applied[step[0]] += 1
            value = zxref.tensor(after)
            if is_zero:  # (a map that is zero stays zero: no step makes something of nothing)
                assert np.linalg.norm(value) < 1e-9
                continue
            c = stated_factor(d, step)
            assert abs(c) > 1e-6
            assert np.allclose(before, c * value, atol=1e-9), (step, c)
            # the properties (G1) to (G3) of 30.1 hold by construction of the data structure; the degree
            # of every boundary vertex is 1
            assert all(v >= 0 for v, _ in after.bnd)
    assert all(count >= 200 for count in applied.values()), applied
    assert zero_maps > 0  # (random diagrams, unlike those of circuits, can be the zero map)


def test_no_rule_applies_to_a_spider_that_is_the_number_zero():
    """A spider with phase pi and no neighbour has the value ``1 + e^(i pi) = 0``. No step removes it."""
    d = _zx.Diagram(1)
    d.bnd[0], d.bnd[1] = (1, 0), (0, 0)
    d.size = 1
    lone = d._new(_zx.PI)
    assert np.linalg.norm(zxref.tensor(d)) < 1e-12
    for step in candidate_steps(d):
        after = d.copy()
        if step[0] == "unfuse":  # (applies to any spider, and removes nothing: the map stays zero)
            after.apply(step)
            assert np.linalg.norm(zxref.tensor(after)) < 1e-12 and not after.is_identity()
            assert _zx.PI in after.phase.values()  # (the phase pi is still there, on one spider or another)
            continue
        with pytest.raises(_zx.BadStep):
            after.apply(step)
    assert not d.is_identity() and lone in d.phase
    # with phase pi/2 it is the number 1 + i, and lc removes it
    d.phase[lone] = (F(0), F(1, 2))
    d.apply(["lc", lone])
    assert d.is_identity()


@pytest.mark.parametrize("seed", range(25))
def test_random_derivations_agree_with_the_second_implementation(seed):
    """Random applicable and inapplicable steps on circuit diagrams: the same diagrams, work and refusals."""
    rng = random.Random(2000 + seed)
    n = rng.randint(1, 3)
    (_, ga), (_, gb) = lowered(any_circuit(rng, n, rng.randint(2, 8))), lowered(any_circuit(rng, n, rng.randint(0, 4)))
    d = _zx.translate(n, _zx.composed(ga, gb))
    mirror = zxspec.translate(n, ga, gb)
    start = zxref.matrix(d)
    for _ in range(25):
        options = list(candidate_steps(d, rng))
        options += [["id", d.next + 3], ["lc", 0], ["pivot", 1, 2], ["copy", 2 * n - 1]]
        step = rng.choice(options)
        try:
            d.apply(step)
        except _zx.BadStep:
            with pytest.raises(zxspec.Invalid, match="rewrite_step"):
                zxspec.apply(mirror, step)
            continue
        zxspec.apply(mirror, step)
        assert mirror.state() == _state(d), step
    if len(d.phase) <= 14:
        assert zxref.proportional(zxref.matrix(d), start) is not None


# --------------------------------------------------------------------------- the search


def test_small_identities():
    def circuit(n, build):
        qc = QuantumCircuit(n)
        build(qc)
        return qc

    pairs = [
        (circuit(1, lambda q: (q.h(0), q.t(0), q.h(0))), circuit(1, lambda q: q.rx(math.pi / 4, 0))),
        (circuit(1, lambda q: (q.h(0), q.s(0), q.h(0))), circuit(1, lambda q: (q.sdg(0), q.h(0), q.sdg(0)))),
        (circuit(1, lambda q: (q.h(0), q.x(0), q.h(0))), circuit(1, lambda q: q.z(0))),
        (circuit(1, lambda q: (q.t(0), q.t(0))), circuit(1, lambda q: q.s(0))),
        (circuit(1, lambda q: q.y(0)), circuit(1, lambda q: (q.z(0), q.x(0)))),
        (circuit(2, lambda q: (q.cx(0, 1), q.cx(1, 0), q.cx(0, 1))), circuit(2, lambda q: q.swap(0, 1))),
        (circuit(2, lambda q: q.cz(0, 1)), circuit(2, lambda q: (q.h(1), q.cx(0, 1), q.h(1)))),
        (circuit(2, lambda q: q.cx(0, 1)), circuit(2, lambda q: (q.h(0), q.h(1), q.cx(1, 0), q.h(0), q.h(1)))),
        (circuit(2, lambda q: q.rzz(0.3, 0, 1)), circuit(2, lambda q: (q.cx(0, 1), q.rz(0.3, 1), q.cx(0, 1)))),
        (circuit(2, lambda q: q.iswap(0, 1)), circuit(2, lambda q: (q.s(0), q.s(1), q.h(0), q.cx(0, 1), q.cx(1, 0),
                                                                    q.h(1)))),
        (circuit(2, lambda q: q.cp(0.7, 0, 1)), circuit(2, lambda q: (q.p(0.35, 0), q.cx(0, 1), q.p(-0.35, 1),
                                                                      q.cx(0, 1), q.p(0.35, 1)))),
        (circuit(2, lambda q: q.ch(0, 1)), circuit(2, lambda q: (q.ry(-math.pi / 4, 1), q.cz(0, 1),
                                                                 q.ry(math.pi / 4, 1)))),
        (circuit(3, lambda q: q.ccx(0, 1, 2)), circuit(3, lambda q: (q.h(2), q.ccz(0, 1, 2), q.h(2)))),
        (circuit(3, lambda q: q.cswap(0, 1, 2)), circuit(3, lambda q: (q.cx(2, 1), q.ccx(0, 1, 2), q.cx(2, 1)))),
        (circuit(3, lambda q: q.ccx(0, 1, 2)), QuantumCircuit(3).compose(circuit(3, lambda q: q.ccx(0, 1, 2))
                                                                         .decompose())),
        (circuit(3, lambda q: None), circuit(3, lambda q: (q.h(1), q.h(1)))),
    ]
    for a, b in pairs:
        if a.num_qubits:
            assert same_up_to_phase(a, b)
        proven(a, b)
        proven(b, a)


def test_the_proof_is_up_to_a_global_phase_and_says_so():
    a = QuantumCircuit(2)
    a.h(0)
    a.t(0)
    a.cx(0, 1)
    b = a.copy()
    b.global_phase = 1.234
    result = proven(a, b)
    assert "up to a global phase (1.234 rad)" in result.summary and [f.code for f in result.findings] == ["QA204"]
    assert result.details["global_phase_radians"] == pytest.approx(1.234)
    # the phase itself is not what a derivation holds: the engine declines the claim
    strict = qassert.equiv(a, b, engine="zx", up_to_global_phase=False)
    assert strict.verdict == "error" and [f.code for f in strict.findings] == ["QA906"]
    assert "up to a global phase" in strict.summary
    measured = qassert.equiv(a, b, engine="zx", compare="measured")
    assert measured.verdict == "error" and "measured" in measured.summary


@pytest.mark.parametrize("n,gates", [(1, 12), (2, 20), (3, 40), (5, 90), (8, 200), (14, 400)])
def test_clifford_t_rearranged(n, gates):
    rng = random.Random(n * 1000 + gates)
    for trial in range(3):
        a = clifford_t(rng, n, gates)
        b = rearranged(rng, a, 3 * gates)
        assert a.count_ops() != b.count_ops()
        if n <= 5:
            assert same_up_to_phase(a, b)
        proven(a, b)
        proven(b, a)


@pytest.mark.parametrize("index", range(3))
def test_clifford_t_against_qiskit_optimisation(index):
    """Circuits optimised by Qiskit's transpiler at level 3 (stored in ``tests/data/zx``): 5, 12, 40 qubits."""
    a, b = _data(f"qiskit{index}_original"), _data(f"qiskit{index}_level3")
    assert a.count_ops() != b.count_ops()
    if a.num_qubits <= 5:
        assert same_up_to_phase(a, b)
    proven(a, b)


def test_an_optimiser_that_approximates_gives_no_derivation():
    """Qiskit re-synthesises a long single-qubit run of Clifford+T gates approximately (to about 1e-12):
    the result is within any sensible tolerance, and not equal. A rewrite proof is exact, so there is none;
    ``interval`` proves the pair at this width."""
    rng = random.Random(2020)
    for _ in range(12):
        a = clifford_t(rng, 2, 20)
        b = transpile(a, basis_gates=["h", "s", "sdg", "t", "tdg", "cx", "x", "z"], optimization_level=3,
                      seed_transpiler=0)
        if sum(b.count_ops().values()) > 100:
            break
    else:
        pytest.skip("this version of Qiskit did not re-synthesise a run")
    assert same_up_to_phase(a, b)  # (to 1e-8)
    undecided(a, b)
    assert qassert.equiv(a, b, engine="interval").verdict == "pass"


def _data(name):
    return qasm2.loads((DATA / f"{name}.qasm").read_text(encoding="utf-8"))


@pytest.mark.parametrize("index", range(3))
@pytest.mark.parametrize("kind", ["full_reduce", "basic", "full_optimize"])
def test_clifford_t_against_pyzx_optimisation(index, kind):
    """Circuits optimised by PyZX (``full_reduce`` and extraction, ``basic_optimization``, ``full_optimize``),
    stored in ``tests/data/zx``: 5, 8 and 12 qubits."""
    a, b = _data(f"pyzx{index}_original"), _data(f"pyzx{index}_{kind}")
    assert a.count_ops() != b.count_ops()
    if a.num_qubits <= 8:
        assert same_up_to_phase(a, b)
    proven(a, b)


def test_clifford_t_against_pyzx_as_installed():
    zx = pytest.importorskip("pyzx")
    random.seed(7)
    for n, depth in ((4, 60), (9, 160), (20, 400)):
        c = zx.generate.CNOT_HAD_PHASE_circuit(qubits=n, depth=depth, clifford=False)
        g = c.to_graph()
        zx.full_reduce(g)
        outputs = [zx.extract_circuit(g.copy()), zx.basic_optimization(c.to_basic_gates()), zx.full_optimize(c)]
        a = qasm2.loads(c.to_basic_gates().to_qasm())
        for out in outputs:
            proven(a, qasm2.loads(out.to_basic_gates().to_qasm()))


def test_templates_and_decompositions():
    """Circuits with Toffoli and controlled gates against their decompositions; rotations in radians moved
    through the circuit."""
    rng = random.Random(77)
    for trial in range(4):
        n = 6
        a = QuantumCircuit(n)
        for _ in range(12):
            q = rng.sample(range(n), 3)
            kind = rng.randrange(6)
            if kind == 0:
                a.ccx(*q)
            elif kind == 1:
                a.cswap(*q)
            elif kind == 2:
                a.ch(q[0], q[1])
            elif kind == 3:
                a.crz(rng.choice(ANGLES), q[0], q[1])
            elif kind == 4:
                a.cp(rng.choice(ANGLES), q[0], q[1])
            else:
                a.h(q[0])
                a.t(q[1])
        b = a.decompose()
        assert a.count_ops() != b.count_ops()
        proven(a, b)
    # an ansatz with angles that are not multiples of pi: rx = h rz h, rzz = cx rz cx, and commuting gates
    # reordered
    n = 12
    a, b = QuantumCircuit(n), QuantumCircuit(n)
    for layer in range(3):
        angles = [rng.uniform(-3, 3) for _ in range(2 * n)]
        for q in range(n):
            a.rzz(angles[q], q, (q + 1) % n)
        for q in range(n):
            a.rx(angles[n + q], q)
        for q in reversed(range(n)):  # (the rzz of a layer commute)
            b.cx(q, (q + 1) % n)
            b.rz(angles[q], (q + 1) % n)
            b.cx(q, (q + 1) % n)
        for q in range(n):
            b.h(q)
            b.rz(angles[n + q], q)
            b.h(q)
    result = proven(a, b)
    assert "rational-angles" in result.certificate["requires"]


@pytest.mark.parametrize("n,gates", [(120, 500), (300, 1200), (700, 1500)])
def test_wide_circuits(n, gates):
    """Hundreds of qubits: no simulation, and beyond what a tableau or a phase polynomial takes (H and T)."""
    rng = random.Random(n)
    a = clifford_t(rng, n, gates)
    b = rearranged(rng, a, 2 * gates)
    for name in ("tableau", "phasepoly"):
        assert engines.get(name).estimate(EquivalenceClaim(a, b), EQUIVALENCE_PROOF) is None
    result = proven(a, b)
    assert "wide" in result.certificate["requires"]
    assert result.certificate["circuits"]["a"]["num_qubits"] == n
    # a wide circuit with a Toffoli ladder against its decomposition
    c = QuantumCircuit(n)
    for q in range(0, n - 2, 7):
        c.ccx(q, q + 1, q + 2)
        c.rz(0.37, q + 2)
    proven(c, c.decompose())


def test_circuits_that_differ_are_never_proven():
    """One changed gate: the search finds no derivation, whatever it tries (and says nothing else)."""
    rng = random.Random(5)
    found_equivalent = 0
    for trial in range(60):
        n = rng.randint(1, 5)
        a = clifford_t(rng, n, rng.randint(3, 40), t=0.3)
        b = a.copy()
        kind = rng.randrange(4)
        q = rng.randrange(n)
        if kind == 0:
            b.t(q)
        elif kind == 1:
            b.z(q)
        elif kind == 2:
            b.rz(0.37, q)
        else:
            b.h(q)
        result = qassert.equiv(a, b, engine="zx")
        truth = same_up_to_phase(a, b)
        found_equivalent += truth
        if truth:  # (does not happen with these changes; if it did, a proof would be right)
            assert result.verdict in ("pass", "inconclusive")
        else:
            assert result.verdict == "inconclusive" and result.confidence == "none"
            assert "no derivation was found" in result.summary
            assert [f.code for f in result.findings][:1] == ["QA908"]
    assert found_equivalent == 0


def test_every_pass_of_the_engine_is_true_on_random_pairs():
    """Random pairs of small circuits, most of them different: whenever the engine says pass, the operators
    are equal up to a phase."""
    rng = random.Random(6)
    passes = 0
    for trial in range(150):
        n = rng.randint(1, 3)
        a = any_circuit(rng, n, rng.randint(0, 5))
        b = a.copy() if rng.random() < 0.3 else any_circuit(rng, n, rng.randint(0, 5))
        if rng.random() < 0.3:
            b = b.compose(any_circuit(rng, n, 2))
        result = qassert.equiv(a, b, engine="zx")
        assert result.verdict in ("pass", "inconclusive")
        if result.verdict == "pass":
            passes += 1
            assert same_up_to_phase(a, b)
    assert passes >= 30


def test_floats_that_do_not_add_up_have_no_derivation():
    """The proof is exact: 0.1 + 0.2 is not the double 0.3. (That pair is for evidence ``interval``.)"""
    a = QuantumCircuit(1)
    a.rz(0.1, 0)
    a.rz(0.2, 0)
    b = QuantumCircuit(1)
    b.rz(0.3, 0)
    assert 0.1 + 0.2 != 0.3
    undecided(a, b)
    assert qassert.equiv(a, b, engine="interval").verdict == "pass"
    c = QuantumCircuit(1)
    c.rz(0.25, 0)
    c.rz(0.5, 0)
    d = QuantumCircuit(1)
    d.rz(0.75, 0)
    proven(c, d)  # these do


def test_scope_and_tolerance():
    """Angles within 8 ulp of a multiple of pi/2^k are read as that multiple; the derivation is about the
    circuits as read, and the certificate says how far the floats are from them (section 9)."""
    a = QuantumCircuit(2)
    a.rz(math.pi / 4, 0)
    a.cx(0, 1)
    b = QuantumCircuit(2)
    b.t(0)
    b.cx(0, 1)
    result = proven(a, b)
    assert result.details["proof"]["scope"] == "float" and result.certificate["claim"]["scope"] == "float"
    assert 0 < result.details["proof"]["angle_shift_bound"] < 1e-15
    # with a tolerance below the shift the float circuits are not proven equal, the circuits as read are
    tight = proven(a, b, atol=1e-18)
    assert tight.certificate["claim"]["scope"] == "interpreted"
    certificate = copy.deepcopy(tight.certificate)
    certificate["claim"]["scope"] = "float"
    refused = _zxcheck.check(rehash(certificate))
    assert (refused.status, refused.reason) == ("invalid", "not_proven") and refused.report["tau"] < 0
    assert spec_result(certificate)[:2] == ("invalid", "not_proven")


def test_the_search_stops_at_its_work_limit():
    rng = random.Random(9)
    a = clifford_t(rng, 30, 900)
    b = rearranged(rng, a, 1800)
    (_, ga), (_, gb) = lowered(a), lowered(b)
    steps, info = _zxprove.prove(30, ga, gb)
    assert steps is not None and info["work"] > 20000
    short, why = _zxprove.prove(30, ga, gb, budget=info["work"] - 1)
    assert short is None and "work limit" in why["reason"]
    exact, _ = _zxprove.prove(30, ga, gb, budget=info["work"])
    assert exact == steps
    few, why = _zxprove.prove(30, ga, gb, max_steps=10)
    assert few is None and "10 steps" in why["reason"]
    # the checker's side of the same limit (section 34): unsupported, not invalid
    for check_budget, expected in ((info["work"], "valid"), (info["work"] - 1, "unsupported")):
        try:
            identity, _ = _zx.replay(30, ga, gb, steps, check_budget)
            assert identity and expected == "valid"
        except _zx.Over:
            assert expected == "unsupported"
        assert zxspec.check(30, ga, gb, steps, budget=check_budget)[0] == expected


# --------------------------------------------------------------------------- certificates


def _examples(directory):
    return sorted((EXAMPLES / directory).glob("*.json")) if directory else sorted(EXAMPLES.glob("*.json"))


def test_examples_regenerate_byte_for_byte(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("qucert_examples_12", EXAMPLES / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    written = module.generate(tmp_path)
    committed = sorted(EXAMPLES.rglob("*.json"))
    assert sorted(p.relative_to(tmp_path) for p in written) == [p.relative_to(EXAMPLES) for p in committed]
    assert len(committed) == 4 + 12 + 2 + 4
    used = {step[0] for path in _examples("emitted")
            for step in json.loads(path.read_text(encoding="utf-8"))["evidence"]["steps"]}
    assert used == set(_zx.RULES_1_2)  # the emitted examples show every rule of 1.2
    for path in committed:
        assert (tmp_path / path.relative_to(EXAMPLES)).read_bytes() == path.read_bytes(), (
            f"{path.name} differs from what the generator writes now; run python docs/examples/v1.2/generate.py")


@pytest.mark.parametrize("path", _examples("") + _examples("emitted"), ids=lambda p: p.name)
def test_valid_examples_are_proven(path):
    certificate = json.loads(path.read_text(encoding="utf-8"))
    assert certificate["qucert_version"] == "1.2"
    result = assert_valid(certificate)
    assert _zxcheck.check_bytes(path.read_bytes()).status == "valid"
    a, b = certificate["circuits"]["a"], certificate["circuits"]["b"]
    if a["num_qubits"] <= 6:  # and the claim is true
        assert same_up_to_phase(_cert11.to_qiskit(a["num_qubits"], a["gates"]),
                                _cert11.to_qiskit(b["num_qubits"], b["gates"]))
    if path.parent.name == "emitted":
        for circuit in certificate["circuits"].values():
            stem = circuit["source"]["name"]
            assert (EXAMPLES / "emitted" / "sources" / stem).read_text(encoding="utf-8") == circuit["source"]["text"]
    else:
        assert result.report["work"] == {"hth-rx-pass": 9, "hsh-sdg-h-sdg-pass": 14, "cx-cx-cx-swap-pass": 29,
                                         "rzz-cx-rz-cx-pass": 41}[path.stem]  # the numbers of section 36


@pytest.mark.parametrize("path", _examples("invalid") + _examples("unsupported"), ids=lambda p: p.name)
def test_examples_that_must_be_rejected(path):
    certificate = json.loads(path.read_text(encoding="utf-8"))
    status, code = certificate["context"]["description"].split()[-2:]
    assert status == path.parent.name
    result = _zxcheck.check_bytes(path.read_bytes())
    assert (result.status, result.reason) == (status, code), result.message
    if code in ("rewrite_step", "not_proven", "gate_set", "rewrite_rule") or path.stem == "unfuse-unsorted":
        assert spec_result(certificate)[:2] == (status, code)
    if qucert is not None:
        assert qucert.check(certificate).status != "valid"


def test_the_wrong_derivation_of_a_true_claim_has_a_right_one():
    certificate = json.loads((EXAMPLES / "invalid" / "lc-on-boundary-spider.json").read_text(encoding="utf-8"))
    certificate["evidence"]["steps"] = [["lc", 3], ["id", 2], ["id", 4]]
    assert _zxcheck.check(rehash(certificate)).status == "valid"


def test_a_1_1_checker_does_not_accept_or_reject_a_1_2_file():
    """29.1: for a checker of version 1.1 the feature is unknown, which is ``unsupported``."""
    if qucert is None or tuple(int(x) for x in qucert.__version__.split(".")[:2]) >= (0, 2):
        pytest.skip("needs a checker for version 1.1")
    for path in _examples("") + _examples("emitted") + _examples("invalid"):
        report = qucert.check(json.loads(path.read_text(encoding="utf-8")))
        assert report.status == "unsupported", (path.name, report.status)


@pytest.fixture(scope="module")
def toffoli():
    a = QuantumCircuit(3)
    a.ccx(0, 1, 2)
    a.rz(0.3, 2)
    b = a.decompose()
    result = qassert.equiv(a, b, engine="zx", certificate=True)
    assert result.verdict == "pass"
    return result.certificate


def _check(certificate):
    result = _zxcheck.check(certificate)
    return result.status, result.reason


def test_tampered_derivations_are_rejected(toffoli):
    steps = toffoli["evidence"]["steps"]
    assert len(steps) > 12 and {s[0] for s in steps} >= {"id", "pivot", "unfuse", "gf"}

    def with_steps(new):
        certificate = copy.deepcopy(toffoli)
        certificate["evidence"]["steps"] = new
        return rehash(certificate)

    assert _check(with_steps(steps)) == ("valid", None)
    # a step dropped, anywhere: a later step fails or the end is not the identity
    for i in range(len(steps)):
        certificate = with_steps(steps[:i] + steps[i + 1:])
        status, code = _check(certificate)
        assert status == "invalid" and code in ("rewrite_step", "not_proven"), (i, status, code)
        assert spec_result(certificate)[:2] == (status, code)
    # a step repeated: its vertices are gone
    for i in range(len(steps)):
        certificate = with_steps(steps[:i + 1] + [steps[i]] + steps[i + 1:])
        assert _check(certificate) == ("invalid", "rewrite_step")
        assert spec_result(certificate)[:2] == ("invalid", "rewrite_step")
    # a vertex number changed
    rng = random.Random(3)
    rejected = 0
    for trial in range(200):
        new = copy.deepcopy(steps)
        step = rng.choice(new)
        position = rng.randrange(1, len(step))
        if isinstance(step[position], list) or step[0] == "unfuse":
            continue
        step[position] = rng.choice([0, 1, 5, step[position] + 1, step[position] - 1, 10**6, 2**53 - 1])
        certificate = with_steps(new)
        status, code = _check(certificate)
        assert spec_result(certificate)[:2] == (status, code)
        rejected += status == "invalid"
        if status == "valid":  # (the change put back the number that was there)
            assert new == steps
    assert rejected > 150
    # the steps of another certificate, the steps reversed, no steps
    for new in (list(reversed(steps)), [], [["id", 6]], steps + [["id", 6]]):
        status, code = _check(with_steps(new))
        assert status == "invalid" and code in ("rewrite_step", "not_proven")


def test_a_derivation_does_not_carry_over_to_other_circuits(toffoli):
    """The steps prove the claim of their file only: with a changed circuit the same steps do not replay to
    the identity, and the result is never ``valid``."""
    rng = random.Random(4)
    extra = [{"g": "t", "q": [0]}, {"g": "z", "q": [2]}, {"g": "h", "q": [1]}, {"g": "x", "q": [0], "c": [[1, 1]]},
             {"g": "rz", "q": [2], "a": [{"rad": [1, 1024]}]}, {"g": "p", "q": [1], "a": [[1, 3]]}]
    for trial in range(60):
        certificate = copy.deepcopy(toffoli)
        for circuit in certificate["circuits"].values():
            circuit.pop("source", None)
        certificate["requires"] = ["rational-angles", "zx-rewrite"]
        gates = certificate["circuits"][rng.choice("ab")]["gates"]
        kind = rng.randrange(3)
        if kind == 0:
            gates.insert(rng.randrange(len(gates) + 1), rng.choice(extra))
        elif kind == 1 and len(gates) > 1:
            del gates[rng.randrange(len(gates))]
        else:
            i = rng.randrange(len(gates))
            gates[i] = rng.choice(extra)
        a, b = (_cert11.to_qiskit(3, certificate["circuits"][name]["gates"]) for name in "ab")
        certificate["ring_order"] = fmt.ring_order(*[c["gates"] for c in certificate["circuits"].values()])
        status, code = _check(rehash(certificate))
        assert spec_result(certificate)[:2] == (status, code)
        if not same_up_to_phase(a, b):
            assert status == "invalid" and code in ("rewrite_step", "not_proven")


def test_random_derivations_never_prove_a_false_claim():
    """Sequences of applicable steps, chosen at random, for circuits that differ: whatever is reached, it is
    not the identity diagram (every step keeps the map up to a non-zero factor)."""
    rng = random.Random(8)
    for trial in range(40):
        n = rng.randint(1, 2)
        a, b = any_circuit(rng, n, rng.randint(1, 4)), any_circuit(rng, n, rng.randint(0, 3))
        if same_up_to_phase(a, b):
            continue
        (_, ga), (_, gb) = lowered(a), lowered(b)
        d = _zx.translate(n, _zx.composed(ga, gb))
        steps = []
        for _ in range(60):
            options = []
            for step in candidate_steps(d, rng):
                try:
                    d.copy().apply(step)
                except _zx.BadStep:
                    continue
                if step[0] != "unfuse" or rng.random() < 0.1:
                    options.append(step)
            if not options:
                break
            step = rng.choice(options)
            d.apply(step)
            steps.append(step)
            assert not d.is_identity()
        assert zxspec.check(n, ga, gb, steps)[:2] == ("invalid", "not_proven")


def test_malformed_and_unsupported_files(toffoli):
    def changed(edit):
        certificate = copy.deepcopy(toffoli)
        edit(certificate)
        return rehash(certificate)

    def steps(new):
        return changed(lambda c: c["evidence"].__setitem__("steps", new))

    for new, expected in [
        ("id", ("invalid", "malformed")),
        ([["id"]], ("invalid", "malformed")),
        ([["id", 6, 7]], ("invalid", "malformed")),
        ([["id", "6"]], ("invalid", "malformed")),
        ([["id", -1]], ("invalid", "malformed")),
        ([["id", True]], ("invalid", "malformed")),
        ([["id", 2**53]], ("invalid", "malformed")),
        ([[6, "id"]], ("invalid", "malformed")),
        ([[]], ("invalid", "malformed")),
        ([{"rule": "id"}], ("invalid", "malformed")),
        ([["pivot", 6]], ("invalid", "malformed")),
        ([["unfuse", 6, [7, 7], 0]], ("invalid", "malformed")),
        ([["unfuse", 6, [9, 7], 0]], ("invalid", "malformed")),
        ([["unfuse", 6, [], 2]], ("invalid", "malformed")),
        ([["unfuse", 6, [], False]], ("invalid", "malformed")),
        ([["unfuse", 6, 7, 0]], ("invalid", "malformed")),
        ([["unfuse", 6, []]], ("invalid", "malformed")),
        ([["fuse", 6, 7]], ("unsupported", "rewrite_rule")),
        ([["ID", 6]], ("unsupported", "rewrite_rule")),
        # a rule of a later version is decided before the form of the other steps, and before any replay
        ([["lc", 6], ["supplementarity", 1, 2, 3]], ("unsupported", "rewrite_rule")),
        ([["id"], ["supplementarity", 1]], ("unsupported", "rewrite_rule")),
        ([["id", 10**9]], ("invalid", "rewrite_step")),
        ([["unfuse", 6, [1], 0]], ("invalid", "rewrite_step")),  # (the input 1 is not a neighbour of 6)
    ]:
        certificate = steps(new)
        assert _check(certificate) == expected, new
        assert spec_result(certificate)[:2] == expected, new
    assert _check(changed(lambda c: c["evidence"].pop("steps"))) == ("invalid", "malformed")
    assert _check(changed(lambda c: c["evidence"].__setitem__("hint", 1))) == ("unsupported", "unknown_member")
    assert _check(changed(lambda c: c.__setitem__("extra", 1))) == ("unsupported", "unknown_member")
    # the claim: a rewrite proof proves a pass up to a phase, nothing else
    for member, value in (("verdict", "fail"), ("compare", "measured"), ("up_to_global_phase", False)):
        assert _check(changed(lambda c: c["claim"].__setitem__(member, value))) == ("invalid", "malformed")
    # versions and features (29.1)
    assert _check(changed(lambda c: c.__setitem__("qucert_version", "1.1"))) == ("unsupported", "feature")
    assert _check(changed(lambda c: c.__setitem__("qucert_version", "1.3"))) == ("valid", None)
    assert _check(changed(lambda c: c.__setitem__("qucert_version", "2.0"))) == ("unsupported", "version")
    assert _check(changed(lambda c: c.__setitem__("requires", ["rational-angles", "source-text"]))) == (
        "invalid", "malformed")
    assert _check(changed(lambda c: c.__setitem__("requires", c["requires"] + ["zz"]))) == ("unsupported", "feature")
    assert _check(changed(lambda c: c.__setitem__("requires", list(reversed(c["requires"]))))) == (
        "invalid", "malformed")
    # hashes, the source text, the ring order, the angles
    broken = copy.deepcopy(toffoli)
    broken["evidence"]["steps"] = broken["evidence"]["steps"][:-1]
    assert _check(broken) == ("invalid", "hash_mismatch")
    assert _check(changed(lambda c: c["circuits"]["a"]["source"].__setitem__(
        "text", c["circuits"]["a"]["source"]["text"] + "x q[0];\n"))) == ("invalid", "source_mismatch")
    assert _check(changed(lambda c: c.__setitem__("ring_order", 16))) == ("invalid", "ring_order")
    assert _check(changed(lambda c: c["circuits"]["a"]["gates"][1]["a"].__setitem__(
        0, {"rad": [3, 10], "f": "3fd3333333333333"}))) == ("invalid", "malformed")
    # the file: floats, duplicate keys, a byte-order mark, too large, too deep
    text = fmt.dumps(toffoli)
    assert _zxcheck.check_bytes(text.encode()).status == "valid"
    assert _zxcheck.check_bytes(text.replace('["id", ', '["id", 1.0, ', 1).encode()).reason == "malformed"
    assert _zxcheck.check_bytes(text.replace('"claim": {', '"claim": {"type": "state",', 1).encode()).reason == (
        "malformed")
    assert _zxcheck.check_bytes(b"\xef\xbb\xbf" + text.encode()).reason == "malformed"
    assert _zxcheck.check_bytes(b" " * (64 * 2**20 + 1)).reason == "resource_limit"
    deep = copy.deepcopy(toffoli)
    nested = deep["context"]
    for _ in range(40):
        nested["x"] = {}
        nested = nested["x"]
    assert _check(rehash(deep)) == ("invalid", "malformed")


def test_limits_of_the_format():
    assert (_zx.MAX_STEPS, _zx.MAX_SPIDERS, _zx.MAX_FACTORS, _zx.WORK_BUDGET) == (2**22, 2**22, 6, 2**32)
    with pytest.raises(_zx.Over):
        _zx.check_steps([["id", 2]] * (2**22 + 1))
    assert zxspec.check(1, [], [], [["id", 2]] * (2**22 + 1))[:2] == ("unsupported", "resource_limit")
    # the work of a certificate is what the estimate of the emitter says, and what the format caps
    a = QuantumCircuit(2)
    a.h(0)
    a.cx(0, 1)
    proof = _cert11.prove_equivalence(a, a.copy(), atol=1e-8, up_to_global_phase=True, measured=False,
                                      methods=("zx-rewrite",))
    assert proof.verdict == "pass" and proof.work() == proof.extra["work"] > 0 and proof.beyond_limits() is None
    certificate = proof.certificate()
    assert _zxcheck.check(certificate).report["work"] == proof.work()
    assert _cert11.estimated_work(certificate, proof.extra) == proof.work()
    proof.extra["work"] = 2**32 + 1
    assert "above the 2^32" in proof.beyond_limits()


def test_certificate_is_written_one_step_per_line_and_carries_the_source(tmp_path):
    source = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\nccx q[0],q[1],q[2];\n"
    other = QuantumCircuit(3)
    other.ccx(0, 1, 2)
    other = other.decompose()
    path = tmp_path / "proof.json"
    info = fmt.source_info(source, "openqasm2", name="toffoli.qasm")
    result = qassert.equiv(qasm2.loads(source), other, engine="zx",
                           certificate=Request(path=path, sources={"a": info}))
    assert result.verdict == "pass" and result.details["certificate"]["path"] == str(path)
    text = path.read_text(encoding="utf-8")
    certificate = json.loads(text)
    assert certificate == result.certificate and certificate["requires"] == ["source-text", "zx-rewrite"]
    assert certificate["circuits"]["a"]["source"]["text"] == source
    assert "byte for byte" in certificate["context"]["sources"]["a"]
    steps = certificate["evidence"]["steps"]
    assert all(f"      {json.dumps(step)}" in text.replace(",\n", "\n") for step in steps)
    assert_valid(certificate)


# --------------------------------------------------------------------------- the engine


def test_the_engine_declares_what_it_is():
    engine = engines.get("zx")
    assert set(engine.capabilities) == {EQUIVALENCE_PROOF}
    cap = engine.capabilities[EQUIVALENCE_PROOF]
    assert cap.guarantee == "proven" and cap.max_qubits == 16384 and cap.auto_last_resort is True
    assert cap.to_dict()["auto_last_resort"] is True
    assert engine.implementation == "qassert-zx" != engines.get("tableau").implementation
    described = engine.describe()
    assert described["settings"]["evidence"] == "zx-rewrite" and described["settings"]["qucert_version"] == "1.2"
    assert described["settings"]["auto_work"] == 2**23 and described["settings"]["auto_max_cost"] == 2.0**30
    a = clifford_t(random.Random(1), 6, 50)
    assert engine.estimate(EquivalenceClaim(a, a), EQUIVALENCE_PROOF) > 0
    assert engine.explain(EquivalenceClaim(a, a, measured=True), EQUIVALENCE_PROOF).startswith("a rewrite proof")
    assert "phase counts" in engine.explain(EquivalenceClaim(a, a, up_to_global_phase=False), EQUIVALENCE_PROOF)
    assert not engine.supports("state_proof")
    state = qassert.assert_state(a, "zero", engine="zx")
    assert state.verdict == "error" and [f.code for f in state.findings] == ["QA906"]


def test_auto_does_not_use_the_engine_where_another_decides(monkeypatch):
    """With and without the engine ``zx``, ``auto`` selects the same engine, with the same candidates."""
    rng = random.Random(12)
    cases = []
    small = clifford_t(rng, 4, 30)
    cases.append((small, small.copy()))
    wide_clifford = QuantumCircuit(40)
    for q in range(39):
        wide_clifford.h(q)
        wide_clifford.cx(q, q + 1)
    cases.append((wide_clifford, wide_clifford.copy()))
    diagonal = QuantumCircuit(30)
    for q in range(29):
        diagonal.cx(q, q + 1)
        diagonal.rz(0.3, q + 1)
    cases.append((diagonal, diagonal.copy()))
    mid = clifford_t(rng, 12, 60)
    cases.append((mid, mid.copy()))
    different = mid.copy()
    different.x(3)
    cases.append((mid, different))
    records = []
    for disabled in ("", "zx"):
        monkeypatch.setenv("QASSERT_DISABLE_ENGINES", disabled)
        registry.refresh()
        row = []
        for a, b in cases:
            result = qassert.equiv(a, b, timeout=30)
            selection = result.details["engine"]["selection"]
            row.append((result.verdict, result.confidence, result.details["engine"]["name"],
                        [c["name"] for c in selection.get("candidates", [])], result.summary))
        records.append(row)
    assert records[0] == records[1]
    assert [r[2] for r in records[0]] == ["statevector", "tableau", "phasepoly", "qcec", "qcec"]
    assert all("zx" not in names for _, _, _, names, _ in records[0])


def test_auto_asks_the_engine_only_when_nothing_else_decides(monkeypatch):
    """A gate that is merely *named* like a standard gate: QCEC, which goes by names, is not used, and no
    other engine takes these 14 qubits of Clifford+T. Without ``zx`` that is "inconclusive"."""
    n = 14
    fake = QuantumCircuit(1, name="h")
    fake.x(0)
    a = QuantumCircuit(n)
    a.append(fake.to_gate(), [3])
    b = QuantumCircuit(n)
    b.x(3)
    for qc in (a, b):
        for i in range(n - 1):
            qc.cx(i, i + 1)
            qc.t(i)
            qc.h(i)
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "zx")
    registry.refresh()
    before = qassert.equiv(a, b)
    assert before.verdict == "inconclusive" and before.details["engine"]["name"] is None
    monkeypatch.delenv("QASSERT_DISABLE_ENGINES")
    registry.refresh()
    after = qassert.equiv(a, b, certificate=True)
    assert after.verdict == "pass" and after.confidence == "proven"
    assert after.details["engine"]["name"] == "zx" and after.details["engine"]["selection"]["mode"] == "auto"
    assert after.details["method"] == "zx" and after.details["proof"]["evidence"] == "zx-rewrite"
    assert_valid(after.certificate)
    # a pair that differs stays what it was: the engine only adds decisions
    c = b.copy()
    c.t(5)
    still = qassert.equiv(a, c)
    assert still.verdict == "inconclusive" and still.details["engine"]["name"] is None
    assert still.summary == _without_zx(monkeypatch, lambda: qassert.equiv(a, c)).summary
    undecided_by = still.details["engine"]["selection"]["undecided"]
    assert [entry["name"] for entry in undecided_by] == ["zx"] and "no derivation" in undecided_by[0]["reason"]


def _without_zx(monkeypatch, run):
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "zx")
    registry.refresh()
    try:
        return run()
    finally:
        monkeypatch.delenv("QASSERT_DISABLE_ENGINES")
        registry.refresh()


def test_auto_after_an_equivalence_checker_that_does_not_finish(monkeypatch):
    """A wide Clifford+T pair on which QCEC gives up within the time limit: "inconclusive" before, proven
    now, and the engine record says who decided."""
    rng = random.Random(21)
    a = clifford_t(rng, 150, 900)
    b = rearranged(rng, a, 1800)
    before = _without_zx(monkeypatch, lambda: qassert.equiv(a, b, timeout=1.0))
    assert before.details["engine"]["name"] == "qcec"
    after = qassert.equiv(a, b, timeout=1.0)
    if before.verdict == "inconclusive":
        assert after.verdict == "pass" and after.confidence == "proven" and after.details["engine"]["name"] == "zx"
        assert after.details["engine"]["selection"]["candidates"][0]["name"] == "zx"
    else:  # (QCEC happened to finish: then nothing changes)
        assert after.verdict == before.verdict and after.details["engine"]["name"] == "qcec"


def test_auto_gives_up_within_its_work_limit(monkeypatch):
    """In ``auto`` the search is capped (``ZX_AUTO_WORK``); asked for by name the engine goes on."""
    from qassert.engines import proof

    assert proof.ZX_AUTO_WORK == 2**23
    monkeypatch.setattr(proof, "ZX_AUTO_WORK", 2**14)  # (a cap this pair goes over, to keep the test short)
    rng = random.Random(22)
    a = clifford_t(rng, 60, 2400)
    b = rearranged(rng, a, 4800)
    engine = engines.get("zx")
    capped = engine.prove_equivalence(EquivalenceClaim(a, b, within_auto_cost=True), atol=1e-8)
    assert capped.verdict is None and f"work limit of {proof.ZX_AUTO_WORK}" in capped.reason
    assert "engine='zx' searches up to" in capped.reason
    full = engine.prove_equivalence(EquivalenceClaim(a, b), atol=1e-8)
    assert full.verdict == "pass" and full.details["work"] > proof.ZX_AUTO_WORK
    monkeypatch.undo()
    assert engine.estimate(EquivalenceClaim(a, b, within_auto_cost=True), EQUIVALENCE_PROOF) <= proof.ZX_AUTO_MAX_COST
    assert proof._COST_ZX_WORK * proof.ZX_AUTO_WORK <= proof.ZX_AUTO_MAX_COST


def test_cross_check_takes_the_engine_as_an_independent_partner(monkeypatch):
    """A wide Clifford circuit: ``tableau`` and ``phasepoly`` share an implementation, QCEC does not finish;
    ``zx`` is independent of both."""
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer,mps,exact,qcec-none")
    registry.refresh()
    n = 30
    a = QuantumCircuit(n)
    for q in range(n - 1):
        a.h(q)
        a.cx(q, q + 1)
        a.s(q + 1)
    b = a.copy()
    b.h(4)
    b.h(4)
    result = qassert.equiv(a, b, engine="cross-check", timeout=30)
    block = result.details["engine"]["cross_check"]
    names = [m["name"] for m in block["engines"]]
    assert result.verdict == "pass" and block["agree"] is True and block["status"] == "run"
    assert names[0] == "tableau" and len(names) == 2
    # with a T gate no tableau: the pair is zx and an engine that is not a proof engine, or zx alone
    c = clifford_t(random.Random(23), 16, 80)
    result = qassert.equiv(c, c.copy(), engine="cross-check", timeout=30)
    block = result.details["engine"]["cross_check"]
    assert result.verdict == "pass" and block["agree"] is True
    assert {m["name"] for m in block["engines"]} == {"qcec", "zx"} or "zx" not in {
        m["name"] for m in block["engines"]}
    # a disagreement with a wrong engine is found (QA907): zx against a proof engine that says fail
    from qassert.engines.base import Capability, Engine, ProofOutcome

    class Wrong(Engine):
        name, version, implementation = "wrongfail", "0", "wrong"
        capabilities = {EQUIVALENCE_PROOF: Capability(EQUIVALENCE_PROOF, "proven", "any", 64)}

        def estimate(self, circuit, operation, *, num_qubits=None):
            return 1.0

        def prove_equivalence(self, claim, *, atol):
            return ProofOutcome("fail", "none", "float")

    engines.register(Wrong())
    try:
        monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer,mps,exact,tableau,phasepoly,interval,symbolic")
        registry.refresh()
        wide = clifford_t(random.Random(24), 40, 60)
        result = qassert.equiv(wide, wide.copy(), engine="cross-check", timeout=1.0)
        names = {m["name"] for m in result.details["engine"]["cross_check"]["engines"]}
        if names == {"wrongfail", "zx"}:
            assert result.verdict == "error" and [f.code for f in result.findings] == ["QA907"]
    finally:
        engines.unregister("wrongfail")


def test_a_certificate_after_another_engine_and_its_opt_out():
    """A check that another engine decides, with a certificate asked for: the 1.1 evidence types first, a
    rewrite proof where none of them proves the verdict; never in place of a 1.0 or 1.1 certificate."""
    a = QuantumCircuit(9)
    for q in range(9):
        a.h(q)
        a.rx(0.3, q)
    result = qassert.equiv(a, a.copy(), certificate=True)
    assert result.details["engine"]["name"] == "statevector" and result.confidence != "proven"
    assert result.certificate["evidence"]["type"] == "zx-rewrite" and result.details["certificate"]["version"] == "1.2"
    assert_valid(result.certificate)
    off = qassert.equiv(a, a.copy(), certificate=Request(version_1_2=False))
    assert off.certificate is None and "No version 1.1 certificate either" in off.details["certificate"]["reason"]
    # where a 1.1 evidence type proves the verdict, it is the certificate
    clifford = QuantumCircuit(9)
    clifford.h(range(9))
    assert qassert.equiv(clifford, clifford.copy(), certificate=True).certificate["qucert_version"] == "1.1"
    # a fail has no rewrite proof
    b = a.copy()
    b.x(0)
    fail = qassert.equiv(a, b, certificate=True)
    assert fail.verdict == "fail" and fail.certificate is None
    assert "zx-rewrite: a rewrite proof proves equivalence only" in fail.details["certificate"]["reason"]


def test_cli_engine_zx(tmp_path):
    from qassert import cli

    a, b, out = tmp_path / "a.qasm", tmp_path / "b.qasm", tmp_path / "proof.json"
    a.write_text("OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\nccx q[0],q[1],q[2];\nt q[0];\n", encoding="utf-8")
    other = QuantumCircuit(3)
    other.ccx(0, 1, 2)
    other = other.decompose()
    other.t(0)
    b.write_text(qasm2.dumps(other) + "\n", encoding="utf-8")
    code = cli.main(["equiv", str(a), str(b), "--engine", "zx", "--certificate", str(out), "--format", "json"])
    assert code == 0
    certificate = json.loads(out.read_text(encoding="utf-8"))
    assert certificate["evidence"]["type"] == "zx-rewrite" and certificate["circuits"]["a"]["source"]["text"] == (
        a.read_text(encoding="utf-8"))
    assert_valid(certificate)


def test_run_check_runs_the_engine_in_a_worker_under_a_time_limit():
    from qassert import _deadline

    a = clifford_t(random.Random(30), 5, 40)
    assert _deadline._slow_proof("equiv", (a, a), {"engine": "zx"}) is True
    result = qassert.run_check("equiv", a, a.copy(), engine="zx", timeout=60)
    assert result.verdict == "pass" and result.confidence == "proven"


# --------------------------------------------------------------------------- clarifications within 1.2 (38)


def handmade(n, ga, gb, steps, version="1.2", requires=None, claim=None):
    """A certificate with evidence ``zx-rewrite`` for gate lists in the certificate vocabulary."""
    used = {"zx-rewrite"} | ({"wide"} if n > 64 else set())
    if int(version.split(".")[1]) >= 3 and any(isinstance(s, list) and s and s[0] == "pp" for s in steps):
        used.add("zx-pp")
    certificate = {
        "qucert_version": version, "requires": sorted(used) if requires is None else requires,
        "angle_rule": {"name": "ulp8-grid20", "max_k": 10}, "ring_order": fmt.ring_order(ga, gb),
        "circuits": {"a": {"num_qubits": n, "gates": ga}, "b": {"num_qubits": n, "gates": gb}},
        "claim": {"type": "equivalence", "verdict": "pass", "scope": "interpreted", "atol": [0, 1], "a": "a",
                  "b": "b", "compare": "unitary", "up_to_global_phase": True, **(claim or {})},
        "evidence": {"type": "zx-rewrite", "steps": steps},
    }
    return rehash(certificate)


def _knows_38() -> bool:
    """The importable qucert reads version 1.2 with the clarifications of section 38."""
    return qucert is not None and hasattr(qucert.Limits(), "max_zx_edges")


def decided(certificate, expected, failed_step=None, **limits):
    """The reference checker answers ``expected`` (status, reason), and so does qucert when it is there."""
    result = _zxcheck.check_bytes(json.dumps(certificate).encode("utf-8"), **limits)
    assert (result.status, result.reason) == expected, (result.status, result.reason, result.message)
    assert result.report.get("failed_step") == failed_step
    if _knows_38():
        other = qucert.check(certificate, **({"limits": qucert.Limits(work_budget=limits["budget"])} if limits else {}))
        assert (other.status, other.reason) == expected, (other.status, other.reason, other.message)
        assert other.report.get("failed_step") == failed_step
        if "work" in result.report:
            assert other.report.get("work") == result.report["work"]
        CHECKED["agreed"] = CHECKED.get("agreed", 0) + 1
    return result


def _star(k):
    """A spider of phase pi/2 with ``k`` neighbours of which no two are joined: ``lc`` on it (vertex 5)
    makes ``k (k - 1) / 2`` edges for ``k`` gates (the hostile certificate of section 34)."""
    one, rzz = (lambda name: {"g": name, "q": [0]}), {"g": "rzz", "q": [0, 1], "a": [[1, 3]]}
    return [one("z"), one("h"), one("s")] + [rzz] * k + [one("h"), one("z")]


def test_the_size_of_a_diagram_is_limited_before_a_step_allocates():
    assert (_zx.MAX_EDGES, _zx.MAX_SPIDERS) == (2**22, 2**22) == (zxspec.MAX_EDGES, zxspec.MAX_SPIDERS)
    ga = _star(2900)
    diagram = _zx.translate(2, ga)
    k = len(diagram.adj[5])  # the 2900 hubs and the two spiders of the wire next to it
    assert k == 2902 and diagram.phase[5] == (F(0), F(1, 2)) and diagram.interior(5)
    assert diagram.size - k + k * (k - 1) // 2 > 2**22 > diagram.size  # (no two neighbours are joined)
    before, work = _state(diagram), diagram.work
    started = time.perf_counter()
    with pytest.raises(_zx.Over, match="edges"):
        diagram.rule_lc(5)
    assert time.perf_counter() - started < 1.0
    after = _state(diagram)
    assert after[:4] == before[:4] and diagram.work == work + 1 + k + k * (k - 1) // 2  # charged, not applied
    refused = decided(handmade(2, ga, [], [["lc", 5]]), ("unsupported", "resource_limit"), failed_step=0)
    assert refused.report["work"] == diagram.work
    assert decided(handmade(2, _star(40), [], [["lc", 5]]), ("invalid", "not_proven")).report["work"] > 40 * 39 // 2
    # a pivot of the same shape: two joined spiders of phase 0 with 2052 neighbours of their own each
    one = lambda name, q: {"g": name, "q": [q]}  # noqa: E731
    rzz = lambda p, q: {"g": "rzz", "q": [p, q], "a": [[1, 3]]}  # noqa: E731
    fan = ([one("z", 0), one("h", 0), one("z", 1), one("h", 1), {"g": "z", "q": [1], "c": [[0, 1]]}]
           + [rzz(0, 2)] * 2050 + [rzz(1, 2)] * 2050 + [one("h", 0), one("z", 0), one("h", 1), one("z", 1)])
    diagram = _zx.translate(3, fan)
    assert 9 in diagram.adj[8] and diagram.interior(8) and diagram.interior(9) and len(diagram.adj[8]) == 2053
    with pytest.raises(_zx.Over, match="edges"):
        diagram.rule_pivot(8, 9)
    decided(handmade(3, fan, [], [["pivot", 8, 9]]), ("unsupported", "resource_limit"), failed_step=0)


def _refusals(d, mirror, step):
    """Apply ``step`` to both implementations: the same refusal, or the same diagram."""
    try:
        d.apply(step)
    except _zx.BadStep:
        with pytest.raises(zxspec.Invalid, match="rewrite_step"):
            zxspec.apply(mirror, step)
        return "bad"
    except _zx.Over:
        with pytest.raises(zxspec.Unsupported, match="resource_limit"):
            zxspec.apply(mirror, step)
        return "over"
    zxspec.apply(mirror, step)
    return "applied"


@pytest.mark.parametrize("seed", range(20))
def test_size_limits_agree_with_the_second_implementation(seed, monkeypatch):
    """With the limits set just above the size of a diagram, both implementations refuse the same steps, with
    the same work, and a refused step changes nothing. (A step that is refused has had its work charged.)"""
    rng = random.Random(3400 + seed)
    outcomes = dict.fromkeys(("bad", "over", "applied"), 0)
    for _ in range(30):
        d = random_diagram(rng, gadgets=rng.choice([0, 1, 2]))
        monkeypatch.setattr(_zx, "MAX_EDGES", d.size + rng.randint(0, 3))
        monkeypatch.setattr(zxspec, "MAX_EDGES", _zx.MAX_EDGES)
        monkeypatch.setattr(_zx, "MAX_SPIDERS", len(d.phase) + rng.choice([0, 1, 2, 4, 8]))
        monkeypatch.setattr(zxspec, "MAX_SPIDERS", _zx.MAX_SPIDERS)
        for step in candidate_steps(d, rng):
            after, mirror = d.copy(), spec_copy(d)
            outcome = _refusals(after, mirror, step)
            outcomes[outcome] += 1
            assert mirror.state() == _state(after), (step, outcome)
            if outcome == "over":
                assert _state(after)[:4] == _state(d)[:4] and after.work > d.work
            assert after.size <= _zx.MAX_EDGES and len(after.phase) <= _zx.MAX_SPIDERS
    assert outcomes["over"] > 20 and outcomes["applied"] > 100, outcomes


def test_size_limits_in_the_translation_and_in_the_search(monkeypatch):
    rng = random.Random(34)
    a = clifford_t(rng, 6, 60)
    b = rearranged(rng, a, 120)
    (_, ga), (_, gb) = lowered(a), lowered(b)
    full = _zx.translate(6, _zx.composed(ga, gb))
    steps, info = _zxprove.prove(6, ga, gb)
    assert steps is not None
    for name, exact in (("MAX_EDGES", full.size), ("MAX_SPIDERS", len(full.phase))):
        monkeypatch.setattr(_zx, name, exact)  # the diagram of the circuits fits exactly
        monkeypatch.setattr(zxspec, name, exact)
        assert _state(_zx.translate(6, _zx.composed(ga, gb))) == zxspec.translate(6, ga, gb).state()
        monkeypatch.setattr(_zx, name, exact - 1)
        monkeypatch.setattr(zxspec, name, exact - 1)
        with pytest.raises(_zx.Over, match="edges|spiders"):
            _zx.translate(6, _zx.composed(ga, gb))
        with pytest.raises(zxspec.Unsupported, match="resource_limit"):
            zxspec.translate(6, ga, gb)
        none, why = _zxprove.prove(6, ga, gb)
        assert none is None and why["reason"]
        monkeypatch.undo()
    # a search that would need a diagram above a limit stops there and hands out nothing; the derivation it
    # finds within the limits is one that replays within them
    peak = 0
    d = _zx.translate(6, _zx.composed(ga, gb))
    for step in steps:
        d.apply(step)
        peak = max(peak, d.size)
    assert peak > full.size  # (this derivation makes the diagram larger on its way)
    monkeypatch.setattr(_zx, "MAX_EDGES", peak - 1)
    monkeypatch.setattr(zxspec, "MAX_EDGES", peak - 1)
    found, why = _zxprove.prove(6, ga, gb)
    if found is None:
        assert "limit of the format" in why["reason"]
    else:  # another way round, which a checker replays under the same limit
        assert _zx.replay(6, ga, gb, found)[0] and zxspec.check(6, ga, gb, found)[0] == "valid"
    with pytest.raises(_zx.Over) as refused:
        _zx.replay(6, ga, gb, steps)
    assert refused.value.index is not None and refused.value.work > 0
    assert zxspec.check(6, ga, gb, steps)[:2] == ("unsupported", "resource_limit")


def test_gf_on_two_spiders_that_are_each_others_hub():
    """32.5: an isolated pair of spiders of phase 0 is two gadgets without legs; ``gf`` removes both."""
    d = _zx.Diagram(0)
    a, b = d._new(), d._new()
    d._toggle(a, b)
    assert abs(zxref.tensor(d) - math.sqrt(2)) < 1e-12  # the value of the pair, the factor of the rule
    mirror = spec_copy(d)
    d.apply(["gf", a, b])
    zxspec.apply(mirror, ["gf", a, b])
    assert d.is_identity() and mirror.state() == _state(d) and d.work == 3
    assert abs(zxref.tensor(d) - 1) < 1e-12
    d = _zx.Diagram(0)
    a, b = d._new(_zx.PI), d._new()
    d._toggle(a, b)
    with pytest.raises(_zx.BadStep):  # (a phase on one of them: it is a hub with a phase)
        d.apply(["gf", a, b])
    # in a certificate: `s` against `s` is one spider of phase 0 on the wire; three `unfuse` and two `pivot`
    # leave the pair 6-8 beside it
    gate = {"g": "s", "q": [0]}
    steps = [["unfuse", 2, [], 1], ["unfuse", 3, [], 0], ["unfuse", 5, [], 1], ["pivot", 5, 7], ["pivot", 4, 3]]
    replayed = _zx.translate(1, _zx.composed([gate], [gate]))
    for step in steps:
        replayed.apply(step)
    assert sorted(replayed.phase) == [2, 6, 8] and replayed.adj[6] == {8} and replayed.adj[8] == {6}
    certificate = handmade(1, [gate], [gate], steps + [["gf", 6, 8], ["id", 2]])
    assert decided(certificate, ("valid", None)).report["work"] == spec_result(certificate)[2]
    decided(handmade(1, [gate], [gate], steps + [["id", 2]]), ("invalid", "not_proven"))


def test_the_gate_set_is_decided_before_the_translation():
    """33, point 5: ``gate_set`` wins over a limit that the translation would meet before the gate."""
    one = {"g": "h", "q": [0]}
    six = {"g": "x", "q": [0], "c": [[w, 1] for w in range(1, 7)]}
    certificate = handmade(7, [one] * 50 + [six], [], [])
    assert decided(certificate, ("invalid", "gate_set")).report["work"] == 0
    decided(certificate, ("invalid", "gate_set"), budget=40)  # the 50 h alone are over this budget
    assert zxspec.check(7, [one] * 50 + [six], [], [], budget=40)[:2] == ("invalid", "gate_set")
    decided(handmade(7, [one] * 50, [], []), ("unsupported", "resource_limit"), budget=40)
    with pytest.raises(_zx.GateSet):
        _zx.translate(7, [one] * 50 + [six], budget=40)
    with pytest.raises(_zx.GateSet):
        _zxprove.prove(7, [one] * 50 + [six], [], budget=40)
    # after the tolerance (point 3), and in the inverse of b as well
    decided(handmade(7, [], [six], [], claim={"scope": "interpreted"}), ("invalid", "gate_set"))
    decided(handmade(7, [], [{"g": "iswap", "q": [0, 1], "c": [[w, 1] for w in range(2, 7)]}], []),
            ("invalid", "gate_set"))


def test_the_order_of_checks_before_the_evidence():
    """29.1, (a) to (h): a file that is wrong in two places gets the result of the first."""
    t = {"g": "t", "q": [0]}
    base = handmade(1, [t], [t], [["id", 2]])
    decided(base, ("valid", None))
    # an unknown member of the evidence and a wrong hash: the hash (b) comes before the evidence (h)
    wrong = copy.deepcopy(base)
    wrong["evidence"]["hint"] = 1
    decided(rehash(copy.deepcopy(wrong)), ("unsupported", "unknown_member"))
    wrong["sha256"] = "0" * 64
    decided(wrong, ("invalid", "hash_mismatch"))
    # a 1.1 file with this evidence: the circuits and `requires` (d) come before the evidence
    wide = handmade(100, [t], [t], [["id", 200]], version="1.1", requires=[])
    decided(wide, ("invalid", "malformed"))
    decided(handmade(100, [t], [t], [["id", 200]], version="1.1", requires=["wide"]),
            ("unsupported", "evidence_type"))
    decided(handmade(100, [t], [t], [["id", 200]]), ("valid", None))
    decided(handmade(1, [t], [t], [["id", 2]], version="1.1", requires=[]), ("unsupported", "evidence_type"))
    decided(handmade(1, [t], [t], [["id", 2]], version="1.1"), ("unsupported", "feature"))
    # `requires` names zx-rewrite and the evidence is of another type, and the reverse: malformed in (d)
    other = copy.deepcopy(base)
    other["evidence"] = {"type": "phase-polynomial"}
    decided(rehash(other), ("invalid", "malformed"))
    decided(handmade(1, [t], [t], [["id", 2]], requires=[]), ("invalid", "malformed"))
    # an angle that fails the angle rule (e) in one gate and a malformed gate after it (d): malformed
    bad_float = {"g": "rz", "q": [0], "a": [[1, 2, "3ff0000000000000"]]}
    mixed = handmade(1, [t], [t], [["id", 2]])
    mixed["circuits"]["a"]["gates"] = [bad_float, {"g": "t", "q": [5]}]
    decided(rehash(mixed), ("invalid", "malformed"))
    mixed["circuits"]["a"]["gates"] = [bad_float]
    decided(rehash(mixed), ("invalid", "angle_rule"))
    # the ring order (f) before the claim (h)
    late = copy.deepcopy(base)
    late["ring_order"], late["claim"]["verdict"] = 16, "fail"
    decided(rehash(late), ("invalid", "ring_order"))


def test_the_reference_checker_replays_rewrite_proofs_only():
    """A file that passes every check before the claim and has evidence of another type of parts I and II
    is ``unsupported`` (``evidence_type``) for ``_zxcheck``; a full checker decides it (35, 38)."""
    a = QuantumCircuit(2)
    a.cx(0, 1)
    a.t(1)
    other = qassert.equiv(a, a.copy(), engine="phasepoly", certificate=True).certificate
    assert other["evidence"]["type"] == "phase-polynomial" and other["qucert_version"] == "1.1"
    assert _check(other) == ("unsupported", "evidence_type")
    if qucert is not None:
        assert qucert.check(other).status == "valid"
    broken = copy.deepcopy(other)
    broken["circuits"]["a"]["sha256"] = "0" * 64
    assert _check(rehash_top(broken)) == ("invalid", "hash_mismatch")  # the checks before the claim are made


def rehash_top(certificate):
    certificate.pop("sha256", None)
    certificate["sha256"] = fmt.sha256(certificate)
    return certificate


def test_reports_of_a_replay_that_stops(toffoli, monkeypatch):
    """33: the work charged and the index of the step, for ``rewrite_step`` and for ``resource_limit``."""
    work = _zxcheck.check(toffoli).report["work"]
    steps = toffoli["evidence"]["steps"]
    a, b = toffoli["circuits"]["a"], toffoli["circuits"]["b"]
    start = _zx.translate(a["num_qubits"], _zx.composed(a["gates"], b["gates"])).work
    stopped = decided(toffoli, ("unsupported", "resource_limit"), failed_step=len(steps) - 1, budget=work - 1)
    assert stopped.report["work"] == work and stopped.report["steps"] == len(steps)
    early = decided(toffoli, ("unsupported", "resource_limit"), failed_step=0, budget=start)
    assert early.report["work"] > start
    in_translation = decided(toffoli, ("unsupported", "resource_limit"), budget=start - 1)
    assert "failed_step" not in in_translation.report and in_translation.report["work"] == start
    tampered = copy.deepcopy(toffoli)
    tampered["evidence"]["steps"] = steps[:5] + [["id", 10**6]] + steps[5:]
    broken = decided(rehash(tampered), ("invalid", "rewrite_step"), failed_step=5)
    assert start < broken.report["work"] < work
    short = copy.deepcopy(toffoli)
    short["evidence"]["steps"] = steps[:-1]
    assert decided(rehash(short), ("invalid", "not_proven")).report["work"] < work

    def no_memory(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(_zx, "replay", no_memory)
    out = _zxcheck.check(toffoli)
    assert (out.status, out.reason) == ("unsupported", "internal_error")


def test_a_self_inverse_gate_with_a_product_of_four_wires_has_no_derivation():
    """37: what is left of ``g`` against ``g`` is a spider-nest identity; the seven rules do not remove it.
    (The rule ``pp`` of format 1.3 does: tests/test_zx13.py.)"""
    for name, targets, controls, proves in (("x", 1, 2, True), ("x", 1, 3, False), ("z", 1, 3, False),
                                            ("swap", 2, 1, True), ("swap", 2, 2, False), ("rz", 1, 4, True)):
        gate = {"g": name, "q": list(range(targets)), "c": [[w, 1] for w in range(targets, targets + controls)]}
        if name == "rz":
            gate["a"] = [[1, 3]]
        n = targets + controls
        steps, info = _zxprove.prove(n, [gate], [gate], pp=False)
        assert (steps is not None) == proves, (name, controls, info)
        with_pp, _ = _zxprove.prove(n, [gate], [gate])
        assert with_pp is not None and (with_pp == steps or not proves)  # a 1.2 derivation stays what it is
        if proves:
            continue
        # every phase that is left is on a spider of its own set of wires and is not a multiple of pi/2
        d = _zx.translate(n, _zx.composed([gate], [gate]))
        _zxprove.Search(d).run()
        leaves = [v for v in d.phase if len(d.adj[v]) == 1 and v not in d.ends]
        sets = {frozenset(d.adj[next(iter(d.adj[v]))] - {v}) for v in leaves}
        assert len(sets) == len(leaves) == 2**4 - 1 - 4
        assert all(d.phase[v][1].denominator == 4 for v in leaves)


def test_certificates_were_checked():
    """(Last: the counters of this module.)"""
    assert CHECKED["reference"] > 60 and CHECKED["spec"] == CHECKED["reference"]
    if os.environ.get("QASSERT_REQUIRE_QUCERT_1_2") == "1":
        assert CHECKED["qucert"] > 60, CHECKED
