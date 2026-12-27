"""qucert 1.1 certificates (docs/certificates.md part II): the decision procedures, the source profile, emission.

The procedures of ``qassert.core._certprove`` are tested against numpy and
Qiskit; the certificates qassert emits are re-decided here from their JSON
alone (``decide`` below: structure by the schema, hashes, ``requires``, the
source text, then the evidence), which is how a checker reads them. The
independent checker is a separate package; nothing here replaces it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import struct
from fractions import Fraction
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

import qassert
from qassert import certificate as cert_module
from qassert.certificate import Request
from qassert.core import _cert11, _certprove, _certsource

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs" / "examples" / "v1.1"
SCHEMA = json.loads((ROOT / "schemas" / "qucert-v1.1.schema.json").read_text(encoding="utf-8"))
SCHEMA_10 = json.loads((ROOT / "schemas" / "qucert-v1.schema.json").read_text(encoding="utf-8"))

# the exact engine is one of the bundled engines: 1.0 certificates and the symbolic evidence need it
pytestmark = pytest.mark.bundled_engines


# --------------------------------------------------------------------------- reading a certificate back


class Rejected(Exception):
    pass


def _tau(claim, delta):
    atol = Fraction(cert_module.integer_value(claim["atol"][0]), cert_module.integer_value(claim["atol"][1]))
    if claim["scope"] == "interpreted":
        return atol
    return atol - delta if claim["verdict"] == "pass" else atol + delta


def decide(certificate):
    """True (proven), False (refuted or not proven), None (undecided); :class:`Rejected` for a broken file."""
    jsonschema.Draft202012Validator(SCHEMA).validate(certificate)
    body = {k: v for k, v in certificate.items() if k != "sha256"}
    if cert_module.sha256(body) != certificate["sha256"]:
        raise Rejected("hash_mismatch")
    max_k = certificate["angle_rule"]["max_k"]
    circuits = certificate["circuits"]
    used = set()
    for name, circuit in circuits.items():
        gates = circuit["gates"]
        if cert_module.sha256({"gates": gates, "num_qubits": circuit["num_qubits"]}) != circuit["sha256"]:
            raise Rejected("hash_mismatch")
        if any(isinstance(a, dict) for g in gates for a in g.get("a", ())):
            used.add("rational-angles")
        if circuit["num_qubits"] > 64:
            used.add("wide")
        text = circuit.get("source", {}).get("text")
        if text is not None:
            used.add("source-text")
            try:
                lowered = _certsource.lower(text, max_k)
            except _certsource.OutOfProfile as exc:
                raise Rejected("source_profile") from exc
            if lowered != (circuit["num_qubits"], gates):
                raise Rejected("source_mismatch")
    if certificate["qucert_version"] != "1.0" and sorted(used) != certificate["requires"]:
        raise Rejected("requires")
    if cert_module.ring_order(*[c["gates"] for c in circuits.values()]) != certificate["ring_order"]:
        raise Rejected("ring_order")
    claim, evidence = certificate["claim"], certificate["evidence"]
    kind = evidence["type"]
    try:
        if claim["type"] == "state":
            main = circuits[claim["circuit"]]
            target = claim["target"]
            delta = cert_module.shift_bound(main["gates"])
            if target["kind"] == "circuit":
                data = ("circuit", circuits[target["circuit"]]["gates"])
                delta += 2 * cert_module.shift_bound(data[1])
            else:
                data = ("probabilities", {cert_module.integer_value(y): Fraction(cert_module.integer_value(q[0]),
                                                                                 cert_module.integer_value(q[1]))
                                          for y, q in target["entries"]})
            tau = _tau(claim, delta)
            args = (main["gates"], main["num_qubits"], claim["logical_qubits"], claim["qubits"], data)
            if kind == "stabilizer-tableau":
                return _certprove.state_stabilizer(*args, claim["verdict"], tau)
            if kind == "interval":
                return _certprove.state_interval(*args, not claim["up_to_global_phase"], claim["verdict"], tau,
                                                 evidence["precision"])
            raise Rejected("evidence")
        a, b = circuits[claim["a"]], circuits[claim["b"]]
        n = a["num_qubits"]
        tau = _tau(claim, cert_module.shift_bound(a["gates"]) + cert_module.shift_bound(b["gates"]))
        measured = claim["compare"] == "measured"
        strict = not claim["up_to_global_phase"] and not measured
        if kind == "stabilizer-tableau":
            return _certprove.equivalence_stabilizer(a["gates"], b["gates"], n, measured, claim["verdict"], tau)
        if kind == "phase-polynomial":
            witness = evidence.get("witness")
            pair = None if witness is None else (cert_module.integer_value(witness["x"]),
                                                 cert_module.integer_value(witness["y"]))
            return _certprove.equivalence_phase_polynomial(a["gates"], b["gates"], n, measured, strict,
                                                           claim["verdict"], tau, pair)
        if kind == "interval":
            p = evidence["precision"]
            if claim["verdict"] == "pass":
                phase = (2**p, 0) if strict else tuple(cert_module.integer_value(v) for v in evidence["phase"])
                return _certprove.equivalence_interval(a["gates"], b["gates"], n, phase, tau, p)
            w = evidence["witness"]
            return _certprove.witness_interval(a["gates"], b["gates"], n, (w["x"], w["y"], w["s"]), strict, tau, p)
        if kind == "symbolic":
            return _symbolic(a["gates"], b["gates"], n, strict, measured, evidence, tau)
    except _certprove.GateSet as exc:
        raise Rejected("gate_set") from exc
    raise Rejected("evidence")


def _symbolic(ga, gb, n, strict, measured, evidence, tau):
    """Section 19 with numpy at the grid points (floats: a test of the relation and the grid, not a proof)."""
    symbols = [Fraction(cert_module.integer_value(a), cert_module.integer_value(b)) for a, b in evidence["symbols"]]
    coefficients = evidence["coefficients"]
    angles = [Fraction(cert_module.integer_value(x["rad"][0]), cert_module.integer_value(x["rad"][1]))
              for gates in (ga, gb) for g in gates for x in g.get("a", ()) if isinstance(x, dict)]
    if len(angles) != len(coefficients):
        raise Rejected("coefficients")
    for value, vector in zip(angles, coefficients):
        if 2 * sum(c * w for c, w in zip(vector, symbols)) != value:
            raise Rejected("symbol_relation")
    count_a = sum(1 for g in ga for x in g.get("a", ()) if isinstance(x, dict))
    ra = _cert11._exponent_ranges(ga, iter(coefficients[:count_a]), len(symbols))
    rb = _cert11._exponent_ranges(gb, iter(coefficients[count_a:]), len(symbols))
    if strict:
        counts = [max(x[1], y[1]) - min(x[0], y[0]) + 1 for x, y in zip(ra, rb)]
    else:
        counts = [(x[1] - x[0]) + (y[1] - y[0]) + 1 for x, y in zip(ra, rb)]
    sizes = [1 << (k - 1).bit_length() for k in counts]
    from itertools import product

    for point in product(*[range(k) for k in counts]):
        ua = Operator(_cert11.to_qiskit(n, _cert11._substituted(ga, iter(coefficients[:count_a]), point, sizes))).data
        ub = Operator(_cert11.to_qiskit(n, _cert11._substituted(gb, iter(coefficients[count_a:]), point, sizes))).data
        if strict:
            ok = np.allclose(ua, ub, atol=1e-9)
        elif measured:
            ok = np.allclose(abs(ua), abs(ub), atol=1e-9) and all(
                np.linalg.matrix_rank(np.vstack([ua[y], ub[y]]), tol=1e-9) == 1 for y in range(2**n))
        else:
            k = int(np.argmax(abs(ua)))
            ok = np.allclose(ub, ub.flat[k] / ua.flat[k] * ua, atol=1e-9)
        if not ok:
            return False
    return tau >= 0


def emitted(result, evidence=None, verdict=None):
    info = result.details["certificate"]
    assert info["emitted"], info
    certificate = result.certificate
    assert certificate["qucert_version"] == "1.1" and info["version"] == "1.1"
    if evidence is not None:
        assert certificate["evidence"]["type"] == evidence == info["evidence"]
    if verdict is not None:
        assert result.verdict == verdict
    assert certificate["claim"]["verdict"] == result.verdict
    assert decide(certificate) is True
    json.loads(cert_module.dumps(certificate))  # no floats, writable
    return certificate


def rehash(certificate):
    for circuit in certificate["circuits"].values():
        circuit["sha256"] = cert_module.sha256({"gates": circuit["gates"], "num_qubits": circuit["num_qubits"]})
    certificate.pop("sha256", None)
    certificate["sha256"] = cert_module.sha256(certificate)
    return certificate


# --------------------------------------------------------------------------- cos and sin, fixed point


@pytest.mark.parametrize("p", [64, 128, 384])
def test_trig_is_within_one_unit(p):
    rng = random.Random(p)
    cases = [(Fraction(0), Fraction(m, 2**k)) for m, k in [(0, 0), (1, 0), (1, 1), (1, 2), (3, 2), (-5, 3), (7, 10)]]
    cases += [(Fraction(rng.uniform(-50, 50)), Fraction(0)) for _ in range(20)]
    cases += [(Fraction(0.3), Fraction(1, 8)), (Fraction(2**31 + 0.5), Fraction(0)), (Fraction(-1e-300), Fraction(0))]
    for r, d in cases:
        c, s = _certprove.trig(r, d, p)
        fine_c, fine_s = _certprove.trig(r, d, 384) if p < 384 else (None, None)
        angle = float(r) + math.pi * float(d)
        assert abs(c / 2**p - math.cos(angle)) < 1e-9 and abs(s / 2**p - math.sin(angle)) < 1e-9
        assert abs(c * c + s * s - 4**p) <= 4 * 2**p + 2
        if fine_c is not None:  # the high-precision value, itself within 2^-384, is within one unit
            assert abs(c * 2 ** (384 - p) - fine_c) <= 2 ** (384 - p) + 1
            assert abs(s * 2 ** (384 - p) - fine_s) <= 2 ** (384 - p) + 1


def test_trig_exact_values():
    p = 100
    assert _certprove.trig(Fraction(0), Fraction(0), p) == (2**p, 0)
    assert _certprove.trig(Fraction(0), Fraction(1, 2), p) == (0, 2**p)
    assert _certprove.trig(Fraction(0), Fraction(1), p) == (-(2**p), 0)
    assert _certprove.trig(Fraction(0), Fraction(-5, 2), p) == (0, -(2**p))


def _random_circuit(rng, n, depth, kind):
    clifford_angles = [math.pi / 2, -math.pi / 2, math.pi, 0.0, 3 * math.pi / 2]
    angles = [0.3, 0.4, -0.7, 1.1, math.pi / 4, math.pi / 2, 2.5]
    qc = QuantumCircuit(n)
    names = {
        "clifford": ["h", "s", "sdg", "x", "y", "z", "sx", "sxdg", "cx", "cz", "cy", "swap", "iswap", "rz", "rx", "ry",
                     "p", "rzz", "u", "r", "ocx"],
        "pp": ["x", "cx", "swap", "z", "s", "sdg", "t", "tdg", "p", "rz", "rzz", "cz", "cp", "crz", "ccz", "mcp",
               "ocx", "ocp"],
        "any": ["h", "s", "t", "x", "y", "sx", "cx", "cz", "swap", "iswap", "rz", "rx", "ry", "p", "rzz", "u", "r",
                "crx", "cp", "ch", "ccx", "cu", "u2"],
    }[kind]
    pick = (lambda: rng.choice(clifford_angles)) if kind == "clifford" else (lambda: rng.choice(angles))
    for _ in range(depth):
        q = rng.sample(range(n), min(n, 3))
        name = rng.choice(names)
        if name in ("h", "s", "sdg", "x", "y", "z", "sx", "sxdg", "t", "tdg"):
            getattr(qc, name)(q[0])
        elif name in ("rz", "rx", "ry", "p"):
            getattr(qc, name)(pick(), q[0])
        elif name == "u":
            qc.u(pick(), pick(), pick(), q[0])
        elif name == "u2":
            qc.u(math.pi / 2, pick(), pick(), q[0])
        elif name == "r":
            qc.r(pick(), pick(), q[0])
        elif len(q) < 2:
            qc.z(q[0])
        elif name in ("cx", "cz", "cy", "swap", "iswap", "ch"):
            getattr(qc, name)(q[0], q[1])
        elif name == "ocx":
            qc.cx(q[0], q[1], ctrl_state=0)
        elif name == "ocp":
            qc.cp(pick(), q[0], q[1], ctrl_state=0)
        elif name in ("rzz", "cp", "crz", "crx"):
            getattr(qc, name)(pick(), q[0], q[1])
        elif name == "cu":
            qc.cu(pick(), pick(), pick(), pick(), q[0], q[1])
        elif len(q) < 3:
            qc.cx(q[0], q[1])
        elif name == "ccx":
            qc.ccx(*q)
        elif name == "ccz":
            qc.ccz(*q)
        elif name == "mcp":
            qc.mcp(pick(), [q[0], q[1]], q[2])
    return qc


def test_lowering_keeps_the_unitary():
    rng = random.Random(3)
    for _ in range(40):
        n = rng.randint(1, 4)
        qc = _random_circuit(rng, n, 12, rng.choice(["any", "pp", "clifford"]))
        qc.global_phase = rng.choice([0.0, 0.4, math.pi / 2])
        width, gates = _cert11.lower(qc, "circuit")
        assert width == n
        assert np.allclose(Operator(_cert11.to_qiskit(n, gates)).data, Operator(qc).data, atol=1e-9)


def test_fixed_point_simulation_is_within_its_bound():
    rng = random.Random(5)
    for _ in range(15):
        n = rng.randint(1, 4)
        qc = _random_circuit(rng, n, 15, "any")
        _, gates = _cert11.lower(qc, "circuit")
        p = 96
        re, im = _certprove.simulate(gates, n, p, {0: (2**p, 0)})
        exact = Statevector(qc).data
        got = np.array([complex(a / 2**p, b / 2**p) for a, b in zip(re, im)])
        assert np.linalg.norm(got - exact) < 1e-12  # float truth; the bound itself is about 1e-26
        assert _certprove.epsilon(gates, n, p) < Fraction(1, 2**80)
        fine = _certprove.simulate(gates, n, 200, {0: (2**200, 0)})
        gap2 = sum((a * 2**104 - c) ** 2 + (b * 2**104 - d) ** 2 for a, b, c, d in zip(re, im, *fine))
        bound = _certprove.epsilon(gates, n, p) + _certprove.epsilon(gates, n, 200)
        assert Fraction(gap2, 4**200) <= bound * bound


# --------------------------------------------------------------------------- tableaux


def _pauli_matrix(n, x, z, s):
    X, Z, I = np.array([[0, 1], [1, 0]]), np.array([[1, 0], [0, -1]]), np.eye(2)
    out = np.array([[1]])
    for q in reversed(range(n)):  # qubit 0 is the least significant factor
        m = (X if (x >> q) & 1 else I) @ (Z if (z >> q) & 1 else I)
        out = np.kron(out, m)
    return 1j**s * out


def test_tableau_is_the_conjugation_action():
    rng = random.Random(11)
    for _ in range(30):
        n = rng.randint(1, 3)
        qc = _random_circuit(rng, n, 12, "clifford")
        _, gates = _cert11.lower(qc, "circuit")
        u = Operator(qc).data
        rows = _certprove.Tableau(n).apply(gates).rows()
        for q in range(n):
            for row, (x, z) in ((rows[q], (1 << q, 0)), (rows[n + q], (0, 1 << q))):
                assert np.allclose(u @ _pauli_matrix(n, x, z, 0) @ u.conj().T, _pauli_matrix(n, *row), atol=1e-9)


def test_postselection_probabilities():
    rng = random.Random(13)
    for _ in range(30):
        n = rng.randint(1, 4)
        qc = _random_circuit(rng, n, 10, "clifford")
        _, gates = _cert11.lower(qc, "circuit")
        state = _certprove.StabilizerState(_certprove.Tableau(n).apply(gates))
        psi = Statevector(qc).data
        outcome = rng.randrange(2**n)
        probability = Fraction(1)
        for q in rng.sample(range(n), n):
            probability *= state.postselect(q, (outcome >> q) & 1)
            if probability == 0:
                break
        assert abs(float(probability) - abs(psi[outcome]) ** 2) < 1e-9


def test_non_clifford_gates_are_outside_the_gate_set():
    for gate in ({"g": "t", "q": [0]}, {"g": "rz", "q": [0], "a": [[1, 2]]},
                 {"g": "rz", "q": [0], "a": [{"rad": [1, 2]}]}, {"g": "h", "q": [0], "c": [[1, 1]]},
                 {"g": "x", "q": [0], "c": [[1, 1], [2, 1]]}, {"g": "gphase", "q": [], "c": [[0, 1]], "a": [[1, 0]]}):
        with pytest.raises(_certprove.GateSet):
            _certprove.clifford_ops(gate)


def test_inverse_gates():
    rng = random.Random(17)
    for _ in range(20):
        n = rng.randint(1, 3)
        qc = _random_circuit(rng, n, 8, "any")
        _, gates = _cert11.lower(qc, "circuit")
        undone = [h for g in reversed(gates) for h in _certprove.inverse(g)]
        assert np.allclose(Operator(_cert11.to_qiskit(n, gates + undone)).data, np.eye(2**n), atol=1e-9)


# --------------------------------------------------------------------------- phase polynomials


def test_phase_polynomial_is_the_unitary():
    rng = random.Random(19)
    for _ in range(40):
        n = rng.randint(1, 4)
        qc = _random_circuit(rng, n, 12, "pp")
        qc.global_phase = rng.choice([0.0, 0.3])
        _, gates = _cert11.lower(qc, "circuit")
        poly = _certprove.PhasePolynomial(n).apply(gates)
        u = Operator(qc).data
        for x in range(2**n):
            y = sum(((bin(poly.mask[q] & x).count("1") + poly.const[q]) % 2) << q for q in range(n))
            r, d = poly.phase(x)
            expected = np.zeros(2**n, dtype=complex)
            expected[y] = np.exp(1j * (float(r) + math.pi * float(d)))
            assert np.allclose(u[:, x], expected, atol=1e-9)


def test_residue_recognises_identities_between_parities():
    zz = [{"g": "z", "q": [0]}, {"g": "z", "q": [1]}]
    cx = {"g": "x", "q": [1], "c": [[0, 1]]}
    folded = [cx, {"g": "z", "q": [1]}, cx]
    tau = Fraction(1, 10**8)
    assert _certprove.equivalence_phase_polynomial(zz, folded, 2, False, True, "pass", tau) is True
    # seven T gates on the parities of three bits make a CCZ-like identity only with the right signs
    t = lambda q: {"g": "t", "q": [q]}  # noqa: E731
    wrong = [t(0), t(1), cx, t(1), cx]
    assert _certprove.equivalence_phase_polynomial(wrong, [{"g": "s", "q": [0]}, {"g": "s", "q": [1]}], 2, False,
                                                   False, "pass", tau) is False
    ccz = [{"g": "z", "q": [2], "c": [[0, 1], [1, 1]]}]
    cs = lambda c, q: {"g": "s", "q": [q], "c": [[c, 1]]}  # noqa: E731
    csdg = lambda c, q: {"g": "sdg", "q": [q], "c": [[c, 1]]}  # noqa: E731
    cx01 = {"g": "x", "q": [1], "c": [[0, 1]]}
    built = [cs(1, 2), cx01, csdg(1, 2), cx01, cs(0, 2)]  # the textbook CCZ from controlled-S
    assert _certprove.equivalence_phase_polynomial(ccz, built, 3, False, True, "pass", tau) is True
    assert np.allclose(Operator(_cert11.to_qiskit(3, ccz)).data, Operator(_cert11.to_qiskit(3, built)).data)


# --------------------------------------------------------------------------- the source profile


def test_source_profile_reads_a_program_as_qiskit_does():
    text = (
        'OPENQASM 2.0;\ninclude "qelib1.inc";\n// comment\nqreg a[2];\nqreg b[1];\ncreg c[3];\n'
        "h a;\nu2(0, pi) b[0];\ncx a[0], b[0];\nrz(pi/4) a[1];\nu3(pi/2, -pi/8, 3*pi/4) a[0];\n"
        "crz(0.3 + 1e-3) a[1], b[0];\ncu1(-(pi/2)) a[0], a[1];\nccx a[0], a[1], b[0];\nrzz(.5) a[0], b[0];\n"
        "cu(0.1, 0.2, 0.3, pi/2) a[0], a[1];\nid a[0];\nbarrier a, b;\nmeasure a[1] -> c[2];\n"
    )
    n, gates = _certsource.lower(text, 10)
    assert n == 3
    loaded = QuantumCircuit.from_qasm_str(text)
    loaded.remove_final_measurements()
    assert np.allclose(Operator(_cert11.to_qiskit(n, gates)).data, Operator(loaded).data, atol=1e-12)
    assert gates[0] == {"g": "h", "q": [0]} and gates[1] == {"g": "h", "q": [1]}  # broadcast, in order
    assert gates[2]["a"][0] == [1, 1] and gates[2]["a"][2][:2] == [1, 0]         # u2: pi/2 without a float
    assert gates[4]["a"] == [[1, 2, struct.pack(">d", math.pi / 4).hex()]]
    assert gates[6]["a"][0] == {"rad": [Fraction(0.3 + 1e-3).numerator, str(Fraction(0.3 + 1e-3).denominator)],
                                "f": struct.pack(">d", 0.3 + 1e-3).hex()}
    assert gates[-1] == {"g": "gphase", "q": [], "c": [[0, 1]], "a": [[1, 1, struct.pack(">d", math.pi / 2).hex()]]}
    # the same gate list from the Qiskit object: the lowering of the emitter and of the profile agree
    assert _cert11.lower(QuantumCircuit.from_qasm_str(text), "circuit") == (n, gates)


@pytest.mark.parametrize("expression", ["pi/4", "3*pi/8", "-pi/2", "0.1+0.2", "2*pi/3-1e-2", "(1+2)*pi/(4*2)", "1/3",
                                        "-0.0", ".5e1", "7.", "pi*pi/pi", "1e-05"])
def test_expressions_are_evaluated_as_qiskit_evaluates_them(expression):
    ours = _certsource._evaluate(expression)
    theirs = QuantumCircuit.from_qasm_str(
        f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nrz({expression}) q[0];\n').data[0].operation.params[0]
    assert struct.pack(">d", ours) == struct.pack(">d", float(theirs))


@pytest.mark.parametrize("text", [
    "qreg q[1];\nh q[0];\n",                                               # no header
    "OPENQASM 2.0;\nqreg q[1];\nh q[0]",                                   # no final ;
    "OPENQASM 2.0;\nqreg q[1];\ngate foo a { h a; }\nfoo q[0];\n",         # a definition
    "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nmeasure q[0] -> c[0];\nh q[0];\n",   # a gate after a measurement
    "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif(c==1) x q[0];\n",
    "OPENQASM 2.0;\nqreg q[1];\nreset q[0];\n",
    "OPENQASM 2.0;\nqreg q[2];\ncx q[0], q[0];\n",
    "OPENQASM 2.0;\nqreg q[1];\nrz(sin(1)) q[0];\n",
    "OPENQASM 2.0;\nqreg q[1];\nrz(1/0) q[0];\n",
    "OPENQASM 2.0;\nqreg q[1];\nrz(2^3) q[0];\n",
    "OPENQASM 2.0;\nqreg q[1];\nrxx(0.1) q[0], q[0];\n",
    "OPENQASM 2.0;\nqreg q[1];\nh q[1];\n",
    "OPENQASM 2.0;\nqreg q[1];\nh q[0];\nqreg r[1];\n",
    "OPENQASM 2.0;\nqreg q[1];\nrz(1e40) q[0];\n",
    "OPENQASM 2.0;\ncreg c[1];\n",
    "OPENQASM 3.0;\nqubit[1] q;\n",
])
def test_out_of_profile_programs(text):
    with pytest.raises(_certsource.OutOfProfile):
        _certsource.lower(text, 10)


def test_export_lowers_back_to_the_gate_list():
    rng = random.Random(23)
    exported = 0
    for _ in range(60):
        n = rng.randint(1, 4)
        qc = _random_circuit(rng, n, 10, rng.choice(["any", "pp", "clifford"]))
        _, gates = _cert11.lower(qc, "circuit")
        try:
            text = _certsource.export(n, gates)
        except _certsource.OutOfProfile:
            continue
        exported += 1
        assert _certsource.lower(text, 10) == (n, gates)
        assert np.allclose(Operator(QuantumCircuit.from_qasm_str(text)).data, Operator(qc).data, atol=1e-9)
    assert exported >= 10
    for gate in ({"g": "iswap", "q": [0, 1]}, {"g": "x", "q": [0], "c": [[1, 0]]},
                 {"g": "gphase", "q": [], "a": [[1, 1]]}, {"g": "p", "q": [0], "a": [[1, 2]]}):
        with pytest.raises(_certsource.OutOfProfile):
            _certsource.export(2, [gate])


def test_read_angle():
    f = lambda x: struct.pack(">d", x).hex()  # noqa: E731
    assert _certsource.read_angle(math.pi / 4, 10) == [1, 2, f(math.pi / 4)]
    assert _certsource.read_angle(-3 * math.pi, 10) == [-3, 0, f(-3 * math.pi)]
    assert _certsource.read_angle(0.0, 10) == [0, 0, f(0.0)] and _certsource.read_angle(-0.0, 10) == [0, 0, f(-0.0)]
    assert _certsource.read_angle(0.3, 10) == {"rad": [5404319552844595, "18014398509481984"], "f": f(0.3)}
    assert _certsource.read_angle(math.pi / 4 * (1 + 1e-12), 10)["f"] == f(math.pi / 4 * (1 + 1e-12))
    assert _certsource.read_angle(4e-16, 10, gphase=True) == [0, 0, f(4e-16)]
    assert "rad" in _certsource.read_angle(4e-16, 10)
    with pytest.raises(_certsource.OutOfProfile):
        _certsource.read_angle(1e12, 10)
    # a float that section 5 accepts is read as that grid point, and one it rejects is not read as any
    for x in (math.pi / 1024, 5 * math.pi / 8, math.pi * 2**20):
        angle = _certsource.read_angle(x, 10)
        if isinstance(angle, list):
            assert cert_module.angle_shift(angle) <= 8 * Fraction(math.ulp(x))


# --------------------------------------------------------------------------- emission: equivalence


def _unitary_distance(a, b, phase):
    ua, ub = Operator(a).data, Operator(b).data
    if not phase:
        return float(np.linalg.norm(ub - ua, 2))
    trace = np.trace(ua.conj().T @ ub)
    c = trace / abs(trace) if abs(trace) > 1e-12 else 1.0
    return float(np.linalg.norm(ub - c * ua, 2))


def test_interval_certificate_for_merged_rotations():
    a = QuantumCircuit(2)
    a.rx(0.3, 0)
    a.rx(0.4, 0)
    a.cx(0, 1)
    b = QuantumCircuit(2)
    b.rx(0.7, 0)
    b.cx(0, 1)
    certificate = emitted(qassert.equiv(a, b, certificate=True), "interval", "pass")
    assert certificate["requires"] == ["rational-angles", "source-text"]
    assert certificate["claim"]["scope"] == "float" and "phase" in certificate["evidence"]
    assert certificate["circuits"]["a"]["source"]["text"].splitlines()[3:] == ["rx(0.3) q[0];", "rx(0.4) q[0];",
                                                                               "cx q[0],q[1];"]
    strict = emitted(qassert.equiv(a, b, certificate=True, up_to_global_phase=False), "interval", "pass")
    assert "phase" not in strict["evidence"] and strict["claim"]["up_to_global_phase"] is False
    b.rx(0.01, 1)
    failing = emitted(qassert.equiv(a, b, certificate=True), "interval", "fail")
    assert set(failing["evidence"]["witness"]) == {"x", "y", "s"}
    # the 1.0 schema does not take these files, the 1.1 schema takes 1.0 files
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.Draft202012Validator(SCHEMA_10).validate(certificate)


def test_symbolic_certificate_for_an_exact_identity():
    a = QuantumCircuit(2)
    a.h(0)
    a.rz(0.3, 0)
    a.h(0)
    a.cx(0, 1)
    b = QuantumCircuit(2)
    b.rx(0.3, 0)
    b.cx(0, 1)
    certificate = emitted(qassert.equiv(a, b, certificate=True), "symbolic", "pass")
    assert certificate["evidence"]["coefficients"] == [[1], [1]]
    assert certificate["evidence"]["symbols"] == [[5404319552844595, "36028797018963968"]]
    emitted(qassert.equiv(a, b, certificate=True, compare="measured"), "symbolic", "pass")
    emitted(qassert.equiv(a, b, certificate=True, up_to_global_phase=False), "symbolic", "pass")
    broken = copy.deepcopy(certificate)
    broken["evidence"]["coefficients"][0] = [2]
    with pytest.raises(Rejected, match="symbol_relation"):
        decide(rehash(broken))
    wrong = copy.deepcopy(certificate)  # consistent symbols, false identity: h rz(0.3) against rx(0.3)
    wrong["circuits"]["a"]["gates"].pop(2)
    wrong["circuits"]["a"].pop("source")
    assert decide(rehash(wrong)) is False


def test_stabilizer_certificates_for_wide_clifford_circuits():
    n = 120
    a = QuantumCircuit(n)
    a.h(0)
    for i in range(n - 1):
        a.cx(i, i + 1)
    a.s(7)
    a.cz(3, 99)
    a.rz(math.pi / 2, 50)
    b = a.copy()
    b.h(1)
    b.h(1)
    certificate = emitted(qassert.equiv(a, b, certificate=True), "stabilizer-tableau", "pass")
    assert certificate["requires"] == ["source-text", "wide"]
    assert certificate["evidence"] == {"type": "stabilizer-tableau"}
    b.z(64)
    emitted(qassert.equiv(a, b, certificate=True), "stabilizer-tableau", "fail")
    flipped = copy.deepcopy(certificate)
    flipped["claim"]["verdict"] = "fail"
    assert decide(rehash(flipped)) is False


def test_phase_polynomial_certificates():
    n = 90
    a = QuantumCircuit(n)
    b = QuantumCircuit(n)
    for i in range(n - 1):
        a.cx(i, n - 1)
        b.cx(i, n - 1)
    a.t(n - 1)
    a.rz(0.3, n - 1)
    a.t(n - 1)
    b.rz(0.3, n - 1)
    b.s(n - 1)
    for i in reversed(range(n - 1)):
        a.cx(i, n - 1)
        b.cx(i, n - 1)
    certificate = emitted(qassert.equiv(a, b, certificate=True), "phase-polynomial", "pass")
    assert certificate["requires"] == ["rational-angles", "source-text", "wide"]
    b.rz(1e-3, 5)
    failing = emitted(qassert.equiv(a, b, certificate=True), "phase-polynomial", "fail")
    assert set(failing["evidence"]["witness"]) == {"x", "y"}
    b.x(3)
    plain = emitted(qassert.equiv(a, b, certificate=True), "phase-polynomial", "fail")
    assert "witness" not in plain["evidence"]


def test_random_equivalences_agree_with_numpy():
    rng = random.Random(29)
    kinds = {"interval": 0, "symbolic": 0, "stabilizer-tableau": 0, "phase-polynomial": 0}
    for trial in range(24):
        kind = ["any", "clifford", "pp"][trial % 3]
        n = rng.randint(1, 3)
        a = _random_circuit(rng, n, rng.randint(1, 8), kind)
        b = a.copy() if rng.random() < 0.5 else _random_circuit(rng, n, rng.randint(1, 8), kind)
        if rng.random() < 0.5:
            b.rz(0.25, 0)
            b.rz(-0.25, 0)
        for phase in (True, False):
            result = qassert.equiv(a, b, certificate=True, up_to_global_phase=phase)
            if result.verdict not in ("pass", "fail") or not result.details["certificate"]["emitted"]:
                continue
            certificate = emitted(result)
            kinds[certificate["evidence"]["type"]] += 1
            distance = _unitary_distance(a, b, phase)
            assert (distance <= 1e-8) == (result.verdict == "pass") or (phase and result.verdict == "fail")
    assert all(count > 0 for name, count in kinds.items() if name != "symbolic"), kinds


# --------------------------------------------------------------------------- emission: states


def test_state_certificates():
    ghz = QuantumCircuit(80)
    ghz.h(0)
    for i in range(79):
        ghz.cx(i, i + 1)
    ghz.measure_all()
    certificate = emitted(qassert.assert_state(ghz, "ghz", certificate=True), "stabilizer-tableau", "pass")
    assert certificate["claim"]["target"] == {"kind": "circuit", "circuit": "target", "logical_qubits": 80}
    assert "measure" not in certificate["circuits"]["circuit"]["source"]["text"]
    probabilities = emitted(qassert.assert_state(ghz, {"0" * 80: 0.5, "1" * 80: 0.5}, certificate=True),
                            "stabilizer-tableau", "pass")
    entries = probabilities["claim"]["target"]["entries"]
    assert entries == [[0, [1, 2]], [str(2**80 - 1), [1, 2]]]
    emitted(qassert.assert_state(ghz, "zero", qubits=[0, 79], certificate=True), "stabilizer-tableau", "fail")
    emitted(qassert.assert_state(ghz, "ghz", qubits=[5, 6], certificate=True), "stabilizer-tableau", "fail")

    rotated = QuantumCircuit(3)
    rotated.ry(0.3, 0)
    rotated.cx(0, 1)
    rotated.rz(1.1, 2)
    target = QuantumCircuit(3)
    target.ry(0.3, 0)
    target.cx(0, 1)
    target.p(1.1, 2)  # differs from rz(1.1) on |0> by a global phase only
    relaxed = emitted(qassert.assert_state(rotated, target, certificate=True), "interval", "pass")
    assert relaxed["claim"]["up_to_global_phase"] is True
    emitted(qassert.assert_state(rotated, target, up_to_global_phase=False, certificate=True), "interval", "fail")
    emitted(qassert.assert_state(rotated, "zero", qubits=[2], certificate=True), "interval", "pass")
    emitted(qassert.assert_state(rotated, "zero", qubits=[0], certificate=True), "interval", "fail")
    weights = {"000": 8009 / 8192, "011": 183 / 8192}
    emitted(qassert.assert_state(rotated, weights, atol=1e-4, certificate=True), "interval", "pass")


def test_random_states_agree_with_numpy():
    rng = random.Random(31)
    for _ in range(12):
        n = rng.randint(1, 3)
        a = _random_circuit(rng, n, rng.randint(1, 8), "any")
        b = a.copy() if rng.random() < 0.5 else _random_circuit(rng, n, 5, "any")
        result = qassert.assert_state(a, b, certificate=True)
        certificate = emitted(result)
        fidelity = abs(Statevector(a).inner(Statevector(b))) ** 2
        assert (math.sqrt(max(0.0, 1 - fidelity)) <= 1e-6) == (result.verdict == "pass")
        assert certificate["claim"]["logical_qubits"] == n


# --------------------------------------------------------------------------- what has no 1.1 certificate


def test_reasons_when_no_certificate_exists():
    a = QuantumCircuit(9)
    for q in range(9):
        a.h(q)
        a.rx(0.3, q)
    b = a.copy()
    result = qassert.equiv(a, b, certificate=Request(version_1_2=False))
    info = result.details["certificate"]
    assert result.verdict == "pass" and not info["emitted"] and result.certificate is None
    assert "No version 1.1 certificate either" in info["reason"] and "more than 8 qubits" in info["reason"]
    # (a rewrite proof, version 1.2, exists for this pair: tests/test_zx.py)
    assert qassert.equiv(a, b, certificate=True).certificate["qucert_version"] == "1.2"
    off = qassert.equiv(a, b, certificate=Request(version_1_1=False))
    assert "1.1" not in off.details["certificate"]["reason"]


def test_exact_engine_certificates_carry_the_text_unless_opted_out():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    plain = qassert.assert_state(qc, "bell", engine="exact", certificate=Request(link_source=False))
    assert plain.certificate["qucert_version"] == "1.0" and "requires" not in plain.certificate
    jsonschema.Draft202012Validator(SCHEMA_10).validate(plain.certificate)
    jsonschema.Draft202012Validator(SCHEMA).validate(plain.certificate)
    assert plain.details["certificate"]["source_text"] == []
    assert set(plain.details["certificate"]["source_not_linked"]) == {"circuit", "target"}
    assert all("not asked for" in note for note in plain.certificate["context"]["sources"].values())
    # the default (certificate=True) and an explicit request give the same certificate
    default = qassert.assert_state(qc, "bell", engine="exact", certificate=True).certificate
    linked = qassert.assert_state(qc, "bell", engine="exact", certificate=Request(link_source=True))
    assert default == linked.certificate and "source_not_linked" not in linked.details["certificate"]
    certificate = linked.certificate
    assert certificate["qucert_version"] == "1.1" and certificate["requires"] == ["source-text"]
    assert certificate["evidence"] == plain.certificate["evidence"] and certificate["claim"] == plain.certificate["claim"]
    assert linked.confidence == "proven" and linked.details["certificate"]["source_text"] == ["circuit", "target"]
    text = certificate["circuits"]["circuit"]["source"]["text"]
    assert _certsource.lower(text, 10) == (2, certificate["circuits"]["circuit"]["gates"])
    jsonschema.Draft202012Validator(SCHEMA).validate(certificate)
    body = {k: v for k, v in certificate.items() if k != "sha256"}
    assert cert_module.sha256(body) == certificate["sha256"]


# --------------------------------------------------------------------------- adversarial files


def test_tampered_certificates_are_not_accepted():
    a = QuantumCircuit(2)
    a.rz(0.3, 0)
    a.cx(0, 1)
    a.rz(0.4, 1)
    a.cx(0, 1)
    b = QuantumCircuit(2)
    b.rzz(0.4, 0, 1)
    b.rz(0.3, 0)
    certificate = emitted(qassert.equiv(a, b, certificate=True, up_to_global_phase=False), "phase-polynomial", "pass")
    changed = copy.deepcopy(certificate)
    changed["claim"]["atol"] = [1, 2]
    with pytest.raises(Rejected, match="hash_mismatch"):
        decide(changed)
    extra = copy.deepcopy(certificate)
    extra["circuits"]["a"]["gates"].append({"g": "z", "q": [0]})
    with pytest.raises(Rejected, match="source_mismatch"):
        decide(rehash(extra))
    extra["circuits"]["a"].pop("source")
    assert decide(rehash(extra)) is False  # and without the text the claim itself is false
    lying = copy.deepcopy(certificate)
    lying["requires"] = ["source-text"]
    with pytest.raises(Rejected, match="requires"):
        decide(rehash(lying))
    text = copy.deepcopy(certificate)
    source = text["circuits"]["a"]["source"]
    source["text"] = source["text"].replace("rz(0.3)", "rz(0.30000001)")
    source["sha256"] = hashlib.sha256(source["text"].encode()).hexdigest()
    source["size"] = len(source["text"])
    with pytest.raises(Rejected, match="source_mismatch"):
        decide(rehash(text))


# --------------------------------------------------------------------------- the examples of the specification


def _examples(folder):
    return sorted((EXAMPLES / folder).glob("*.json"))


@pytest.mark.parametrize("path", _examples(""), ids=lambda p: p.name)
def test_hand_written_examples_are_proven(path):
    certificate = json.loads(path.read_text(encoding="utf-8"))
    assert certificate["qucert_version"] == "1.1"
    assert decide(certificate) is True


@pytest.mark.parametrize("path", _examples("invalid"), ids=lambda p: p.name)
def test_invalid_examples_are_rejected(path):
    certificate = json.loads(path.read_text(encoding="utf-8"))
    expected = certificate["context"]["description"].rstrip(".").split()[-1]
    assert expected in ("not_proven", "symbol_relation", "source_mismatch", "gate_set")
    if expected == "not_proven":
        assert decide(certificate) is False
    else:
        with pytest.raises(Rejected, match=expected):
            decide(certificate)


def test_emitted_examples_regenerate_byte_for_byte(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("qucert_examples_11", EXAMPLES / "emitted" / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    written = module.generate(tmp_path)
    committed = _examples("emitted")
    assert sorted(p.name for p in written) == [p.name for p in committed] and len(committed) == 14
    for path in committed:
        assert (tmp_path / path.name).read_bytes() == path.read_bytes(), (
            f"{path.name} differs from what qassert emits now; run python docs/examples/v1.1/emitted/generate.py"
        )
        certificate = json.loads(path.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator(SCHEMA).validate(certificate)
        for name, circuit in certificate["circuits"].items():
            text = circuit["source"]["text"]
            assert _certsource.lower(text, 10) == (circuit["num_qubits"], circuit["gates"])
            stem = circuit["source"].get("name")
            if stem:  # the bytes of the file that was given
                assert (EXAMPLES / "emitted" / "sources" / stem).read_text(encoding="utf-8") == text
        if certificate["evidence"]["type"] == "phase":
            assert decide_linked(certificate)
        elif certificate["evidence"]["type"] != "recompute":
            assert decide(certificate) is True
    idle = json.loads((EXAMPLES / "emitted" / "idle-linked-exact-equiv-pass.json").read_text(encoding="utf-8"))
    assert idle["circuits"]["a"]["num_qubits"] == 5 and idle["context"]["lowering"]["idle_qubits_kept"] == 3
    cu = json.loads((EXAMPLES / "emitted" / "cu-linked-exact-equiv-pass.json").read_text(encoding="utf-8"))
    assert [g["g"] for g in cu["circuits"]["a"]["gates"]] == ["u", "gphase"]


# --------------------------------------------------------------------------- the command line


def test_cli_writes_a_1_1_certificate_with_the_users_program(tmp_path, capsys):
    from qassert.cli import main

    a, b, out = tmp_path / "a.qasm", tmp_path / "b.qasm", tmp_path / "proof.json"
    a.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nrx(0.3) q[0];\nrx(pi/5) q[0];\ncx q[0],q[1];\n')
    b.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nrx(0.3 + pi/5) q[0];\ncx q[0],q[1];\n')
    code = main(["equiv", str(a), str(b), "--certificate", str(out)])
    report = json.loads(capsys.readouterr().out)
    assert code == 0 and report["verdict"] == "pass"
    certificate = json.loads(out.read_text(encoding="utf-8"))
    assert certificate["qucert_version"] == "1.1" and certificate["evidence"]["type"] == "interval"
    assert certificate["circuits"]["a"]["source"]["text"] == a.read_text()
    assert certificate["circuits"]["b"]["source"]["sha256"] == hashlib.sha256(b.read_bytes()).hexdigest()
    assert "byte for byte" in certificate["context"]["sources"]["a"]
    assert decide(certificate) is True
    # a circuit the exact engine takes gets its 1.0 evidence with the user's program (by default, and with the
    # accepted no-op --certificate-source); --no-certificate-source keeps the 1.0 file
    t = tmp_path / "t.qasm"
    t.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\nt q[0];\nt q[0];\n')
    s = tmp_path / "s.qasm"
    s.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\ns q[0];\n')
    for flags in ([], ["--certificate-source"]):
        assert main(["equiv", str(t), str(s), "--certificate", str(out), *flags]) == 0
        report = json.loads(capsys.readouterr().out)
        assert report["details"]["certificate"]["source_text"] == ["a", "b"]
        linked = json.loads(out.read_text())
        assert linked["qucert_version"] == "1.1" and linked["evidence"]["type"] == "phase"
        assert linked["circuits"]["a"]["source"]["text"] == t.read_text()
        assert decide_linked(linked)
    assert main(["equiv", str(t), str(s), "--certificate", str(out), "--no-certificate-source"]) == 0
    report = json.loads(capsys.readouterr().out)
    plain = json.loads(out.read_text())
    assert plain["qucert_version"] == "1.0" and "text" not in plain["circuits"]["a"]["source"]
    assert plain["circuits"]["a"]["source"]["sha256"] == hashlib.sha256(t.read_bytes()).hexdigest()
    assert set(report["details"]["certificate"]["source_not_linked"]) == {"a", "b"}
    # one or the other
    assert main(["equiv", str(t), str(s), "--certificate", str(out), "--certificate-source",
                 "--no-certificate-source"]) != 0
    assert "not allowed with argument" in capsys.readouterr().out


# --------------------------------------------------------------------------- gates by class, the profile on tokens


def test_gates_are_recognised_by_class_not_by_name():
    from qiskit import qasm2
    from qiskit.circuit.library import UnitaryGate

    # a gate that is only *called* s: its definition is sdg
    body = QuantumCircuit(1, name="s")
    body.sdg(0)
    circuit = QuantumCircuit(1)
    circuit.h(0)
    circuit.append(body.to_gate(), [0])
    circuit.rz(0.3, 0)
    n, gates = _cert11.lower(circuit, "circuit")
    assert [gate["g"] for gate in gates] == ["h", "sdg", "rz"]
    assert np.allclose(Operator(_cert11.to_qiskit(n, gates)).data, Operator(circuit).data)
    # a program that defines its own h (really an x)
    loaded = qasm2.loads("OPENQASM 2.0;\ngate h a { U(pi,0,pi) a; }\nqreg q[1];\nh q[0];\nU(0,0,0.3) q[0];\n")
    n, gates = _cert11.lower(loaded, "circuit")
    assert gates[0]["g"] == "u"
    assert np.allclose(Operator(_cert11.to_qiskit(n, gates)).data, Operator(loaded).data)
    # the certificate is about the circuit that was given
    reference = QuantumCircuit(1)
    reference.h(0)
    reference.s(0)
    reference.rz(0.3, 0)
    result = qassert.assert_state(circuit, reference, certificate=True, engine="statevector")
    assert result.verdict == "fail"
    assert decide(result.certificate) is True and result.certificate["claim"]["verdict"] == "fail"
    assert [gate["g"] for gate in result.certificate["circuits"]["circuit"]["gates"]] == ["h", "sdg", "rz"]
    # a gate given by a float matrix has no exact gate list
    matrix = QuantumCircuit(1)
    matrix.append(UnitaryGate(Operator(reference).data), [0])
    with pytest.raises(_cert11.Declined, match="floating-point matrix"):
        _cert11.lower(matrix, "circuit")
    # a controlled gate that carries idle qubits is not "x with controls on everything else"
    wide = QuantumCircuit(3)
    wide.append(body.to_gate().control(2), [0, 1, 2])
    n, gates = _cert11.lower(wide, "circuit")
    assert np.allclose(Operator(_cert11.to_qiskit(n, gates)).data, Operator(wide).data)


HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'


@pytest.mark.parametrize("text", [
    HEADER + "qreg q[1];\nrz(" + "(" * 5000 + "1" + ")" * 5000 + ") q[0];\n",   # nesting: a limit, not a crash
    HEADER + "qreg q[1];\nrz(" + "(" * 33 + "1" + ")" * 33 + ") q[0];\n",
    HEADER + "qreg q[1];\nrz(1/1e999) q[0];\n",                # an infinite intermediate value
    HEADER + "qreg q[1];\nrz(1e999-1e999) q[0];\n",
    HEADER + "qreg q[1];\nrz(1e200*1e200/1e300) q[0];\n",
    HEADER + "qreg q[1];\nrz(" + "1" * 65 + ") q[0];\n",       # a number of more than 64 characters
    HEADER + "qreg q[1];\x0bh q[0];\n",                        # a character outside the profile
    HEADER + "qreg q[1];\nh q[0];\x00\n",
    HEADER + "qreg q[1];\nh q[0]; // caf\u00e9\n",
    HEADER + "qreg q[2];\nh q[01];\n",                         # integers have one spelling
    HEADER + "qreg q[1e0];\nh q[0];\n",
    HEADER + "qreg q[1];\nh q[" + "0" * 5000 + "];\n",
    HEADER + "qreg q[1];\nid q[0];\nqreg r[1];\n",             # a qreg after a gate statement
    HEADER + "qreg q[1];\nbarrier q;\nqreg r[1];\n",
    HEADER + "qreg q[1];\nh() q[0];\n",
    HEADER + "qreg q[1];\nh q[0] q[0];\n",
    HEADER + "qreg q[1];\nh q[0],;\n",
    HEADER + "qreg q[1];\ncreg c[999999999];\nmeasure q -> c;\n",
    HEADER + "qreg q[1];\ncreg c[1];\nmeasure q[0] - > c[0];\n",
    HEADER + "qreg q[1];\nrz(2pi) q[0];\n",
    HEADER + "qreg Q[1];\nh Q[0];\n",
    'OPENQASM 2.00;\nqreg q[1];\n',
    'OPENQASM 2.0;\ninclude "other.inc";\nqreg q[1];\n',
    HEADER + "qreg q[1];\nh q[0];;\n",
])
def test_out_of_profile_texts_are_refused_without_crashing(text):
    with pytest.raises(_certsource.OutOfProfile):
        _certsource.lower(text, 10)


def test_the_profile_is_defined_on_tokens():
    # white space is optional between tokens and a comment ends at the line feed only
    dense = 'OPENQASM 2.0;include"qelib1.inc";qreg q[2];creg c[2];cx q[0],q[1];rz(-pi/2)q[0];measure q->c;'
    spaced = ('OPENQASM  2.0 ;\r\n include "qelib1.inc" ;\n qreg q [ 2 ] ; creg c [ 2 ] ;\n cx q [ 0 ] , q [ 1 ] ;\n'
              '\trz ( - pi / 2 ) q [ 0 ] ; // h q[1];\r h q[1];\n measure q -> c ;\n')
    expected = (2, [{"g": "x", "q": [1], "c": [[0, 1]]},
                    {"g": "rz", "q": [0], "a": [[-1, 1, struct.pack(">d", -math.pi / 2).hex()]]}])
    assert _certsource.lower(dense, 10) == expected
    assert _certsource.lower(spaced, 10) == expected
    # signs belong to the atom and are applied without recursion
    assert _certsource._evaluate("-" * 100001 + "1") == -1.0
    assert _certsource._evaluate("--pi/2") == math.pi / 2
    # a text of a few bytes cannot make the lowering run away
    bomb = HEADER + "qreg a[8192];\nqreg b[8192];\n" + "cx a,b;\n" * 100
    with pytest.raises(_certsource.OutOfProfile, match="more than 1000 gates"):
        _certsource.lower(bomb, 10, max_gates=1000)
    assert len(_certsource.lower(HEADER + "qreg a[8192];\nqreg b[8192];\ncx a,b;\n", 10)[1]) == 8192


def test_angles_in_radians_are_dyadic_and_long_targets_are_charged():
    # 16.3: the denominator of an angle in radians is a power of two of at most 2^1100
    rng = random.Random(5)
    for x in [5e-324, 2.2250738585072014e-308, 0.3, 1e-9, 1234.5678, -4294967295.999] + [
            rng.uniform(-10, 10) * 10.0 ** rng.randint(-300, 5) for _ in range(200)]:
        for value in (x, x / 2):
            angle = _certsource.read_angle(value, 10)
            if isinstance(angle, dict):
                den = cert_module.integer_value(angle["rad"][1])
                assert den & (den - 1) == 0 and den <= 2**1100
    # section 23: the common denominator of a probabilities target is part of the work (Pq)
    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    result = qassert.assert_state(bell, {"00": 0.5, "11": 0.5}, certificate=True, engine="statevector")
    certificate = copy.deepcopy(result.certificate)
    assert certificate["evidence"]["type"] == "stabilizer-tableau"
    small = _cert11.estimated_work(certificate)
    big = 3**2000
    certificate["claim"]["target"]["entries"] = [[0, [str((big - 1) // 2), str(big)]], [3, [str((big + 1) // 2), str(big)]]]
    words = big.bit_length() // 64 + 1
    assert _cert11.estimated_work(certificate) >= small + 4 * words


# --------------------------------------------------------------------------- clarifications of section 28


RESERVED_WORDS = ("OPENQASM include qreg creg gate opaque barrier measure reset if U CX pi sin cos tan exp ln sqrt "
                  "id x y z h s sdg t tdg sx sxdg swap cx cy cz ch csx ccx c3x c4x cswap p u1 rz rx ry rzz u3 u u2 "
                  "cp cu1 crz crx cry cu3 cu u0 rxx rccx rc3x c3sqrtx").split()


def test_reserved_words_are_not_register_names():
    assert _certsource.RESERVED == set(RESERVED_WORDS)
    for word in RESERVED_WORDS:
        if not word[0].islower():
            continue  # never a name: names start with a lower-case letter
        for text in (HEADER + f"qreg {word}[1];\n", HEADER + f"qreg q[1];\ncreg {word}[1];\n"):
            with pytest.raises(_certsource.OutOfProfile):
                _certsource.lower(text, 10)
    for name in ("pI", "hh", "cX", "qreg1", "iF", "u4", "openqasm"):
        assert _certsource.lower(HEADER + f"qreg {name}[2];\ncreg c_{name}[2];\nh {name}[1];\n", 10) == (
            2, [{"g": "h", "q": [1]}])
    # the header is two tokens; greedy tokens make `OPENQASM2.0` one word and a number
    for head in ("OPENQASM2.0;", "OPENQASM 2;", "OPENQASM 2.0e0;", "OPENQASM 2 .0;"):
        with pytest.raises(_certsource.OutOfProfile):
            _certsource.lower(head + "\nqreg q[1];\n", 10)
    # barrier operands may repeat, differ in size and be measured; a gate without parameters has no parentheses
    assert _certsource.lower(HEADER + "qreg a[1];\nqreg b[2];\ncreg c[1];\nmeasure a -> c;\nmeasure a[0] -> c[0];\n"
                             "barrier a, b, b[0], a[0];\n", 10) == (3, [])
    for body in ("qreg q[1];\nh() q[0];\n", "qreg q[1];\nh(1) q[0];\n", "qreg q[1];\nrx() q[0];\n",
                 "qreg q[1];\nrx(4294967296) q[0];\n", "qreg q[1];\nrx(" + "(" * 33 + "1" + ")" * 33 + ") q[0];\n"):
        with pytest.raises(_certsource.OutOfProfile):
            _certsource.lower(HEADER + body, 10)
    assert _certsource.lower(HEADER + "qreg q[1];\nrx(" + "(" * 32 + "1" + ")" * 32 + ") q[0];\n", 10)[0] == 1


def test_the_gate_list_of_cu_is_the_lowering_of_section_22_3():
    from qiskit import qasm2
    from qiskit.circuit.library import CUGate

    zero = struct.pack(">d", 0.0).hex()
    text = HEADER + "qreg q[2];\ncu(pi/2,0,0,0) q[0],q[1];\n"
    n, gates = _certsource.lower(text, 10)
    assert [g["g"] for g in gates] == ["u", "gphase"]
    assert gates[1] == {"g": "gphase", "q": [], "c": [[0, 1]], "a": [[0, 0, zero]]}
    circuit = qasm2.loads(text, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    # the exact engine and the 1.1 lowering both write the two gates, so the caller's text is the source
    assert _cert11.lower(circuit, "circuit") == (n, gates)
    sources = {name: cert_module.source_info(text, "openqasm2") for name in ("a", "b")}
    linked = qassert.equiv(circuit, circuit.copy(), engine="exact",
                           certificate=Request(sources=sources)).certificate
    assert linked["evidence"]["type"] == "phase"
    for name in ("a", "b"):
        assert linked["circuits"][name]["gates"] == gates
        assert linked["circuits"][name]["source"]["text"] == text
        assert "byte for byte" in linked["context"]["sources"][name]
    assert decide_linked(linked)
    # without a text of the caller, the exported program is a `cu` statement that lowers back
    qc = QuantumCircuit(3)
    qc.append(CUGate(math.pi / 2, 0.0, math.pi / 4, 0.0), [2, 0])
    qc.append(CUGate(0.3, 0.0, 0.0, math.pi / 8), [0, 1])
    n, gates = _cert11.lower(qc, "circuit")
    exported = _certsource.export(n, gates)
    assert exported.count("cu(") == 2 and "cu3" not in exported
    assert _certsource.lower(exported, 10) == (n, gates)
    back = qasm2.loads(exported, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS)
    assert np.allclose(Operator(back).data, Operator(qc).data)
    # a controlled u that is not followed by its phase is still a cu3
    assert "cu3(" in _certsource.export(2, gates[:1] and [dict(gates[0], q=[0], c=[[1, 1]])])


def decide_linked(certificate):
    """A linked certificate of the exact engine (1.0 evidence in a 1.1 file): hashes, `requires`, the source texts
    and, with numpy, the evidence."""
    jsonschema.Draft202012Validator(SCHEMA).validate(certificate)
    body = {k: v for k, v in certificate.items() if k != "sha256"}
    assert cert_module.sha256(body) == certificate["sha256"]
    max_k = certificate["angle_rule"]["max_k"]
    for circuit in certificate["circuits"].values():
        assert cert_module.sha256({"gates": circuit["gates"], "num_qubits": circuit["num_qubits"]}) == circuit["sha256"]
        text = circuit.get("source", {}).get("text")
        if text is not None:
            assert _certsource.lower(text, max_k) == (circuit["num_qubits"], circuit["gates"])
    claim, evidence = certificate["claim"], certificate["evidence"]
    a, b = (certificate["circuits"][claim[x]] for x in ("a", "b"))
    n = a["num_qubits"]
    assert n == b["num_qubits"]
    ua, ub = (Operator(_cert11.to_qiskit(n, c["gates"])).data for c in (a, b))
    zeta = np.exp(2j * np.pi / certificate["ring_order"])
    if evidence["type"] == "phase":
        assert claim["verdict"] == "pass" and np.allclose(ub, zeta ** evidence["power"] * ua, atol=1e-9)
    elif evidence["type"] == "row_phases":
        assert claim["verdict"] == "pass" and len(evidence["powers"]) == 2**n
        for row, power in enumerate(evidence["powers"]):
            assert np.allclose(ub[row], zeta**power * ua[row], atol=1e-9)
    elif evidence["type"] == "witness":
        assert claim["verdict"] == "fail"
        x, y, s = evidence["x"], evidence["y"], evidence["s"]
        w = np.zeros(2**n, dtype=complex)
        w[x] = 1
        if x != y:
            w[y] = 1j**s
            w /= math.sqrt(2)
        v = np.vdot(ua @ w, ub @ w)
        tau = float(_tau(claim, cert_module.shift_bound(a["gates"]) + cert_module.shift_bound(b["gates"])))
        if claim["up_to_global_phase"]:
            assert 1 - tau * tau / 2 > 0 and abs(v) < 1 - tau * tau / 2
        else:
            assert 2 - 2 * v.real > tau * tau
    else:
        raise AssertionError(evidence)
    return True


def _program(n, body):
    return HEADER + f"qreg q[{n}];\n" + body


def test_a_linked_exact_certificate_keeps_the_idle_wires():
    from qiskit import qasm2

    def run(text_a, text_b, **kw):
        a, b = (qasm2.loads(t, custom_instructions=qasm2.LEGACY_CUSTOM_INSTRUCTIONS) for t in (text_a, text_b))
        sources = {"a": cert_module.source_info(text_a, "openqasm2"), "b": cert_module.source_info(text_b, "openqasm2")}
        plain = qassert.equiv(a, b, engine="exact", certificate=Request(link_source=False, sources=sources), **kw)
        linked = qassert.equiv(a, b, engine="exact", certificate=Request(sources=sources), **kw)
        assert plain.verdict == linked.verdict
        return plain.certificate, linked.certificate

    # pass, evidence `phase`: 5 qubits of which 1 and 3 are touched
    ta = _program(5, "t q[3];\nt q[3];\ncx q[3],q[1];\n")
    tb = _program(5, "s q[3];\ncx q[3],q[1];\n")
    plain, linked = run(ta, tb)
    assert plain["qucert_version"] == "1.0" and plain["circuits"]["a"]["num_qubits"] == 2
    assert plain["context"]["lowering"]["wire_to_original_qubit"] == [1, 3]
    assert linked["qucert_version"] == "1.1" and linked["evidence"] == plain["evidence"]
    assert linked["circuits"]["a"]["num_qubits"] == linked["circuits"]["b"]["num_qubits"] == 5
    assert linked["circuits"]["a"]["source"]["text"] == ta and linked["circuits"]["b"]["source"]["text"] == tb
    assert all("byte for byte" in note for note in linked["context"]["sources"].values())
    assert linked["context"]["lowering"]["idle_qubits_kept"] == 3
    assert "wire_to_original_qubit" not in linked["context"]["lowering"]
    assert decide_linked(linked)
    cert_module.check_limits(linked)

    # pass, compare="measured", evidence `row_phases`: one power per row of the wider unitary
    ta = _program(3, "h q[2];\ns q[0];\n")
    tb = _program(3, "h q[2];\nz q[2];\n")
    plain, linked = run(ta, tb, compare="measured")
    assert plain["evidence"]["type"] == "row_phases" and len(plain["evidence"]["powers"]) == 4
    assert len(linked["evidence"]["powers"]) == 8 and linked["circuits"]["a"]["source"]["text"] == ta
    assert decide_linked(linked)

    # fail, evidence `witness`: the bits move to the original qubits
    ta = _program(6, "h q[4];\ncx q[4],q[2];\n")
    tb = _program(6, "h q[4];\ncz q[4],q[2];\n")
    plain, linked = run(ta, tb)
    assert plain["claim"]["verdict"] == "fail" and plain["evidence"]["type"] == "witness"
    assert plain["circuits"]["a"]["num_qubits"] == 2 and linked["circuits"]["a"]["num_qubits"] == 6
    for key in ("x", "y"):
        small, big = plain["evidence"][key], linked["evidence"][key]
        assert big == (((small >> 0) & 1) << 2) | (((small >> 1) & 1) << 4)
    assert linked["circuits"]["b"]["source"]["text"] == tb
    assert decide_linked(linked)

    # too wide for the exact evidence (a unitary on more than 7 wires): a 1.1 evidence type on the circuits as given
    ta = _program(12, "h q[10];\ncx q[10],q[3];\n")
    tb = _program(12, "h q[10];\ncx q[10],q[3];\nz q[3];\nz q[3];\n")
    plain, linked = run(ta, tb)
    assert plain["qucert_version"] == "1.0" and plain["circuits"]["a"]["num_qubits"] == 2
    assert linked["qucert_version"] == "1.1" and linked["evidence"]["type"] == "stabilizer-tableau"
    assert linked["circuits"]["a"]["num_qubits"] == 12 and linked["circuits"]["a"]["source"]["text"] == ta
    assert decide(linked) is True

    # ... and when none proves the verdict, the narrow certificate stays, and says whose text it has
    ta = _program(12, "h q[10];\nt q[10];\ncx q[10],q[3];\n")
    tb = _program(12, "h q[10];\nt q[10];\ncx q[10],q[3];\nccx q[0],q[10],q[3];\nccx q[0],q[10],q[3];\n")
    plain, linked = run(ta, tb)
    assert linked["evidence"]["type"] == "phase" and linked["circuits"]["a"]["num_qubits"] == 3
    assert linked["circuits"]["a"]["source"]["text"] != ta
    assert all("idle in both circuits were left out" in note for note in linked["context"]["sources"].values())
    assert decide_linked(linked)

    # no idle wires: nothing changes
    ta = _program(2, "h q[0];\ncx q[0],q[1];\n")
    plain, linked = run(ta, ta)
    assert _cert11.widen(plain) is None and linked["circuits"]["a"]["source"]["text"] == ta
    assert "idle_qubits_kept" not in linked["context"]["lowering"]


# --------------------------------------------------------------------------- the source text by default


GPHASE_Z = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\ngphase(pi/2);\nz q[0];\n'
GPHASE_SS = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\ns q[0];\ns q[0];\ngphase(pi/2);\n'


def _loaded(*texts):
    from qassert.io import load_circuit_source

    return [load_circuit_source(text) for text in texts]


def test_the_source_text_is_linked_by_default():
    a, b = HEADER + "qreg q[1];\nt q[0];\nt q[0];\n", HEADER + "qreg q[1];\ns q[0];\n"
    (ca, sa), (cb, sb) = _loaded(a, b)
    r = qassert.equiv(ca, cb, engine="exact", certificate=Request(sources={"a": sa, "b": sb}))
    assert r.confidence == "proven" and r.certificate["qucert_version"] == "1.1"
    assert r.certificate["requires"] == ["source-text"] and r.certificate["evidence"]["type"] == "phase"
    assert r.certificate["circuits"]["a"]["source"]["text"] == a and r.certificate["circuits"]["b"]["source"]["text"] == b
    info = r.details["certificate"]
    assert info["version"] == "1.1" and info["source_text"] == ["a", "b"] and "source_not_linked" not in info
    assert decide_linked(r.certificate)
    # certificate=True is the same request
    assert qassert.equiv(ca, cb, engine="exact", certificate=True).certificate["qucert_version"] == "1.1"


def test_opting_out_keeps_the_1_0_certificate():
    (ca, sa), (cb, sb) = _loaded(HEADER + "qreg q[1];\nt q[0];\nt q[0];\n", HEADER + "qreg q[1];\ns q[0];\n")
    r = qassert.equiv(ca, cb, engine="exact", certificate=Request(sources={"a": sa, "b": sb}, link_source=False))
    c = r.certificate
    assert c["qucert_version"] == "1.0" and "requires" not in c and "text" not in c["circuits"]["a"]["source"]
    jsonschema.Draft202012Validator(SCHEMA_10).validate(c)
    assert cert_module.sha256({k: v for k, v in c.items() if k != "sha256"}) == c["sha256"]
    assert r.details["certificate"]["source_text"] == []
    assert all("not asked for" in why for why in r.details["certificate"]["source_not_linked"].values())
    assert c["context"]["sources"] == r.details["certificate"]["source_not_linked"]
    # a 1.1 evidence type carries the text all the same
    rot = QuantumCircuit(1)
    rot.rx(0.3, 0)
    rot.rx(0.4, 0)
    merged = QuantumCircuit(1)
    merged.rx(0.7, 0)
    wide = qassert.equiv(rot, merged, certificate=Request(link_source=False))
    assert wide.certificate["evidence"]["type"] == "interval" and wide.details["certificate"]["source_text"] == ["a", "b"]


def test_no_program_in_the_profile_falls_back_to_the_1_0_certificate():
    (ca, sa), (cb, sb) = _loaded(GPHASE_Z, GPHASE_SS)
    r = qassert.equiv(ca, cb, engine="exact", up_to_global_phase=False, certificate=Request(sources={"a": sa, "b": sb}))
    assert r.verdict == "pass" and r.confidence == "proven"
    c = r.certificate
    assert c["qucert_version"] == "1.0" and "requires" not in c
    jsonschema.Draft202012Validator(SCHEMA_10).validate(c)
    assert cert_module.sha256({k: v for k, v in c.items() if k != "sha256"}) == c["sha256"]
    # the binding by hash of the 1.0 certificate is kept
    assert c["circuits"]["a"]["source"]["sha256"] == hashlib.sha256(GPHASE_Z.encode()).hexdigest()
    info = r.details["certificate"]
    assert info["emitted"] and "version" not in info and info["source_text"] == []
    assert set(info["source_not_linked"]) == {"a", "b"} and c["context"]["sources"] == info["source_not_linked"]
    assert all("qasm2-flat" in why and "gphase" in why for why in info["source_not_linked"].values())
    # the same certificate as with the opt-out, apart from the context
    plain = qassert.equiv(ca, cb, engine="exact", up_to_global_phase=False,
                          certificate=Request(sources={"a": sa, "b": sb}, link_source=False)).certificate
    def strip(x):
        return {k: v for k, v in x.items() if k not in ("sha256", "context")}

    assert strip(plain) == strip(c)


def test_one_circuit_without_a_program_the_other_with_one():
    (ca, sa), (cb, sb) = _loaded(GPHASE_Z, 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\ns q[0];\ns q[0];\n')
    r = qassert.equiv(ca, cb, engine="exact", certificate=Request(sources={"a": sa, "b": sb}))
    assert r.verdict == "pass"
    c = r.certificate
    assert c["qucert_version"] == "1.1" and "text" not in c["circuits"]["a"]["source"]
    assert "text" in c["circuits"]["b"]["source"]
    info = r.details["certificate"]
    assert info["source_text"] == ["b"] and list(info["source_not_linked"]) == ["a"]
    assert "qasm2-flat" in c["context"]["sources"]["a"]
    assert decide_linked(c)


def test_beyond_the_limits_with_the_text_falls_back_to_the_1_0_certificate(monkeypatch):
    real = cert_module.check_limits

    def limits(certificate):
        if "requires" in certificate:
            raise cert_module.NoCertificate("the file would be too large (test)")
        return real(certificate)

    monkeypatch.setattr(cert_module, "check_limits", limits)
    r = qassert.assert_state(QuantumCircuit(1), "zero", engine="exact", certificate=True)
    assert r.certificate["qucert_version"] == "1.0"
    assert all("beyond the limits" in why and "too large (test)" in why
               for why in r.details["certificate"]["source_not_linked"].values())


def test_an_internal_error_while_linking_keeps_the_1_0_certificate(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(_cert11, "link_sources", broken)
    r = qassert.assert_state(QuantumCircuit(1), "zero", engine="exact", certificate=True)
    assert r.verdict == "pass" and r.certificate["qucert_version"] == "1.0"
    assert all("internal error" in why and "boom" in why for why in r.details["certificate"]["source_not_linked"].values())


def test_mcp_links_by_default_and_opts_out():
    pytest.importorskip("mcp")
    from qassert import mcp_server as ms

    bell = HEADER + "qreg q[2];\nh q[0];\ncx q[0],q[1];\n"
    d = ms.assert_state(bell, "bell", certificate=True)
    assert d["certificate"]["qucert_version"] == "1.1" and d["certificate"]["circuits"]["circuit"]["source"]["text"] == bell
    assert d["details"]["certificate"]["source_text"] == ["circuit", "target"]
    d = ms.assert_state(bell, "bell", certificate=True, certificate_source=False)
    assert d["certificate"]["qucert_version"] == "1.0"
    assert set(d["details"]["certificate"]["source_not_linked"]) == {"circuit", "target"}
    d = ms.check_equivalence(GPHASE_Z, GPHASE_SS, certificate=True, up_to_global_phase=False)
    assert d["certificate"]["qucert_version"] == "1.0"
    assert all("qasm2-flat" in why for why in d["details"]["certificate"]["source_not_linked"].values())
    d = ms.assert_state(bell, "bell", certificate=True, certificate_source="yes")
    assert d["verdict"] == "error" and "certificate_source" in d["summary"]


def test_function_certificates_follow_the_request():
    from qassert.core.function import assert_function

    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    linked = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], engine="exact", certificate=True)
    assert linked.certificate["qucert_version"] == "1.1" and linked.details["certificate"]["source_text"] == ["a", "b"]
    plain = assert_function(qc, "x == 3", inputs=[0, 1], outputs=[2], engine="exact",
                            certificate=Request(link_source=False))
    assert plain.certificate["qucert_version"] == "1.0"
