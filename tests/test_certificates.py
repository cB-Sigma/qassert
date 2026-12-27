"""Proof certificates: what qassert emits (docs/certificates.md, section 13).

The certificates are validated here against the JSON Schema and against the
structural rules of the specification that need no arithmetic (hashes,
canonical numbers, the ring order, lowest terms). Whether a certificate's claim
is *true* is for the independent checker to say, not for these tests: qassert
does not check its own certificates.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import CUGate, GlobalPhaseGate, IGate, U1Gate, U2Gate, U3Gate, XGate

import qassert
from qassert import certificate as cert_mod
from qassert.cli import EXIT_NO_CERTIFICATE, main
from qassert.core import _cert11, _cyclo, _exactsim, _sim

REAL_LINK_SOURCES = _cert11.link_sources

jsonschema = pytest.importorskip("jsonschema")

pytestmark = pytest.mark.bundled_engines


@pytest.fixture(autouse=True)
def _version_1_0_only(monkeypatch):
    """These tests pin the version 1.0 emitter (the exact engine's certificates) and when a result has none.
    The version 1.1 proofs that qassert otherwise looks for in that case are switched off here; they are
    tested in ``test_certificates_v11.py``."""
    from qassert.core import _cert11

    def declined(*args, **kwargs):
        raise _cert11.Declined("switched off in this test")

    monkeypatch.setattr(_cert11, "equivalence", declined)
    monkeypatch.setattr(_cert11, "state", declined)
    # the exact engine's certificates get their program text by default (a 1.1 file): kept 1.0 here
    real_not_linked = _cert11.not_linked

    def unlinked(certificate, sources=None, fallback=None):
        return real_not_linked(certificate, {name: "switched off in this test" for name in certificate["circuits"]})

    monkeypatch.setattr(_cert11, "link_sources", unlinked)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads((ROOT / "schemas" / "qucert-v1.schema.json").read_text(encoding="utf-8"))
EXAMPLES = ROOT / "docs" / "examples"
BELL_QASM = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0],q[1];\n'
PI4 = "3fe921fb54442d18"  # math.pi / 4


# --------------------------------------------------------------------------- helpers


def bell() -> QuantumCircuit:
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def ghz(n: int = 3) -> QuantumCircuit:
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(1, n):
        qc.cx(i - 1, i)
    return qc


def one_qubit(*gates) -> QuantumCircuit:
    qc = QuantumCircuit(1)
    for name, *args in gates:
        getattr(qc, name)(*args, 0)
    return qc


def lowered(qc: QuantumCircuit, max_k: int = 10) -> list[dict]:
    return _exactsim.compile_circuit(_sim.prepare(qc), max_k).lowered


def _no_floats(value) -> None:
    if isinstance(value, float):
        raise AssertionError(f"float {value!r} in a certificate")
    if isinstance(value, dict):
        for key, item in value.items():
            assert isinstance(key, str) and key.isascii()
            _no_floats(item)
    elif isinstance(value, list):
        for item in value:
            _no_floats(item)
    elif isinstance(value, int) and not isinstance(value, bool):
        assert abs(value) < 2**53


def _integer(value) -> int:
    if isinstance(value, str):
        assert abs(int(value)) >= 2**53 and str(int(value)) == value  # a string only for large values
        return int(value)
    assert isinstance(value, int) and not isinstance(value, bool)
    return value


def _rational(pair) -> Fraction:
    num, den = (_integer(v) for v in pair)
    assert den > 0 and math.gcd(abs(num), den) == 1
    return Fraction(num, den)


def structurally_valid(certificate: dict) -> dict:
    """The rules of sections 2-6 that a certificate must meet whatever it claims."""
    jsonschema.Draft202012Validator(SCHEMA).validate(certificate)
    _no_floats(certificate)
    # hashes over the canonical form
    body = {k: v for k, v in certificate.items() if k != "sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == certificate["sha256"]
    max_k = certificate["angle_rule"]["max_k"]
    need = 8
    for circuit in certificate["circuits"].values():
        inner = {"gates": circuit["gates"], "num_qubits": circuit["num_qubits"]}
        text = json.dumps(inner, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        assert hashlib.sha256(text).hexdigest() == circuit["sha256"]
        for gate in circuit["gates"]:
            used = gate["q"] + [q for q, _ in gate.get("c", [])]
            assert len(set(used)) == len(used) and all(0 <= q < circuit["num_qubits"] for q in used)
            assert gate.get("c", []) == sorted(gate.get("c", []))
            assert "c" not in gate or gate["c"]
            kinds = cert_mod.ANGLE_KINDS.get(gate["g"], "")
            assert len(gate.get("a", [])) == len(kinds)
            assert len(gate["q"]) == cert_mod._TARGETS[gate["g"]]
            for kind, angle in zip(kinds, gate.get("a", [])):
                m, k = _integer(angle[0]), angle[1]
                assert 0 <= k <= max_k and (m % 2 == 1 or k == 0)  # lowest terms
                if m:
                    need = max(need, 2 ** (k + (1 if kind == "f" else 2)))
    assert certificate["ring_order"] == need
    claim = certificate["claim"]
    assert _rational(claim["atol"]) >= 0
    names = [claim["circuit"]] if claim["type"] == "state" else [claim["a"], claim["b"]]
    if claim["type"] == "state" and claim["target"]["kind"] == "circuit":
        names.append(claim["target"]["circuit"])
    assert sorted(names) == sorted(certificate["circuits"])  # every circuit referred to, once
    # the file form parses back to the same value
    assert json.loads(cert_mod.dumps(certificate)) == certificate
    return certificate


def emitted(result) -> dict:
    assert result.confidence == "proven", (result.summary, result.details.get("certificate"))
    info = result.details["certificate"]
    assert info["emitted"] is True, info
    certificate = result.certificate
    assert certificate is not None
    assert info["sha256"] == certificate["sha256"] and info["scope"] == certificate["claim"]["scope"]
    assert result.details["exact"]["certificate"]["sha256"] == certificate["sha256"]
    assert certificate["claim"]["verdict"] == result.verdict
    assert certificate["generator"] == {"name": "qassert", "version": qassert.__version__}
    assert (certificate["claim"]["scope"] == "float") == result.details["exact"]["float_circuit"]["holds"]
    return structurally_valid(certificate)


def state_cert(qc, target, **kw) -> dict:
    return emitted(qassert.assert_state(qc, target, engine="exact", certificate=True, **kw))


def equiv_cert(a, b, **kw) -> dict:
    return emitted(qassert.equiv(a, b, engine="exact", certificate=True, **kw))


# --------------------------------------------------------------------------- lowering


def test_lowering_keeps_names_controls_and_angles():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.ccx(2, 0, 1)
    qc.rz(math.pi / 4, 2)
    qc.append(XGate().control(2, ctrl_state=1), [2, 0, 1])  # control 2 has value 1, control 0 value 0
    qc.cp(math.pi / 2, 1, 0)
    qc.swap(0, 2)
    qc.rzz(math.pi, 1, 2)
    assert lowered(qc) == [
        {"g": "h", "q": [0]},
        {"g": "x", "q": [1], "c": [[0, 1]]},
        {"g": "x", "q": [1], "c": [[0, 1], [2, 1]]},  # controls sorted by qubit
        {"g": "rz", "q": [2], "a": [[1, 2, PI4]]},
        {"g": "x", "q": [1], "c": [[0, 0], [2, 1]]},
        {"g": "p", "q": [0], "c": [[1, 1]], "a": [[1, 1, _exactsim.float_bits(math.pi / 2)]]},
        {"g": "swap", "q": [0, 2]},
        {"g": "rzz", "q": [1, 2], "a": [[1, 0, _exactsim.float_bits(math.pi)]]},
    ]


def test_lowering_of_legacy_gates_identity_and_barriers():
    qc = QuantumCircuit(1)
    qc.append(IGate(), [0])
    qc.barrier()
    qc.append(U1Gate(math.pi / 4), [0])
    qc.append(U3Gate(math.pi / 2, 0.0, -math.pi), [0])
    qc.append(U2Gate(math.pi / 4, math.pi), [0])
    gates = lowered(qc)
    assert [g["g"] for g in gates] == ["p", "u", "u"]  # id and the barrier are dropped
    assert gates[0]["a"] == [[1, 2, PI4]]
    assert gates[1]["a"] == [[1, 1, _exactsim.float_bits(math.pi / 2)], [0, 0, "0000000000000000"],
                             [-1, 0, _exactsim.float_bits(-math.pi)]]
    # u2(phi, lam) = u(pi/2, phi, lam): the first angle is exact and carries no float
    assert gates[2]["a"] == [[1, 1], [1, 2, PI4], [1, 0, _exactsim.float_bits(math.pi)]]


def test_lowering_of_cu_is_controlled_u_then_a_phase_under_the_same_controls():
    qc = QuantumCircuit(2)
    qc.append(CUGate(math.pi / 2, math.pi / 4, 0.0, math.pi / 8, ctrl_state=0), [1, 0])
    gates = lowered(qc)
    assert gates == [
        {"g": "u", "q": [0], "c": [[1, 0]], "a": [[1, 1, _exactsim.float_bits(math.pi / 2)], [1, 2, PI4],
                                                   [0, 0, "0000000000000000"]]},
        {"g": "gphase", "q": [], "c": [[1, 0]], "a": [[1, 3, _exactsim.float_bits(math.pi / 8)]]},
    ]
    qc = QuantumCircuit(2)
    qc.append(CUGate(math.pi / 2, 0.0, 0.0, 0.0), [0, 1])  # gamma exactly 0: still written, as `cu` lowers (22.3)
    gates = lowered(qc)
    assert [g["g"] for g in gates] == ["u", "gphase"]
    assert gates[1] == {"g": "gphase", "q": [], "c": [[0, 1]], "a": [[0, 0, "0000000000000000"]]}
    qc = QuantumCircuit(2)
    qc.append(CUGate(math.pi / 2, 0.0, 0.0, -0.0), [0, 1])  # the sign of the zero is kept in f
    assert lowered(qc)[1]["a"] == [[0, 0, "8000000000000000"]]


def test_global_phases_are_lowered_also_when_a_nonzero_float_reads_as_zero():
    sub = QuantumCircuit(1, name="mine", global_phase=math.pi / 2)
    sub.t(0)
    qc = QuantumCircuit(2, global_phase=3e-16)  # a residue of floating-point phase bookkeeping
    qc.append(sub.to_gate(), [1])
    qc.append(GlobalPhaseGate(math.pi), [])
    program = _exactsim.compile_circuit(_sim.prepare(qc), 10)
    gates = program.lowered
    assert gates[:3] == [
        {"g": "t", "q": [1]},
        {"g": "gphase", "q": [], "a": [[1, 1, _exactsim.float_bits(math.pi / 2)]]},  # of the definition
        {"g": "gphase", "q": [], "a": [[1, 0, _exactsim.float_bits(math.pi)]]},
    ]
    # the circuit's phase 3e-16 is read as 0 and still written, last, with its float
    assert gates[-1] == {"g": "gphase", "q": [], "a": [[0, 0, _exactsim.float_bits(3e-16)]]}
    # no matrix is applied for it, and it counts in the shift bound
    assert cert_mod.shift_bound(gates) >= Fraction(3e-16)
    assert cert_mod.ring_order(gates) == 8  # an angle read as 0 needs no root of unity
    # a phase that is exactly 0.0 is not written at all
    assert all(g["g"] != "gphase" for g in lowered(bell()))


def test_lowered_gate_list_is_the_circuit_that_was_simulated():
    """Rebuild a Qiskit circuit from the gate list and compare unitaries: the list is not a second opinion."""
    import qiskit.circuit.library as lib
    from qiskit.quantum_info import Operator

    table = {"x": lib.XGate, "y": lib.YGate, "z": lib.ZGate, "h": lib.HGate, "s": lib.SGate, "sdg": lib.SdgGate,
             "t": lib.TGate, "tdg": lib.TdgGate, "sx": lib.SXGate, "sxdg": lib.SXdgGate, "swap": lib.SwapGate,
             "iswap": lib.iSwapGate, "p": lib.PhaseGate, "rz": lib.RZGate, "rx": lib.RXGate, "ry": lib.RYGate,
             "rzz": lib.RZZGate, "r": lib.RGate, "u": lib.UGate, "gphase": lib.GlobalPhaseGate}
    qc = QuantumCircuit(3, global_phase=math.pi / 8)
    qc.h(0)
    qc.append(CUGate(math.pi / 2, math.pi / 4, -math.pi / 2, math.pi / 8, ctrl_state=0), [2, 1])
    qc.rxx(math.pi / 2, 0, 1)
    qc.ecr(1, 2)
    qc.cswap(0, 1, 2)
    qc.append(U2Gate(0.0, math.pi / 4), [1])
    qc.r(math.pi / 4, math.pi / 2, 2)
    qc.mcp(math.pi / 4, [0, 1], 2)
    qc.iswap(0, 2)
    qc.csx(2, 0)
    rebuilt = QuantumCircuit(3)
    for gate in lowered(qc):
        op = table[gate["g"]](*[math.pi * m / 2**k for m, k, *_ in gate.get("a", [])])
        controls = gate.get("c", [])
        if controls:
            op = op.control(len(controls), ctrl_state=sum(v << i for i, (_, v) in enumerate(controls)),
                            annotated=False)
        rebuilt.append(op, [q for q, _ in controls] + gate["q"])
    assert np.allclose(Operator(rebuilt).data, Operator(qc).data, atol=1e-12)


# --------------------------------------------------------------------------- state certificates


def test_named_target_becomes_a_circuit_target():
    c = state_cert(bell(), "bell")
    assert c["circuits"]["circuit"]["gates"] == [{"g": "h", "q": [0]}, {"g": "x", "q": [1], "c": [[0, 1]]}]
    assert set(c["circuits"]) == {"circuit", "target"}
    assert c["claim"] == {
        "type": "state", "verdict": "pass", "scope": "float",
        "atol": [4722366482869645, "4722366482869645213696"],  # the double 1e-6, exactly
        "circuit": "circuit", "logical_qubits": 2, "qubits": [0, 1], "up_to_global_phase": True,
        "target": {"kind": "circuit", "circuit": "target", "logical_qubits": 2},
    }
    assert c["evidence"] == {"type": "recompute"}
    assert c["context"]["tool"] == "assert_state" and c["context"]["atol"]["repr"] == "1e-06"
    assert c["context"]["atol"]["float64"] == struct.pack(">d", 1e-6).hex()


def test_target_circuit_and_strict_phase():
    target = bell()
    target.global_phase = math.pi  # -|bell>
    c = state_cert(bell(), target)
    assert c["claim"]["verdict"] == "pass" and c["claim"]["up_to_global_phase"] is True
    assert c["circuits"]["target"]["gates"][-1] == {"g": "gphase", "q": [], "a": [[1, 0, _exactsim.float_bits(math.pi)]]}
    c = state_cert(bell(), target, up_to_global_phase=False)
    assert c["claim"]["verdict"] == "fail" and c["claim"]["up_to_global_phase"] is False


def test_exact_float_vector_and_w_state_become_vector_targets():
    qc = QuantumCircuit(2)
    qc.h([0, 1])
    c = state_cert(qc, [0.5, 0.5, 0.5, 0.5])
    assert c["claim"]["target"] == {"kind": "vector", "amplitudes": {"exponent": 1, "elements": [[[0, 1]]] * 4}}
    assert set(c["circuits"]) == {"circuit"}
    # imaginary parts sit at zeta^(N/4) = i
    one = QuantumCircuit(1)
    one.x(0)
    c = state_cert(one, [0, 1j], up_to_global_phase=False)
    assert c["claim"]["verdict"] == "fail"
    assert c["claim"]["target"]["amplitudes"] == {"exponent": 0, "elements": [[], [[2, 1]]]} and c["ring_order"] == 8
    # the ring order comes from the circuit: i is zeta_16^4 there
    one.rz(math.pi / 4, 0)
    c = state_cert(one, [0, 1j])
    assert c["ring_order"] == 16 and c["claim"]["target"]["amplitudes"]["elements"] == [[], [[4, 1]]]
    # W on three qubits: integer amplitudes, not normalised
    w = QuantumCircuit(3)
    w.x(0)
    c = state_cert(w, "w")
    assert c["claim"]["verdict"] == "fail"
    assert c["claim"]["target"]["amplitudes"] == {
        "exponent": 0, "elements": [[], [[0, 1]], [[0, 1]], [], [[0, 1]], [], [], []],
    }


def test_probability_target():
    c = state_cert(bell(), {"00": 0.5, "11": 0.5}, up_to_global_phase=False)
    assert c["claim"]["target"] == {"kind": "probabilities", "entries": [[0, [1, 2]], [3, [1, 2]]]}
    assert c["claim"]["up_to_global_phase"] is True  # a phase means nothing for probabilities
    c = state_cert(bell(), {"00": 0.25, "01": 0.0, "11": 0.75})
    assert c["claim"]["verdict"] == "fail"
    assert c["claim"]["target"]["entries"] == [[0, [1, 4]], [3, [3, 4]]]  # zero entries are left out


def test_subset_pass_and_fail():
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.x(2)
    c = state_cert(qc, "one", qubits=[2], up_to_global_phase=False)
    assert c["claim"]["verdict"] == "pass" and c["claim"]["qubits"] == [2] and c["claim"]["logical_qubits"] == 3
    assert c["claim"]["up_to_global_phase"] is True  # emitted with true for a subset
    assert c["claim"]["target"] == {"kind": "circuit", "circuit": "target", "logical_qubits": 1}
    c = state_cert(qc, "bell", qubits=[1, 0])
    assert c["claim"]["verdict"] == "pass" and c["claim"]["qubits"] == [1, 0]
    c = state_cert(ghz(), "zero", qubits=[0])
    assert c["claim"]["verdict"] == "fail"


def _on_a_line(qc: QuantumCircuit, width: int, seed: int = 1) -> QuantumCircuit:
    edges = [[i, i + 1] for i in range(width - 1)]
    return transpile(qc, basis_gates=["cx", "rz", "sx", "x"], coupling_map=edges + [[b, a] for a, b in edges],
                     seed_transpiler=seed, optimization_level=1)


def test_ancillas_of_a_transpiled_circuit():
    physical = _on_a_line(ghz(), 5)
    c = state_cert(physical, "ghz")
    assert c["claim"]["verdict"] == "pass" and c["claim"]["logical_qubits"] == 3
    assert c["circuits"]["circuit"]["num_qubits"] >= 3
    assert c["context"]["lowering"]["layout"]["applied"] is True
    # an ancilla that does not return to |0>: the leak alone proves the fail
    broken = physical.copy()
    spare = [q for q in range(5) if q not in physical.layout.final_index_layout(filter_ancillas=True)][0]
    broken.x(spare)
    c = state_cert(broken, "ghz")
    assert c["claim"]["verdict"] == "fail"
    assert c["circuits"]["circuit"]["num_qubits"] == 4 and c["claim"]["logical_qubits"] == 3
    assert c["context"]["lowering"]["ancilla_wires"] == 1
    assert "QA108" in c["context"]["finding_codes"]


# --------------------------------------------------------------------------- equivalence certificates


def test_equivalence_pass_with_phase_power():
    c = equiv_cert(one_qubit(("rz", math.pi / 4)), one_qubit(("t",)))
    assert c["ring_order"] == 16 and c["evidence"] == {"type": "phase", "power": 1}  # t = zeta_16 rz(pi/4)
    assert c["circuits"]["a"]["gates"] == [{"g": "rz", "q": [0], "a": [[1, 2, PI4]]}]
    assert c["claim"] == {
        "type": "equivalence", "verdict": "pass", "scope": "float",
        "atol": [3022314549036573, "302231454903657293676544"],  # the double 1e-8
        "a": "a", "b": "b", "compare": "unitary", "up_to_global_phase": True,
    }
    c = equiv_cert(one_qubit(("t",)), one_qubit(("rz", math.pi / 4)))
    assert c["evidence"] == {"type": "phase", "power": 15}
    c = equiv_cert(one_qubit(*[("t",)] * 8), QuantumCircuit(1), up_to_global_phase=False)
    assert c["evidence"] == {"type": "phase", "power": 0} and c["claim"]["up_to_global_phase"] is False
    # the power is in the certificate's ring (order 8), whatever ring the simulation used
    a = QuantumCircuit(1, global_phase=math.pi / 2)
    a.z(0)
    c = equiv_cert(one_qubit(("z",)), a)
    assert c["ring_order"] == 8 and c["evidence"] == {"type": "phase", "power": 2}


def test_strict_fail_of_proportional_unitaries_uses_the_first_basis_state():
    c = equiv_cert(one_qubit(("rz", math.pi / 4)), one_qubit(("t",)), up_to_global_phase=False)
    assert c["claim"]["verdict"] == "fail" and c["claim"]["up_to_global_phase"] is False
    assert c["evidence"] == {"type": "witness", "x": 0, "y": 0, "s": 0}


def test_equivalence_fail_with_a_normalised_witness():
    c = equiv_cert(one_qubit(("h",)), one_qubit(("x",)))
    assert c["claim"]["verdict"] == "fail" and c["evidence"]["type"] == "witness"
    seen_pair = False
    rng = np.random.default_rng(5)
    for _ in range(12):
        a, b = QuantumCircuit(2), QuantumCircuit(2)
        for qc in (a, b):
            for _ in range(4):
                q = int(rng.integers(2))
                [qc.h, qc.t, qc.s, qc.x][int(rng.integers(4))](q)
                if rng.random() < 0.5:
                    qc.cx(q, 1 - q)
        result = qassert.equiv(a, b, engine="exact", certificate=True)
        if result.verdict != "fail":
            continue
        w = emitted(result)["evidence"]
        assert 0 <= w["x"] <= w["y"] < 4 and 0 <= w["s"] <= 3 and (w["x"] != w["y"] or w["s"] == 0)
        seen_pair = seen_pair or w["x"] != w["y"]
    assert seen_pair  # superposition witnesses occur and come out with x < y


def test_witness_normalisation_swaps_and_conjugates():
    class Fake:
        def __init__(self, lowering):
            self.lowering, self.order, self.exponent = lowering, 8, 0

    low = {"num_qubits": 2, "gates": [], "max_k": 10}
    common = dict(a=Fake(low), b=Fake({**low, "gates": [{"g": "x", "q": [0]}]}), atol=1e-8,
                  up_to_global_phase=True, measured=False, verdict="fail", scope="float")
    for given, expected in (((3, 1, 1), (1, 3, 3)), ((2, 0, 2), (0, 2, 2)), ((1, 2, 3), (1, 2, 3)),
                            ((3, 0, 0), (0, 3, 0)), ((2, 2, 0), (2, 2, 0))):
        c = cert_mod.equivalence_certificate(evidence={"witness": given}, **common)
        assert (c["evidence"]["x"], c["evidence"]["y"], c["evidence"]["s"]) == expected
        structurally_valid(c)
    with pytest.raises(cert_mod.NoCertificate):
        cert_mod.equivalence_certificate(evidence={}, **common)
    with pytest.raises(cert_mod.NoCertificate):  # no version-1 form
        cert_mod.equivalence_certificate(evidence={"witness": (0, 0, 0)}, **{**common, "measured": True})


def test_measured_equivalence_has_row_phases():
    a = bell()
    b = bell()
    b.s(0)
    b.cz(0, 1)
    c = equiv_cert(a, b, compare="measured")
    assert c["claim"]["compare"] == "measured" and c["evidence"] == {"type": "row_phases", "powers": [0, 2, 0, 6]}
    # a global phase alone: every row has the same power
    b = bell()
    b.global_phase = math.pi / 4
    c = equiv_cert(a, b, compare="measured", up_to_global_phase=False)
    assert c["evidence"]["powers"] == [1, 1, 1, 1] and c["claim"]["up_to_global_phase"] is False
    # measured circuits: what was stripped is recorded, not certified
    am, bm = a.copy(), b.copy()
    am.measure_all()
    bm.measure_all()
    c = equiv_cert(am, bm)
    assert c["claim"]["compare"] == "measured"
    assert c["context"]["lowering"]["measurements_stripped"] == {"a": 2, "b": 2}


def test_common_frame_is_recorded_in_the_context():
    a = QuantumCircuit(4)
    a.h(1)
    a.cx(1, 3)
    b = QuantumCircuit(3)
    b.h(1)
    c = equiv_cert(a, b)
    assert c["claim"]["verdict"] == "fail"
    assert c["circuits"]["a"]["num_qubits"] == c["circuits"]["b"]["num_qubits"] == 2  # idle qubits dropped
    low = c["context"]["lowering"]
    assert low["wire_to_original_qubit"] == [1, 3] and low["idle_qubits_skipped"] == 2 and "padding" in low
    assert "not checked" in c["context"]["not_checked"]


# --------------------------------------------------------------------------- scope: the float circuit


def test_float_circuit_is_reported_without_asking_for_a_certificate():
    r = qassert.equiv(one_qubit(("rz", math.pi / 4)), one_qubit(("t",)), engine="exact")
    scope = r.details["exact"]["float_circuit"]
    assert scope["holds"] is True and scope["angles_from_floats"] == 1 and scope["decided_at"] == "atol - shift_bound"
    assert 3.06e-17 < float(scope["shift_bound"]) < 3.07e-17  # |fl(pi/4) - pi/4|, rounded up
    assert r.certificate is None and "certificate" not in r.details and "certificate" not in r.to_dict()
    assert "certificate" not in r.details["exact"]
    r = qassert.assert_state(bell(), "bell", engine="exact")
    assert r.details["exact"]["float_circuit"] == {
        "shift_bound": "0", "angles_from_floats": 0, "decided_at": "atol - shift_bound", "holds": True,
    }
    # not proven: no such block
    r = qassert.assert_state(bell(), [0.7071, 0, 0, 0.7071], engine="exact", atol=1e-3)
    assert r.confidence == "exact" and "float_circuit" not in r.details["exact"]


def test_shift_bound_is_the_sum_of_the_angle_shifts():
    qc = QuantumCircuit(1, global_phase=3e-16)
    qc.rz(math.pi / 4, 0)
    qc.rx(-math.pi / 2, 0)
    qc.append(U2Gate(0.0, math.pi), [0])
    gates = lowered(qc)
    expected = Fraction(0)
    for x, m, k in ((math.pi / 4, 1, 2), (-math.pi / 2, -1, 1), (math.pi, 1, 0), (3e-16, 0, 0)):
        grid = Fraction(m, 2**k)
        expected += max(abs(Fraction(x) - _cyclo.PI_LOW * grid), abs(Fraction(x) - _cyclo.PI_HIGH * grid))
    assert cert_mod.shift_bound(gates) == expected  # 0.0 and the exact pi/2 of u2 contribute nothing
    assert cert_mod.float_angle_count(gates) == 5
    r = qassert.equiv(qc, qc, engine="exact")
    reported = Fraction(r.details["exact"]["float_circuit"]["shift_bound"])
    assert 2 * expected <= reported <= 2 * expected * Fraction(1002, 1000)  # delta_a + delta_b, rounded up
    # a target circuit counts twice
    r = qassert.assert_state(qc, qc, engine="exact")
    reported = Fraction(r.details["exact"]["float_circuit"]["shift_bound"])
    assert 3 * expected <= reported <= 3 * expected * Fraction(1002, 1000)


def test_pass_closer_to_atol_than_the_shift_bound_has_scope_interpreted():
    a = one_qubit(("rz", math.pi / 4))
    r = qassert.equiv(a, one_qubit(("t",)), engine="exact", atol=1e-17, certificate=True)
    assert r.verdict == "pass" and r.confidence == "proven"  # the meaning of proven is unchanged
    scope = r.details["exact"]["float_circuit"]
    assert scope["holds"] is False and "smaller than the shift bound" in scope["reason"]
    assert emitted(r)["claim"]["scope"] == "interpreted"
    # the same circuits without any float: nothing was read, so the float circuit is the circuit
    r = qassert.equiv(one_qubit(("t",), ("t",)), one_qubit(("s",)), engine="exact", atol=1e-17, certificate=True)
    assert emitted(r)["claim"]["scope"] == "float"


def test_fail_closer_to_atol_than_the_shift_bound_has_scope_interpreted():
    # a and b differ by the phase zeta_8 exactly; strictly, their distance is |zeta_8 - 1| = 0.7653...
    a = QuantumCircuit(1)
    for _ in range(12):  # 24 float angles: a shift bound of about 7e-16
        a.rz(math.pi / 4, 0)
        a.rz(-math.pi / 4, 0)
    b = a.copy()
    b.global_phase = math.pi / 4
    distance = abs(complex(math.cos(math.pi / 4), math.sin(math.pi / 4)) - 1)
    below = math.nextafter(math.nextafter(distance, 0.0), 0.0)  # under the true distance by about 2e-16
    r = qassert.equiv(a, b, engine="exact", up_to_global_phase=False, atol=below, certificate=True)
    assert r.verdict == "fail" and r.confidence == "proven"
    assert r.details["exact"]["float_circuit"]["holds"] is False
    assert r.details["exact"]["float_circuit"]["decided_at"] == "atol + shift_bound"
    assert emitted(r)["claim"]["scope"] == "interpreted"
    r = qassert.equiv(a, b, engine="exact", up_to_global_phase=False, atol=0.5, certificate=True)
    assert emitted(r)["claim"]["scope"] == "float"


# --------------------------------------------------------------------------- determinism


def test_certificates_are_deterministic():
    def make():
        qc = QuantumCircuit(3, global_phase=math.pi / 8)
        qc.h(0)
        qc.crz(math.pi / 4, 0, 1)
        qc.ccx(0, 1, 2)
        target = qc.copy()
        return qassert.assert_state(qc, target, engine="exact", certificate=True).certificate

    one, two = make(), make()
    assert one == two and cert_mod.dumps(one) == cert_mod.dumps(two)
    assert cert_mod.canonical(one) == cert_mod.canonical(json.loads(cert_mod.dumps(one)))
    assert cert_mod.canonical({"b": [1, "é"], "a": {"d": None, "c": True}}) == '{"a":{"c":true,"d":null},"b":[1,"é"]}'.encode()
    # the circuit hash identifies the circuit independently of the claim
    other = qassert.assert_state(bell(), {"00": 0.5, "11": 0.5}, engine="exact", certificate=True).certificate
    again = qassert.equiv(bell(), ghz(2), engine="exact", certificate=True).certificate
    assert other["circuits"]["circuit"]["sha256"] == again["circuits"]["a"]["sha256"] == again["circuits"]["b"]["sha256"]


def test_file_and_result_forms(tmp_path):
    path = tmp_path / "proof.json"
    r = qassert.assert_state(bell(), "bell", engine="exact", certificate=path)
    assert r.details["certificate"]["path"] == str(path)
    assert r.details["exact"]["certificate"] == {
        "path": str(path), "sha256": r.certificate["sha256"], "scope": "float",
    }
    raw = path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and raw.endswith(b"}\n")
    assert json.loads(raw) == r.certificate == r.to_dict()["certificate"]
    assert '{"g": "h", "q": [0]}' in raw.decode()  # one gate per line
    json.dumps(r.to_dict())
    # a file that cannot be written: the certificate is still returned, and the result says so
    r = qassert.assert_state(bell(), "bell", engine="exact", certificate=tmp_path / "missing" / "proof.json")
    info = r.details["certificate"]
    assert r.verdict == "pass" and info["emitted"] is True and "path" not in info and "could not write" in info["write_error"]
    assert r.certificate is not None and "path" not in r.details["exact"]["certificate"]


def test_sources_are_bound_by_hash(tmp_path):
    from qassert.io import load_circuit_source

    path = tmp_path / "bell.qasm"
    path.write_text(BELL_QASM, encoding="utf-8")
    circuit, info = load_circuit_source(str(path))
    assert info == {"format": "openqasm2", "sha256": hashlib.sha256(BELL_QASM.encode()).hexdigest(),
                    "size": len(BELL_QASM), "name": "bell.qasm"}
    text3 = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];\n'
    assert load_circuit_source(text3)[1] == {"format": "openqasm3", "size": len(text3),
                                             "sha256": hashlib.sha256(text3.encode()).hexdigest()}
    assert load_circuit_source(circuit) == (circuit, None)
    request = cert_mod.Request(sources={"circuit": info, "target": None})
    c = emitted(qassert.assert_state(circuit, "bell", engine="exact", certificate=request))
    assert c["circuits"]["circuit"]["source"] == info and "source" not in c["circuits"]["target"]
    # the circuit hash does not cover the source
    plain = qassert.assert_state(circuit, "bell", engine="exact", certificate=True).certificate
    assert plain["circuits"]["circuit"]["sha256"] == c["circuits"]["circuit"]["sha256"]
    assert plain["sha256"] != c["sha256"]


# --------------------------------------------------------------------------- when there is no certificate


def _none(result, *words):
    assert result.certificate is None and "certificate" not in result.to_dict()
    info = result.details["certificate"]
    assert info["emitted"] is False and all(word in info["reason"] for word in words), info
    assert "certificate" not in (result.details.get("exact") or {})
    return info


def test_no_certificate_unless_proven(tmp_path):
    path = tmp_path / "proof.json"
    # an engine that does not prove
    r = qassert.assert_state(bell(), "bell", certificate=path)
    assert r.verdict == "pass" and r.confidence == "exact"
    _none(r, "confidence 'exact'", "engine='exact'")
    r = qassert.equiv(bell(), bell(), engine="statevector", certificate=path)
    _none(r, "statevector")
    # the exact engine, but a rounded float target: the comparison was a floating-point one
    r = qassert.assert_state(bell(), [0.7071, 0, 0, 0.7071], engine="exact", atol=1e-3, certificate=path)
    assert r.verdict == "pass" and r.confidence == "exact"
    _none(r, "floating-point comparison", "norm is not exactly 1")
    # a subset whose trace distance the fidelity bounds do not settle
    half = QuantumCircuit(2)
    half.ry(math.pi / 2, 0)
    half.cx(0, 1)
    half.ry(math.pi / 4, 0)
    r = qassert.assert_state(half, "zero", qubits=[0], engine="exact", atol=0.7, certificate=path)
    if r.confidence != "proven":
        _none(r)
    # not equivalent, but no witness proves it at this atol
    r = qassert.equiv(one_qubit(("h",)), one_qubit(("x",)), engine="exact", atol=1.9, certificate=path)
    assert r.confidence != "proven"
    _none(r)
    # measurement maps differ: the fail rests on comparing them, no unitary is involved
    a, b = QuantumCircuit(2, 2), QuantumCircuit(2, 2)
    a.measure([0, 1], [0, 1])
    b.measure([0, 1], [1, 0])
    r = qassert.equiv(a, b, engine="exact", certificate=path)
    assert r.verdict == "fail" and r.confidence == "exact"
    _none(r)
    # the engine declines the circuit
    odd = one_qubit(("rz", 0.3))
    r = qassert.equiv(odd, odd, engine="exact", certificate=path)
    assert r.verdict == "error"
    _none(r, "did not reach a pass or fail")
    # a dynamic circuit
    dyn = QuantumCircuit(1, 1)
    dyn.h(0)
    dyn.measure(0, 0)
    dyn.reset(0)
    r = qassert.assert_state(dyn, "zero", certificate=path)
    assert r.certificate is None and r.details["certificate"]["emitted"] is False
    assert not path.exists()  # nothing was ever written


def test_cross_check_and_bad_requests():
    r = qassert.equiv(bell(), bell(), engine="cross-check", certificate=True)
    assert r.verdict == "pass"
    if r.confidence == "proven":
        emitted(r)
    else:
        _none(r)
    r = qassert.assert_state(bell(), "bell", engine="exact", certificate=3)
    assert r.verdict == "error" and r.findings[0].code == "QA904" and "certificate must be" in r.summary
    r = qassert.equiv(bell(), bell(), engine="exact", certificate="")
    assert r.verdict == "error" and r.findings[0].code == "QA904"
    for value in (False, None):
        r = qassert.assert_state(bell(), "bell", engine="exact", certificate=value)
        assert r.certificate is None and "certificate" not in r.details


def test_engine_without_a_gate_list_proves_but_has_no_certificate(monkeypatch):
    from qassert.engines.exact import ExactEngine

    monkeypatch.setattr(ExactEngine, "_lowering", lambda self, program: None)
    r = qassert.equiv(one_qubit(("rz", math.pi / 4)), one_qubit(("t",)), engine="exact", certificate=True)
    assert r.verdict == "pass" and r.confidence == "proven"
    assert r.details["exact"]["float_circuit"]["holds"] is None
    _none(r, "did not provide the gate list")
    r = qassert.assert_state(bell(), "bell", engine="exact", certificate=True)
    assert r.confidence == "proven"
    _none(r, "did not provide the gate list")


def test_certificate_survives_the_timeout_worker(tmp_path):
    from qassert import _deadline

    path = tmp_path / "worker.json"
    r = _deadline.run_check("equiv", one_qubit(("rz", math.pi / 4)), one_qubit(("t",)), timeout=120,
                            inline_max_qubits=0, engine="exact",
                            certificate=cert_mod.Request(path=path, link_source=False))  # the worker is not patched
    assert r.verdict == "pass" and r.details.get("timeout_enforced", True)
    c = emitted(r)
    assert json.loads(path.read_text(encoding="utf-8")) == c


def test_pytest_helpers_pass_the_request_on(tmp_path):
    from qassert.pytest_plugin import assert_equiv_ok, assert_state_ok

    r = assert_state_ok(bell(), "bell", engine="exact", certificate=tmp_path / "s.json")
    assert emitted(r) == json.loads((tmp_path / "s.json").read_text())
    r = assert_equiv_ok(bell(), bell(), engine="exact", certificate=True)
    assert emitted(r)["evidence"] == {"type": "phase", "power": 0}


# --------------------------------------------------------------------------- command line


def _cli(capsys, *argv):
    code = main(list(argv) + ["--format", "json"])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


def test_cli_state_certificate(tmp_path, capsys):
    source = tmp_path / "bell.qasm"
    source.write_text(BELL_QASM, encoding="utf-8")
    out = tmp_path / "bell.cert.json"
    code, d, err = _cli(capsys, "state", str(source), "--target", "bell", "--certificate", str(out))
    assert code == 0 and err == ""
    assert d["confidence"] == "proven" and d["details"]["engine"]["name"] == "exact"  # --certificate selects it
    assert "certificate" not in d  # it is in the file
    assert d["details"]["certificate"]["path"] == str(out)
    c = structurally_valid(json.loads(out.read_text(encoding="utf-8")))
    assert c["sha256"] == d["details"]["certificate"]["sha256"] == d["details"]["exact"]["certificate"]["sha256"]
    assert c["circuits"]["circuit"]["source"] == {
        "format": "openqasm2", "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "size": source.stat().st_size, "name": "bell.qasm",
    }
    # a target circuit given as a file is bound too
    code, d, _ = _cli(capsys, "state", str(source), "--target", str(source), "--certificate", str(out))
    c = structurally_valid(json.loads(out.read_text(encoding="utf-8")))
    assert code == 0 and c["circuits"]["target"]["source"]["name"] == "bell.qasm"
    # a proven fail has a certificate and keeps exit code 1
    out2 = tmp_path / "fail.json"
    code, d, err = _cli(capsys, "state", str(source), "--target", "ghz", "--qubits", "0", "--certificate", str(out2))
    assert code == 1 and err == "" and json.loads(out2.read_text())["claim"]["verdict"] == "fail"


def test_cli_equiv_certificate_and_text_output(tmp_path, capsys):
    a = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; rz(pi/4) q[0];'
    b = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; t q[0];'
    out = tmp_path / "e.json"
    code, d, err = _cli(capsys, "equiv", a, b, "--certificate", str(out))
    assert code == 0 and err == ""
    c = structurally_valid(json.loads(out.read_text(encoding="utf-8")))
    assert c["evidence"] == {"type": "phase", "power": 1}
    assert c["circuits"]["a"]["source"] == {"format": "openqasm2", "size": len(a.encode()),
                                            "sha256": hashlib.sha256(a.encode()).hexdigest()}
    assert main(["equiv", a, b, "--certificate", str(out), "--format", "text"]) == 0
    text = capsys.readouterr().out
    assert f"certificate: written to {out}" in text and "also proven for the circuit with its float angles" in text


def test_cli_without_a_certificate_exits_4_and_writes_nothing(tmp_path, capsys):
    out = tmp_path / "none.json"
    code, d, err = _cli(capsys, "state", BELL_QASM, "--target", "bell", "--engine", "statevector",
                        "--certificate", str(out))
    assert code == EXIT_NO_CERTIFICATE == 4 and not out.exists()
    assert d["verdict"] == "pass" and d["details"]["certificate"]["emitted"] is False
    assert f"no certificate written to {out}" in err and "confidence 'exact'" in err
    # a fail that is not proven: also 4 (the verdict is in the output)
    code, d, err = _cli(capsys, "equiv", BELL_QASM, BELL_QASM + "x q[0];\n", "--engine", "statevector",
                        "--certificate", str(out))
    assert code == 4 and d["verdict"] == "fail" and not out.exists() and "no certificate written" in err
    # text output says so as well
    assert main(["state", BELL_QASM, "--target", "bell", "--engine", "statevector", "--certificate", str(out),
                 "--format", "text"]) == 4
    assert "certificate: none:" in capsys.readouterr().out
    # error and inconclusive keep their own exit codes
    code, d, err = _cli(capsys, "state", "OPENQASM 2.0; nonsense", "--target", "bell", "--certificate", str(out))
    assert code == 3 and "no certificate written" in err and not out.exists()
    odd = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; rz(0.3) q[0];'
    code, d, err = _cli(capsys, "equiv", odd, odd, "--engine", "exact", "--certificate", str(out))
    assert code == 3 and d["verdict"] == "error" and not out.exists()
    # without --engine the exact engine is only the first choice: it cannot take rz(0.3), the default engine
    # decides, and (the 1.1 proofs being switched off here) there is no certificate for its verdict
    code, d, err = _cli(capsys, "equiv", odd, odd, "--certificate", str(out))
    assert code == 4 and d["verdict"] == "pass" and d["details"]["engine"]["name"] != "exact" and not out.exists()
    assert "No version 1.1 certificate either" in err
    # a path that cannot be written
    code, d, err = _cli(capsys, "state", BELL_QASM, "--target", "bell", "--certificate",
                        str(tmp_path / "no" / "dir.json"))
    assert code == 4 and d["confidence"] == "proven" and "could not write" in err
    # without --certificate nothing changes
    code, d, err = _cli(capsys, "state", BELL_QASM, "--target", "bell")
    assert code == 0 and "certificate" not in d["details"] and d["details"]["engine"]["name"] == "statevector"


def test_cli_in_a_subprocess(tmp_path):
    out = tmp_path / "sub.json"
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    proc = subprocess.run(
        [sys.executable, "-m", "qassert.cli", "state", BELL_QASM, "-t", "bell", "--certificate", str(out),
         "--no-certificate-source"],
        capture_output=True, text=True, env=env, timeout=300,
    )
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["details"]["certificate"]["path"] == str(out)
    structurally_valid(json.loads(out.read_text(encoding="utf-8")))


# --------------------------------------------------------------------------- MCP


def test_mcp_returns_the_certificate_inline():
    pytest.importorskip("mcp")
    from qassert import mcp_server as ms

    d = ms.assert_state(BELL_QASM, "bell", certificate=True, certificate_source=False)
    assert d["verdict"] == "pass" and d["confidence"] == "proven" and d["details"]["engine"]["name"] == "exact"
    c = structurally_valid(d["certificate"])
    assert c["circuits"]["circuit"]["source"]["sha256"] == hashlib.sha256(BELL_QASM.encode()).hexdigest()
    assert d["details"]["certificate"] == {
        "emitted": True, "sha256": c["sha256"], "scope": "float", "source_text": [],
        "source_not_linked": {name: "no program text: not asked for (link_source=False, --no-certificate-source)"
                              for name in ("circuit", "target")}}
    json.dumps(d)
    a = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; rz(pi/4) q[0];'
    b = 'OPENQASM 2.0; include "qelib1.inc"; qreg q[1]; t q[0];'
    d = ms.check_equivalence(a, b, certificate=True, certificate_source=False)
    c = structurally_valid(d["certificate"])
    assert c["evidence"] == {"type": "phase", "power": 1} and set(c["circuits"]["b"]["source"]) == {"format", "sha256", "size"}
    # an engine that does not prove: no certificate, and the reason
    d = ms.assert_state(BELL_QASM, "bell", certificate=True, engine="statevector")
    assert "certificate" not in d and d["details"]["certificate"]["emitted"] is False
    # default: nothing changes
    d = ms.assert_state(BELL_QASM, "bell")
    assert "certificate" not in d and "certificate" not in d["details"] and d["details"]["engine"]["name"] == "statevector"
    d = ms.check_equivalence(a, b, certificate=False)
    assert "certificate" not in d and "certificate" not in d["details"]
    server = ms.build_server()
    import anyio

    tools = {t.name: t for t in anyio.run(server.list_tools)}
    for name in ("assert_state", "check_equivalence"):
        assert "certificate" in tools[name].input_schema["properties"]
        assert "certificate" not in tools[name].input_schema.get("required", [])


# --------------------------------------------------------------------------- the examples in docs/examples


def _example_files():
    return sorted(EXAMPLES.glob("*.json")) + sorted((EXAMPLES / "invalid").glob("*.json")) + sorted(
        (EXAMPLES / "emitted").glob("*.json"))


@pytest.mark.parametrize("path", _example_files(), ids=lambda p: f"{p.parent.name}/{p.name}")
def test_every_example_fits_the_schema(path):
    jsonschema.Draft202012Validator(SCHEMA).validate(json.loads(path.read_text(encoding="utf-8")))


def test_emitted_examples_regenerate_byte_for_byte(tmp_path, monkeypatch):
    import importlib.util

    monkeypatch.setattr(_cert11, "link_sources", REAL_LINK_SOURCES)  # as qassert runs: the fallback example

    spec = importlib.util.spec_from_file_location("qucert_examples", EXAMPLES / "emitted" / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    written = module.generate(tmp_path)
    committed = sorted((EXAMPLES / "emitted").glob("*.json"))
    assert sorted(p.name for p in written) == [p.name for p in committed] and len(committed) == 9
    for path in committed:
        fresh = (tmp_path / path.name).read_bytes()
        assert fresh == path.read_bytes(), (
            f"{path.name} differs from what qassert emits now; run python docs/examples/emitted/generate.py"
        )
        structurally_valid(json.loads(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("name", ["bell-state-pass", "bell-probabilities-pass", "t8-identity-equiv-pass",
                                  "h-vs-x-equiv-fail", "rz-vs-t-float-pass", "ghz-subset-fail"])
def test_emitted_examples_state_the_claims_of_the_hand_written_ones(name):
    """The hand-written examples of the specification and qassert's own output for the same inputs agree in
    everything normative, except where the specification leaves a choice (see docs/examples/emitted/README.md)."""
    hand = json.loads((EXAMPLES / f"{name}.json").read_text(encoding="utf-8"))
    ours = json.loads((EXAMPLES / "emitted" / f"{name}.json").read_text(encoding="utf-8"))
    for key in ("qucert_version", "angle_rule", "ring_order", "evidence"):
        assert hand[key] == ours[key], key

    def bare(circuit):
        return {k: v for k, v in circuit.items() if k != "source"}

    claim_hand, claim_ours = dict(hand["claim"]), dict(ours["claim"])
    # no angle was read from a float (or atol is far from the distance): qassert proves the float circuit too
    assert claim_ours.pop("scope") == "float" and claim_hand.pop("scope") in ("interpreted", "float")
    if name == "bell-state-pass":
        # by hand: the vector (|00> + |11>)/sqrt(2) written out in the ring. qassert only takes that state as
        # the named state or a circuit (0.7071... is not exact), and names the preparing circuit instead.
        assert claim_hand.pop("target")["kind"] == "vector"
        assert claim_ours.pop("target") == {"kind": "circuit", "circuit": "target", "logical_qubits": 2}
        assert bare(ours["circuits"].pop("target")) == bare(ours["circuits"]["circuit"])
    assert claim_hand == claim_ours
    assert {k: bare(v) for k, v in hand["circuits"].items()} == {k: bare(v) for k, v in ours["circuits"].items()}


def test_powers_are_in_the_certificates_ring_not_the_engines():
    # u(0, pi/8, -pi/8) is the identity: its matrix entries lie in R_8, but its angles make N = 16
    a = QuantumCircuit(1)
    a.u(0.0, math.pi / 8, -math.pi / 8, 0)
    a.z(0)
    b = QuantumCircuit(1, global_phase=math.pi / 2)
    b.z(0)
    r = qassert.equiv(a, b, engine="exact", certificate=True)
    assert r.details["exact"]["order"] == 8
    c = emitted(r)
    assert c["ring_order"] == 16 and c["evidence"] == {"type": "phase", "power": 4}  # i = zeta_16^4
    c = equiv_cert(a, b, compare="measured")
    assert c["evidence"] == {"type": "row_phases", "powers": [4, 4]}
    one = QuantumCircuit(1)
    one.u(0.0, math.pi / 8, -math.pi / 8, 0)
    one.x(0)
    c = state_cert(one, [0, 1j], up_to_global_phase=False)
    assert c["ring_order"] == 16 and c["claim"]["target"]["amplitudes"]["elements"] == [[], [[4, 1]]]


def test_strict_fail_of_unitaries_that_are_not_proportional():
    c = equiv_cert(one_qubit(("h",)), one_qubit(("x",)), up_to_global_phase=False)
    assert c["claim"]["verdict"] == "fail" and c["claim"]["up_to_global_phase"] is False
    assert c["evidence"]["type"] == "witness"


# --------------------------------------------------------------------------- limits (section 11)


def spec_work(certificate: dict) -> int:
    """``W`` of section 11, computed from the certificate as the specification states it."""
    d = certificate["ring_order"] // 2
    circuits, claim = certificate["circuits"], certificate["claim"]

    def S(name: str) -> int:  # (g + 1) * 2^n * d * 4
        c = circuits[name]
        return (len(c["gates"]) + 1) * 2 ** c["num_qubits"] * d * 4

    if claim["type"] == "equivalence":
        both = S(claim["a"]) + S(claim["b"])
        return both if certificate["evidence"]["type"] == "witness" else 2 ** circuits["a"]["num_qubits"] * both
    work, target = S(claim["circuit"]), claim["target"]
    if target["kind"] == "circuit":
        work += S(target["circuit"])
    elif target["kind"] == "probabilities":
        D, m = 1, len(target["entries"])
        for _, rational in target["entries"]:
            b = _rational(rational).denominator
            work += (D.bit_length() + b.bit_length()) // 64 + 1
            D = math.lcm(D, b)
        L = D.bit_length() // 64 + 1
        work += m * L + 2 ** len(claim["qubits"]) * d * L
    elif target["kind"] == "vector":  # V = 2^n d^2 (L(c)^2 - 1), c the largest |coefficient|
        c = max(abs(cert_mod.integer_value(v)) for element in target["amplitudes"]["elements"] for _, v in element)
        L = c.bit_length() // 64 + 1
        work += 2 ** claim["logical_qubits"] * d * d * (L * L - 1)
    return work


def test_limits_are_the_engines_and_the_specifications():
    from qassert.engines import exact

    assert (cert_mod.LIMIT_STATE_QUBITS, cert_mod.LIMIT_UNITARY_QUBITS) == (exact.MAX_STATE_QUBITS,
                                                                            exact.MAX_UNITARY_QUBITS) == (14, 7)
    assert (cert_mod.LIMIT_COEFFICIENTS, cert_mod.LIMIT_RING_WORK) == (exact.MAX_COEFFICIENTS, exact.MAX_WORK)
    assert (cert_mod.LIMIT_COEFFICIENTS, cert_mod.LIMIT_RING_WORK) == (2**22, 2**26)
    assert (cert_mod.LIMIT_FILE_BYTES, cert_mod.LIMIT_DEPTH, cert_mod.LIMIT_GATES) == (64 * 2**20, 32, 2**20)
    assert cert_mod.WORK_BUDGET == 2**32


def test_estimated_work_is_the_checkers():
    """W by the formula of section 11; the numbers are what the qucert checker charges for these certificates."""
    hh = QuantumCircuit(2)
    hh.h([0, 1])
    w = QuantumCircuit(3)
    w.x(0)
    g3 = ghz(3)
    g3.t(2)
    b = bell()
    b.s(0)
    b.cz(0, 1)
    cases = [
        (state_cert(bell(), "bell"), 384),  # circuit target: S(circuit) + S(target) = 3*4*16 + 3*4*16
        (state_cert(hh, [0.5, 0.5, 0.5, 0.5]), 192),  # vector: S = (2 + 1) * 4 * 4 * 4
        (state_cert(bell(), {"00": 0.5, "11": 0.5}), 212),  # probabilities: 192 + P = 192 + 2 + 2 + 16
        (state_cert(bell(), {"00": 0.25, "01": 0.0, "11": 0.75}), 212),
        (state_cert(w, "w"), 256),
        (state_cert(g3, "ghz", qubits=[0]), 704),  # 4 gates on 3 wires; target 2 gates on 3 wires
        (equiv_cert(one_qubit(("rz", math.pi / 4)), one_qubit(("t",))), 512),  # phase: 2 * (2*2*8*4 + 2*2*8*4)
        (equiv_cert(bell(), b, compare="measured"), 2048),  # row_phases: 4 * (3*4*16 + 5*4*16)
        (equiv_cert(one_qubit(("h",)), one_qubit(("x",))), 128),  # witness: 2*2*4*4 + 2*2*4*4
    ]
    for certificate, checker_work in cases:
        assert cert_mod.estimated_work(certificate) == spec_work(certificate) == checker_work


def _budget_case(gates: int) -> tuple[QuantumCircuit, QuantumCircuit]:
    """10 wires at N = 512 (d = 256): S = (g + 1) * 2^20, so ``gates`` gates and an empty target circuit
    make W = (gates + 2) * 2^20, which is 2^32 at 4094 gates."""
    qc = QuantumCircuit(10)
    qc.cp(math.pi / 256, 1, 0)  # under a control in |0>: no effect, but N = 2^9
    for _ in range(gates - 1):
        qc.cx(1, 0)
    return qc, QuantumCircuit(10)


def test_no_certificate_above_the_total_work_budget():
    qc, target = _budget_case(4094)
    c = state_cert(qc, target)
    assert c["ring_order"] == 512 and len(c["circuits"]["circuit"]["gates"]) == 4094
    assert cert_mod.estimated_work(c) == spec_work(c) == 2**32  # at the budget: emitted
    qc, target = _budget_case(4095)
    r = qassert.assert_state(qc, target, engine="exact", certificate=True)
    assert r.verdict == "pass" and r.confidence == "proven" and r.certificate is None
    info = r.details["certificate"]
    assert info["emitted"] is False
    assert f"estimated {2**32 + 2**20} ring-coefficient operations" in info["reason"] and "2^32" in info["reason"]
    assert "certificate" not in r.details["exact"]


def test_no_certificate_beyond_the_simulation_limits_at_the_certificates_ring_order():
    # u(0, pi/128, -pi/128) is the identity: the engine simulates in R_8 (d = 4), but the certificate's
    # N is 256 (d = 128) and 2^14 * 128^2 > 2^26, so a checker would refuse it
    qc = QuantumCircuit(14)
    qc.u(0.0, math.pi / 128, -math.pi / 128, 0)
    qc.x(0)
    target = QuantumCircuit(14)
    target.x(0)
    r = qassert.assert_state(qc, target, engine="exact", certificate=True)
    assert r.confidence == "proven" and r.details["exact"]["order"] == 8 and r.certificate is None
    assert "state simulation of circuit 'circuit' (14 wires, d = 128" in r.details["certificate"]["reason"]
    # at N = 128 (d = 64) it is within the limits
    qc = QuantumCircuit(14)
    qc.u(0.0, math.pi / 64, -math.pi / 64, 0)
    qc.x(0)
    c = state_cert(qc, target)
    assert c["ring_order"] == 128 and c["circuits"]["circuit"]["num_qubits"] == 14


def test_check_limits_uses_wire_counts_and_every_simulation():
    def fake(n_circuit, n_target=None, gates=0, ring=8):
        circuits = {"circuit": {"num_qubits": n_circuit, "gates": [{"g": "x", "q": [0]}] * gates}}
        target = {"kind": "vector"}
        if n_target is not None:
            circuits["target"] = {"num_qubits": n_target, "gates": []}
            target = {"kind": "circuit", "circuit": "target", "logical_qubits": 1}
        claim = {"type": "state", "circuit": "circuit", "logical_qubits": 1, "qubits": [0], "target": target}
        return {"ring_order": ring, "circuits": circuits, "claim": claim, "evidence": {"type": "recompute"}}

    def equivalence(n, evidence):
        circuits = {"a": {"num_qubits": n, "gates": []}, "b": {"num_qubits": n, "gates": []}}
        claim = {"type": "equivalence", "a": "a", "b": "b"}
        return {"ring_order": 8, "circuits": circuits, "claim": claim, "evidence": evidence}

    cert_mod.check_limits(fake(14))  # one logical qubit, 13 ancilla wires: the wires count
    with pytest.raises(cert_mod.NoCertificate, match="15 wires"):
        cert_mod.check_limits(fake(15))
    cert_mod.check_limits(fake(1, 14))
    with pytest.raises(cert_mod.NoCertificate, match="circuit 'target' \\(15 wires"):
        cert_mod.check_limits(fake(1, 15))
    with pytest.raises(cert_mod.NoCertificate, match="above the limit of 2\\^20"):
        cert_mod.check_limits(fake(1, gates=2**20 + 1))
    cert_mod.check_limits(equivalence(7, {"type": "phase", "power": 0}))
    with pytest.raises(cert_mod.NoCertificate, match="unitary simulation"):
        cert_mod.check_limits(equivalence(8, {"type": "phase", "power": 0}))
    cert_mod.check_limits(equivalence(8, {"type": "witness", "x": 0, "y": 0, "s": 0}))  # two state simulations
    with pytest.raises(cert_mod.NoCertificate, match="total-work budget"):
        cert_mod.check_limits(fake(14, gates=2**14))  # W = (2^14 + 1) * 2^14 * 16 > 2^32
    cert_mod.check_limits(fake(14, gates=2**14 - 1))  # W = 2^32


def test_cli_exits_4_above_the_total_work_budget(tmp_path, capsys):
    qasm = ('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[10];\ncu1(pi/256) q[1],q[0];\n'
            + "cx q[1],q[0];\n" * 4095)
    out = tmp_path / "w.json"
    code, d, err = _cli(capsys, "state", qasm, "--target", "zero", "--certificate", str(out))
    assert code == EXIT_NO_CERTIFICATE and not out.exists(), (d["verdict"], err)
    assert d["verdict"] == "pass" and d["confidence"] == "proven"
    assert "total-work budget of 2^32" in d["details"]["certificate"]["reason"] and "total-work budget" in err


# --------------------------------------------------------------------------- review regressions


def test_integers_longer_than_pythons_conversion_limit():
    """Python refuses str()/int() beyond 4300 digits; the format allows 5000. A proven verdict must
    neither become an error nor lose its certificate because a rational of the target is that long."""
    qc = one_qubit(("h",))

    def target(digits):
        eps = Fraction(1, 10**digits)
        return {"0": Fraction(1, 2) + eps, "1": Fraction(1, 2) - eps}

    r = qassert.assert_state(qc, target(4400), engine="exact", certificate=True)
    assert r.verdict == "pass" and r.confidence == "proven" and r.details["certificate"]["emitted"] is True
    c = r.certificate
    (x0, (num0, den0)), (x1, (num1, den1)) = c["claim"]["target"]["entries"]
    assert (x0, x1) == (0, 1) and isinstance(den0, str) and 4400 < len(den0) <= 5000 and den0 == den1
    den = cert_mod.integer_value(den0)
    assert den == 10**4400 and cert_mod.integer_value(num0) + cert_mod.integer_value(num1) == den
    assert cert_mod.integer_value(num0) == 5 * 10**4399 + 1
    # W = S + P: S = 2 * 2 * 4 * 4; P with b_1 = b_2 = D = 10^4400 (14617 bits, L = 229)
    bits = (10**4400).bit_length()
    assert bits == 14617
    assert cert_mod.estimated_work(c) == 64 + ((1 + bits) // 64 + 1) + (2 * bits // 64 + 1) + 2 * 229 + 2 * 4 * 229
    assert json.loads(cert_mod.dumps(c)) == c
    # past the 5000 digits of the format: still proven, and the reason says why there is no certificate
    r = qassert.assert_state(qc, target(5100), engine="exact", certificate=True)
    assert r.verdict == "pass" and r.confidence == "proven"
    _none(r, "more than 5000 digits")
    # the helpers themselves
    for value in (0, 7, -7, 2**53, -(2**53), 10**999, 10**1000, -(10**1000) + 1, 10**4999 + 1, 3**10000):
        text = cert_mod._decimal(value)
        assert cert_mod.integer_value(text) == value and (len(text) > 4300 or text == str(value))
    assert cert_mod._integer(10**4999) == "1" + "0" * 4999
    with pytest.raises(cert_mod.NoCertificate):
        cert_mod._integer(10**5000)
    with pytest.raises(cert_mod.NoCertificate):
        cert_mod._integer(-(10**4999))  # 5001 characters with the sign
    with pytest.raises(ValueError):
        cert_mod.integer_value("12a")


def test_an_angle_without_a_float_is_not_bounded_by_max_k(monkeypatch):
    """The pi/2 of a u2 is written without a float: max_k (the grid floats are read on) does not apply."""
    monkeypatch.setenv("QASSERT_EXACT_MAX_K", "0")
    a = QuantumCircuit(1)
    a.append(U2Gate(0.0, math.pi), [0])
    r = qassert.equiv(a, one_qubit(("h",)), engine="exact", certificate=True)
    assert r.verdict == "pass" and r.confidence == "proven" and r.details["certificate"]["emitted"] is True
    c = r.certificate
    assert c["angle_rule"]["max_k"] == 0 and c["ring_order"] == 8
    assert c["circuits"]["a"]["gates"] == [
        {"g": "u", "q": [0], "a": [[1, 1], [0, 0, "0000000000000000"], [1, 0, "400921fb54442d18"]]}
    ]
    # an angle read from a float stays bounded by max_k
    lowering = {"num_qubits": 1, "max_k": 0, "gates": [{"g": "rz", "q": [0], "a": [[1, 1, "3ff921fb54442d18"]]}]}
    with pytest.raises(cert_mod.NoCertificate, match="k <= 0"):
        cert_mod._check_gates(lowering, "the circuit")
    lowering["gates"][0]["a"] = [[1, 25]]
    with pytest.raises(cert_mod.NoCertificate, match="k <= 24"):
        cert_mod._check_gates(lowering, "the circuit")


def test_write_is_all_or_nothing(tmp_path, monkeypatch):
    path = tmp_path / "proof.json"
    old = state_cert(bell(), "bell")
    cert_mod.write(old, path)
    assert json.loads(path.read_text(encoding="utf-8")) == old and [p.name for p in tmp_path.iterdir()] == ["proof.json"]
    new = equiv_cert(bell(), bell())
    cert_mod.write(new, path)  # replaces an existing file
    assert json.loads(path.read_text(encoding="utf-8")) == new and [p.name for p in tmp_path.iterdir()] == ["proof.json"]
    # a write that fails half way leaves the earlier file as it was, and no temporary file
    real_fdopen = cert_mod.os.fdopen

    class Failing:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.handle.close()

        def write(self, data):
            self.handle.write(data[: len(data) // 2])
            raise OSError(28, "No space left on device")

    monkeypatch.setattr(cert_mod.os, "fdopen", lambda fd, mode: Failing(real_fdopen(fd, mode)))
    with pytest.raises(OSError):
        cert_mod.write(old, path)
    assert json.loads(path.read_text(encoding="utf-8")) == new and [p.name for p in tmp_path.iterdir()] == ["proof.json"]
    r = qassert.assert_state(bell(), "bell", engine="exact", certificate=path)
    assert r.confidence == "proven" and r.certificate is not None
    assert "No space left on device" in r.details["certificate"]["write_error"] and "path" not in r.details["certificate"]
    assert json.loads(path.read_text(encoding="utf-8")) == new
    fresh = tmp_path / "fresh.json"
    with pytest.raises(OSError):
        cert_mod.write(old, fresh)
    assert not fresh.exists() and sorted(p.name for p in tmp_path.iterdir()) == ["proof.json"]


def test_vector_target_long_integer_work_counts():
    """V of section 11: long coefficients of a vector target are charged, so that a checker's budget
    bounds the work on them."""
    hh = QuantumCircuit(2)
    hh.h([0, 1])
    c = state_cert(hh, [0.5, 0.5, 0.5, 0.5])
    assert cert_mod.estimated_work(c) == spec_work(c) == 192  # single-word coefficients: V = 0
    elements = c["claim"]["target"]["amplitudes"]["elements"]
    elements[0] = [[0, str(2**63)]]  # 64 bits: L = 2, V = 2^2 * 4^2 * (4 - 1)
    assert cert_mod.estimated_work(c) == spec_work(c) == 192 + 192
    elements[0] = [[0, 2**53 - 1]]
    assert cert_mod.estimated_work(c) == 192
    elements[3] = [[1, "-" + "9" * 5000]]  # 16610 bits: L = 260
    assert cert_mod.estimated_work(c) == spec_work(c) == 192 + 64 * (260**2 - 1)
    cert_mod.check_limits(c)
    c["ring_order"] = 2048  # d = 1024: V = 2^2 * 2^20 * (260^2 - 1) > 2^32
    with pytest.raises(cert_mod.NoCertificate, match="total-work budget"):
        cert_mod.check_limits(c)


def test_a_fault_while_building_the_certificate_keeps_the_verdict(monkeypatch):
    def boom(**kwargs):
        raise RuntimeError("no luck")

    monkeypatch.setattr(cert_mod, "state_certificate", boom)
    monkeypatch.setattr(cert_mod, "equivalence_certificate", boom)
    r = qassert.assert_state(bell(), "bell", engine="exact", certificate=True)
    assert r.verdict == "pass" and r.confidence == "proven"
    _none(r, "internal error while building the certificate", "RuntimeError: no luck")
    r = qassert.equiv(bell(), ghz(2), engine="exact", certificate=True)
    assert r.verdict == "pass" and r.confidence == "proven"
    _none(r, "internal error while building the certificate")


def test_cli_warns_about_a_file_from_an_earlier_run(tmp_path, capsys):
    out = tmp_path / "proof.json"
    code, d, err = _cli(capsys, "state", BELL_QASM, "--target", "bell", "--certificate", str(out))
    assert code == 0 and err == "" and out.exists()
    before = out.read_bytes()
    # the next run proves nothing: the file stays (as documented), and stderr says what it is not
    code, d, err = _cli(capsys, "state", BELL_QASM, "--target", "bell", "--engine", "statevector",
                        "--certificate", str(out))
    assert code == EXIT_NO_CERTIFICATE and out.read_bytes() == before
    assert f"no certificate written to {out}" in err
    assert f"warning: {out} exists and was left unchanged" in err and "not a certificate of this result" in err
    # a run that writes replaces it, without a warning
    code, d, err = _cli(capsys, "equiv", BELL_QASM, BELL_QASM, "--certificate", str(out))
    assert code == 0 and err == "" and out.read_bytes() != before
    assert json.loads(out.read_text(encoding="utf-8"))["claim"]["type"] == "equivalence"
    assert [p.name for p in tmp_path.iterdir()] == ["proof.json"]
