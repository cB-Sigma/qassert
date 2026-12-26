"""Parameterised circuits: bindings, and equivalence for all parameter values (qassert.core._params)."""

import json
import math
import random

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter, ParameterVector
from qiskit.circuit.library import CUGate, MCPhaseGate, RGate, U2Gate
from qiskit.quantum_info import Operator

import qassert
from qassert.core import _params
from qassert.core.equiv import equiv
from qassert.core.states import assert_state
from qassert.core.trace import trace
from qassert.result import CheckResult

#: the proofs are computed by the bundled engine `exact` (see tests/conftest.py)
pytestmark = pytest.mark.bundled_engines

PI = math.pi
A, B, C = Parameter("a"), Parameter("b"), Parameter("c")


def codes(result):
    return [f.code for f in result.findings]


def circ(n, build, **kw):
    qc = QuantumCircuit(n, **kw)
    build(qc)
    return qc


def really_equal(a, b, binding, up_to_phase=True):
    """Reference: dense operators of the Qiskit-bound circuits."""
    ua = Operator(a.assign_parameters({p: binding[p.name] for p in a.parameters})).data
    ub = Operator(b.assign_parameters({p: binding[p.name] for p in b.parameters})).data
    if up_to_phase:
        i = np.unravel_index(np.argmax(np.abs(ua)), ua.shape)
        ub = ub * (ua[i] / ub[i]) if abs(ub[i]) > 1e-9 else ub
    return bool(np.max(np.abs(ua - ub)) < 1e-7)


# ================================================================ bindings


def test_unbound_parameters_are_still_an_error_without_bindings():
    qc = circ(1, lambda q: q.rz(A, 0))
    for result in (assert_state(qc, "zero"), trace(qc)):
        assert result.verdict == "error" and codes(result) == ["QA904"]
        assert "bindings" in result.findings[0].hint


def test_one_binding_is_the_ordinary_check():
    qc = circ(2, lambda q: (q.ry(A, 0), q.cx(0, 1)))
    r = assert_state(qc, "bell", bindings={"a": PI / 2})
    assert r.verdict == "pass" and r.details["bindings"] == {"a": PI / 2}
    assert r.details["bindings_repr"] == {"a": repr(PI / 2)}
    plain = assert_state(qc.assign_parameters({A: PI / 2}), "bell")
    assert r.metrics == plain.metrics and r.confidence == plain.confidence
    assert assert_state(qc, "bell", bindings={A: 0.3}).verdict == "fail"
    assert assert_state(qc, "bell", bindings={"a": "pi/2"}).verdict == "pass"
    t = trace(qc, bindings={"a": "pi/2"})
    assert t.verdict == "pass" and len(t.details["steps"]) == 2 and t.details["bindings"] == {"a": PI / 2}


@pytest.mark.parametrize("text,value", [
    ("pi", PI), ("-pi", -PI), ("pi/4", PI / 4), ("3*pi/8", 3 * PI / 8), ("-3*pi/8", -3 * PI / 8),
    ("2pi", 2 * PI), (" 0.5 * pi ", PI / 2), ("0.25", 0.25), ("1e-3", 1e-3), ("PI/2", PI / 2), ("+pi/2", PI / 2),
])
def test_binding_values_as_text(text, value):
    parsed, many = _params.parse_bindings({"a": text})
    assert many is False and parsed[0]["a"] == pytest.approx(value, rel=0, abs=1e-15)


@pytest.mark.parametrize("bad", [
    {"a": "tau"}, {"a": "pi/0"}, {"a": None}, {"a": True}, {"a": float("nan")}, {"a": float("inf")}, {"a": 1j},
    {"a": [1]}, {1: 0.5}, [], [{"a": 1}, 3], "a=1", 5,
])
def test_invalid_bindings_are_input_errors(bad):
    qc = circ(1, lambda q: q.rz(A, 0))
    for result in (assert_state(qc, "zero", bindings=bad), trace(qc, bindings=bad), equiv(qc, qc, bindings=bad),
                   qassert.cost(qc, bindings=bad)):
        assert result.verdict == "error" and codes(result) == ["QA904"]
        assert result.details["engine"]["name"] is None


def test_missing_and_unknown_names_are_errors_never_ignored():
    qc = circ(1, lambda q: (q.rz(A, 0), q.rx(B, 0)))
    missing = assert_state(qc, "zero", bindings={"a": 0})
    assert missing.verdict == "error" and "b" in missing.summary
    unknown = assert_state(qc, "zero", bindings={"a": 0, "b": 0, "theta": 1})
    assert unknown.verdict == "error" and "theta" in unknown.summary
    # one bad dict in a list fails the whole call before anything runs
    r = assert_state(qc, "zero", bindings=[{"a": 0, "b": 0}, {"a": 0}])
    assert r.verdict == "error" and codes(r) == ["QA904"]
    # the same parameter given as object and as name
    twice = assert_state(qc, "zero", bindings={"a": 0, A: 1, "b": 0})
    assert twice.verdict == "error" and "twice" in twice.summary
    # a circuit without parameters accepts only empty bindings
    plain = circ(1, lambda q: q.h(0))
    assert assert_state(plain, "plus", bindings={}).verdict == "pass"
    assert assert_state(plain, "plus", bindings={"a": 1}).verdict == "error"


def test_list_of_bindings_aggregates():
    qc = circ(2, lambda q: (q.ry(A, 0), q.cx(0, 1)))
    good = assert_state(qc, "bell", bindings=[{"a": PI / 2}, {"a": "pi/2"}, {"a": 5 * PI / 2}])
    assert good.verdict == "pass" and good.confidence == "exact"
    assert good.metrics == {"num_bindings": 3, "num_pass": 3, "num_fail": 0, "num_inconclusive": 0, "num_error": 0}
    assert [m["verdict"] for m in good.details["results"]] == ["pass"] * 3
    assert good.details["results"][0]["details"]["engine"]["name"] is not None
    mixed = assert_state(qc, "bell", bindings=[{"a": PI / 2}, {"a": 0.3}, {"a": 0.4}])
    assert mixed.verdict == "fail" and mixed.details["aggregate"]["verdicts"] == ["pass", "fail", "fail"]
    assert "bindings[1]" in mixed.summary
    assert mixed.findings[0].code == "QA101" and mixed.findings[0].location == {"binding_index": 1}
    assert {f.location["binding_index"] for f in mixed.findings} == {1, 2}
    json.dumps(mixed.to_dict())


def _result(verdict, confidence):
    return CheckResult("equiv", verdict, verdict, confidence=confidence, details={})


@pytest.mark.parametrize("verdicts,expected", [
    (["pass", "pass"], "pass"),
    (["pass", "fail"], "fail"),
    (["pass", "inconclusive"], "inconclusive"),
    (["inconclusive", "fail"], "fail"),
    (["pass", "fail", "error"], "error"),
    (["inconclusive", "error"], "error"),
    (["inconclusive"], "inconclusive"),
])
def test_aggregate_rule(verdicts, expected):
    conf = {"pass": "exact", "fail": "exact", "inconclusive": "none", "error": "none"}
    out = _params._aggregate("equiv", [{} for _ in verdicts], [_result(v, conf[v]) for v in verdicts])
    assert out.verdict == expected


def test_aggregate_confidence():
    agg = _params._aggregate
    # a pass is as strong as its weakest member
    assert agg("equiv", [{}, {}], [_result("pass", "proven"), _result("pass", "bounded")]).confidence == "bounded"
    # a fail as strong as its strongest failing member; passes do not matter
    out = agg("equiv", [{}] * 3, [_result("pass", "bounded"), _result("fail", "exact"), _result("fail", "proven")])
    assert out.verdict == "fail" and out.confidence == "proven"
    assert agg("equiv", [{}, {}], [_result("pass", "proven"), _result("inconclusive", "heuristic")]).confidence == "none"


def test_trace_list_keeps_every_trace_and_inconclusive_is_not_a_pass():
    qc = circ(2, lambda q: (q.ry(A, 0), q.cx(0, 1)))
    r = trace(qc, bindings=[{"a": 0.1}, {"a": 0.2}])
    assert r.verdict == "pass" and len(r.details["results"]) == 2
    assert len(r.details["results"][1]["details"]["steps"]) == 2
    r = trace(qc, max_qubits=1, bindings=[{"a": 0.1}, {"a": 0.2}])
    assert r.verdict == "inconclusive" and r.confidence == "none"


def test_target_circuit_is_bound_too():
    qc = circ(1, lambda q: q.ry(A, 0))
    target = circ(1, lambda q: (q.rx(A, 0), q.rz(PI / 2, 0)))  # ry(a)|0> = rz(pi/2) rx(a)|0> up to phase
    assert assert_state(qc, target, bindings={"a": 0.7}).verdict == "pass"
    other = circ(1, lambda q: q.ry(B, 0))
    assert assert_state(qc, other, bindings={"a": 0.7, "b": 0.7}).verdict == "pass"
    assert assert_state(qc, other, bindings={"a": 0.7, "b": 0.9}).verdict == "fail"
    assert assert_state(qc, other, bindings={"a": 0.7}).verdict == "error"


def test_equiv_with_bindings():
    a = circ(1, lambda q: (q.rz(A, 0), q.rz(B, 0)))
    b = circ(1, lambda q: q.rz(A - B, 0))
    assert equiv(a, b, bindings={"a": 0.3, "b": 0}).verdict == "pass"
    assert equiv(a, b, bindings={"a": 0.3, "b": 1}).verdict == "fail"
    r = equiv(a, b, bindings=[{"a": 0.3, "b": 0}, {"a": 0.3, "b": 1}])
    assert r.verdict == "fail" and r.details["aggregate"]["counts"]["fail"] == 1
    # parameters are matched by name across the two circuits, also for distinct Parameter objects
    b2 = circ(1, lambda q: q.rz(Parameter("a") + Parameter("b"), 0))
    assert equiv(a, b2, bindings={"a": 0.3, "b": 1.1}).verdict == "pass"


def test_certificate_cannot_be_combined():
    qc = circ(1, lambda q: q.rz(A, 0))
    for result in (equiv(qc, qc, certificate=True), equiv(qc, qc, certificate=True, bindings={"a": 0}),
                   assert_state(qc, "zero", certificate=True, bindings={"a": 0})):
        assert result.verdict == "error" and codes(result) == ["QA904"] and result.certificate is None


# ================================================================ parsing angle expressions


def form(expression):
    return _params._parse(expression)


def test_affine_forms_are_exact():
    f = form(2 * A - B / 4 + PI / 2)
    assert f.rat == 0 and f.pi == pytest.approx(0.5)
    assert f.coef == {"a": (2, 0), "b": (-0.25, 0)}
    from fractions import Fraction

    assert form(A / 3).coef == {"a": (Fraction(1, 3), 0)}
    assert form((A + B) / 2).coef == {"a": (Fraction(1, 2), 0), "b": (Fraction(1, 2), 0)}
    assert form(3 - A).coef == {"a": (-1, 0)} and form(3 - A).rat == 3
    assert form(-A).coef == {"a": (-1, 0)}
    assert form(PI * A).coef == {"a": (0, 1)}
    assert form(A * PI / 2).coef == {"a": (0, Fraction(1, 2))}
    assert form((PI * A) / PI).coef == {"a": (1, 0)}
    assert form(A - A).coef == {}
    assert form((A + B).subs({B: 2 * A})).coef == {"a": (3, 0)}
    assert form(1.5).rat == Fraction(3, 2) and form(PI / 8).pi == Fraction(1, 8)
    assert form(1.2345678 * A).coef == {"a": (Fraction(1.2345678), 0)}  # the binary fraction it is


def test_floats_that_are_read_as_rationals_are_listed():
    from fractions import Fraction

    # Qiskit folds (4*a)/3 into the float 1.3333333333333333*a: the double nearest to 4/3 is read as 4/3
    f = form((4 * A) / 3)
    assert f.coef == {"a": (Fraction(4, 3), 0)} and f.notes == ("1.3333333333333333 read as 4/3",)
    assert form(0.1 * A).coef == {"a": (Fraction(1, 10), 0)} and form(0.1 * A).notes == ("0.1 read as 1/10",)
    f = form((2 * A) * PI / 3)
    assert f.coef == {"a": (0, Fraction(2, 3))} and "read as pi*2/3" in f.notes[0]
    assert form(0.5 * A).notes == () and form(A / 3).notes == ()
    # one unit in the last place away from 4/3 is not 4/3
    off = math.nextafter(4 / 3, 2)
    assert form(off * A).coef == {"a": (Fraction(off), 0)} and form(off * A).notes == ()
    # denominators above 64 are not guessed
    assert form((1 / 67) * A).coef == {"a": (Fraction(1 / 67), 0)}
    r = equiv(circ(1, lambda q: q.rz((4 * A) / 3, 0)),
              circ(1, lambda q: (q.rz(A / 3, 0), q.rz(A, 0))), up_to_global_phase=False)
    assert r.verdict == "pass" and r.details["symbolic"]["floats_read_as"] == ["1.3333333333333333 read as 4/3"]


@pytest.mark.parametrize("expression", [A * B, A.sin(), A ** 2, 1 / A, A.exp(), (A + 1j)])
def test_non_affine_expressions_are_declined(expression):
    with pytest.raises(_params.Declined):
        form(expression)


# ================================================================ equivalence for all values: identities


def proved(a, b, **kw):
    r = equiv(a, b, **kw)
    assert r.verdict == "pass", r.summary
    assert r.confidence == "proven" and r.details["symbolic"]["decided_by"] == "proof"
    assert r.details["engine"]["guarantee"] == "proven"
    return r


def refuted(a, b, **kw):
    r = equiv(a, b, **kw)
    assert r.verdict == "fail", r.summary
    assert r.findings[0].code == "QA209"
    binding = r.findings[0].data["counterexample"]["bindings"]
    assert binding == r.details["bindings"]
    return r, binding


def test_rz_addition():
    a = circ(1, lambda q: (q.rz(A, 0), q.rz(B, 0)))
    b = circ(1, lambda q: q.rz(A + B, 0))
    r = proved(a, b)
    assert r.details["symbolic"]["parameters"] == ["a", "b"] and r.metrics["grid_points"] == 9
    proved(a, b, up_to_global_phase=False)
    r, binding = refuted(a, circ(1, lambda q: q.rz(A - B, 0)))
    assert not really_equal(a, circ(1, lambda q: q.rz(A - B, 0)), binding)


@pytest.mark.parametrize("gate", ["rx", "ry", "rz", "p"])
def test_rotation_addition_and_inverse(gate):
    a = circ(1, lambda q: (getattr(q, gate)(A, 0), getattr(q, gate)(B, 0), getattr(q, gate)(-A, 0)))
    b = circ(1, lambda q: getattr(q, gate)(B, 0))
    proved(a, b, up_to_global_phase=False)
    refuted(a, circ(1, lambda q: getattr(q, gate)(-B, 0)))


def test_commuting_rotations():
    a = circ(2, lambda q: (q.rzz(A, 0, 1), q.rz(B, 0), q.rz(C, 1)))
    b = circ(2, lambda q: (q.rz(C, 1), q.rz(B, 0), q.rzz(A, 0, 1)))
    proved(a, b, up_to_global_phase=False)
    # rx does not commute with rzz
    a = circ(2, lambda q: (q.rzz(A, 0, 1), q.rx(B, 0)))
    b = circ(2, lambda q: (q.rx(B, 0), q.rzz(A, 0, 1)))
    r, binding = refuted(a, b)
    assert not really_equal(a, b, binding)


def qaoa(edges, order, gamma, beta, n=4, decompose=False):
    qc = QuantumCircuit(n)
    for q in range(n):
        qc.h(q)
    for i in order:
        u, v = edges[i]
        if decompose:
            qc.cx(u, v)
            qc.rz(2 * gamma, v)
            qc.cx(u, v)
        else:
            qc.rzz(2 * gamma, u, v)
    for q in range(n):
        qc.rx(2 * beta, q)
    return qc


def test_qaoa_layer():
    g, b = Parameter("gamma"), Parameter("beta")
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    a = qaoa(edges, [0, 1, 2, 3], g, b)
    r = proved(a, qaoa(edges, [3, 1, 0, 2], g, b, decompose=True), up_to_global_phase=False)
    assert r.details["symbolic"]["parameters"] == ["beta", "gamma"]
    # one edge missing, a wrong factor, beta and gamma exchanged
    wrong = [
        qaoa(edges[:3], [0, 1, 2], g, b),
        qaoa(edges, [0, 1, 2, 3], g / 2, b),
        qaoa(edges, [0, 1, 2, 3], b, g),
    ]
    for other in wrong:
        r, binding = refuted(a, other)
        assert not really_equal(a, other, binding)
        again = equiv(a, other, bindings=r.details["bindings_repr"])
        assert again.verdict == "fail"


def test_parameter_dependent_global_phase():
    p = circ(1, lambda q: q.p(A, 0))
    rz = circ(1, lambda q: q.rz(A, 0))
    r = proved(p, rz)
    assert codes(r) == ["QA204"] and r.details["symbolic"]["identical_including_global_phase_on_grid"] is False
    r, binding = refuted(p, rz, up_to_global_phase=False)
    assert "QA204" in codes(r)  # the ordinary check's diagnosis at the counterexample
    # with the phase written out, they are equal including the phase
    with_phase = circ(1, lambda q: q.rz(A, 0), global_phase=A / 2)
    r = proved(p, with_phase, up_to_global_phase=False)
    assert r.details["symbolic"]["criterion"] == "strict"
    refuted(p, circ(1, lambda q: q.rz(A, 0), global_phase=-A / 2), up_to_global_phase=False)
    refuted(p, circ(1, lambda q: q.rz(A, 0), global_phase=A / 2 + PI), up_to_global_phase=False)
    proved(p, circ(1, lambda q: q.rz(A, 0), global_phase=A / 2 + 2 * PI), up_to_global_phase=False)
    # a phase that depends on the parameter does not matter up to phase, whatever it is
    proved(p, circ(1, lambda q: q.rz(A, 0), global_phase=7 * A + 0.123))


def test_controlled_phase_is_not_a_global_phase():
    # p on the target of a control is a relative phase: cp(a) is not crz(a), for any way of comparing
    cp = circ(2, lambda q: q.cp(A, 0, 1))
    crz = circ(2, lambda q: q.crz(A, 0, 1))
    refuted(cp, crz)
    fixed = circ(2, lambda q: (q.crz(A, 0, 1), q.p(A / 2, 0)))
    proved(cp, fixed, up_to_global_phase=False)


def test_standard_decompositions_hold_for_all_values():
    proved(circ(2, lambda q: q.cp(A, 0, 1)),
           circ(2, lambda q: (q.p(A / 2, 0), q.cx(0, 1), q.p(-A / 2, 1), q.cx(0, 1), q.p(A / 2, 1))),
           up_to_global_phase=False)
    proved(circ(2, lambda q: q.crz(A, 0, 1)),
           circ(2, lambda q: (q.rz(A / 2, 1), q.cx(0, 1), q.rz(-A / 2, 1), q.cx(0, 1))), up_to_global_phase=False)
    proved(circ(2, lambda q: q.rzz(A, 0, 1)),
           circ(2, lambda q: (q.cx(0, 1), q.rz(A, 1), q.cx(0, 1))), up_to_global_phase=False)
    proved(circ(2, lambda q: q.rxx(A, 0, 1)),
           circ(2, lambda q: (q.h(0), q.h(1), q.rzz(A, 0, 1), q.h(0), q.h(1))), up_to_global_phase=False)
    proved(circ(1, lambda q: q.u(A, B, C, 0)),
           circ(1, lambda q: (q.rz(C, 0), q.ry(A, 0), q.rz(B, 0)), global_phase=(B + C) / 2),
           up_to_global_phase=False)
    proved(circ(1, lambda q: q.rx(A, 0)), circ(1, lambda q: (q.h(0), q.rz(A, 0), q.h(0))), up_to_global_phase=False)
    proved(circ(1, lambda q: q.append(RGate(A, B), [0])),
           circ(1, lambda q: (q.rz(-B, 0), q.rx(A, 0), q.rz(B, 0))), up_to_global_phase=False)
    proved(circ(1, lambda q: q.append(U2Gate(A, B), [0])), circ(1, lambda q: q.u(PI / 2, A, B, 0)),
           up_to_global_phase=False)
    proved(circ(2, lambda q: q.append(CUGate(A, B, C, A), [0, 1])),
           circ(2, lambda q: (q.cu(A, B, C, 0, 0, 1), q.p(A, 0))), up_to_global_phase=False)
    proved(circ(3, lambda q: q.append(MCPhaseGate(A, 2), [0, 1, 2])),
           circ(3, lambda q: q.append(MCPhaseGate(A, 2), [2, 0, 1])), up_to_global_phase=False)


def test_coefficients_and_expressions():
    proved(circ(1, lambda q: (q.rz(A / 3, 0), q.rz(A / 3, 0), q.rz(A / 3, 0))), circ(1, lambda q: q.rz(A, 0)),
           up_to_global_phase=False)
    proved(circ(1, lambda q: (q.rx(2 * A, 0),)), circ(1, lambda q: (q.rx(A, 0), q.rx(A, 0))))
    proved(circ(1, lambda q: q.rz(PI * A, 0)), circ(1, lambda q: (q.rz(PI * A / 2, 0), q.rz(A * PI / 2, 0))))
    proved(circ(1, lambda q: q.rz(A + PI / 2, 0)), circ(1, lambda q: (q.rz(A, 0), q.s(0))))
    proved(circ(1, lambda q: q.rz(A - A, 0)), circ(1, lambda q: q.id(0)), up_to_global_phase=False)
    v = ParameterVector("t", 2)
    proved(circ(1, lambda q: (q.rz(v[0], 0), q.rz(v[1], 0))), circ(1, lambda q: q.rz(v[0] + v[1], 0)))
    refuted(circ(1, lambda q: q.rz(A / 3, 0)), circ(1, lambda q: q.rz(A / 2, 0)))
    refuted(circ(1, lambda q: q.rz(A + PI / 2, 0)), circ(1, lambda q: (q.rz(A, 0), q.sdg(0))))


def test_parameterised_custom_gates_are_expanded():
    block = QuantumCircuit(2, name="blk", global_phase=A)
    block.rzz(A, 0, 1)
    block.rx(B, 0)
    a = QuantumCircuit(3)
    a.append(block.to_gate(), [0, 1])
    a.append(block.to_gate(), [1, 2])
    b = QuantumCircuit(3, global_phase=2 * A)
    b.rzz(A, 0, 1)
    b.rx(B, 0)
    b.rzz(A, 1, 2)
    b.rx(B, 1)
    proved(a, b, up_to_global_phase=False)
    b.global_phase = A
    refuted(a, b, up_to_global_phase=False)
    proved(a, b)


def test_parameter_in_only_one_circuit():
    a = circ(1, lambda q: (q.rz(A, 0), q.rz(-A, 0), q.rx(B, 0)))
    b = circ(1, lambda q: q.rx(B, 0))
    proved(a, b, up_to_global_phase=False)
    refuted(circ(1, lambda q: (q.rz(A, 0), q.rx(B, 0))), b)


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_transpiled_parameterised_circuit(level):
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.ry(A, 0)
    qc.crz(B, 0, 1)
    qc.cp(A / 2, 1, 2)
    qc.rxx(A + B, 0, 2)
    out = transpile(qc, basis_gates=["rz", "sx", "cx"], coupling_map=[[0, 1], [1, 2]], optimization_level=level,
                    seed_transpiler=3)
    assert out.parameters
    r = proved(qc, out)
    assert r.details["layout_applied"]["b"] is True
    binding = {"a": 0.37, "b": -1.2}
    assert equiv(qc, out, bindings=binding).verdict == "pass"
    broken = out.copy()
    broken.rz(A, 0)
    assert equiv(qc, broken).verdict == "fail"


def test_measured_circuits():
    a = circ(2, lambda q: (q.h(0), q.ry(A, 1), q.cx(0, 1)))
    a.measure_all()
    b = circ(2, lambda q: (q.h(0), q.ry(A, 1), q.cx(0, 1), q.rz(B, 0), q.p(A, 1)))
    b.measure_all()
    r = proved(a, b)
    assert r.details["symbolic"]["criterion"] == "measured" and r.details["compare"] == "measured"
    assert "QA206" in codes(r) or "QA103" in codes(r)
    refuted(a, b, compare="unitary")
    # measuring into different classical bits is a fail whatever the parameters are
    c = QuantumCircuit(2, 2)
    c.h(0)
    c.ry(A, 1)
    c.cx(0, 1)
    c.measure([0, 1], [1, 0])
    d = QuantumCircuit(2, 2)
    d.h(0)
    d.ry(A, 1)
    d.cx(0, 1)
    d.measure([0, 1], [0, 1])
    r = equiv(c, d)
    assert r.verdict == "fail" and "QA205" in codes(r)


# ================================================================ soundness of the grid


def no_samples(monkeypatch):
    monkeypatch.setattr(_params, "SAMPLES", 0)


@pytest.mark.parametrize("extra", [2, 3, 4, 5, 6, 8, 12, 16, 31, 32])
def test_grid_is_fine_enough_for_high_frequencies(monkeypatch, extra):
    """rz(a) and rz(a) rz(extra*a) agree (up to phase) whenever extra*a/2 is a multiple of pi: on every
    coarse dyadic grid. Without the sampled bindings, the proof grid alone must tell them apart."""
    no_samples(monkeypatch)
    a = circ(1, lambda q: (q.h(0), q.rz(A, 0)))
    b = circ(1, lambda q: (q.h(0), q.rz(A, 0), q.rz(extra * A, 0)))
    for phase in (True, False):
        r = equiv(a, b, up_to_global_phase=phase)
        assert r.verdict == "fail", r.summary
        assert r.findings[0].data["counterexample"]["found_by"] == "a grid point of the proof"
        assert not really_equal(a, b, r.details["bindings"], up_to_phase=phase)
    # and the grid has at least as many points as the theorem asks for
    grid = equiv(a, a).details["symbolic"]["grid"]
    assert grid[0]["points"] == 3  # exponents {-2, 0, 2}


@pytest.mark.parametrize("gate", ["cp", "crz", "crx"])
def test_grid_with_controlled_gates(monkeypatch, gate):
    """A controlled rotation has the exponent 0 next to +-n: the grid must not assume one parity."""
    no_samples(monkeypatch)
    a = circ(2, lambda q: (q.h(0), q.h(1), getattr(q, gate)(A, 0, 1)))
    for k in (2, 3, 4, 8):
        b = circ(2, lambda q: (q.h(0), q.h(1), getattr(q, gate)((k + 1) * A, 0, 1)))
        r = equiv(a, b)
        assert r.verdict == "fail", (gate, k, r.summary)
        assert not really_equal(a, b, r.details["bindings"])
    assert equiv(a, a).verdict == "pass"


def test_two_parameters_that_cancel_on_the_diagonal(monkeypatch):
    """Equal whenever a == b: a grid that only moved the parameters together would pass."""
    no_samples(monkeypatch)
    a = circ(1, lambda q: (q.h(0), q.rz(A, 0), q.rz(-B, 0)))
    b = circ(1, lambda q: q.h(0))
    r = equiv(a, b)
    assert r.verdict == "fail" and r.details["bindings"]["a"] != r.details["bindings"]["b"]


def test_exponent_sets_and_point_counts():
    def grid(a, b, **kw):
        return {g["parameter"]: g for g in equiv(a, b, **kw).details["symbolic"]["grid"]}

    rz = circ(1, lambda q: q.rz(A, 0))
    # up to phase: exponents of the 2x2 minors, {-1,1} + {-1,1} = {-2,0,2}: 3 points, step 2
    g = grid(rz, rz)["a"]
    assert (g["exponent_range"], g["exponent_step"], g["points"]) == ([-2, 2], 2, 3)
    # including the phase: the entries themselves, {-1, 1}: 2 points
    g = grid(rz, rz, up_to_global_phase=False)["a"]
    assert (g["exponent_range"], g["exponent_step"], g["points"]) == ([-1, 1], 2, 2)
    # p has exponents {0, 2}; against rz {-1, 1} the union {-1, 0, 1, 2} has step 1: 4 points
    p = circ(1, lambda q: q.p(A, 0))
    g = grid(p, circ(1, lambda q: q.rz(A, 0), global_phase=A / 2), up_to_global_phase=False)["a"]
    assert (g["exponent_range"], g["exponent_step"], g["points"]) == ([-1, 3], 2, 3) or g["points"] >= 3
    # crz: {-1, 0, 1} per gate
    crz = circ(2, lambda q: q.crz(A, 0, 1))
    g = grid(crz, crz, up_to_global_phase=False)["a"]
    assert (g["exponent_range"], g["exponent_step"], g["points"]) == ([-1, 1], 1, 3)
    # a/3 three times: common denominator 3
    third = circ(1, lambda q: (q.rz(A / 3, 0), q.rz(A / 3, 0), q.rz(A / 3, 0)))
    g = grid(third, rz, up_to_global_phase=False)["a"]
    assert g["common_denominator"] == 3 and g["points"] == 4  # {-3, -1, 1, 3}


def test_every_grid_point_is_checked(monkeypatch):
    """The proof evaluates exactly the product grid (counted through the exact engine)."""
    from qassert.engines.exact import ExactEngine

    calls = []
    original = ExactEngine.exact_unitary

    def counting(self, prepared):
        calls.append(1)
        return original(self, prepared)

    monkeypatch.setattr(ExactEngine, "exact_unitary", counting)
    a = circ(1, lambda q: (q.rz(A, 0), q.rz(B, 0), q.rx(C, 0)))
    b = circ(1, lambda q: (q.rz(A + B, 0), q.rx(C, 0)))
    r = proved(a, b)
    assert r.metrics["grid_points"] == 27 and len(calls) == 2 * 27


# ================================================================ what is not decided


def undecided(a, b, **kw):
    r = equiv(a, b, **kw)
    assert r.verdict == "inconclusive", r.summary
    assert codes(r) == ["QA210"] and r.confidence in ("heuristic", "none")
    assert r.details["symbolic"]["decided_by"] is None and r.details["symbolic"]["not_proven_because"]
    assert r.details["engine"]["guarantee"] is None
    return r


def test_non_affine_angles_are_never_a_pass():
    a = circ(1, lambda q: q.rz(A * B, 0))
    r = undecided(a, a)
    assert r.confidence == "heuristic" and len(r.findings[0].data["samples"]) == _params.SAMPLES
    assert "not an affine function" in r.summary
    undecided(circ(1, lambda q: q.rz(A.sin(), 0)), circ(1, lambda q: q.rz(A.sin(), 0)))
    # ... but a difference is still found
    refuted(a, circ(1, lambda q: q.rz(A + B, 0)))


def test_constants_that_are_not_multiples_of_pi():
    a = circ(1, lambda q: q.rz(A + 1.0, 0))
    r = undecided(a, a)
    assert "not a multiple of pi" in r.summary
    undecided(circ(1, lambda q: q.rz(A + PI / 3, 0)), circ(1, lambda q: q.rz(A + PI / 3, 0)))
    undecided(circ(1, lambda q: (q.rz(A, 0), q.rz(0.3, 0))), circ(1, lambda q: (q.rz(0.3, 0), q.rz(A, 0))))


def test_mixed_rational_and_pi_coefficients():
    a = circ(1, lambda q: (q.rz(A, 0), q.rz(PI * A, 0)))
    r = undecided(a, a)
    assert "commensurate" in r.summary


def test_too_many_grid_points():
    v = ParameterVector("t", 9)
    a = QuantumCircuit(3)
    for i in range(9):
        a.ry(v[i], i % 3)
        a.cx(i % 3, (i + 1) % 3)
    r = undecided(a, a)
    assert "above the limit" in r.summary and r.details["symbolic"]["grid_points"] == 3**9


def test_float_coefficient_with_a_huge_denominator():
    a = circ(1, lambda q: q.rz(1.2345678 * A, 0))  # not a fraction with a small denominator: 2^52 Fourier modes
    r = undecided(a, a)
    assert "frequency" in r.summary or "grid points" in r.summary
    assert equiv(a, circ(1, lambda q: q.rz(1.2345679 * A, 0))).verdict == "fail"


def test_dynamic_parameterised_circuits_are_not_proved():
    def build(angle):
        qc = QuantumCircuit(1, 1)
        qc.ry(angle, 0)
        qc.measure(0, 0)
        qc.x(0)
        return qc

    r = undecided(build(A), build(A))
    assert "instrument" in r.summary
    assert equiv(build(A), build(-A + 1)).verdict == "fail"
    undecided(circ(1, lambda q: q.rz(A, 0)), circ(1, lambda q: q.rz(A, 0)), input_qubits=[0])


def test_too_wide_for_the_exact_engine():
    a = QuantumCircuit(8)
    for i in range(8):
        a.ry(A, i)
    r = undecided(a, a)
    assert "exact engine" in r.summary


def test_difference_below_atol_is_inconclusive_not_a_pass():
    a = circ(1, lambda q: (q.rz(A, 0), q.rz(PI / 2**9, 0)))
    b = circ(1, lambda q: q.rz(A, 0))
    r = undecided(a, b, atol=0.1)
    assert "not identical" in r.summary
    assert equiv(a, b).verdict == "fail"


def test_forced_exact_engine():
    a = circ(1, lambda q: (q.rz(A, 0), q.rz(B, 0)))
    b = circ(1, lambda q: q.rz(A + B, 0))
    r = equiv(a, b, engine="exact")
    assert r.verdict == "pass" and r.confidence == "proven"
    assert "cannot check generic" in r.details["symbolic"]["samples_note"]
    r = equiv(a, circ(1, lambda q: q.rz(A - B, 0)), engine="exact")
    assert r.verdict == "fail" and r.confidence == "proven"


def test_without_the_exact_engine_nothing_is_proved(monkeypatch):
    from qassert.engines import registry

    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "exact")
    registry.refresh()
    a = circ(1, lambda q: (q.rz(A, 0), q.rz(B, 0)))
    r = undecided(a, circ(1, lambda q: q.rz(A + B, 0)))
    assert "not available" in r.summary
    assert equiv(a, circ(1, lambda q: q.rz(A - B, 0))).verdict == "fail"


def test_errors_are_passed_on():
    a = circ(1, lambda q: q.rz(A, 0))
    assert equiv(a, a, method="nope").verdict == "error"
    assert equiv(a, a, atol=-1).verdict == "error"
    assert equiv(a, "not a circuit").verdict == "error"
    assert equiv(a, a, engine="no-such-engine").verdict == "error"


def test_result_is_deterministic_and_serialisable():
    a = circ(2, lambda q: (q.rzz(A, 0, 1), q.rx(B, 0)))
    b = circ(2, lambda q: (q.rx(B, 0), q.rzz(A, 0, 1)))
    first, second = equiv(a, b).to_json(), equiv(a, b).to_json()
    assert first == second
    ok = equiv(a, a)
    assert json.loads(ok.to_json())["details"]["symbolic"]["grid_points"] == ok.metrics["grid_points"]


# ================================================================ differential fuzz


def _random_parameterised(rng, n, size, params):
    qc = QuantumCircuit(n)
    for _ in range(size):
        kind = rng.choice(["rz", "rx", "ry", "p", "rzz", "crz", "cp", "h", "cx", "s", "t", "u", "rxx", "fixed"])
        p, q = rng.choice(params), rng.choice(params)
        angle = rng.choice([p, -p, 2 * p, p / 2, p + q, p - q, p + PI / 2, p / 2 - PI / 4, 3 * p])
        two = rng.sample(range(n), 2) if n > 1 else None
        if kind in ("rz", "rx", "ry", "p"):
            getattr(qc, kind)(angle, rng.randrange(n))
        elif kind in ("rzz", "crz", "cp", "rxx") and two:
            getattr(qc, kind)(angle, *two)
        elif kind == "cx" and two:
            qc.cx(*two)
        elif kind in ("h", "s", "t"):
            getattr(qc, kind)(rng.randrange(n))
        elif kind == "u":
            qc.u(angle, rng.choice([0, PI / 2, q]), rng.choice([0, PI / 4, -q]), rng.randrange(n))
        elif kind == "fixed":
            qc.rz(rng.choice([PI / 2, PI / 4, -PI / 8]), rng.randrange(n))
    return qc


def _numerically_equal_everywhere(a, b, names, rng, up_to_phase=True):
    return all(
        really_equal(a, b, {name: rng.uniform(-4, 4) for name in names}, up_to_phase) for _ in range(6)
    )


@pytest.mark.parametrize("seed", range(30))
def test_fuzz_equivalent_rewrites_are_proved(seed):
    rng = random.Random(seed)
    params = [A, B][: rng.randint(1, 2)]
    n = rng.randint(1, 3)
    qc = _random_parameterised(rng, n, rng.randint(1, 7), params)
    if not qc.parameters:
        qc.rz(A, 0)
    out = transpile(qc, basis_gates=["rz", "sx", "cx"], optimization_level=rng.choice([0, 1]), seed_transpiler=seed)
    r = equiv(qc, out)
    names = sorted({p.name for p in qc.parameters} | {p.name for p in out.parameters})
    assert _numerically_equal_everywhere(qc, out, names, rng)
    assert r.verdict in ("pass", "inconclusive"), r.summary
    if r.verdict == "pass":
        assert r.confidence == "proven"
    else:
        # (a transpiler may leave a constant angle a few ulps off pi/4, which the exact engine does not read)
        assert any(text in r.summary for text in ("above the limit", "frequency", "grid points",
                                                   "exact engine cannot evaluate")), r.summary


@pytest.mark.parametrize("seed", range(40))
def test_fuzz_mutations_never_pass(monkeypatch, seed):
    """A circuit and a mutated copy: `pass` only if they really are equal at random points; and the
    proof grid alone (no sampled bindings) is as strict."""
    rng = random.Random(1000 + seed)
    params = [A, B][: rng.randint(1, 2)]
    n = rng.randint(1, 3)
    qc = _random_parameterised(rng, n, rng.randint(1, 6), params)
    if not qc.parameters:
        qc.rz(A, 0)
    other = qc.copy()
    p = rng.choice(list(qc.parameters))
    mutation = rng.choice(["rz", "rx", "p", "crz", "global"])
    k = rng.choice([1, 2, 3, 4, 8])
    if mutation == "global":
        other.global_phase = other.global_phase + k * p
    elif mutation == "crz" and n > 1:
        other.crz(k * p, 0, 1)
    else:
        getattr(other, mutation if mutation != "crz" else "rz")(k * p, rng.randrange(n))
    names = sorted({x.name for x in qc.parameters})
    for phase in (True, False):
        truth = _numerically_equal_everywhere(qc, other, names, rng, up_to_phase=phase)
        for samples in (_params.SAMPLES, 0):
            monkeypatch.setattr(_params, "SAMPLES", samples)
            r = equiv(qc, other, up_to_global_phase=phase)
            if r.verdict == "pass":
                assert truth, (seed, phase, samples, r.summary)
            if r.verdict == "fail":
                assert not truth
                assert not really_equal(qc, other, r.details["bindings"], up_to_phase=phase)


# ================================================================ front ends


QASM_A = 'OPENQASM 3.0; include "stdgates.inc"; input float a; input float b; qubit[1] q; rz(a) q[0]; rz(b) q[0];'
QASM_B = 'OPENQASM 3.0; include "stdgates.inc"; input float a; input float b; qubit[1] q; rz(a + b) q[0];'
QASM_C = 'OPENQASM 3.0; include "stdgates.inc"; input float a; input float b; qubit[1] q; rz(a - b) q[0];'


def run_cli(capsys, *argv):
    from qassert.cli import main

    code = main(list(argv) + ["--format", "json"])
    return code, json.loads(capsys.readouterr().out)


def test_cli(capsys, tmp_path):
    code, d = run_cli(capsys, "equiv", QASM_A, QASM_B)
    assert code == 0 and d["verdict"] == "pass" and d["confidence"] == "proven"
    code, d = run_cli(capsys, "equiv", QASM_A, QASM_C)
    assert code == 1 and d["findings"][0]["code"] == "QA209"
    code, d = run_cli(capsys, "equiv", QASM_A, QASM_C, "--bindings", '{"a": 1, "b": 0}')
    assert code == 0 and d["details"]["bindings"] == {"a": 1.0, "b": 0.0}
    code, d = run_cli(capsys, "equiv", QASM_A, QASM_C, "--bindings", '[{"a": 1, "b": 0}, {"a": 1, "b": "pi/2"}]')
    assert code == 1 and d["details"]["aggregate"]["verdicts"] == ["pass", "fail"]
    path = tmp_path / "values.json"
    path.write_text('{"a": "pi/2", "b": "pi/2"}')
    code, d = run_cli(capsys, "state", QASM_A, "--target", "zero", "--bindings", str(path))
    assert code == 0 and d["details"]["bindings"]["a"] == pytest.approx(PI / 2)
    code, d = run_cli(capsys, "trace", QASM_A, "--bindings", '{"a": 0.1, "b": 0.2}')
    assert code == 0 and len(d["details"]["steps"]) == 2
    code, d = run_cli(capsys, "state", QASM_A, "--target", "zero", "--bindings", "{not json")
    assert code == 3 and d["findings"][0]["code"] == "QA904"
    code, d = run_cli(capsys, "state", QASM_A, "--target", "zero")
    assert code == 3 and "bindings" in d["findings"][0]["hint"]
    code, d = run_cli(capsys, "cost", QASM_A, "--max-t-count", "1", "--bindings", '{"a": "pi/4", "b": "pi/4"}')
    assert code == 1 and d["findings"][0]["code"] == "QA401" and d["metrics"]["t_count"] == 2
    code, d = run_cli(capsys, "cost", QASM_A, "--max-t-count", "5")
    assert code == 2 and d["findings"][0]["code"] == "QA402"
    code, d = run_cli(capsys, "cost", QASM_A, "--max-t-depth", "2", "--synthesis-epsilon", "1e-6",
                      "--bindings", '{"a": "pi/4", "b": "-pi/4"}')
    assert code == 0 and d["metrics"]["t_depth"] == 2
    assert d["details"]["t"]["before"]["synthesis_estimate"]["exact"] is False


def test_cli_text_output(capsys):
    from qassert.cli import main

    assert main(["equiv", QASM_A, QASM_B, "--format", "text"]) == 0
    out = capsys.readouterr().out
    assert "proof: 9 exact grid evaluation(s)" in out and "parameters: a, b" in out
    assert main(["equiv", QASM_A, QASM_C, "--format", "text"]) == 1
    assert "counterexample bindings" in capsys.readouterr().out
    assert main(["cost", "OPENQASM 2.0; include \"qelib1.inc\"; qreg q[3]; ccx q[0],q[1],q[2]; rz(0.3) q[0];",
                 "--format", "text"]) == 0
    assert "T-count 7" in capsys.readouterr().out


def test_mcp_tools():
    from qassert import mcp_server as m

    d = m.check_equivalence(QASM_A, QASM_B)
    assert d["verdict"] == "pass" and d["confidence"] == "proven"
    d = m.check_equivalence(QASM_A, QASM_C)
    assert d["verdict"] == "fail" and d["findings"][0]["code"] == "QA209"
    d = m.check_equivalence(QASM_A, QASM_C, bindings=[{"a": 0.5, "b": 0}, {"a": 0.5, "b": 1}])
    assert d["verdict"] == "fail" and d["metrics"]["num_fail"] == 1
    d = m.assert_state(QASM_A, "zero", bindings={"a": "pi/3", "b": 0.1})
    assert d["verdict"] == "pass"
    d = m.trace_circuit(QASM_A, bindings={"a": 0.1, "b": 0.2})
    assert d["verdict"] == "pass"
    d = m.circuit_cost(QASM_A, max_t_count=0, bindings={"a": "pi/4", "b": 0})
    assert d["verdict"] == "fail" and d["findings"][0]["code"] == "QA401"
    d = m.circuit_cost(QASM_A, max_t_count=0)
    assert d["verdict"] == "inconclusive" and d["findings"][0]["code"] == "QA402"
    d = m.circuit_cost(QASM_A, max_t_depth=3, synthesis_epsilon=1e-3, bindings={"a": "pi/4", "b": 0})
    assert d["verdict"] == "pass" and d["metrics"]["t_count"] == 1
    info = m.qassert_info()
    assert {"QA209", "QA210", "QA402"} <= set(info["finding_codes"])
    assert "parameterised_circuits" in info and "t_count" in info


def test_pytest_helpers():
    from qassert.pytest_plugin import assert_cost_ok, assert_equiv_ok, assert_state_ok

    assert assert_equiv_ok(QASM_A, QASM_B).confidence == "proven"
    with pytest.raises(AssertionError, match="QA209"):
        assert_equiv_ok(QASM_A, QASM_C)
    assert_equiv_ok(QASM_A, QASM_C, bindings={"a": 1, "b": 0})
    assert_state_ok(QASM_A, "zero", bindings=[{"a": 1, "b": 0}, {"a": 2, "b": 1}])
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    assert_cost_ok(qc, budget={"t_count": 7, "t_depth": 7})
    with pytest.raises(AssertionError, match="QA401"):
        assert_cost_ok(qc, budget={"t_count": 6})
    qc.rz(0.2, 0)
    with pytest.raises(AssertionError, match="QA402"):
        assert_cost_ok(qc, budget={"t_count": 7})


def test_run_check_passes_bindings_through():
    from qassert import run_check

    a = circ(1, lambda q: (q.rz(A, 0), q.rz(B, 0)))
    b = circ(1, lambda q: q.rz(A + B, 0))
    assert run_check("equiv", a, b, timeout=60).confidence == "proven"
    assert run_check("equiv", a, b, timeout=60, bindings={"a": 1, "b": 2}).verdict == "pass"
    assert run_check("assert_state", a, "zero", timeout=60, bindings={"a": 1, "b": 2}).verdict == "pass"


# ================================================================ review cases


def test_phase_inside_a_controlled_gate_is_relative():
    import warnings

    blk = QuantumCircuit(1, name="blk", global_phase=A)
    blk.rx(B, 0)
    plain = QuantumCircuit(1, name="blk0")
    plain.rx(B, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with_phase = blk.to_gate().control(1, annotated=False)
        without = plain.to_gate().control(1, annotated=False)
    a = circ(2, lambda q: q.append(with_phase, [0, 1]))
    refuted(a, circ(2, lambda q: q.append(without, [0, 1])))
    proved(a, circ(2, lambda q: (q.append(without, [0, 1]), q.p(A, 0))), up_to_global_phase=False)
    proved(a, circ(2, lambda q: (q.crx(B, 0, 1), q.p(A, 0))), up_to_global_phase=False)


def test_periods_and_constant_turns():
    rz = circ(1, lambda q: q.rz(A, 0))
    proved(rz, circ(1, lambda q: (q.rz(A, 0), q.rz(4 * PI, 0))), up_to_global_phase=False)
    refuted(rz, circ(1, lambda q: (q.rz(A, 0), q.rz(2 * PI, 0))), up_to_global_phase=False)  # rz(2 pi) = -1
    proved(rz, circ(1, lambda q: (q.rz(A, 0), q.rz(2 * PI, 0))))
    proved(rz, circ(1, lambda q: q.rz(A + 4 * PI, 0)), up_to_global_phase=False)
    refuted(rz, circ(1, lambda q: q.rz(A + 2 * PI, 0)), up_to_global_phase=False)
    p = circ(1, lambda q: q.p(A, 0))
    proved(p, circ(1, lambda q: q.p(A + 2 * PI, 0)), up_to_global_phase=False)
    refuted(p, circ(1, lambda q: q.p(A + PI, 0)))


def test_padding_and_high_frequencies():
    narrow = circ(1, lambda q: q.rx(A, 0))
    proved(narrow, circ(3, lambda q: q.rx(A, 0)))
    refuted(narrow, circ(3, lambda q: (q.rx(A, 0), q.rz(A, 2))))
    fast = circ(1, lambda q: q.rz(1000 * A, 0))
    r = proved(fast, circ(1, lambda q: [q.rz(250 * A, 0) for _ in range(4)]), up_to_global_phase=False)
    assert r.metrics["grid_points"] == 5  # exponents {-1000, -500, 0, 500, 1000}
    refuted(fast, circ(1, lambda q: [q.rz(250 * A, 0) for _ in range(3)]))


def test_constant_angles_off_the_grid_are_never_ignored():
    rz = circ(1, lambda q: q.rz(A, 0))
    for tiny in (1e-9, 1e-300):
        r = equiv(rz, circ(1, lambda q: (q.rz(A, 0), q.rz(tiny, 0))))
        assert r.verdict == "inconclusive" and "exact engine cannot evaluate" in r.summary
    r = equiv(rz, circ(1, lambda q: q.rz(A + 1e-12, 0)))
    assert r.verdict == "inconclusive"
    # the double next to 4/3 is not 4/3: no proof (2^52 Fourier modes), and no false pass
    r = equiv(circ(1, lambda q: q.rz((4 * A) / 3, 0)), circ(1, lambda q: q.rz(math.nextafter(4 / 3, 2) * A, 0)))
    assert r.verdict == "inconclusive"
