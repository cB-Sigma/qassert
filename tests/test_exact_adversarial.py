"""Adversarial tests of the exact-arithmetic engine: independent references, boundaries, differential runs.

Everything here checks the engine against something that does not share its code: schoolbook
polynomial arithmetic, a Taylor series in rationals, ``qiskit.quantum_info.Operator``, the dense
engine, or a truth value worked out by hand with ``fractions.Fraction``.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import MCPhaseGate, MCXGate, RYGate, get_standard_gate_name_mapping
from qiskit.quantum_info import Operator, Statevector
from qiskit.transpiler import CouplingMap

import qassert
from qassert.core import _cyclo, _exactcheck, _exactsim, _sim
from qassert.core._cyclo import Scalar
from qassert.engines.base import ExactArray
from qassert.engines.exact import ExactEngine

from test_exact_engine import clifford_t, random_circuit

pytestmark = pytest.mark.bundled_engines

PI = math.pi


def down(x: float) -> float:
    return math.nextafter(x, -math.inf)


def up(x: float) -> float:
    return math.nextafter(x, math.inf)


# --------------------------------------------------------------------------- ring arithmetic


def _schoolbook(a, b):
    """Product modulo x^d + 1, coefficient by coefficient."""
    d = len(a)
    out = [0] * d
    for i in range(d):
        for j in range(d):
            if i + j >= d:
                out[i + j - d] -= a[i] * b[j]
            else:
                out[i + j] += a[i] * b[j]
    return out


def test_products_match_schoolbook_reduction_at_every_size_of_integer():
    rng = np.random.default_rng(1)
    for order in (4, 8, 16, 32):
        d = order // 2
        for bits in (3, 20, 31, 40, 61, 62, 70, 200):
            for _ in range(20):
                a = [int(rng.integers(-9, 10)) * 2**bits // 9 + int(rng.integers(-5, 6)) for _ in range(d)]
                b = [int(rng.integers(-9, 10)) * 2**bits // 9 + int(rng.integers(-5, 6)) for _ in range(d)]
                expected = _schoolbook(a, b)
                dtypes = [object] + ([np.int64] if bits < 62 else [])
                for dtype in dtypes:
                    got = _cyclo.mul(np.array(a, dtype=dtype), np.array(b, dtype=dtype))
                    assert [int(v) for v in got] == expected, (order, bits, dtype)
                element = np.array(a, dtype=object)
                assert _cyclo.is_real(_cyclo.abs2(element))
                for j in (-3, 1, d, d + 1, 2 * d, 5 * d + 2):
                    unit = [0] * d
                    unit[(j % (2 * d)) % d] = -1 if j % (2 * d) >= d else 1
                    assert [int(v) for v in _cyclo.shift(element, j)] == _schoolbook(a, unit)


def _cosine(x: Fraction, digits: int = 60) -> Fraction:
    """cos(x) by its Taylor series in rationals, to about ``digits`` decimal places."""
    scale = 10**digits
    term = total = Fraction(1)
    k = 0
    while abs(term) > Fraction(1, scale * 1000):
        k += 2
        term = -term * x * x / (k * (k - 1))
        term = Fraction(int(term * scale * 10**6), scale * 10**6)
        total += term
    return total


def test_cosine_bounds_enclose_an_independent_evaluation_and_are_tight():
    pi = Fraction(_cyclo.PI_LOW + _cyclo.PI_HIGH) / 2
    slack = Fraction(1, 10**50)
    for order in (4, 8, 16, 64, 512):
        reference = [_cosine(2 * pi * j / order) for j in range(order // 2)]
        for bits in (8, 64, 128):
            lo, hi = _cyclo.cos_bounds(order, bits)
            for j, value in enumerate(reference):
                assert lo[j] <= (value + slack) * 2**bits and (value - slack) * 2**bits <= hi[j], (order, bits, j)
                assert hi[j] - lo[j] <= 64 * order, (order, bits, j)


def test_signs_of_tiny_and_cancelling_real_elements():
    for order in (8, 32, 256):
        root2 = Scalar.root(order, order // 8) - Scalar.root(order, 3 * order // 8)
        assert root2 * root2 == 2 and root2.sign() == 1
        power = Scalar.rational(order, 1)
        for n in range(1, 260):  # (sqrt(2) - 1)^n = a - b sqrt(2) with a, b ~ 2.4^n: total cancellation
            power = power * (root2 - 1)
            assert power.sign() == 1 and (-power).sign() == -1
            assert Fraction(1, 3**n) < power < Fraction(1, 2**n)
    # a scalar has one representation, whatever it was built from
    assert Scalar(8, [2, 4, 0, -2], 4) == Scalar(8, [1, 2, 0, -1], 2)
    assert hash(Scalar(8, [2, 4, 0, -2], 4)) == hash(Scalar(8, [1, 2, 0, -1], 2))
    zero = Scalar(8, [0, 0, 0, 0], 8)
    assert zero == 0 and zero.den == 1 and zero.sign() == 0
    assert Scalar.root(8, 3).lifted(64) == Scalar.root(64, 24)
    with pytest.raises(ValueError):
        Scalar.root(8, 1).sign()  # not real


# --------------------------------------------------------------------------- int64 and Python integers


def _both_kernels(qc, columns=False, monkeypatch=None):
    program = _exactsim.compile_circuit(_sim.prepare(qc), 10)
    fast = _exactsim.run(program, columns=columns)
    monkeypatch.setattr(_exactsim, "_INT64_SAFE", 0)  # Python integers from the first gate on
    slow = _exactsim.run(program, columns=columns)
    monkeypatch.undo()
    assert slow[0].dtype == object
    assert fast[1:] == slow[1:]
    assert np.array_equal(fast[0].astype(object), slow[0])
    assert _exactcheck._unit_columns(ExactArray(slow[0], slow[1], slow[2]))
    return fast[0]


def test_int64_kernel_equals_the_big_integer_kernel_across_the_switch(monkeypatch):
    rng = np.random.default_rng(7)
    switched = 0
    # long sequences whose denominators cannot be reduced: the coefficients pass 2**62
    for n, reps, k in ((1, 150, 3), (2, 90, 4), (1, 110, 9)):
        qc = QuantumCircuit(n)
        for _ in range(reps):
            q = int(rng.integers(n))
            qc.ry(PI / 2**k * (2 * int(rng.integers(1, 2**k)) + 1), q)
            qc.h(q)
            qc.t(q)
            if n > 1:
                qc.ch(q, (q + 1) % n)
                qc.crx(PI / 2**k, (q + 1) % n, q)
        switched += _both_kernels(qc, monkeypatch=monkeypatch).dtype == object
        switched += _both_kernels(qc, columns=True, monkeypatch=monkeypatch).dtype == object
    assert switched == 6
    # many controls, open controls, controlled rotations
    qc = QuantumCircuit(6)
    qc.h(range(6))
    for _ in range(25):
        qc.append(MCXGate(5, ctrl_state=int(rng.integers(32))), [int(x) for x in rng.permutation(6)])
        qc.append(MCPhaseGate(PI / 8, 5), range(6))
        qc.ry(PI / 8, int(rng.integers(6)))
        qc.append(RYGate(PI / 4).control(3, ctrl_state=int(rng.integers(8)), annotated=False), [int(x) for x in rng.permutation(6)[:4]])
    _both_kernels(qc, monkeypatch=monkeypatch)
    for _ in range(4):
        _both_kernels(random_circuit(rng, 3, 60, max_k=6), monkeypatch=monkeypatch)
        _both_kernels(random_circuit(rng, 2, 60, max_k=5), columns=True, monkeypatch=monkeypatch)


def test_a_run_from_an_exact_initial_state_equals_the_composed_circuit():
    rng = np.random.default_rng(11)
    engine = ExactEngine()
    for _ in range(12):
        n = int(rng.integers(1, 4))
        first = random_circuit(rng, n, 10, max_k=int(rng.integers(1, 7)))
        second = random_circuit(rng, n, 10, max_k=int(rng.integers(1, 7)))
        start = engine.exact_state(_sim.prepare(first))
        continued = engine.exact_state(_sim.prepare(second), initial=start)
        whole = engine.exact_state(_sim.prepare(first.compose(second)))
        order = max(continued.order, whole.order)
        assert continued.exponent == whole.exponent
        assert np.array_equal(
            _cyclo.to_object(_cyclo.lift(continued.coefficients, continued.order, order)),
            _cyclo.to_object(_cyclo.lift(whole.coefficients, whole.order, order)),
        )
        assert len(continued.interpretations) == len(start.interpretations) + len(
            engine.exact_state(_sim.prepare(second)).interpretations
        )


# --------------------------------------------------------------------------- gates against qiskit's Operator


def test_every_standard_gate_matches_qiskit_operator_with_random_grid_angles_and_qubit_orders():
    rng = np.random.default_rng(0)
    engine = ExactEngine()
    checked = 0
    for name, gate in sorted(get_standard_gate_name_mapping().items()):
        if name in ("measure", "reset", "delay"):
            continue
        for _ in range(3 if gate.params else 1):
            params = [float(rng.integers(-40, 40)) * PI / 2 ** int(rng.integers(0, 5)) for _ in gate.params]
            instance = type(gate)(*params) if params else gate
            qc = QuantumCircuit(max(instance.num_qubits, 1))
            qc.append(instance, [int(q) for q in rng.permutation(instance.num_qubits)])
            exact = engine.exact_unitary(_sim.prepare(qc)).to_dense()
            assert np.max(np.abs(exact - Operator(qc).data)) < 1e-12, (name, params)
            checked += 1
    assert checked > 90


def test_controlled_user_gates_carry_the_global_phase_of_their_definition():
    engine = ExactEngine()
    inner = QuantumCircuit(2, global_phase=PI / 4)
    inner.h(0)
    inner.cx(0, 1)
    inner.t(1)
    gate = inner.to_gate(label="foo")
    outer = QuantumCircuit(3, global_phase=PI / 8)
    outer.append(gate.control(1, annotated=False), [2, 0, 1])
    outer.append(gate.inverse(), [1, 2])
    cases = [gate, gate.control(1, annotated=False), gate.control(2, ctrl_state=1, annotated=False),
                 gate.inverse().control(1, annotated=False), outer.to_gate().control(1, annotated=False),
                 outer.to_gate().control(2, ctrl_state=0, annotated=False)]
    for operation in cases:
        qc = QuantumCircuit(operation.num_qubits)
        qc.append(operation, list(reversed(range(operation.num_qubits))))
        exact = engine.exact_unitary(_sim.prepare(qc)).to_dense()
        assert np.max(np.abs(exact - Operator(qc).data)) < 1e-12, operation.name


# --------------------------------------------------------------------------- angles


def test_unrelated_large_angles_are_not_read_as_grid_angles():
    """The tolerance (8 ulps of the angle) must stay negligible against the grid spacing.

    Near 1e11 an ulp is 1.5e-5 and the grid pi/1024 is 3e-3: one arbitrary float in eight used to be
    "recognised", up to 5e-4 rad away from the grid point it was read as.
    """
    rec = _cyclo.recognise_angle
    rng = np.random.default_rng(0)
    for low, high in ((2**21, 1e7), (1e7, 1e9), (1e9, 3e11), (1e11, 1e14)):
        assert not [theta for theta in rng.uniform(low, high, 4000) if rec(float(theta), 10) is not None]
    for theta in (191451544509.11484, 5941763023.030199, 79964959.96047747, 50584226.32810848):
        assert rec(theta, 10) is None and rec(-theta, 10) is None
    # at the finest grid the limit is lower
    assert not [theta for theta in rng.uniform(200, 1e5, 4000) if rec(float(theta), 24) is not None]
    # ordinary angles, and large multiples written as such, are read as before
    assert rec(1001 * PI, 10) == (1001, 0) and rec(-12345 * PI / 4, 10) == (-12345, 2)
    assert rec(100001 * PI / 1024, 10) == (100001, 10) and rec(2.0**19 * PI, 10) == (2**19, 0)
    assert rec(PI / 2**24, 24) == (1, 24) and rec(37 * PI / 2**24, 24) == (37, 24) and rec(5 * PI / 4, 24) == (5, 2)
    assert rec(4.4e-16, 24, scale=2 * PI) == (0, 0) and rec(PI / 4, 24, scale=2 * PI) == (1, 2)
    # whatever is read is read to within GRID_TO_TOLERANCE of the grid spacing
    for theta in rng.uniform(-2.0**21, 2.0**21, 4000):
        m = round(float(theta) / (PI / 1024))
        found = rec(m * PI / 1024, 10)
        if found is not None:
            assert Fraction(found[0], 2 ** found[1]) == Fraction(m, 1024)
            assert 8 * math.ulp(m * PI / 1024) * _cyclo.GRID_TO_TOLERANCE <= PI / 1024


def test_a_circuit_with_an_unrelated_large_angle_is_declined_not_misread():
    qc = QuantumCircuit(1)
    qc.h(0)
    qc.rz(191451544509.11484, 0)  # 1.8e-4 rad from pi*62403501406625/1024, "within 8 ulps" of it
    forced = qassert.assert_state(qc, qc, engine="exact")
    assert forced.verdict == "error" and forced.findings[0].code == "QA906"
    assert "cannot handle this input: angle 191451544509.11484" in forced.summary, forced.summary
    assert "too large to be read as pi*m/2^k" in forced.summary
    crossed = qassert.assert_state(qc, qc, engine="cross-check")
    assert crossed.verdict == "pass"
    assert "exact" not in {m["name"] for m in crossed.details["engine"]["cross_check"]["engines"]}
    assert qassert.equiv(qc, qc, engine="exact", method="operator").findings[0].code == "QA906"


def test_two_circuits_that_differ_by_more_than_atol_are_not_proven_equal_through_a_misread_angle():
    """54607323.756602705 is 3e-8 rad from pi*17799220234/1024 and within 8 ulps of it (an ulp is 7.5e-9).

    Read as that grid angle, circuit ``a`` became exactly circuit ``b``: "pass, proven" at the default
    ``atol`` of ``equiv`` (1e-8), while the circuits as given are 1.5e-8 apart (the float tripwire did
    not see it: the largest entry of the unitaries differs by 5e-9).
    """
    theta, m = 54607323.756602705, 17799220234
    assert abs(theta - m * PI / 1024) > 2.9e-8 and abs(theta - m * PI / 1024) <= 8 * math.ulp(theta)

    def build(angle):
        qc = QuantumCircuit(3)
        qc.h([0, 1, 2])
        qc.rz(angle, 0)
        return qc

    a, b = build(theta), build((m % 4096) * PI / 1024)
    dense = qassert.equiv(a, b, engine="statevector", method="operator")
    assert dense.verdict == "fail" and dense.metrics["operator_distance_lower_bound"] > 1.4e-8
    exact = qassert.equiv(a, b, engine="exact", method="operator")
    assert (exact.verdict, exact.findings[0].code) == ("error", "QA906"), str(exact)
    assert "too large to be read" in exact.summary
    state = qassert.assert_state(a, b, engine="exact", atol=1e-8)
    assert (state.verdict, state.findings[0].code) == ("error", "QA906"), str(state)
    for crossed in (qassert.equiv(a, b, engine="cross-check"), qassert.assert_state(a, b, engine="cross-check", atol=1e-8)):
        assert crossed.verdict == "fail", str(crossed)  # (was QA907: "engines disagree")


# --------------------------------------------------------------------------- decisions at the boundary


def _proven(result, verdict):
    assert (result.verdict, result.confidence) == (verdict, "proven"), str(result)
    assert result.details["exact"]["decision"] == "exact_arithmetic"


def test_state_decisions_at_distances_equal_to_atol():
    zero, plus, one = QuantumCircuit(1), QuantumCircuit(1), QuantumCircuit(1)
    plus.h(0)
    one.x(0)
    root_half = math.sqrt(0.5)  # the trace distance of |0> and |+> is sqrt(1/2): irrational
    for atol in (down(down(root_half)), down(root_half), root_half, up(root_half)):
        truth = "pass" if Fraction(atol) ** 2 >= Fraction(1, 2) else "fail"
        _proven(qassert.assert_state(zero, plus, atol=atol, engine="exact"), truth)
    assert Fraction(root_half) ** 2 > Fraction(1, 2) > Fraction(down(root_half)) ** 2
    # with the phase: ||0> - |+>||^2 = 2 - sqrt(2), so atol passes iff atol^2 <= 2 and (2 - atol^2)^2 <= 2
    strict = math.sqrt(2 - math.sqrt(2))
    seen = set()
    for atol in (down(down(strict)), down(strict), strict, up(strict), up(up(strict))):
        truth = "pass" if (2 - Fraction(atol) ** 2) ** 2 <= 2 else "fail"
        seen.add(truth)
        _proven(qassert.assert_state(zero, plus, atol=atol, up_to_global_phase=False, engine="exact"), truth)
    assert seen == {"pass", "fail"}
    # rational distances: equality is a pass, one ulp below is a fail
    _proven(qassert.assert_state(zero, one, atol=1.0, engine="exact"), "pass")
    _proven(qassert.assert_state(zero, one, atol=down(1.0), engine="exact"), "fail")
    for atol in (down(math.sqrt(2)), math.sqrt(2)):  # ||0> - |1>|| = sqrt(2)
        truth = "pass" if Fraction(atol) ** 2 >= 2 else "fail"
        _proven(qassert.assert_state(zero, one, atol=atol, up_to_global_phase=False, engine="exact"), truth)
    for target in ({"0": 0.75, "1": 0.25}, {"0": Fraction(3, 4), "1": Fraction(1, 4)}):  # total variation 1/4
        _proven(qassert.assert_state(plus, target, atol=0.25, engine="exact"), "pass")
        _proven(qassert.assert_state(plus, target, atol=down(0.25), engine="exact"), "fail")
    thirds = {"0": Fraction(1, 3), "1": Fraction(2, 3)}  # total variation 1/6, and float(1/6) < 1/6
    sixth = float(Fraction(1, 6))
    assert Fraction(sixth) < Fraction(1, 6) < Fraction(up(sixth))
    _proven(qassert.assert_state(plus, thirds, atol=sixth, engine="exact"), "fail")
    _proven(qassert.assert_state(plus, thirds, atol=up(sixth), engine="exact"), "pass")


def test_reduced_state_decisions_never_claim_more_than_the_fidelity_bounds():
    bell = QuantumCircuit(2)
    bell.h(0)
    bell.cx(0, 1)
    zero = QuantumCircuit(1)  # one qubit of a Bell pair against |0>: F = 1/2, D = 1/2
    for atol, verdict, confidence in (
        (0.49, "fail", "proven"), (down(0.5), "fail", "proven"),
        (0.5, "pass", "exact"), (0.6, "pass", "exact"), (down(math.sqrt(0.5)), "pass", "exact"),
        (math.sqrt(0.5), "pass", "proven"), (1.0, "pass", "proven"),
    ):
        result = qassert.assert_state(bell, zero, qubits=[0], atol=atol, engine="exact")
        assert (result.verdict, result.confidence) == (verdict, confidence), (atol, str(result))


def test_unitary_decisions_at_distances_equal_to_atol():
    identity, z, t = QuantumCircuit(1), QuantumCircuit(1), QuantumCircuit(1)
    z.z(0)
    t.t(0)

    def check(a, b, atol, **kwargs):
        return qassert.equiv(a, b, atol=atol, engine="exact", method="operator", **kwargs)

    # a pure global phase e^{i phi}: strict distance |e^{i phi} - 1|, which is 2 for pi and sqrt(2) for pi/2
    minus = QuantumCircuit(1, global_phase=PI)
    _proven(check(identity, minus, 2.0, up_to_global_phase=False), "pass")
    _proven(check(identity, minus, down(2.0), up_to_global_phase=False), "fail")
    quarter = QuantumCircuit(1, global_phase=PI / 2)
    for atol in (down(math.sqrt(2)), math.sqrt(2)):
        truth = "pass" if Fraction(atol) ** 2 >= 2 else "fail"
        _proven(check(identity, quarter, atol, up_to_global_phase=False), truth)
        _proven(check(identity, quarter, atol), "pass")
    # not proportional: a fail is proven by a witness state, a pass is never claimed
    for atol in (down(math.sqrt(2)), 1.0, 1e-9):  # distance of I and Z up to a phase: sqrt(2)
        _proven(check(identity, z, atol), "fail")
    for atol in (math.sqrt(2), 1.5):
        result = check(identity, z, atol)
        if result.verdict == "pass":
            assert result.confidence == "exact", str(result)
    distance = 2 * math.sin(PI / 16)  # I and T up to a phase
    _proven(check(identity, t, 0.39), "fail")
    assert distance > 0.39
    above = check(identity, t, 0.391)
    assert (above.verdict, above.confidence) == ("pass", "exact"), str(above)
    _proven(check(identity, t, 0.39, compare="measured"), "pass")  # T is diagonal


def test_an_orthogonal_state_with_atol_of_one_or_more_is_a_result_not_a_crash():
    """With atol >= 1 every state "matches up to a phase"; an orthogonal one has no phase to report."""
    zero, one = QuantumCircuit(1), QuantumCircuit(1)
    one.x(0)
    for engine in ("statevector", "exact"):
        result = qassert.assert_state(zero, one, atol=1.3, up_to_global_phase=False, engine=engine)
        assert result.verdict == "fail", str(result)  # ||0> - |1>|| = sqrt(2) > 1.3
        assert "QA104" not in [f.code for f in result.findings]
        assert qassert.assert_state(zero, one, atol=1.3, engine=engine).verdict == "pass"
        assert qassert.assert_state(zero, one, atol=1.5, up_to_global_phase=False, engine=engine).verdict == "pass"
    _proven(qassert.assert_state(zero, one, atol=1.3, up_to_global_phase=False, engine="exact"), "fail")


# --------------------------------------------------------------------------- differential runs


ATOLS = (1e-12, 1e-9, 1e-6, 1e-3, 0.05, 0.3, 0.7, 1.0, 1.5)


def _perturbed(qc, rng):
    out = qc.copy()
    kind, q = int(rng.integers(6)), int(rng.integers(qc.num_qubits))
    if kind == 0:
        out.t(q)
    elif kind == 1:
        out.rz(PI / 2 ** int(rng.integers(1, 9)), q)
    elif kind == 2:
        out.global_phase += PI / 2 ** int(rng.integers(0, 9))
    elif kind == 3:
        out.z(q)
    elif kind == 4:
        out.p(PI / 2 ** int(rng.integers(3, 10)), q)
    else:
        out.ry(PI / 2 ** int(rng.integers(4, 9)), q)
    return out


def _agree(exact, dense, context):
    assert exact.verdict in ("pass", "fail"), (context, str(exact))
    assert exact.verdict == dense.verdict, (context, str(exact), str(dense))
    assert exact.confidence in ("proven", "exact")
    assert (exact.confidence == "proven") == (exact.details["exact"]["decision"] == "exact_arithmetic")


def test_assert_state_never_contradicts_the_dense_engine():
    rng = np.random.default_rng(2024)
    proven = 0
    for it in range(160):
        n = int(rng.integers(1, 5))
        qc = random_circuit(rng, n, int(rng.integers(1, 20)), max_k=int(rng.integers(1, 7)))
        kwargs = {"atol": float(ATOLS[int(rng.integers(len(ATOLS)))]), "up_to_global_phase": bool(rng.integers(2))}
        mode = it % 6
        if mode == 0:
            target = qc if rng.integers(2) else _perturbed(qc, rng)
        elif mode == 1:
            target = Statevector(qc if rng.integers(2) else _perturbed(qc, rng)).data
        elif mode == 2:
            k = int(rng.integers(1, n + 1))
            kwargs["qubits"] = [int(x) for x in rng.permutation(n)[:k]]
            qc = clifford_t(rng, n, 12)
            probabilities = Statevector(qc).probabilities(kwargs["qubits"])
            target = {format(i, f"0{k}b"): float(v) for i, v in enumerate(probabilities) if v > 1e-14}
        elif mode == 3 and n >= 2:
            k = int(rng.integers(1, n))
            kwargs["qubits"] = [int(x) for x in rng.permutation(n)[:k]]
            part = random_circuit(rng, k, 5, max_k=3)
            rest = [q for q in range(n) if q not in kwargs["qubits"]]
            qc = QuantumCircuit(n)
            qc.compose(part, kwargs["qubits"], inplace=True)
            qc.compose(random_circuit(rng, len(rest), 5, max_k=3), rest, inplace=True)
            if rng.integers(2):
                qc.cx(kwargs["qubits"][0], rest[0])  # entangle: the reduced state is mixed
            target = part if rng.integers(2) else _perturbed(part, rng)
        elif mode == 4:
            target = ["zero", "plus", "ghz", "w", "one", "minus"][int(rng.integers(6))]
        else:
            base = clifford_t(rng, n, 15)
            qc = transpile(
                base, coupling_map=CouplingMap.from_line(n + 2), basis_gates=["h", "cx", "t", "tdg", "s", "sdg"],
                optimization_level=0, seed_transpiler=1, initial_layout=[int(x) for x in rng.permutation(n + 2)[:n]],
            )
            if rng.integers(3) == 0:
                qc.x(int(rng.integers(n + 2)))  # sometimes on an ancilla (QA108)
            target = base if rng.integers(2) else _perturbed(base, rng)
        exact = qassert.assert_state(qc, target, engine="exact", **kwargs)
        dense = qassert.assert_state(qc, target, engine="statevector", **kwargs)
        _agree(exact, dense, (it, mode, kwargs))
        proven += exact.confidence == "proven"
    assert proven > 90


def test_equiv_never_contradicts_the_dense_engine():
    rng = np.random.default_rng(4048)
    proven = 0
    for it in range(140):
        n = int(rng.integers(1, 4))
        a = random_circuit(rng, n, int(rng.integers(1, 15)), max_k=int(rng.integers(1, 6)))
        kwargs = {
            "atol": float((ATOLS + (2.5,))[int(rng.integers(len(ATOLS) + 1))]),
            "up_to_global_phase": bool(rng.integers(2)),
            "compare": ["auto", "unitary", "measured"][int(rng.integers(3))],
            "method": "operator",
        }
        mode = it % 6
        if mode == 0:
            b = a.copy()
        elif mode == 1:
            b = _perturbed(a, rng)
        elif mode == 2:
            b = a.copy()
            for q in range(n):
                if rng.integers(2):
                    getattr(b, ["z", "s", "t"][int(rng.integers(3))])(q)
        elif mode == 3:
            b = a.inverse().inverse()
            b.global_phase += PI / 2 ** int(rng.integers(0, 10))
        elif mode == 4:
            a.measure_all()
            b = a.remove_final_measurements(inplace=False)
            if rng.integers(2):
                b.z(0)
            b.measure_all()
        else:
            b = random_circuit(rng, n, 6, max_k=2)
        exact = qassert.equiv(a, b, engine="exact", **kwargs)
        dense = qassert.equiv(a, b, engine="statevector", **kwargs)
        _agree(exact, dense, (it, mode, kwargs))
        proven += exact.confidence == "proven"
    assert proven > 80
