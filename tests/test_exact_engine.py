"""The ``exact`` engine: exact arithmetic in Z[1/2][zeta_N], guarantee ``proven``.

Every test here runs with the bundled adapters enabled (``bundled_engines``
marker, see ``conftest.py``); the rest of the suite runs without them.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tomllib
import warnings
from fractions import Fraction

import numpy as np
import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Gate, Parameter
from qiskit.circuit.library import (
    CCXGate,
    CUGate,
    CXGate,
    HGate,
    MCPhaseGate,
    MCXGate,
    QFTGate,
    UnitaryGate,
    get_standard_gate_name_mapping,
)
from qiskit.quantum_info import Operator

import qassert
import qassert.engines as engines
from qassert.core import _cyclo, _exactcheck, _exactsim, _sim
from qassert.core._cyclo import Scalar
from qassert.engines import registry
from qassert.engines.base import EXACT_STATE, EXACT_UNITARY, Capability, Engine, ExactArray, validate
from qassert.engines.exact import MAX_STATE_QUBITS, ExactEngine

pytestmark = pytest.mark.bundled_engines

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ROOT = os.path.dirname(SRC)
PI = math.pi


# --------------------------------------------------------------------------- helpers


def element(rng, order, size=50):
    return np.array([int(v) for v in rng.integers(-size, size + 1, _cyclo.degree(order))], dtype=object)


def value(coefficients, order):
    return complex(_cyclo.to_complex(np.asarray(coefficients, dtype=object), order))


def sqrt2(order):
    """sqrt(2) = zeta^(N/8) - zeta^(3N/8) as a Scalar."""
    return Scalar.root(order, order // 8) - Scalar.root(order, 3 * order // 8)


def random_circuit(rng, n, depth, max_k=4, phase=True):
    """A random circuit over Clifford + T + rotations by multiples of pi/2^k, many gate kinds."""
    qc = QuantumCircuit(n, global_phase=float(rng.integers(-8, 8)) * PI / 8 if phase else 0.0)
    one = ["h", "x", "y", "z", "s", "sdg", "t", "tdg", "sx", "sxdg", "id"]

    def angle():
        return float(rng.integers(-64, 64)) * PI / 2 ** int(rng.integers(0, max_k + 1))

    for _ in range(depth):
        kind = int(rng.integers(0, 12))
        q = [int(x) for x in rng.permutation(n)]
        if kind <= 3:
            getattr(qc, one[int(rng.integers(len(one)))])(q[0])
        elif kind == 4:
            getattr(qc, ["rz", "rx", "ry", "p"][int(rng.integers(4))])(angle(), q[0])
        elif kind == 5:
            qc.u(angle(), angle(), angle(), q[0])
        elif n >= 2 and kind == 6:
            names = ["cx", "cz", "cy", "ch", "swap", "iswap", "cs", "csx", "dcx", "ecr"]
            getattr(qc, names[int(rng.integers(len(names)))])(q[0], q[1])
        elif n >= 2 and kind == 7:
            names = ["crz", "crx", "cry", "cp", "rzz", "rxx", "ryy", "rzx"]
            getattr(qc, names[int(rng.integers(len(names)))])(angle(), q[0], q[1])
        elif n >= 3 and kind == 8:
            getattr(qc, ["ccx", "ccz", "cswap"][int(rng.integers(3))])(q[0], q[1], q[2])
        elif n >= 2 and kind == 9:
            qc.append(CUGate(angle(), angle(), angle(), angle(), ctrl_state=int(rng.integers(2))), q[:2])
        elif n >= 4 and kind == 10:
            qc.append(MCXGate(3, ctrl_state=int(rng.integers(8))), q[:4])
        elif n >= 3 and kind == 11:
            qc.append(MCPhaseGate(angle(), 2), q[:3])
        else:
            qc.t(q[0])
    return qc


def clifford_t(rng, n, depth):
    qc = QuantumCircuit(n)
    for _ in range(depth):
        q = [int(x) for x in rng.permutation(n)]
        kind = int(rng.integers(5))
        if kind == 0:
            qc.h(q[0])
        elif kind == 1:
            qc.t(q[0])
        elif kind == 2 and n > 1:
            qc.cx(q[0], q[1])
        elif kind == 3:
            qc.s(q[0])
        else:
            qc.tdg(q[0])
    return qc


def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc


def ghz(n):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(1, n):
        qc.cx(0, i)
    return qc


def toffoli_decomposition(missing=None):
    """The standard 7-T decomposition of CCX (controls 0, 1; target 2). ``missing``: index of a T-type gate to drop."""
    qc = QuantumCircuit(3)
    steps = [
        ("h", 2), ("cx", 1, 2), ("tdg", 2), ("cx", 0, 2), ("t", 2), ("cx", 1, 2), ("tdg", 2), ("cx", 0, 2),
        ("t", 1), ("t", 2), ("h", 2), ("cx", 0, 1), ("t", 0), ("tdg", 1), ("cx", 0, 1),
    ]
    count = 0
    for step in steps:
        if step[0] in ("t", "tdg"):
            count += 1
            if missing == count:
                continue
        getattr(qc, step[0])(*step[1:])
    return qc


def qft(n, swaps=True):
    qc = QuantumCircuit(n)
    for j in reversed(range(n)):
        qc.h(j)
        for m in reversed(range(j)):
            qc.cp(PI / 2 ** (j - m), j, m)
    if swaps:
        for i in range(n // 2):
            qc.swap(i, n - 1 - i)
    return qc


def exact_info(result):
    return result.details["exact"]


def engine_info(result):
    return result.details["engine"]


@pytest.fixture
def engine():
    return ExactEngine()


# --------------------------------------------------------------------------- ring arithmetic


@pytest.mark.parametrize("order", [4, 8, 16, 64])
def test_ring_axioms(order):
    rng = np.random.default_rng(order)
    for _ in range(25):
        a, b, c = (element(rng, order) for _ in range(3))
        assert np.array_equal(_cyclo.mul(_cyclo.mul(a, b), c), _cyclo.mul(a, _cyclo.mul(b, c)))  # associative
        assert np.array_equal(_cyclo.mul(a, b), _cyclo.mul(b, a))  # commutative
        assert np.array_equal(_cyclo.mul(a, b + c), _cyclo.mul(a, b) + _cyclo.mul(a, c))  # distributive
        assert np.array_equal(_cyclo.conj(_cyclo.mul(a, b)), _cyclo.mul(_cyclo.conj(a), _cyclo.conj(b)))
        assert np.array_equal(_cyclo.conj(_cyclo.conj(a)), a)
        assert abs(value(_cyclo.mul(a, b), order) - value(a, order) * value(b, order)) < 1e-9
        assert abs(value(_cyclo.conj(a), order) - value(a, order).conjugate()) < 1e-10
        assert _cyclo.is_real(_cyclo.abs2(a))


@pytest.mark.parametrize("order", [4, 8, 32, 256])
def test_powers_of_zeta(order):
    d = _cyclo.degree(order)
    zeta = Scalar.root(order, 1)
    one = Scalar.rational(order, 1)
    power = one
    for j in range(2 * order + 1):
        assert power == Scalar.root(order, j)
        assert abs(complex(power) - np.exp(2j * np.pi * j / order)) < 1e-12
        if j % order == 0:
            assert power == one
        if j % order == order // 2:
            assert power == -one  # zeta^(N/2) = -1
        if j % order == order // 4:
            assert power * power == -one  # zeta^(N/4) = i
        power = power * zeta
    # every power is a unit: zeta^j * zeta^-j = 1, and the inverse is the conjugate
    for j in range(order):
        assert Scalar.root(order, j) * Scalar.root(order, -j) == one
        assert Scalar.root(order, j).conjugate() == Scalar.root(order, -j)
    # multiplying by zeta^j is the negacyclic shift
    rng = np.random.default_rng(1)
    a = element(rng, order)
    for j in (0, 1, d - 1, d, d + 1, order - 1, order, -1):
        assert np.array_equal(_cyclo.shift(a, j), _cyclo.mul(a, Scalar.root(order, j).c))


@pytest.mark.parametrize("order", [8, 16, 128])
def test_sqrt2_and_units(order):
    root = sqrt2(order)
    one = Scalar.rational(order, 1)
    assert root * root == 2
    assert root.is_real() and root.sign() == 1
    assert abs(complex(root) - math.sqrt(2)) < 1e-12
    # 1/sqrt(2) = sqrt(2)/2, and the matrix entry used for H is the same number
    half = root * Fraction(1, 2)
    assert half * half * 2 == one
    assert Scalar(order, _exactsim.RSQRT2.coefficients(order, 1), 2) == half
    # the fundamental unit 1 + sqrt(2) and its inverse sqrt(2) - 1
    unit, inverse = one + root, root - one
    assert unit * inverse == one
    power, inverse_power = one, one
    for _ in range(40):
        power, inverse_power = power * unit, inverse_power * inverse
        assert power * inverse_power == one
    # 1 + i is not a unit, but (1 + i)(1 - i) = 2 and (1 + i)^2 = 2i
    i = Scalar.root(order, order // 4)
    assert (one + i) * (one - i) == 2
    assert (one + i) * (one + i) == i * 2


def test_scalar_arithmetic_and_equality():
    rng = np.random.default_rng(5)
    order = 16
    for _ in range(30):
        a = Scalar(order, element(rng, order), int(rng.integers(1, 9)))
        b = Scalar(order, element(rng, order), int(rng.integers(1, 9)))
        za, zb = complex(a), complex(b)
        assert abs(complex(a + b) - (za + zb)) < 1e-9
        assert abs(complex(a - b) - (za - zb)) < 1e-9
        assert abs(complex(a * b) - za * zb) < 1e-8
        assert abs(complex(a.abs2()) - abs(za) ** 2) < 1e-8
        assert abs(complex(a.real_part()) - za.real) < 1e-9
        assert a - a == 0 and (a + b) - b == a
        assert a * Fraction(3, 7) + a * Fraction(4, 7) == a
    # a common factor between coefficients and denominator is cancelled: equality is by value
    assert Scalar(8, [2, 0, 4, 0], 6) == Scalar(8, [1, 0, 2, 0], 3)
    assert hash(Scalar(8, [2, 0, 4, 0], 6)) == hash(Scalar(8, [1, 0, 2, 0], 3))
    assert Scalar(8, [1, 0, 0, 0]) != Scalar(8, [0, 1, 0, 0])
    with pytest.raises(ValueError):
        Scalar(8, [1, 0, 0, 0]) + Scalar(16, [1] + [0] * 7)
    with pytest.raises(ValueError):
        Scalar(8, [1, 0, 0])
    with pytest.raises(ValueError):
        Scalar(12, [1] * 6)


def test_lift_is_a_ring_homomorphism():
    rng = np.random.default_rng(2)
    for order, new in ((4, 8), (8, 32), (16, 16), (8, 256)):
        a, b = element(rng, order), element(rng, order)
        la, lb = _cyclo.lift(a, order, new), _cyclo.lift(b, order, new)
        assert np.array_equal(_cyclo.lift(_cyclo.mul(a, b), order, new), _cyclo.mul(la, lb))
        assert np.array_equal(_cyclo.lift(a + b, order, new), la + lb)
        assert abs(value(la, new) - value(a, order)) < 1e-10
    with pytest.raises(ValueError):
        _cyclo.lift(np.zeros(8, dtype=object), 16, 8)


def test_sign_of_real_elements_is_exact():
    order = 8
    root = sqrt2(order)
    # convergents p/q of sqrt(2): p^2 - 2 q^2 = +-1, so p/q is above or below sqrt(2) by about 1/(2 q^2)
    p, q = 1, 1
    for step in range(120):
        expected = 1 if p * p > 2 * q * q else -1
        assert (Scalar.rational(order, Fraction(p, q)) - root).sign() == expected, step
        assert (root * q - p).sign() == -expected
        assert (Scalar.rational(order, Fraction(p, q)) > root) == (expected == 1)
        p, q = p + 2 * q, p + q
    assert q > 10**45  # the last differences were below 1e-90: far beyond any float
    # (1 - sqrt(2))^k alternates in sign and shrinks geometrically
    small = Scalar.rational(order, 1)
    for k in range(1, 200):
        small = small * (1 - root)
        assert small.sign() == (-1 if k % 2 else 1)
    assert Scalar.rational(order, 0).sign() == 0
    assert (root * root - 2).sign() == 0
    # a real element of a larger ring: 2 cos(2 pi / 32) - 2 cos(2 pi / 32 * 3)
    big = 32
    c1 = Scalar.root(big, 1) + Scalar.root(big, -1)
    c3 = Scalar.root(big, 3) + Scalar.root(big, -3)
    assert (c1 - c3).sign() == 1 and (c3 - c1).sign() == -1
    assert c1 <= c1 and c1 >= c1 and not c1 < c1
    assert abs(float(c1) - 2 * math.cos(2 * PI / 32)) < 1e-12
    with pytest.raises(ValueError):
        Scalar.root(8, 1).sign()  # not real


def _pi_digits(digits):
    """floor(pi * 10**digits) by Machin's formula in integers (independent of the constant in _cyclo)."""
    scale = 10 ** (digits + 10)

    def arctan_inverse(n):
        total, term, k = 0, scale // n, 0
        while term:
            total += term // (2 * k + 1) if k % 2 == 0 else -(term // (2 * k + 1))
            term //= n * n
            k += 1
        return total

    return (4 * (4 * arctan_inverse(5) - arctan_inverse(239))) // 10**10


def test_the_bounds_on_pi_are_correct():
    digits = _pi_digits(150)
    assert _cyclo.PI_LOW == Fraction(digits, 10**150)
    assert _cyclo.PI_HIGH - _cyclo.PI_LOW == Fraction(1, 10**150)
    assert _cyclo.PI_LOW < Fraction(_pi_digits(170), 10**170) < _cyclo.PI_HIGH  # strictly inside
    assert abs(float(_cyclo.PI_LOW) - math.pi) < 1e-15


def test_certified_cosines_against_a_series_evaluation():
    """The integer enclosures contain cos(2 pi j / N) evaluated by its Taylor series in rationals."""
    pi = Fraction(_pi_digits(170), 10**170)  # within 1e-170 of pi
    bits = 256
    for order in (8, 32):
        lo, hi = _cyclo.cos_bounds(order, bits)
        for j in range(order // 2):
            x = 2 * pi * j / order
            # alternating series, 60 terms: the truncation error is far below 2**-256 for |x| < pi
            term, total = Fraction(1), Fraction(0)
            for k in range(60):
                total += term
                term = -term * x * x / ((2 * k + 1) * (2 * k + 2))
            slack = Fraction(1, 10**150)
            assert Fraction(lo[j], 2**bits) <= total + slack and total - slack <= Fraction(hi[j], 2**bits), (order, j)
            assert Fraction(hi[j] - lo[j], 2**bits) < Fraction(1, 2**240)


@pytest.mark.parametrize("order", [4, 8, 64, 1024])
def test_certified_cosines(order):
    for bits in (64, 256):
        lo, hi = _cyclo.cos_bounds(order, bits)
        assert len(lo) == len(hi) == order // 2
        for j, (low, high) in enumerate(zip(lo, hi)):
            assert low <= high
            assert high - low < 2 ** (bits - 40)  # the enclosure is tight
            exact = math.cos(2 * PI * j / order)
            assert low / 2**bits - 1e-15 <= exact <= high / 2**bits + 1e-15
        assert lo[0] == hi[0] == 2**bits and lo[order // 4] == hi[order // 4] == 0


def test_float_conversion_handles_huge_integers():
    order = 8
    huge = np.array([[3 * 2**3000, 0, 2**3000, 0]], dtype=object)
    out = _cyclo.to_complex(huge, order, 3000)
    assert abs(out[0] - (3 + 1j)) < 1e-12
    tiny = _cyclo.to_complex(np.array([[1, 0, 0, 0]], dtype=object), order, 2000)
    assert tiny[0] == 0
    small = np.array([[5, -3, 2, 7]], dtype=np.int64)
    assert abs(_cyclo.to_complex(small, order, 2)[0] - value(small[0], order) / 4) < 1e-12


# --------------------------------------------------------------------------- angle recognition


def test_angle_recognition_accepts_machine_precision_multiples():
    rec = lambda theta, k=10: _cyclo.recognise_angle(theta, k)  # noqa: E731
    assert rec(PI / 4) == (1, 2)
    assert rec(-PI / 8) == (-1, 3)
    assert rec(7 * PI / 4) == (7, 2)
    assert rec(PI) == (1, 0) and rec(-PI) == (-1, 0)
    assert rec(2 * PI) == (2, 0)
    assert rec(9 * PI / 4) == (9, 2)  # larger than 2 pi
    assert rec(-37 * PI / 16) == (-37, 4)
    assert rec(1001 * PI) == (1001, 0)
    assert rec(PI / 2**10) == (1, 10)
    assert rec(3 * PI / 1024) == (3, 10)
    assert rec(0.0) == (0, 0) and rec(-0.0) == (0, 0) and rec(0) == (0, 0)
    assert rec(0.7853981633974483) == (1, 2)  # pi/4 typed out
    assert rec(np.float64(PI / 2)) == (1, 1)
    assert rec(np.float32(0.0)) == (0, 0)
    # a few units in the last place off (the result of ordinary float arithmetic) is still accepted
    assert rec(3 * PI / 4 - PI) == (-1, 2)
    assert rec(PI / 2 + PI / 4) == (3, 2)
    assert rec(math.nextafter(PI / 4, 1.0)) == (1, 2)
    assert rec(math.nextafter(PI / 4, 0.0)) == (1, 2)
    assert rec(PI / 4 + 4 * math.ulp(PI / 4)) == (1, 2)


def test_angle_recognition_declines_everything_else():
    rec = lambda theta, k=10: _cyclo.recognise_angle(theta, k)  # noqa: E731
    assert rec(PI / 4 + 1e-10) is None
    assert rec(PI / 4 - 1e-13) is None
    assert rec(PI / 4 + 20 * math.ulp(PI / 4)) is None
    assert rec(PI / 4 - 20 * math.ulp(PI / 4)) is None
    assert rec(0.3) is None and rec(1.0) is None and rec(PI / 3) is None and rec(PI / 5) is None
    assert rec(0.785398) is None  # pi/4 to six digits
    assert rec(1e-300) is None and rec(5e-324) is None and rec(1e-17) is None  # tiny is not zero
    assert rec(PI / 2**11) is None and rec(PI / 2**11, 11) == (1, 11)  # finer than the grid
    assert rec(PI / 4, 1) is None and rec(PI / 4, 2) == (1, 2)
    assert rec(float("nan")) is None and rec(float("inf")) is None and rec(-float("inf")) is None
    assert rec(1) is None and rec(3) is None and rec(True) is None
    assert rec("pi/4") is None and rec(None) is None and rec(1j) is None and rec(complex(PI, 0)) is None
    assert rec(Parameter("theta")) is None  # symbolic
    assert rec(1e30 * PI) is None  # so large that one float covers many grid points
    # the tolerance is in units of the float's own precision, so it does not loosen for large angles
    big = 1001 * PI
    assert rec(big + 20 * math.ulp(big)) is None


def test_global_phases_are_read_at_the_precision_of_two_pi():
    """Qiskit reduces global phases modulo 2 pi in floats: errors are a few ulps of 2 pi, not of the result."""
    rec = lambda theta: _cyclo.recognise_angle(theta, 10, scale=2 * PI)  # noqa: E731
    assert rec(4.4e-16) == (0, 0) and rec(-3e-15) == (0, 0)
    assert rec(0.7853981633974474) == (1, 2)  # pi/4 after a few additions modulo 2 pi
    assert _cyclo.recognise_angle(0.7853981633974474, 10) is None  # as a gate angle it is 8 ulps off
    assert rec(1e-14) is None and rec(PI / 4 + 1e-14) is None and rec(PI / 4 + 1e-10) is None
    assert rec(0.1) is None
    # the phase of a circuit composed with its inverse is such a number
    rng = np.random.default_rng(9)
    for _ in range(30):
        qc = random_circuit(rng, 2, 12)
        both = qc.compose(random_circuit(rng, 2, 4)).compose(qc.inverse()).compose(qc).compose(qc.inverse())
        other = both.copy()
        other.global_phase = 0.0
        strict = qassert.equiv(both, other, engine="exact", up_to_global_phase=False)
        assert strict.verdict in ("pass", "fail") and strict.confidence == "proven", str(strict)
        result = qassert.equiv(both.compose(both.inverse()), QuantumCircuit(2), engine="exact",
                               up_to_global_phase=False)
        assert result.verdict == "pass" and result.confidence == "proven", str(result)
    noisy = QuantumCircuit(1, global_phase=0.7853981633974474)
    noisy.t(0)
    clean = QuantumCircuit(1, global_phase=PI / 4)
    clean.t(0)
    result = qassert.equiv(noisy, clean, engine="exact", up_to_global_phase=False)
    assert result.verdict == "pass" and result.confidence == "proven"
    # and it is reported as an interpretation, even when it is read as 0
    qc = QuantumCircuit(1, global_phase=3e-16)
    qc.h(0)
    result = qassert.assert_state(qc, "plus", engine="exact", up_to_global_phase=False)
    assert result.confidence == "proven"
    (note,) = exact_info(result)["interpreted_angles"]
    assert note["gate"] == "global phase of the circuit" and note["interpreted_as"] == "0" and note["value"] == 3e-16
    # a gate angle of that size is not read as 0
    qc = QuantumCircuit(1)
    qc.rz(3e-16, 0)
    assert qassert.assert_state(qc, "zero", engine="exact").findings[0].code == "QA906"


def test_angle_text():
    assert _cyclo.angle_text(0, 0) == "0"
    assert _cyclo.angle_text(1, 0) == "pi" and _cyclo.angle_text(-1, 3) == "-pi/8"
    assert _cyclo.angle_text(7, 2) == "7*pi/4"


def test_bound_parameter_expressions_are_read_like_floats(engine):
    theta = Parameter("theta")
    qc = QuantumCircuit(1)
    qc.rz(theta, 0)
    qc.rx(2 * theta, 0)
    bound = qc.assign_parameters({theta: PI / 8})
    x = engine.exact_state(_sim.prepare(bound))
    assert [n["interpreted_as"] for n in x.interpretations] == ["pi/8", "pi/4"]
    assert np.allclose(x.to_dense(), _sim.simulate(_sim.prepare(bound)), atol=1e-13)


# --------------------------------------------------------------------------- gate matrices


def test_every_standard_gate_matches_qiskit(engine):
    rng = np.random.default_rng(11)
    checked = 0
    for name, gate in get_standard_gate_name_mapping().items():
        if name in ("delay", "reset", "measure"):
            continue
        for _ in range(8):
            params = [float(rng.integers(-40, 40)) * PI / 2 ** int(rng.integers(0, 5)) for _ in gate.params]
            instance = type(gate)(*params) if gate.params else gate
            width = max(instance.num_qubits, 1)
            qc = QuantumCircuit(width)
            qc.append(instance, [int(q) for q in rng.permutation(width)][: instance.num_qubits])
            x = engine.exact_unitary(_sim.prepare(qc))
            assert np.abs(x.to_dense() - Operator(qc).data).max() < 1e-12, (name, params)
            checked += 1
    assert checked > 350


def test_open_and_multiple_controls_match_qiskit(engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cases = []
        for controls in range(1, 6):
            for state in {0, 1, 2**controls - 1, 2 ** (controls - 1)}:
                cases.append(MCXGate(controls, ctrl_state=state))
                cases.append(MCPhaseGate(3 * PI / 8, controls).to_mutable())
        cases += [CXGate(ctrl_state=0), CCXGate(ctrl_state=1), CCXGate(ctrl_state=2),
                  CUGate(PI / 2, PI / 4, -PI / 8, PI / 16, ctrl_state=0)]
        for gate in cases:
            qc = QuantumCircuit(gate.num_qubits)
            qc.h(range(gate.num_qubits))
            qc.append(gate, list(reversed(range(gate.num_qubits))))
            prepared = _sim.prepare(qc)
            x = engine.exact_state(prepared)
            assert np.abs(x.to_dense() - _sim.simulate(prepared)).max() < 1e-12, gate.name


def test_generic_controlled_gates_are_expanded_or_declined(engine):
    """A gate made with .control() is read through its definition; whatever comes out agrees with dense."""
    for gate in (HGate().control(2), HGate().control(1, ctrl_state=0), CCXGate().control(1)):
        qc = QuantumCircuit(gate.num_qubits)
        qc.h(range(gate.num_qubits))
        qc.append(gate, range(gate.num_qubits))
        prepared = _sim.prepare(qc)
        if engine.estimate(prepared, EXACT_STATE) is None:
            assert engine.explain(prepared, EXACT_STATE)
            continue
        assert np.abs(engine.exact_state(prepared).to_dense() - _sim.simulate(prepared)).max() < 1e-12


def test_symbolic_matrix_entries():
    turn = Fraction(1, 16)  # theta = pi / 8
    c, s = _exactsim._cos_half(turn), _exactsim._sin_half(turn)
    order, exponent = 32, 1
    cc = Scalar(order, c.coefficients(order, exponent), 2)
    ss = Scalar(order, s.coefficients(order, exponent), 2)
    assert abs(float(cc) - math.cos(PI / 16)) < 1e-13 and abs(float(ss) - math.sin(PI / 16)) < 1e-13
    assert cc * cc + ss * ss == 1
    assert (_exactsim.IMAG * _exactsim.IMAG + _exactsim.ONE).is_zero()
    assert (_exactsim.Sym.exp(Fraction(3, 4)) + _exactsim.IMAG).is_zero()  # e^{3 pi i / 2} = -i
    with pytest.raises(_exactsim.Declined):
        _exactsim.Sym.exp(Fraction(1, 3)).order()


# --------------------------------------------------------------------------- simulation against dense


@pytest.mark.parametrize("seed", range(8))
def test_random_circuits_match_dense_simulation(engine, seed):
    """320 random circuits (40 per seed): the exact state, converted to floats, is the dense state."""
    rng = np.random.default_rng(1000 + seed)
    for _ in range(40):
        n = int(rng.integers(1, 7))
        qc = random_circuit(rng, n, int(rng.integers(1, 50)))
        prepared = _sim.prepare(qc)
        x = engine.exact_state(prepared)
        assert np.abs(x.to_dense() - _sim.simulate(prepared)).max() < 1e-12
        assert _exactcheck._unit_columns(x)  # the norm is exactly 1
        assert x.exponent == 0 or np.any(_cyclo.to_object(x.coefficients) % 2)  # canonical form
        if n <= 3:
            u = engine.exact_unitary(prepared)
            assert np.abs(u.to_dense() - _sim.unitary(prepared)).max() < 1e-12
            assert _exactcheck._unit_columns(u)


@pytest.mark.parametrize("seed", range(4))
def test_python_integer_path_equals_int64_path(engine, seed, monkeypatch):
    """Forcing the switch to Python integers early changes nothing: same coefficients, same exponent."""
    rng = np.random.default_rng(2000 + seed)
    circuits = [random_circuit(rng, int(rng.integers(1, 6)), int(rng.integers(5, 60))) for _ in range(25)]
    fast = [_exactsim.run(_exactsim.compile_circuit(_sim.prepare(qc), 10)) for qc in circuits]
    monkeypatch.setattr(_exactsim, "_INT64_SAFE", 16)
    slow = [_exactsim.run(_exactsim.compile_circuit(_sim.prepare(qc), 10)) for qc in circuits]
    assert any(s[0].dtype == object for s in slow)
    for (a, order_a, exp_a), (b, order_b, exp_b) in zip(fast, slow):
        assert (order_a, exp_a) == (order_b, exp_b)
        assert np.array_equal(_cyclo.to_object(a), _cyclo.to_object(b))
    for qc in circuits[:6]:
        if qc.num_qubits <= 3:
            program = _exactsim.compile_circuit(_sim.prepare(qc), 10)
            u, order, exponent = _exactsim.run(program, columns=True)
            assert np.abs(_cyclo.to_complex(u, order, exponent) - _sim.unitary(_sim.prepare(qc))).max() < 1e-12


def test_coefficients_outgrow_int64_without_error(engine):
    """A long non-Clifford sequence needs integers beyond 64 bits; the result stays exact."""
    qc = QuantumCircuit(2)
    for i in range(400):
        qc.h(i % 2)
        qc.t(i % 2)
        if i % 7 == 0:
            qc.cx(0, 1)
    prepared = _sim.prepare(qc)
    x = engine.exact_state(prepared)
    assert x.coefficients.dtype == object and x.exponent > 64
    assert max(int(v).bit_length() for v in x.coefficients.flat) > 64
    assert _exactcheck._unit_columns(x)
    assert np.abs(x.to_dense() - _sim.simulate(prepared)).max() < 1e-10
    # undoing the circuit returns exactly |00>: every large integer cancels
    both = qc.compose(qc.inverse())
    y = engine.exact_state(_sim.prepare(both))
    expected = np.zeros((4, 4), dtype=object)
    expected[0, 0] = 1
    assert y.exponent == 0 and np.array_equal(_cyclo.to_object(y.coefficients), expected)


def test_exact_initial_state(engine):
    rng = np.random.default_rng(3)
    first, second = random_circuit(rng, 3, 20), random_circuit(rng, 3, 20, max_k=5)
    whole = engine.exact_state(_sim.prepare(first.compose(second)))
    middle = engine.exact_state(_sim.prepare(first))
    final = engine.exact_state(_sim.prepare(second), initial=middle)
    order = max(whole.order, final.order)
    assert whole.exponent == final.exponent
    assert np.array_equal(
        _cyclo.to_object(_cyclo.lift(whole.coefficients, whole.order, order)),
        _cyclo.to_object(_cyclo.lift(final.coefficients, final.order, order)),
    )
    assert len(final.interpretations) == len(middle.interpretations) + len(
        engine.exact_state(_sim.prepare(second)).interpretations
    )
    with pytest.raises(engines.EngineUnsupported):
        engine.exact_state(_sim.prepare(second), initial=np.ones(8) / math.sqrt(8))


def test_exact_array_contract():
    x = ExactArray(np.zeros((2, 4), dtype=np.int64), 8, 0)
    assert x.shape == (2,)
    for bad in (3, 12, 2, True, 8.0):
        with pytest.raises(ValueError):
            ExactArray(np.zeros((2, 4)), bad, 0)
    for bad in (-1, 1.5, True):
        with pytest.raises(ValueError):
            ExactArray(np.zeros((2, 4)), 8, bad)


# --------------------------------------------------------------------------- known identities, proven


def proven(result, verdict="pass"):
    assert result.verdict == verdict, str(result)
    assert result.confidence == "proven", str(result)
    assert engine_info(result)["name"] == "exact" and engine_info(result)["guarantee"] == "proven"
    assert exact_info(result)["decision"] == "exact_arithmetic"
    return result


def circuit(n, *steps, phase=0.0):
    qc = QuantumCircuit(n, global_phase=phase)
    for step in steps:
        getattr(qc, step[0])(*step[1:])
    return qc


IDENTITIES = {
    "hh": (circuit(1, ("h", 0), ("h", 0)), circuit(1)),
    "t8": (circuit(1, *[("t", 0)] * 8), circuit(1)),
    "tt_is_s": (circuit(1, ("t", 0), ("t", 0)), circuit(1, ("s", 0))),
    "ssss": (circuit(1, *[("s", 0)] * 4), circuit(1)),
    "hzh_is_x": (circuit(1, ("h", 0), ("z", 0), ("h", 0)), circuit(1, ("x", 0))),
    "hxh_is_z": (circuit(1, ("h", 0), ("x", 0), ("h", 0)), circuit(1, ("z", 0))),
    "hth_is_rx": (circuit(1, ("h", 0), ("t", 0), ("h", 0)), circuit(1, ("rx", PI / 4, 0), phase=PI / 8)),
    "hsh_is_sx": (circuit(1, ("h", 0), ("s", 0), ("h", 0)), circuit(1, ("sx", 0))),
    "t_is_rz": (circuit(1, ("t", 0)), circuit(1, ("rz", PI / 4, 0), phase=PI / 8)),
    "t_is_p": (circuit(1, ("t", 0)), circuit(1, ("p", PI / 4, 0))),
    "hsh_sqrt": (circuit(1, ("sx", 0), ("sx", 0)), circuit(1, ("x", 0))),
    "y_is_ixz": (circuit(1, ("z", 0), ("x", 0), phase=PI / 2), circuit(1, ("y", 0))),
    "u_euler": (circuit(1, ("u", PI / 2, PI / 4, -PI / 8, 0)),
                circuit(1, ("rz", -PI / 8, 0), ("ry", PI / 2, 0), ("rz", PI / 4, 0), phase=PI / 16)),
    "cz_from_cx": (circuit(2, ("h", 1), ("cx", 0, 1), ("h", 1)), circuit(2, ("cz", 0, 1))),
    "swap_from_cx": (circuit(2, ("cx", 0, 1), ("cx", 1, 0), ("cx", 0, 1)), circuit(2, ("swap", 0, 1))),
    "cx_reversed": (circuit(2, ("h", 0), ("h", 1), ("cx", 0, 1), ("h", 0), ("h", 1)), circuit(2, ("cx", 1, 0))),
    "cs_is_cp": (circuit(2, ("cs", 0, 1)), circuit(2, ("cp", PI / 2, 0, 1))),
    "cp_decomposed": (circuit(2, ("cp", PI / 4, 0, 1)),
                      circuit(2, ("p", PI / 8, 0), ("cx", 0, 1), ("p", -PI / 8, 1), ("cx", 0, 1), ("p", PI / 8, 1))),
    "crz_decomposed": (circuit(2, ("crz", PI / 4, 0, 1)),
                       circuit(2, ("rz", PI / 8, 1), ("cx", 0, 1), ("rz", -PI / 8, 1), ("cx", 0, 1))),
    "rzz_decomposed": (circuit(2, ("rzz", 3 * PI / 8, 0, 1)),
                       circuit(2, ("cx", 0, 1), ("rz", 3 * PI / 8, 1), ("cx", 0, 1))),
    "ccx_7t": (circuit(3, ("ccx", 0, 1, 2)), toffoli_decomposition()),
    "ccz_from_ccx": (circuit(3, ("h", 2), ("ccx", 0, 1, 2), ("h", 2)), circuit(3, ("ccz", 0, 1, 2))),
    "cswap_from_ccx": (circuit(3, ("cx", 2, 1), ("ccx", 0, 1, 2), ("cx", 2, 1)), circuit(3, ("cswap", 0, 1, 2))),
}


@pytest.mark.parametrize("name", sorted(IDENTITIES))
def test_identities_are_proven(name):
    a, b = IDENTITIES[name]
    result = proven(qassert.equiv(a, b, engine="exact", up_to_global_phase=False))
    assert result.summary == "The circuits are equivalent."
    proven(qassert.equiv(b, a, engine="exact"))
    # and the dense engine says the same
    assert qassert.equiv(a, b, up_to_global_phase=False).verdict == "pass"


def test_ccx_library_definition_is_proven():
    a = circuit(3, ("ccx", 0, 1, 2))
    proven(qassert.equiv(a, CCXGate().definition, engine="exact", up_to_global_phase=False))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        b = QuantumCircuit(4)
        b.append(MCXGate(3), [0, 1, 2, 3])
        c = QuantumCircuit(4)
        c.h(3)
        c.append(MCPhaseGate(PI, 3), [0, 1, 2, 3])
        c.h(3)
    proven(qassert.equiv(b, c, engine="exact", up_to_global_phase=False))


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_qft_equivalences_are_proven(n):
    mine = qft(n)
    library = QuantumCircuit(n)
    library.append(QFTGate(n), range(n))
    result = proven(qassert.equiv(mine, library, engine="exact", up_to_global_phase=False))
    assert exact_info(result)["order"] == max(8, 2**n)
    # QFT followed by its inverse is the identity, exactly
    proven(qassert.equiv(mine.compose(mine.inverse()), QuantumCircuit(n), engine="exact", up_to_global_phase=False))
    # QFT^4 = 1
    four = mine.compose(mine).compose(mine).compose(mine)
    proven(qassert.equiv(four, QuantumCircuit(n), engine="exact", up_to_global_phase=False))
    # the QFT of |0...0> is the uniform superposition
    proven(qassert.assert_state(mine, "plus", engine="exact", up_to_global_phase=False))
    if n > 1:
        proven(qassert.equiv(mine, qft(n, swaps=False), engine="exact"), "fail")


def test_non_identities_are_proven_different():
    proven(qassert.equiv(circuit(1, *[("t", 0)] * 7), circuit(1), engine="exact"), "fail")
    for missing in range(1, 8):
        result = proven(
            qassert.equiv(circuit(3, ("ccx", 0, 1, 2)), toffoli_decomposition(missing), engine="exact"), "fail"
        )
        assert result.findings[0].code == "QA201"
    proven(qassert.equiv(circuit(2, ("cx", 0, 1)), circuit(2, ("cx", 1, 0)), engine="exact"), "fail")
    # relative phases only: every basis state maps to the same basis state, so only a superposition tells
    proven(qassert.equiv(circuit(2, ("cp", PI / 512, 0, 1)), circuit(2), engine="exact"), "fail")
    proven(qassert.equiv(circuit(2, ("cz", 0, 1)), circuit(2), engine="exact"), "fail")
    proven(qassert.equiv(circuit(1, ("rx", PI / 256, 0)), circuit(1), engine="exact"), "fail")


def test_global_phase_is_decided_exactly():
    a = circuit(1, ("t", 0), ("t", 0))
    b = circuit(1, ("rz", PI / 2, 0))  # S up to the phase e^{-i pi/4}
    result = proven(qassert.equiv(a, b, engine="exact"))
    assert "global phase" in result.summary
    result = proven(qassert.equiv(a, b, engine="exact", up_to_global_phase=False), "fail")
    assert result.findings[0].code == "QA204"
    proven(qassert.equiv(a, circuit(1, ("rz", PI / 2, 0), phase=PI / 4), engine="exact", up_to_global_phase=False))
    minus = circuit(1, ("z", 0), ("x", 0), ("z", 0), ("x", 0))  # -1
    proven(qassert.equiv(minus, circuit(1), engine="exact"))
    proven(qassert.equiv(minus, circuit(1), engine="exact", up_to_global_phase=False), "fail")
    # a phase within atol of 1 is a strict pass: |e^{i pi/512} - 1| = 0.00614 < 0.01
    tiny = circuit(1, phase=PI / 512)
    tiny.id(0)
    one = circuit(1, ("id", 0))
    proven(qassert.equiv(tiny, one, engine="exact", up_to_global_phase=False, atol=0.01))
    proven(qassert.equiv(tiny, one, engine="exact", up_to_global_phase=False, atol=0.006), "fail")


def test_measured_comparison():
    a = bell()
    b = bell()
    b.t(0)
    b.s(1)
    proven(qassert.equiv(a, b, engine="exact", compare="measured"))
    proven(qassert.equiv(a, b, engine="exact", compare="unitary"), "fail")
    a.measure_all()
    b.measure_all()
    result = proven(qassert.equiv(a, b, engine="exact"))
    assert result.details["compare"] == "measured"
    # not row-proportional: no exact decision for the best-fit diagonal; the float comparison stands
    c = bell()
    c.x(0)
    result = qassert.equiv(bell(), c, engine="exact", compare="measured")
    assert result.verdict == "fail" and result.confidence == "exact"
    assert exact_info(result)["decision"] == "floating_point"
    assert engine_info(result)["backed_by"].startswith("floating-point comparison")


# --------------------------------------------------------------------------- assert_state


def test_named_states_are_proven():
    proven(qassert.assert_state(bell(), "bell", engine="exact"))
    proven(qassert.assert_state(bell(), "phi+", engine="exact", up_to_global_phase=False))
    proven(qassert.assert_state(bell(), "psi+", engine="exact"), "fail")
    proven(qassert.assert_state(bell(), "phi-", engine="exact"), "fail")
    proven(qassert.assert_state(ghz(5), "ghz", engine="exact"))
    proven(qassert.assert_state(circuit(3, ("h", 0), ("h", 1), ("h", 2)), "plus", engine="exact"))
    proven(qassert.assert_state(circuit(2, ("x", 0), ("x", 1), ("h", 0), ("h", 1)), "minus", engine="exact"))
    proven(qassert.assert_state(circuit(2, ("x", 0), ("x", 1)), "one", engine="exact"))
    proven(qassert.assert_state(circuit(2, ("x", 0), ("x", 1)), "zero", engine="exact"), "fail")
    result = proven(qassert.assert_state(ghz(3), "w", engine="exact"), "fail")
    assert exact_info(result)["target"] == "named state 'w'"
    # the diagnoses of the dense path are all there
    result = proven(qassert.assert_state(circuit(2, ("h", 0), ("cx", 0, 1), ("x", 0)), "bell", engine="exact"), "fail")
    assert [f.code for f in result.findings][:1] == ["QA101"] and "fidelity" in result.metrics


def test_w_state_target_with_exact_normalisation():
    """|W_4> has amplitudes 1/2; the target is given as integers with norm^2 = 4 and compared exactly."""
    coefficients = np.zeros((16, 4), dtype=np.int64)
    for i in range(4):
        coefficients[1 << i, 0] = 1
    state = ExactArray(coefficients, 8, 1)  # amplitudes 1/2
    target = ExactArray(np.where(coefficients != 0, 1, 0).astype(object)[:, :2], 4, 0)  # amplitudes 1, norm 2
    tgt = _exactcheck.ExactTarget("state", state=target)
    assert _exactcheck.decide_state(state, 4, [0, 1, 2, 3], tgt, 1e-9, True) == "pass"
    assert _exactcheck.decide_state(state, 4, [0, 1, 2, 3], tgt, 1e-9, False) == "pass"
    # with a phase -1 on the state: equal up to phase, strictly at distance 2
    negated = ExactArray(-coefficients, 8, 1)
    assert _exactcheck.decide_state(negated, 4, [0, 1, 2, 3], tgt, 1e-9, True) == "pass"
    assert _exactcheck.decide_state(negated, 4, [0, 1, 2, 3], tgt, 1e-9, False) == "fail"
    assert _exactcheck.decide_state(negated, 4, [0, 1, 2, 3], tgt, 2.0, False) == "pass"
    assert _exactcheck.decide_state(negated, 4, [0, 1, 2, 3], tgt, math.nextafter(2.0, 0), False) == "fail"
    # W on three qubits has norm^2 = 3: sqrt(3) is not in the ring, the comparison still is exact
    three = np.zeros((8, 2), dtype=object)
    for i in range(3):
        three[1 << i, 0] = 1
    w3 = _exactcheck.ExactTarget("state", state=ExactArray(three, 4, 0))
    basis = np.zeros((8, 4), dtype=np.int64)
    basis[1, 0] = 1  # |001>: overlap 1/sqrt(3) with W, distance sqrt(2/3) up to phase
    x = ExactArray(basis, 8, 0)
    exact_distance = math.sqrt(2 / 3)
    assert _exactcheck.decide_state(x, 3, [0, 1, 2], w3, exact_distance * (1 + 1e-12), True) == "pass"
    assert _exactcheck.decide_state(x, 3, [0, 1, 2], w3, exact_distance * (1 - 1e-12), True) == "fail"
    strict = math.sqrt(2 - 2 / math.sqrt(3))
    assert _exactcheck.decide_state(x, 3, [0, 1, 2], w3, strict * (1 + 1e-12), False) == "pass"
    assert _exactcheck.decide_state(x, 3, [0, 1, 2], w3, strict * (1 - 1e-12), False) == "fail"


def test_target_circuits():
    a = circuit(2, ("h", 0), ("t", 0), ("cx", 0, 1))
    b = circuit(2, ("h", 0), ("cx", 0, 1), ("rz", PI / 4, 1))  # the same state up to a global phase
    result = proven(qassert.assert_state(a, b, engine="exact"))
    notes = exact_info(result)["interpreted_angles"]
    assert [(n["circuit"], n["gate"], n["interpreted_as"]) for n in notes] == [("target", "rz", "pi/4")]
    proven(qassert.assert_state(a, b, engine="exact", up_to_global_phase=False), "fail")
    proven(qassert.assert_state(a, bell(), engine="exact"), "fail")
    # a target circuit outside the gate set: the float comparison stands, with confidence exact
    c = circuit(2, ("h", 0), ("cx", 0, 1), ("rz", 0.3, 1))
    result = qassert.assert_state(a, c, engine="exact")
    assert result.verdict == "fail" and result.confidence == "exact"
    assert exact_info(result)["decision"] == "floating_point"
    assert "target circuit cannot be simulated exactly" in exact_info(result)["reason"]
    assert engine_info(result)["guarantee"] == "exact"


def test_probability_targets():
    result = proven(qassert.assert_state(bell(), {"00": 0.5, "11": 0.5}, engine="exact"))
    assert exact_info(result)["target"].startswith("probability dict")
    proven(qassert.assert_state(bell(), {"00": Fraction(1, 2), "11": Fraction(1, 2)}, engine="exact"))
    proven(qassert.assert_state(bell(), {"01": 0.5, "10": 0.5}, engine="exact"), "fail")
    proven(qassert.assert_state(bell(), {"00": 0.75, "11": 0.25}, engine="exact"), "fail")
    three = circuit(3, ("h", 0), ("h", 1), ("ccx", 0, 1, 2), ("t", 2))
    proven(qassert.assert_state(three, {"000": 0.25, "001": 0.25, "010": 0.25, "111": 0.25}, engine="exact"))
    # the total variation distance to {0: 3/4, 1: 1/4} is exactly 1/4
    plus = circuit(1, ("h", 0))
    target = {"0": 0.75, "1": 0.25}
    proven(qassert.assert_state(plus, target, engine="exact", atol=0.25))
    proven(qassert.assert_state(plus, target, engine="exact", atol=math.nextafter(0.25, 0)), "fail")
    proven(qassert.assert_state(plus, target, engine="exact", atol=math.nextafter(0.25, 1)))
    # probabilities that do not sum to exactly 1 are floats that get renormalised: not an exact target
    third = {"00": 1 / 3, "01": 1 / 3, "10": 1 / 3}
    assert sum(Fraction(v) for v in third.values()) != 1
    result = qassert.assert_state(bell(), third, engine="exact")
    assert result.verdict == "fail" and result.confidence == "exact"
    assert exact_info(result)["decision"] == "floating_point"
    assert "do not sum to exactly 1" in exact_info(result)["reason"]
    rounded = {"00": 0.4999, "11": 0.5002}
    result = qassert.assert_state(bell(), rounded, engine="exact", atol=1e-3)
    assert result.verdict == "pass" and result.confidence == "exact"
    assert engine_info(result)["guarantee"] == "exact"


def test_float_statevector_targets():
    """A float statevector is an exact target only when its entries have norm exactly 1 as binary rationals."""
    result = proven(qassert.assert_state(circuit(2, ("h", 0), ("h", 1)), [0.5, 0.5, 0.5, 0.5], engine="exact"))
    assert exact_info(result)["target"].startswith("statevector (exact binary rationals")
    proven(qassert.assert_state(circuit(2, ("x", 1)), [0, 0, 1, 0], engine="exact", up_to_global_phase=False))
    proven(qassert.assert_state(circuit(1, ("x", 0), ("s", 0)), [0, 1j], engine="exact", up_to_global_phase=False))
    proven(qassert.assert_state(circuit(1, ("x", 0), ("s", 0)), [0, 1], engine="exact", up_to_global_phase=False),
           "fail")
    proven(qassert.assert_state(circuit(2, ("h", 0), ("h", 1)), [0.5, 0.5, 0.5, -0.5], engine="exact"), "fail")
    # 1/sqrt(2) as a float: the entries are rounded, the norm is not exactly 1
    r = 1 / math.sqrt(2)
    for target in ([r, 0, 0, r], np.array([r, 0, 0, r]), [0.7071, 0, 0, 0.7071]):
        result = qassert.assert_state(bell(), target, engine="exact", atol=1e-3)
        assert result.verdict == "pass" and result.confidence == "exact", str(result)
        assert exact_info(result)["decision"] == "floating_point"
        assert "norm is not exactly 1" in exact_info(result)["reason"]
        assert engine_info(result)["guarantee"] == "exact"
        assert engine_info(result)["backed_by"] == "floating-point comparison of the exactly simulated state"
    result = qassert.assert_state(bell(), [r, 0, 0, -r], engine="exact")
    assert result.verdict == "fail" and result.confidence == "exact"


def test_subset_of_qubits():
    qc = circuit(3, ("h", 0), ("t", 0), ("x", 1), ("h", 2), ("cx", 2, 0))
    proven(qassert.assert_state(qc, "one", engine="exact", qubits=[1]))
    proven(qassert.assert_state(qc, "zero", engine="exact", qubits=[1]), "fail")
    proven(qassert.assert_state(qc, [0, 1], engine="exact", qubits=[1]))
    # qubit order of the compared state: qubits=[1, 0] puts qubit 1 at bit 0
    two = circuit(2, ("x", 1))
    proven(qassert.assert_state(two, [0, 1, 0, 0], engine="exact", qubits=[1, 0]))
    proven(qassert.assert_state(two, [0, 0, 1, 0], engine="exact", qubits=[1, 0]), "fail")
    # half of a Bell pair against |0>: fidelity 1/2, trace distance 1/2; the exact bounds are
    # 1 - F = 0.5 <= D <= sqrt(1 - F) = 0.707
    proven(qassert.assert_state(bell(), "zero", engine="exact", qubits=[0], atol=0.4), "fail")
    proven(qassert.assert_state(bell(), "zero", engine="exact", qubits=[0], atol=0.75))
    result = qassert.assert_state(bell(), "zero", engine="exact", qubits=[0], atol=0.6)
    assert result.verdict == "pass" and result.confidence == "exact"  # D = 0.5 <= 0.6, decided in floats
    assert "between the exact bounds" in exact_info(result)["reason"]
    # probabilities of a subset
    proven(qassert.assert_state(bell(), {"0": 0.5, "1": 0.5}, engine="exact", qubits=[1]))
    proven(qassert.assert_state(bell(), {"0": 1.0}, engine="exact", qubits=[1]), "fail")


def test_tolerance_boundary_is_decided_exactly():
    """|+> against |0>: the distance is exactly 1/sqrt(2), between two adjacent floats."""
    plus = circuit(1, ("h", 0))
    above = math.sqrt(0.5)  # 0.70710678118654757..., just above 1/sqrt(2)
    below = math.nextafter(above, 0)
    assert Fraction(below) ** 2 < Fraction(1, 2) < Fraction(above) ** 2
    proven(qassert.assert_state(plus, "zero", engine="exact", atol=above))
    proven(qassert.assert_state(plus, "zero", engine="exact", atol=below), "fail")
    proven(qassert.assert_state(plus, [1, 0], engine="exact", atol=above))
    proven(qassert.assert_state(plus, [1, 0], engine="exact", atol=below), "fail")
    # strict distance ||(|+> - |0>)|| = sqrt(2 - sqrt(2))
    strict = Fraction(math.sqrt(2 - math.sqrt(2)))
    low, high = float(strict) * (1 - 1e-15), float(strict) * (1 + 1e-15)
    proven(qassert.assert_state(plus, "zero", engine="exact", atol=high, up_to_global_phase=False))
    proven(qassert.assert_state(plus, "zero", engine="exact", atol=low, up_to_global_phase=False), "fail")
    # an enormous tolerance passes anything
    proven(qassert.assert_state(circuit(1, ("x", 0)), "zero", engine="exact", atol=1.0))
    proven(qassert.assert_state(circuit(1, ("x", 0)), "zero", engine="exact", atol=0.999), "fail")


def test_exact_decision_overrides_a_float_comparison_at_the_margin(monkeypatch):
    """Where the float distance is within rounding error of atol, exact arithmetic decides and says so."""
    plus = circuit(1, ("h", 0))
    atol = math.sqrt(0.5)  # the float distance of |+> from |0> is this number or its neighbour
    assert qassert.assert_state(plus, "zero", atol=atol).verdict == "pass"
    monkeypatch.setattr(_exactcheck, "decide_state", lambda *args, **kwargs: "fail")
    result = qassert.assert_state(plus, "zero", engine="exact", atol=atol)
    assert result.verdict == "fail" and result.confidence == "proven"
    assert result.summary.startswith("Decided in exact arithmetic: fail.")
    assert exact_info(result)["floating_point_verdict"] == "pass"
    assert result.findings[0].code == "QA101"
    below = math.nextafter(math.nextafter(atol, 0), 0)
    assert qassert.assert_state(plus, "zero", atol=below).verdict == "fail"
    monkeypatch.setattr(_exactcheck, "decide_state", lambda *args, **kwargs: "pass")
    result = qassert.assert_state(plus, "zero", engine="exact", atol=below)
    assert result.verdict == "pass" and result.confidence == "proven"
    assert exact_info(result)["floating_point_verdict"] == "fail"
    assert all(f.severity == "info" for f in result.findings)
    # equiv: a global phase e^{i pi/512} with atol at |e^{i pi/512} - 1|
    tiny = circuit(1, ("id", 0), phase=PI / 512)
    one = circuit(1, ("id", 0))
    edge = 2 * math.sin(PI / 1024)
    monkeypatch.setattr(_exactcheck, "decide_unitary", lambda *args, **kwargs: "fail")
    result = qassert.equiv(tiny, one, engine="exact", up_to_global_phase=False, atol=edge * (1 + 1e-12))
    assert result.verdict == "fail" and result.confidence == "proven" and result.findings[0].code == "QA201"
    assert exact_info(result)["floating_point_verdict"] == "pass"


def test_a_disagreement_away_from_the_margin_is_an_error_not_a_verdict(monkeypatch):
    """If the exact decision and the float comparison disagree for any other reason, one of them is
    wrong: the result must be an error, never a "proven" verdict."""
    monkeypatch.setattr(_exactcheck, "decide_state", lambda *args, **kwargs: "fail")
    result = qassert.assert_state(bell(), "bell", engine="exact")
    assert result.verdict == "error" and result.confidence == "none", str(result)
    assert result.findings[0].code == "QA907" and "disagree" in result.summary
    assert exact_info(result)["decision"] == "disagreement"
    monkeypatch.setattr(_exactcheck, "decide_state", lambda *args, **kwargs: "pass")
    result = qassert.assert_state(bell(), "psi+", engine="exact")
    assert result.verdict == "error" and result.confidence == "none"
    result = qassert.assert_state(bell(), "bell", engine="exact")  # agreement is untouched
    assert result.verdict == "pass" and result.confidence == "proven"
    monkeypatch.setattr(_exactcheck, "decide_unitary", lambda *args, **kwargs: "fail")
    result = qassert.equiv(bell(), bell(), engine="exact")
    assert result.verdict == "error" and result.findings[0].code == "QA907"
    monkeypatch.setattr(_exactcheck, "decide_unitary", lambda *args, **kwargs: "pass")
    result = qassert.equiv(bell(), circuit(2, ("cx", 0, 1)), engine="exact")
    assert result.verdict == "error" and result.confidence == "none"
    # in a cross-check the error stops the check as well
    result = qassert.equiv(bell(), circuit(2, ("cx", 0, 1)), engine="cross-check")
    assert result.verdict != "pass" and result.confidence == "none"


def test_margin_detection():
    assert _exactcheck.at_margin(0.5, [0.5]) and _exactcheck.at_margin(0.5, [None, 0.1, 0.5 + 1e-13])
    assert not _exactcheck.at_margin(0.5, [0.5 + 1e-6]) and not _exactcheck.at_margin(0.5, [])
    assert not _exactcheck.at_margin(1e-6, [0.0, 1.0, None, float("nan"), True])
    assert _exactcheck.at_margin(1e-6, [1e-6 + 5e-13])


def test_transpiled_circuit_with_layout_and_ancillas():
    qc = ghz(3)
    routed = transpile(
        qc, coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]], basis_gates=["cx", "h", "rz", "sx", "x"],
        initial_layout=[4, 0, 2], optimization_level=1, seed_transpiler=7,
    )
    assert routed.num_qubits == 5 and routed.layout is not None
    result = qassert.assert_state(routed, "ghz", engine="exact")
    assert result.verdict == "pass" and result.confidence == "proven", str(result)
    assert result.details["layout"]["applied"] is True
    assert qassert.assert_state(routed, "ghz").verdict == "pass"
    proven(qassert.assert_state(routed, "plus", engine="exact"), "fail")
    proven(qassert.equiv(qc, routed, engine="exact"))


def test_ancilla_leak_is_decided_exactly():
    """decide_state with a wire beyond the compared-from qubits: the leak is compared with atol exactly."""
    # 3 wires, n = 2 logical; the ancilla (qubit 2) is |1> with amplitude 1/2 in total
    coefficients = np.zeros((8, 4), dtype=np.int64)
    for index in (0, 1, 2, 4):
        coefficients[index, 0] = 1
    x = ExactArray(coefficients, 8, 1)  # all amplitudes 1/2: leak norm = 1/2
    target = _exactcheck.ExactTarget("probabilities", probabilities={0: Fraction(1, 4), 1: Fraction(1, 4),
                                                                      2: Fraction(1, 4), 3: Fraction(1, 4)})
    # the leak norm is exactly 1/2; the total variation distance of the rest is 1/8
    assert _exactcheck.decide_state(x, 2, [0, 1], target, 0.5, True) == "pass"
    assert _exactcheck.decide_state(x, 2, [0, 1], target, math.nextafter(0.5, 0), True) == "fail"  # leak > atol
    # a state target on a subset needs the compared state normalised: no exact decision with a leak
    zero = np.zeros((2, 2), dtype=object)
    zero[0, 0] = 1
    with pytest.raises(_exactcheck.Undecided):
        _exactcheck.decide_state(x, 2, [0], _exactcheck.ExactTarget("state", state=ExactArray(zero, 4, 0)), 0.9, True)


# --------------------------------------------------------------------------- declining


def refused(result, text):
    assert result.verdict == "error" and result.confidence == "none", str(result)
    assert result.findings[0].code == "QA906", str(result)
    assert text in result.summary, result.summary
    assert "exact" not in result.details
    return result


def test_angles_that_are_not_dyadic_multiples_of_pi_are_declined():
    for theta in (0.3, PI / 4 + 1e-10, PI / 3, 1e-9, PI / 2**11, 0.785398):
        qc = bell()
        qc.rz(theta, 1)
        result = refused(qassert.assert_state(qc, "bell", engine="exact"), "is not pi*m/2^k")
        assert repr(float(theta)) in result.summary and "rz at instruction 2" in result.summary
        refused(qassert.equiv(qc, bell(), engine="exact"), "is not pi*m/2^k")
        # other engines are unaffected, and nothing is called proven
        assert qassert.assert_state(qc, "bell").confidence == "exact"
    qc = bell()
    qc.global_phase = 0.1
    refused(qassert.assert_state(qc, "bell", engine="exact"), "global phase of the circuit")


def test_angles_at_machine_precision_are_accepted_and_listed():
    qc = QuantumCircuit(2)
    qc.rz(PI / 4, 0)
    qc.rx(-PI / 8, 1)
    qc.cp(7 * PI / 4, 0, 1)
    qc.p(9 * PI / 4, 0)  # more than 2 pi
    qc.ry(0.0, 1)  # exactly zero: nothing to interpret
    qc.u(PI / 2, 3 * PI / 4 - PI, PI / 2 + PI / 4, 0)
    qc.global_phase = -PI / 16
    result = qassert.assert_state(qc, qc.copy(), engine="exact")
    assert result.verdict == "pass" and result.confidence == "proven"
    notes = [n for n in exact_info(result)["interpreted_angles"] if n["circuit"] == "circuit"]
    seen = [(n["gate"], n["qubits"], n["parameter"], n["interpreted_as"]) for n in notes]
    assert seen == [
        ("rz", [0], 0, "pi/4"),
        ("rx", [1], 0, "-pi/8"),
        ("cp > p", [1], 0, "7*pi/4"),
        ("p", [0], 0, "9*pi/4"),
        ("u", [0], 0, "pi/2"),
        ("u", [0], 1, "-pi/4"),
        ("u", [0], 2, "3*pi/4"),
        ("global phase of the circuit", [], "global_phase", "31*pi/16"),  # Qiskit keeps it in [0, 2 pi)
    ]
    assert notes[0]["value_repr"] == repr(PI / 4) and notes[0]["m"] == 1 and notes[0]["k"] == 2
    assert notes[0]["instruction"] == 0 and notes[2]["instruction"] == 2
    assert "units in the last place" in exact_info(result)["angle_rule"]
    # the target circuit's angles are listed too
    assert len([n for n in exact_info(result)["interpreted_angles"] if n["circuit"] == "target"]) == len(notes)
    json.dumps(result.to_dict())


def test_angles_inside_definitions_are_listed():
    qc = QuantumCircuit(2)
    qc.rxx(PI / 4, 0, 1)
    result = qassert.equiv(qc, qc, engine="exact")
    notes = exact_info(result)["interpreted_angles"]
    assert notes and all(n["gate"].startswith("rxx > ") for n in notes)
    assert {n["circuit"] for n in notes} == {"a", "b"}


def test_gates_defined_by_a_float_matrix_are_declined():
    h = np.array([[1, 1], [1, -1]]) / math.sqrt(2)
    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(h), [0])
    refused(qassert.assert_state(qc, "plus", engine="exact"), "floating-point matrix")
    assert qassert.assert_state(qc, "plus").verdict == "pass"
    refused(qassert.equiv(qc, circuit(1, ("h", 0)), engine="exact"), "floating-point matrix")


class _MatrixGate(Gate):
    """A user-defined gate with a matrix of its own (here: X), under any name."""

    def __init__(self, name):
        super().__init__(name, 1, [])

    def __array__(self, dtype=None, copy=None):
        return np.array([[0, 1], [1, 0]], dtype=dtype or complex)


class _BareGate(Gate):
    def __init__(self, name):
        super().__init__(name, 1, [])


@pytest.mark.parametrize("name", ["h", "s", "t", "z", "id", "rz", "mine"])
def test_a_custom_gate_named_like_a_standard_gate_is_never_that_gate(name):
    """A user-defined gate called "h" whose definition is X is X to the exact engine."""
    definition = QuantumCircuit(1, name=name)
    definition.x(0)
    qc = QuantumCircuit(1)
    qc.append(definition.to_gate(), [0])
    assert qc.data[0].operation.name == name
    proven(qassert.assert_state(qc, "one", engine="exact"))
    proven(qassert.assert_state(qc, "zero", engine="exact"), "fail")
    proven(qassert.equiv(qc, circuit(1, ("x", 0)), engine="exact", up_to_global_phase=False))
    if name not in ("mine",):
        standard = QuantumCircuit(1)
        getattr(standard, name)(*([PI / 4] if name == "rz" else []), 0)
        proven(qassert.equiv(qc, standard, engine="exact"), "fail")
    # with a matrix of its own it is a float object: declined, whatever it is called
    qc = QuantumCircuit(1)
    qc.append(_MatrixGate(name), [0])
    refused(qassert.assert_state(qc, "one", engine="exact"), "floating-point matrix")
    # with nothing at all it cannot be simulated by anyone
    qc = QuantumCircuit(1)
    qc.append(_BareGate(name), [0])
    result = qassert.assert_state(qc, "one", engine="exact")
    assert result.verdict in ("error", "inconclusive") and result.confidence == "none"


def test_impersonation_inside_a_definition_and_with_a_phase():
    inner = QuantumCircuit(2, name="cx", global_phase=PI / 4)  # called cx, is a SWAP with a phase
    inner.swap(0, 1)
    outer = QuantumCircuit(2, name="wrapper")
    outer.append(inner.to_gate(), [0, 1])
    qc = QuantumCircuit(2)
    qc.x(0)
    qc.append(outer.to_gate(), [0, 1])
    assert _sim.impersonated_gate(_sim.prepare(qc)) == "cx"
    result = proven(qassert.assert_state(qc, [0, 0, 1j * 0 + 1, 0], engine="exact"))  # |10>: swapped, not CX
    assert exact_info(result)["interpreted_angles"][0]["gate"] == "wrapper > cx"
    proven(qassert.assert_state(qc, "one", engine="exact"), "fail")  # CX would give |11>
    swap = circuit(2, ("swap", 0, 1))
    proven(qassert.equiv(outer, swap, engine="exact"))
    proven(qassert.equiv(outer, swap, engine="exact", up_to_global_phase=False), "fail")  # the phase is kept
    swap.global_phase = PI / 4
    proven(qassert.equiv(outer, swap, engine="exact", up_to_global_phase=False))
    proven(qassert.equiv(outer, circuit(2, ("cx", 0, 1)), engine="exact"), "fail")


def test_a_renamed_standard_gate_is_declined():
    gate = HGate().to_mutable()
    gate.name = "mystery"
    qc = QuantumCircuit(1)
    qc.append(gate, [0])
    refused(qassert.assert_state(qc, "plus", engine="exact"), "floating-point matrix")


def test_inputs_outside_the_engine_are_refused():
    wide = ghz(MAX_STATE_QUBITS + 1)
    refused(qassert.assert_state(wide, "ghz", engine="exact"), f"above the engine's limit of {MAX_STATE_QUBITS}")
    refused(qassert.equiv(ghz(8), ghz(8), engine="exact"), "above the engine's limit of 7")
    dynamic = QuantumCircuit(1, 1)
    dynamic.h(0)
    dynamic.measure(0, 0)
    dynamic.x(0)
    refused(qassert.assert_state(dynamic, "zero", engine="exact"), "cannot handle this input")
    refused(qassert.trace(bell(), engine="exact"), "cannot handle this input")
    refused(qassert.equiv(bell(), bell(), engine="exact", method="qcec"), "cannot handle this input")
    # a ring too large for the width: p(pi/1024) needs zeta of order 2048 (1024 integers per amplitude)
    fine = QuantumCircuit(8)
    fine.h(range(8))
    fine.p(PI / 1024, 0)
    refused(qassert.assert_state(fine, "plus", engine="exact"), "ring of order 2048")
    small = QuantumCircuit(2)
    small.h(range(2))
    small.p(PI / 1024, 0)
    proven(qassert.assert_state(small, "plus", engine="exact", atol=0.01))
    proven(qassert.assert_state(small, "plus", engine="exact", atol=1e-6), "fail")


def test_max_k_setting(monkeypatch):
    qc = circuit(1, ("h", 0), ("p", PI / 16, 0))
    prepared = _sim.prepare(qc)
    assert ExactEngine(max_k=4).estimate(prepared, EXACT_STATE) is not None
    low = ExactEngine(max_k=3)
    assert low.estimate(prepared, EXACT_STATE) is None
    assert "k <= 3" in low.explain(prepared, EXACT_STATE)
    with pytest.raises(engines.EngineUnsupported):
        low.exact_state(prepared)
    monkeypatch.setenv("QASSERT_EXACT_MAX_K", "3")
    assert ExactEngine().max_k == 3
    refused(qassert.assert_state(qc, "plus", engine="exact"), "k <= 3")
    monkeypatch.setenv("QASSERT_EXACT_MAX_K", "nonsense")
    assert ExactEngine().max_k == 10
    with pytest.raises(ValueError):
        ExactEngine(max_k=99)


# --------------------------------------------------------------------------- selection


def test_engine_is_registered_and_listed():
    assert "exact" in engines.available()
    entry = next(e for e in engines.available(details=True) if e["name"] == "exact")
    assert entry["status"] == "ok" and entry["implementation"] == "qassert-exact"
    assert entry["source"] == "entry-point:qassert.engines.exact:ExactEngine"
    caps = {c["operation"]: c for c in entry["capabilities"]}
    assert set(caps) == {EXACT_STATE, EXACT_UNITARY}
    assert all(c["guarantee"] == "proven" and c["gate_set"] == "clifford+t+pi/2^k" for c in caps.values())
    assert caps[EXACT_STATE]["max_qubits"] == 14 and caps[EXACT_UNITARY]["max_qubits"] == 7
    assert all(c["auto_min_qubits"] > 10**9 for c in caps.values())  # never considered by auto
    assert entry["settings"]["max_k"] == 10 and entry["settings"]["auto"] is False
    assert validate(engines.get("exact")) == []
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as handle:
        declared = tomllib.load(handle)["project"]["entry-points"]["qassert.engines"]
    assert declared["exact"] == "qassert.engines.exact:ExactEngine"


def test_cli_lists_the_engine():
    env = dict(os.environ, PYTHONPATH=SRC)
    env.pop("QASSERT_DISABLE_ENGINES", None)
    out = subprocess.run(
        [sys.executable, "-m", "qassert.cli", "engines", "--format", "json"], capture_output=True, text=True, env=env,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    data = json.loads(out.stdout)
    assert "proven" in data["details"]["guarantees"]
    entry = next(e for e in data["details"]["engines"] if e["name"] == "exact")
    assert {c["guarantee"] for c in entry["capabilities"]} == {"proven"}
    text = subprocess.run(
        [sys.executable, "-m", "qassert.cli", "engines", "--format", "text"], capture_output=True, text=True, env=env, check=False
    ).stdout
    assert "exact" in text and "proven" in text


def test_auto_does_not_use_the_engine_by_default():
    for result in (
        qassert.assert_state(bell(), "bell"),
        qassert.equiv(bell(), bell()),
        qassert.assert_state(ghz(4), {"0000": 0.5, "1111": 0.5}),
    ):
        info = engine_info(result)
        assert result.confidence == "exact" and info["name"] == "statevector"
        assert [c["name"] for c in info["selection"]["candidates"]] == ["statevector"]
        assert "rejected" not in info["selection"] and "exact" not in result.details


def test_auto_results_are_the_same_with_and_without_the_engine(monkeypatch):
    """Installing the engine changes nothing for engine="auto" (default settings)."""

    wide = ghz(16)
    wide.t(3)
    wider = ghz(26)  # above every limit of the engine: the stabilizer engine runs it
    medium_a, medium_b = ghz(9), ghz(9)
    medium_b.t(2)
    large_a, large_b = ghz(11), ghz(11)  # above auto's operator limit: QCEC

    def run():
        return [
            qassert.assert_state(wide, "ghz").to_dict(),
            qassert.assert_state(wider, "ghz").to_dict(),
            qassert.equiv(medium_a, medium_b).to_dict(),
            qassert.equiv(large_a, large_b, method="operator").to_dict(),
            qassert.assert_state(bell(), "bell").to_dict(),
            qassert.assert_state(bell(), "psi+").to_dict(),
            qassert.equiv(toffoli_decomposition(), circuit(3, ("ccx", 0, 1, 2))).to_dict(),
            qassert.equiv(toffoli_decomposition(3), circuit(3, ("ccx", 0, 1, 2))).to_dict(),
            qassert.trace(bell()).to_dict(),
        ]

    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer,mps")  # (they take over above 24 qubits)
    registry.refresh()
    assert "exact" in engines.available()
    with_engine = run()
    monkeypatch.setenv("QASSERT_DISABLE_ENGINES", "aer,mps,exact")
    registry.refresh()
    assert "exact" not in engines.available()
    assert run() == with_engine
    assert '"name": "exact"' not in json.dumps(with_engine)  # neither a candidate nor listed as rejected


def test_auto_can_be_opted_in(monkeypatch):
    monkeypatch.setenv("QASSERT_EXACT_AUTO", "1")
    registry.refresh()
    result = qassert.assert_state(bell(), "bell")
    assert result.verdict == "pass" and result.confidence == "proven"
    info = engine_info(result)
    assert info["name"] == "exact" and info["selection"]["mode"] == "auto"
    result = qassert.equiv(toffoli_decomposition(), circuit(3, ("ccx", 0, 1, 2)))
    assert result.confidence == "proven" and engine_info(result)["name"] == "exact"
    # an input the engine declines goes to the dense engine as before, and is not called proven
    qc = bell()
    qc.rz(0.3, 0)
    result = qassert.assert_state(qc, "bell")
    info = engine_info(result)
    assert result.confidence == "exact" and info["name"] == "statevector"
    assert any(r["name"] == "exact" and "is not pi*m/2^k" in r["reason"] for r in info["selection"]["rejected"])
    # above the width auto uses it for, the dense engine runs
    result = qassert.assert_state(ghz(13), "ghz")
    assert engine_info(result)["name"] == "statevector" and result.confidence == "exact"
    result = qassert.equiv(ghz(7), ghz(7))
    assert engine_info(result)["name"] == "statevector"
    monkeypatch.delenv("QASSERT_EXACT_AUTO")
    registry.refresh()
    assert engine_info(qassert.assert_state(bell(), "bell"))["name"] == "statevector"


def test_cross_check_pairs_exact_with_a_float_engine():
    result = qassert.assert_state(bell(), "bell", engine="cross-check")
    assert result.verdict == "pass"
    block = engine_info(result)["cross_check"]
    assert block["status"] == "run" and block["agree"] is True
    members = {m["name"]: m for m in block["engines"]}
    assert set(members) == {"statevector", "exact"}
    assert members["exact"]["confidence"] == "proven" and members["exact"]["operation"] == EXACT_STATE
    assert members["statevector"]["confidence"] == "exact"
    assert "engines 'statevector' and 'exact' agree" in result.summary
    result = qassert.assert_state(bell(), "psi-", engine="cross-check")
    assert result.verdict == "fail" and engine_info(result)["cross_check"]["agree"] is True
    # equiv: exact (proven) with QCEC (formal)
    result = qassert.equiv(toffoli_decomposition(), circuit(3, ("ccx", 0, 1, 2)), engine="cross-check")
    assert result.verdict == "pass" and result.confidence == "proven"
    assert {m["name"] for m in engine_info(result)["cross_check"]["engines"]} == {"exact", "qcec"}
    # a circuit the exact engine declines is cross-checked as before
    qc = bell()
    qc.rz(0.3, 0)
    result = qassert.assert_state(qc, qc.copy(), engine="cross-check")
    assert result.verdict == "pass"
    assert "exact" not in {m["name"] for m in engine_info(result)["cross_check"]["engines"]}


# --------------------------------------------------------------------------- tripwires


class _WrongExact(Engine):
    """An "exact" engine that returns the wrong state / unitary (well-formed and normalised)."""

    name = "wrongexact"
    version = "0"
    implementation = "test-wrong"
    capabilities = {
        EXACT_STATE: Capability(EXACT_STATE, "proven"),
        EXACT_UNITARY: Capability(EXACT_UNITARY, "proven"),
    }
    mode = "wrong"

    def estimate(self, circuit, operation, *, num_qubits=None):
        return 1.0

    def exact_state(self, prepared, initial=None):
        dim = 2**prepared.num_qubits
        coefficients = np.zeros((dim, 4), dtype=np.int64)
        if self.mode == "wrong":
            coefficients[dim - 1, 0] = 1  # |1...1> whatever the circuit
            return ExactArray(coefficients, 8, 0)
        if self.mode == "unnormalised":
            coefficients[:, 0] = 1
            return ExactArray(coefficients, 8, 0)
        if self.mode == "floats":
            return ExactArray(np.zeros((dim, 4)), 8, 0)
        if self.mode == "shape":
            return ExactArray(np.zeros((dim, 2), dtype=np.int64), 8, 0)
        return np.zeros(dim)

    def exact_unitary(self, prepared):
        dim = 2**prepared.num_qubits
        coefficients = np.zeros((dim, dim, 4), dtype=np.int64)
        coefficients[np.arange(dim), np.arange(dim), 0] = 1  # the identity whatever the circuit
        return ExactArray(coefficients, 8, 0)


@pytest.mark.parametrize("mode", ["wrong", "unnormalised", "floats", "shape", "type"])
def test_a_faulty_exact_engine_cannot_decide_a_check(mode):
    fake = _WrongExact()
    fake.mode = mode
    engines.register(fake)
    try:
        result = qassert.assert_state(bell(), "one", engine="wrongexact")  # |11> would match "one"
        assert result.verdict == "error" and result.confidence == "none", str(result)
        assert result.findings[0].code == "QA906"
        if mode == "wrong":
            assert "disagrees with the dense floating-point simulation" in result.summary
            result = qassert.equiv(bell(), QuantumCircuit(2), engine="wrongexact")  # identity == identity
            assert result.verdict == "error" and result.findings[0].code == "QA906"
            assert "disagrees with the dense floating-point computation" in result.summary
    finally:
        engines.unregister("wrongexact")


def test_validation_of_the_new_operations():
    class Partial(_WrongExact):
        name = "partial"
        exact_unitary = Engine.exact_unitary

    problems = validate(Partial())
    assert any("exact_unitary" in p for p in problems)
    assert EXACT_STATE in engines.OPERATIONS and EXACT_UNITARY in engines.OPERATIONS
    assert Engine.explain(_WrongExact(), None, EXACT_STATE) is None


# --------------------------------------------------------------------------- differential fuzzing of the checks


def _mutate(rng, qc):
    """A copy of ``qc`` with one gate inserted (which may or may not change what it does)."""
    out = QuantumCircuit(qc.num_qubits, global_phase=qc.global_phase)
    position = int(rng.integers(0, len(qc.data) + 1))
    extra = ["t", "tdg", "s", "z", "x", "h", "id"][int(rng.integers(7))]
    for index, inst in enumerate(qc.data):
        if index == position:
            getattr(out, extra)(int(rng.integers(qc.num_qubits)))
        out.append(inst.operation, [qc.find_bit(q).index for q in inst.qubits])
    if position == len(qc.data):
        getattr(out, extra)(int(rng.integers(qc.num_qubits)))
    return out


@pytest.mark.parametrize("seed", range(6))
def test_differential_equiv_against_dense(seed):
    """Exact and dense engines must give the same verdict on equal, rewritten and mutated circuits."""
    rng = np.random.default_rng(3000 + seed)
    for _ in range(12):
        n = int(rng.integers(1, 4))
        a = random_circuit(rng, n, int(rng.integers(1, 25)))
        kind = int(rng.integers(3))
        if kind == 0:
            b = _mutate(rng, a)
        elif kind == 1:
            b = a.compose(random_circuit(rng, n, 6, phase=False)).compose(a.inverse()).compose(a)
            b = _mutate(rng, b) if rng.integers(2) else b
        else:
            extra = random_circuit(rng, n, 5)
            b = a.compose(extra).compose(extra.inverse())
        strict = bool(rng.integers(2))
        compare = "measured" if rng.integers(4) == 0 else "unitary"
        exact = qassert.equiv(a, b, engine="exact", up_to_global_phase=not strict, compare=compare)
        dense = qassert.equiv(a, b, engine="statevector", up_to_global_phase=not strict, compare=compare)
        assert exact.verdict == dense.verdict and exact.verdict in ("pass", "fail"), (str(exact), str(dense))
        assert exact.confidence in ("proven", "exact")
        assert "floating_point_verdict" not in exact_info(exact)
        if kind == 2:
            assert exact.verdict == "pass" and exact.confidence == "proven"
        if exact.confidence == "exact":
            assert compare == "measured" or exact_info(exact)["decision"] == "floating_point"


@pytest.mark.parametrize("seed", range(6))
def test_differential_assert_state_against_dense(seed):
    rng = np.random.default_rng(4000 + seed)
    for _ in range(12):
        n = int(rng.integers(1, 5))
        a = random_circuit(rng, n, int(rng.integers(1, 30)))
        kind = int(rng.integers(4))
        kwargs = {"up_to_global_phase": bool(rng.integers(2))}
        if kind == 0:
            target = _mutate(rng, a)
        elif kind == 1:
            target = a.copy()
        elif kind == 2:
            probabilities = np.abs(_sim.simulate(_sim.prepare(a))) ** 2
            keys = [format(i, f"0{n}b") for i in range(2**n)]
            # round to binary fractions and put the remainder on the largest entry: sums to exactly 1 or not
            rounded = [math.floor(p * 64) / 64 for p in probabilities]
            rounded[int(np.argmax(probabilities))] += 1 - sum(rounded)
            target = {k: v for k, v in zip(keys, rounded) if v > 0}
            kwargs["atol"] = float(rng.choice([1e-6, 0.02, 0.1, 0.5]))
        else:
            target = ["zero", "one", "plus", "minus", "ghz", "w"][int(rng.integers(6))]
            kwargs["atol"] = float(rng.choice([1e-6, 0.3, 0.9]))
        if n > 1 and rng.integers(3) == 0 and kind != 0 and kind != 1:
            if kind == 2:
                continue
            kwargs["qubits"] = [int(q) for q in rng.permutation(n)[: int(rng.integers(1, n))]]
        exact = qassert.assert_state(a, target, engine="exact", **kwargs)
        dense = qassert.assert_state(a, target, engine="statevector", **kwargs)
        assert exact.verdict == dense.verdict, (str(exact), str(dense), kwargs)
        if exact.verdict in ("pass", "fail"):
            assert exact.confidence in ("proven", "exact")
            assert "floating_point_verdict" not in exact_info(exact)
            if kind == 1:
                assert exact.verdict == "pass" and exact.confidence == "proven"
            if exact.confidence == "exact":
                assert exact_info(exact)["decision"] == "floating_point" and exact_info(exact)["reason"]


def _decimal_amplitudes(x):
    """Amplitudes of an order-8 ExactArray as (real, imaginary) Decimals, to the context's precision."""
    from decimal import Decimal

    assert x.order == 8
    r = Decimal(2).sqrt() / 2
    scale = Decimal(2) ** x.exponent
    out = []
    for c in _cyclo.to_object(x.coefficients).reshape(-1, 4):
        c0, c1, c2, c3 = (Decimal(int(v)) for v in c)
        out.append(((c0 + (c1 - c3) * r) / scale, (c2 + (c1 + c3) * r) / scale))
    return out


def test_decisions_agree_with_high_precision_distances():
    """Every criterion of decide_state against a 60-digit evaluation, at tolerances 1e-9 either side of it."""
    from decimal import Decimal, getcontext

    getcontext().prec = 60
    rng = np.random.default_rng(77)
    engine = ExactEngine()
    checked = {"phase": 0, "strict": 0, "tv": 0, "unitary": 0}

    def both_sides(distance, decide, kind):
        if distance < Decimal("1e-25"):
            assert decide(1e-12) == "pass"
            return
        for factor, expected in ((1 + 1e-9, "pass"), (1 - 1e-9, "fail")):
            atol = float(distance) * factor
            assert (Decimal(atol) >= distance) == (expected == "pass")
            assert decide(atol) == expected, (kind, distance, atol)
        checked[kind] += 1

    for _ in range(40):
        n = int(rng.integers(1, 4))
        qubits = list(range(n))
        a = engine.exact_state(_sim.prepare(clifford_t(rng, n, 25)))
        t = engine.exact_state(_sim.prepare(clifford_t(rng, n, 25)))
        tgt = _exactcheck.ExactTarget("state", state=t)
        av, tv = _decimal_amplitudes(a), _decimal_amplitudes(t)
        # <t|a>
        re = sum(tr * ar + ti * ai for (tr, ti), (ar, ai) in zip(tv, av))
        im = sum(tr * ai - ti * ar for (tr, ti), (ar, ai) in zip(tv, av))
        fidelity = re * re + im * im
        both_sides(max(Decimal(0), 1 - fidelity).sqrt(),
                   lambda atol: _exactcheck.decide_state(a, n, qubits, tgt, atol, True), "phase")
        both_sides(max(Decimal(0), 2 - 2 * re).sqrt(),
                   lambda atol: _exactcheck.decide_state(a, n, qubits, tgt, atol, False), "strict")
        # total variation against a dyadic distribution
        p = [ar * ar + ai * ai for ar, ai in av]
        q = [Fraction(int(rng.integers(0, 9)), 8) for _ in p]
        q[0] += 1 - sum(q)
        if q[0] < 0:
            continue
        dist = _exactcheck.ExactTarget("probabilities", probabilities=dict(enumerate(q)))
        total = sum(abs(pi - Decimal(qi.numerator) / Decimal(qi.denominator)) for pi, qi in zip(p, q)) / 2
        both_sides(total, lambda atol: _exactcheck.decide_state(a, n, qubits, dist, atol, True), "tv")
    # equiv, strict: b = e^{i phi} a, distance |e^{i phi} - 1| = 2 sin(phi / 2) with phi = pi m / 4
    r = Decimal(2).sqrt() / 2
    cosines = {0: Decimal(1), 1: r, 2: Decimal(0), 3: -r, 4: Decimal(-1), 5: -r, 6: Decimal(0), 7: r}
    for m in range(1, 8):
        qc = clifford_t(rng, 2, 15)
        shifted = qc.copy()
        shifted.global_phase = m * PI / 4
        xa, xb = (engine.exact_unitary(_sim.prepare(c)) for c in (qc, shifted))
        both_sides((2 - 2 * cosines[m]).sqrt(),
                   lambda atol: _exactcheck.decide_unitary(xa, xb, atol, False, False), "unitary")
        assert _exactcheck.decide_unitary(xa, xb, 1e-12, True, False) == "pass"
    assert checked["phase"] > 20 and checked["strict"] > 20 and checked["tv"] > 20 and checked["unitary"] == 7
