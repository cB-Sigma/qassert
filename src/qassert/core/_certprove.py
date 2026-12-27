"""Decision procedures behind the qucert 1.1 evidence types (``docs/certificates.md``, part II).

Everything here works on gate lists in the certificate vocabulary (the
``gates`` member of a certificate circuit) with integers and fractions only:

* :func:`trig`, :func:`simulate`: fixed-point simulation with a proven error
  bound (evidence ``interval``, section 18);
* :class:`Tableau`, :class:`StabilizerState`: Pauli propagation and
  post-selected ``Z`` measurements (evidence ``stabilizer-tableau``, section 20);
* :class:`PhasePolynomial`: the canonical form of a circuit of ``x``, ``cx``,
  ``swap`` and diagonal gates (evidence ``phase-polynomial``, section 21).

qassert uses these to *find* a proof and to make sure that the certificate it
writes is one a checker accepts. They are not the checker: a checker is a
separate program written from the specification.

A decision is three-valued: ``True`` (the claimed test is proven), ``False``
(it is proven false) or ``None`` (not decided at this precision).
"""

from __future__ import annotations

from fractions import Fraction
from math import comb, factorial
from typing import Any, Iterable, Sequence

from qassert import certificate as _cert

__all__ = [
    "GateSet", "PhasePolynomial", "StabilizerState", "Tableau", "angle_parts", "clifford_ops", "elementary_count",
    "epsilon", "equivalence_interval", "equivalence_phase_polynomial", "equivalence_stabilizer", "inverse",
    "is_rational_angle", "remembered_simulations", "simulate", "stabilizer_relation", "stabilizer_state_values",
    "state_interval", "state_stabilizer", "trig", "witness_interval",
]


class GateSet(Exception):
    """A gate is outside the gate set of the evidence type."""


# --------------------------------------------------------------------------- angles


def is_rational_angle(angle: Any) -> bool:
    return isinstance(angle, dict)


def angle_parts(angle: Any) -> tuple[Fraction, Fraction]:
    """An angle of the format as ``(r, d)``: the real number ``r + pi * d``."""
    if isinstance(angle, dict):
        num, den = angle["rad"]
        return Fraction(_cert.integer_value(num), _cert.integer_value(den)), Fraction(0)
    return Fraction(0), Fraction(_cert.integer_value(angle[0]), 2 ** int(angle[1]))


def _negated(angle: Any) -> Any:
    if isinstance(angle, dict):
        num, den = angle["rad"]
        return {"rad": [_cert._integer(-_cert.integer_value(num)), den]}
    return [_cert._integer(-_cert.integer_value(angle[0])), angle[1]]


def inverse(gate: dict[str, Any]) -> list[dict[str, Any]]:
    """The gates (in the order they are applied) whose product is the inverse of ``gate`` (section 20.4)."""
    name = gate["g"]
    swap = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx"}
    controls = {"c": gate["c"]} if gate.get("c") else {}
    if name in ("x", "y", "z", "h", "swap"):
        return [dict(gate)]
    if name in swap:
        return [{"g": swap[name], "q": gate["q"], **controls}]
    if name == "iswap":
        a, b = gate["q"]
        return [{"g": "iswap", "q": [a, b], **controls}, {"g": "z", "q": [a], **controls},
                {"g": "z", "q": [b], **controls}]
    angles = gate["a"]
    if name == "r":
        new = [_negated(angles[0]), angles[1]]
    elif name == "u":
        new = [_negated(angles[0]), _negated(angles[2]), _negated(angles[1])]
    else:
        new = [_negated(angle) for angle in angles]
    return [{"g": name, "q": gate["q"], **controls, "a": new}]


# --------------------------------------------------------------------------- cos and sin (section 18.2)

_TRIG: dict[tuple[Fraction, Fraction, int], tuple[int, int]] = {}


def trig(r: Fraction, d: Fraction, p: int) -> tuple[int, int]:
    """Integers ``(C, S)`` with ``|C - 2^p cos(a)| <= 1`` and ``|S - 2^p sin(a)| <= 1`` for ``a = r + pi*d``."""
    key = (r, d, p)
    found = _TRIG.get(key)
    if found is not None:
        return found
    low, high = _cert._pi_bounds()
    half = Fraction(1, 2)
    j = (2 * d + half).__floor__() if r == 0 else (2 * r / low + 2 * d + half).__floor__()
    f = d - Fraction(j, 2)
    rho = r + f * (low if f >= 0 else high)
    q = p + 32
    big = (rho * 2**q).__floor__()
    terms = 1
    while factorial(2 * terms) < 2 ** (q + 2):
        terms += 1
    square = big * big
    # cos: sum_i (-1)^i R^(2i) / (2^(2iq) (2i)!), over the denominator 2^(2(T-1)q) (2T-2)!
    top, power = 0, 1
    last = factorial(2 * terms - 2)
    for i in range(terms):
        top += (-1) ** i * power * 2 ** (2 * (terms - 1 - i) * q) * (last // factorial(2 * i))
        power *= square
    bottom = 2 ** (2 * (terms - 1) * q) * last
    c0 = (2 * top * 2**p + bottom) // (2 * bottom)
    top, power = 0, big
    last = factorial(2 * terms - 1)
    for i in range(terms):
        top += (-1) ** i * power * 2 ** (2 * (terms - 1 - i) * q) * (last // factorial(2 * i + 1))
        power *= square
    bottom = 2 ** ((2 * terms - 1) * q) * last
    s0 = (2 * top * 2**p + bottom) // (2 * bottom)
    result = [(c0, s0), (-s0, c0), (-c0, -s0), (s0, -c0)][j % 4]
    if len(_TRIG) < 100000:
        _TRIG[key] = result
    return result


# --------------------------------------------------------------------------- fixed-point simulation (section 18.3)

Matrix = list[list[tuple[int, int]]]


def _isqrt_half(p: int) -> int:
    from math import isqrt

    return isqrt(2 ** (2 * p - 1))


def _elementary(gate: dict[str, Any], p: int) -> list[tuple[list[int], Matrix]]:
    """The elementary gates of ``gate`` in the order they are applied: ``(targets, matrix at scale 2^p)``."""
    name, q = gate["g"], list(gate["q"])
    one, zero = (2**p, 0), (0, 0)
    if name in ("u", "r"):
        angles = gate["a"]
        if name == "u":
            parts = [("p", angles[2]), ("ry", angles[0]), ("p", angles[1])]
        else:
            parts = [("rz", _negated(angles[1])), ("rx", angles[0]), ("rz", angles[1])]
        out = []
        for part, angle in parts:
            out += _elementary({"g": part, "q": q, "a": [angle]}, p)
        return out
    if name in _cert.ANGLE_KINDS:
        r, d = angle_parts(gate["a"][0])
        if name not in ("p", "gphase"):
            r, d = r / 2, d / 2
        c, s = trig(r, d, p)
        if name == "gphase":
            return [(q, [[(c, s)]])]
        if name == "p":
            return [(q, [[one, zero], [zero, (c, s)]])]
        if name == "rz":
            return [(q, [[(c, -s), zero], [zero, (c, s)]])]
        if name == "rx":
            return [(q, [[(c, 0), (0, -s)], [(0, -s), (c, 0)]])]
        if name == "ry":
            return [(q, [[(c, 0), (-s, 0)], [(s, 0), (c, 0)]])]
        if name == "rzz":
            m: Matrix = [[zero] * 4 for _ in range(4)]
            for i, entry in enumerate([(c, -s), (c, s), (c, s), (c, -s)]):
                m[i][i] = entry
            return [(q, m)]
    w, h, half = 2**p, _isqrt_half(p), 2 ** (p - 1)
    plain: dict[str, Matrix] = {
        "x": [[zero, one], [one, zero]],
        "y": [[zero, (0, -w)], [(0, w), zero]],
        "z": [[one, zero], [zero, (-w, 0)]],
        "h": [[(h, 0), (h, 0)], [(h, 0), (-h, 0)]],
        "s": [[one, zero], [zero, (0, w)]],
        "sdg": [[one, zero], [zero, (0, -w)]],
        "t": [[one, zero], [zero, (h, h)]],
        "tdg": [[one, zero], [zero, (h, -h)]],
        "sx": [[(half, half), (half, -half)], [(half, -half), (half, half)]],
        "sxdg": [[(half, -half), (half, half)], [(half, half), (half, -half)]],
        "swap": [[one, zero, zero, zero], [zero, zero, one, zero], [zero, one, zero, zero], [zero, zero, zero, one]],
        "iswap": [[one, zero, zero, zero], [zero, zero, (0, w), zero], [zero, (0, w), zero, zero],
                  [zero, zero, zero, one]],
    }
    if name not in plain:
        raise GateSet(f"gate {name!r} is not in the vocabulary")
    return [(q, plain[name])]


def elementary_count(gates: Iterable[dict[str, Any]]) -> int:
    return sum(3 if gate["g"] in ("u", "r") else 1 for gate in gates)


def epsilon(gates: Sequence[dict[str, Any]], n: int, p: int) -> Fraction:
    """The bound of section 18.3 on the distance between the fixed-point state and the true one."""
    return Fraction(elementary_count(gates) * (2 ** ((n + 2) // 2) + 12), 2**p)


#: While a proof is being searched for (``with remembered_simulations():``), the simulations done so far:
#: the pass and the fail test, and the two scopes, of one claim use the same fixed-point states. The key holds
#: the gate list itself (kept alive by the entry), so identity is safe.
_SIMULATIONS: list[dict[tuple[int, int, int, tuple[Any, ...]], tuple[Any, tuple[list[int], list[int]]]]] = []
_SIMULATIONS_MAX_ENTRIES = 2**22


class remembered_simulations:
    """Context manager: inside it, :func:`simulate` returns a remembered result for the same gate list
    (the same object), width, precision and start vector. Results must not be modified by the caller."""

    def __enter__(self) -> "remembered_simulations":
        _SIMULATIONS.append({})
        return self

    def __exit__(self, *exc: Any) -> None:
        _SIMULATIONS.pop()


def simulate(gates: Sequence[dict[str, Any]], n: int, p: int, start: dict[int, tuple[int, int]]) -> tuple[list[int], list[int]]:
    """The fixed-point state (real parts, imaginary parts, both at scale ``2^p``) after ``gates``."""
    if not _SIMULATIONS:
        return _simulate(gates, n, p, start)
    memory = _SIMULATIONS[-1]
    key = (id(gates), n, p, tuple(sorted((index, tuple(value)) for index, value in start.items())))
    found = memory.get(key)
    if found is not None and found[0] is gates:
        return found[1]
    result = _simulate(gates, n, p, start)
    if sum(len(entry[1][0]) for entry in memory.values()) + 2**n <= _SIMULATIONS_MAX_ENTRIES:
        memory[key] = (gates, result)
    return result


def _simulate(gates: Sequence[dict[str, Any]], n: int, p: int, start: dict[int, tuple[int, int]]) -> tuple[list[int], list[int]]:
    size = 2**n
    re, im = [0] * size, [0] * size
    for index, (a, b) in start.items():
        re[index], im[index] = a, b
    for gate in gates:
        cmask = cvalue = 0
        for qubit, value in gate.get("c", ()):
            cmask |= 1 << qubit
            cvalue |= value << qubit
        for targets, matrix in _elementary(gate, p):
            dim = len(matrix)
            offsets = [sum(1 << targets[j] for j in range(len(targets)) if (i >> j) & 1) for i in range(dim)]
            tmask = offsets[-1]
            rows = [[(col, a, b) for col, (a, b) in enumerate(row) if a or b] for row in matrix]
            if dim == 2 and not cmask:  # the common case, written out
                (a00, b00), (a01, b01) = matrix[0]
                (a10, b10), (a11, b11) = matrix[1]
                bit = tmask
                for base in range(size):
                    if base & bit:
                        continue
                    other = base | bit
                    xr, xi, yr, yi = re[base], im[base], re[other], im[other]
                    re[base] = (a00 * xr - b00 * xi + a01 * yr - b01 * yi) >> p
                    im[base] = (a00 * xi + b00 * xr + a01 * yi + b01 * yr) >> p
                    re[other] = (a10 * xr - b10 * xi + a11 * yr - b11 * yi) >> p
                    im[other] = (a10 * xi + b10 * xr + a11 * yi + b11 * yr) >> p
                continue
            for base in range(size):
                if base & tmask or (base & cmask) != cvalue:
                    continue
                old = [(re[base | off], im[base | off]) for off in offsets]
                for i, row in enumerate(rows):
                    sr = si = 0
                    for col, a, b in row:
                        xr, xi = old[col]
                        sr += a * xr - b * xi
                        si += a * xi + b * xr
                    re[base | offsets[i]] = sr >> p
                    im[base | offsets[i]] = si >> p
    return re, im


def _sqrt_le(left: Fraction, radicand: Fraction, right: Fraction) -> bool:
    """``left * sqrt(radicand) <= right`` for ``radicand >= 0`` (section 7)."""
    if left <= 0:
        return right >= 0 or left * left * radicand >= right * right
    return right > 0 and left * left * radicand <= right * right


def state_interval(
    gates: Sequence[dict[str, Any]], wires: int, logical: int, qubits: Sequence[int], target: tuple[str, Any],
    strict: bool, verdict: str, tau: Fraction, p: int,
) -> bool | None:
    """Section 18.4. ``target``: ``("circuit", gates)`` on ``len(qubits)`` wires or ``("probabilities", {y: q})``."""
    k = len(qubits)
    scale = Fraction(4**p)
    re, im = simulate(gates, wires, p, {0: (2**p, 0)})
    e = 2 * epsilon(gates, wires, p)
    low = 2**logical
    w_int = sum(re[x] * re[x] + im[x] * im[x] for x in range(low))
    leak2 = Fraction(sum(re[x] * re[x] + im[x] * im[x] for x in range(low, 2**wires))) / scale
    w = Fraction(w_int) / scale
    rest = [q for q in range(logical) if q not in qubits]

    def spell(y: int, r: int) -> int:
        x = 0
        for j, q in enumerate(qubits):
            x |= ((y >> j) & 1) << q
        for j, q in enumerate(rest):
            x |= ((r >> j) & 1) << q
        return x

    kind, data = target
    if kind == "probabilities":
        total = Fraction(0)
        for y in range(2**k):
            mass = sum(re[x] ** 2 + im[x] ** 2 for x in (spell(y, r) for r in range(2 ** len(rest))))
            total += abs(Fraction(mass) / scale - data.get(y, Fraction(0)))

        def case_pass(theta: Fraction) -> bool:
            return total <= 2 * theta

        def case_fail(theta: Fraction) -> bool:
            return total > 2 * theta
    else:
        tre, tim = simulate(data, k, p, {0: (2**p, 0)})
        e += 4 * epsilon(data, k, p)
        t_norm = Fraction(sum(a * a + b * b for a, b in zip(tre, tim))) / scale
        fs = Fraction(0)
        real = Fraction(0)
        for r in range(2 ** len(rest)):
            sr = si = 0
            for y in range(2**k):
                x = spell(y, r)
                sr += tre[y] * re[x] + tim[y] * im[x]  # conj(t) * a
                si += tre[y] * im[x] - tim[y] * re[x]
            fs += Fraction(sr * sr + si * si) / (scale * scale)
            real += Fraction(sr) / scale
        if k < logical:

            def case_pass(theta: Fraction) -> bool:
                return (w - theta * theta) * t_norm <= fs

            def case_fail(theta: Fraction) -> bool:  # theta = tau + e
                return fs < (1 - theta - e) * t_norm
        elif strict:

            def case_pass(theta: Fraction) -> bool:
                return _sqrt_le(w + 1 - theta * theta, t_norm, 2 * real)

            def case_fail(theta: Fraction) -> bool:
                return not _sqrt_le(w + 1 - theta * theta, t_norm, 2 * real)
        else:

            def case_pass(theta: Fraction) -> bool:
                return (w - theta * theta) * t_norm <= fs

            def case_fail(theta: Fraction) -> bool:
                return (w - theta * theta) * t_norm > fs

    def passes(theta: Fraction) -> bool:
        return theta >= 0 and leak2 <= theta * theta and case_pass(theta)

    def fails(theta: Fraction) -> bool:
        return theta < 0 or leak2 > theta * theta or case_fail(theta)

    proven_pass, proven_fail = passes(tau - e), fails(tau + e)
    if verdict == "pass":
        return True if proven_pass else (False if proven_fail else None)
    return True if proven_fail else (False if proven_pass else None)


def equivalence_interval(
    a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]], n: int, phase: tuple[int, int], tau: Fraction, p: int,
) -> bool | None:
    """Section 18.5, pass claim: ``||U_b - c U_a||_F + | |c|^2 - 1 | <= tau`` for ``c = phase / 2^p``."""
    cr, ci = phase
    one = 2**p
    kappa = Fraction(abs(cr * cr + ci * ci - 4**p), 4**p)
    if kappa > 1:
        return False
    total = 0
    for x in range(2**n):
        are, aim = simulate(a, n, p, {x: (one, 0)})
        bre, bim = simulate(b, n, p, {x: (one, 0)})
        for y in range(2**n):
            dr = bre[y] * one - (cr * are[y] - ci * aim[y])
            di = bim[y] * one - (cr * aim[y] + ci * are[y])
            total += dr * dr + di * di
    frobenius2 = Fraction(total, 16**p)
    e = 2 ** ((n + 1) // 2) * (2 * epsilon(a, n, p) + epsilon(b, n, p))
    bound = tau - e - kappa
    if bound >= 0 and frobenius2 <= bound * bound:
        return True
    bound = tau + e - kappa
    if bound < 0 or frobenius2 > bound * bound:
        return False
    return None


def witness_interval(
    a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]], n: int, witness: tuple[int, int, int], strict: bool,
    tau: Fraction, p: int,
) -> bool | None:
    """Section 18.5, fail claim with the witness ``(x, y, s)`` of section 8.2."""
    x, y, s = witness
    one = 2**p
    start = {x: (one, 0)}
    if x != y:
        start[y] = [(one, 0), (0, one), (-one, 0), (0, -one)][s]
    are, aim = simulate(a, n, p, start)
    bre, bim = simulate(b, n, p, start)
    weight = (2 if x != y else 1) * 4**p
    vr = Fraction(sum(u * v + w * z for u, v, w, z in zip(are, bre, aim, bim)), weight)
    vi = Fraction(sum(u * z - w * v for u, v, w, z in zip(are, bre, aim, bim)), weight)
    e = 2 * (epsilon(a, n, p) + epsilon(b, n, p))
    if strict:
        if 2 - 2 * (vr + e) > tau * tau:
            return True
        return False if 2 - 2 * (vr - e) <= tau * tau else None
    modulus2 = vr * vr + vi * vi
    edge = 1 - tau * tau / 2
    if edge - e > 0 and modulus2 < (edge - e) ** 2:
        return True
    if edge + e <= 0 or modulus2 >= (edge + e) ** 2:
        return False
    return None


# --------------------------------------------------------------------------- stabilizer tableaux (section 20)


def _quarter_turns(angle: Any) -> int:
    """``j`` with ``angle = j * pi/2`` modulo ``2 pi``; :class:`GateSet` when it is no multiple of ``pi/2``."""
    if isinstance(angle, dict):
        raise GateSet("an angle given in radians is not a multiple of pi/2")
    m, k = _cert.integer_value(angle[0]), int(angle[1])
    if k > 1:
        raise GateSet("an angle is not a multiple of pi/2")
    return (m * 2 ** (1 - k)) % 4


def clifford_ops(gate: dict[str, Any]) -> list[tuple[Any, ...]]:
    """``gate`` as primitive operations ``("h", q)``, ``("s", q)``, ``("cx", control, target)`` in the order they
    are applied, equal to the gate up to a global phase (the table of section 20.2)."""
    name, q, controls = gate["g"], list(gate["q"]), gate.get("c", ())
    h = lambda a: [("h", a)]  # noqa: E731
    s = lambda a, times=1: [("s", a)] * (times % 4)  # noqa: E731
    cz = lambda a, b: h(b) + [("cx", a, b)] + h(b)  # noqa: E731
    if controls:
        if len(controls) != 1 or name not in ("x", "y", "z"):
            raise GateSet(f"a controlled '{name}' gate with {len(controls)} control(s) is not in the Clifford gate set")
        (c, value), t = controls[0], q[0]
        core = {"x": [("cx", c, t)], "z": cz(c, t), "y": s(t, 3) + [("cx", c, t)] + s(t)}[name]
        flip = [] if value else h(c) + s(c, 2) + h(c)
        return flip + core + flip
    angles = gate.get("a", ())
    if name == "x":
        return h(q[0]) + s(q[0], 2) + h(q[0])
    if name == "z":
        return s(q[0], 2)
    if name == "y":
        return s(q[0], 2) + h(q[0]) + s(q[0], 2) + h(q[0])
    if name == "h":
        return h(q[0])
    if name == "s":
        return s(q[0])
    if name == "sdg":
        return s(q[0], 3)
    if name == "sx":
        return h(q[0]) + s(q[0]) + h(q[0])
    if name == "sxdg":
        return h(q[0]) + s(q[0], 3) + h(q[0])
    if name == "swap":
        return [("cx", q[0], q[1]), ("cx", q[1], q[0]), ("cx", q[0], q[1])]
    if name == "iswap":
        return [("cx", q[0], q[1]), ("cx", q[1], q[0]), ("cx", q[0], q[1])] + s(q[0]) + s(q[1]) + cz(q[0], q[1])
    rz = lambda a, j: s(a, j)  # noqa: E731
    rx = lambda a, j: h(a) + s(a, j) + h(a)  # noqa: E731
    ry = lambda a, j: s(a, 3) + rx(a, j) + s(a)  # noqa: E731
    if name in ("p", "rz"):
        return rz(q[0], _quarter_turns(angles[0]))
    if name == "rx":
        return rx(q[0], _quarter_turns(angles[0]))
    if name == "ry":
        return ry(q[0], _quarter_turns(angles[0]))
    if name == "rzz":
        return [("cx", q[0], q[1])] + s(q[1], _quarter_turns(angles[0])) + [("cx", q[0], q[1])]
    if name == "r":
        phi = _quarter_turns(angles[1])
        return rz(q[0], -phi) + rx(q[0], _quarter_turns(angles[0])) + rz(q[0], phi)
    if name == "u":
        return (rz(q[0], _quarter_turns(angles[2])) + ry(q[0], _quarter_turns(angles[0]))
                + rz(q[0], _quarter_turns(angles[1])))
    if name == "gphase":
        _ = [angle_parts(angle) for angle in angles]
        return []
    raise GateSet(f"gate '{name}' is not in the Clifford gate set")


class Tableau:
    """The images ``U X_q U^dagger`` (rows ``0..n-1``) and ``U Z_q U^dagger`` (rows ``n..2n-1``) of a Clifford
    circuit, each a Pauli ``i^s X^x Z^z``. Stored by column: ``xs[q]`` holds bit ``q`` of every row's ``x``."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.xs = [1 << q for q in range(n)]
        self.zs = [1 << (n + q) for q in range(n)]
        self.s0 = 0
        self.s1 = 0

    def apply(self, gates: Iterable[dict[str, Any]], wires: Sequence[int] | None = None) -> "Tableau":
        xs, zs = self.xs, self.zs
        for gate in gates:
            for op in clifford_ops(gate):
                a = op[1] if wires is None else wires[op[1]]
                if op[0] == "h":
                    self.s1 ^= xs[a] & zs[a]
                    xs[a], zs[a] = zs[a], xs[a]
                elif op[0] == "s":
                    carry = self.s0 & xs[a]
                    self.s0 ^= xs[a]
                    self.s1 ^= carry
                    zs[a] ^= xs[a]
                else:
                    b = op[2] if wires is None else wires[op[2]]
                    xs[b] ^= xs[a]
                    zs[a] ^= zs[b]
        return self

    def key(self) -> tuple[Any, ...]:
        return (tuple(self.xs), tuple(self.zs), self.s0, self.s1)

    def rows(self) -> list[list[int]]:
        """Row-major ``[x, z, s]`` for the ``2n`` rows."""
        n, size = self.n, 2 * self.n
        if n == 0:
            return []

        def transpose(columns: list[int]) -> list[int]:
            texts = [format(c, f"0{size}b")[::-1] for c in columns]  # texts[q][row]
            return [int("".join(bits)[::-1], 2) for bits in zip(*texts)]

        x, z = transpose(self.xs), transpose(self.zs)
        return [[x[i], z[i], ((self.s0 >> i) & 1) | (((self.s1 >> i) & 1) << 1)] for i in range(size)]


class StabilizerState:
    """The state ``U|0...0>`` of a Clifford circuit with post-selected ``Z`` measurements (section 20.3)."""

    def __init__(self, tableau: Tableau) -> None:
        self.n = tableau.n
        self.rows = tableau.rows()

    def copy(self) -> "StabilizerState":
        other = object.__new__(StabilizerState)
        other.n = self.n
        other.rows = [list(row) for row in self.rows]
        return other

    def postselect(self, q: int, outcome: int) -> Fraction:
        """The probability (1, 1/2 or 0) that measuring ``Z`` on ``q`` gives ``outcome``; the state becomes the
        post-measurement state (unchanged when the probability is 0)."""
        n, rows, bit = self.n, self.rows, 1 << q
        pivot = next((i for i in range(n, 2 * n) if rows[i][0] & bit), None)
        if pivot is None:
            x = z = s = 0
            for i in range(n):
                if rows[i][0] & bit:
                    gx, gz, gs = rows[n + i]
                    s = (s + gs + 2 * ((z & gx).bit_count() & 1)) % 4
                    x ^= gx
                    z ^= gz
            assert x == 0 and z == bit and s in (0, 2)
            return Fraction(1 if s // 2 == outcome else 0)
        px, pz, ps = rows[pivot]
        for i in range(2 * n):
            if i != pivot and rows[i][0] & bit:
                row = rows[i]
                row[2] = (ps + row[2] + 2 * ((pz & row[0]).bit_count() & 1)) % 4
                row[0] ^= px
                row[1] ^= pz
        rows[pivot - n] = [px, pz, ps]
        rows[pivot] = [0, bit, 2 * outcome]
        return Fraction(1, 2)


def stabilizer_state_values(
    gates: Sequence[dict[str, Any]], wires: int, logical: int, qubits: Sequence[int], target: tuple[str, Any],
) -> dict[str, Fraction]:
    """The exact quantities of section 20.5 (steps 1 to 4): ``w`` and, for a target circuit, ``mass`` (``G``),
    for probabilities ``total`` (``sum_y |p_y - q_y|``). Raises :class:`GateSet` for a circuit that is not in
    Clifford form. The tests of :func:`state_stabilizer` read nothing else."""
    kind, data = target
    tableau = Tableau(wires).apply(gates)
    if kind == "circuit":
        for gate in reversed(data):
            tableau.apply(inverse(gate), wires=qubits)
    state = StabilizerState(tableau)
    w = Fraction(1)
    for q in range(logical, wires):
        w *= state.postselect(q, 0)
        if w == 0:
            break
    if kind == "probabilities":
        total, listed = Fraction(0), Fraction(0)
        for y, expected in data.items():
            mass = w
            branch = state.copy()
            for j, q in enumerate(qubits):
                if mass == 0:
                    break
                mass *= branch.postselect(q, (y >> j) & 1)
            listed += mass
            total += abs(mass - expected)
        total += w - listed
        return {"w": w, "total": total}
    mass = w
    for q in qubits:
        if mass == 0:
            break
        mass *= state.postselect(q, 0)
    return {"w": w, "mass": mass}


def state_stabilizer(
    gates: Sequence[dict[str, Any]], wires: int, logical: int, qubits: Sequence[int], target: tuple[str, Any],
    verdict: str, tau: Fraction, values: dict[str, Fraction] | None = None,
) -> bool:
    """Section 20.5. Raises :class:`GateSet` for a circuit that is not in Clifford form. ``values``: the
    result of :func:`stabilizer_state_values` for the same arguments, when the caller has it already."""
    if values is None:
        values = stabilizer_state_values(gates, wires, logical, qubits, target)
    w = values["w"]
    leak2 = 1 - w
    k = len(qubits)
    if "total" in values:
        case_pass = values["total"] <= 2 * tau
        case_fail = not case_pass
    else:
        mass = values["mass"]
        if k < logical:
            case_pass = w == 1 and 1 - tau * tau <= mass
            case_fail = w == 1 and mass < 1 - tau
        else:
            case_pass = w - tau * tau <= mass
            case_fail = not case_pass
    if verdict == "pass":
        return tau >= 0 and leak2 <= tau * tau and case_pass
    return tau < 0 or leak2 > tau * tau or case_fail


def stabilizer_relation(a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]], n: int, measured: bool) -> bool:
    """Section 20.6, the exact part: are the two tableaux equal (``measured``: is every ``U Z_q U^dagger`` of
    "inverse of ``a``, then ``b``" the Pauli ``Z_q``)? Raises :class:`GateSet` outside Clifford form."""
    if measured:
        tableau = Tableau(n)
        for gate in reversed(a):
            tableau.apply(inverse(gate))
        tableau.apply(b)
        stab = ((1 << n) - 1) << n
        return (
            all(x & stab == 0 for x in tableau.xs)
            and all(z & stab == 1 << (n + q) for q, z in enumerate(tableau.zs))
            and tableau.s0 & stab == 0 and tableau.s1 & stab == 0
        )
    return Tableau(n).apply(a).key() == Tableau(n).apply(b).key()


def equivalence_stabilizer(
    a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]], n: int, measured: bool, verdict: str, tau: Fraction,
    relation: bool | None = None,
) -> bool:
    """Section 20.6. Raises :class:`GateSet` for a circuit that is not in Clifford form. ``relation``: the
    result of :func:`stabilizer_relation` for the same circuits, when the caller has it already."""
    same = stabilizer_relation(a, b, n, measured) if relation is None else relation
    if measured:
        return verdict == "pass" and tau >= 0 and same
    if verdict == "pass":
        return tau >= 0 and same
    return tau < 0 or (not same and tau * tau < 2 and (2 - tau * tau) ** 2 > 2)


# --------------------------------------------------------------------------- phase polynomials (section 21)

_DIAGONAL = {"z": (0, 1), "s": (0, Fraction(1, 2)), "sdg": (0, Fraction(-1, 2)), "t": (0, Fraction(1, 4)),
             "tdg": (0, Fraction(-1, 4))}
MAX_PRODUCT = 6
MAX_MONOMIALS = 2**22


class PhasePolynomial:
    """``U|x> = e^(i Phi(x)) |A x + b>`` with ``Phi(x) = gamma + sum_p coef[p] * p(x)``, ``p`` a parity (a bit
    mask of input qubits); every angle a pair ``(r, d)`` meaning ``r + pi d``, not reduced."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.mask = [1 << q for q in range(n)]
        self.const = [0] * n
        self.gamma = [Fraction(0), Fraction(0)]
        self.coef: dict[int, list[Fraction]] = {}
        self.terms = 0  # parity terms generated, for the work estimate

    def _add(self, mask: int, const: int, r: Fraction, d: Fraction) -> None:
        """Add ``(r + pi d) * (mask.x + const mod 2)``."""
        self.terms += 1
        if mask == 0:
            if const:
                self.gamma[0] += r
                self.gamma[1] += d
            return
        entry = self.coef.setdefault(mask, [Fraction(0), Fraction(0)])
        if const:
            self.gamma[0] += r
            self.gamma[1] += d
            r, d = -r, -d
        entry[0] += r
        entry[1] += d

    def _product(self, bits: list[tuple[int, int]], r: Fraction, d: Fraction) -> None:
        """Add ``(r + pi d) * prod bits``, every bit an affine function ``(mask, const)``."""
        m = len(bits)
        if m == 0:
            self.gamma[0] += r
            self.gamma[1] += d
            self.terms += 1
            return
        if m > MAX_PRODUCT:
            raise GateSet(f"a diagonal gate acts on more than {MAX_PRODUCT} qubits")
        r, d = r / 2 ** (m - 1), d / 2 ** (m - 1)
        for subset in range(1, 2**m):
            mask = const = 0
            for j in range(m):
                if (subset >> j) & 1:
                    mask ^= bits[j][0]
                    const ^= bits[j][1]
            sign = 1 if subset.bit_count() % 2 else -1
            self._add(mask, const, sign * r, sign * d)

    def apply(self, gates: Iterable[dict[str, Any]]) -> "PhasePolynomial":
        for gate in gates:
            name, q, controls = gate["g"], gate["q"], gate.get("c", ())
            if name == "x" and len(controls) <= 1:
                t = q[0]
                self.terms += 1
                if controls:
                    c, value = controls[0]
                    self.mask[t] ^= self.mask[c]
                    self.const[t] ^= self.const[c] ^ (1 - value)
                else:
                    self.const[t] ^= 1
                continue
            if name == "swap" and not controls:
                a, b = q
                self.terms += 1
                self.mask[a], self.mask[b] = self.mask[b], self.mask[a]
                self.const[a], self.const[b] = self.const[b], self.const[a]
                continue
            bits = [(self.mask[c], self.const[c] ^ (1 - value)) for c, value in controls]
            if name in _DIAGONAL:
                r, d = _DIAGONAL[name]
                self._product(bits + [(self.mask[q[0]], self.const[q[0]])], Fraction(r), Fraction(d))
            elif name == "p":
                r, d = angle_parts(gate["a"][0])
                self._product(bits + [(self.mask[q[0]], self.const[q[0]])], r, d)
            elif name == "gphase":
                r, d = angle_parts(gate["a"][0])
                self._product(bits, r, d)
            elif name in ("rz", "rzz"):
                r, d = angle_parts(gate["a"][0])
                self._product(bits, -r / 2, -d / 2)
                mask = const = 0
                for t in q:
                    mask ^= self.mask[t]
                    const ^= self.const[t]
                self._product(bits + [(mask, const)], r, d)
            else:
                raise GateSet(f"gate '{name}' is not in the phase-polynomial gate set")
        return self

    def phase(self, x: int) -> tuple[Fraction, Fraction]:
        r, d = self.gamma
        for mask, (cr, cd) in self.coef.items():
            if (mask & x).bit_count() & 1:
                r, d = r + cr, d + cd
        return r, d


def _residue(a: PhasePolynomial, b: PhasePolynomial) -> tuple[bool, dict[int, Fraction], int]:
    """``(rational parts equal, {parity: dyadic difference mod 2, not 0}, monomials the check expands)``."""
    rational_equal = True
    residue: dict[int, Fraction] = {}
    for mask in set(a.coef) | set(b.coef):
        ar, ad = a.coef.get(mask, (Fraction(0), Fraction(0)))
        br, bd = b.coef.get(mask, (Fraction(0), Fraction(0)))
        if ar != br:
            rational_equal = False
        d = (bd - ad) % 2
        if d:
            residue[mask] = d
    monomials = 0
    for mask, d in residue.items():
        k = d.denominator.bit_length() - 1
        w = mask.bit_count()
        monomials += sum(comb(w, j) for j in range(1, min(w, k + 1) + 1))
    return rational_equal, residue, monomials


def _residue_monomials(residue: dict[int, Fraction], size: int) -> dict[int, Fraction]:
    """The coefficients, modulo 2, of the monomials of ``size`` variables in ``sum_p d_p p(x)`` (section 21.3)."""
    from itertools import combinations

    acc: dict[int, Fraction] = {}
    for mask, d in residue.items():
        k = d.denominator.bit_length() - 1
        if size > k + 1 or size > mask.bit_count():
            continue
        support = [1 << i for i in range(mask.bit_length()) if (mask >> i) & 1]
        weight = d * (-2) ** (size - 1)
        for chosen in combinations(support, size):
            key = sum(chosen)
            acc[key] = (acc.get(key, Fraction(0)) + weight) % 2
    return acc


def _residue_sizes(residue: dict[int, Fraction]) -> list[int]:
    """``counts[s]``: the monomials of ``s`` variables that the test of section 21.3 expands (``counts[0]`` is 0)."""
    counts = [0]
    for mask, d in residue.items():
        k = d.denominator.bit_length() - 1
        w = mask.bit_count()
        top = min(w, k + 1)
        if top >= len(counts):
            counts.extend([0] * (top + 1 - len(counts)))
        for size in range(1, top + 1):
            counts[size] += comb(w, size)
    return counts


class MonomialCap(GateSet):
    """The residue test was stopped at the caller's cap on monomials before it reached an answer."""

    def __init__(self, monomials: int, cap: int) -> None:
        super().__init__(f"the comparison of the phase polynomials needs up to {monomials} monomials; it was "
                         f"stopped at the cap of {cap}")
        self.monomials = monomials
        self.cap = cap


def _residue_trivial(residue: dict[int, Fraction], cap: int | None = None) -> bool | None:
    """Is ``sum_p d_p p(x)`` an even integer for every ``x``? (the monomial form of section 21.3)

    The monomials are expanded by size, the smallest first, and the first coefficient that is not 0 ends
    the test: two circuits that differ are told apart by their monomials of one or two variables in most
    cases, without the expansion of the larger ones (which grows as ``w^size`` for a parity of ``w`` qubits).

    ``cap``: the largest number of monomials to expand. A size is expanded only when it fits in what is left
    of the cap; None is returned when the test stops there without an answer.
    """
    counts = _residue_sizes(residue)
    spent = 0
    for size in range(1, len(counts)):
        if cap is not None and spent + counts[size] > cap:
            return None
        spent += counts[size]
        if any(value != 0 for value in _residue_monomials(residue, size).values()):
            return False
    return True


def cos_compare(r: Fraction, d: Fraction, bound: Fraction) -> int | None:
    """The sign of ``cos(r + pi d) - bound`` (-1, 0, 1), or None when it is not decided (section 21.4)."""
    if r == 0 and (2 * d).denominator == 1:
        value = Fraction([1, 0, -1, 0][int(2 * d) % 4])
        return (value > bound) - (value < bound)
    for p in (64, 128, 256, 384):
        c, _ = trig(r, d, p)
        if Fraction(c - 1, 2**p) > bound:
            return 1
        if Fraction(c + 1, 2**p) < bound:
            return -1
    return None


def equivalence_phase_polynomial(
    a: Sequence[dict[str, Any]], b: Sequence[dict[str, Any]], n: int, measured: bool, strict: bool, verdict: str,
    tau: Fraction, witness: tuple[int, int] | None = None, info: dict[str, Any] | None = None,
    forms: tuple[PhasePolynomial, PhasePolynomial] | None = None, monomial_cap: int | None = None,
    memo: dict[str, Any] | None = None,
) -> bool | None:
    """Section 21.4. Raises :class:`GateSet` for a circuit outside the gate set. ``forms``: the canonical
    forms of ``a`` and ``b`` when the caller has them already (they are not modified).

    ``monomial_cap`` bounds the monomials the pass test expands (:func:`_residue_trivial`); when the test
    stops there, :class:`MonomialCap` is raised. A checker passes none. ``memo``: a dict of the caller in
    which the outcome of the residue test is kept for the next call with the same forms."""
    pa, pb = forms if forms is not None else (PhasePolynomial(n).apply(a), PhasePolynomial(n).apply(b))
    linear = pa.mask == pb.mask and pa.const == pb.const
    if info is not None:
        info.update(linear=linear, terms=pa.terms + pb.terms, pa=pa, pb=pb)
    if measured:
        return verdict == "pass" and tau >= 0 and linear
    if verdict == "fail" and witness is None:
        return tau < 0 or (not linear and tau * tau < 2)
    if not linear:
        return False
    if verdict == "pass":
        if tau < 0:
            return False
        rational_equal, residue, monomials = _residue(pa, pb)
        if info is not None:
            info["monomials"] = monomials
        if monomials > MAX_MONOMIALS:
            raise GateSet("the phase polynomials differ by terms whose comparison needs too many monomials")
        if not rational_equal:
            return False
        key = ("residue-trivial", monomial_cap)
        if memo is not None and key in memo:
            trivial = memo[key]
        else:
            trivial = _residue_trivial(residue, monomial_cap)
            if memo is not None:
                memo[key] = trivial
        if trivial is None:
            raise MonomialCap(monomials, int(monomial_cap or 0))
        if not trivial:
            return False
        if not strict:
            return True
        r, d = pb.gamma[0] - pa.gamma[0], pb.gamma[1] - pa.gamma[1]
        sign = cos_compare(r, d, 1 - tau * tau / 2)  # 2 - 2 cos <= tau^2
        return None if sign is None else sign >= 0
    x, y = witness
    rx, dx = pa.phase(x)
    sx, ex = pb.phase(x)
    if strict:
        if x != y:
            return False
        sign = cos_compare(sx - rx, ex - dx, 1 - tau * tau / 2)  # 2 - 2 cos > tau^2
        return None if sign is None else sign < 0
    ry, dy = pa.phase(y)
    sy, ey = pb.phase(y)
    if tau * tau >= 2:
        return False
    # |v|^2 = (1 + cos delta) / 2 < (1 - tau^2/2)^2
    sign = cos_compare((sy - ry) - (sx - rx), (ey - dy) - (ex - dx), 2 * (1 - tau * tau / 2) ** 2 - 1)
    return None if sign is None else sign < 0
