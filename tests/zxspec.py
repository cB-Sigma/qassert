"""A second implementation of docs/certificates.md parts III and IV, written from the text of the specification.

It follows sections 30 to 34 and 39 to 42 line by line, with the data structures the text suggests (a dictionary of
edges, the phases as pairs of fractions) and none of qassert's diagram code. The tests compare it with
``qassert.core._zx`` on every diagram, step and work count they meet: where the two differ, either the
code or the text is wrong. It is slow and it is not a checker (it does not read a certificate file); it
is a way to keep the text and the code from drifting apart before the independent checker exists.
"""

from __future__ import annotations

import math
from fractions import Fraction
from itertools import combinations

PLAIN, HADAMARD = 0, 1
MAX_SPIDERS = 2**22  # 34: spiders of a diagram at any time
MAX_EDGES = 2**22  # 34: edges of a diagram, after a primitive and after a step
MAX_TERMS = 2**22  # 42: terms of one `pp` step


class Invalid(Exception):
    """``invalid``: the code is ``args[0]``."""


class Unsupported(Exception):
    """``unsupported``: the code is ``args[0]``."""


def angle_value(angle) -> tuple[Fraction, Fraction]:
    """30.2: the pair (r, d) of an angle of a gate, not reduced."""
    if isinstance(angle, dict):
        num, den = angle["rad"]
        return Fraction(int(num), int(den)), Fraction(0)
    return Fraction(0), Fraction(int(angle[0]), 2 ** int(angle[1]))


def as_phase(value):
    return value[0], value[1] % 2


def add(p, q):
    return p[0] + q[0], (p[1] + q[1]) % 2


def negate(p):
    return -p[0], (-p[1]) % 2


def scale(value, factor):
    return value[0] * factor, value[1] * factor


PI = (Fraction(0), Fraction(1))


class Diagram:
    """30.1."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.next = 2 * n
        self.phase: dict[int, tuple[Fraction, Fraction]] = {}
        self.edge: dict[frozenset, int] = {}
        self.work = 0
        self.budget = 2**32

    # ---- 30.1

    def is_spider(self, v) -> bool:
        return v in self.phase

    def is_boundary(self, v) -> bool:
        return 0 <= v < 2 * self.n

    def neighbours(self, v) -> set[int]:
        return {w for pair in self.edge if v in pair for w in pair if w != v}

    def deg(self, v) -> int:
        return len(self.neighbours(v))

    def interior(self, v) -> bool:
        return all(self.is_spider(w) for w in self.neighbours(v))

    def kind(self, a, b) -> int:
        return self.edge[frozenset((a, b))]

    def joined(self, a, b) -> bool:
        return frozenset((a, b)) in self.edge

    def new_vertex(self, phase=(Fraction(0), Fraction(0))) -> int:
        v = self.next
        self.next += 1
        self.phase[v] = phase
        return v

    def add_edge(self, a, b, kind) -> None:
        assert a != b and not self.joined(a, b)
        self.edge[frozenset((a, b))] = kind

    def remove_edge(self, a, b) -> None:
        del self.edge[frozenset((a, b))]

    def toggle(self, a, b) -> None:
        if self.joined(a, b):
            self.remove_edge(a, b)
        else:
            self.add_edge(a, b, HADAMARD)

    def remove_spider(self, v) -> None:
        for w in self.neighbours(v):
            self.remove_edge(v, w)
        del self.phase[v]

    def leaf_hub(self, g):
        """The hub of the leaf ``g`` (30.1); None when ``g`` is not a leaf."""
        if not self.is_spider(g) or self.deg(g) != 1:
            return None
        (h,) = self.neighbours(g)
        return h if self.is_spider(h) else None

    def charge(self, units: int) -> None:
        self.work += units
        if self.work > self.budget:
            raise Unsupported("resource_limit")

    def is_identity(self) -> bool:
        """30.4."""
        return not self.phase and self.edge == {frozenset((q, self.n + q)): PLAIN for q in range(self.n)}

    def state(self):
        """Everything the two implementations must agree on."""
        return (self.n, self.next, dict(self.phase),
                sorted((min(pair), max(pair), kind) for pair, kind in self.edge.items()), self.work)


# --------------------------------------------------------------------------- section 31


class Translation:
    def __init__(self, n: int, budget: int = 2**32) -> None:
        self.d = Diagram(n)
        self.d.budget = budget
        self.end = list(range(n))
        self.had = [0] * n
        self.made = 0
        self.d.charge(2 * n)

    def _new(self, phase=(Fraction(0), Fraction(0))) -> int:
        self.made += 1
        if len(self.d.phase) >= MAX_SPIDERS:  # 34: not made when the diagram has that many spiders
            raise Unsupported("resource_limit")
        return self.d.new_vertex(phase)

    def _size(self) -> None:
        """34: the number of edges after a primitive is carried out, and after the completion."""
        if len(self.d.edge) > MAX_EDGES:
            raise Unsupported("resource_limit")

    def SPIDER(self, q):
        d = self.d
        if d.is_spider(self.end[q]) and self.had[q] == 0:
            return self.end[q]
        v = self._new()
        d.add_edge(self.end[q], v, self.had[q])
        self.end[q], self.had[q] = v, 0
        return v

    def H(self, q):
        self.d.charge(1)
        self.had[q] = 1 - self.had[q]

    def Z(self, alpha, q):
        self.d.charge(1)
        v = self.SPIDER(q)
        self.d.phase[v] = add(self.d.phase[v], as_phase(alpha))
        self._size()

    def CZ(self, p, q):
        self.d.charge(1)
        u = self.SPIDER(p)
        v = self.SPIDER(q)
        self.d.toggle(u, v)
        self._size()

    def SWAP(self, p, q):
        self.d.charge(1)
        self.end[p], self.end[q] = self.end[q], self.end[p]
        self.had[p], self.had[q] = self.had[q], self.had[p]

    def GADGET(self, beta, wires):
        wires = sorted(wires)
        if len(wires) == 1:
            self.Z(beta, wires[0])
            return
        self.d.charge(len(wires) + 2)
        legs = [self.SPIDER(q) for q in wires]
        h = self._new()
        g = self._new(as_phase(beta))
        self.d.add_edge(h, g, HADAMARD)
        for w in legs:
            self.d.add_edge(h, w, HADAMARD)
        self._size()

    def CX(self, c, t):
        self.H(t)
        self.CZ(c, t)
        self.H(t)

    def PHASE(self, alpha, wires):
        """31.2."""
        wires = sorted(wires)
        m = len(wires)
        if m > 6:
            raise Invalid("gate_set")
        for j in range(1, 2**m):
            part = [wires[i] for i in range(m) if (j >> i) & 1]
            sign = 1 if len(part) % 2 == 1 else -1
            self.GADGET(scale(alpha, Fraction(sign, 2 ** (m - 1))), part)

    # ---- 31.3

    def gate(self, gate):
        controls = gate.get("c", [])
        opened = sorted(c for c, value in controls if value == 0)
        for c in opened:
            self.H(c)
            self.Z(PI, c)
            self.H(c)
        self.row(gate["g"], list(gate["q"]), [angle_value(a) for a in gate.get("a", [])],
                 {c for c, _ in controls})
        for c in opened:
            self.H(c)
            self.Z(PI, c)
            self.H(c)

    def row(self, name, q, angles, K):
        half, quarter = Fraction(1, 2), Fraction(1, 4)
        fixed = {"z": Fraction(1), "s": half, "sdg": -half, "t": quarter, "tdg": -quarter}
        t = q[0] if q else None
        if name in fixed or name == "p":
            alpha = angles[0] if name == "p" else (Fraction(0), fixed[name])
            if not K:
                self.Z(alpha, t)
            elif name == "z" and len(K) == 1:
                (c,) = K
                self.CZ(c, t)
            else:
                self.PHASE(alpha, K | {t})
        elif name == "rz":
            if not K:
                self.Z(angles[0], t)
            else:
                self.PHASE(angles[0], K | {t})
                self.PHASE(scale(angles[0], -half), K)
        elif name == "rzz":
            if not K:
                self.GADGET(angles[0], {q[0], q[1]})
            else:
                self.CX(q[0], q[1])
                self.PHASE(angles[0], K | {q[1]})
                self.CX(q[0], q[1])
                self.PHASE(scale(angles[0], -half), K)
        elif name == "gphase":
            if K:
                self.PHASE(angles[0], K)
        elif name == "h":
            if not K:
                self.H(t)
            else:
                self.row("ry", q, [(Fraction(0), -quarter)], set())
                self.row("z", q, [], K)
                self.row("ry", q, [(Fraction(0), quarter)], set())
        elif name in ("x", "sx", "sxdg", "rx"):
            self.H(t)
            self.row({"x": "z", "sx": "s", "sxdg": "sdg", "rx": "rz"}[name], q, angles, K)
            self.H(t)
        elif name in ("y", "ry"):
            self.Z((Fraction(0), -half), t)
            self.row({"y": "x", "ry": "rx"}[name], q, angles, K)
            self.Z((Fraction(0), half), t)
        elif name == "r":
            theta, phi = angles
            self.Z(scale(phi, Fraction(-1)), t)
            self.row("rx", q, [theta], K)
            self.Z(phi, t)
        elif name == "u":
            theta, phi, lam = angles
            self.row("p", q, [lam], K)
            self.row("ry", q, [theta], K)
            self.row("p", q, [phi], K)
        elif name == "swap":
            if not K:
                self.SWAP(q[0], q[1])
            else:
                self.CX(q[1], q[0])
                self.row("x", [q[1]], [], K | {q[0]})
                self.CX(q[1], q[0])
        elif name == "iswap":
            self.row("swap", q, [], K)
            self.row("s", [q[0]], [], K)
            self.row("s", [q[1]], [], K)
            self.row("z", [q[1]], [], K | {q[0]})
        else:
            raise AssertionError(name)

    def finish(self) -> Diagram:
        for q in range(self.d.n):
            self.d.add_edge(self.end[q], self.d.n + q, self.had[q])
        self._size()
        return self.d


def inverse(gate):
    """Section 20.4."""
    name, q = gate["g"], gate["q"]
    controls = {"c": gate["c"]} if "c" in gate else {}
    pairs = {"s": "sdg", "sdg": "s", "t": "tdg", "tdg": "t", "sx": "sxdg", "sxdg": "sx"}

    def neg(angle):
        if isinstance(angle, dict):
            return {"rad": [-int(angle["rad"][0]), int(angle["rad"][1])]}
        return [-int(angle[0]), angle[1]]

    if name in ("x", "y", "z", "h", "swap"):
        return [{"g": name, "q": q, **controls}]
    if name in pairs:
        return [{"g": pairs[name], "q": q, **controls}]
    if name == "iswap":
        return [{"g": "iswap", "q": q, **controls}, {"g": "z", "q": [q[0]], **controls},
                {"g": "z", "q": [q[1]], **controls}]
    a = gate["a"]
    if name == "r":
        new = [neg(a[0]), a[1]]
    elif name == "u":
        new = [neg(a[0]), neg(a[2]), neg(a[1])]
    else:
        new = [neg(x) for x in a]
    return [{"g": name, "q": q, **controls, "a": new}]


def largest_product(gate) -> int:
    """31.3: the number of wires of the largest phase product a gate leads to."""
    controls = len(gate.get("c", ()))
    if gate["g"] == "gphase":
        return controls
    return controls + (2 if gate["g"] in ("swap", "iswap") else 1)


def translate(n, ga, gb, budget: int = 2**32) -> Diagram:
    """33, points 4 and 5: the diagram of "a, then the inverse of b". The gate set is decided for the whole
    gate list before anything is translated or charged."""
    gates = list(ga)
    for gate in reversed(gb):
        gates.extend(inverse(gate))
    for gate in gates:
        if largest_product(gate) > 6:
            raise Invalid("gate_set")
    t = Translation(n, budget)
    for gate in gates:
        t.gate(gate)
    return t.finish()


# --------------------------------------------------------------------------- section 32

ARGUMENTS_1_2 = {"id": 1, "lc": 1, "pivot": 2, "unfuse": 3, "gf": 2, "neg": 1, "copy": 1}  # 33
ARGUMENTS = dict(ARGUMENTS_1_2, pp=1)  # 41: in a file of minor version 3 or higher


def is_vertex_number(v) -> bool:
    return type(v) is int and 0 <= v < 2**53


def is_entry(entry) -> bool:
    """40.1: ``[g, m, k]``, the new phase ``pi * m / 2^k`` in lowest terms and below ``2 pi``."""
    if not isinstance(entry, list) or len(entry) != 3 or not is_vertex_number(entry[0]):
        return False
    m, k = entry[1], entry[2]
    if type(m) is not int or type(k) is not int or not 0 <= k <= 29 or not 0 <= m < 2 ** (k + 1):
        return False
    return k == 0 or m % 2 == 1


def check_form(steps, minor: int = 3) -> None:
    """33, point 2; 41 for the rules a file of minor version ``minor`` has."""
    rules = ARGUMENTS if minor >= 3 else ARGUMENTS_1_2
    if not isinstance(steps, list):
        raise Invalid("malformed")
    if len(steps) > 2**22:
        raise Unsupported("resource_limit")
    for step in steps:
        if not isinstance(step, list) or not step or not isinstance(step[0], str):
            raise Invalid("malformed")
    for step in steps:
        if step[0] not in rules:
            raise Unsupported("rewrite_rule")
    for step in steps:
        if len(step) != 1 + rules[step[0]]:
            raise Invalid("malformed")
        if step[0] == "pp":
            entries = step[1]
            ok = (isinstance(entries, list) and all(is_entry(entry) for entry in entries)
                  and all(x[0] < y[0] for x, y in zip(entries, entries[1:])))
        elif step[0] == "unfuse":
            _, v, moved, f = step
            ok = (is_vertex_number(v) and isinstance(moved, list) and all(is_vertex_number(s) for s in moved)
                  and all(x < y for x, y in zip(moved, moved[1:])) and type(f) is int and f in (0, 1))
        else:
            ok = all(is_vertex_number(v) for v in step[1:])
        if not ok:
            raise Invalid("malformed")


def bad():
    return Invalid("rewrite_step")


def zero(p) -> bool:
    return p == (0, 0)


def pauli(p) -> bool:
    return p[0] == 0 and p[1] in (0, 1)


def fuse(d: Diagram, a, b) -> None:
    d.phase[a] = add(d.phase[a], d.phase[b])
    if d.joined(a, b):
        d.remove_edge(a, b)
        d.phase[a] = add(d.phase[a], PI)
    for w in sorted(d.neighbours(b)):
        k = d.kind(b, w)
        d.remove_edge(b, w)
        if d.is_boundary(w):
            d.add_edge(a, w, k)
        else:
            d.toggle(a, w)
    d.remove_spider(b)


def size(after: int) -> None:
    """34: a step that would leave the diagram with more than the limit of edges is not applied."""
    if after > MAX_EDGES:
        raise Unsupported("resource_limit")


def apply(d: Diagram, step) -> None:
    """32, and the tests of 34 in their order: the condition, the work, the size, the effect."""
    name = step[0]
    if name == "id":
        v = step[1]
        if not d.is_spider(v) or not zero(d.phase[v]) or d.deg(v) != 2:
            raise bad()
        a, b = sorted(d.neighbours(v))
        s, t = d.kind(v, a), d.kind(v, b)
        both = d.is_spider(a) and d.is_spider(b)
        d.charge(1 + d.deg(a) + d.deg(b) if both else 1)
        d.remove_spider(v)
        if both:
            fuse(d, a, b)
        else:  # one boundary vertex or two: `s XOR t` (next to a spider the edge of `v` is a Hadamard edge)
            d.add_edge(a, b, s ^ t)
    elif name == "lc":
        u = step[1]
        if not d.is_spider(u) or not d.interior(u) or d.phase[u] not in ((0, Fraction(1, 2)), (0, Fraction(3, 2))):
            raise bad()
        around = sorted(d.neighbours(u))
        k = len(around)
        d.charge(1 + k + k * (k - 1) // 2)
        m = sum(1 for i, a in enumerate(around) for b in around[i + 1:] if d.joined(a, b))
        size(len(d.edge) - k + k * (k - 1) // 2 - 2 * m)
        for i, a in enumerate(around):
            for b in around[i + 1:]:
                d.toggle(a, b)
        for a in around:
            d.phase[a] = add(d.phase[a], negate(d.phase[u]))
        d.remove_spider(u)
    elif name == "pivot":
        u, v = step[1], step[2]
        if not (d.is_spider(u) and d.is_spider(v) and d.joined(u, v) and d.interior(u) and d.interior(v)
                and pauli(d.phase[u]) and pauli(d.phase[v])):
            raise bad()
        nu, nv = d.neighbours(u), d.neighbours(v)
        A, B, C = nu - nv - {v}, nv - nu - {u}, nu & nv
        pairs = len(A) * len(B) + len(A) * len(C) + len(B) * len(C)
        d.charge(1 + len(nu) + len(nv) + pairs)
        m = sum(1 for left, right in ((A, B), (A, C), (B, C)) for x in left for y in right if d.joined(x, y))
        size(len(d.edge) - len(nu) - len(nv) + 1 + pairs - 2 * m)
        for left, right in ((A, B), (A, C), (B, C)):
            for x in left:
                for y in right:
                    d.toggle(x, y)
        pu, pv = d.phase[u], d.phase[v]
        for x in A:
            d.phase[x] = add(d.phase[x], pv)
        for x in B:
            d.phase[x] = add(d.phase[x], pu)
        for x in C:
            d.phase[x] = add(add(add(d.phase[x], pu), pv), PI)
        d.remove_spider(u)
        d.remove_spider(v)
    elif name == "unfuse":
        _, v, moved, f = step
        if not d.is_spider(v) or not all(d.joined(v, s) for s in moved):
            raise bad()
        d.charge(1 + len(moved))
        if len(d.phase) + 2 > MAX_SPIDERS:
            raise Unsupported("resource_limit")
        size(len(d.edge) + 2)
        x = d.new_vertex()
        w = d.new_vertex()
        if f == 1:
            d.phase[w] = d.phase[v]
            d.phase[v] = (Fraction(0), Fraction(0))
        for s in moved:
            k = d.kind(v, s)
            d.remove_edge(v, s)
            d.add_edge(w, s, k)
        d.add_edge(v, x, HADAMARD)
        d.add_edge(x, w, HADAMARD)
    elif name == "gf":
        g1, g2 = step[1], step[2]
        h1, h2 = d.leaf_hub(g1), d.leaf_hub(g2)
        if (h1 is None or h2 is None or g1 == g2 or h1 == h2 or not d.interior(h1) or not d.interior(h2)
                or not zero(d.phase[h1]) or not zero(d.phase[h2])
                or d.neighbours(h1) - {g1} != d.neighbours(h2) - {g2}):
            raise bad()
        d.charge(1 + d.deg(h1) + d.deg(h2))
        d.phase[g1] = add(d.phase[g1], d.phase[g2])
        d.remove_spider(g2)
        d.remove_spider(h2)
    elif name == "neg":
        g = step[1]
        h = d.leaf_hub(g)
        if h is None or d.phase[h] != PI:
            raise bad()
        d.charge(1)
        d.phase[h] = (Fraction(0), Fraction(0))
        d.phase[g] = negate(d.phase[g])
    elif name == "copy":
        g = step[1]
        h = d.leaf_hub(g)
        if h is None or not pauli(d.phase[g]) or not d.interior(h):
            raise bad()
        d.charge(1 + d.deg(h))
        for w in d.neighbours(h) - {g}:
            d.phase[w] = add(d.phase[w], d.phase[g])
        d.remove_spider(g)
        d.remove_spider(h)
    elif name == "pp":
        entries = step[1]
        # 40.2, the first part of the condition
        hubs = []
        for g, _, _ in entries:
            h = d.leaf_hub(g)
            if h is None or not d.interior(h) or not zero(d.phase[h]):
                raise bad()
            hubs.append(h)
        if len(set(hubs)) != len(hubs) or any(d.joined(a, b) for a in hubs for b in hubs if a != b):
            raise bad()
        # 40.2, the differences and the terms
        parts = []
        terms = 0
        for (g, m, k), h in zip(entries, hubs):
            delta = (d.phase[g][1] - Fraction(m, 2**k)) % 2
            around = sorted(d.neighbours(h) - {g})
            largest = 0
            if delta != 0:
                e = delta.denominator.bit_length() - 1
                largest = min(len(around), e + 1)
                terms += sum(math.comb(len(around), count) for count in range(1, largest + 1))
            parts.append((delta, around, largest))
        if terms > MAX_TERMS:  # 42: tested before the work is charged
            raise Unsupported("resource_limit")
        d.charge(1 + sum(d.deg(h) for h in hubs) + terms)
        # 40.2, the second part of the condition
        c: dict[tuple, Fraction] = {}
        for delta, around, largest in parts:
            for count in range(1, largest + 1):
                for M in combinations(around, count):
                    c[M] = c.get(M, Fraction(0)) + delta * (-2) ** (count - 1)
        if any(value % 2 != 0 for value in c.values()):
            raise bad()
        for g, m, k in entries:
            d.phase[g] = (d.phase[g][0], Fraction(m, 2**k))
    else:
        raise AssertionError(name)


def check(n, ga, gb, steps, tau=Fraction(1), budget: int = 2**32, minor: int = 3) -> tuple[str, str | None, int]:
    """Section 33, points 2 to 7, for a claim that passed point 1: ``(status, code, W)``. ``minor``: the
    minor version of the file, which decides whether the rule `pp` is known (41)."""
    work = 0
    try:
        check_form(steps, minor)
        if tau < 0:
            raise Invalid("not_proven")
        d = translate(n, ga, gb, budget)
        work = d.work
        for step in steps:
            try:
                apply(d, step)
            finally:
                work = d.work
        if not d.is_identity():
            raise Invalid("not_proven")
    except Invalid as exc:
        return "invalid", exc.args[0], work
    except Unsupported as exc:
        return "unsupported", exc.args[0], work
    return "valid", None, work
