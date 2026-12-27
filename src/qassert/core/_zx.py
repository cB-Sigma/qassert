"""ZX rewrite proofs: the diagrams, the translation, the rules and their replay.

``docs/certificates.md`` part III (qucert 1.2, evidence ``zx-rewrite``) and
part IV (qucert 1.3, the rule ``pp``) are the specification; this module is
qassert's implementation of them, with integers and fractions only:

* :class:`Diagram`: a graph-like ZX diagram (Z spiders with exact phases,
  Hadamard edges between spiders, plain or Hadamard edges at the boundaries);
* :func:`translate`: the fixed translation of a gate list in the certificate
  vocabulary (section 31);
* :meth:`Diagram.apply`: one rewrite step, its condition checked first
  (section 32, and section 40 for ``pp``);
* :func:`replay`: the whole check of an equivalence claim, as a checker runs
  it (section 33).

The search for a derivation is :mod:`qassert.core._zxprove`. It rewrites with
``Diagram.apply`` and nothing else, so every step it records is one whose
condition this module has checked. This module is not the checker: the checker
is a separate program written from the specification.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from typing import Any, Iterable, Sequence

from qassert.core import _certprove as _prove

__all__ = ["BadStep", "Diagram", "GateSet", "MAX_EDGES", "MAX_FACTORS", "MAX_PP_K", "MAX_SPIDERS", "MAX_STEPS",
           "MAX_TERMS", "Malformed", "Over", "RULES", "RULES_1_2", "UnknownRule", "WORK_BUDGET", "check_gate_set",
           "check_steps", "composed", "factors", "pp_terms", "replay", "translate", "uses_pp"]

GateSet = _prove.GateSet

#: Limits of section 34.
MAX_FACTORS = 6  # wires of one phase product (controls plus target)
MAX_SPIDERS = 2**22  # spiders of a diagram at any time: those of the translation and those of `unfuse`
MAX_EDGES = 2**22  # edges of a diagram: after a primitive of the translation, and after a step
MAX_STEPS = 2**22
WORK_BUDGET = 2**32
#: Limits of section 42 (format 1.3, rule `pp`).
MAX_TERMS = 2**22  # terms (pairs of an entry and a set of spiders) of one `pp` step
MAX_PP_K = 29  # the largest `k` of a new phase `pi * m / 2^k` in a `pp` step

Phase = tuple[Fraction, Fraction]  # (r, d): the angle r + pi * d, with 0 <= d < 2
_F0 = Fraction(0)
ZERO: Phase = (_F0, _F0)
PI: Phase = (_F0, Fraction(1))
_HALF = Fraction(1, 2)
_NO_EDGES: dict[int, int] = {}

#: The rules and their number of arguments: of format 1.2 (section 32), and with `pp` of format 1.3 (section 40).
RULES_1_2 = {"id": 1, "lc": 1, "pivot": 2, "unfuse": 3, "gf": 2, "neg": 1, "copy": 1}
RULES = dict(RULES_1_2, pp=1)


class BadStep(Exception):
    """A step names a vertex that is not there, or its condition does not hold (``rewrite_step``).
    ``index``: the position of the step in the derivation, when it is known; ``work``: the work charged
    up to that point, when it is known."""

    index: int | None = None
    work: int | None = None


class Malformed(Exception):
    """The evidence is not of the form of section 33 (``malformed``)."""


class UnknownRule(Exception):
    """A step names a rule that section 32 does not have (``unsupported``, ``rewrite_rule``)."""


class Over(Exception):
    """A limit of section 34 is exceeded (``unsupported``, ``resource_limit``). ``index``: the position of
    the step at which the replay stopped, when it stopped at a step; ``work``: the work charged, with the
    charge that went over the budget."""

    index: int | None = None
    work: int | None = None


def _zero(p: Phase) -> bool:
    return p[1] == 0 and p[0] == 0


def _pauli(p: Phase) -> bool:
    return p[0] == 0 and p[1].denominator == 1


def _proper_clifford(p: Phase) -> bool:
    return p[0] == 0 and p[1].denominator == 2


class Diagram:
    """A graph-like ZX diagram with ``n`` inputs (vertices ``0..n-1``) and ``n`` outputs (``n..2n-1``).

    ``phase[v]``: the phase of spider ``v``. ``adj[v]``: its spider neighbours (Hadamard edges).
    ``ends[v]``: its boundary neighbours with the edge type (0 plain, 1 Hadamard); the key is absent
    for a spider without one. ``bnd[b]``: the single edge ``(vertex, type)`` of boundary ``b``.
    ``next``: the id the next new vertex gets. ``work``: the work charged so far (section 34).
    ``size``: the number of edges, kept up to date by every change.
    """

    __slots__ = ("n", "next", "phase", "adj", "ends", "bnd", "work", "budget", "size")

    def __init__(self, n: int) -> None:
        self.n = n
        self.next = 2 * n
        self.phase: dict[int, Phase] = {}
        self.adj: dict[int, set[int]] = {}
        self.ends: dict[int, dict[int, int]] = {}
        self.bnd: list[tuple[int, int]] = [(-1, 0)] * (2 * n)
        self.work = 0
        self.budget = WORK_BUDGET
        self.size = 0

    # ---- reading

    def degree(self, v: int) -> int:
        return len(self.adj[v]) + len(self.ends.get(v, _NO_EDGES))

    def interior(self, v: int) -> bool:
        return not self.ends.get(v)

    def is_identity(self) -> bool:
        """No spider is left and input ``q`` is joined to output ``n + q`` by a plain edge, for every ``q``."""
        n = self.n
        return not self.phase and all(self.bnd[q] == (n + q, 0) for q in range(n))

    def edges(self) -> list[tuple[int, int, int]]:
        """Every edge once, as ``(smaller vertex, larger vertex, type)``, sorted."""
        out = [(v, w, 1) for v, ws in self.adj.items() for w in ws if v < w]
        out += [(b, v, t) for b, (v, t) in enumerate(self.bnd) if b < v]
        return sorted(out)

    def copy(self) -> "Diagram":
        other = Diagram(self.n)
        other.next, other.work, other.budget, other.size = self.next, self.work, self.budget, self.size
        other.phase = dict(self.phase)
        other.adj = {v: set(ws) for v, ws in self.adj.items()}
        other.ends = {v: dict(bs) for v, bs in self.ends.items()}
        other.bnd = list(self.bnd)
        return other

    # ---- primitive changes (no conditions checked)

    def _charge(self, units: int) -> None:
        self.work += units
        if self.work > self.budget:
            raise Over(f"the work of the rewrite proof is above {self.budget}")

    def _new(self, phase: Phase = ZERO) -> int:
        v = self.next
        self.next = v + 1
        self.phase[v] = phase
        self.adj[v] = set()
        return v

    def _add(self, v: int, p: Phase) -> None:
        r, d = self.phase[v]
        if p[1]:
            d = d + p[1]
            if d.numerator >= 2 * d.denominator:
                d -= 2
        self.phase[v] = (r + p[0] if p[0] else r, d)

    def _room(self, after: int) -> None:
        """A step that would leave the diagram with ``after`` edges is not applied when that is above the
        limit (section 34)."""
        if after > MAX_EDGES:
            raise Over(f"a diagram of the rewrite proof has more than {MAX_EDGES} edges")

    def _toggle(self, a: int, b: int) -> None:
        mine = self.adj[a]
        if b in mine:
            mine.remove(b)
            self.adj[b].remove(a)
            self.size -= 1
        else:
            mine.add(b)
            self.adj[b].add(a)
            self.size += 1

    def _attach(self, b: int, v: int, kind: int) -> None:
        """A new edge: boundary ``b`` to ``v`` (a spider or a boundary) with type ``kind``."""
        self.bnd[b] = (v, kind)
        if v >= 2 * self.n:
            self.ends.setdefault(v, {})[b] = kind
        self.size += 1

    def _detach(self, b: int, v: int) -> None:
        """The edge between boundary ``b`` and spider ``v`` is removed (``bnd[b]`` is set by the caller)."""
        mine = self.ends[v]
        del mine[b]
        if not mine:
            del self.ends[v]
        self.size -= 1

    def _remove(self, v: int) -> None:
        """Remove spider ``v`` and its Hadamard edges (it has no boundary edge any more)."""
        gone = self.adj.pop(v)
        for w in gone:
            self.adj[w].remove(v)
        self.size -= len(gone)
        del self.phase[v]

    def _spider(self, v: Any, what: str = "vertex") -> int:
        if v not in self.phase:
            raise BadStep(f"{what} {v} is not a spider of the diagram")
        return v

    def _leaf(self, g: Any) -> int:
        """The neighbour of spider ``g``, which must have degree 1 and a spider as its neighbour."""
        self._spider(g)
        if len(self.adj[g]) != 1 or g in self.ends:
            raise BadStep(f"vertex {g} is not a spider of degree 1 next to a spider")
        return next(iter(self.adj[g]))

    # ---- the rules (section 32); each checks its condition, charges its work, then rewrites

    def apply(self, step: Sequence[Any]) -> None:
        """Apply one step ``[rule, ...]``; :class:`BadStep` when its condition does not hold."""
        check_form(step)
        getattr(self, "rule_" + step[0])(*step[1:])

    def rule_id(self, v: int) -> None:
        self._spider(v)
        if not _zero(self.phase[v]) or self.degree(v) != 2:
            raise BadStep(f"id: vertex {v} is not a spider of phase 0 and degree 2")
        ends = self.ends.get(v, _NO_EDGES)
        if not ends:
            a, b = sorted(self.adj[v])
            self._charge(1 + self.degree(a) + self.degree(b))
            self._remove(v)
            self._fuse(a, b)
            return
        self._charge(1)
        if len(ends) == 2:
            (b1, t1), (b2, t2) = ends.items()
            del self.ends[v]
            self._remove(v)
            self.bnd[b1] = (b2, t1 ^ t2)
            self.bnd[b2] = (b1, t1 ^ t2)
            self.size -= 1  # two edges for one
            return
        (b, t), = ends.items()
        w = next(iter(self.adj[v]))
        del self.ends[v]
        self.size -= 1
        self._remove(v)
        self._attach(b, w, t ^ 1)

    def _fuse(self, a: int, b: int) -> None:
        """Spider ``b`` is merged into spider ``a``."""
        self._add(a, self.phase[b])
        others = self.adj[b]
        if a in others:
            self._add(a, PI)
        moved = self.ends.pop(b, _NO_EDGES)
        self.size -= len(moved)
        for b_end, kind in moved.items():
            self._attach(b_end, a, kind)
        self._remove(b)
        for w in others:
            if w != a:
                self._toggle(a, w)

    def rule_lc(self, u: int) -> None:
        self._spider(u)
        p = self.phase[u]
        if not _proper_clifford(p) or u in self.ends:
            raise BadStep(f"lc: vertex {u} is not a spider of phase +-pi/2 whose neighbours are all spiders")
        around = sorted(self.adj[u])
        d = len(around)
        self._charge(1 + d + d * (d - 1) // 2)
        adj = self.adj
        ring = set(around)
        most = self.size - d + d * (d - 1) // 2  # the edges after the step, if no pair is joined now
        if most > MAX_EDGES:
            self._room(most - sum(len(adj[a] & ring) for a in around))  # a joined pair: two edges fewer
        back = (_F0, 2 - p[1])
        self._remove(u)
        change = 0
        for a in around:  # every pair of neighbours is toggled: once from each side
            self._add(a, back)
            mine = adj[a]
            change -= len(mine)
            mine ^= ring
            mine.remove(a)
            change += len(mine)
        self.size += change // 2

    def rule_pivot(self, u: int, v: int) -> None:
        self._spider(u)
        self._spider(v)
        pu, pv = self.phase[u], self.phase[v]
        if (v not in self.adj[u] or not _pauli(pu) or not _pauli(pv) or u in self.ends or v in self.ends):
            raise BadStep(f"pivot: {u} and {v} are not adjacent spiders of phase 0 or pi whose neighbours are all "
                          "spiders")
        nu, nv = self.adj[u], self.adj[v]
        common = nu & nv
        only_u = sorted(nu - common - {v})
        only_v = sorted(nv - common - {u})
        shared = sorted(common)
        ka, kb, kc = len(only_u), len(only_v), len(shared)
        pairs = ka * kb + ka * kc + kb * kc
        self._charge(1 + len(nu) + len(nv) + pairs)
        adj = self.adj
        sa, sb, sc = set(only_u), set(only_v), set(shared)
        most = self.size - len(nu) - len(nv) + 1 + pairs  # the edges after the step, if no pair is joined now
        if most > MAX_EDGES:
            joined = (sum(len(adj[a] & sb) + len(adj[a] & sc) for a in only_u)
                      + sum(len(adj[b] & sc) for b in only_v))
            self._room(most - 2 * joined)
        self._remove(u)
        self._remove(v)
        both = (_F0, (pu[1] + pv[1] + 1) % 2)
        for a in only_u:
            self._add(a, pv)
        for b in only_v:
            self._add(b, pu)
        for c in shared:
            self._add(c, both)
        change = 0
        for group, other in ((only_u, sb | sc), (only_v, sa | sc), (shared, sa | sb)):
            for a in group:  # every pair across two of the three sets is toggled: once from each side
                mine = adj[a]
                change -= len(mine)
                mine ^= other
                change += len(mine)
        self.size += change // 2

    def rule_unfuse(self, v: int, moved: Sequence[int], flag: int) -> None:
        self._spider(v)
        near, ends = self.adj[v], self.ends.get(v, _NO_EDGES)
        for s in moved:
            if s not in near and s not in ends:
                raise BadStep(f"unfuse: vertex {s} is not a neighbour of {v}")
        self._charge(1 + len(moved))
        if len(self.phase) + 2 > MAX_SPIDERS:
            raise Over(f"a diagram of the rewrite proof has more than {MAX_SPIDERS} spiders")
        self._room(self.size + 2)
        x = self._new()
        w = self._new(self.phase[v] if flag else ZERO)
        if flag:
            self.phase[v] = ZERO
        for s in moved:
            if s in near:
                self._toggle(v, s)
                self._toggle(w, s)
            else:
                kind = ends[s]
                self._detach(s, v)
                self._attach(s, w, kind)
        self._toggle(v, x)
        self._toggle(x, w)

    def rule_gf(self, g1: int, g2: int) -> None:
        h1, h2 = self._leaf(g1), self._leaf(g2)
        if (g1 == g2 or h1 == h2 or not _zero(self.phase[h1]) or not _zero(self.phase[h2]) or h1 in self.ends
                or h2 in self.ends or self.adj[h1] - {g1} != self.adj[h2] - {g2}):
            raise BadStep(f"gf: {g1} and {g2} are not the leaves of two phase gadgets on the same spiders")
        self._charge(1 + len(self.adj[h1]) + len(self.adj[h2]))
        self._add(g1, self.phase[g2])
        self._remove(g2)
        self._remove(h2)

    def rule_neg(self, g: int) -> None:
        h = self._leaf(g)
        if self.phase[h] != PI:
            raise BadStep(f"neg: the neighbour of {g} does not have phase pi")
        self._charge(1)
        r, d = self.phase[g]
        self.phase[h] = ZERO
        self.phase[g] = (-r, (2 - d) % 2)

    def rule_copy(self, g: int) -> None:
        h = self._leaf(g)
        p = self.phase[g]
        if not _pauli(p) or h in self.ends:
            raise BadStep(f"copy: {g} does not have phase 0 or pi, or its neighbour has a boundary neighbour")
        self._charge(1 + len(self.adj[h]))
        self._remove(g)
        around = self.adj[h]
        if p[1]:
            for w in around:
                self._add(w, PI)
        self._remove(h)

    def rule_pp(self, entries: Sequence[Sequence[int]]) -> None:
        """Section 40: the leaves ``g`` of phase gadgets get the new phases ``pi * m / 2^k`` (their part in
        radians stays), when the phase polynomial of the gadgets does not change as a function of the bits
        of their spiders."""
        phase, adj, ends = self.phase, self.adj, self.ends
        hubs: list[int] = []
        seen: set[int] = set()
        for g, _, _ in entries:  # the first part of the condition
            h = self._leaf(g)
            if h in ends or not _zero(phase[h]) or h in seen:
                raise BadStep(f"pp: {g} is not the leaf of a phase gadget whose hub has phase 0 and spiders as "
                              "neighbours, or two leaves have the same hub")
            seen.add(h)
            hubs.append(h)
        for h in hubs:
            if not seen.isdisjoint(adj[h]):
                raise BadStep("pp: two hubs are joined by an edge")
        # ---- the differences, and the number of terms
        deltas: list[tuple[int, int]] = []  # (m, k) of the difference m / 2^k in lowest terms, (0, 0) for none
        terms = 0
        top = 0
        for (g, m, k), h in zip(entries, hubs):
            delta = (phase[g][1] - Fraction(m, 1 << k)) % 2
            if not delta:
                deltas.append((0, 0))
                continue
            exponent = delta.denominator.bit_length() - 1
            deltas.append((delta.numerator, exponent))
            top = max(top, exponent)
            if terms <= MAX_TERMS:
                terms += pp_terms(len(adj[h]) - 1, exponent)
        if terms > MAX_TERMS:
            raise Over(f"a pp step has more than {MAX_TERMS} terms")
        self._charge(1 + sum(len(adj[h]) for h in hubs) + terms)
        # ---- the second part of the condition: every coefficient is an even integer. The sets are taken by
        # their smallest spider, so that only the sums of the sets of one spider are held at a time; a sum
        # is kept times 2^top, as an integer.
        within: dict[int, list[tuple[list[int], int, int, int]]] = {}
        for (g, _, _), h, (m, exponent) in zip(entries, hubs, deltas):
            if m:
                around = sorted(adj[h] - {g})
                for position, v in enumerate(around):
                    within.setdefault(v, []).append((around, position, m, exponent))
        modulus = 2 << top
        for parts in within.values():
            sums: dict[tuple[int, ...], int] = {}
            for around, position, m, exponent in parts:
                later = len(around) - position - 1
                sums[()] = sums.get((), 0) + (m << (top - exponent))  # the set of this spider alone
                rest: list[int] | None = None
                for size in range(2, min(later, exponent) + 2):
                    if rest is None:
                        rest = around[position + 1:]
                    value = (-m if size % 2 == 0 else m) << (size - 1 - exponent + top)
                    for part in combinations(rest, size - 1):
                        sums[part] = sums.get(part, 0) + value
            for value in sums.values():
                if value % modulus:
                    raise BadStep("pp: the phases of the gadgets change as a function of the bits of their "
                                  "spiders (the coefficient of a product of spiders is not an even integer)")
        for g, m, k in entries:
            phase[g] = (phase[g][0], Fraction(m, 1 << k))


def pp_terms(width: int, exponent: int) -> int:
    """The number of non-empty sets of at most ``exponent + 1`` of ``width`` spiders (section 40), or some
    number above :data:`MAX_TERMS` when it is above that."""
    total, binomial = 0, 1
    for size in range(1, min(width, exponent + 1) + 1):
        binomial = binomial * (width - size + 1) // size
        total += binomial
        if total > MAX_TERMS:
            break
    return total


def _is_id(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < 2**53


def _is_step(step: Any) -> bool:
    return isinstance(step, (list, tuple)) and bool(step) and isinstance(step[0], str)


def _is_entry(entry: Any) -> bool:
    """An entry ``[g, m, k]`` of a `pp` step: a vertex number and the phase ``pi * m / 2^k`` in lowest terms,
    ``0 <= m < 2^(k+1)``."""
    if not isinstance(entry, (list, tuple)) or len(entry) != 3 or not _is_id(entry[0]):
        return False
    m, k = entry[1], entry[2]
    if isinstance(m, bool) or isinstance(k, bool) or not isinstance(m, int) or not isinstance(k, int):
        return False
    return 0 <= k <= MAX_PP_K and 0 <= m < 2 << k and (k == 0 or m % 2 == 1)


def check_form(step: Any, rules: dict[str, int] = RULES) -> None:
    """The form of one step (sections 33 and 41): :class:`Malformed`, or :class:`UnknownRule` for a rule name
    that is not among ``rules``."""
    if not _is_step(step):
        raise Malformed("a step is a list that starts with the name of a rule")
    name = step[0]
    if name not in rules:
        raise UnknownRule(f"unknown rewrite rule {name[:40]!r}")
    if len(step) != 1 + rules[name]:
        raise Malformed(f"rule '{name}' takes {rules[name]} argument(s)")
    args = step[1:]
    if name == "pp":
        entries = args[0]
        if (not isinstance(entries, (list, tuple)) or not all(_is_entry(entry) for entry in entries)
                or any(x[0] >= y[0] for x, y in zip(entries, entries[1:]))):
            raise Malformed("pp takes a list of entries [g, m, k], strictly ascending in g, with m / 2^k in lowest "
                            "terms, 0 <= m < 2^(k+1) and k at most 29")
    elif name == "unfuse":
        moved, flag = args[1], args[2]
        if (not _is_id(args[0]) or not isinstance(moved, (list, tuple)) or not all(_is_id(s) for s in moved)
                or any(x >= y for x, y in zip(moved, moved[1:])) or isinstance(flag, bool) or flag not in (0, 1)):
            raise Malformed("unfuse takes a vertex, a strictly ascending list of vertices and 0 or 1")
    elif not all(_is_id(v) for v in args):
        raise Malformed(f"the arguments of '{name}' are vertex numbers")


# --------------------------------------------------------------------------- translation (section 31)

_FIXED = {"z": Fraction(1), "s": _HALF, "sdg": -_HALF, "t": Fraction(1, 4), "tdg": Fraction(-1, 4)}
_QUARTER_TURN = (_F0, _HALF)
_BACK_QUARTER = (_F0, -_HALF)
_EIGHTH = (_F0, Fraction(1, 4))
_BACK_EIGHTH = (_F0, Fraction(-1, 4))
_PI_RAW = (_F0, Fraction(1))


def _times(angle: Phase, factor: Fraction) -> Phase:
    return angle[0] * factor, angle[1] * factor


class _Builder:
    """The state of the translation: per wire, the vertex it ends in and whether a Hadamard is pending."""

    def __init__(self, n: int) -> None:
        self.d = Diagram(n)
        self.end = list(range(n))
        self.had = [0] * n
        self.spiders = 0

    # ---- primitives

    def spider(self, q: int) -> int:
        d = self.d
        v = self.end[q]
        if v >= 2 * d.n and not self.had[q]:
            return v
        self.spiders += 1
        if self.spiders > MAX_SPIDERS:
            raise Over(f"a diagram of the rewrite proof has more than {MAX_SPIDERS} spiders")
        new = d._new()
        if v < 2 * d.n:
            d._attach(v, new, self.had[q])
        else:
            d._toggle(v, new)
        self.end[q], self.had[q] = new, 0
        return new

    def h(self, q: int) -> None:
        self.d._charge(1)
        self.had[q] ^= 1

    def z(self, alpha: Phase, q: int) -> None:
        self.d._charge(1)
        v = self.spider(q)
        self.d._add(v, (alpha[0], alpha[1] % 2))
        self.d._room(self.d.size)

    def cz(self, p: int, q: int) -> None:
        self.d._charge(1)
        u = self.spider(p)
        v = self.spider(q)
        self.d._toggle(u, v)
        self.d._room(self.d.size)

    def swap(self, p: int, q: int) -> None:
        self.d._charge(1)
        self.end[p], self.end[q] = self.end[q], self.end[p]
        self.had[p], self.had[q] = self.had[q], self.had[p]

    def gadget(self, beta: Phase, wires: Sequence[int]) -> None:
        if len(wires) == 1:
            self.z(beta, wires[0])
            return
        d = self.d
        d._charge(len(wires) + 2)
        legs = [self.spider(q) for q in wires]
        self.spiders += 2
        if self.spiders > MAX_SPIDERS:
            raise Over(f"a diagram of the rewrite proof has more than {MAX_SPIDERS} spiders")
        hub = d._new()
        leaf = d._new((beta[0], beta[1] % 2))
        d._toggle(hub, leaf)
        for v in legs:
            d._toggle(hub, v)
        d._room(d.size)

    # ---- derived

    def cx(self, c: int, t: int) -> None:
        self.h(t)
        self.cz(c, t)
        self.h(t)

    def phase(self, alpha: Phase, wires: Sequence[int]) -> None:
        """The phase ``alpha`` on the basis states in which every wire of ``wires`` (ascending) is 1."""
        m = len(wires)
        if m > MAX_FACTORS:
            raise GateSet(f"a controlled gate acts on more than {MAX_FACTORS} qubits")
        scale = Fraction(1, 2 ** (m - 1))
        for mask in range(1, 2**m):
            part = [wires[i] for i in range(m) if mask >> i & 1]
            self.gadget(_times(alpha, scale if len(part) % 2 else -scale), part)

    def finish(self) -> Diagram:
        d = self.d
        n = d.n
        for q in range(n):
            d._attach(n + q, self.end[q], self.had[q])
            if self.end[q] < n:
                d.bnd[self.end[q]] = (n + q, self.had[q])
        d._room(d.size)
        return d

    # ---- gates

    def gate(self, gate: dict[str, Any]) -> None:
        name, q = gate["g"], list(gate["q"])
        controls = [(int(c), int(v)) for c, v in gate.get("c", ())]
        angles = [_prove.angle_parts(a) for a in gate.get("a", ())]
        if name not in _TARGETS or len(q) != _TARGETS[name] or len(angles) != _ANGLES.get(name, 0):
            raise GateSet(f"gate '{name}' is not in the gate set of a rewrite proof")
        opened = [c for c, value in controls if not value]
        for c in opened:
            self.h(c)
            self.z(_PI_RAW, c)
            self.h(c)
        self.body(name, q, angles, sorted(c for c, _ in controls))
        for c in opened:
            self.h(c)
            self.z(_PI_RAW, c)
            self.h(c)

    def body(self, name: str, q: list[int], a: list[Phase], k: list[int]) -> None:
        """Gate ``name`` on ``q`` with angles ``a`` under the controls ``k`` (all with value 1)."""
        if name == "gphase":
            if k:
                self.phase(a[0], k)
            return
        t = q[0]
        if name in _FIXED or name == "p":
            alpha = a[0] if name == "p" else (_F0, _FIXED[name])
            if not k:
                self.z(alpha, t)
            elif name == "z" and len(k) == 1:
                self.cz(k[0], t)
            else:
                self.phase(alpha, sorted(k + [t]))
        elif name == "rz":
            if not k:
                self.z(a[0], t)
            else:
                self.phase(a[0], sorted(k + [t]))
                self.phase(_times(a[0], -_HALF), k)
        elif name == "rzz":
            if not k:
                self.gadget(a[0], sorted(q))
            else:
                self.cx(q[0], q[1])
                self.phase(a[0], sorted(k + [q[1]]))
                self.cx(q[0], q[1])
                self.phase(_times(a[0], -_HALF), k)
        elif name == "h":
            if not k:
                self.h(t)
            else:
                self.body("ry", q, [_BACK_EIGHTH], [])
                self.body("z", q, [], k)
                self.body("ry", q, [_EIGHTH], [])
        elif name in ("x", "sx", "sxdg", "rx"):
            inner = {"x": "z", "sx": "s", "sxdg": "sdg", "rx": "rz"}[name]
            self.h(t)
            self.body(inner, q, a, k)
            self.h(t)
        elif name in ("y", "ry"):
            self.z(_BACK_QUARTER, t)
            self.body("x" if name == "y" else "rx", q, a, k)
            self.z(_QUARTER_TURN, t)
        elif name == "r":
            self.z(_times(a[1], Fraction(-1)), t)
            self.body("rx", q, a[:1], k)
            self.z(a[1], t)
        elif name == "u":
            self.body("p", q, [a[2]], k)
            self.body("ry", q, [a[0]], k)
            self.body("p", q, [a[1]], k)
        elif name == "swap":
            if not k:
                self.swap(q[0], q[1])
            else:
                self.cx(q[1], q[0])
                self.body("x", [q[1]], [], sorted(k + [q[0]]))
                self.cx(q[1], q[0])
        elif name == "iswap":
            self.body("swap", q, [], k)
            self.body("s", [q[0]], [], k)
            self.body("s", [q[1]], [], k)
            self.body("z", [q[1]], [], sorted(k + [q[0]]))
        else:  # pragma: no cover - every name of _TARGETS is handled above
            raise GateSet(f"gate '{name}' is not in the gate set of a rewrite proof")


_TARGETS = {"x": 1, "y": 1, "z": 1, "h": 1, "s": 1, "sdg": 1, "t": 1, "tdg": 1, "sx": 1, "sxdg": 1, "swap": 2,
            "iswap": 2, "p": 1, "rz": 1, "rx": 1, "ry": 1, "rzz": 2, "r": 1, "u": 1, "gphase": 0}
_ANGLES = {"p": 1, "rz": 1, "rx": 1, "ry": 1, "rzz": 1, "r": 2, "u": 3, "gphase": 1}


def factors(gate: dict[str, Any]) -> int:
    """The largest number of wires of a phase product that the translation of ``gate`` makes (section 31):
    above :data:`MAX_FACTORS` the gate is outside the gate set."""
    controls = len(gate.get("c", ()))
    return controls + {"gphase": 0, "swap": 2, "iswap": 2}.get(gate["g"], 1)


def check_gate_set(gates: Iterable[dict[str, Any]]) -> None:
    """:class:`GateSet` when a gate of the list is outside the gate set (section 31.3). This is decided for
    the whole list before anything is translated or charged (section 33, point 5)."""
    for gate in gates:
        name = gate["g"]
        if (name not in _TARGETS or len(gate["q"]) != _TARGETS[name]
                or len(gate.get("a", ())) != _ANGLES.get(name, 0)):
            raise GateSet(f"gate '{name}' is not in the gate set of a rewrite proof")
        if factors(gate) > MAX_FACTORS:
            raise GateSet(f"gate '{name}' with {len(gate.get('c', ()))} control(s) needs a phase product of more "
                          f"than {MAX_FACTORS} wires")


def translate(n: int, gates: Iterable[dict[str, Any]], budget: int = WORK_BUDGET) -> Diagram:
    """The diagram of a gate list on ``n`` wires (section 31). :class:`GateSet` for a gate outside the gate
    set, decided for the whole list first; :class:`Over` beyond the limits, with the work charged up to
    there. The work of the translation is charged to the diagram."""
    gates = list(gates)
    check_gate_set(gates)
    builder = _Builder(n)
    builder.d.budget = budget
    try:
        builder.d._charge(2 * n)
        for gate in gates:
            builder.gate(gate)
        return builder.finish()
    except Over as exc:
        exc.work = builder.d.work
        raise


def composed(ga: Sequence[dict[str, Any]], gb: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The gate list "``a``, then the inverse of ``b``" (the inverse as in section 20.4)."""
    out = list(ga)
    for gate in reversed(gb):
        out.extend(_prove.inverse(gate))
    return out


# --------------------------------------------------------------------------- the check (section 33)


def uses_pp(evidence: Any) -> bool:
    """Whether a file uses the feature ``zx-pp`` (section 39.1): its evidence is an object of type
    ``zx-rewrite`` whose ``steps`` is a list with an element that is a list with the string ``pp`` first."""
    if not isinstance(evidence, dict):
        return False
    kind, steps = evidence.get("type"), evidence.get("steps")
    if not isinstance(kind, str) or kind != "zx-rewrite" or not isinstance(steps, list):
        return False
    return any(isinstance(step, list) and step and isinstance(step[0], str) and step[0] == "pp" for step in steps)


def check_steps(steps: Any, rules: dict[str, int] = RULES) -> None:
    """The form of a derivation (section 33, point 2), in the order of that section: ``steps`` is a list
    (:class:`Malformed`) of at most ``MAX_STEPS`` steps (:class:`Over`), each a list that starts with a string
    (:class:`Malformed`); a rule that is not among ``rules`` (:class:`UnknownRule`): :data:`RULES_1_2` for a
    file of minor version 2, :data:`RULES` from minor version 3 on (section 41); then the arguments of every
    step (:class:`Malformed`)."""
    if not isinstance(steps, list):
        raise Malformed("steps is a list")
    if len(steps) > MAX_STEPS:
        raise Over(f"more than {MAX_STEPS} steps")
    if not all(_is_step(step) for step in steps):
        raise Malformed("a step is a list that starts with the name of a rule")
    for step in steps:
        if step[0] not in rules:
            raise UnknownRule(f"unknown rewrite rule {step[0][:40]!r}")
    for step in steps:
        check_form(step, rules)


def replay(n: int, ga: Sequence[dict[str, Any]], gb: Sequence[dict[str, Any]], steps: Any,
           budget: int = WORK_BUDGET, rules: dict[str, int] = RULES) -> tuple[bool, Diagram]:
    """Replay the derivation ``steps`` on the diagram of "``a``, then the inverse of ``b``".

    Returns ``(the final diagram is the identity, the diagram)``. Raises :class:`GateSet`, :class:`Malformed`,
    :class:`UnknownRule`, :class:`BadStep` or :class:`Over` as section 33 says; a :class:`BadStep` and an
    :class:`Over` of the replay carry the index of the step and the work charged."""
    check_steps(steps, rules)
    diagram = translate(n, composed(ga, gb), budget)
    for index, step in enumerate(steps):
        try:
            getattr(diagram, "rule_" + step[0])(*step[1:])
        except (BadStep, Over) as exc:
            exc.index = index
            exc.work = diagram.work
            raise
    return diagram.is_identity(), diagram
