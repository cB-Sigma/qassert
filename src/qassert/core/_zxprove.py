"""The search for a ZX rewrite proof (qucert 1.2 and 1.3, evidence ``zx-rewrite``).

:func:`prove` builds the diagram of "circuit ``a``, then the inverse of
circuit ``b``" with :func:`qassert.core._zx.translate` and simplifies it with
the rules of ``docs/certificates.md`` section 32 until it is the identity or
nothing applies. The strategy is the graph-like simplification of Duncan,
Kissinger, Perdrix and van de Wetering (local complementation and pivoting on
interior Clifford spiders) with the phase-gadget steps of Kissinger and van de
Wetering (a pivot that turns a non-Clifford phase into a gadget, fusion of
gadgets on the same spiders), in the order PyZX's ``full_reduce`` applies
them. PyZX is not used.

Where those rules stop at a diagram that is not the identity, the search goes
on with the rule ``pp`` of format 1.3 (section 40, phase-polynomial
rewriting): the gadgets that are left get other phases with the same phase
polynomial, as few of them different from 0 as a linear system modulo a power
of two finds (:meth:`Search.phase_polynomial`), and the seven rules take it
from there. A derivation that the seven rules find alone is not changed by
this, and is a 1.2 certificate.

Every change to the diagram goes through the rule methods of
:class:`qassert.core._zx.Diagram`, which check the condition of the rule
first, so a step is recorded only if it is one a checker accepts; and the
derivation that is returned has been replayed from the gate lists by
:func:`qassert.core._zx.replay`, which is the check a certificate checker
makes.

The search is a heuristic. It never proves a difference: when the diagram does
not become the identity, nothing is known about the circuits.
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from typing import Any, Sequence

from qassert.core import _zx

__all__ = ["PP_ROUNDS", "SOLVE_CELLS", "Search", "prove"]

#: How often one search turns to the rule `pp` (each time, no other rule applies).
PP_ROUNDS = 64
#: The largest linear system (rows times unknowns) that the search solves for one `pp` step.
SOLVE_CELLS = 2**22


class _Stop(Exception):
    """The search is over its limit of steps."""


class _Spent(Exception):
    """The next step of the search would take it over its work limit."""


class Search:
    """A diagram being simplified, and the steps taken so far."""

    def __init__(self, diagram: _zx.Diagram, max_steps: int = _zx.MAX_STEPS) -> None:
        self.d = diagram
        self.steps: list[list[Any]] = []
        self.max_steps = max_steps

    def _note(self, step: list[Any]) -> None:
        if len(self.steps) >= self.max_steps:
            raise _Stop()
        self.steps.append(step)

    # ---- single steps

    def id(self, v: int) -> None:
        self.d.rule_id(v)
        self._note(["id", v])

    def lc(self, u: int) -> None:
        self.d.rule_lc(u)
        self._note(["lc", u])

    def pivot(self, u: int, v: int) -> None:
        self.d.rule_pivot(u, v)
        self._note(["pivot", u, v])

    def unfuse(self, v: int, moved: list[int], flag: int) -> tuple[int, int]:
        x = self.d.next
        self.d.rule_unfuse(v, moved, flag)
        self._note(["unfuse", v, moved, flag])
        return x, x + 1

    def gf(self, g1: int, g2: int) -> None:
        self.d.rule_gf(g1, g2)
        self._note(["gf", g1, g2])

    def neg(self, g: int) -> None:
        self.d.rule_neg(g)
        self._note(["neg", g])

    def copy(self, g: int) -> None:
        self.d.rule_copy(g)
        self._note(["copy", g])

    def pp(self, entries: list[list[int]]) -> None:
        self.d.rule_pp(entries)
        self._note(["pp", entries])

    # ---- passes; each returns whether it changed the diagram

    def interior_clifford(self) -> bool:
        """Identity removal, local complementation and pivoting on interior spiders, until none applies."""
        d = self.d
        phase, adj, ends = d.phase, d.adj, d.ends
        queue = sorted(phase, reverse=True)
        queued = set(queue)
        changed = False
        while queue:
            v = queue.pop()
            queued.discard(v)
            p = phase.get(v)
            if p is None or p[0] != 0:
                continue
            den = p[1].denominator
            if den > 2:
                continue
            touched: set[int] | None = None
            if den == 1 and p[1] == 0 and d.degree(v) == 2:
                touched = set(adj[v])
                for w in adj[v]:
                    touched |= adj[w]
                self.id(v)
            elif v in ends:
                continue
            elif den == 2:
                touched = set(adj[v])
                self.lc(v)
            else:
                for u in sorted(adj[v]):
                    q = phase[u]
                    if q[0] == 0 and q[1].denominator == 1 and u not in ends:
                        touched = adj[v] | adj[u]
                        self.pivot(v, u)
                        break
            if touched is None:
                continue
            changed = True
            for w in sorted(touched, reverse=True):
                if w in phase and w not in queued:
                    queued.add(w)
                    queue.append(w)
        return changed

    def _is_hub(self, v: int) -> bool:
        d = self.d
        return any(len(d.adj[w]) == 1 and w not in d.ends for w in d.adj[v])

    def pivot_gadget(self) -> bool:
        """An interior spider of phase 0 or pi next to an interior spider with another phase: that phase is
        moved to a gadget, and the pivot removes both spiders."""
        d = self.d
        phase, adj, ends = d.phase, d.adj, d.ends
        changed = False
        for v in sorted(phase):
            p = phase.get(v)
            if p is None or p[0] != 0 or p[1].denominator != 1 or v in ends or self._is_hub(v):
                continue
            for w in sorted(adj[v]):
                q = phase[w]
                if (q[0] != 0 or q[1].denominator != 1) and w not in ends and len(adj[w]) > 1:
                    self.unfuse(w, [], 1)
                    self.pivot(v, w)
                    changed = True
                    break
        return changed

    def boundary_pivot(self) -> bool:
        """An interior spider of phase 0 or pi next to a spider with one boundary neighbour: the pivot makes
        the interior spider's place a boundary spider and removes one vertex."""
        d = self.d
        phase, adj, ends = d.phase, d.adj, d.ends
        changed = False
        for v in sorted(phase):
            p = phase.get(v)
            if p is None or p[0] != 0 or p[1].denominator != 1 or v in ends:
                continue
            chosen = None
            for w in sorted(adj[v]):
                if len(adj[w]) == 1 and w not in ends:  # v is the hub of a gadget
                    chosen = None
                    break
                if len(ends.get(w, ())) != 1:
                    continue
                q = phase[w]
                if chosen is None or (q[0] == 0 and q[1].denominator == 2
                                      and not (phase[chosen][0] == 0 and phase[chosen][1].denominator == 2)):
                    chosen = w
            if chosen is None:
                continue
            w = chosen
            q = phase[w]
            if q[0] != 0 or q[1].denominator != 1:
                self.unfuse(w, [], 1)
            (b,) = ends[w]
            _, outer = self.unfuse(w, [b], 0)
            self.pivot(v, w)
            self.id(outer)
            changed = True
        return changed

    def gadgets(self) -> bool:
        """Leaves: a hub of phase pi is made 0, gadgets on the same spiders are fused, a leaf of phase 0 or
        pi is copied through its neighbour."""
        d = self.d
        phase, adj, ends = d.phase, d.adj, d.ends
        changed = False
        groups: dict[frozenset[int], int] = {}
        for g in sorted(phase):
            if g not in phase or len(adj[g]) != 1 or g in ends:
                continue
            (h,) = adj[g]
            if len(adj[h]) == 1 and h not in ends and h < g:
                continue  # two spiders joined to each other only: handled from the smaller one
            if phase[h] == _zx.PI:
                self.neg(g)
                changed = True
            p = phase[g]
            if h in ends:
                continue
            if p[0] == 0 and p[1].denominator == 1:
                self.copy(g)
                changed = True
                continue
            if phase[h] != _zx.ZERO:
                continue
            key = frozenset(adj[h] - {g})
            first = groups.get(key)
            if first is None or first not in phase:
                groups[key] = g
                continue
            self.gf(first, g)
            changed = True
            p = phase[first]
            if p[0] == 0 and p[1].denominator == 1:
                self.copy(first)
                del groups[key]
        return changed

    def phase_polynomial(self) -> bool:
        """The rule `pp` (format 1.3, section 40), for the gadgets that the other rules leave. The gadgets
        are taken in groups that share no spider. The phase polynomial of a group, as a function of the bits
        of its spiders, is written again with as few of the gadgets as this finds (:meth:`_rephase`): one
        `pp` step gives every gadget its new phase. The phase of a spider is changed through a gadget on
        that spider alone, which `unfuse` makes before the step and `id` removes after it. What is left is
        for the other rules: `copy` for a leaf of phase 0, `lc` for one of phase pi/2."""
        d = self.d
        changed = False
        for group in self._gadget_groups():
            plan = self._rephase(group)
            if plan is None:
                continue
            entries, shifts = plan
            made = []
            for v, shift in sorted(shifts.items()):
                x, w = self.unfuse(v, [], 1)
                new = (d.phase[w][1] + shift) % 2
                entries.append([w, new.numerator, new.denominator.bit_length() - 1])
                made.append(x)
            self.pp(sorted(entries))
            for x in made:
                self.id(x)
            changed = True
        return changed

    def _gadget_groups(self) -> list[list[tuple[int, int, tuple[int, ...]]]]:
        """The gadgets ``(leaf, hub, spiders)`` that `pp` can take, in groups: two gadgets with a common
        spider are in the same group. A group without a phase that is not a multiple of pi/2 is left out."""
        d = self.d
        phase, adj, ends = d.phase, d.adj, d.ends
        found: dict[int, int] = {}  # hub -> leaf
        twice: set[int] = set()
        for g in sorted(phase):
            if len(adj[g]) != 1 or g in ends:
                continue
            (h,) = adj[g]
            if h in ends or phase[h] != _zx.ZERO or len(adj[h]) < 2:
                continue
            if h in found:
                twice.add(h)
            found[h] = g
        hubs = set(found)
        gadgets = [(g, h, tuple(sorted(adj[h] - {g}))) for h, g in sorted(found.items())
                   if h not in twice and hubs.isdisjoint(adj[h])]
        root: dict[int, int] = {}

        def find(v: int) -> int:
            while root.setdefault(v, v) != v:
                root[v] = v = root[root[v]]
            return v

        for _, _, around in gadgets:
            for v in around[1:]:
                root[find(v)] = find(around[0])
        groups: dict[int, list[tuple[int, int, tuple[int, ...]]]] = {}
        for gadget in gadgets:
            groups.setdefault(find(gadget[2][0]), []).append(gadget)
        return [groups[key] for key in sorted(groups)
                if any(phase[g][1].denominator > 2 for g, _, _ in groups[key])]

    def _rephase(self, group: list[tuple[int, int, tuple[int, ...]]]
                 ) -> tuple[list[list[int]], dict[int, Fraction]] | None:
        """New phases for the gadgets of a group with the same phase polynomial: ``(entries, shifts)``, the
        entries ``[leaf, m, k]`` of a `pp` step for the leaves whose phase changes and ``pi * shift`` to add
        to the phase of a spider; None when this finds nothing better, or the step would be too large.

        With ``pi * a_p / 2^K`` the part of the phase of gadget ``p`` that is a multiple of pi, the new
        ``a'`` have the same polynomial exactly when, for every set ``M`` of spiders, the sum of
        ``2^(|M|-1) a_p`` over the gadgets on a set that contains ``M`` is the same modulo ``2^(K+1)``
        (section 21.3). That is a linear system modulo ``2^(K+1)``; the phases of the spiders themselves
        are unknowns as well. It is solved by elimination with the columns in an order of preference: an
        unknown that is not needed is 0. Last, and so 0 when they can be, come the gadgets on a spider on
        which the polynomial does not depend, and before them the gadgets on larger sets."""
        d = self.d
        phase = d.phase
        top = max(phase[g][1].denominator.bit_length() - 1 for g, _, _ in group)
        bits = top + 1
        modulus = 1 << bits
        terms = 0
        for g, _, around in group:
            terms += _zx.pp_terms(len(around), top) + len(around) + 1
            if terms > _zx.MAX_TERMS or terms * len(group) > SOLVE_CELLS:
                return None
        if d.work + terms > d.budget:  # (about the work of the step; the system is not solved for nothing)
            raise _Spent()
        now = [int(phase[g][1] * (1 << top)) for g, _, _ in group]
        # ---- the sets M, and for each the gadgets over it
        over: dict[tuple[int, ...], list[int]] = {}
        for index, (_, _, around) in enumerate(group):
            for size in range(1, min(len(around), bits) + 1):
                for part in combinations(around, size):
                    over.setdefault(part, []).append(index)
        coefficient = {part: sum(now[i] for i in members) << (len(part) - 1) & (modulus - 1)
                       for part, members in over.items()}
        free = {v for part, value in coefficient.items() if value for v in part}  # the polynomial depends on these
        spiders = sorted({v for _, _, around in group for v in around})
        gadget_order = sorted(range(len(group)), key=lambda i: (not free.issuperset(group[i][2]), len(group[i][2]),
                                                                 group[i][0]))
        # ---- columns: the spiders, then the gadgets in the order of preference, then the right-hand side
        width = 2 * bits + 2
        column = {("v", v): j for j, v in enumerate(spiders)}
        column.update({("g", i): len(spiders) + j for j, i in enumerate(gadget_order)})
        last = len(column)
        field = modulus - 1
        keep = sum(field << (width * j) for j in range(last + 1))
        rows = []
        for part, members in over.items():
            unit = 1 << (len(part) - 1)
            row = coefficient[part] << (width * last)
            for i in members:
                row |= unit << (width * column["g", i])
            if len(part) == 1:
                row |= 1 << (width * column["v", part[0]])
            rows.append(row)
        pivots: list[tuple[int, int, int]] = []
        for j in range(last):
            shift = width * j
            best, low = -1, bits
            for i, row in enumerate(rows):
                x = (row >> shift) & field
                if x:
                    v = (x & -x).bit_length() - 1
                    if v < low:
                        best, low = i, v
                        if v == 0:
                            break
            if best < 0:
                continue
            pivot = rows.pop(best)
            x = (pivot >> shift) & field
            pivot = (pivot * pow(x >> low, -1, modulus)) & keep
            for i, row in enumerate(rows):
                x = (row >> shift) & field
                if x:
                    rows[i] = (row + (modulus - (x >> low)) * pivot) & keep
            pivots.append((j, low, pivot))
            if low:
                extra = (pivot << (bits - low)) & keep
                if extra:
                    rows.append(extra)
        if any(rows):  # pragma: no cover - the phases the gadgets have are a solution
            return None
        solution = [0] * last
        for j, low, pivot in reversed(pivots):
            value = (pivot >> (width * last)) & field
            rest = pivot >> (width * (j + 1))
            for other in range(j + 1, last):
                if solution[other]:
                    value -= (rest & field) * solution[other]
                rest >>= width
            value %= modulus
            if value & ((1 << low) - 1):  # pragma: no cover - see above
                return None
            solution[j] = (value >> low) % (modulus >> low)
        new = [solution[column["g", i]] for i in range(len(group))]

        def cost(values: list[int]) -> tuple[int, int]:
            return (sum(1 for x in values if x), sum(1 for x in values if x % (1 << top - 1 if top else 1)))

        if top < 2 or cost(new) >= cost(now):
            return None
        entries = []
        for (g, _, _), before, after in zip(group, now, new):
            if before != after:
                value = Fraction(after, 1 << top)
                entries.append([g, value.numerator, value.denominator.bit_length() - 1])
        shifts = {v: Fraction(solution[column["v", v]], 1 << top) for v in spiders if solution[column["v", v]]}
        return entries, shifts

    def run(self, pp: bool = False) -> bool:
        """Simplify; True when the diagram has become the identity. With ``pp``, the rule `pp` of format
        1.3 is tried whenever no rule of format 1.2 applies any more."""
        d = self.d
        self.interior_clifford()
        self.pivot_gadget()
        rounds = 0
        while not d.is_identity():
            while True:
                self.interior_clifford()
                if not self.boundary_pivot():
                    break
            fused = self.gadgets()
            self.interior_clifford()
            moved = self.pivot_gadget()
            if not (fused or moved):
                rounds += 1
                if not pp or rounds > PP_ROUNDS or not self.phase_polynomial():
                    break
                self.gadgets()  # (the leaves that got the phase 0 go by `copy`)
        return d.is_identity()


def prove(n: int, ga: Sequence[dict[str, Any]], gb: Sequence[dict[str, Any]], *, budget: int = _zx.WORK_BUDGET,
          max_steps: int = _zx.MAX_STEPS, pp: bool = True) -> tuple[list[list[Any]] | None, dict[str, Any]]:
    """Search for a derivation that proves ``a`` and ``b`` equal up to a global phase.

    Returns ``(steps, info)``: ``steps`` is the derivation, replayed and found to end in the identity, or
    None; ``info`` has ``work`` (section 34), ``spiders`` (of the translated diagram) and, without a
    derivation, ``reason``. Raises :class:`_zx.GateSet` for a gate outside the gate set."""
    info: dict[str, Any] = {"work": 0, "spiders": 0}
    try:
        diagram = _zx.translate(n, _zx.composed(ga, gb), budget)
    except _zx.Over as exc:
        info["reason"] = str(exc)
        return None, info
    info["spiders"] = len(diagram.phase)
    search = Search(diagram, max_steps)
    try:
        done = search.run() or (pp and search.run(pp=True))
    except _zx.Over as exc:
        if diagram.work > budget:
            info["reason"] = f"the search for a derivation went over its work limit of {budget}"
        else:  # a limit on the size of a diagram (section 34): a checker would refuse the derivation
            info["reason"] = f"the search for a derivation stopped at a limit of the format: {exc}"
        return None, info
    except _Spent:
        info["reason"] = f"the search for a derivation went over its work limit of {budget}"
        return None, info
    except _Stop:
        info["reason"] = f"the search for a derivation went over its limit of {max_steps} steps"
        return None, info
    info["steps"] = len(search.steps)
    if not done:
        left = len(diagram.phase)
        info["reason"] = (f"the simplification stopped with {left} spider(s) left and not at the identity: "
                          "no derivation was found (which says nothing about the circuits)")
        return None, info
    try:
        ok, replayed = _zx.replay(n, ga, gb, search.steps, budget)
    except (_zx.BadStep, _zx.Malformed, _zx.UnknownRule, _zx.Over) as exc:  # pragma: no cover - a fault
        info["reason"] = f"internal: the derivation does not replay ({exc})"
        return None, info
    if not ok:  # pragma: no cover - a fault
        info["reason"] = "internal: the replayed derivation does not end in the identity"
        return None, info
    info["work"] = replayed.work
    return search.steps, info
