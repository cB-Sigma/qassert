"""The search for a ZX rewrite proof (qucert 1.2, evidence ``zx-rewrite``).

:func:`prove` builds the diagram of "circuit ``a``, then the inverse of
circuit ``b``" with :func:`qassert.core._zx.translate` and simplifies it with
the rules of ``docs/certificates.md`` section 32 until it is the identity or
nothing applies. The strategy is the graph-like simplification of Duncan,
Kissinger, Perdrix and van de Wetering (local complementation and pivoting on
interior Clifford spiders) with the phase-gadget steps of Kissinger and van de
Wetering (a pivot that turns a non-Clifford phase into a gadget, fusion of
gadgets on the same spiders), in the order PyZX's ``full_reduce`` applies
them. PyZX is not used.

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

from typing import Any, Sequence

from qassert.core import _zx

__all__ = ["Search", "prove"]


class _Stop(Exception):
    """The search is over its limit of steps."""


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

    def run(self) -> bool:
        """Simplify; True when the diagram has become the identity."""
        d = self.d
        self.interior_clifford()
        self.pivot_gadget()
        while not d.is_identity():
            while True:
                self.interior_clifford()
                if not self.boundary_pivot():
                    break
            fused = self.gadgets()
            self.interior_clifford()
            moved = self.pivot_gadget()
            if not (fused or moved):
                break
        return d.is_identity()


def prove(n: int, ga: Sequence[dict[str, Any]], gb: Sequence[dict[str, Any]], *, budget: int = _zx.WORK_BUDGET,
          max_steps: int = _zx.MAX_STEPS) -> tuple[list[list[Any]] | None, dict[str, Any]]:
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
        done = search.run()
    except _zx.Over as exc:
        if diagram.work > budget:
            info["reason"] = f"the search for a derivation went over its work limit of {budget}"
        else:  # a limit on the size of a diagram (section 34): a checker would refuse the derivation
            info["reason"] = f"the search for a derivation stopped at a limit of the format: {exc}"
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
