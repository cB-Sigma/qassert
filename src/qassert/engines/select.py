"""Engine selection: which engine runs which operation for a check.

A check describes what it could use as an ordered list of *strategies*, most
informative first. A strategy is one operation applied to one or more circuits
(for example ``statevector`` of the circuit, or ``unitary`` of both circuits of
an equivalence check). Every registered engine that declares the operation is
asked for an estimate; the ones that answer with a cost are *candidates*.

``auto``
    The first strategy that has a candidate wins. Within it, the candidate
    with the strongest guarantee is chosen; ties go to the lowest cost, then to
    a built-in engine, then to the engine name. Everything is deterministic.

forced (``engine="<name>"``)
    The first strategy the named engine is a candidate for.

``cross-check``
    All candidates of all strategies are pooled and ordered by guarantee, then
    strategy, cost, built-in first and name; the first one and the next one that is
    *independent* of it (different ``implementation``) are both run.

This module imports nothing heavy.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from qassert.engines import registry
from qassert.engines.base import Engine, guarantee_rank

#: Largest cost ``auto`` accepts (None: no limit beyond the engines' own). Costs are in
#: "complex amplitude updates", see ``Engine.estimate``. When None, the environment variable
#: ``QASSERT_AUTO_BUDGET`` (a positive number) is used if it is set.
AUTO_BUDGET: float | None = None

BUDGET_ENV = "QASSERT_AUTO_BUDGET"


def auto_budget() -> float | None:
    """The budget ``auto`` applies: ``AUTO_BUDGET``, else ``QASSERT_AUTO_BUDGET``, else None.

    An unparsable, non-positive or non-finite value of the variable is ignored (no budget).
    """
    if AUTO_BUDGET is not None:
        return AUTO_BUDGET
    raw = os.environ.get(BUDGET_ENV, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value > 0 and math.isfinite(value) else None


@dataclass(frozen=True)
class Strategy:
    """One way a check could be carried out.

    ``circuits`` are passed one by one to ``Engine.estimate`` (costs add up; one
    None rejects the engine). ``num_qubits`` is the simulated width when it
    differs from the circuits' own. ``auto_max_qubits`` keeps ``auto`` from
    using this strategy above that width (a forced engine ignores it).
    """

    operation: str
    circuits: tuple[Any, ...]
    num_qubits: int | None = None
    auto_max_qubits: int | None = None

    def width(self) -> int:
        if self.num_qubits is not None:
            return int(self.num_qubits)
        return max((int(getattr(c, "num_qubits", 0) or 0) for c in self.circuits), default=0)


@dataclass(frozen=True)
class Candidate:
    """An engine that can run a strategy, with its declared guarantee and estimated cost."""

    engine: Engine
    operation: str
    guarantee: str
    cost: float
    strategy: int  # index in the list of strategies
    builtin: bool = False  # a built-in engine wins a tie on guarantee and cost

    @property
    def name(self) -> str:
        return self.engine.name

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "operation": self.operation, "guarantee": self.guarantee, "cost": self.cost}


@dataclass(frozen=True)
class Rejection:
    """An engine that declares the operation but cannot run this input."""

    name: str
    operation: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "operation": self.operation, "reason": self.reason}


@dataclass
class Evaluation:
    """Candidates and rejections of the strategies evaluated so far."""

    candidates: list[Candidate] = field(default_factory=list)
    rejections: list[Rejection] = field(default_factory=list)


def auto_key(c: Candidate) -> tuple[int, int, float, bool, str]:
    """Order in which ``auto`` prefers candidates."""
    return (c.strategy, guarantee_rank(c.guarantee), c.cost, not c.builtin, c.name)


def pool_key(c: Candidate) -> tuple[int, int, float, bool, str]:
    """Order in which ``cross-check`` picks its pair (strongest guarantee first)."""
    return (guarantee_rank(c.guarantee), c.strategy, c.cost, not c.builtin, c.name)


def evaluate_strategy(
    index: int,
    strategy: Strategy,
    engines: Iterable[Engine],
    *,
    respect_auto_limit: bool,
    budget: float | None = None,
) -> Evaluation:
    """Ask every engine that declares ``strategy.operation`` for an estimate."""
    out = Evaluation()
    operation = strategy.operation
    for engine in engines:
        cap = engine.capabilities.get(operation)
        if cap is None:
            continue
        name = engine.name
        width = strategy.width()
        if respect_auto_limit and cap.auto_min_qubits is not None and width < cap.auto_min_qubits:
            continue  # the engine asks `auto` to leave this width to the others (not listed)
        if respect_auto_limit and strategy.auto_max_qubits is not None and width > strategy.auto_max_qubits:
            out.rejections.append(
                Rejection(
                    name,
                    operation,
                    f"'auto' uses '{operation}' only up to {strategy.auto_max_qubits} qubits (this input needs {width})",
                )
            )
            continue
        total = 0.0
        reason: str | None = None
        for circuit in strategy.circuits:
            try:
                cost = engine.estimate(circuit, operation, num_qubits=strategy.num_qubits)
            except Exception as exc:  # noqa: BLE001 - a faulty estimate must not break the check
                reason = f"estimate() raised {type(exc).__name__}: {exc}"
                break
            if cost is None:
                reason = _explained(engine, circuit, operation, strategy.num_qubits) or _unsupported_reason(cap, width)
                break
            if isinstance(cost, bool) or not isinstance(cost, (int, float)) or math.isnan(cost) or cost < 0 \
                    or math.isinf(cost):
                reason = f"estimate() returned {cost!r}, which is not a cost"
                break
            total += float(cost)
        if reason is None and budget is not None and total > budget:
            reason = f"estimated cost {total:.3g} is over the budget {budget:.3g}"
        if reason is not None:
            out.rejections.append(Rejection(name, operation, reason))
        else:
            builtin = registry.source(name) == "builtin" and registry.get(name) is engine
            out.candidates.append(Candidate(engine, operation, cap.guarantee, total, index, builtin))
    return out


def _explained(engine: Engine, circuit: Any, operation: str, num_qubits: int | None) -> str | None:
    """The engine's own reason for declining (``Engine.explain``), when it gives one."""
    explain = getattr(engine, "explain", None)
    if not callable(explain):
        return None
    try:
        reason = explain(circuit, operation, num_qubits=num_qubits)
    except Exception:  # noqa: BLE001 - a faulty explain() must not break the check
        return None
    return reason if isinstance(reason, str) and reason else None


def _unsupported_reason(cap: Any, width: int) -> str:
    if cap.max_qubits is not None and width > cap.max_qubits:
        return f"{width} qubits is above the engine's limit of {cap.max_qubits} for '{cap.operation}'"
    if cap.gate_set != "any":
        return f"the engine's gate set for '{cap.operation}' is '{cap.gate_set}', which does not cover this input"
    return f"the engine cannot run '{cap.operation}' on this input"


def evaluate(
    strategies: Sequence[Strategy],
    engines: Sequence[Engine],
    *,
    respect_auto_limit: bool,
    budget: float | None = None,
    stop_at_first: bool = False,
) -> Evaluation:
    """Evaluate strategies in order; with ``stop_at_first`` stop after the first that has a candidate."""
    out = Evaluation()
    for index, strategy in enumerate(strategies):
        part = evaluate_strategy(index, strategy, engines, respect_auto_limit=respect_auto_limit, budget=budget)
        out.candidates.extend(part.candidates)
        out.rejections.extend(part.rejections)
        if stop_at_first and part.candidates:
            break
    return out


def choose_auto(evaluation: Evaluation) -> Candidate | None:
    """The candidate ``auto`` runs (None when there is none)."""
    return min(evaluation.candidates, key=auto_key, default=None)


def choose_forced(evaluation: Evaluation, name: str) -> Candidate | None:
    """The candidate of engine ``name`` in the earliest strategy (None when it has none)."""
    return min((c for c in evaluation.candidates if c.name == name), key=auto_key, default=None)


def independent(a: Engine, b: Engine) -> bool:
    """True when two engines do not share an implementation."""
    return a.name != b.name and a.implementation != b.implementation


def choose_pair(evaluation: Evaluation) -> tuple[Candidate | None, Candidate | None]:
    """The two strongest independent candidates (one per engine); the second is None when there is none."""
    best: dict[str, Candidate] = {}
    for c in sorted(evaluation.candidates, key=pool_key):
        best.setdefault(c.name, c)
    pool = sorted(best.values(), key=pool_key)
    if not pool:
        return None, None
    first = pool[0]
    for other in pool[1:]:
        if independent(first.engine, other.engine):
            return first, other
    return first, None
