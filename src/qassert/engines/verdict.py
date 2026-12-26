"""The verdict rule: what a check may conclude from an engine of a given guarantee.

One function, :func:`decide`, is applied to every result of ``assert_state``,
``equiv`` and ``trace`` after the check has run, whatever the engine. Engines
and checks cannot opt out of it.

Guarantee -> confidence (``CheckResult.confidence``)::

    proven    -> "proven"
    formal    -> "formal"
    exact     -> "exact"
    bounded   -> "bounded"
    heuristic -> "heuristic"
    (nothing decided, or no engine)  -> "none"

The confidence of a pass or fail is never stronger than the guarantee of the
engine result that backs it, and never stronger than what the check itself
claims (a dense floating-point comparison of a formally derived object is
"exact", not "formal").
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from qassert.engines.base import GUARANTEES, guarantee_rank

#: Confidence values, strongest first ("none" is weakest).
CONFIDENCES: tuple[str, ...] = GUARANTEES + ("none",)
VERDICTS: tuple[str, ...] = ("pass", "fail", "inconclusive", "error")


def confidence_for(guarantee: str | None) -> str:
    """The ``CheckResult.confidence`` value that corresponds to a guarantee (None -> "none")."""
    if guarantee is None:
        return "none"
    guarantee_rank(guarantee)
    return guarantee


def _rank(confidence: str) -> int:
    try:
        return CONFIDENCES.index(confidence)
    except ValueError:
        raise ValueError(f"unknown confidence {confidence!r}; expected one of {CONFIDENCES}") from None


def weaker_confidence(a: str, b: str) -> str:
    """The weaker of two confidence values."""
    return a if _rank(a) >= _rank(b) else b


@dataclass(frozen=True)
class Decision:
    """Outcome of :func:`decide`. ``reason`` is set when the rule changed the verdict."""

    verdict: str
    confidence: str
    reason: str | None = None

    @property
    def changed(self) -> bool:
        return self.reason is not None


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    if math.isnan(value) or math.isinf(value) or value < 0:
        return None
    return value


def decide(
    verdict: str,
    claimed: str,
    guarantee: str | None,
    *,
    atol: float | None = None,
    distance: float | None = None,
    error_bound: float | None = None,
) -> Decision:
    """Apply the verdict rule.

    ``verdict`` / ``claimed`` are what the check concluded and the confidence
    it claims; ``guarantee`` is the guarantee of the engine result that backs
    the conclusion (None: no engine result backs it). For a ``bounded``
    guarantee, ``distance`` is the measured distance the check compared with
    ``atol`` and ``error_bound`` the engine's bound on its own error, in the
    same norm.

    * ``error`` stays ``error``; ``inconclusive`` stays ``inconclusive``. Their
      confidence is the claimed one, capped at the guarantee.
    * ``proven`` / ``formal`` / ``exact``: pass and fail stand; confidence is
      the weaker of the claim and the guarantee.
    * ``bounded``: pass only when ``distance + error_bound <= atol``, fail only
      when ``distance - error_bound > atol``; otherwise (or when any of the
      three numbers is missing) ``inconclusive``.
    * ``heuristic``: never pass or fail; ``inconclusive`` with confidence
      ``heuristic``.
    * no guarantee at all: a pass or fail is a bug in the check and becomes
      ``error``.
    """
    if verdict not in VERDICTS:
        raise ValueError(f"unknown verdict {verdict!r}; expected one of {VERDICTS}")
    _rank(claimed)
    if guarantee is not None:
        guarantee_rank(guarantee)

    if verdict in ("error", "inconclusive"):
        if guarantee is None:
            return Decision(verdict, claimed)
        return Decision(verdict, weaker_confidence(claimed, confidence_for(guarantee)))

    # ---- pass / fail
    if guarantee is None:
        return Decision("error", "none", f"a '{verdict}' verdict was produced without an engine result to back it")
    confidence = weaker_confidence(claimed, confidence_for(guarantee))
    if guarantee in ("proven", "formal", "exact"):
        return Decision(verdict, confidence)
    if guarantee == "heuristic":
        return Decision(
            "inconclusive",
            "heuristic",
            f"the engine result behind this '{verdict}' is heuristic (no guarantee), which cannot decide a check",
        )
    # ---- bounded
    a, d, e = _number(atol), _number(distance), _number(error_bound)
    if a is None or d is None or e is None:
        return Decision(
            "inconclusive",
            "none",
            f"the engine result behind this '{verdict}' is approximate and no error bound, measured distance or "
            "tolerance was reported for it",
        )
    if verdict == "pass":
        if d + e <= a:
            return Decision("pass", confidence)
        return Decision(
            "inconclusive",
            "none",
            f"measured distance {d:.3g} plus the engine's error bound {e:.3g} exceeds atol = {a:g}, so a pass "
            "cannot be guaranteed",
        )
    if d - e > a:
        return Decision("fail", confidence)
    return Decision(
        "inconclusive",
        "none",
        f"measured distance {d:.3g} exceeds atol = {a:g} by no more than the engine's error bound {e:.3g}, so a "
        "fail cannot be guaranteed",
    )
