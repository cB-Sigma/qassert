"""Structured result types shared by every qassert check.

Every check returns a CheckResult. It is plain data: convert with
``to_dict()`` / ``to_json()`` for agents and CI, or ``str()`` for humans.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from typing import Any, Literal

from qassert._version import __version__

Verdict = Literal["pass", "fail", "inconclusive", "error"]
#: Strongest first; "none" means nothing was decided. See qassert.engines.verdict for how an
#: engine's guarantee maps to it ("proven" and "bounded" were added with the engine system).
Confidence = Literal["proven", "formal", "exact", "bounded", "heuristic", "none"]
Severity = Literal["error", "warning", "info"]

CODES: dict[str, str] = {
    "QA101": "State mismatch",
    "QA102": "Matches after qubit permutation",
    "QA103": "Final measurements stripped before comparing states",
    "QA104": "Differs only by global phase",
    "QA105": "Probabilities match, phases differ",
    "QA106": "Matches after one single-qubit gate correction",
    "QA107": "Target renormalised",
    "QA108": "Ancilla qubits not returned to |0>",
    "QA109": "Fails for some measurement outcomes",
    "QA110": "Classical outcome distribution mismatch",
    "QA201": "Circuits not equivalent",
    "QA202": "Equivalent after qubit permutation",
    "QA203": "Equivalent up to one single-qubit gate at start or end",
    "QA204": "Equivalent up to global phase",
    "QA205": "Measurement mapping differs",
    "QA206": "Differs only by phases before measurement",
    "QA207": "Instruments differ",
    "QA208": "Same channel, different classical outcomes",
    "QA209": "Parameterised circuits differ for some parameter values",
    "QA210": "Equivalence for all parameter values not proven",
    "QA301": "Trace stopped early",
    "QA401": "Cost budget exceeded",
    "QA402": "T budget cannot be decided (circuit is not Clifford+T)",
    "QA501": "Function mismatch",
    "QA502": "Input qubits not preserved",
    "QA503": "Work qubits not returned to |0>",
    "QA504": "Input-dependent phase",
    "QA505": "Wrong for some values of the output register",
    "QA506": "Matches with a different bit order",
    "QA507": "Matches up to a constant",
    "QA508": "Differs only by global phase (oracle)",
    "QA509": "Only a sample of the inputs was checked",
    "QA901": "Unsupported circuit feature",
    "QA902": "Too large for exact checking",
    "QA903": "Checker timed out or returned no information",
    "QA904": "Invalid input",
    "QA905": "Loop did not terminate within the iteration bound",
    "QA906": "Engine cannot handle this input",
    "QA907": "Engines disagree",
    "QA908": "Engine result cannot decide the check",
}

_ROUND = 10


def _clean(value: Any) -> Any:
    """Make a value JSON-serialisable and deterministic."""
    if isinstance(value, complex):
        return [round(value.real, _ROUND), round(value.imag, _ROUND)]
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, _ROUND)
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    # numpy scalars and arrays, without importing numpy here
    if hasattr(value, "tolist"):
        return _clean(value.tolist())
    if hasattr(value, "item"):
        return _clean(value.item())
    return value


@dataclass
class Finding:
    code: str
    message: str
    severity: Severity = "error"
    hint: str | None = None
    location: dict[str, Any] | None = None
    data: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.code not in CODES:
            raise ValueError(f"unknown finding code {self.code!r}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "code": self.code,
            "title": CODES[self.code],
            "severity": self.severity,
            "message": self.message,
        }
        if self.hint is not None:
            out["hint"] = self.hint
        if self.location is not None:
            out["location"] = _clean(self.location)
        if self.data is not None:
            out["data"] = _clean(self.data)
        return out


@dataclass
class CheckResult:
    tool: str
    verdict: Verdict
    summary: str
    confidence: Confidence = "exact"
    metrics: dict[str, Any] = field(default_factory=dict)
    findings: list[Finding] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)
    #: The proof certificate of the verdict (``qucert`` format, see docs/certificates.md), when one was
    #: asked for with ``certificate=`` and the result is ``proven``; else None.
    certificate: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.verdict == "pass"

    def __bool__(self) -> bool:
        return self.ok

    def to_dict(self) -> dict[str, Any]:
        out = {
            "tool": self.tool,
            "qassert_version": __version__,
            "verdict": self.verdict,
            "confidence": self.confidence,
            "summary": self.summary,
            "metrics": _clean(self.metrics),
            "findings": [f.to_dict() for f in self.findings],
            "details": _clean(self.details),
        }
        if self.certificate is not None:
            out["certificate"] = self.certificate  # integers and strings only: nothing to round
        return out

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    def __str__(self) -> str:
        lines = [f"[{self.verdict.upper()}] {self.tool}: {self.summary}"]
        for f in self.findings:
            lines.append(f"  {f.code} ({f.severity}) {f.message}")
            if f.hint:
                lines.append(f"    hint: {f.hint}")
        return "\n".join(lines)


def input_error(tool: str, message: str, hint: str | None = None) -> CheckResult:
    """Shorthand for a QA904 invalid-input result."""
    return CheckResult(
        tool=tool,
        verdict="error",
        confidence="none",
        summary=message,
        findings=[Finding("QA904", message, hint=hint)],
    )
