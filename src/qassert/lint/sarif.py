"""SARIF 2.1.0 output of a lint result (for GitHub code scanning and other SARIF consumers).

One run; ``tool.driver.rules`` lists every lint rule, so ``ruleIndex`` is stable. Findings that are
not rule matches (unreadable or unparseable input, QA904) become
``invocations[0].toolExecutionNotifications``. Columns count Unicode code points
(``columnKind``). A finding in a notebook points at the line of the ``.ipynb`` file that holds the
source line (``details.location.file_line``) when the file's layout allows it, and always carries
the cell and the line within the cell in ``properties``.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any
from urllib.parse import quote

from qassert._version import __version__
from qassert.lint.rules import RULES
from qassert.result import CheckResult

SCHEMA_URI = "https://docs.oasis-open.org/sarif/sarif/v2.1.0/errata01/os/schemas/sarif-schema-2.1.0.json"
_LEVEL = {"error": "error", "warning": "warning", "info": "note"}
_PRECISION = {"exact": "very-high", "very high": "very-high", "high": "high"}
INFORMATION_URI = "https://github.com/cB-Sigma/qassert/blob/main/docs/lint-rules.md"


def _pascal(name: str) -> str:
    return "".join(part.capitalize() for part in name.replace("_", "-").split("-"))


def _default_level(rule) -> str:
    if rule.severity:
        return _LEVEL[rule.severity]
    return "error" if rule.removed_in else "warning"


def rule_descriptor(rule) -> dict[str, Any]:
    versions = []
    if rule.deprecated_in:
        versions.append(f"deprecated in {rule.package} {rule.deprecated_in}")
    if rule.removed_in:
        versions.append(f"removed in {rule.package} {rule.removed_in}")
    if rule.retired_on:
        versions.append(f"retired on {rule.retired_on}")
    full = rule.summary + (" (" + ", ".join(versions) + ")" if versions else "")
    sources = "".join(f"\n- {s}" for s in rule.sources)
    out: dict[str, Any] = {
        "id": rule.id,
        "name": _pascal(rule.name),
        "shortDescription": {"text": rule.title},
        "fullDescription": {"text": full},
        "help": {
            "text": f"{rule.summary}\n\nFix: {rule.fix}" + (f"\n\nSources:{sources}" if sources else ""),
            "markdown": f"{rule.summary}\n\n**Fix:** {rule.fix}" + (f"\n\n**Sources:**{sources}" if sources else ""),
        },
        "defaultConfiguration": {"level": _default_level(rule)},
        "properties": {
            "tags": ["qiskit", "api-drift", rule.category],
            "precision": _PRECISION.get(rule.precision, "high"),
            "category": rule.category,
            "package": rule.package,
        },
    }
    out["helpUri"] = rule.sources[0] if rule.sources else INFORMATION_URI
    for key in ("deprecated_in", "removed_in", "since", "retired_on"):
        value = getattr(rule, key)
        if value:
            out["properties"][key] = value
    if rule.autofix:
        out["properties"]["autofix"] = rule.autofix
    return out


def artifact_uri(path: str, base_dir: str | None = None) -> str:
    """Relative URI of a path (relative to ``base_dir``, default the current directory) when it is
    below it, else an absolute ``file:`` URI; pseudo-paths like ``<stdin>`` are kept as a name."""
    if path.startswith("<") and path.endswith(">"):
        return quote(path.strip("<>") or "source")
    base = os.path.abspath(base_dir or os.getcwd())
    full = os.path.abspath(path)
    try:
        rel = os.path.relpath(full, base)
    except ValueError:  # another drive on Windows
        rel = ".."
    if rel.startswith(".."):
        return "file://" + quote(full.replace(os.sep, "/") if full.startswith("/") else "/" + full.replace(os.sep, "/"))
    return quote(rel.replace(os.sep, "/"))


def to_sarif(result: CheckResult | dict[str, Any], *, base_dir: str | None = None) -> dict[str, Any]:
    """Convert a lint result (the CheckResult or its dict) to a SARIF 2.1.0 log (a dict)."""
    d = result.to_dict() if isinstance(result, CheckResult) else result
    rule_ids = list(RULES)
    results: list[dict[str, Any]] = []
    notifications: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for f in d.get("findings", []):
        loc = f.get("location") or {}
        physical: dict[str, Any] | None = None
        if loc.get("path"):
            physical = {"artifactLocation": {"uri": artifact_uri(str(loc["path"]), base_dir)}}
            region: dict[str, Any] = {}
            if "cell" in loc:
                if loc.get("file_line"):
                    region["startLine"] = int(loc["file_line"])
            elif loc.get("line"):
                region["startLine"] = int(loc["line"])
                region["startColumn"] = int(loc.get("column", 1))
                if loc.get("end_line"):
                    region["endLine"] = int(loc["end_line"])
                    region["endColumn"] = max(int(loc.get("end_column", 1)),
                                              region["startColumn"] if loc["end_line"] == loc["line"] else 1)
            if region:
                physical["region"] = region
        if f["code"] not in RULES:
            note: dict[str, Any] = {"level": _LEVEL.get(f.get("severity", "error"), "error"),
                                    "message": {"text": f["message"]},
                                    "descriptor": {"id": f["code"]}}
            if physical:
                note["locations"] = [{"physicalLocation": physical}]
            notifications.append(note)
            continue
        data = f.get("data") or {}
        text = f["message"]
        if "cell" in loc:
            text = f"cell {loc['cell']}, line {loc.get('line')}: {text}"
        if f.get("hint"):
            text += f" Fix: {f['hint']}"
        entry: dict[str, Any] = {
            "ruleId": f["code"],
            "ruleIndex": rule_ids.index(f["code"]),
            "level": _LEVEL.get(f["severity"], "warning"),
            "message": {"text": text},
        }
        if physical:
            entry["locations"] = [{"physicalLocation": physical}]
        basis = "|".join([f["code"], str(loc.get("path", "")), str(data.get("symbol") or data.get("method")
                                                                    or data.get("attribute") or f["message"])])
        n = seen.get(basis, 0)
        seen[basis] = n + 1
        entry["partialFingerprints"] = {
            "qassertLint/v1": hashlib.sha256(f"{basis}|{n}".encode("utf-8")).hexdigest()[:32]}
        props = {k: data[k] for k in ("status", "package", "deprecated_in", "removed_in", "source", "fixable", "fix")
                 if k in data}
        for k in ("cell", "cell_id", "line", "column"):
            if "cell" in loc and k in loc:
                props[k] = loc[k]
        entry["properties"] = props
        results.append(entry)
    details = d.get("details") or {}
    run: dict[str, Any] = {
        "tool": {"driver": {
            "name": "qassert-lint",
            "version": __version__,
            "semanticVersion": __version__,
            "informationUri": INFORMATION_URI,
            "rules": [rule_descriptor(RULES[r]) for r in rule_ids],
        }},
        "columnKind": "unicodeCodePoints",
        "invocations": [{"executionSuccessful": d.get("verdict") != "error",
                         "toolExecutionNotifications": notifications}],
        "results": results,
        "properties": {"verdict": d.get("verdict"), "summary": d.get("summary"),
                       "target": details.get("target", {}), "fail_on": details.get("fail_on")},
    }
    return {"$schema": SCHEMA_URI, "version": "2.1.0", "runs": [run]}
