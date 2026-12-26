"""Run the lint rules over Python sources and notebooks and assemble a CheckResult.

Pure static analysis: the linted text is parsed with ``ast`` and never imported, compiled to
bytecode for execution, or run.
"""

from __future__ import annotations

import ast
import io
import json
import os
import re
import tokenize
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from qassert.lint import _notebook
from qassert.lint._analysis import Module
from qassert.lint.rules import CHECKERS, RULES, Edit, Match, Rule, Source
from qassert.result import CheckResult, Finding

#: Target used for Qiskit when it is neither given nor installed: the newest 2.x these rules know.
LATEST_QISKIT = "2.6"
SEVERITIES = ("info", "warning", "error")
FAIL_ON = ("error", "warning", "info", "never")
_PACKAGE_LABEL = {"qiskit": "Qiskit"}
#: Packages whose version a rule can depend on (``package_versions`` keys).
PACKAGES = ("qiskit", "qiskit-ibm-runtime", "qiskit-ibm-provider")
_SKIP_DIRS = frozenset({"__pycache__", "node_modules", "site-packages", "venv", "env", "build", "dist"})


class LintInputError(ValueError):
    """Bad options (unknown rule, malformed version). Becomes verdict "error" with QA904."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


def parse_version(text: str) -> tuple[int, int, int]:
    m = re.match(r"^\s*v?(\d+)(?:\.(\d+))?(?:\.(\d+))?", str(text))
    if not m:
        raise LintInputError(f"not a version number: {text!r}", hint="Use a version like 2.1 or 1.4.2.")
    return int(m.group(1)), int(m.group(2) or 0), int(m.group(3) or 0)


def _installed(package: str) -> str | None:
    try:
        from importlib import metadata

        return metadata.version(package)
    except Exception:
        return None


@dataclass
class Config:
    targets: dict[str, tuple[int, int, int] | None]
    target_info: dict[str, dict[str, Any]]
    rules: list[str]
    fail_on: str = "warning"

    @property
    def qiskit_label(self) -> str:
        return str(self.target_info["qiskit"]["version"])


def make_config(*, qiskit_version: str | None = None, package_versions: dict[str, str] | None = None,
                select: Iterable[str] | None = None, ignore: Iterable[str] | None = None,
                fail_on: str = "warning") -> Config:
    if fail_on not in FAIL_ON:
        raise LintInputError(f"fail_on must be one of {', '.join(FAIL_ON)}; got {fail_on!r}")
    versions = {str(k).replace("_", "-").lower(): str(v) for k, v in (package_versions or {}).items()}
    unknown = sorted(set(versions) - set(PACKAGES))
    if unknown:
        raise LintInputError(f"unknown package {unknown[0]!r} in package versions",
                             hint="Packages with version-dependent rules: " + ", ".join(PACKAGES) + ".")
    if qiskit_version is not None:
        versions["qiskit"] = str(qiskit_version)
    targets: dict[str, tuple[int, int, int] | None] = {}
    info: dict[str, dict[str, Any]] = {}
    for package in PACKAGES:
        if package in versions:
            targets[package] = parse_version(versions[package])
            info[package] = {"version": versions[package].strip(), "source": "option"}
            continue
        installed = _installed(package)
        if installed is not None:
            try:
                targets[package] = parse_version(installed)
                info[package] = {"version": installed, "source": "installed"}
                continue
            except LintInputError:
                pass
        if package == "qiskit":
            targets[package] = parse_version(LATEST_QISKIT)
            info[package] = {"version": LATEST_QISKIT, "source": "default"}
        else:
            targets[package] = None
            info[package] = {"version": "latest", "source": "default"}
    return Config(targets, info, _select_rules(select, ignore), fail_on)


def _select_rules(select: Iterable[str] | None, ignore: Iterable[str] | None) -> list[str]:
    by_name = {r.name: r.id for r in RULES.values()}

    def ids(items: Iterable[str] | None, what: str) -> list[str] | None:
        if items is None:
            return None
        if isinstance(items, str):
            items = items.split(",")
        out = []
        for item in items:
            key = str(item).strip()
            if not key:
                continue
            rule_id = key.upper() if key.upper() in RULES else by_name.get(key.lower())
            if rule_id is None:
                raise LintInputError(f"unknown rule {key!r} in {what}",
                                     hint="`qassert lint --list-rules` lists the rule ids and names.")
            out.append(rule_id)
        return out

    chosen = ids(select, "select")
    dropped = set(ids(ignore, "ignore") or [])
    base = chosen if chosen is not None else list(RULES)
    return [r for r in RULES if r in base and r not in dropped]


# --------------------------------------------------------------------------------------------
# Findings
# --------------------------------------------------------------------------------------------

@dataclass
class LintFinding:
    """A finding of a lint rule. Same JSON shape as :class:`qassert.result.Finding`."""

    code: str
    message: str
    severity: str = "error"
    hint: str | None = None
    location: dict[str, Any] | None = None
    data: dict[str, Any] | None = None
    #: edits of the autofix, in module coordinates (not serialised as such)
    edits: list[Edit] | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "code": self.code,
            "title": RULES[self.code].title,
            "severity": self.severity,
            "message": self.message,
        }
        if self.hint is not None:
            out["hint"] = self.hint
        if self.location is not None:
            out["location"] = dict(self.location)
        if self.data is not None:
            out["data"] = dict(self.data)
        return out


def _status(rule: Rule, match: Match, cfg: Config) -> tuple[str, str] | None:
    """(severity, status) of a match for the configured targets, or None when it does not apply."""
    target = cfg.targets.get(rule.package)
    if rule.category in ("semantic", "service", "meta"):
        if rule.since is not None and target is not None and target < parse_version(rule.since):
            return None
        return rule.severity or "warning", "retired" if rule.category == "service" else "applies"
    dep = match.deprecated_in or rule.deprecated_in
    rem = match.removed_in or rule.removed_in
    if rem is not None and (target is None or target >= parse_version(rem)):
        return "error", "removed"
    if dep is not None and (target is None or target >= parse_version(dep)):
        return "warning", "deprecated"
    return None


def _message(rule: Rule, match: Match, status: str) -> str:
    label = _PACKAGE_LABEL.get(rule.package, rule.package)
    dep = match.deprecated_in or rule.deprecated_in
    rem = match.removed_in or rule.removed_in
    if status == "removed":
        tail = f" was removed in {label} {rem}" + (f" (deprecated in {dep})" if dep else "") + "."
    elif status == "deprecated":
        tail = f" is deprecated since {label} {dep}" + (f" and removed in {rem}" if rem else "") + "."
    elif status == "retired":
        tail = f": IBM's cloud simulators were retired on {rule.retired_on}; the backend does not exist."
    else:
        tail = "."
    return match.message + tail


def _char_col(lines: list[str], line: int, byte_col: int) -> int:
    """0-based character column of a UTF-8 byte column."""
    if not 0 < line <= len(lines):
        return byte_col
    return len(lines[line - 1].encode("utf-8")[:byte_col].decode("utf-8", errors="replace"))


# --------------------------------------------------------------------------------------------
# One document (a Python file or a notebook)
# --------------------------------------------------------------------------------------------

@dataclass
class Document:
    path: str
    text: str
    kind: str  # "python" | "notebook"
    status: str = "ok"            # "ok" | "partial" (some cells skipped) | "error" (nothing analysed)
    error: str | None = None
    findings: list[Any] = field(default_factory=list)
    cells: list[_notebook.Cell] = field(default_factory=list)
    notebook: dict[str, Any] | None = None
    module_text: str = ""
    fixed: int = 0
    changed: bool = False


def detect_kind(text: str, filename: str | None = None) -> str:
    if filename and filename.lower().endswith(".ipynb"):
        return "notebook"
    if filename and filename.lower().endswith((".py", ".pyi")):
        return "python"
    head = text.lstrip()[:1]
    if head == "{":
        try:
            doc = json.loads(text)
        except ValueError:
            return "python"
        if isinstance(doc, dict) and "cells" in doc:
            return "notebook"
    return "python"


def _input_finding(path: str, message: str, line: int | None = None, column: int | None = None) -> Finding:
    location: dict[str, Any] = {"path": path}
    if line is not None:
        location["line"] = line
        location["column"] = column or 1
    return Finding("QA904", message, hint="Only valid Python 3 source can be linted.", location=location)


def _analyse(doc: Document, cfg: Config) -> None:
    """Fill ``doc.findings`` (and status) for the document's current text."""
    doc.findings, doc.status, doc.error, doc.cells, doc.notebook = [], "ok", None, [], None
    extra: list[LintFinding] = []
    if doc.kind == "notebook":
        try:
            doc.notebook, doc.cells = _notebook.load(doc.text)
        except _notebook.NotPython as exc:
            doc.status, doc.error = "skipped", str(exc)
            return
        except _notebook.NotebookError as exc:
            doc.status, doc.error = "error", str(exc)
            doc.findings = [_input_finding(doc.path, f"{doc.path}: {exc}")]
            return
        for cell in doc.cells:
            if cell.error is not None:
                doc.status = "partial"
                if "QL900" in cfg.rules:
                    line, col, msg = cell.error
                    extra.append(LintFinding(
                        "QL900", f"cell {cell.number} is not valid Python ({msg}) and was not linted.",
                        severity="warning", hint=RULES["QL900"].fix,
                        location=_cell_location(doc.path, cell, line, col, line, col),
                        data={"rule": "unparsed-cell", "status": "applies", "fixable": False}))
        doc.module_text = _notebook.module_source(doc.cells)
    else:
        doc.module_text = doc.text
    try:
        tree = _notebook.parse_python(doc.module_text, doc.path, top_level_await=doc.kind == "notebook")
    except (SyntaxError, ValueError) as exc:
        line = getattr(exc, "lineno", None)
        msg = getattr(exc, "msg", None) or str(exc)
        doc.status, doc.error = "error", f"not valid Python: {msg}" + (f" (line {line})" if line else "")
        doc.findings = [_input_finding(doc.path, f"{doc.path}: {doc.error}", line, getattr(exc, "offset", None))]
        return
    except RecursionError:
        doc.status, doc.error = "error", "the source is nested too deeply to analyse"
        doc.findings = [_input_finding(doc.path, f"{doc.path}: {doc.error}")]
        return
    try:
        findings = _run_rules(doc, tree, cfg)
    except RecursionError:
        doc.status, doc.error = "error", "the source is nested too deeply to analyse"
        doc.findings = [_input_finding(doc.path, f"{doc.path}: {doc.error}")]
        return
    findings.extend(extra)
    findings.sort(key=lambda f: ((f.location or {}).get("cell", 0), (f.location or {}).get("line", 0),
                                 (f.location or {}).get("column", 0), f.code))
    doc.findings = findings


def _run_rules(doc: Document, tree: ast.Module, cfg: Config) -> list[LintFinding]:
    runtime = cfg.targets.get("qiskit-ibm-runtime")
    module = Module(tree, runtime_unversioned_is_v2=runtime is None or runtime >= (0, 28, 0))
    source = Source(doc.module_text)
    if doc.kind == "notebook":
        last: dict[int, ast.stmt] = {}
        for stmt in tree.body:
            where = _notebook.locate(doc.cells, stmt.lineno)
            if where is not None:
                last[where[0].index] = stmt
        source.displayed = {id(stmt) for stmt in last.values()}
    findings: list[LintFinding] = []
    seen: set[tuple] = set()
    for checker in CHECKERS:
        for match in checker(module, source):
            if match.rule not in cfg.rules:
                continue
            line = match.span[0] if match.span is not None else getattr(match.node, "lineno", 0)
            if module.is_guarded(line):
                continue  # inside `if <version test>:` or `try: ... except AttributeError`
            rule = RULES[match.rule]
            status = _status(rule, match, cfg)
            if status is None:
                continue
            severity, state = status
            if match.severity is not None:
                severity = match.severity
            finding = _finding(doc, source, rule, match, severity, state)
            if finding is None:
                continue
            loc = finding.location or {}
            key = (finding.code, loc.get("cell"), loc.get("line"), loc.get("column"), finding.message)
            if key in seen:
                continue
            seen.add(key)
            findings.append(finding)
    return findings


def _cell_location(path: str, cell: _notebook.Cell, line: int, col: int, end_line: int, end_col: int) -> dict[str, Any]:
    loc: dict[str, Any] = {"path": path, "cell": cell.number, "line": line, "column": col,
                           "end_line": end_line, "end_column": end_col}
    if cell.cell_id:
        loc["cell_id"] = cell.cell_id
    if cell.physical_lines and 0 < line <= len(cell.physical_lines):
        loc["file_line"] = cell.physical_lines[line - 1]
    return loc


def _finding(doc: Document, source: Source, rule: Rule, match: Match, severity: str, state: str) -> LintFinding | None:
    node = match.node
    if match.span is not None:
        line, col, end_line, end_col = match.span
    else:
        line, col = getattr(node, "lineno", 1), getattr(node, "col_offset", 0)
        end_line = getattr(node, "end_lineno", None) or line
        end_col = getattr(node, "end_col_offset", None)
        if end_col is None:
            end_col = col
    c0 = _char_col(source.lines, line, col) + 1
    c1 = _char_col(source.lines, end_line, end_col) + 1
    if doc.kind == "notebook":
        where = _notebook.locate(doc.cells, line)
        if where is None:
            return None
        cell, local = where
        location = _cell_location(doc.path, cell, local, c0, local + (end_line - line), c1)
    else:
        location = {"path": doc.path, "line": line, "column": c0, "end_line": end_line, "end_column": c1}
    data: dict[str, Any] = {"rule": rule.name, "status": state, "package": rule.package}
    dep = match.deprecated_in or rule.deprecated_in
    rem = match.removed_in or rule.removed_in
    if dep:
        data["deprecated_in"] = dep
    if rem:
        data["removed_in"] = rem
    if rule.sources:
        data["source"] = rule.sources[0]
    data["fixable"] = bool(match.edits)
    if match.edits:
        data["fix"] = match.fix_description
    data.update(match.data)
    return LintFinding(rule.id, _message(rule, match, state), severity=severity, hint=match.hint or rule.fix,
                       location=location, data=data, edits=match.edits)


# --------------------------------------------------------------------------------------------
# Autofix
# --------------------------------------------------------------------------------------------

def _apply_edits(text: str, edits: list[Edit]) -> str:
    """Apply non-overlapping edits (module coordinates, byte columns) to ``text``."""
    lines = text.split("\n")
    starts = [0]
    for ln in lines[:-1]:
        starts.append(starts[-1] + len(ln) + 1)

    def offset(line: int, byte_col: int) -> int:
        return starts[line - 1] + _char_col(lines, line, byte_col)

    spans = sorted(((offset(e.line, e.col), offset(e.end_line, e.end_col), e.text) for e in edits), reverse=True)
    crlf = "\r\n" in text
    for start, end, new in spans:
        if crlf:
            new = new.replace("\n", "\r\n")
        text = text[:start] + new + text[end:]
    return text


def _choose(findings: list[Any]) -> tuple[list[Edit], int]:
    """Edits of as many fixable findings as do not overlap (first come, first served), and how many."""
    taken: list[tuple[tuple[int, int], tuple[int, int]]] = []
    chosen: list[Edit] = []
    count = 0
    for f in findings:
        edits = getattr(f, "edits", None)
        if not edits or f.severity == "info":
            continue
        spans = [((e.line, e.col), (e.end_line, e.end_col)) for e in edits]
        if any(s[0] < t[1] and t[0] < s[1] for s in spans for t in taken):
            continue
        taken.extend(spans)
        chosen.extend(edits)
        count += 1
    return chosen, count


def _fix_once(doc: Document) -> tuple[str, int]:
    """One round of fixes on the document's text; returns (new text, number of findings fixed)."""
    edits, count = _choose(doc.findings)
    if not edits:
        return doc.text, 0
    if doc.kind == "python":
        return _apply_edits(doc.text, edits), count
    # notebook: edits are in module coordinates; apply them per cell on the stored source
    assert doc.notebook is not None
    per_cell: dict[int, list[Edit]] = {}
    for e in edits:
        where = _notebook.locate(doc.cells, e.line)
        if where is None:
            continue
        cell, local = where
        shift = e.line - local
        per_cell.setdefault(cell.index, []).append(Edit(local, e.col, e.end_line - shift, e.end_col, e.text))
    for cell in doc.cells:
        if cell.index in per_cell:
            cell.source = _apply_edits(cell.source, per_cell[cell.index])
    return _notebook.dump(doc.notebook, doc.cells), count


def lint_document(path: str, text: str, kind: str, cfg: Config, *, fix: bool = False) -> Document:
    doc = Document(path, text, kind)
    _analyse(doc, cfg)
    if not fix or doc.status in ("error", "skipped"):
        return doc
    original = text
    fixed = 0
    for _ in range(100):
        new_text, count = _fix_once(doc)
        if count == 0 or new_text == doc.text:
            break
        trial = Document(path, new_text, kind)
        _analyse(trial, cfg)
        if trial.status == "error" or (trial.status == "partial" and doc.status == "ok"):
            break  # never write something that parses worse than what was there
        fixed += count
        doc = trial
    doc.fixed = fixed
    doc.changed = doc.text != original
    return doc


# --------------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------------

def _rank(severity: str) -> int:
    return SEVERITIES.index(severity) if severity in SEVERITIES else 2


def build_result(docs: Sequence[Document], cfg: Config, *, fix: bool = False,
                 extra_findings: Sequence[Any] = ()) -> CheckResult:
    findings: list[Any] = list(extra_findings)
    files = []
    counts = {"error": 0, "warning": 0, "info": 0}
    fixable = fixed = 0
    failing = False
    threshold = None if cfg.fail_on == "never" else _rank(cfg.fail_on)
    for doc in docs:
        n = 0
        for f in doc.findings:
            findings.append(f)
            if isinstance(f, LintFinding):
                n += 1
                counts[f.severity] = counts.get(f.severity, 0) + 1
                fixable += bool(f.edits) and f.severity != "info"
                if f.code != "QL900" and threshold is not None and _rank(f.severity) >= threshold:
                    failing = True
        entry: dict[str, Any] = {"path": doc.path, "kind": doc.kind, "status": doc.status, "findings": n}
        if doc.error:
            entry["error"] = doc.error
        if doc.kind == "notebook" and doc.status != "error":
            entry["code_cells"] = len(doc.cells)
            skipped = [{"cell": c.number, "reason": c.skipped} for c in doc.cells if c.skipped]
            if skipped:
                entry["cells_not_python"] = skipped
        if fix:
            entry["fixed"] = doc.fixed
            entry["changed"] = doc.changed
        fixed += doc.fixed
        files.append(entry)
    errors = [d for d in docs if d.status == "error"]
    partial = [d for d in docs if d.status == "partial"]
    skipped = [d for d in docs if d.status == "skipped"]
    linted = len(docs) - len(errors) - len(skipped)
    total = sum(counts.values())
    target = f"target Qiskit {cfg.qiskit_label}"
    parts = ", ".join(f"{counts[s]} {s}{'s' if counts[s] != 1 else ''}" for s in ("error", "warning", "info")
                      if counts[s])
    where = f"{linted} file{'s' if linted != 1 else ''}"
    if extra_findings or (docs and not linted):
        verdict = "error"
        bad = errors + skipped
        summary = (extra_findings[0].message if extra_findings
                   else f"nothing could be linted: {bad[0].error}" if len(bad) == 1
                   else f"none of the {len(bad)} files could be linted")
        if not extra_findings and not errors:
            findings.append(Finding("QA904", summary, hint="qassert lint reads Python source and Python notebooks.",
                                    location={"path": skipped[0].path}))
    elif not docs:
        verdict, summary = "error", "no Python files or notebooks to lint"
    elif failing:
        verdict = "fail"
        summary = f"{total} finding{'s' if total != 1 else ''} in {where} ({parts}; {target})"
    elif errors or partial:
        verdict = "inconclusive"
        bad = len(errors) + len(partial)
        summary = (f"{bad} file{'s' if bad != 1 else ''} could not be linted completely; "
                   + (f"{total} finding{'s' if total != 1 else ''} ({parts}) below the fail-on level"
                      if total else "no finding in the rest") + f" ({target})")
    else:
        verdict = "pass"
        summary = (f"no Qiskit drift found in {where}" if not total
                   else f"{total} finding{'s' if total != 1 else ''} in {where} ({parts}), none at or above "
                        f"fail-on '{cfg.fail_on}'") + f" ({len(cfg.rules)} rules, {target})"
    if fix and fixed:
        summary += f"; {fixed} fixed"
    if skipped and verdict != "error":
        summary += f"; {len(skipped)} non-Python notebook{'s' if len(skipped) != 1 else ''} skipped"
    metrics = {"files": len(docs), "files_linted": linted, "findings": total, "errors": counts["error"],
               "warnings": counts["warning"], "infos": counts["info"], "fixable": fixable}
    if fix:
        metrics["fixed"] = fixed
    details: dict[str, Any] = {
        "target": cfg.target_info,
        "fail_on": cfg.fail_on,
        "rules": list(cfg.rules),
        "files": files,
        "location_convention": "line and column are 1-based; column counts characters; in a notebook they are "
                               "relative to the code cell `cell` (1-based position among all cells)",
    }
    return CheckResult("lint", verdict, summary, confidence="none", metrics=metrics, findings=findings,
                       details=details)


def input_error_result(exc: LintInputError) -> CheckResult:
    return CheckResult("lint", "error", exc.message, confidence="none",
                       findings=[Finding("QA904", exc.message, hint=exc.hint)])


# --------------------------------------------------------------------------------------------
# Public entry points
# --------------------------------------------------------------------------------------------

def lint_source(source: str, *, filename: str | None = None, kind: str | None = None,
                qiskit_version: str | None = None, package_versions: dict[str, str] | None = None,
                select: Iterable[str] | None = None, ignore: Iterable[str] | None = None,
                fail_on: str = "warning", fix: bool = False) -> CheckResult:
    """Lint Python source text or notebook JSON text. Never touches the file system.

    ``kind`` is "python" or "notebook" (default: from ``filename``'s extension, else notebook when
    the text is JSON with a ``cells`` member). With ``fix=True`` the safe rewrites are applied to
    the text; the result then reports what is left and ``details.fixed_source`` holds the new text.
    """
    try:
        cfg = make_config(qiskit_version=qiskit_version, package_versions=package_versions, select=select,
                          ignore=ignore, fail_on=fail_on)
        if not isinstance(source, str):
            raise LintInputError("source must be text")
        if kind not in (None, "python", "notebook"):
            raise LintInputError(f"kind must be 'python' or 'notebook'; got {kind!r}")
    except LintInputError as exc:
        return input_error_result(exc)
    path = filename or "<source>"
    doc = lint_document(path, source, kind or detect_kind(source, filename), cfg, fix=fix)
    result = build_result([doc], cfg, fix=fix)
    if fix:
        result.details["fixed_source"] = doc.text if doc.changed else None
    return result


def read_text(path: str) -> str:
    with open(path, "rb") as fh:
        raw = fh.read()
    if path.lower().endswith(".ipynb"):
        return raw.decode("utf-8-sig")
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    return raw.decode(encoding)


def collect(paths: Sequence[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """Expand directories; returns (files, [(path, problem)])."""
    files: list[str] = []
    problems: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(p: str) -> None:
        key = os.path.abspath(p)
        if key not in seen:
            seen.add(key)
            files.append(p)

    for path in paths:
        if os.path.isdir(path):
            for root, dirs, names in os.walk(path):
                dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in _SKIP_DIRS)
                for name in sorted(names):
                    if name.endswith((".py", ".ipynb")):
                        add(os.path.join(root, name))
        elif os.path.isfile(path):
            add(path)
        else:
            problems.append((path, "no such file or directory"))
    return files, problems


def lint_paths(paths: Sequence[str], *, qiskit_version: str | None = None,
               package_versions: dict[str, str] | None = None, select: Iterable[str] | None = None,
               ignore: Iterable[str] | None = None, fail_on: str = "warning", fix: bool = False) -> CheckResult:
    """Lint files and directories (``*.py`` and ``*.ipynb``, recursively). Files are read, never run.

    With ``fix=True`` the safe rewrites are written back to the files that change.
    """
    try:
        cfg = make_config(qiskit_version=qiskit_version, package_versions=package_versions, select=select,
                          ignore=ignore, fail_on=fail_on)
    except LintInputError as exc:
        return input_error_result(exc)
    files, problems = collect([os.fspath(p) for p in paths])
    docs: list[Document] = []
    for path, problem in problems:
        doc = Document(path, "", "python", status="error", error=problem)
        doc.findings = [Finding("QA904", f"{path}: {problem}", location={"path": path})]
        docs.append(doc)
    for path in files:
        shown = path.replace(os.sep, "/")
        try:
            text = read_text(path)
        except (OSError, UnicodeError, SyntaxError, LookupError) as exc:
            doc = Document(shown, "", "python", status="error", error=f"cannot read: {exc}")
            doc.findings = [Finding("QA904", f"{shown}: cannot read: {exc}", location={"path": shown})]
            docs.append(doc)
            continue
        doc = lint_document(shown, text, "notebook" if path.lower().endswith(".ipynb") else "python", cfg, fix=fix)
        if fix and doc.changed:
            try:
                with open(path, "w", encoding="utf-8", newline="") as fh:
                    fh.write(doc.text)
            except OSError as exc:
                doc.changed, doc.fixed = False, 0
                doc.error = f"fixes not written: {exc}"
        docs.append(doc)
    return build_result(docs, cfg, fix=fix)


def render_text(result: CheckResult) -> str:
    """Human-readable report: one block per finding, then the summary."""
    d = result.to_dict()
    lines: list[str] = []
    for f in d["findings"]:
        loc = f.get("location") or {}
        where = loc.get("path", "")
        if "cell" in loc:
            where += f":cell {loc['cell']}"
        if "line" in loc:
            where += f":{loc['line']}:{loc.get('column', 1)}"
        lines.append(f"{where}: {f['code']} {f['severity']}: {f['message']}".lstrip(": "))
        if f.get("hint"):
            hint = f["hint"].split("\n")
            lines.append("    fix: " + hint[0])
            lines.extend("         " + h for h in hint[1:])
        data = f.get("data") or {}
        if data.get("fixable"):
            lines.append(f"    autofix (--fix): {data.get('fix')}")
        if data.get("source"):
            lines.append(f"    source: {data['source']}")
    for entry in d["details"].get("files", []):
        if entry.get("fixed"):
            lines.append(f"fixed {entry['fixed']} finding(s) in {entry['path']}")
    lines.append(f"[{result.verdict.upper()}] lint: {result.summary}")
    return "\n".join(lines)
