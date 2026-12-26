"""`qassert lint`: find Qiskit API drift in Python source and notebooks, statically.

Code written against an older Qiskit (and most code a language model writes) uses functions that
Qiskit 1.0 and 2.0 removed: ``execute``, ``qiskit.Aer``, ``qc.cnot``, ``c_if``, V1 primitives ...
The linter finds them in the source text, says in which version each was deprecated and removed
(with a link to the release notes), gives the concrete replacement, and can apply the rewrites
that are provably equivalent (``fix=True``).

It parses the text with ``ast`` and never imports or runs it. See ``docs/lint-rules.md`` for every
rule and DESIGN.md ("Lint") for the design.

    from qassert.lint import lint_source, lint_paths, to_sarif

    result = lint_source("from qiskit import execute\\n")      # CheckResult, tool "lint"
    result = lint_paths(["src", "notebooks/demo.ipynb"], qiskit_version="2.1")
    sarif = to_sarif(result)
"""

from __future__ import annotations

from qassert.lint._engine import (
    FAIL_ON,
    LATEST_QISKIT,
    PACKAGES,
    LintFinding,
    LintInputError,
    lint_paths,
    lint_source,
    render_text,
)
from qassert.lint.rules import RULES, Rule
from qassert.lint.sarif import to_sarif

__all__ = ["lint_source", "lint_paths", "to_sarif", "render_text", "RULES", "Rule", "LintFinding",
           "LintInputError", "FAIL_ON", "PACKAGES", "LATEST_QISKIT", "rules_table"]


def rules_table() -> list[dict]:
    """Every rule as plain data (id, name, versions, sources, precision ...)."""
    return [rule.to_dict() for rule in RULES.values()]
