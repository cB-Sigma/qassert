"""qassert: deterministic checks for quantum circuits, built for AI coding agents and CI.

Imports are lazy (PEP 562) so that loading the pytest plugin, which pytest does in
every run, does not pull in qiskit.
"""

from __future__ import annotations

from typing import Any

from qassert._version import __version__

__all__ = ["__version__", "assert_state", "trace", "equiv", "cost", "assert_function", "CheckResult", "Finding"]

_LAZY = {
    "assert_state": ("qassert.core.states", "assert_state"),
    "trace": ("qassert.core.trace", "trace"),
    "equiv": ("qassert.core.equiv", "equiv"),
    "cost": ("qassert.core.cost", "cost"),
    "assert_function": ("qassert.core.function", "assert_function"),
    "run_check": ("qassert._deadline", "run_check"),
    "CheckResult": ("qassert.result", "CheckResult"),
    "Finding": ("qassert.result", "Finding"),
}


def __getattr__(name: str) -> Any:
    if name == "certificate":  # the submodule qassert.certificate (proof certificates)
        import importlib

        return importlib.import_module("qassert.certificate")
    if name in _LAZY:
        import importlib

        module, attr = _LAZY[name]
        value = getattr(importlib.import_module(module), attr)
        globals()[name] = value
        return value
    raise AttributeError(f"module 'qassert' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
