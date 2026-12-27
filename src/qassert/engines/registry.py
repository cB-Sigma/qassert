"""Engine registry: built-in engines, engines registered at run time, and plugins.

* Built-in engines are known by name from import time and instantiated on
  first use (their modules import qiskit / numpy / mqt.qcec).
* ``register(engine)`` adds an engine object for this process.
* Third-party engines are discovered lazily, once, through the entry-point
  group ``qassert.engines`` (``importlib.metadata``; qassert's own entries for
  the built-ins are skipped). An entry point resolves to
  an :class:`~qassert.engines.base.Engine` instance, an ``Engine`` subclass or
  a zero-argument callable returning an instance. A plugin that fails to load,
  does not conform to the interface or reuses a taken name is skipped and
  reported by ``available(details=True)``; it never makes a check fail.
  Set ``QASSERT_ENGINE_PLUGINS=0`` to disable discovery, or
  ``QASSERT_DISABLE_ENGINES=name,name`` to skip particular plugins (built-ins
  cannot be disabled).

qassert's own adapters for optional back ends (``aer`` for Qiskit Aer, ``mps``
for matrix-product states), its exact-arithmetic engine (``exact``,
guarantee ``proven``) and its proof engines (``tableau``, ``phasepoly``,
``interval``, ``symbolic``, ``zx``: the proof methods of the certificate format,
guarantee ``proven``, see :mod:`qassert.engines.proof`) are declared in
qassert's own entry-point group and are plugins in every respect: they take part in ``auto`` (each from the width
its capabilities state; ``exact`` only on request) and lose an exact tie
to a built-in engine. ``aer`` is only usable when ``qiskit-aer`` is installed
(``pip install qassert[aer]``); without it, it is listed as a plugin that
failed to load.

Importing this module is cheap: nothing heavy is imported until an engine is
requested.
"""

from __future__ import annotations

import os
import threading
from typing import Any

from qassert.engines.base import RESERVED_NAMES, Engine, validate

__all__ = ["register", "unregister", "get", "available", "names", "refresh", "ENTRY_POINT_GROUP", "EngineNotFound"]

ENTRY_POINT_GROUP = "qassert.engines"

#: Built-in engines: name -> (module, class). Order is the order of ``available()``.
_BUILTINS: dict[str, tuple[str, str]] = {
    "statevector": ("qassert.engines.statevector", "StatevectorEngine"),
    "stabilizer": ("qassert.engines.stabilizer", "StabilizerEngine"),
    "qcec": ("qassert.engines.qcec", "QcecEngine"),
    "branch": ("qassert.engines.branch", "BranchEngine"),
}

_lock = threading.RLock()
_instances: dict[str, Engine] = {}  # loaded engines by name
_sources: dict[str, str] = {}  # name -> "builtin" | "runtime" | "entry-point:<dist or value>"
_builtin_errors: dict[str, str] = {}
_plugin_failures: list[dict[str, Any]] = []
_discovered = False


class EngineNotFound(KeyError):
    """No usable engine has this name."""

    def __init__(self, name: str, reason: str | None = None) -> None:
        super().__init__(name)
        self.name = name
        self.reason = reason

    def __str__(self) -> str:
        return self.reason or f"no engine named {self.name!r}"


def _plugins_enabled() -> bool:
    return os.environ.get("QASSERT_ENGINE_PLUGINS", "1").strip().lower() not in ("0", "false", "no", "off")


def _disabled() -> frozenset[str]:
    """Plugin names listed in ``QASSERT_DISABLE_ENGINES`` (comma- or space-separated)."""
    raw = os.environ.get("QASSERT_DISABLE_ENGINES", "")
    return frozenset(part.strip() for part in raw.replace(",", " ").split() if part.strip())


def _load_builtin(name: str) -> Engine | None:
    if name in _instances:
        return _instances[name]
    if name in _builtin_errors:
        return None
    module, cls = _BUILTINS[name]
    try:
        import importlib

        engine = getattr(importlib.import_module(module), cls)()
    except Exception as exc:  # noqa: BLE001 - e.g. an optional dependency is missing
        _builtin_errors[name] = f"{type(exc).__name__}: {exc}"
        return None
    _instances[name] = engine
    _sources[name] = "builtin"
    return engine


def _instantiate(obj: Any) -> Any:
    if isinstance(obj, Engine):
        return obj
    if callable(obj):  # an Engine subclass or a factory
        return obj()
    return obj


def _discover() -> None:
    """Load entry-point engines once. Never raises."""
    global _discovered
    with _lock:
        if _discovered:
            return
        _discovered = True
        if not _plugins_enabled():
            return
        try:
            from importlib import metadata

            entry_points = list(metadata.entry_points(group=ENTRY_POINT_GROUP))
        except Exception as exc:  # noqa: BLE001
            _plugin_failures.append(
                {"name": None, "source": "entry-point", "status": "error",
                 "error": f"could not read entry points: {type(exc).__name__}: {exc}"}
            )
            return
        disabled = _disabled()
        for ep in sorted(entry_points, key=lambda e: (str(getattr(e, "name", "")), str(getattr(e, "value", "")))):
            ep_name = str(getattr(ep, "name", "?"))
            source = f"entry-point:{getattr(ep, 'value', ep_name)}"
            if ep_name in _BUILTINS and str(getattr(ep, "value", "")) == ":".join(_BUILTINS[ep_name]):
                continue  # qassert's own declaration of a built-in engine (already known)
            if ep_name in disabled:
                continue  # switched off with QASSERT_DISABLE_ENGINES (not loaded, not reported)

            def failed(error: str, name: str = ep_name, source: str = source) -> None:
                _plugin_failures.append({"name": name, "source": source, "status": "error", "error": error})

            try:
                engine = _instantiate(ep.load())
            except (Exception, SystemExit) as exc:  # noqa: BLE001 - a broken plugin must not break a check
                failed(f"failed to load: {type(exc).__name__}: {exc}")
                continue
            try:
                problems = validate(engine)
            except Exception as exc:  # noqa: BLE001
                problems = [f"validation raised {type(exc).__name__}: {exc}"]
            if problems:
                failed("does not conform to the engine interface: " + "; ".join(problems))
                continue
            name = engine.name
            if name in disabled and name not in _BUILTINS:
                continue
            if name in _BUILTINS:
                failed(f"engine name {name!r} is taken by a built-in engine", name)
                continue
            if name in _instances:
                failed(f"engine name {name!r} is already registered (by {_sources.get(name)})", name)
                continue
            _instances[name] = engine
            _sources[name] = source


def register(engine: Engine, *, replace: bool = False) -> Engine:
    """Register ``engine`` for this process and return it.

    Raises ``ValueError`` when the object does not conform to the interface, or
    when its name is reserved, belongs to a built-in engine, or is already
    registered (unless ``replace=True``; built-ins can never be replaced).
    """
    problems = validate(engine)
    if problems:
        raise ValueError("not a valid engine: " + "; ".join(problems))
    name = engine.name
    with _lock:
        if name in _BUILTINS or name in RESERVED_NAMES:
            raise ValueError(f"engine name {name!r} is reserved for a built-in engine")
        _discover()
        if name in _instances and not replace:
            raise ValueError(f"an engine named {name!r} is already registered (pass replace=True to replace it)")
        _instances[name] = engine
        _sources[name] = "runtime"
    return engine


def unregister(name: str) -> None:
    """Remove an engine added with :func:`register` (built-ins and plugins cannot be removed)."""
    with _lock:
        if _sources.get(name) != "runtime":
            raise ValueError(f"{name!r} is not an engine registered at run time")
        del _instances[name]
        del _sources[name]


def names() -> list[str]:
    """Names of all usable engines: built-ins in their fixed order, then the others sorted."""
    with _lock:
        _discover()
        out = [name for name in _BUILTINS if _load_builtin(name) is not None]
        out += sorted(name for name in _instances if name not in _BUILTINS)
        return out


def get(name: str) -> Engine:
    """The engine called ``name``. Raises :class:`EngineNotFound`."""
    with _lock:
        if name in _BUILTINS:
            engine = _load_builtin(name)
            if engine is None:
                raise EngineNotFound(name, f"built-in engine {name!r} could not be loaded: {_builtin_errors[name]}")
            return engine
        _discover()
        if name in _instances:
            return _instances[name]
    raise EngineNotFound(name)


def source(name: str) -> str | None:
    """Where engine ``name`` comes from: ``"builtin"``, ``"runtime"`` or ``"entry-point:<value>"``."""
    with _lock:
        if name in _BUILTINS:
            return "builtin"
        return _sources.get(name)


def runtime_engines() -> list[Engine]:
    """Engines added with :func:`register` (they exist in this process only)."""
    with _lock:
        return [_instances[name] for name in sorted(_instances) if _sources.get(name) == "runtime"]


def available(details: bool = False) -> list[Any]:
    """Usable engine names; with ``details=True`` one dict per engine *and per failed plugin*.

    Detailed entries are ``{name, source, status: "ok", version, implementation,
    capabilities}`` or ``{name, source, status: "error", error}``.
    """
    usable = names()
    if not details:
        return usable
    out: list[dict[str, Any]] = []
    with _lock:
        for name in usable:
            engine = _instances[name]
            try:
                entry = dict(engine.describe())
            except Exception as exc:  # noqa: BLE001
                entry = {"name": name, "describe_error": f"{type(exc).__name__}: {exc}"}
            entry["name"] = name
            entry["source"] = source(name)
            entry["status"] = "ok"
            out.append(entry)
        for name, error in _builtin_errors.items():
            out.append({"name": name, "source": "builtin", "status": "error", "error": error})
        out.extend(dict(f) for f in _plugin_failures)
    return out


def refresh() -> None:
    """Forget discovered plugins and look for entry points again on next use.

    Built-in instances and run-time registrations are kept.
    """
    global _discovered
    with _lock:
        for name in [n for n, s in _sources.items() if s.startswith("entry-point")]:
            del _instances[name]
            del _sources[name]
        _plugin_failures.clear()
        _builtin_errors.clear()
        _discovered = False
