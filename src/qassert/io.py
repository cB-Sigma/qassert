"""Turn user input (QASM text, files, Python modules, JSON) into circuits and targets.

Core checks take ``QuantumCircuit`` objects; the CLI, the MCP server and the
pytest helpers call this module first.

Security note: loading a ``.py`` file *executes it*. ``load_circuit`` only does
that when ``allow_python=True`` (the CLI default, since the user names the
file). The MCP server never passes paths at all: it only accepts QASM text.
"""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any

# Fallback only: the list of named states is owned by qassert.core.states
# (``NAMED_STATES``); ``named_states()`` / ``io.NAMED_STATES`` read it from there.
_FALLBACK_NAMED_STATES = ("zero", "one", "plus", "minus", "bell", "phi+", "phi-", "psi+", "psi-", "ghz", "w")
QASM_SUFFIXES = (".qasm", ".qasm2", ".qasm3")
_PY_SPEC = re.compile(r"^(?P<path>.+\.py)(?::(?P<var>[A-Za-z_][A-Za-z0-9_]*))?$")
_VERSION = re.compile(r"^\s*OPENQASM\s+(\d+)(?:\.(\d+))?\s*;", re.MULTILINE)


def named_states() -> tuple[str, ...]:
    """Names accepted as targets, from ``qassert.core.states.NAMED_STATES`` (the single source of truth)."""
    try:
        from qassert.core.states import NAMED_STATES as names
    except Exception:  # core unavailable: still give a useful hint
        return _FALLBACK_NAMED_STATES
    return tuple(names)


def __getattr__(name: str) -> Any:  # PEP 562: io.NAMED_STATES stays importable, but lazily
    if name == "NAMED_STATES":
        return named_states()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


class QAssertInputError(ValueError):
    """Input could not be turned into a circuit or target. ``hint`` says what to do."""

    def __init__(self, message: str, hint: str | None = None):
        super().__init__(message)
        self.message = message
        self.hint = hint


def _strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", text)


def _looks_like_qasm(text: str) -> bool:
    return "OPENQASM" in text or ";" in text or "\n" in text


def qasm_version(text: str) -> int | None:
    m = _VERSION.search(_strip_comments(text))
    return int(m.group(1)) if m else None


def parse_qasm(text: str, *, include_dirs: list[str] | None = None, allow_file_includes: bool = True):
    """Parse OpenQASM 2 or 3 text into a QuantumCircuit.

    OpenQASM 2 uses qiskit's ``qasm2`` parser (legacy qelib1 gate set); OpenQASM 3
    uses ``qiskit.qasm3.loads`` (package ``qiskit_qasm3_import``), with
    ``stdgates.inc`` built in and other includes read from ``include_dirs``.
    With ``allow_file_includes=False`` only ``qelib1.inc`` / ``stdgates.inc``
    may be included (nothing is read from disk).
    """
    if not isinstance(text, str) or not text.strip():
        raise QAssertInputError("empty QASM text", hint="Pass an OpenQASM 2 or 3 program as a string.")
    version = qasm_version(text)
    if not allow_file_includes:
        _check_includes(text, version)
        include_dirs = None
    if version == 3:
        return _parse_qasm3(text, include_dirs)
    if version not in (2, None):
        raise QAssertInputError(f"unsupported OpenQASM version {version}", hint="Use OpenQASM 2.0 or 3.0.")
    from qiskit import qasm2

    kwargs: dict[str, Any] = {"custom_instructions": qasm2.LEGACY_CUSTOM_INSTRUCTIONS}
    if include_dirs:
        kwargs["include_path"] = tuple(include_dirs) + tuple(qasm2.LEGACY_INCLUDE_PATH)
    try:
        return qasm2.loads(text, **kwargs)
    except Exception as exc:
        hint = None
        if version is None:
            hint = ("The text has no 'OPENQASM 2.0;' or 'OPENQASM 3.0;' header; it was parsed as OpenQASM 2. "
                    "Start the program with a version header.")
        else:
            hint = "Check the program against OpenQASM 2 syntax; include \"qelib1.inc\" for standard gates."
        raise QAssertInputError(f"could not parse OpenQASM 2: {exc}", hint=hint) from exc


_INCLUDE = re.compile(r'\binclude\s+"(?P<name>[^"]*)"\s*;')
_QASM3_BUILTIN_INCLUDES = ("stdgates.inc",)
_BUILTIN_INCLUDES = {2: ("qelib1.inc",), 3: _QASM3_BUILTIN_INCLUDES}


def _check_includes(text: str, version: int | None) -> None:
    """Refuse includes that would read files (used when file access is disabled, e.g. MCP)."""
    allowed = _BUILTIN_INCLUDES.get(version or 2, ())
    for m in _INCLUDE.finditer(_strip_comments(text)):
        if m.group("name") not in allowed:
            raise QAssertInputError(
                f"include {m.group('name')!r} is not allowed here: only {', '.join(map(repr, allowed))} "
                "can be included when file access is disabled",
                hint="Paste the gate definitions from the include file into the program text.",
            )


def _inline_qasm3_includes(text: str, include_dirs: list[str] | None, depth: int = 0) -> str:
    """Replace ``include "file.inc";`` (other than stdgates.inc) by the file's contents.

    qiskit's OpenQASM 3 importer has no include path, so includes next to a
    ``.qasm3`` file are resolved here. Includes are only read from
    ``include_dirs`` (the file's own directory), never for program text from
    the MCP server.
    """
    if depth > 8:
        raise QAssertInputError("OpenQASM 3 includes are nested more than 8 deep")

    def repl(m: re.Match) -> str:
        name = m.group("name")
        if name in _QASM3_BUILTIN_INCLUDES:
            return m.group(0)
        for d in include_dirs or ():
            path = Path(d) / name
            if path.is_file():
                try:
                    body = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    raise QAssertInputError(f"could not read include {name!r}: {exc}") from exc
                body = _VERSION.sub("", body, count=1)
                return _inline_qasm3_includes(body, include_dirs, depth + 1)
        raise QAssertInputError(
            f"OpenQASM 3 include {name!r} not found",
            hint="Only \"stdgates.inc\" is built in. Put other include files next to the .qasm3 file, "
                 "or paste their gate definitions into the program.",
        )

    return _INCLUDE.sub(repl, text)


def _parse_qasm3(text: str, include_dirs: list[str] | None = None):
    from qiskit import qasm3

    if include_dirs:
        text = _inline_qasm3_includes(text, include_dirs)
    try:
        return qasm3.loads(text)
    except Exception as exc:
        if type(exc).__name__ == "MissingOptionalLibraryError" or "qiskit_qasm3_import" in str(exc):
            raise QAssertInputError(
                "OpenQASM 3 parsing needs the package 'qiskit_qasm3_import'",
                hint="Run `pip install qiskit_qasm3_import` (a qassert dependency), or send OpenQASM 2 "
                     "(qiskit.qasm2.dumps(circuit)) instead.",
            ) from exc
        msg = str(exc).strip()
        hint = ("Check the program against OpenQASM 3 syntax; include \"stdgates.inc\" for standard gates. "
                "qiskit's importer does not support every OpenQASM 3 feature (e.g. for loops, subroutines, "
                "gates outside stdgates.inc such as sxdg); define such gates yourself or export with "
                "qiskit.qasm3.dumps / qiskit.qasm2.dumps.")
        if "not defined" in msg and "stdgates.inc" not in text:
            hint = "Add 'include \"stdgates.inc\";' after the OPENQASM 3.0 header for the standard gates."
        raise QAssertInputError(f"could not parse OpenQASM 3: {msg}", hint=hint) from exc


def _load_python(path: Path, var: str | None):
    import runpy

    from qiskit import QuantumCircuit

    if not path.is_file():
        raise QAssertInputError(f"no such file: {path}")
    try:
        namespace = runpy.run_path(str(path), run_name="__qassert__")
    except SystemExit as exc:
        raise QAssertInputError(f"{path} called sys.exit({exc.code}) while loading") from exc
    except Exception as exc:
        raise QAssertInputError(f"running {path} raised {type(exc).__name__}: {exc}") from exc

    from qassert import convert

    def realise(name: str, obj: Any):
        if isinstance(obj, QuantumCircuit):
            return obj
        if convert.is_foreign(obj):  # a Cirq circuit, a PennyLane tape or QNode
            return convert.to_qiskit(obj)
        if callable(obj):
            try:
                obj, recorded = convert.call_recording(obj)
            except TypeError as exc:
                raise QAssertInputError(f"{path}:{name} is callable but needs arguments: {exc}") from exc
            except Exception as exc:
                raise QAssertInputError(f"calling {path}:{name}() raised {type(exc).__name__}: {exc}") from exc
            if isinstance(obj, QuantumCircuit):
                return obj
            if convert.is_foreign(obj):
                return convert.to_qiskit(obj)
            if recorded is not None:  # a PennyLane quantum function: the operations it queued
                return convert.to_qiskit(recorded)
        raise QAssertInputError(
            f"{path}:{name} is not a QuantumCircuit (got {type(obj).__name__})",
            hint="Point at a module-level QuantumCircuit (or cirq.Circuit, PennyLane QNode / tape) or a "
                 "zero-argument function returning one (or a PennyLane quantum function).",
        )

    if var is not None:
        if var not in namespace:
            raise QAssertInputError(f"{path} defines no name {var!r}")
        return realise(var, namespace[var])

    circuits = [k for k, v in namespace.items()
                if (isinstance(v, QuantumCircuit) or convert.is_foreign(v)) and not k.startswith("_")]
    if len(circuits) == 1:
        return realise(circuits[0], namespace[circuits[0]])
    for fname in ("build", "circuit"):
        if callable(namespace.get(fname)) and fname not in circuits:
            return realise(fname, namespace[fname])
    if len(circuits) > 1:
        raise QAssertInputError(
            f"{path} defines several QuantumCircuits: {', '.join(sorted(circuits))}",
            hint=f"Choose one with '{path}:NAME'.",
        )
    raise QAssertInputError(
        f"{path} defines no module-level QuantumCircuit and no build()/circuit() function",
        hint=f"Use '{path}:NAME' to name the circuit variable or function.",
    )


def load_circuit(source: Any, *, allow_files: bool = True, allow_python: bool = True):
    """Return a QuantumCircuit from ``source`` (see :func:`load_circuit_source` for what is accepted)."""
    return load_circuit_source(source, allow_files=allow_files, allow_python=allow_python)[0]


def _source(data: Any, format: str, name: str | None = None) -> dict[str, Any]:
    from qassert.certificate import source_info

    return source_info(data, format, name)


def _qasm_format(text: str) -> str:
    return "openqasm3" if qasm_version(text) == 3 else "openqasm2"


def load_circuit_source(source: Any, *, allow_files: bool = True, allow_python: bool = True):
    """Return ``(QuantumCircuit, source info or None)`` from ``source``.

    The source info is what a proof certificate records about where a circuit
    came from (``qassert.certificate.source_info``): ``format``
    (``openqasm2``, ``openqasm3``, ``python``), the SHA-256 and size of the
    bytes that were read (the file's bytes; for program text, the text as
    given, in UTF-8) and, for a file, its base name. It is None for a
    ``QuantumCircuit`` object. For a file with includes and for a Python file
    the hash covers that one file only.

    ``source`` may be:

    * a ``qiskit.QuantumCircuit`` (returned unchanged);
    * a ``cirq.Circuit``, a PennyLane tape or a QNode without arguments (converted by
      :func:`qassert.convert.to_qiskit`, default qubit order);
    * OpenQASM 2 or 3 text (detected by its ``OPENQASM`` header, a ``;`` or a newline);
    * a path to a ``.qasm`` / ``.qasm2`` / ``.qasm3`` file (version from its header);
    * a path to a ``.py`` file, optionally ``file.py:NAME``. Without ``NAME`` the
      module's single module-level circuit (QuantumCircuit, cirq.Circuit, PennyLane
      tape or QNode) is used, else a zero-argument ``build()`` or ``circuit()``
      function returning one, or a PennyLane quantum function (the operations it
      records). **This executes the file.**

    Raises QAssertInputError on anything else.
    """
    from qiskit import QuantumCircuit

    if isinstance(source, QuantumCircuit):
        return source, None
    from qassert.convert import is_foreign, to_qiskit

    if is_foreign(source):  # a Cirq circuit, a PennyLane tape or QNode (qassert.convert)
        return to_qiskit(source), None
    if isinstance(source, os.PathLike):
        source = os.fspath(source)
    if not isinstance(source, str):
        raise QAssertInputError(
            f"cannot load a circuit from {type(source).__name__}",
            hint="Pass a QuantumCircuit, OpenQASM text, or a path to a .qasm or .py file.",
        )
    text = source.strip()
    if not text:
        raise QAssertInputError("empty circuit source")

    m = _PY_SPEC.match(text)
    if m and "\n" not in text:
        if not allow_files or not allow_python:
            raise QAssertInputError(
                "loading circuits from Python files is disabled here",
                hint="Send the circuit as OpenQASM text (qiskit.qasm2.dumps(circuit)).",
            )
        circuit = _load_python(Path(m.group("path")), m.group("var"))
        try:
            info = _source(Path(m.group("path")).read_bytes(), "python", Path(m.group("path")).name)
        except OSError:
            info = None
        return circuit, info

    if text.lower().endswith(QASM_SUFFIXES) and "\n" not in text and "OPENQASM" not in text:
        if not allow_files:
            raise QAssertInputError("loading circuits from files is disabled here",
                                    hint="Send the OpenQASM program text itself.")
        path = Path(text)
        if not path.is_file():
            raise QAssertInputError(f"no such file: {text}")
        try:
            raw = path.read_bytes()
            content = raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise QAssertInputError(f"could not read {text}: {exc}") from exc
        circuit = parse_qasm(content, include_dirs=[str(path.parent.resolve())])
        return circuit, _source(raw, _qasm_format(content), path.name)

    if _looks_like_qasm(text):
        circuit = parse_qasm(text, allow_file_includes=allow_files)
        return circuit, _source(source, _qasm_format(text))

    if allow_files and Path(text).exists():
        raise QAssertInputError(
            f"don't know how to load {text!r}",
            hint="Use a .qasm/.qasm2/.qasm3 file, or a .py file (optionally file.py:NAME).",
        )
    raise QAssertInputError(
        f"not OpenQASM text or a known file: {text[:80]!r}",
        hint="Pass OpenQASM text starting with 'OPENQASM 2.0;' or 'OPENQASM 3.0;'"
             + (", or a path to a .qasm or .py file." if allow_files else "."),
    )


# ---------------------------------------------------------------- targets

def _to_complex(value: Any, index: int) -> complex:
    if isinstance(value, bool):
        raise QAssertInputError(f"amplitude {index} is a boolean")
    if isinstance(value, (int, float)):
        return complex(value)
    if isinstance(value, complex):
        return value
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
    ):
        return complex(value[0], value[1])
    if isinstance(value, str):
        try:
            return complex(value.replace(" ", "").replace("i", "j"))
        except ValueError:
            pass
    if hasattr(value, "real") and hasattr(value, "imag"):  # numpy scalars
        return complex(value)
    raise QAssertInputError(
        f"amplitude {index} ({value!r}) is not a number",
        hint="Write amplitudes as numbers, [re, im] pairs, or strings like \"0.7071+0j\".",
    )


def _amplitudes(values: list[Any], num_qubits: int | None):
    import numpy as np

    vec = np.array([_to_complex(v, i) for i, v in enumerate(values)], dtype=complex)
    n = len(vec)
    if n == 0 or n & (n - 1):
        raise QAssertInputError(f"statevector length {n} is not a power of two")
    if num_qubits is not None and n != 2 ** num_qubits:
        raise QAssertInputError(
            f"statevector has length {n} ({int(math.log2(n))} qubits) but {num_qubits} qubits were expected",
            hint="Length must be 2**num_qubits (Qiskit order: index bit i is qubit i).",
        )
    if not np.all(np.isfinite(vec)):
        raise QAssertInputError("statevector contains NaN or infinite amplitudes")
    if not np.any(vec):
        raise QAssertInputError("statevector is all zeros",
                                hint="Give the amplitudes of a normalised state, e.g. [0.7071, 0, 0, 0.7071].")
    # Not renormalised here: the core decides whether a deviation from norm 1
    # is just decimal rounding (renormalised, with an info finding) or an error.
    return vec


def _probabilities(d: dict[Any, Any], num_qubits: int | None) -> dict[str, float]:
    if not d:
        raise QAssertInputError("probability dict is empty")
    out: dict[str, float] = {}
    width = None
    for k, v in d.items():
        key = str(k).replace(" ", "")
        if not key or set(key) - {"0", "1"}:
            raise QAssertInputError(
                f"probability key {k!r} is not a bitstring",
                hint="Keys are bitstrings in Qiskit order (qubit 0 is the rightmost character), e.g. \"01\".",
            )
        if width is None:
            width = len(key)
        elif len(key) != width:
            raise QAssertInputError("probability keys have different lengths")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise QAssertInputError(f"probability for {k!r} is not a number: {v!r}")
        if not math.isfinite(v) or v < 0:
            raise QAssertInputError(f"probability for {k!r} must be a finite number >= 0, got {v!r}")
        if key in out:
            raise QAssertInputError(f"bitstring {key!r} appears more than once in the probability dict")
        out[key] = float(v)
    if num_qubits is not None and width != num_qubits:
        raise QAssertInputError(f"bitstrings have {width} bits but {num_qubits} qubits were expected")
    if not any(out.values()):
        raise QAssertInputError("probabilities are all zero")
    # Not renormalised here; the core checks the sum (rounding-tolerant).
    return out


def load_target(spec: Any, num_qubits: int | None = None, *, allow_files: bool = True,
                allow_python: bool = True, sources: dict[str, Any] | None = None):
    """Normalise a target-state spec for ``assert_state``.

    Accepts (and returns):

    * a named state (see ``named_states()``: ``"bell"``, ``"ghz"``, ``"w"``, ...) -> the lower-case name;
    * a list of amplitudes (numbers, ``[re, im]`` pairs, or ``"a+bj"`` strings),
      as Python data or JSON text -> complex numpy array of length 2**n;
    * a dict bitstring -> probability (Python or JSON text) -> ``dict[str, float]``;
    * a ``Statevector``, numpy array or QuantumCircuit -> unchanged (arrays converted);
    * a ``cirq.Circuit`` or PennyLane tape / QNode -> QuantumCircuit (``qassert.convert``);
    * a path to a ``.json`` file holding one of the above;
    * any circuit source ``load_circuit`` accepts -> QuantumCircuit.

    ``num_qubits`` (optional) is used to check widths. Amplitudes and
    probabilities are validated (format, length, finite, not all zero) but
    **not renormalised**: ``assert_state`` decides whether a norm or sum away
    from 1 is decimal rounding (renormalised, with an info finding) or an
    input error. Raises QAssertInputError.

    ``sources`` (a dict, optional) receives ``sources["target"]``, the source
    info of :func:`load_circuit_source`, when the target is a circuit read
    from program text or a file.
    """
    from qiskit import QuantumCircuit

    from qassert.convert import to_qiskit

    spec = to_qiskit(spec)  # a Cirq circuit or PennyLane tape / QNode becomes a QuantumCircuit
    if isinstance(spec, QuantumCircuit):
        return spec
    try:
        from qiskit.quantum_info import Statevector

        if isinstance(spec, Statevector):
            return spec
    except ImportError:  # pragma: no cover
        pass
    if hasattr(spec, "tolist") and not isinstance(spec, (str, bytes)):
        return _amplitudes(list(spec.tolist()), num_qubits)
    if isinstance(spec, (list, tuple)):
        return _amplitudes(list(spec), num_qubits)
    if isinstance(spec, dict):
        return _probabilities(spec, num_qubits)
    if isinstance(spec, os.PathLike):
        spec = os.fspath(spec)
    if not isinstance(spec, str):
        raise QAssertInputError(f"cannot use {type(spec).__name__} as a target state")

    text = spec.strip()
    names = named_states()
    if text.lower() in names:
        return text.lower()
    if text.startswith(("[", "{")):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise QAssertInputError(f"target looks like JSON but does not parse: {exc}") from exc
        return load_target(data, num_qubits)
    if text.lower().endswith(".json") and "\n" not in text:
        if not allow_files:
            raise QAssertInputError("loading targets from files is disabled here")
        try:
            data = json.loads(Path(text).read_text(encoding="utf-8"))
        except OSError as exc:
            raise QAssertInputError(f"could not read {text}: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise QAssertInputError(f"{text} is not valid JSON: {exc}") from exc
        if isinstance(data, str):
            if data.strip().lower() in names:
                return data.strip().lower()
            raise QAssertInputError(f"{text} holds a string that is not a named state")
        return load_target(data, num_qubits)
    try:
        circuit, info = load_circuit_source(text, allow_files=allow_files, allow_python=allow_python)
        if sources is not None and info is not None:
            sources["target"] = info
        return circuit
    except QAssertInputError as exc:
        raise QAssertInputError(
            f"target is not a named state, JSON amplitudes/probabilities, or a circuit: {exc.message}",
            hint="Use one of: " + ", ".join(names)
                 + "; a JSON list of amplitudes like [0.7071, 0, 0, 0.7071]; "
                   "a JSON dict like {\"00\": 0.5, \"11\": 0.5}; or OpenQASM text.",
        ) from exc


def load_target_for(spec: Any, circuit: Any, *, qubits: Any = None, clbits: Any = None,
                    allow_files: bool = True, allow_python: bool = True, sources: dict[str, Any] | None = None):
    """``load_target`` with the width ``assert_state`` will compare on ``circuit``.

    The width is ``len(qubits)`` when ``qubits`` is given, else the circuit's
    number of qubits. A ``{bitstring: probability}`` target may instead describe
    classical bits (``clbits=`` given, or a dynamic circuit with classical bits):
    its key width is then left to ``assert_state`` to check, which knows what
    the keys refer to.
    """
    width = len(qubits) if qubits else getattr(circuit, "num_qubits", None)
    try:
        return load_target(spec, num_qubits=width, allow_files=allow_files, allow_python=allow_python,
                           sources=sources)
    except QAssertInputError as exc:
        if clbits is None and (qubits or not getattr(circuit, "num_clbits", 0)):
            raise
        try:
            target = load_target(spec, num_qubits=None, allow_files=allow_files, allow_python=allow_python)
        except QAssertInputError:
            raise exc from None
        if isinstance(target, dict):
            return target
        raise exc from None
