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

NAMED_STATES = ("zero", "one", "plus", "minus", "bell", "phi+", "phi-", "psi+", "psi-", "ghz", "w")
QASM_SUFFIXES = (".qasm", ".qasm2", ".qasm3")
_PY_SPEC = re.compile(r"^(?P<path>.+\.py)(?::(?P<var>[A-Za-z_][A-Za-z0-9_]*))?$")
# Targets whose norm (or probability sum) is within this of 1 are renormalised,
# so rounded literals like 0.7071 work; anything further off is an input error.
NORM_TOLERANCE = 1e-3
_VERSION = re.compile(r"^\s*OPENQASM\s+(\d+)(?:\.(\d+))?\s*;", re.MULTILINE)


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


def parse_qasm(text: str, *, include_dirs: list[str] | None = None):
    """Parse OpenQASM 2 or 3 text into a QuantumCircuit."""
    if not isinstance(text, str) or not text.strip():
        raise QAssertInputError("empty QASM text", hint="Pass an OpenQASM 2 or 3 program as a string.")
    version = qasm_version(text)
    if version == 3:
        return _parse_qasm3(text)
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


def _parse_qasm3(text: str):
    from qiskit import qasm3

    try:
        return qasm3.loads(text)
    except Exception as exc:
        if type(exc).__name__ == "MissingOptionalLibraryError" or "qiskit_qasm3_import" in str(exc):
            raise QAssertInputError(
                "OpenQASM 3 parsing needs the optional package 'qiskit_qasm3_import'",
                hint="Run `pip install qiskit_qasm3_import`, or send OpenQASM 2 "
                     "(qiskit.qasm2.dumps(circuit)) instead.",
            ) from exc
        raise QAssertInputError(f"could not parse OpenQASM 3: {exc}",
                                hint="Check the program against OpenQASM 3 syntax; "
                                     "include \"stdgates.inc\" for standard gates.") from exc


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

    def realise(name: str, obj: Any):
        if isinstance(obj, QuantumCircuit):
            return obj
        if callable(obj):
            try:
                obj = obj()
            except TypeError as exc:
                raise QAssertInputError(f"{path}:{name} is callable but needs arguments: {exc}") from exc
            except Exception as exc:
                raise QAssertInputError(f"calling {path}:{name}() raised {type(exc).__name__}: {exc}") from exc
            if isinstance(obj, QuantumCircuit):
                return obj
        raise QAssertInputError(
            f"{path}:{name} is not a QuantumCircuit (got {type(obj).__name__})",
            hint="Point at a module-level QuantumCircuit or a zero-argument function returning one.",
        )

    if var is not None:
        if var not in namespace:
            raise QAssertInputError(f"{path} defines no name {var!r}")
        return realise(var, namespace[var])

    circuits = [k for k, v in namespace.items() if isinstance(v, QuantumCircuit) and not k.startswith("_")]
    if len(circuits) == 1:
        return namespace[circuits[0]]
    for fname in ("build", "circuit"):
        if callable(namespace.get(fname)) and not isinstance(namespace.get(fname), QuantumCircuit):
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
    """Return a QuantumCircuit from ``source``.

    ``source`` may be:

    * a ``qiskit.QuantumCircuit`` (returned unchanged);
    * OpenQASM 2 or 3 text (detected by its ``OPENQASM`` header, a ``;`` or a newline);
    * a path to a ``.qasm`` / ``.qasm2`` / ``.qasm3`` file (version from its header);
    * a path to a ``.py`` file, optionally ``file.py:NAME``. Without ``NAME`` the
      module's single module-level QuantumCircuit is used, else a zero-argument
      ``build()`` or ``circuit()`` function. **This executes the file.**

    Raises QAssertInputError on anything else.
    """
    from qiskit import QuantumCircuit

    if isinstance(source, QuantumCircuit):
        return source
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
        return _load_python(Path(m.group("path")), m.group("var"))

    if text.lower().endswith(QASM_SUFFIXES) and "\n" not in text and "OPENQASM" not in text:
        if not allow_files:
            raise QAssertInputError("loading circuits from files is disabled here",
                                    hint="Send the OpenQASM program text itself.")
        path = Path(text)
        if not path.is_file():
            raise QAssertInputError(f"no such file: {text}")
        try:
            content = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise QAssertInputError(f"could not read {text}: {exc}") from exc
        return parse_qasm(content, include_dirs=[str(path.parent.resolve())])

    if _looks_like_qasm(text):
        return parse_qasm(text)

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
    norm = float(np.linalg.norm(vec))
    if abs(norm - 1.0) > NORM_TOLERANCE:
        raise QAssertInputError(
            f"statevector is not normalised (norm {norm:.6g})",
            hint="Divide every amplitude by the norm, e.g. use 1/sqrt(2) = 0.7071067811865476.",
        )
    return vec / norm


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
        if v < 0:
            raise QAssertInputError(f"probability for {k!r} is negative")
        out[key] = out.get(key, 0.0) + float(v)
    if num_qubits is not None and width != num_qubits:
        raise QAssertInputError(f"bitstrings have {width} bits but {num_qubits} qubits were expected")
    total = sum(out.values())
    if abs(total - 1.0) > NORM_TOLERANCE:
        raise QAssertInputError(f"probabilities sum to {total:.6g}, not 1")
    return {k: v / total for k, v in out.items()}


def load_target(spec: Any, num_qubits: int | None = None, *, allow_files: bool = True,
                allow_python: bool = True):
    """Normalise a target-state spec for ``assert_state``.

    Accepts (and returns):

    * a named state ``"bell" | "ghz" | "w" | "plus" | "zero"`` -> the lower-case name;
    * a list of amplitudes (numbers, ``[re, im]`` pairs, or ``"a+bj"`` strings),
      as Python data or JSON text -> complex numpy array of length 2**n;
    * a dict bitstring -> probability (Python or JSON text) -> ``dict[str, float]``;
    * a ``Statevector``, numpy array or QuantumCircuit -> unchanged (arrays converted);
    * a path to a ``.json`` file holding one of the above;
    * any circuit source ``load_circuit`` accepts -> QuantumCircuit.

    ``num_qubits`` (optional) is used to check widths. Amplitude lists and
    probability dicts within ``NORM_TOLERANCE`` (1e-3) of normalised are
    renormalised; further off raises. Raises QAssertInputError.
    """
    from qiskit import QuantumCircuit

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
    if text.lower() in NAMED_STATES:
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
            if data.strip().lower() in NAMED_STATES:
                return data.strip().lower()
            raise QAssertInputError(f"{text} holds a string that is not a named state")
        return load_target(data, num_qubits)
    try:
        return load_circuit(text, allow_files=allow_files, allow_python=allow_python)
    except QAssertInputError as exc:
        raise QAssertInputError(
            f"target is not a named state, JSON amplitudes/probabilities, or a circuit: {exc.message}",
            hint="Use one of: " + ", ".join(NAMED_STATES)
                 + "; a JSON list of amplitudes like [0.7071, 0, 0, 0.7071]; "
                   "a JSON dict like {\"00\": 0.5, \"11\": 0.5}; or OpenQASM text.",
        ) from exc
