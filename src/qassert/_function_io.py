"""Text forms of the ``assert_function`` arguments, for the command line.

``parse_register("a=0-3")``, ``parse_qubits("4,6-7")``, ``load_truth_table(text or .json path)``.
Nothing here is needed by the Python API.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from qassert.io import QAssertInputError

_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def parse_qubits(text: str, what: str = "qubits") -> list[int]:
    """``"0-3"``, ``"0,1,5"``, ``"3-0"`` (descending), ``"0-2,7"`` as a list of qubit indices."""
    out: list[int] = []
    for part in str(text).replace(" ", "").split(","):
        if part == "":
            continue
        match = re.fullmatch(r"(\d+)(?:-(\d+))?", part)
        if not match:
            raise QAssertInputError(
                f"{what}: cannot read {part!r} as a qubit index or range",
                hint="Use indices and inclusive ranges, e.g. 0-3 or 0,1,5 or 3-0 (most significant qubit last).",
            )
        first = int(match.group(1))
        last = first if match.group(2) is None else int(match.group(2))
        step = 1 if last >= first else -1
        out.extend(range(first, last + step, step))
    if not out:
        raise QAssertInputError(f"{what}: no qubits given")
    return out


def parse_register(text: str, what: str) -> tuple[str | None, Any]:
    """``(name or None, qubits)`` from ``"0-3"``, ``"a=0-3"`` or ``"a"`` (a register of the circuit: the
    qubits are then the name itself, resolved by the check)."""
    text = str(text).strip()
    if "=" in text:
        name, _, rest = text.partition("=")
        name = name.strip()
        if not _NAME.match(name):
            raise QAssertInputError(f"{what}: {name!r} is not a valid register name")
        return name, parse_qubits(rest, what)
    if _NAME.match(text):
        return None, text
    return None, parse_qubits(text, what)


def registers(specs: list[str] | None, what: str) -> Any:
    """The ``inputs=`` / ``outputs=`` value for repeated ``--inputs`` / ``--outputs`` options."""
    if not specs:
        return None
    parsed = [parse_register(s, what) for s in specs]
    if len(parsed) == 1 and parsed[0][0] is None:
        return parsed[0][1]
    if all(name is not None for name, _ in parsed):
        names = [name for name, _ in parsed]
        if len(set(names)) != len(names):
            raise QAssertInputError(f"{what}: register names must be distinct, got {names}")
        return {name: qubits for name, qubits in parsed}
    if any(name is not None for name, _ in parsed):
        raise QAssertInputError(f"{what}: name every register (a=0-3) or none of them")
    return [qubits for _, qubits in parsed]


def flat(specs: list[str] | None, what: str) -> list[int] | None:
    if not specs:
        return None
    out: list[int] = []
    for s in specs:
        out += parse_qubits(s, what)
    return out


def bit_order(text: str | None) -> Any:
    """``"big"``, ``"little"`` or ``"a=big,b=little"``."""
    if text is None:
        return None
    text = text.strip()
    if "=" not in text:
        return text
    out = {}
    for part in text.split(","):
        name, _, value = part.partition("=")
        out[name.strip()] = value.strip()
    return out


def load_truth_table(spec: Any) -> Any:
    """A truth table from JSON text or a ``.json`` file: an object ``{"x": f(x)}`` or an array."""
    if not isinstance(spec, str):
        return spec
    text = spec.strip()
    if text.lower().endswith(".json") and "\n" not in text and not text.startswith(("{", "[")):
        path = Path(text)
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise QAssertInputError(f"cannot read truth table file {spec!r}: {exc.strerror or exc}") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise QAssertInputError(
            f"truth table is not valid JSON: {exc}",
            hint='Give an object like {"00": 0, "01": 1, "10": 1, "11": 0} (keys and values: binary numerals of '
            "the register width, or decimal numbers; null = don't care) or an array with entry x = f(x).",
        ) from None
    if not isinstance(data, (dict, list)):
        raise QAssertInputError("truth table must be a JSON object or array")
    return data
