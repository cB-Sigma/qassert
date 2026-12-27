"""The source profile ``qasm2-flat`` of qucert 1.1 (``docs/certificates.md``, section 22).

A certificate may carry the text of an OpenQASM 2 program for a circuit. A
checker parses that text itself and lowers it to the certificate's gate
vocabulary by the rules of section 22; the gate list in the certificate has to
be exactly what comes out. This module is qassert's implementation of those
rules, used to make sure that a text it embeds lowers to the gate list it
certifies:

* :func:`lower`: program text -> ``(num_qubits, gates)``;
* :func:`export`: a gate list -> a program in the profile that lowers to it;
* :func:`read_angle`: a double -> the angle of the format it is read as.

Only what the profile defines is accepted; anything else raises
:class:`OutOfProfile` with the reason (and the certificate then carries no
source text, which it says).
"""

from __future__ import annotations

import math
import re
import struct
from fractions import Fraction
from typing import Any, Sequence

from qassert import certificate as _cert

__all__ = ["FORMAT", "OutOfProfile", "export", "lower", "read_angle"]

FORMAT = "qasm2-flat"
MAX_ANGLE = 2**32
_TWO_PI = struct.unpack(">d", bytes.fromhex("401921fb54442d18"))[0]


class OutOfProfile(Exception):
    """The text (or the gate list) is outside the source profile."""


def _bits(x: float) -> str:
    return struct.pack(">d", x).hex()


def read_angle(x: float, max_k: int, gphase: bool = False) -> Any:
    """The angle a double is read as (section 16.3): ``[m, k, f]`` when the rule of section 5 holds for the
    nearest grid point, else the double itself, ``{"rad": [num, den], "f": f}``."""
    x = float(x)
    if not math.isfinite(x):
        raise OutOfProfile("an angle is not a finite number")
    f = _bits(x)
    value = Fraction(x)
    if value == 0:
        return [0, 0, f]
    low, high = _cert._pi_bounds()
    tol = Fraction(8 * math.ulp(max(abs(x), _TWO_PI) if gphase else abs(x)))
    if low / 2**max_k >= 2**20 * tol:
        m = (value * 2**max_k / low + Fraction(1, 2)).__floor__()
        k = max_k
        while k > 0 and m % 2 == 0:
            m, k = m // 2, k - 1
        if m == 0:
            k = 0
        grid = Fraction(m, 2**k)
        shift = max(abs(value - low * grid), abs(value - high * grid))
        if shift <= tol and (m != 0 or gphase):
            return [_cert._integer(m), k, f]
    if abs(value) >= MAX_ANGLE:
        raise OutOfProfile("an angle that is not a dyadic multiple of pi is 2^32 or more in magnitude")
    return {"rad": [_cert._integer(value.numerator), _cert._integer(value.denominator)], "f": f}


# --------------------------------------------------------------------------- the gate table (section 22.3)

_HALF_PI = "half_pi"
#: statement name -> (vocabulary gate, controls, targets, parameters: indices into the statement's parameters)
TABLE: dict[str, tuple[str, int, int, tuple[Any, ...]]] = {
    **{name: (name, 0, 1, ()) for name in ("x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg")},
    "swap": ("swap", 0, 2, ()),
    "cx": ("x", 1, 1, ()), "CX": ("x", 1, 1, ()), "cy": ("y", 1, 1, ()), "cz": ("z", 1, 1, ()),
    "ch": ("h", 1, 1, ()), "csx": ("sx", 1, 1, ()),
    "ccx": ("x", 2, 1, ()), "c3x": ("x", 3, 1, ()), "c4x": ("x", 4, 1, ()),
    "cswap": ("swap", 1, 2, ()),
    "p": ("p", 0, 1, (0,)), "u1": ("p", 0, 1, (0,)),
    "rz": ("rz", 0, 1, (0,)), "rx": ("rx", 0, 1, (0,)), "ry": ("ry", 0, 1, (0,)), "rzz": ("rzz", 0, 2, (0,)),
    "u3": ("u", 0, 1, (0, 1, 2)), "u": ("u", 0, 1, (0, 1, 2)), "U": ("u", 0, 1, (0, 1, 2)),
    "u2": ("u", 0, 1, (_HALF_PI, 0, 1)),
    "cp": ("p", 1, 1, (0,)), "cu1": ("p", 1, 1, (0,)),
    "crz": ("rz", 1, 1, (0,)), "crx": ("rx", 1, 1, (0,)), "cry": ("ry", 1, 1, (0,)),
    "cu3": ("u", 1, 1, (0, 1, 2)),
}
_PARAMETERS = {name: sum(1 for i in entry[3] if i != _HALF_PI) for name, entry in TABLE.items()}
#: (vocabulary gate, controls) -> the statement :func:`export` writes
_EXPORT = {
    **{(name, 0): name for name in ("x", "y", "z", "h", "s", "sdg", "t", "tdg", "sx", "sxdg", "swap", "p", "rz",
                                    "rx", "ry", "rzz")},
    ("x", 1): "cx", ("y", 1): "cy", ("z", 1): "cz", ("h", 1): "ch", ("sx", 1): "csx", ("x", 2): "ccx",
    ("x", 3): "c3x", ("x", 4): "c4x", ("swap", 1): "cswap", ("p", 1): "cp", ("rz", 1): "crz", ("rx", 1): "crx",
    ("ry", 1): "cry", ("u", 0): "u3", ("u", 1): "cu3",
}

# --------------------------------------------------------------------------- expressions (section 22.2)

_TOKEN = re.compile(r"\s*(?:(?P<number>(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)|(?P<pi>pi\b)|(?P<op>[-+*/()]))")


def _evaluate(text: str) -> float:
    tokens: list[tuple[str, str]] = []
    position = 0
    text = text.strip()
    while position < len(text):
        match = _TOKEN.match(text, position)
        if match is None:
            raise OutOfProfile(f"cannot read the expression {text!r}")
        kind = match.lastgroup or ""
        tokens.append((kind, match.group(kind)))
        position = match.end()
    index = 0

    def peek() -> str:
        return tokens[index][1] if index < len(tokens) and tokens[index][0] == "op" else ""

    def atom() -> float:
        nonlocal index
        if index >= len(tokens):
            raise OutOfProfile(f"the expression {text!r} is incomplete")
        kind, value = tokens[index]
        index += 1
        if kind == "number":
            return float(value)
        if kind == "pi":
            return math.pi
        if value == "(":
            inner = total()
            if peek() != ")":
                raise OutOfProfile(f"unbalanced parentheses in {text!r}")
            index += 1
            return inner
        if value == "-":
            return -atom()
        if value == "+":
            return atom()
        raise OutOfProfile(f"cannot read the expression {text!r}")

    def product() -> float:
        nonlocal index
        left = atom()
        while peek() in ("*", "/"):
            op = peek()
            index += 1
            right = atom()
            if op == "/" and right == 0:
                raise OutOfProfile(f"division by zero in {text!r}")
            left = left * right if op == "*" else left / right
        return left

    def total() -> float:
        nonlocal index
        left = product()
        while peek() in ("+", "-"):
            op = peek()
            index += 1
            right = product()
            left = left + right if op == "+" else left - right
        return left

    result = total()
    if index != len(tokens):
        raise OutOfProfile(f"cannot read the expression {text!r}")
    if not math.isfinite(result):
        raise OutOfProfile(f"the expression {text!r} has no finite value")
    return result


def _split(text: str) -> list[str]:
    """``text`` split at the commas outside parentheses."""
    parts, depth, start = [], 0, 0
    for i, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    parts.append(text[start:])
    return parts


# --------------------------------------------------------------------------- lowering (section 22)

_NAME = r"[a-z][A-Za-z0-9_]*"
_DECL = re.compile(rf"(qreg|creg)\s+({_NAME})\s*\[\s*([0-9]+)\s*\]$")
_ARG = re.compile(rf"({_NAME})(?:\s*\[\s*([0-9]+)\s*\])?$")
_GATE = re.compile(r"([A-Za-z][A-Za-z0-9_]*)\s*(?:\((.*)\))?\s*(.*)$", re.S)


def lower(text: str, max_k: int) -> tuple[int, list[dict[str, Any]]]:
    """The circuit a program in the profile denotes: ``(num_qubits, gates)``. Raises :class:`OutOfProfile`."""
    if not text.isascii():
        raise OutOfProfile("the program is not ASCII")
    body = "\n".join(line.split("//", 1)[0] for line in text.split("\n"))
    statements = [part.strip() for part in body.split(";")]
    if statements and statements[-1] == "":
        statements.pop()
    else:
        raise OutOfProfile("the program does not end with ';'")
    if not statements or re.fullmatch(r"OPENQASM\s+2\.0", statements[0]) is None:
        raise OutOfProfile("the program does not start with 'OPENQASM 2.0;'")
    statements = statements[1:]
    if statements and re.fullmatch(r'include\s+"qelib1\.inc"', statements[0]):
        statements = statements[1:]
    registers: dict[str, tuple[str, int, int]] = {}
    n = 0
    gates: list[dict[str, Any]] = []
    measured: set[int] = set()

    def operands(text: str, kind: str) -> list[list[int]]:
        out = []
        for part in _split(text):
            match = _ARG.match(part.strip())
            if match is None or match.group(1) not in registers or registers[match.group(1)][0] != kind:
                raise OutOfProfile(f"cannot read the operand {part.strip()!r}")
            _, offset, size = registers[match.group(1)]
            if match.group(2) is None:
                out.append([offset + i for i in range(size)])
            else:
                if int(match.group(2)) >= size:
                    raise OutOfProfile(f"the operand {part.strip()!r} is out of range")
                out.append([offset + int(match.group(2))])
        return out

    def broadcast(args: list[list[int]], whole: list[bool]) -> list[list[int]]:
        sizes = {len(a) for a, w in zip(args, whole) if w}
        if len(sizes) > 1:
            raise OutOfProfile("registers of different sizes in one statement")
        count = sizes.pop() if sizes else 1
        return [[a[i] if w else a[0] for a, w in zip(args, whole)] for i in range(count)]

    def is_whole(text: str) -> list[bool]:
        return ["[" not in part for part in _split(text)]

    for statement in statements:
        if statement == "":
            raise OutOfProfile("an empty statement")
        declaration = _DECL.match(statement)
        if declaration:
            kind, name, size = declaration.group(1), declaration.group(2), int(declaration.group(3))
            if name in registers or size < 1:
                raise OutOfProfile(f"cannot declare the register {name!r}")
            if kind == "qreg":
                if gates or measured:
                    raise OutOfProfile("a qreg is declared after the first gate")
                registers[name] = (kind, n, size)
                n += size
                if n > 16384:
                    raise OutOfProfile("more than 16384 qubits")
            else:
                registers[name] = (kind, 0, size)
            continue
        if statement.startswith("barrier") and re.match(r"barrier\b", statement):
            operands(statement[7:], "qreg")
            continue
        if re.match(r"measure\b", statement):
            left, arrow, right = statement[7:].partition("->")
            if not arrow:
                raise OutOfProfile("cannot read a measure statement")
            qubits, bits = operands(left, "qreg"), operands(right, "creg")
            if len(qubits) != 1 or len(bits) != 1 or len(qubits[0]) != len(bits[0]):
                raise OutOfProfile("cannot read a measure statement")
            measured.update(qubits[0])
            continue
        match = _GATE.match(statement)
        name = match.group(1) if match else ""
        if match is None or (name not in TABLE and name != "id" and name != "cu"):
            raise OutOfProfile(f"the statement {statement.split()[0] if statement.split() else ''!r} is not in the profile")
        parameters = [] if match.group(2) is None else [_evaluate(part) for part in _split(match.group(2))]
        args = operands(match.group(3), "qreg")
        calls = broadcast(args, is_whole(match.group(3)))
        if name == "id":
            entry: tuple[str, int, int, tuple[Any, ...]] = ("id", 0, 1, ())
            expected = 0
        elif name == "cu":
            entry = ("u", 1, 1, (0, 1, 2))
            expected = 4
        else:
            entry = TABLE[name]
            expected = _PARAMETERS[name]
        vocabulary, controls, targets, spec = entry
        if len(parameters) != expected or len(args) != controls + targets:
            raise OutOfProfile(f"wrong number of parameters or operands for '{name}'")
        for qubits in calls:
            if len(set(qubits)) != len(qubits):
                raise OutOfProfile(f"'{name}' is applied to the same qubit twice")
            if measured.intersection(qubits):
                raise OutOfProfile("a gate follows a measurement of its qubit: only final measurements are in the profile")
            if name == "id":
                continue
            gate: dict[str, Any] = {"g": vocabulary, "q": qubits[controls:]}
            if controls:
                gate["c"] = sorted([q, 1] for q in qubits[:controls])
            if spec:
                gate["a"] = [[1, 1] if i == _HALF_PI else read_angle(parameters[i], max_k) for i in spec]
            gates.append(gate)
            if name == "cu":
                gates.append({"g": "gphase", "q": [], "c": gate["c"], "a": [read_angle(parameters[3], max_k, True)]})
    if n == 0:
        raise OutOfProfile("the program declares no qubits")
    return n, gates


# --------------------------------------------------------------------------- export


def _literal(angle: Any) -> str:
    f = angle.get("f") if isinstance(angle, dict) else (angle[2] if len(angle) == 3 else None)
    if f is None:
        raise OutOfProfile("an angle that was not read from a float has no literal")
    x = struct.unpack(">d", bytes.fromhex(f))[0]
    return repr(x)


def export(num_qubits: int, gates: Sequence[dict[str, Any]]) -> str:
    """A program in the profile whose lowering is ``(num_qubits, gates)``. Raises :class:`OutOfProfile` when
    the gate list has no such program (a gate, a control value or an angle the profile cannot express)."""
    if num_qubits < 1:
        raise OutOfProfile("a circuit without qubits has no program")
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{num_qubits}];"]
    for gate in gates:
        controls = gate.get("c", ())
        name = _EXPORT.get((gate["g"], len(controls)))
        if name is None or any(value != 1 for _, value in controls):
            raise OutOfProfile(f"a '{gate['g']}' gate with these controls has no statement in the profile")
        angles = list(gate.get("a", ()))
        if gate["g"] == "u" and not isinstance(angles[0], dict) and list(angles[0]) == [1, 1]:
            if controls:
                raise OutOfProfile("a controlled u2 has no statement in the profile")
            name, angles = "u2", angles[1:]
        parameters = f"({','.join(_literal(angle) for angle in angles)})" if angles else ""
        operands = ",".join(f"q[{q}]" for q in [c for c, _ in controls] + list(gate["q"]))
        lines.append(f"{name}{parameters} {operands};")
    return "\n".join(lines) + "\n"
