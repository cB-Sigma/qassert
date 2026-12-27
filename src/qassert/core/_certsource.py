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

# --------------------------------------------------------------------------- tokens (section 22.1)

MAX_QUBITS = 16384
MAX_GATES = 2**20
MAX_NUMBER_LENGTH = 64
MAX_PARENTHESES = 32
_INTEGER = re.compile(r"(?:0|[1-9][0-9]{0,8})$")
_TOKEN = re.compile(
    r"(?P<space>[ \t\r\n]+)"
    r"|(?P<word>[A-Za-z][A-Za-z0-9_]*)"
    r"|(?P<number>(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?)"
    r'|(?P<string>"qelib1\.inc")'
    r"|(?P<punct>->|[\[\](),;+\-*/])"
)
Token = tuple[str, str]
_END: Token = ("end", "")


def _tokens(text: str) -> list[list[Token]]:
    """The statements of a program, each a list of tokens ``(kind, text)`` without its ``;``."""
    for ch in text:
        if not (" " <= ch <= "~" or ch in "\t\n\r"):
            raise OutOfProfile("the program has a character other than printable ASCII, tab, LF and CR")
    body = "\n".join(line.split("//", 1)[0] for line in text.split("\n"))
    statements: list[list[Token]] = []
    current: list[Token] = []
    position = 0
    while position < len(body):
        match = _TOKEN.match(body, position)
        if match is None:
            raise OutOfProfile(f"cannot read the program at {body[position:position + 20]!r}")
        position = match.end()
        kind = match.lastgroup or ""
        value = match.group()
        if kind == "space":
            continue
        if kind == "number" and len(value) > MAX_NUMBER_LENGTH:
            raise OutOfProfile(f"a number has more than {MAX_NUMBER_LENGTH} characters")
        if value == ";":
            statements.append(current)
            current = []
        else:
            current.append((kind, value))
    if current:
        raise OutOfProfile("the program does not end with ';'")
    return statements


# --------------------------------------------------------------------------- expressions (section 22.2)


def _finite(x: float, what: str) -> float:
    if not math.isfinite(x):
        raise OutOfProfile(f"{what} has no finite value")
    return x


def _expression(tokens: list[Token], index: int) -> tuple[float, int]:
    """The value of the expression that starts at ``tokens[index]`` and the index after it."""

    def peek() -> str:
        return tokens[index][1] if index < len(tokens) and tokens[index][0] == "punct" else ""

    def atom(depth: int) -> float:
        nonlocal index
        negative = False
        while peek() in ("-", "+"):
            negative ^= peek() == "-"
            index += 1
        kind, value = tokens[index] if index < len(tokens) else _END
        index += 1
        if kind == "number":
            result = _finite(float(value), f"the number {value}")
        elif (kind, value) == ("word", "pi"):
            result = math.pi
        elif value == "(" and kind == "punct":
            if depth >= MAX_PARENTHESES:
                raise OutOfProfile(f"parentheses are nested more than {MAX_PARENTHESES} deep")
            result = total(depth + 1)
            if peek() != ")":
                raise OutOfProfile("unbalanced parentheses in a parameter")
            index += 1
        else:
            raise OutOfProfile(f"cannot read a parameter at {value!r}")
        return -result if negative else result

    def product(depth: int) -> float:
        nonlocal index
        left = atom(depth)
        while peek() in ("*", "/"):
            op = peek()
            index += 1
            right = atom(depth)
            if op == "/" and right == 0:
                raise OutOfProfile("division by zero in a parameter")
            left = _finite(left * right if op == "*" else left / right, "a parameter")
        return left

    def total(depth: int) -> float:
        nonlocal index
        left = product(depth)
        while peek() in ("+", "-"):
            op = peek()
            index += 1
            right = product(depth)
            left = _finite(left + right if op == "+" else left - right, "a parameter")
        return left

    return total(0), index


def _evaluate(text: str) -> float:
    """The value of one parameter expression given as text."""
    statements = _tokens(text + ";")
    if len(statements) != 1:
        raise OutOfProfile(f"cannot read the expression {text!r}")
    value, index = _expression(statements[0], 0)
    if index != len(statements[0]):
        raise OutOfProfile(f"cannot read the expression {text!r}")
    return value


# --------------------------------------------------------------------------- lowering (section 22)

_NAME = re.compile(r"[a-z][A-Za-z0-9_]*$")
#: words that are not register names (section 22.1): the keywords and functions of OpenQASM 2.0, every statement
#: name of the gate table and the other gate names of qelib1.inc
RESERVED = frozenset(TABLE) | frozenset((
    "OPENQASM", "include", "qreg", "creg", "gate", "opaque", "barrier", "measure", "reset", "if", "U", "CX", "pi",
    "sin", "cos", "tan", "exp", "ln", "sqrt",
    "id", "cu",
    "u0", "rxx", "rccx", "rc3x", "c3sqrtx",
))


def lower(text: str, max_k: int, max_gates: int = MAX_GATES) -> tuple[int, list[dict[str, Any]]]:
    """The circuit a program in the profile denotes: ``(num_qubits, gates)``. Raises :class:`OutOfProfile`
    (also for a program that lowers to more than ``max_gates`` gates)."""
    statements = _tokens(text)
    if not statements or statements[0] != [("word", "OPENQASM"), ("number", "2.0")]:
        raise OutOfProfile("the program does not start with 'OPENQASM 2.0;'")
    statements = statements[1:]
    if statements and statements[0] == [("word", "include"), ("string", '"qelib1.inc"')]:
        statements = statements[1:]
    registers: dict[str, tuple[str, int, int]] = {}
    n = 0
    gates: list[dict[str, Any]] = []
    measured: set[int] = set()
    declarations_open = True

    def integer(token: Token) -> int:
        if token[0] != "number" or _INTEGER.match(token[1]) is None:
            raise OutOfProfile(f"{token[1]!r} is not an integer of the profile")
        return int(token[1])

    def operands(tokens: list[Token], index: int, kind: str) -> tuple[list[tuple[int, int, bool]], int]:
        """Operands from ``tokens[index]`` on: ``(first bit, size, whole register)`` each, and the index after."""
        out = []
        while True:
            token = tokens[index] if index < len(tokens) else _END
            if token[0] != "word" or token[1] not in registers or registers[token[1]][0] != kind:
                raise OutOfProfile(f"cannot read the operand {token[1]!r}")
            _, offset, size = registers[token[1]]
            index += 1
            if index < len(tokens) and tokens[index] == ("punct", "["):
                if index + 2 >= len(tokens) or tokens[index + 2] != ("punct", "]"):
                    raise OutOfProfile(f"cannot read the operand {token[1]!r}")
                bit = integer(tokens[index + 1])
                if bit >= size:
                    raise OutOfProfile(f"the operand {token[1]}[{bit}] is out of range")
                out.append((offset + bit, 1, False))
                index += 3
            else:
                out.append((offset, size, True))
            if index < len(tokens) and tokens[index] == ("punct", ","):
                index += 1
                continue
            return out, index

    for statement in statements:
        if not statement:
            raise OutOfProfile("an empty statement")
        head = statement[0]
        if head[0] != "word":
            raise OutOfProfile(f"a statement starts with {head[1]!r}")
        if head[1] in ("qreg", "creg"):
            if (len(statement) != 5 or statement[1][0] != "word" or _NAME.match(statement[1][1]) is None
                    or statement[2] != ("punct", "[") or statement[4] != ("punct", "]")):
                raise OutOfProfile(f"cannot read a {head[1]} declaration")
            name, size = statement[1][1], integer(statement[3])
            if name in RESERVED:
                raise OutOfProfile(f"{name!r} is a reserved word and cannot name a register")
            if name in registers or size < 1:
                raise OutOfProfile(f"cannot declare the register {name!r}")
            if head[1] == "qreg":
                if not declarations_open:
                    raise OutOfProfile("a qreg is declared after a gate, a barrier or a measurement")
                if n + size > MAX_QUBITS:
                    raise OutOfProfile(f"more than {MAX_QUBITS} qubits")
                registers[name] = ("qreg", n, size)
                n += size
            else:
                registers[name] = ("creg", 0, size)
            continue
        declarations_open = False
        if head[1] == "barrier":
            _, index = operands(statement, 1, "qreg")
            if index != len(statement):
                raise OutOfProfile("cannot read a barrier statement")
            continue
        if head[1] == "measure":
            left, index = operands(statement, 1, "qreg")
            if len(left) != 1 or index >= len(statement) or statement[index] != ("punct", "->"):
                raise OutOfProfile("cannot read a measure statement")
            right, index = operands(statement, index + 1, "creg")
            if len(right) != 1 or index != len(statement) or left[0][1:] != right[0][1:]:
                raise OutOfProfile("cannot read a measure statement")
            measured.update(range(left[0][0], left[0][0] + left[0][1]))
            continue
        name = head[1]
        if name not in TABLE and name != "id" and name != "cu":
            raise OutOfProfile(f"the statement {name!r} is not in the profile")
        parameters: list[float] = []
        index = 1
        if index < len(statement) and statement[index] == ("punct", "("):
            index += 1
            while True:
                value, index = _expression(statement, index)
                parameters.append(value)
                token = statement[index] if index < len(statement) else _END
                index += 1
                if token == ("punct", ")"):
                    break
                if token != ("punct", ","):
                    raise OutOfProfile(f"cannot read the parameters of '{name}'")
        args, index = operands(statement, index, "qreg")
        if index != len(statement):
            raise OutOfProfile(f"cannot read the operands of '{name}'")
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
        sizes = {size for _, size, whole in args if whole}
        if len(sizes) > 1:
            raise OutOfProfile("registers of different sizes in one statement")
        angles = [[1, 1] if i == _HALF_PI else read_angle(parameters[i], max_k) for i in spec]
        phase = read_angle(parameters[3], max_k, True) if name == "cu" else None
        for i in range(sizes.pop() if sizes else 1):
            qubits = [first + i if whole else first for first, _, whole in args]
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
                gate["a"] = [list(angle) if isinstance(angle, list) else dict(angle) for angle in angles]
            gates.append(gate)
            if phase is not None:
                gates.append({"g": "gphase", "q": [], "c": gate["c"],
                              "a": [list(phase) if isinstance(phase, list) else dict(phase)]})
            if len(gates) > max_gates:
                raise OutOfProfile(f"the program has more than {max_gates} gates")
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
    skip = False
    for position, gate in enumerate(gates):
        if skip:  # the gphase of a `cu`, written with the gate before it
            skip = False
            continue
        controls = gate.get("c", ())
        following = gates[position + 1] if position + 1 < len(gates) else None
        if (gate["g"] == "u" and len(controls) == 1 and controls[0][1] == 1 and following is not None
                and following["g"] == "gphase" and [list(c) for c in following.get("c", ())] == [list(controls[0])]):
            # section 22.3: `cu` is u with one control, then gphase with the same control
            parameters = ",".join(_literal(angle) for angle in list(gate["a"]) + list(following["a"]))
            lines.append(f"cu({parameters}) q[{controls[0][0]}],q[{gate['q'][0]}];")
            skip = True
            continue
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
