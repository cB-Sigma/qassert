"""Inputs of ``assert_function``: registers of qubits and the classical function.

Nothing here simulates anything. Registers map integer values to qubits; a
:class:`Spec` evaluates the user's function (a callable, a truth table or an
expression) on one input and returns one integer, checked for type and range:
a value that does not fit its register is an error, never truncated.
"""

from __future__ import annotations

import ast
import numbers
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

KINDS = ("xor", "compute", "permutation", "phase")
KIND_ALIASES = {
    "bit-flip": "xor", "bitflip": "xor", "bit_flip": "xor", "oracle": "xor",
    "clean": "compute", "out-of-place": "compute",
    "in-place": "permutation", "inplace": "permutation", "in_place": "permutation",
    "phase-oracle": "phase", "phase_oracle": "phase",
}


class SpecError(ValueError):
    """Bad registers or a bad function specification (maps to QA904)."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


# --------------------------------------------------------------------------- registers


@dataclass(frozen=True)
class Register:
    """``qubits`` as the user listed them; ``bits[i]`` is the qubit that carries bit ``i`` of the value."""

    name: str
    qubits: tuple[int, ...]
    order: str  # "little": qubits[0] is the least significant bit; "big": qubits[0] is the most significant

    @property
    def bits(self) -> tuple[int, ...]:
        return self.qubits if self.order == "little" else tuple(reversed(self.qubits))

    @property
    def width(self) -> int:
        return len(self.qubits)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "qubits": list(self.qubits), "bit_order": self.order,
                "least_significant_qubit": self.bits[0]}


@dataclass
class Roles:
    """What every qubit of the circuit is for."""

    kind: str
    inputs: list[Register]
    outputs: list[Register]
    ancillas: list[int]  # start in |0>, must end in |0> (listed by the user)
    borrowed: list[int]  # any state in, the same state out
    garbage: list[int]  # start in |0>, final state not checked
    implicit: list[int] = field(default_factory=list)  # every other qubit: treated as ancillas

    @property
    def in_bits(self) -> list[int]:
        return [q for r in self.inputs for q in r.bits]

    @property
    def out_bits(self) -> list[int]:
        return [q for r in self.outputs for q in r.bits]

    @property
    def result_registers(self) -> list[Register]:
        """The registers the function's value is written to / compared with."""
        return self.inputs if self.kind == "permutation" else self.outputs

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": [r.to_dict() for r in self.inputs],
            "outputs": [r.to_dict() for r in self.outputs],
            "ancillas": list(self.ancillas),
            "borrowed": list(self.borrowed),
            "garbage": list(self.garbage),
            "implicit_ancillas": list(self.implicit),
        }


def _is_int(value: Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _qubit_list(value: Any, what: str, circuit: Any, names_allowed: bool) -> tuple[list[int], str | None]:
    """Qubit indices of one register-like value, and its natural name (a circuit register's) if it has one."""
    from qiskit.circuit import QuantumRegister, Qubit

    if _is_int(value):
        return [int(value)], None
    if isinstance(value, Qubit) or isinstance(value, (str, QuantumRegister)):
        if not names_allowed:
            raise SpecError(
                f"{what}: registers and Qubit objects cannot be used with a transpiled circuit whose layout is undone",
                hint="Give the qubit indices of the original circuit, or pass apply_layout=False.",
            )
        if isinstance(value, Qubit):
            try:
                return [circuit.find_bit(value).index], None
            except Exception:  # noqa: BLE001
                raise SpecError(f"{what}: {value!r} is not a qubit of the circuit") from None
        if isinstance(value, str):
            matches = [r for r in circuit.qregs if r.name == value]
            if len(matches) != 1:
                known = ", ".join(sorted(r.name for r in circuit.qregs)) or "none"
                raise SpecError(f"{what}: the circuit has no quantum register named {value!r}",
                                hint=f"Registers of the circuit: {known}. Or give qubit indices.")
            value = matches[0]
        try:
            return [circuit.find_bit(q).index for q in value], str(value.name)
        except Exception:  # noqa: BLE001
            raise SpecError(f"{what}: register {value.name!r} is not part of the circuit") from None
    if isinstance(value, (bytes, Mapping)) or not hasattr(value, "__iter__"):
        raise SpecError(f"{what} must be qubit indices, got {value!r}")
    out: list[int] = []
    for item in value:
        if isinstance(item, Qubit):
            out += _qubit_list(item, what, circuit, names_allowed)[0]
        elif _is_int(item):
            out.append(int(item))
        else:
            raise SpecError(f"{what} must be qubit indices, got {item!r} in {list(value)!r}")
    return out, None


def _registers(value: Any, what: str, default: str, circuit: Any, names_allowed: bool) -> list[tuple[str, list[int]]]:
    """``[(name, qubits)]`` for an ``inputs=`` / ``outputs=`` argument."""
    from qiskit.circuit import QuantumRegister, Qubit

    def is_flat(v: Any) -> bool:
        return _is_int(v) or isinstance(v, Qubit)

    if isinstance(value, Mapping):
        out = []
        for name, item in value.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise SpecError(f"{what}: register name {name!r} is not a valid identifier")
            out.append((name, _qubit_list(item, f"{what}[{name!r}]", circuit, names_allowed)[0]))
        return out
    if is_flat(value) or isinstance(value, (str, QuantumRegister)):
        qubits, natural = _qubit_list(value, what, circuit, names_allowed)
        return [(natural if natural and natural.isidentifier() else default, qubits)]
    if isinstance(value, bytes) or not hasattr(value, "__iter__"):
        raise SpecError(f"{what} must be qubit indices, a register, or several registers; got {value!r}")
    items = list(value)
    if all(is_flat(item) for item in items):
        return [(default, _qubit_list(items, what, circuit, names_allowed)[0])]
    if any(is_flat(item) for item in items):
        raise SpecError(f"{what} mixes qubit indices and registers: {items!r}",
                        hint="Give one flat list of indices (one register) or a list of registers.")
    out = []
    for i, item in enumerate(items):
        qubits, natural = _qubit_list(item, f"{what}[{i}]", circuit, names_allowed)
        out.append((natural if natural and natural.isidentifier() else f"{default}{i}", qubits))
    return out


def _flat(value: Any, what: str, circuit: Any, names_allowed: bool) -> list[int]:
    if value is None:
        return []
    from qiskit.circuit import QuantumRegister, Qubit

    if _is_int(value) or isinstance(value, (str, QuantumRegister, Qubit)):
        return _qubit_list(value, what, circuit, names_allowed)[0]
    if isinstance(value, (bytes, Mapping)) or not hasattr(value, "__iter__"):
        raise SpecError(f"{what} must be qubit indices, got {value!r}")
    out: list[int] = []
    for item in value:
        out += _qubit_list(item, what, circuit, names_allowed)[0]
    return out


def resolve_roles(
    circuit: Any,
    num_qubits: int,
    kind: Any,
    inputs: Any,
    outputs: Any,
    ancillas: Any,
    borrowed: Any,
    garbage: Any,
    bit_order: Any,
    *,
    names_allowed: bool = True,
) -> Roles:
    """Validate the register arguments against a circuit of ``num_qubits`` qubits."""
    if not isinstance(kind, str) or KIND_ALIASES.get(kind.lower(), kind.lower()) not in KINDS:
        raise SpecError(
            f"unknown kind {kind!r}",
            hint="Use 'xor' (|x>|y> -> |x>|y XOR f(x)>), 'compute' (|x>|0> -> |x>|f(x)>), 'permutation' "
            "(|x> -> |f(x)>) or 'phase' (|x> -> (-1)^f(x) |x>).",
        )
    kind = KIND_ALIASES.get(kind.lower(), kind.lower())
    if inputs is None:
        raise SpecError("inputs= is required: the qubits that hold x", hint="E.g. inputs=[0, 1, 2].")
    ins = _registers(inputs, "inputs", "x", circuit, names_allowed)
    if kind in ("xor", "compute"):
        if outputs is None:
            raise SpecError(f"kind '{kind}' needs outputs=: the qubits that receive f(x)")
        outs = _registers(outputs, "outputs", "y", circuit, names_allowed)
    else:
        if outputs is not None:
            raise SpecError(
                f"kind '{kind}' has no output register (the function acts on the input qubits)",
                hint="Drop outputs=, or use kind='xor' / 'compute' for an oracle that writes to other qubits.",
            )
        outs = []
    if kind == "phase" and garbage is not None and _flat(garbage, "garbage", circuit, names_allowed):
        raise SpecError(
            "kind 'phase' cannot have garbage qubits: with garbage no phases are compared, and a phase oracle is "
            "nothing but its phases",
            hint="Uncompute the work qubits and list them in ancillas= (or leave them unlisted).",
        )
    names = [name for name, _ in ins + outs]
    if len(set(names)) != len(names):
        raise SpecError(f"register names must be distinct, got {names}")

    def order_of(name: str) -> str:
        value = bit_order
        if isinstance(bit_order, Mapping):
            value = bit_order.get(name, "little")
        if value not in ("little", "big"):
            raise SpecError(f"bit_order must be 'little' or 'big' (or a dict of them by register name), got {value!r}")
        return str(value)

    if isinstance(bit_order, Mapping):
        unknown = sorted(str(k) for k in bit_order if k not in names)
        if unknown:
            raise SpecError(f"bit_order names unknown register(s) {unknown}", hint=f"Registers: {names}.")
    regs_in = [Register(name, tuple(qs), order_of(name)) for name, qs in ins]
    regs_out = [Register(name, tuple(qs), order_of(name)) for name, qs in outs]
    anc = _flat(ancillas, "ancillas", circuit, names_allowed)
    bor = _flat(borrowed, "borrowed", circuit, names_allowed)
    gar = _flat(garbage, "garbage", circuit, names_allowed)

    seen: dict[int, str] = {}
    groups = [(f"input register '{r.name}'", list(r.qubits)) for r in regs_in]
    groups += [(f"output register '{r.name}'", list(r.qubits)) for r in regs_out]
    groups += [("ancillas", anc), ("borrowed", bor), ("garbage", gar)]
    for label, qubits in groups:
        if not qubits and label.endswith("'"):
            raise SpecError(f"{label} is empty")
        for q in qubits:
            if not 0 <= q < num_qubits:
                raise SpecError(f"{label}: qubit {q} is out of range for a circuit of {num_qubits} qubit(s)")
            if q in seen:
                where = "twice" if seen[q] == label else f"and in {seen[q]}"
                hint = None
                if "input" in label + seen[q] and "output" in label + seen[q]:
                    hint = "For a function computed in place on its input qubits use kind='permutation'."
                raise SpecError(f"qubit {q} is listed in {label} {where}", hint=hint)
            seen[q] = label
    implicit = [q for q in range(num_qubits) if q not in seen]
    return Roles(kind, regs_in, regs_out, anc, bor, gar, implicit)


# --------------------------------------------------------------------------- values


def _parse_text(text: str, width: int, what: str) -> int:
    """A value written as text: exactly ``width`` binary digits, or a decimal / 0b / 0x number."""
    t = text.strip().replace("_", "")
    if len(t) == width and t and set(t) <= {"0", "1"}:
        return int(t, 2)
    low = t.lower()
    try:
        if low.startswith("0b"):
            return int(low[2:], 2)
        if low.startswith("0x"):
            return int(low[2:], 16)
        if low.isdigit() and (low == "0" or not low.startswith("0")):
            return int(low)
    except ValueError:
        pass
    raise SpecError(
        f"{what}: cannot read {text!r} as a value of a {width}-bit register",
        hint=f"Write exactly {width} binary digits (most significant first), or a decimal number without "
        "leading zeros, or 0b... / 0x....",
    )


def _one(value: Any, width: int, what: str) -> int:
    if isinstance(value, bool) or (hasattr(value, "dtype") and getattr(value.dtype, "kind", "") == "b"
                                   and getattr(value, "ndim", 1) == 0):
        v = int(bool(value))
    elif _is_int(value):
        v = int(value)
    elif isinstance(value, str):
        v = _parse_text(value, width, what)
    else:
        raise SpecError(f"{what}: expected an integer, got {value!r} ({type(value).__name__})")
    if not 0 <= v < 2**width:
        raise SpecError(
            f"{what}: {v} does not fit a {width}-qubit register (0..{2**width - 1})",
            hint="Reduce the value explicitly (e.g. '% 2**n'); values are never truncated silently.",
        )
    return v


def pack(value: Any, registers: Sequence[Register], what: str) -> int | None:
    """One flat integer (register 0 in the lowest bits) from a function value; None stays None (don't care)."""
    if value is None:
        return None
    widths = [r.width for r in registers]
    if isinstance(value, str) and len(registers) > 1:
        parts = [p for p in value.replace(",", " ").split() if p]
        if len(parts) != len(registers):
            raise SpecError(
                f"{what}: {value!r} must give one value per register ({', '.join(r.name for r in registers)}), "
                "separated by commas or spaces"
            )
        value = parts
    if isinstance(value, (tuple, list)) or (hasattr(value, "ndim") and getattr(value, "ndim", 0) == 1):
        items = list(value)
        if len(items) != len(registers):
            raise SpecError(
                f"{what}: got {len(items)} value(s) for {len(registers)} register(s) "
                f"({', '.join(r.name for r in registers)})"
            )
        flat, shift = 0, 0
        for item, reg in zip(items, registers):
            flat |= _one(item, reg.width, f"{what}, register '{reg.name}'") << shift
            shift += reg.width
        return flat
    if len(registers) != 1:
        raise SpecError(
            f"{what}: got the single value {value!r} for {len(registers)} registers "
            f"({', '.join(r.name for r in registers)})",
            hint="Return / give one value per register, as a tuple or list.",
        )
    return _one(value, widths[0], what)


def unpack(flat: int, registers: Sequence[Register]) -> list[int]:
    out, shift = [], 0
    for reg in registers:
        out.append((flat >> shift) & (2**reg.width - 1))
        shift += reg.width
    return out


# --------------------------------------------------------------------------- expressions

_MAX_SHIFT = 4096
_MAX_EXPRESSION_CHARS = 20000
_MAX_POWER = 4096


def _popcount(x: Any) -> int:
    return bin(_as_int(x, "popcount")).count("1")


def _as_int(x: Any, what: str) -> int:
    if isinstance(x, bool):
        return int(x)
    if not isinstance(x, int):
        raise SpecError(f"expression: {what} needs an integer, got {x!r}")
    return x


_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "int": lambda x: _as_int(x, "int"),
    "bool": lambda x: bool(x),
    "abs": lambda x: abs(_as_int(x, "abs")),
    "min": lambda *a: min(_as_int(v, "min") for v in a),
    "max": lambda *a: max(_as_int(v, "max") for v in a),
    "popcount": _popcount,
    "parity": lambda x: _popcount(x) & 1,
    "bit": lambda x, i: (_as_int(x, "bit") >> _index(i)) & 1,
}


def _index(i: Any) -> int:
    i = _as_int(i, "a bit index")
    if not 0 <= i <= _MAX_SHIFT:
        raise SpecError(f"expression: bit index {i} is out of range")
    return i


class Expression:
    """A classical expression over the input registers, evaluated by walking its syntax tree.

    Python syntax restricted to integers: ``+ - * // % **``, ``<< >> & | ^ ~``,
    comparisons, ``and or not``, ``a if c else b``, ``x[i]`` (bit ``i`` of
    ``x``), tuples, ``None`` (don't care) and the functions ``popcount``,
    ``parity``, ``bit``, ``min``, ``max``, ``abs``, ``int``, ``bool``. Nothing
    else is evaluated: no attribute access, no other calls, no names other
    than the registers.
    """

    def __init__(self, text: str, names: Sequence[str]) -> None:
        self.text = text
        self.names = list(names)
        if len(text) > _MAX_EXPRESSION_CHARS:
            raise SpecError(f"expression is too long ({len(text)} characters, at most {_MAX_EXPRESSION_CHARS})")
        try:
            self.tree = ast.parse(text.strip(), mode="eval")
        except (SyntaxError, ValueError) as exc:
            raise SpecError(f"expression {text[:200]!r} is not valid: {exc}") from None
        except (RecursionError, MemoryError):
            raise SpecError("expression is nested too deeply") from None
        self._check(self.tree.body)

    def _check(self, node: ast.AST) -> None:
        """Reject what will never be evaluated, before the first input (names, calls, node types)."""
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name):
                if sub.id not in self.names and sub.id not in _FUNCTIONS:
                    raise SpecError(
                        f"expression uses the unknown name {sub.id!r}",
                        hint=f"Variables are the input registers: {', '.join(self.names)}. Functions: "
                        f"{', '.join(sorted(_FUNCTIONS))}.",
                    )
            elif isinstance(sub, ast.Call):
                if not isinstance(sub.func, ast.Name) or sub.func.id not in _FUNCTIONS or sub.keywords:
                    raise SpecError("expression calls something other than " + ", ".join(sorted(_FUNCTIONS)))
            elif isinstance(sub, ast.Div):
                raise SpecError("expression uses '/', which is not an integer operation", hint="Use '//'.")
            elif not isinstance(sub, _ALLOWED_NODES):
                raise SpecError(f"expression uses unsupported syntax ({type(sub).__name__})")

    def __call__(self, *values: int) -> Any:
        try:
            return self._eval(self.tree.body, dict(zip(self.names, values)))
        except RecursionError:
            raise SpecError("expression is nested too deeply") from None

    def _eval(self, node: ast.AST, env: dict[str, int]) -> Any:
        ev = self._eval
        if isinstance(node, ast.Constant):
            if node.value is None or isinstance(node.value, (bool, int)):
                return node.value
            raise SpecError(f"expression: constant {node.value!r} is not an integer")
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            raise SpecError(f"expression: {node.id!r} is a function, not a value")
        if isinstance(node, ast.Tuple):
            return tuple(ev(e, env) for e in node.elts)
        if isinstance(node, ast.UnaryOp):
            v = ev(node.operand, env)
            if isinstance(node.op, ast.Not):
                return not v
            v = _as_int(v, "a unary operator")
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return v
            return ~v
        if isinstance(node, ast.BoolOp):
            result: Any = isinstance(node.op, ast.And)
            for e in node.values:
                result = ev(e, env)
                if bool(result) != isinstance(node.op, ast.And):
                    break
            return result
        if isinstance(node, ast.IfExp):
            return ev(node.body, env) if ev(node.test, env) else ev(node.orelse, env)
        if isinstance(node, ast.Compare):
            left = ev(node.left, env)
            for op, right_node in zip(node.ops, node.comparators):
                right = ev(right_node, env)
                if isinstance(op, (ast.Is, ast.IsNot)):
                    ok = (left is right) == isinstance(op, ast.Is)
                elif isinstance(op, (ast.Eq, ast.NotEq)):
                    ok = (left == right) == isinstance(op, ast.Eq)
                else:
                    a, b = _as_int(left, "a comparison"), _as_int(right, "a comparison")
                    ok = {ast.Lt: a < b, ast.LtE: a <= b, ast.Gt: a > b, ast.GtE: a >= b}[type(op)]
                if not ok:
                    return False
                left = right
            return True
        if isinstance(node, ast.Subscript):
            return (_as_int(ev(node.value, env), "x[i]") >> _index(ev(node.slice, env))) & 1
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            args = [ev(a, env) for a in node.args]
            try:
                return _FUNCTIONS[node.func.id](*args)
            except TypeError:
                raise SpecError(f"expression: wrong number of arguments for {node.func.id}()") from None
            except ValueError:
                raise SpecError(f"expression: {node.func.id}() needs at least one argument") from None
        if isinstance(node, ast.BinOp):
            a = _as_int(ev(node.left, env), "an arithmetic operator")
            b = _as_int(ev(node.right, env), "an arithmetic operator")
            op = node.op
            if isinstance(op, ast.Add):
                return a + b
            if isinstance(op, ast.Sub):
                return a - b
            if isinstance(op, ast.Mult):
                if a.bit_length() + b.bit_length() > 1 << 16:
                    raise SpecError("expression: product is too large")
                return a * b
            if isinstance(op, (ast.FloorDiv, ast.Mod)):
                if b == 0:
                    raise SpecError("expression: division by zero")
                return a // b if isinstance(op, ast.FloorDiv) else a % b
            if isinstance(op, ast.Pow):
                if b < 0 or b > _MAX_POWER or a.bit_length() * max(b, 1) > 1 << 16:
                    raise SpecError("expression: exponent is negative or the power is too large")
                return a**b
            if isinstance(op, (ast.LShift, ast.RShift)):
                if not 0 <= b <= _MAX_SHIFT or (isinstance(op, ast.LShift) and a.bit_length() + b > 1 << 16):
                    raise SpecError("expression: shift count is negative or too large")
                return a << b if isinstance(op, ast.LShift) else a >> b
            if isinstance(op, ast.BitAnd):
                return a & b
            if isinstance(op, ast.BitOr):
                return a | b
            if isinstance(op, ast.BitXor):
                return a ^ b
        raise SpecError(f"expression uses unsupported syntax ({type(node).__name__})")


_ALLOWED_NODES = (
    ast.Constant, ast.Name, ast.Load, ast.Tuple, ast.UnaryOp, ast.Not, ast.USub, ast.UAdd, ast.Invert, ast.BoolOp,
    ast.And, ast.Or, ast.IfExp, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Is, ast.IsNot,
    ast.Subscript, ast.Call, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod, ast.Pow, ast.LShift,
    ast.RShift, ast.BitAnd, ast.BitOr, ast.BitXor,
)


# --------------------------------------------------------------------------- the function


class Spec:
    """The classical function: ``evaluate(x)`` gives its value on the flat input ``x`` (None: don't care).

    ``x`` has register 0 of the inputs in its lowest bits. The value is flat in
    the same way over ``roles.result_registers`` (one bit for kind "phase").
    """

    def __init__(self, spec: Any, roles: Roles) -> None:
        self.roles = roles
        self.inputs = roles.inputs
        self.results = roles.result_registers
        self.phase = roles.kind == "phase"
        self.num_inputs = sum(r.width for r in self.inputs)
        self._table: dict[int, Any] | None = None
        self._call: Callable[..., Any] | None = None
        if isinstance(spec, str):
            self.form = "expression"
            self.text = spec
            self._call = Expression(spec, [r.name for r in self.inputs])
        elif callable(spec):
            self.form = "callable"
            self.text = getattr(spec, "__name__", type(spec).__name__)
            self._call = spec
        elif isinstance(spec, Mapping):
            self.form = "truth_table"
            self.text = f"truth table with {len(spec)} entries"
            self._table = {}
            for key, value in spec.items():
                x = pack(tuple(key) if isinstance(key, (tuple, list)) else key, self.inputs,
                         f"truth-table key {key!r}")
                if x is None:
                    raise SpecError("a truth-table key cannot be None")
                if x in self._table:
                    raise SpecError(f"the truth table gives input {self.describe_input(x)} twice (key {key!r})")
                self._table[x] = value
        elif hasattr(spec, "__len__") and hasattr(spec, "__getitem__"):
            self.form = "truth_table"
            size = len(spec)
            if size != 2**self.num_inputs:
                raise SpecError(
                    f"a truth table given as a list needs 2**{self.num_inputs} = {2**self.num_inputs} entries "
                    f"(entry x is f(x)), got {size}",
                    hint="Use a dict {x: f(x)} with None for don't-care inputs, or check the input register.",
                )
            self.text = f"truth table with {size} entries"
            items = spec.tolist() if hasattr(spec, "tolist") else list(spec)
            self._table = dict(enumerate(items))
        else:
            raise SpecError(
                f"the function must be a callable, a truth table (dict or list) or an expression string, got "
                f"{type(spec).__name__}"
            )

    def describe_input(self, x: int) -> str:
        values = unpack(x, self.inputs)
        return ", ".join(f"{r.name}={v}" for r, v in zip(self.inputs, values))

    def evaluate(self, x: int) -> int | None:
        what = f"f({self.describe_input(x)})"
        if self._table is not None:
            if x not in self._table:
                raise SpecError(
                    f"the truth table has no entry for {self.describe_input(x)}",
                    hint="Give every input, mapping don't-care inputs to None (null in JSON).",
                )
            raw = self._table[x]
        else:
            assert self._call is not None
            try:
                raw = self._call(*unpack(x, self.inputs))
            except SpecError as exc:
                raise SpecError(f"{what}: {exc.message}", exc.hint) from None
            except Exception as exc:  # noqa: BLE001 - the user's function failed
                raise SpecError(f"{what} raised {type(exc).__name__}: {exc}") from None
        if raw is None:
            return None
        if self.phase:
            if isinstance(raw, (tuple, list)) and len(raw) == 1:
                raw = raw[0]
            if isinstance(raw, str):
                raw = _parse_text(raw, 1, what)
            if isinstance(raw, bool) or (_is_int(raw) and int(raw) in (0, 1)):
                return int(raw)
            if hasattr(raw, "dtype") and getattr(raw.dtype, "kind", "") == "b":
                return int(bool(raw))
            raise SpecError(
                f"{what} = {raw!r}: a phase oracle needs 0 / 1 (or False / True): 1 marks x with the phase -1"
            )
        return pack(raw, self.results, what)
