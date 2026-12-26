"""Independent reference semantics for dynamic circuits, used only by the tests.

Deliberately written differently from ``qassert.core._dynamic``:

* the state is one full density matrix per classical state (no pure branches,
  no merging), stored as a plain ``2**n x 2**n`` numpy array;
* gates are embedded with ``qiskit.quantum_info.Operator.compose`` (Qiskit's own
  qubit-ordering code), measurements with explicit projector matrices;
* classical expressions are evaluated with an ``expr.ExprVisitor``;
* classical states are dictionary keys, so equal classical states add up by
  construction; there is no pruning, merging tolerance or size limit.

It is linear in the initial matrix, so it can be fed operator-basis elements
``|i><j|`` to build Choi matrices of instruments.
"""

from __future__ import annotations

import numpy as np
from qiskit.circuit import CASE_DEFAULT, ClassicalRegister, Clbit
from qiskit.circuit.classical import expr, types
from qiskit.quantum_info import Operator

MAX_WHILE = 400


class _Eval(expr.ExprVisitor):
    def __init__(self, bits, variables, clmap):
        self.bits, self.variables, self.clmap = bits, variables, clmap

    def _bit(self, clbit):
        return bool(self.bits[self.clmap[clbit]])

    def visit_var(self, node, /):
        if isinstance(node.var, Clbit):
            return self._bit(node.var)
        if isinstance(node.var, ClassicalRegister):
            return sum(int(self._bit(b)) << i for i, b in enumerate(node.var))
        return self.variables[node]

    def visit_value(self, node, /):
        return node.value

    def visit_cast(self, node, /):
        value = node.operand.accept(self)
        if node.type.kind is types.Bool:
            return bool(value)
        if node.type.kind is types.Uint:
            return int(value) % (2**node.type.width)
        return float(value)

    def visit_unary(self, node, /):
        value = node.operand.accept(self)
        if node.op.name == "LOGIC_NOT":
            return not value
        if node.op.name == "BIT_NOT":
            if node.type.kind is types.Bool:
                return not value
            return (2**node.type.width - 1) - int(value)
        raise NotImplementedError(node.op)

    def visit_binary(self, node, /):
        a = node.left.accept(self)
        b = node.right.accept(self)
        name = node.op.name
        width = getattr(node.type, "width", None)
        table = {
            "BIT_AND": lambda: a & b,
            "BIT_OR": lambda: a | b,
            "BIT_XOR": lambda: a ^ b,
            "LOGIC_AND": lambda: bool(a) and bool(b),
            "LOGIC_OR": lambda: bool(a) or bool(b),
            "EQUAL": lambda: a == b,
            "NOT_EQUAL": lambda: a != b,
            "LESS": lambda: a < b,
            "LESS_EQUAL": lambda: a <= b,
            "GREATER": lambda: a > b,
            "GREATER_EQUAL": lambda: a >= b,
            "SHIFT_LEFT": lambda: (a * 2**b) % (2**width),
            "SHIFT_RIGHT": lambda: a // 2**b,
            "ADD": lambda: (a + b) % (2**width),
            "SUB": lambda: (a - b) % (2**width),
            "MUL": lambda: (a * b) % (2**width),
        }
        return table[name]()

    def visit_index(self, node, /):
        return bool((node.target.accept(self) // 2 ** node.index.accept(self)) % 2)


def _embed(matrix, qubits, n):
    return Operator(np.eye(2**n)).compose(Operator(matrix), qargs=list(qubits)).data


def _projector(qubit, bit, n):
    p = np.zeros((2, 2))
    p[bit, bit] = 1.0
    return _embed(p, [qubit], n)


def run(circuit, initial=None):
    """``{clbits as int: unnormalised density matrix}`` after running ``circuit``.

    ``initial`` is the initial ``2**n x 2**n`` matrix (default |0..0><0..0|); it
    need not be a state.
    """
    n = circuit.num_qubits
    if initial is None:
        initial = np.zeros((2**n, 2**n), dtype=complex)
        initial[0, 0] = 1.0
    qmap = {q: i for i, q in enumerate(circuit.qubits)}
    cmap = {c: i for i, c in enumerate(circuit.clbits)}
    start = {(tuple([0] * circuit.num_clbits), ()): np.array(initial, dtype=complex)}
    final, broke, cont = _run_block(circuit, qmap, cmap, start, n)
    assert not broke and not cont
    out: dict[int, np.ndarray] = {}
    for (bits, _variables), rho in final.items():
        key = sum(b << i for i, b in enumerate(bits))
        out[key] = out.get(key, 0) + rho
    return {k: v for k, v in sorted(out.items()) if np.abs(v).max() > 1e-13}


def _add(target, key, rho):
    if np.abs(rho).max() > 1e-16:
        target[key] = target.get(key, 0) + rho


def _merge(*dicts):
    out = {}
    for d in dicts:
        for key, rho in d.items():
            _add(out, key, rho)
    return out


def _cond(condition, key, cmap):
    bits, variables = key
    if isinstance(condition, expr.Expr):
        return bool(condition.accept(_Eval(bits, dict(variables), cmap)))
    target, value = condition
    if isinstance(target, Clbit):
        return bits[cmap[target]] == int(value)
    return sum(bits[cmap[b]] << i for i, b in enumerate(target)) == int(value)


def _run_block(block, qmap, cmap, states, n):
    """Run a circuit body on ``{(bits, variables): rho}``; returns (normal, broke, continued)."""
    broke, cont = {}, {}
    for inst in block.data:
        op = inst.operation
        name = op.name
        if name in ("barrier", "delay") or not states:
            continue
        qs = [qmap[q] for q in inst.qubits]

        def body(sub, subset):
            if sub is None or not subset:
                return subset
            q2 = {inner: qmap[outer] for inner, outer in zip(sub.qubits, inst.qubits)}
            c2 = {inner: cmap[outer] for inner, outer in zip(sub.clbits, inst.clbits)}
            normal, b, c = _run_block(sub, q2, c2, subset, n)
            for key, rho in b.items():
                _add(broke, key, rho)
            for key, rho in c.items():
                _add(cont, key, rho)
            return normal

        if name == "measure":
            c = cmap[inst.clbits[0]]
            new = {}
            for (bits, variables), rho in states.items():
                for bit in (0, 1):
                    p = _projector(qs[0], bit, n)
                    nb = list(bits)
                    nb[c] = bit
                    _add(new, (tuple(nb), variables), p @ rho @ p)
            states = new
        elif name == "reset":
            p0, p1 = _projector(qs[0], 0, n), _projector(qs[0], 1, n)
            x = _embed(np.array([[0, 1], [1, 0]]), qs, n)
            states = {key: p0 @ rho @ p0 + x @ p1 @ rho @ p1 @ x for key, rho in states.items()}
        elif name == "store":
            new = {}
            for (bits, variables), rho in states.items():
                value = op.rvalue.accept(_Eval(bits, dict(variables), cmap))
                target = op.lvalue
                if isinstance(target.var, Clbit):
                    nb = list(bits)
                    nb[cmap[target.var]] = int(bool(value))
                    bits = tuple(nb)
                elif isinstance(target.var, ClassicalRegister):
                    nb = list(bits)
                    for i, b in enumerate(target.var):
                        nb[cmap[b]] = (int(value) >> i) & 1
                    bits = tuple(nb)
                else:
                    if target.type.kind is types.Uint:
                        value = int(value) % (2**target.type.width)
                    items = dict(variables)
                    items[target] = value
                    variables = tuple(sorted(items.items(), key=lambda kv: kv[0].name))
                _add(new, (bits, variables), rho)
            states = new
        elif name == "if_else":
            yes = {k: v for k, v in states.items() if _cond(op.condition, k, cmap)}
            no = {k: v for k, v in states.items() if k not in yes}
            states = _merge(body(op.blocks[0], yes), body(op.blocks[1] if len(op.blocks) > 1 else None, no))
        elif name == "box":
            states = body(op.blocks[0], states)
        elif name == "switch_case":
            parts = []
            for key, rho in states.items():
                bits, variables = key
                if isinstance(op.target, expr.Expr):
                    value = op.target.accept(_Eval(bits, dict(variables), cmap))
                elif isinstance(op.target, Clbit):
                    value = bits[cmap[op.target]]
                else:
                    value = sum(bits[cmap[b]] << i for i, b in enumerate(op.target))
                chosen = None
                for values, sub in op.cases_specifier():
                    if any(v is not CASE_DEFAULT and int(v) == int(value) for v in values):
                        chosen = sub
                        break
                if chosen is None:
                    for values, sub in op.cases_specifier():
                        if any(v is CASE_DEFAULT for v in values):
                            chosen = sub
                            break
                parts.append(body(chosen, {key: rho}))
            states = _merge(*parts)
        elif name == "while_loop":
            done = {}
            active = states
            for _ in range(MAX_WHILE):
                yes = {k: v for k, v in active.items() if _cond(op.condition, k, cmap)}
                done = _merge(done, {k: v for k, v in active.items() if k not in yes})
                if not yes:
                    active = {}
                    break
                outer_broke, outer_cont = broke, cont
                broke, cont = {}, {}
                normal = body(op.blocks[0], yes)
                done = _merge(done, broke)
                active = _merge(normal, cont)
                broke, cont = outer_broke, outer_cont
            leftover = sum(abs(np.trace(v)) for v in active.values())
            if leftover > 1e-12:
                raise RuntimeError("reference: while loop did not terminate")
            states = done
        elif name == "for_loop":
            indexset, parameter, sub = op.params
            done = {}
            active = states
            for value in indexset:
                bound = sub
                if parameter is not None and parameter in sub.parameters:
                    bound = sub.assign_parameters({parameter: value})
                outer_broke, outer_cont = broke, cont
                broke, cont = {}, {}
                normal = body(bound, active)
                done = _merge(done, broke)
                active = _merge(normal, cont)
                broke, cont = outer_broke, outer_cont
            states = _merge(done, active)
        elif name == "break_loop":
            for key, rho in states.items():
                _add(broke, key, rho)
            states = {}
        elif name == "continue_loop":
            for key, rho in states.items():
                _add(cont, key, rho)
            states = {}
        else:
            u = _embed(Operator(op).data, qs, n)
            states = {key: u @ rho @ u.conj().T for key, rho in states.items()}
    return states, broke, cont


def from_branches(ensemble):
    """Ensemble of qassert's simulator -> ``{clbits: density matrix}`` for comparison."""
    out: dict[int, np.ndarray] = {}
    for clbits, state in ensemble.branches:
        rho = state if ensemble.density else np.outer(state, state.conj())
        out[clbits] = out.get(clbits, 0) + rho
    return dict(sorted(out.items()))


def distance(a, b):
    """Largest entry difference between two ``{clbits: matrix}`` dicts."""
    worst = 0.0
    for key in set(a) | set(b):
        ma, mb = a.get(key), b.get(key)
        if ma is None or mb is None:
            worst = max(worst, float(np.abs(ma if ma is not None else mb).max()))
        else:
            worst = max(worst, float(np.abs(ma - mb).max()))
    return worst
