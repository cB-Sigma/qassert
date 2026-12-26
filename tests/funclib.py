"""Oracle circuits used by the assert_function tests: correct ones and typical buggy versions."""

from __future__ import annotations

import math

from qiskit import QuantumCircuit, QuantumRegister


def maj(qc, c, b, a):
    qc.cx(a, b)
    qc.cx(a, c)
    qc.ccx(c, b, a)


def uma(qc, c, b, a):
    qc.ccx(c, b, a)
    qc.cx(a, c)
    qc.cx(c, b)


def cuccaro(n: int, *, bug: str | None = None) -> QuantumCircuit:
    """Cuccaro ripple-carry adder: qubit 0 = carry in (ancilla), a = 1..n, b = n+1..2n, carry out = 2n+1.

    |a>|b>|z> -> |a>|(a + b) mod 2**n>|z XOR carry>, i.e. (a, b + 2**n z) -> (a, (a + b + 2**n z) mod 2**(n+1)).
    """
    qc = QuantumCircuit(2 * n + 2)
    a = list(range(1, n + 1))
    b = list(range(n + 1, 2 * n + 1))
    cout = 2 * n + 1
    if bug == "carry_in":
        qc.x(0)
    carries = [0] + a[:-1]
    for i in range(n):
        maj(qc, carries[i], b[i], a[i])
    if bug != "no_carry_out":
        qc.cx(a[-1], cout)
    order = list(reversed(range(n)))
    if bug == "no_uncompute":
        order = order[:-1]
    for i in order:
        uma(qc, carries[i], b[i], a[i])
    if bug == "carry_in":
        qc.x(0)
    return qc


def cuccaro_registers(n: int) -> dict:
    return {"a": list(range(1, n + 1)), "b": list(range(n + 1, 2 * n + 2))}


def comparator(n: int, *, bug: str | None = None) -> QuantumCircuit:
    """out ^= (a < b): the carry of (~a + b). Qubit 0 = ancilla, a = 1..n, b = n+1..2n, out = 2n+1."""
    qc = QuantumCircuit(2 * n + 2)
    a = list(range(1, n + 1))
    b = list(range(n + 1, 2 * n + 1))
    out = 2 * n + 1
    carries = [0] + a[:-1]
    if bug == "less_equal":
        qc.x(0)
    for q in a:
        qc.x(q)
    for i in range(n):
        maj(qc, carries[i], b[i], a[i])
    qc.cx(a[-1], out)
    for i in reversed(range(n)):
        # undo MAJ exactly (b must be restored, not summed)
        qc.ccx(carries[i], b[i], a[i])
        qc.cx(a[i], carries[i])
        qc.cx(a[i], b[i])
    if bug != "a_left_inverted":
        for q in a:
            qc.x(q)
    if bug == "less_equal":
        qc.x(0)
    return qc


def grover_phase(n: int, marked: int, *, style: str = "hmcxh") -> QuantumCircuit:
    """Phase oracle that flips the sign of |marked>."""
    qc = QuantumCircuit(n)
    zeros = [q for q in range(n) if not (marked >> q) & 1]
    for q in zeros:
        qc.x(q)
    if n == 1:
        qc.z(0)
    elif style == "hmcxh":
        qc.h(n - 1)
        qc.mcx(list(range(n - 1)), n - 1)
        qc.h(n - 1)
    elif style == "mcp":
        qc.mcp(math.pi, list(range(n - 1)), n - 1)
    else:
        raise ValueError(style)
    for q in zeros:
        qc.x(q)
    return qc


def grover_bitflip(n: int, marked: int) -> QuantumCircuit:
    """Bit-flip oracle: qubit n ^= (x == marked)."""
    qc = QuantumCircuit(n + 1)
    qc.mcx(list(range(n)), n, ctrl_state=marked)
    return qc


def and_ladder(n: int, *, uncompute: bool = True, relative_phase: bool = False) -> QuantumCircuit:
    """out ^= AND(x_0..x_{n-1}) with n - 2 clean ancillas (a Toffoli ladder). Registers x, anc, out."""
    x = QuantumRegister(n, "x")
    anc = QuantumRegister(max(n - 2, 1), "anc")
    out = QuantumRegister(1, "out")
    qc = QuantumCircuit(x, anc, out)
    first = qc.rccx if relative_phase else qc.ccx
    steps = [(x[0], x[1], anc[0])] + [(x[i + 1], anc[i - 1], anc[i]) for i in range(1, n - 2)]
    for c1, c2, t in steps:
        first(c1, c2, t)
    qc.ccx(x[n - 1], anc[n - 3], out[0])
    if uncompute:
        for c1, c2, t in reversed(steps):
            qc.ccx(c1, c2, t)
    return qc


def toffoli_clifford_t(qc: QuantumCircuit, a: int, b: int, c: int) -> None:
    """The standard 7-T decomposition of CCX (exact, no relative phase)."""
    qc.h(c)
    qc.cx(b, c)
    qc.tdg(c)
    qc.cx(a, c)
    qc.t(c)
    qc.cx(b, c)
    qc.tdg(c)
    qc.cx(a, c)
    qc.t(b)
    qc.t(c)
    qc.h(c)
    qc.cx(a, b)
    qc.t(a)
    qc.tdg(b)
    qc.cx(a, b)


def margolus(qc: QuantumCircuit, a: int, b: int, c: int) -> None:
    """Relative-phase Toffoli written in H / T / CX: right on basis states, wrong phases."""
    qc.h(c)
    qc.t(c)
    qc.cx(b, c)
    qc.tdg(c)
    qc.cx(a, c)
    qc.t(c)
    qc.cx(b, c)
    qc.tdg(c)
    qc.h(c)
