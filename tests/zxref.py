"""Numerical reference for the ZX rewrite proofs: the linear map of a diagram, computed with numpy.

A graph-like diagram is a sum over one bit per spider of a product of factors: ``e^(i phase x)`` per
spider, ``(-1)^(x y) / sqrt(2)`` per Hadamard edge, and at a boundary either "the boundary bit equals the
spider's" (plain edge) or the Hadamard factor. :func:`tensor` evaluates that sum by eliminating the
spiders one at a time. Nothing here is used by qassert itself.
"""

from __future__ import annotations

import math

import numpy as np

_H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
_I = np.eye(2, dtype=complex)


def angle(phase) -> float:
    return float(phase[0]) + math.pi * float(phase[1])


def _multiply(factors):
    """The product of ``factors`` (each ``(variables, array)``) as one factor."""
    names = sorted({v for vs, _ in factors for v in vs})
    out = np.ones((2,) * len(names), dtype=complex)
    for vs, array in factors:
        order = sorted(range(len(vs)), key=lambda i: vs[i])
        array = np.transpose(array, order)
        shape = [2 if name in vs else 1 for name in names]
        out = out * array.reshape(shape)
    return tuple(names), out


def tensor(diagram) -> np.ndarray:
    """The map of ``diagram`` as an array with one axis per boundary vertex ``0..2n-1`` (inputs, then outputs).

    As a matrix (rows: output bits, columns: input bits, bit ``q`` of an index for wire ``q``) it is
    :func:`matrix`."""
    n = diagram.n
    factors = []
    for v, phase in diagram.phase.items():
        factors.append(((v,), np.array([1, np.exp(1j * angle(phase))], dtype=complex)))
    for a, b, kind in diagram.edges():
        factors.append(((a, b), _H if kind else _I))
    remaining = set(diagram.phase)
    while remaining:
        def cost(v):
            return len({x for vs, _ in factors if v in vs for x in vs})
        v = min(remaining, key=lambda x: (cost(x), x))
        remaining.discard(v)
        mine = [f for f in factors if v in f[0]]
        factors = [f for f in factors if v not in f[0]]
        names, array = _multiply(mine)
        axis = names.index(v)
        factors.append((names[:axis] + names[axis + 1:], array.sum(axis=axis)))
    names, array = _multiply(factors)
    assert names == tuple(range(2 * n)), names
    return array


def matrix(diagram) -> np.ndarray:
    """``tensor`` as a ``2^n x 2^n`` matrix in Qiskit's convention (qubit ``q`` is bit ``q`` of an index)."""
    n = diagram.n
    t = tensor(diagram)
    # axes: in_0 .. in_(n-1), out_0 .. out_(n-1); a matrix index has qubit n-1 as its most significant bit
    order = [n + q for q in reversed(range(n))] + [q for q in reversed(range(n))]
    return np.transpose(t, order).reshape(2**n, 2**n)


def proportional(a: np.ndarray, b: np.ndarray, tol: float = 1e-8):
    """The factor ``c`` with ``a = c * b`` when there is a non-zero one (and neither is zero), else None.

    The comparison is relative: the map of a diagram with many Hadamard edges is small in absolute terms
    (a factor ``1/sqrt(2)`` per edge)."""
    a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
    size_a, size_b = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if size_a < 1e-150 or size_b < 1e-150:
        return None
    a, b = a / size_a, b / size_b
    i = int(np.argmax(np.abs(b)))
    c = a[i] / b[i]
    if abs(abs(c) - 1) > tol or np.linalg.norm(a - c * b) > tol:
        return None
    return c * size_a / size_b
