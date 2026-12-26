"""Exact arithmetic in the cyclotomic rings ``Z[1/2][zeta_N]``, ``N`` a power of two.

Everything here is integer arithmetic (Python integers, arbitrary precision):
no floating-point number takes part in a decision. The only floats are
conversions *out* of the ring for display and diagnoses (:func:`to_complex`).

Representation
    ``zeta = exp(2 pi i / N)`` with ``N = 2**m >= 4`` (the *order*) and
    ``d = N / 2``. Because ``zeta**d = -1``, the powers ``zeta**0 ..
    zeta**(d-1)`` are a basis of ``Q(zeta)`` over ``Q`` (the field has degree
    ``phi(N) = d``). A ring element is therefore a unique vector of ``d``
    integers ``c`` (``x = sum_j c[j] zeta**j``), together with a denominator
    kept by the caller. Uniqueness is what makes equality exact: two elements
    are equal iff their coefficient vectors are.

    Arrays of ring elements are integer numpy arrays whose last axis has
    length ``d`` (dtype ``int64`` where that is known not to overflow, else
    ``object`` holding Python integers).

    ``sqrt(2) = zeta**(N/8) - zeta**(3N/8)`` lies in the ring for ``N >= 8``,
    so ``1/sqrt(2) = sqrt(2)/2`` needs no separate treatment: denominators
    are powers of two.

Order (:func:`sign_real`)
    A *real* element is ``c[0] + sum_j c[j] cos(2 pi j / N)``. Its sign is
    decided by evaluating that sum in integer interval arithmetic with
    certified bounds on the cosines (:func:`cos_bounds`), doubling the
    precision until the interval excludes zero. Zero itself is recognised
    exactly beforehand (all coefficients zero), so the loop terminates.

Angles (:func:`recognise_angle`)
    The one place a float is *interpreted*: a float angle ``theta`` is read as
    ``pi m / 2**k`` only when ``|theta - pi m / 2**k| <= ANGLE_TOLERANCE_ULPS``
    units in the last place of ``theta`` (of ``2 pi`` for a global phase),
    decided with rational bounds on pi.
"""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Any, Iterable, Sequence

import numpy as np

__all__ = [
    "ANGLE_TOLERANCE_ULPS",
    "GRID_TO_TOLERANCE",
    "Scalar",
    "abs2",
    "angle_too_coarse",
    "conj",
    "cos_bounds",
    "degree",
    "is_real",
    "lift",
    "mul",
    "recognise_angle",
    "sign_real",
    "signs_real",
    "to_complex",
    "to_object",
]

#: A float angle is read as ``pi m / 2**k`` when it is within this many units in the last place.
ANGLE_TOLERANCE_ULPS = 8

#: The grid spacing ``pi / 2**max_k`` must be at least this many times the tolerance, or the angle is not
#: read at all. Without it the tolerance, which grows with the angle, comes within reach of the spacing:
#: at ``max_k = 10`` one float in eight near ``1e11`` lies "within 8 ulps" of some grid point, up to
#: ``5e-4`` rad away from it. With it an unrelated float is read as a grid angle with probability below
#: ``2**-19``, and never moved by more than ``2**-20`` of the spacing (``2.9e-9`` rad at ``max_k = 10``,
#: where it limits angles to ``|theta| < 2**21``; a few ulps of an ordinary angle are ``1e-15``).
GRID_TO_TOLERANCE = 2**20

#: Precision (bits) the sign determination starts with / gives up at.
_SIGN_BITS_START = 128
_SIGN_BITS_MAX = 1 << 17

# pi to 150 decimal places (truncated), as an integer: floor(pi * 10**150). The true value lies in
# (_PI_DIGITS, _PI_DIGITS + 1) / 10**150.
_PI_DIGITS = int(
    "3"
    "14159265358979323846264338327950288419716939937510"
    "58209749445923078164062862089986280348253421170679"
    "82148086513282306647093844609550582231725359408128"
)
PI_LOW = Fraction(_PI_DIGITS, 10**150)
PI_HIGH = Fraction(_PI_DIGITS + 1, 10**150)


def degree(order: int) -> int:
    """``d = order / 2``: the number of integer coefficients of one ring element."""
    if isinstance(order, bool) or not isinstance(order, int) or order < 4 or order & (order - 1):
        raise ValueError(f"the order must be a power of two >= 4, got {order!r}")
    return order // 2


# --------------------------------------------------------------------------- arrays of ring elements


def to_object(array: Any) -> np.ndarray:
    """``array`` as an object array of Python integers (a copy unless it already is one)."""
    array = np.asarray(array)
    if array.dtype == object:
        return array
    if array.dtype.kind not in "iu":
        raise TypeError(f"ring coefficients must be integers, got dtype {array.dtype}")
    return array.astype(object)


def conj(a: np.ndarray) -> np.ndarray:
    """Complex conjugate: ``conj(zeta**j) = zeta**(-j) = -zeta**(d-j)`` for ``0 < j < d``."""
    out = a.copy()
    if a.shape[-1] > 1:
        out[..., 1:] = -a[..., :0:-1]
    return out


def is_real(a: np.ndarray) -> bool:
    """True when every element of ``a`` is real (equal to its conjugate), exactly."""
    return bool(np.all(a == conj(a)))


def shift(a: np.ndarray, j: int) -> np.ndarray:
    """``a * zeta**j`` for any integer ``j`` (a negacyclic shift of the coefficients)."""
    d = a.shape[-1]
    j %= 2 * d
    negate = j >= d
    j %= d
    if j == 0:
        out = a.copy()
    else:
        out = np.empty_like(a)
        out[..., j:] = a[..., : d - j]
        out[..., :j] = -a[..., d - j :]
    return -out if negate else out


def _largest(a: np.ndarray) -> int:
    return int(np.abs(a).max()) if a.size else 0


def mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Elementwise product of two arrays of ring elements (broadcast over the leading axes).

    The result is an object array of Python integers. The work is done in
    ``int64`` when both operands are and ``d * max|a| * max|b| < 2**62`` (no
    partial sum of a product coefficient can then overflow), else with Python
    integers.
    """
    a, b = np.asarray(a), np.asarray(b)
    d = a.shape[-1]
    if b.shape[-1] != d:
        raise ValueError("ring elements of different orders cannot be multiplied (lift them first)")
    for operand in (a, b):
        if operand.dtype != object and operand.dtype.kind not in "iu":
            raise TypeError(f"ring coefficients must be integers, got dtype {operand.dtype}")
    fast = (
        a.dtype != object and b.dtype != object and a.dtype.itemsize <= 8 and b.dtype.itemsize <= 8
        and a.dtype.kind == "i" and b.dtype.kind == "i" and d * _largest(a) * _largest(b) < 2**62
    )
    if fast:
        a, b = a.astype(np.int64, copy=False), b.astype(np.int64, copy=False)
    else:
        a, b = to_object(a), to_object(b)
    shape = np.broadcast_shapes(a.shape[:-1], b.shape[:-1]) + (d,)
    out = np.zeros(shape, dtype=np.int64 if fast else object)
    # iterate over the coefficients of the operand with fewer non-zero ones
    if np.count_nonzero(np.any(a != 0, axis=tuple(range(a.ndim - 1)))) < np.count_nonzero(
        np.any(b != 0, axis=tuple(range(b.ndim - 1)))
    ):
        a, b = b, a
    for j in range(d):
        column = b[..., j : j + 1]
        if not np.any(column != 0):
            continue
        term = a * column
        if j == 0:
            out += term
        else:
            out[..., j:] += term[..., : d - j]
            out[..., :j] -= term[..., d - j :]
    return out.astype(object) if fast else out


def abs2(a: np.ndarray) -> np.ndarray:
    """``|a|**2 = conj(a) * a`` elementwise (real ring elements, as object arrays)."""
    return mul(conj(a), a)


def lift(a: np.ndarray, order: int, new_order: int) -> np.ndarray:
    """Re-express elements of ``Z[zeta_order]`` in ``Z[zeta_new_order]`` (``order`` divides ``new_order``)."""
    d, new_d = degree(order), degree(new_order)
    if a.shape[-1] != d:
        raise ValueError(f"expected {d} coefficients per element for order {order}, got {a.shape[-1]}")
    if new_order == order:
        return a
    if new_order % order:
        raise ValueError(f"order {order} does not divide order {new_order}")
    out = np.zeros(a.shape[:-1] + (new_d,), dtype=a.dtype)
    out[..., :: new_order // order] = a
    return out


def to_complex(a: np.ndarray, order: int, exponent: int = 0) -> np.ndarray:
    """Floating-point values ``2**-exponent * sum_j a[..., j] zeta**j`` (for display and diagnoses only)."""
    d = degree(order)
    roots = np.exp(2j * np.pi * np.arange(d) / order)
    roots[0] = 1.0
    roots[d // 2] = 1j
    scale = -int(exponent)
    if a.dtype == object:
        bits = max((int(v).bit_length() for v in a.flat), default=0)
        drop = max(0, bits - 96)  # keep 96 significant bits of the largest coefficient
        if drop:
            a = a >> drop
            scale += drop
        values = a.astype(float)
    else:
        values = a.astype(float)
    out = values @ roots
    # split the scaling so that neither factor under- or overflows on its own
    half = scale // 2
    return np.ldexp(np.ldexp(out.real, half), scale - half) + 1j * np.ldexp(np.ldexp(out.imag, half), scale - half)


# --------------------------------------------------------------------------- certified cosines

_cos_cache: dict[tuple[int, int], tuple[list[int], list[int]]] = {}


def _isqrt_floor(value: int) -> int:
    return math.isqrt(value)


def _isqrt_ceil(value: int) -> int:
    return 0 if value <= 0 else math.isqrt(value - 1) + 1


def _ceil_div(a: int, b: int) -> int:
    return -((-a) // b)


def cos_bounds(order: int, bits: int) -> tuple[list[int], list[int]]:
    """Integers ``lo[j] <= 2**bits * cos(2 pi j / order) <= hi[j]`` for ``0 <= j < order / 2``.

    Built from ``cos 0 = 1``, ``cos(pi/2) = 0``, ``cos(pi) = -1`` by bisection:
    ``cos((a+b)/2) = (cos a + cos b) / (2 cos((b-a)/2))``, with
    ``cos(pi / 2**k)`` from the half-angle formula. Every step rounds outwards.
    """
    key = (order, bits)
    cached = _cos_cache.get(key)
    if cached is not None:
        return cached
    d = degree(order)
    one = 1 << bits
    # table over the angles i * pi / 2**level, i = 0 .. 2**level
    lo, hi = [one, 0, -one], [one, 0, -one]
    half_lo, half_hi = 0, 0  # bounds on cos(pi / 2**level), level = 1
    size = 2
    while size < d:
        # cos(pi / 2**(level+1)) = sqrt((1 + cos(pi / 2**level)) / 2)
        half_lo = _isqrt_floor(((one + half_lo) * one) // 2)
        half_hi = min(_isqrt_ceil(_ceil_div((one + half_hi) * one, 2)), one)
        new_lo, new_hi = [0] * (2 * size + 1), [0] * (2 * size + 1)
        new_lo[::2], new_hi[::2] = lo, hi
        for i in range(size):
            num_lo, num_hi = lo[i] + lo[i + 1], hi[i] + hi[i + 1]
            # divide the interval [num_lo, num_hi] by 2 * [half_lo, half_hi] (positive), rounding outwards
            den_small, den_large = 2 * half_lo, 2 * half_hi
            new_lo[2 * i + 1] = max(
                (num_lo * one) // (den_small if num_lo < 0 else den_large), -one
            )
            new_hi[2 * i + 1] = min(
                _ceil_div(num_hi * one, den_large if num_hi < 0 else den_small), one
            )
        lo, hi = new_lo, new_hi
        size *= 2
    result = (lo[:d], hi[:d])
    if len(_cos_cache) > 64:
        _cos_cache.clear()
    _cos_cache[key] = result
    return result


def _interval(coefficients: Sequence[int], lo: Sequence[int], hi: Sequence[int]) -> tuple[int, int]:
    low = high = 0
    for c, l, h in zip(coefficients, lo, hi):
        c = int(c)
        if c > 0:
            low += c * l
            high += c * h
        elif c < 0:
            low += c * h
            high += c * l
    return low, high


def sign_real(coefficients: Any, order: int) -> int:
    """Sign (-1, 0 or 1) of one *real* ring element, decided exactly.

    Raises ``ValueError`` when the element is not real, and ``ArithmeticError``
    if the sign is not found within the precision limit (which cannot happen
    for a non-zero element of realistic size; the caller treats it as "not
    decided", never as a sign).
    """
    c = [int(v) for v in np.asarray(coefficients, dtype=object).reshape(-1)]
    d = degree(order)
    if len(c) != d:
        raise ValueError(f"expected {d} coefficients, got {len(c)}")
    if any(c[j] != -c[d - j] for j in range(1, d)):
        raise ValueError("the sign of a non-real ring element was requested")
    if not any(c):
        return 0
    if not any(c[1:]):
        return 1 if c[0] > 0 else -1
    bits = _SIGN_BITS_START
    while bits <= _SIGN_BITS_MAX:
        lo, hi = cos_bounds(order, bits)
        low, high = _interval(c, lo, hi)
        if low > 0:
            return 1
        if high < 0:
            return -1
        bits *= 2
    raise ArithmeticError("could not determine the sign of a ring element within the precision limit")


def signs_real(a: np.ndarray, order: int) -> list[int]:
    """:func:`sign_real` of every element of a 2-D array (one element per row)."""
    return [sign_real(row, order) for row in to_object(a)]


# --------------------------------------------------------------------------- exact scalars


class Scalar:
    """One element of ``Q(zeta_order)``: ``sum_j c[j] zeta**j / den`` with integer ``c`` and ``den > 0``.

    Immutable. Supports ``+ - *`` with another :class:`Scalar` of the same
    order, an ``int`` or a ``Fraction``; exact equality; :meth:`sign` (for a
    real element) and comparisons built on it.
    """

    __slots__ = ("order", "c", "den")

    def __init__(self, order: int, coefficients: Any, den: int = 1) -> None:
        d = degree(order)
        c = np.array([int(v) for v in np.asarray(coefficients, dtype=object).reshape(-1)], dtype=object)
        if c.shape != (d,):
            raise ValueError(f"expected {d} coefficients for order {order}, got {c.shape}")
        den = int(den)
        if den <= 0:
            raise ValueError("the denominator must be positive")
        g = math.gcd(den, *[int(v) for v in c])
        if g > 1:
            c = c // g
            den //= g
        self.order = order
        self.c = c
        self.den = den

    # ---- construction

    @classmethod
    def rational(cls, order: int, value: Any) -> "Scalar":
        value = Fraction(value)
        c = [0] * degree(order)
        c[0] = value.numerator
        return cls(order, c, value.denominator)

    @classmethod
    def root(cls, order: int, power: int) -> "Scalar":
        """``zeta**power``."""
        d = degree(order)
        power %= order
        c = [0] * d
        c[power % d] = -1 if power >= d else 1
        return cls(order, c)

    def _coerce(self, other: Any) -> "Scalar":
        if isinstance(other, Scalar):
            if other.order != self.order:
                raise ValueError("scalars of different orders (lift one of them first)")
            return other
        if isinstance(other, (int, Fraction)) and not isinstance(other, bool):
            return Scalar.rational(self.order, other)
        raise TypeError(f"cannot combine a ring scalar with {type(other).__name__}")

    def lifted(self, new_order: int) -> "Scalar":
        return Scalar(new_order, lift(self.c, self.order, new_order), self.den)

    # ---- arithmetic

    def __add__(self, other: Any) -> "Scalar":
        o = self._coerce(other)
        return Scalar(self.order, self.c * o.den + o.c * self.den, self.den * o.den)

    __radd__ = __add__

    def __neg__(self) -> "Scalar":
        return Scalar(self.order, -self.c, self.den)

    def __sub__(self, other: Any) -> "Scalar":
        return self + (-self._coerce(other))

    def __rsub__(self, other: Any) -> "Scalar":
        return self._coerce(other) - self

    def __mul__(self, other: Any) -> "Scalar":
        o = self._coerce(other)
        return Scalar(self.order, mul(self.c, o.c), self.den * o.den)

    __rmul__ = __mul__

    def conjugate(self) -> "Scalar":
        return Scalar(self.order, conj(self.c), self.den)

    def abs2(self) -> "Scalar":
        return self * self.conjugate()

    def real_part(self) -> "Scalar":
        return Scalar(self.order, self.c + conj(self.c), 2 * self.den)

    # ---- predicates

    def is_zero(self) -> bool:
        return not any(int(v) for v in self.c)

    def is_real(self) -> bool:
        return is_real(self.c)

    def __eq__(self, other: Any) -> bool:
        try:
            o = self._coerce(other)
        except TypeError:
            return NotImplemented
        return self.den == o.den and bool(np.all(self.c == o.c))

    def __hash__(self) -> int:
        return hash((self.order, tuple(int(v) for v in self.c), self.den))

    def sign(self) -> int:
        """-1, 0 or 1 (the element must be real)."""
        return sign_real(self.c, self.order)

    def __le__(self, other: Any) -> bool:
        return (self - other).sign() <= 0

    def __lt__(self, other: Any) -> bool:
        return (self - other).sign() < 0

    def __ge__(self, other: Any) -> bool:
        return (self - other).sign() >= 0

    def __gt__(self, other: Any) -> bool:
        return (self - other).sign() > 0

    # ---- display only

    def __complex__(self) -> complex:
        # scale numerator and denominator down together so that both fit a float
        bits = max(self.den.bit_length(), max((int(v).bit_length() for v in self.c), default=0))
        drop = max(0, bits - 900)
        c = np.array([float(int(v) >> drop) for v in self.c])
        return complex(to_complex(c, self.order)) / float((self.den >> drop) or 1)

    def __float__(self) -> float:
        return complex(self).real

    def __repr__(self) -> str:
        return f"Scalar(order={self.order}, c={[int(v) for v in self.c]}, den={self.den})"


def total(a: np.ndarray, order: int, den: int = 1) -> Scalar:
    """Sum of all ring elements of ``a`` as a :class:`Scalar` with denominator ``den``."""
    a = to_object(a)
    d = a.shape[-1]
    summed = a.reshape(-1, d).sum(axis=0) if a.size else np.zeros(d, dtype=object)
    return Scalar(order, summed, den)


# --------------------------------------------------------------------------- angles


def _angle_tolerance(value: float, scale: float) -> Fraction:
    return ANGLE_TOLERANCE_ULPS * Fraction(math.ulp(max(abs(value), float(scale))))


def angle_too_coarse(value: float, max_k: int, *, scale: float = 0.0) -> bool:
    """True when the float ``value`` is too large to be read on the grid ``pi / 2**max_k`` at all.

    The window of floats that would be read as one grid point (the tolerance of
    :func:`recognise_angle`) is then not negligible against the grid spacing
    (more than ``1 / GRID_TO_TOLERANCE`` of it), so an unrelated number could
    be taken for a grid angle.
    """
    return PI_LOW * Fraction(1, 2**max_k) < GRID_TO_TOLERANCE * _angle_tolerance(float(value), scale)


def recognise_angle(theta: Any, max_k: int, *, scale: float = 0.0) -> tuple[int, int] | None:
    """Read a float angle as ``pi * m / 2**k`` with ``k <= max_k``: returns ``(m, k)`` in lowest terms.

    ``theta == 0`` is ``(0, 0)`` exactly. Any other value is accepted only when
    ``|theta - pi m / 2**k| <= ANGLE_TOLERANCE_ULPS * ulp(max(|theta|, scale))``
    (decided with rational bounds on pi, so the test itself is exact) and when
    the grid spacing ``pi / 2**max_k`` is at least ``GRID_TO_TOLERANCE`` times
    that tolerance, so that it singles out one ``m`` beyond doubt (a huge
    angle, whose unit in the last place is not negligible against the grid, is
    not read). Returns None otherwise (not finite, not a real number, not on
    the grid).

    ``scale`` is 0 for a gate angle: the tolerance is relative to the angle
    itself, and a tiny non-zero angle is never read as 0. For a *global phase*
    the caller passes ``2 pi``: Qiskit keeps global phases reduced modulo
    ``2 pi`` in floating point (``compose``, ``inverse``), which leaves errors
    of a few units in the last place of ``2 pi`` whatever the size of the
    result, so ``qc.compose(qc.inverse())`` has a phase like ``4e-16``.
    """
    if isinstance(theta, bool):
        return None
    try:
        value = float(theta)
    except (TypeError, ValueError):
        return None
    if isinstance(theta, complex) or not math.isfinite(value):
        return None
    if isinstance(theta, int):
        if theta != 0:
            return None  # a non-zero integer number of radians is never a rational multiple of pi
        return (0, 0)
    if value == 0.0:
        return (0, 0)
    x = Fraction(value)
    tolerance = _angle_tolerance(value, scale)
    step = Fraction(1, 2**max_k)
    if angle_too_coarse(value, max_k, scale=scale):
        return None
    # m = round(x / (pi * step)); pi is known to 150 digits, so both bounds give the same m unless
    # x sits on a rounding boundary (then it is not on the grid anyway)
    estimates = {round(x / (PI_LOW * step)), round(x / (PI_HIGH * step))}
    if len(estimates) != 1:
        return None
    m = estimates.pop()
    # |x - pi * m * step| <= tolerance for every pi in [PI_LOW, PI_HIGH]
    if abs(x - PI_LOW * m * step) > tolerance or abs(x - PI_HIGH * m * step) > tolerance:
        return None
    if m == 0:
        # a non-zero gate angle is never read as 0, however small (not even a subnormal one, whose
        # ulp is as large as itself); a global phase within the tolerance of 0 is
        return (0, 0) if scale > 0 else None
    k = max_k
    while k > 0 and m % 2 == 0:
        m //= 2
        k -= 1
    return (m, k)


def angle_text(m: int, k: int) -> str:
    """``pi*m/2^k`` as text (``0``, ``pi``, ``-3*pi/4``, ...)."""
    if m == 0:
        return "0"
    head = {1: "pi", -1: "-pi"}.get(m, f"{m}*pi")
    return head if k == 0 else f"{head}/{2**k}"


def terms_to_coefficients(terms: Iterable[tuple[Fraction, int]], order: int) -> list[int]:
    """Coefficient vector of ``sum coefficient * exp(2 pi i * turn)`` (every ``turn * order`` an integer)."""
    d = degree(order)
    out = [0] * d
    for turn, coefficient in terms:
        position = turn * order
        if position.denominator != 1:
            raise ValueError(f"exp(2 pi i * {turn}) is not a power of zeta_{order}")
        j = position.numerator % order
        if j >= d:
            out[j - d] -= coefficient
        else:
            out[j] += coefficient
    return out
