r"""Matrix-product-state (MPS) simulation with a rigorous bound on the truncation error.

numpy only. Used by the ``mps`` engine (:mod:`qassert.engines.mps`).

Representation
    A state on ``n`` qubits is ``phase * sum_s A_0[s_0] A_1[s_1] ... A_{n-1}[s_{n-1}]``
    with ``A_j`` of shape ``(D_{j}, 2, D_{j+1})``, ``D_0 = D_n = 1``. Site ``j`` is
    qubit ``j`` at all times (non-adjacent gates are applied between SWAPs that
    are undone right after), and the dense index is little-endian as in Qiskit.
    The MPS is kept in *mixed canonical form* around ``center``: every tensor left
    of it is a left isometry (``sum_{a,s} conj(A[a,s,b]) A[a,s,b'] = delta``), every
    tensor right of it a right isometry. Moving the center is a QR sweep: exact,
    no truncation.

Gates
    A one-qubit gate is contracted into its site; a unitary on the physical index
    keeps an isometry an isometry, so nothing is truncated. A two-qubit gate on
    sites ``i, i+1`` (center moved to ``i`` first) gives the two-site tensor
    ``theta' = G theta``, which is split by an SVD ``theta' = U S V^dagger`` and
    truncated to the largest ``chi`` singular values (``chi <= max_bond``, and
    trailing values are dropped while their total weight stays ``<= cutoff``).
    Gates on non-adjacent qubits are applied between SWAP gates, which are
    two-qubit gates like any other (their truncations count). Wider gates are
    expanded through their definitions.

Error bound (what :class:`Simulator` reports)
    Let ``psi_t`` be the exact state after the ``t``-th two-site update and
    ``phi_t`` the MPS. A two-site update is ``phi_t = T_t(U_t phi_{t-1})`` with a
    unitary ``U_t`` and the truncation ``T_t``. Write ``delta_t`` for the sum of the
    squares of the singular values discarded by ``T_t``.

    1. *One truncation.* With the center at the updated pair, the map from the
       two-site tensor to the full state, ``theta -> sum L_a theta_{a s t c} R_c``,
       is an isometry (``L`` is a product of left isometries, ``R`` of right
       isometries), so ``|| U_t phi_{t-1} - T_t(U_t phi_{t-1}) ||_2 = || theta' -
       theta'_kept ||_F = sqrt(delta_t)`` (orthogonality of the SVD). Nothing is
       renormalised, so this is exact, and ``T_t`` is an orthogonal projection:
       ``||phi_t||^2 = ||U_t phi_{t-1}||^2 - delta_t``.
    2. *Accumulation.* By the triangle inequality and the unitarity of ``U_t``::

           ||psi_t - phi_t|| <= ||U_t psi_{t-1} - U_t phi_{t-1}|| + ||U_t phi_{t-1} - phi_t||
                              =  ||psi_{t-1} - phi_{t-1}||    + sqrt(delta_t)

       so after the whole circuit ``||psi - phi||_2 <= epsilon := sum_t sqrt(delta_t)``.
       One-qubit gates, center moves and the global phase change nothing.

    This is the standard argument (e.g. Vidal, PRL 91, 147902 (2003); Verstraete
    and Cirac, PRB 73, 094423 (2006) for a single sweep). It is deliberately the
    triangle-inequality bound, not the popular fidelity *estimate*
    ``prod_t (1 - delta_t)`` (Zhou, Stoudenmire and Waintal, PRX 10, 041038
    (2020)), which is not a bound. Note ``sum_t delta_t = 1 - ||phi||^2`` (point 1),
    and ``epsilon >= sqrt(sum_t delta_t)``: the bound is never below what the lost
    norm alone proves. Floating-point rounding is treated as in the exact
    engines (far below any tolerance); in particular a split that discards
    nothing contributes exactly 0, and a circuit that never truncates has
    ``epsilon = 0``.

Queries
    Overlaps and outcome probabilities are transfer-matrix contractions.
    ``difference_norm`` builds the MPS of ``a - c b`` (direct sum, bond
    dimension ``D_a + D_b``) and reads its norm off a QR sweep, which is
    backward stable: a small difference is obtained to about 1e-14 absolute,
    where ``sqrt(<a|a> - |<b|a>|^2)`` would lose half of the digits (about 1e-8).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from qassert.core import _sim

#: Default largest bond dimension.
DEFAULT_MAX_BOND = 256
#: Default largest discarded weight (sum of squared singular values) per split that is dropped
#: without ``max_bond`` forcing it: removes numerically-zero Schmidt values (about 1e-32 for an
#: exactly rank-deficient split) and nothing that could matter (sqrt(1e-24) = 1e-12 per split).
DEFAULT_CUTOFF = 1e-24
#: Gates up to this width without a definition are synthesised into one- and two-qubit gates.
MAX_SYNTHESIS_QUBITS = 6

_SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


class MpsUnsupported(Exception):
    """The MPS simulator cannot run this circuit (or gave up, see ``Simulator.abandon``)."""


def _svd(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    try:
        return np.linalg.svd(matrix, full_matrices=False)
    except np.linalg.LinAlgError:  # gesdd did not converge: the slower, more robust gesvd
        import scipy.linalg

        return scipy.linalg.svd(matrix, full_matrices=False, lapack_driver="gesvd")


class MPS:
    """A matrix-product state in mixed canonical form (``center``), or with ``center=None``
    when the canonical form is not known (after a projection; see :meth:`canonicalize`)."""

    def __init__(self, tensors: list[np.ndarray], center: int | None, phase: complex = 1.0) -> None:
        self.tensors = tensors
        self.center = center
        self.phase = complex(phase)

    # ---- construction

    @classmethod
    def product(cls, vectors: Sequence[Sequence[complex]]) -> "MPS":
        """Product state; ``vectors[j]`` is the (normalised) state of qubit ``j``."""
        tensors = [np.asarray(v, dtype=complex).reshape(1, 2, 1).copy() for v in vectors]
        return cls(tensors, 0)

    @classmethod
    def zero(cls, n: int) -> "MPS":
        return cls.product([[1.0, 0.0]] * n)

    @classmethod
    def ghz(cls, n: int) -> "MPS":
        """(|0...0> + |1...1>) / sqrt(2), bond dimension 2 (exact)."""
        if n == 1:
            return cls.product([[1 / math.sqrt(2), 1 / math.sqrt(2)]])
        copy = np.zeros((2, 2, 2), dtype=complex)
        copy[0, 0, 0] = copy[1, 1, 1] = 1.0
        first = (np.eye(2, dtype=complex) / math.sqrt(2)).reshape(1, 2, 2)
        last = np.eye(2, dtype=complex).reshape(2, 2, 1)
        state = cls([first] + [copy.copy() for _ in range(n - 2)] + [last], None)
        state.canonicalize()
        return state

    @classmethod
    def w(cls, n: int) -> "MPS":
        """sum_i |0..1_i..0> / sqrt(n), bond dimension 2 (exact)."""
        if n == 1:
            return cls.product([[0.0, 1.0]])
        middle = np.zeros((2, 2, 2), dtype=complex)
        middle[0, 0, 0] = middle[1, 0, 1] = middle[0, 1, 1] = 1.0  # bond 1 = "a 1 was seen"
        first = middle[:1].copy() / math.sqrt(n)
        last = middle[:, :, 1:].copy()
        state = cls([first] + [middle.copy() for _ in range(n - 2)] + [last], None)
        state.canonicalize()
        return state

    @classmethod
    def from_dense(cls, vector: np.ndarray) -> "MPS":
        """Exact MPS of a dense little-endian vector (no truncation)."""
        vector = np.asarray(vector, dtype=complex)
        n = int(round(math.log2(vector.size)))
        # tensor axes in site order 0..n-1: reverse the C-order axes of the little-endian vector
        rest = vector.reshape((2,) * n).transpose(tuple(range(n - 1, -1, -1))).reshape(1, -1)
        tensors = []
        for _ in range(n - 1):
            dl = rest.shape[0]
            q, r = np.linalg.qr(rest.reshape(dl * 2, -1))
            tensors.append(q.reshape(dl, 2, q.shape[1]))
            rest = r
        tensors.append(rest.reshape(rest.shape[0], 2, 1))
        return cls(tensors, n - 1)

    # ---- basic properties

    @property
    def num_qubits(self) -> int:
        return len(self.tensors)

    def copy(self) -> "MPS":
        return MPS([t.copy() for t in self.tensors], self.center, self.phase)

    def max_bond(self) -> int:
        return max((t.shape[2] for t in self.tensors[:-1]), default=1)

    # ---- canonical form

    def canonicalize(self) -> None:
        """Establish the canonical form (exact): a left-to-right QR sweep, center at the last site."""
        self.center = 0
        n = self.num_qubits
        for j in range(n - 1):
            self._shift_right(j)
        self.center = n - 1

    def _shift_right(self, j: int) -> None:
        a = self.tensors[j]
        dl, _, dr = a.shape
        q, r = np.linalg.qr(a.reshape(dl * 2, dr))
        self.tensors[j] = q.reshape(dl, 2, q.shape[1])
        self.tensors[j + 1] = np.tensordot(r, self.tensors[j + 1], axes=(1, 0))

    def _shift_left(self, j: int) -> None:
        a = self.tensors[j]
        dl, _, dr = a.shape
        q, r = np.linalg.qr(a.reshape(dl, 2 * dr).conj().T)  # m^dagger = q r, so m = r^dagger q^dagger
        self.tensors[j] = q.conj().T.reshape(q.shape[1], 2, dr)
        self.tensors[j - 1] = np.tensordot(self.tensors[j - 1], r.conj().T, axes=(2, 0))

    def move_center(self, target: int) -> None:
        if self.center is None:
            self.canonicalize()
        assert self.center is not None
        while self.center < target:
            self._shift_right(self.center)
            self.center += 1
        while self.center > target:
            self._shift_left(self.center)
            self.center -= 1

    # ---- gates

    def apply_1q(self, matrix: np.ndarray, qubit: int) -> None:
        self.tensors[qubit] = np.einsum("ij,ajb->aib", matrix, self.tensors[qubit])

    def apply_adjacent(self, matrix: np.ndarray, site: int, max_bond: int, cutoff: float) -> float:
        """Apply a 4x4 gate to sites ``site, site + 1`` (index bit 0 on ``site``).

        Returns the discarded weight ``delta`` (sum of squared discarded singular values).
        """
        if self.center not in (site, site + 1):
            self.move_center(site)
        a, b = self.tensors[site], self.tensors[site + 1]
        dl, dr = a.shape[0], b.shape[2]
        theta = np.tensordot(a, b, axes=(2, 0))  # [left, s_site, s_site+1, right]
        gate = np.asarray(matrix, dtype=complex).reshape(2, 2, 2, 2)  # [out1, out0, in1, in0]
        theta = np.einsum("xyzw,awzc->ayxc", gate, theta)
        u, s, vh = _svd(theta.reshape(dl * 2, 2 * dr))
        weights = s.real**2
        tail = np.cumsum(weights[::-1])[::-1]  # tail[k] = weight of singular values k, k+1, ...
        keep = len(s)
        while keep > 1 and tail[keep - 1] <= cutoff:
            keep -= 1
        keep = max(1, min(keep, max_bond))
        delta = float(math.fsum(weights[keep:])) if keep < len(s) else 0.0
        self.tensors[site] = u[:, :keep].reshape(dl, 2, keep)
        self.tensors[site + 1] = (s[:keep, None] * vh[:keep]).reshape(keep, 2, dr)
        self.center = site + 1
        return delta

    def apply_2q(self, matrix: np.ndarray, qa: int, qb: int, max_bond: int, cutoff: float) -> list[float]:
        """Apply a two-qubit gate (Qiskit convention: index bit 0 on ``qa``, bit 1 on ``qb``).

        Returns the discarded weight of every split (SWAPs included).
        """
        matrix = np.asarray(matrix, dtype=complex)
        if qa > qb:  # make bit 0 the lower site
            matrix = _SWAP @ matrix @ _SWAP
            qa, qb = qb, qa
        deltas: list[float] = []
        for site in range(qb - 1, qa, -1):  # bring qubit qb next to qa
            deltas.append(self.apply_adjacent(_SWAP, site, max_bond, cutoff))
        deltas.append(self.apply_adjacent(matrix, qa, max_bond, cutoff))
        for site in range(qa + 1, qb):  # and back
            deltas.append(self.apply_adjacent(_SWAP, site, max_bond, cutoff))
        return deltas

    # ---- queries

    def to_dense(self) -> np.ndarray:
        n = self.num_qubits
        out = self.tensors[0].reshape(2, -1)
        for t in self.tensors[1:]:
            out = np.tensordot(out, t, axes=(out.ndim - 1, 0))
        out = out.reshape((2,) * n)
        vec = out.transpose(tuple(range(n - 1, -1, -1))).reshape(2**n)
        return vec * self.phase

    def overlap(self, other: "MPS") -> complex:
        """<self|other>."""
        env = np.ones((1, 1), dtype=complex)
        for a, b in zip(self.tensors, other.tensors):
            env = np.tensordot(np.tensordot(env, a.conj(), axes=(0, 0)), b, axes=([0, 1], [0, 1]))
        return complex(env[0, 0]) * self.phase.conjugate() * other.phase

    def norm_squared(self) -> float:
        if self.center is not None:
            return float(np.vdot(self.tensors[self.center], self.tensors[self.center]).real)
        return float(self.overlap(self).real)

    def difference_norm(self, other: "MPS", coefficient: complex = 1.0) -> float:
        """``|| self - coefficient * other ||``, stably (direct sum, then a QR sweep)."""
        n = self.num_qubits
        if other.num_qubits != n:
            raise ValueError("states on different numbers of qubits")
        a_scale = self.phase
        b_scale = -complex(coefficient) * other.phase
        r = np.ones((1, 1), dtype=complex)
        for j, (a, b) in enumerate(zip(self.tensors, other.tensors)):
            if n == 1:
                block = a * a_scale + b * b_scale
            elif j == 0:
                block = np.concatenate([a * a_scale, b * b_scale], axis=2)
            elif j == n - 1:
                block = np.concatenate([a, b], axis=0)
            else:
                block = np.zeros((a.shape[0] + b.shape[0], 2, a.shape[2] + b.shape[2]), dtype=complex)
                block[: a.shape[0], :, : a.shape[2]] = a
                block[a.shape[0] :, :, a.shape[2] :] = b
            carried = np.tensordot(r, block, axes=(1, 0))
            rows = carried.shape[0] * 2
            _q, r = np.linalg.qr(carried.reshape(rows, carried.shape[2]))
        return float(np.linalg.norm(r))

    def probabilities(self, outcomes: Sequence[int], qubits: Sequence[int]) -> list[float]:
        """``<self|P_x|self>`` for each outcome ``x`` (bit ``j`` = qubit ``qubits[j]``), others traced."""
        qubits = [int(q) for q in qubits]
        if self.center is None:
            self.canonicalize()
        assert self.center is not None
        position = {q: j for j, q in enumerate(qubits)}
        lo = min(qubits + [self.center])
        hi = max(qubits + [self.center])
        out = [0.0] * len(outcomes)
        dim = self.tensors[lo].shape[0]

        def walk(site: int, env: np.ndarray, items: list[int]) -> None:
            while site <= hi and site not in position:
                a = self.tensors[site]
                env = np.tensordot(np.tensordot(env, a.conj(), axes=(0, 0)), a, axes=([0, 1], [0, 1]))
                site += 1
            if site > hi:
                value = max(0.0, float(np.trace(env).real))
                for i in items:
                    out[i] = value
                return
            bit = position[site]
            a = self.tensors[site]
            for b in (0, 1):
                chosen = [i for i in items if (int(outcomes[i]) >> bit) & 1 == b]
                if chosen:
                    m = a[:, b, :]
                    walk(site + 1, m.conj().T @ env @ m, chosen)

        walk(lo, np.eye(dim, dtype=complex), list(range(len(outcomes))))
        return out

    def project_zero(self, qubits: Sequence[int], *, drop: bool) -> "MPS":
        """The state with ``qubits`` projected onto |0> (not renormalised); see ``QueryState``."""
        qubits = sorted(int(q) for q in qubits)
        n = self.num_qubits
        tensors = [t.copy() for t in self.tensors]
        if not drop:
            for q in qubits:
                tensors[q][:, 1, :] = 0.0
            return MPS(tensors, None, self.phase)
        if qubits != list(range(n - len(qubits), n)) or len(qubits) >= n:
            raise ValueError("only the highest-numbered qubits can be dropped, and not all of them")
        tail = np.ones((1, 1), dtype=complex)
        for q in reversed(qubits):
            tail = tensors[q][:, 0, :] @ tail
        keep = tensors[: n - len(qubits)]
        keep[-1] = np.tensordot(keep[-1], tail, axes=(2, 0))
        state = MPS(keep, None, self.phase)
        state.canonicalize()
        return state


# --------------------------------------------------------------------------- the simulator


@dataclass
class Run:
    """Result of :meth:`Simulator.run`."""

    state: MPS
    error_bound: float
    splits: int = 0
    truncations: int = 0  # splits that discarded a non-zero weight
    discarded_weight: float = 0.0  # sum of delta_t (= 1 - ||state||^2 up to rounding)
    max_bond: int = 1
    deltas: list[float] = field(default_factory=list, repr=False)

    def info(self) -> dict[str, Any]:
        return {
            "error_bound": self.error_bound,
            "max_bond_reached": self.max_bond,
            "two_qubit_splits": self.splits,
            "truncating_splits": self.truncations,
            "discarded_weight": self.discarded_weight,
            "norm": math.sqrt(max(0.0, self.state.norm_squared())),
        }


class Simulator:
    """Runs a :class:`qassert.core._sim.Prepared` as an MPS from |0...0>.

    ``max_bond`` and ``cutoff`` control truncation (see the module docstring);
    the run stops with :class:`MpsUnsupported` as soon as the error bound
    exceeds ``abandon`` (no comparison could then be decided).
    """

    def __init__(self, max_bond: int = DEFAULT_MAX_BOND, cutoff: float = DEFAULT_CUTOFF,
                 abandon: float = 1.0) -> None:
        if max_bond < 1:
            raise ValueError("max_bond must be >= 1")
        self.max_bond = int(max_bond)
        self.cutoff = float(cutoff)
        self.abandon = float(abandon)

    def run(self, prepared: Any) -> Run:
        state = MPS.zero(prepared.num_qubits)
        state.phase = complex(np.exp(1j * float(prepared.global_phase)))
        record = Run(state, 0.0)
        bound = 0.0
        # Keyed by id(), so the entry keeps the operation alive: the operations of a definition
        # are temporaries (qiskit builds a new object on every access), and the id of a collected
        # one is reused by the next, which would hand a gate the matrix of a different gate.
        matrices: dict[int, tuple[Any, np.ndarray | None]] = {}

        def matrix_of(operation: Any) -> np.ndarray | None:
            key = id(operation)
            if key not in matrices:
                matrices[key] = (operation, _sim.op_matrix(operation))
            return matrices[key][1]

        def apply(operation: Any, qubits: Sequence[int], index: int, depth: int = 0) -> None:
            nonlocal bound
            name = operation.name
            if name in ("barrier", "delay"):
                return
            if name in ("measure", "reset") or depth > 64:
                raise MpsUnsupported(f"operation '{name}' at instruction {index} is not unitary")
            k = len(qubits)
            if k <= 2:
                mat = matrix_of(operation)
                if mat is None or mat.shape != (2**k, 2**k):
                    raise MpsUnsupported(f"operation '{name}' at instruction {index} is not unitary")
                if k == 0:
                    state.phase *= complex(mat[0, 0])
                elif k == 1:
                    state.apply_1q(mat, qubits[0])
                else:
                    deltas = state.apply_2q(mat, qubits[0], qubits[1], self.max_bond, self.cutoff)
                    record.splits += len(deltas)
                    for delta in deltas:
                        if delta > 0.0:
                            record.truncations += 1
                            record.deltas.append(delta)
                            bound += math.sqrt(delta)
                    record.max_bond = max(record.max_bond, state.max_bond())
                    if bound > self.abandon:
                        raise MpsUnsupported(
                            f"the truncation error bound exceeded {self.abandon:g} at instruction {index} "
                            f"(bond dimension capped at {self.max_bond}): the state is too entangled for this "
                            "bond dimension"
                        )
                return
            definition = getattr(operation, "definition", None)
            if definition is None and k <= MAX_SYNTHESIS_QUBITS and matrix_of(operation) is not None:
                from qiskit import QuantumCircuit, transpile

                wrapper = QuantumCircuit(k)
                wrapper.unitary(matrix_of(operation), range(k))
                definition = transpile(wrapper, basis_gates=["u", "cx"], optimization_level=0)
            if definition is None or definition.num_qubits != k:
                raise MpsUnsupported(
                    f"operation '{name}' at instruction {index} acts on {k} qubits and has no gate-level definition"
                )
            position = {q: j for j, q in enumerate(definition.qubits)}
            for sub in definition.data:
                if sub.clbits:
                    raise MpsUnsupported(f"operation '{name}' at instruction {index} uses classical bits")
                apply(sub.operation, [qubits[position[q]] for q in sub.qubits], index, depth + 1)
            state.phase *= complex(np.exp(1j * float(definition.global_phase)))

        for op in prepared.ops:
            apply(op.operation, list(op.qubits), op.index)
        record.error_bound = float(math.fsum(math.sqrt(d) for d in record.deltas))
        record.discarded_weight = float(math.fsum(record.deltas))
        return record
