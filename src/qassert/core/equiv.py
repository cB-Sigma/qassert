"""equiv: do two circuits implement the same unitary (or the same measured circuit)?

Both circuits are first brought to a common form:

* final measurements, barriers and delays are removed and the measurement map
  (which qubit each classical bit ends up holding) is recorded;
* a transpiled circuit (one with a ``.layout``) is mapped back to its original
  qubit order, including the routing permutation, exactly like
  ``Operator.from_circuit``; its measurements follow the qubits;
* the narrower circuit is padded with idle qubits. Extra qubits (ancillas) must
  therefore be left unchanged: ``b == a (x) identity``;
* qubits that no gate touches in either circuit are left out of the computation
  (the identity on them is trivially equal). Results still use full-width
  bitstrings and the original qubit indices.

What is compared (``compare``):

* ``"unitary"`` - the unitaries before measurement, up to one global phase.
* ``"measured"`` - the circuits as measured in the computational basis:
  ``U_b = D U_a`` for some diagonal unitary ``D``. This holds iff both circuits
  give the same outcome distribution on every input state (the rows of ``U_b``
  are phase multiples of the rows of ``U_a``). A transpiler that removes
  diagonal gates in front of measurements keeps this, but not the unitary.
* ``"auto"`` - ``"measured"`` when both circuits end in final measurements of
  every non-ancilla qubit, else ``"unitary"``.

Measurements: when both circuits have final measurements their maps
``{clbit: logical qubit}`` must be equal, otherwise the result is a fail with
QA205 whatever the unitaries are. When only one circuit has measurements they
are ignored (QA103 info) and ``"auto"`` compares unitaries.

Tolerance (``atol``), one definition for every width and method. The distance
between the circuits is an operator norm, i.e. the largest distance between
their two output states over all (normalised) input states:

* unitary: ``d = min_theta ||U_b - e^{i*theta} U_a||_op`` (one global phase
  removed). With eigenphases ``phi_j`` of ``U_a^dagger U_b`` this is
  ``2 sin(arc/4)``, ``arc`` being the smallest arc that contains every
  ``phi_j``. Example: an extra ``rz(eps)`` anywhere gives ``d = 2 sin(eps/4)``
  whatever the width. With ``up_to_global_phase=False``: ``||U_b - U_a||_op``.
* measured: ``d = ||U_b - D U_a||_op`` with the best-fit diagonal phases
  ``D_yy = phase(sum_x U_b[y,x] conj(U_a[y,x]))``.

The circuits are equivalent iff ``d <= atol``. (``metrics.max_entry_difference``
is the largest matrix-entry difference; it is informational only, because its
size depends on how spread out the matrix is, e.g. on the number of qubits.)

Methods:

* ``"operator"`` - dense unitaries (up to ``MAX_OPERATOR_QUBITS`` qubits): ``d``
  is decided exactly (cheap rigorous bounds first, eigenvalues when they do not
  settle it). Confidence ``exact``.
* ``"qcec"`` - MQT QCEC decision-diagram / ZX checkers in a worker process that
  is killed at the timeout, with QCEC's tolerances set from ``atol``, plus an
  exact post-check: both circuits are simulated on a deterministic set of
  inputs (up to ``MAX_PROBE_QUBITS`` qubits), which gives a rigorous lower bound
  on ``d``. A bound above ``atol`` is a fail (confidence ``exact``) whatever QCEC
  said. QCEC's "not equivalent" without such a witness is decided exactly
  (<= ``MAX_OPERATOR_QUBITS`` qubits) or re-checked with a 4x looser tolerance:
  still different -> fail (``formal``); equivalent at the looser tolerance ->
  inconclusive, the difference being comparable to ``atol``. QCEC's "equivalent"
  without a witness is a pass (``formal``). Known limit: QCEC's ZX checker treats
  phases within about 5e-8 rad as equal, so for ``atol`` below that a difference
  smaller than 5e-8 that no probe input exposes can still pass.
* ``"auto"`` - operator up to ``AUTO_OPERATOR_QUBITS`` qubits, QCEC above.

Bitstrings and qubit indices in the result use the common (original/virtual)
qubit order, Qiskit little-endian: qubit 0 is the rightmost bit.
"""

from __future__ import annotations

import itertools
import math
import numbers
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from qiskit import QuantumCircuit

from qassert.core import _sim
from qassert.core._sim import (
    BIT_ORDER_NOTE,
    SINGLE_QUBIT_GATES,
    CircuitInputError,
    Op,
    Prepared,
    Unsupported,
    bitstring,
    fmt,
)
from qassert.engines import base as _engines
from qassert.engines import qcec as _qcec_engine
from qassert.engines import session as _session
from qassert.engines.select import Strategy
from qassert.result import CheckResult, Finding, input_error

TOOL = "equiv"

#: "auto" uses dense operators up to this width and QCEC above it.
AUTO_OPERATOR_QUBITS = 10
#: "auto" uses an exact-arithmetic engine (when one asks to be used by "auto") up to this width.
AUTO_EXACT_QUBITS = 6
#: Largest width for method="operator" and for exact decisions after QCEC.
MAX_OPERATOR_QUBITS = _sim.MAX_UNITARY_QUBITS
#: Qubit permutations (QA202) are searched exhaustively up to this width.
MAX_PERMUTATION_QUBITS = 8
#: Single-gate differences (QA203) are searched up to this width.
MAX_SINGLE_GATE_QUBITS = 10
#: Both circuits are simulated on probe inputs after QCEC up to this width.
MAX_PROBE_QUBITS = _sim.MAX_STATEVECTOR_QUBITS
#: Work budget for probing, in (gates x amplitudes); bounds the number of probe inputs.
PROBE_BUDGET = 3e8
#: Random basis inputs / random product-state inputs in the probe set.
PROBE_RANDOM_BASIS = 16
PROBE_RANDOM_PRODUCT = 4
#: Seed of the probe inputs (fixed: same circuits, same probes, same result).
PROBE_SEED = 20240229
#: Outputs whose fidelity is below 1 by more than this are reported as separated.
SEPARATION = 1e-9
#: A simulated fidelity this far below 1 after QCEC said "equivalent" is a checker disagreement.
DISAGREEMENT = 1e-6
#: Amplitudes listed per output state in a counterexample.
TOP_K = 8
#: QCEC settings live with the engine (qassert.engines.qcec); re-exported for compatibility.
QCEC_GRACE_SECONDS = _qcec_engine.QCEC_GRACE_SECONDS
QCEC_SEED = _qcec_engine.QCEC_SEED
QCEC_MIN_TOLERANCE = _qcec_engine.QCEC_MIN_TOLERANCE
#: Factor by which QCEC's tolerance is loosened to see whether a difference is comparable to atol.
QCEC_LOOSE_FACTOR = 4.0

METHODS = ("auto", "operator", "qcec")
COMPARE_MODES = ("auto", "unitary", "measured")

#: How each QCEC ``EquivalenceCriterion`` name is interpreted.
QCEC_OUTCOMES = {
    "equivalent": "equivalent",
    "equivalent_up_to_global_phase": "equivalent",
    "not_equivalent": "not_equivalent",
    # may be a *relative* phase, which is not equivalence: never a pass
    "equivalent_up_to_phase": "inconclusive",
    "probably_equivalent": "inconclusive",
    "probably_not_equivalent": "inconclusive",
    "no_information": "inconclusive",
}


@dataclass(frozen=True)
class _Frame:
    """Maps the compared (non-idle) qubits back to the full common register."""

    labels: tuple[int, ...]  # labels[j] = original index of compared qubit j
    full: int  # width of the common register

    @property
    def n(self) -> int:
        return len(self.labels)

    def bits(self, index: int) -> str:
        """Full-width bitstring of a basis index over the compared qubits (idle qubits are 0)."""
        if len(self.labels) == self.full:
            return bitstring(index, self.full)
        value = 0
        for j, q in enumerate(self.labels):
            value |= ((int(index) >> j) & 1) << q
        return bitstring(value, self.full)

    def top(self, state: np.ndarray, k: int = TOP_K) -> list[dict[str, Any]]:
        rows = _sim.top_amplitudes(state, self.n, k)
        for row in rows:
            row["basis"] = self.bits(int(row["basis"], 2))
        return rows


# --------------------------------------------------------------------------- operator maths


def _compare_unitaries(ua: np.ndarray, ub: np.ndarray) -> tuple[float, float, float]:
    """Return (process fidelity, best-fit global phase theta, max entry of |U_b - e^{i theta} U_a|)."""
    dim = ua.shape[0]
    tr = complex(np.vdot(ua, ub)) / dim
    theta = float(np.angle(tr)) if abs(tr) > 1e-12 else 0.0
    dist = float(np.max(np.abs(ub - np.exp(1j * theta) * ua)))
    return min(abs(tr) ** 2, 1.0), theta, dist


@dataclass(frozen=True)
class _Distance:
    """Operator-norm distance between two unitaries, as far as it had to be computed.

    ``lower <= distance <= upper`` always holds; ``within`` is the exact answer
    to ``distance <= atol`` (the bounds are tightened until they decide it).
    """

    lower: float
    upper: float
    within: bool


def _joint_phase_bound(nd: np.ndarray, na: np.ndarray, c: np.ndarray, atol: float, tight: bool = True) -> float:
    """Rigorous lower bound on ``min_theta max_r ||b_r - e^{i theta} a_r||_2`` over pairs of vectors.

    The pairs are given relative to a reference phase rho: with ``delta_r = b_r - rho a_r``,
    ``nd = ||delta_r||^2``, ``na = ||a_r||^2`` and ``c = rho <delta_r|a_r>``. Writing
    ``e^{i theta} = rho e^{i t}`` and ``z = 1 - e^{i t}``::

        ||b_r - e^{i theta} a_r||^2 = nd + |z|^2 na + 2 Re(z c)

    At ``t = 0`` the maximum over r is ``G0 = sqrt(max nd)``, so the minimiser lies where
    ``|z| ||a_0|| <= G0 + ||delta_0||`` (triangle inequality on the pair closest to the
    reference). That confines t to a window; every term is Lipschitz in t with constant
    ``max ||a_r||``, so the minimum over a grid minus the grid's resolution is a true lower
    bound. ``tight=False`` returns a coarser (still valid) bound as soon as it exceeds ``atol``.
    """
    if nd.size == 0:
        return 0.0
    amax = math.sqrt(float(np.max(na)))
    r0 = int(np.argmin(nd))
    top = math.sqrt(float(np.max(nd)))
    reach = (top + math.sqrt(float(nd[r0]))) / max(math.sqrt(float(na[r0])), 1e-300)
    width = math.pi if reach >= 2.0 else 2.0 * math.asin(reach / 2.0)

    def grid_bound(steps: int) -> float:
        t = np.linspace(-width, width, 2 * steps + 1)
        z = 1.0 - np.exp(1j * t)
        worst = np.zeros(t.size)
        for start in range(0, nd.size, 512):
            block = slice(start, start + 512)
            values = nd[block][None, :] + (np.abs(z) ** 2)[:, None] * na[block][None, :]
            values = values + 2.0 * np.real(z[:, None] * c[block][None, :])
            worst = np.maximum(worst, np.max(values, axis=1))
        return max(math.sqrt(max(float(np.min(worst)), 0.0)) - (width / steps) * amax, 0.0)

    if not tight:
        coarse = grid_bound(32)
        if coarse > atol:
            return coarse
    return grid_bound(2048)


def _eigenphase_spread(w: np.ndarray, small: bool) -> np.ndarray:
    """Eigenphases of a unitary ``w`` (``small``: w is within 0.5 of the identity in Frobenius norm)."""
    if small:
        # w = exp(iA) with A Hermitian and small: (w - w^dagger)/2i = sin(A), a Hermitian eigenproblem
        s = (w - w.conj().T) / 2j
        return np.arcsin(np.clip(np.linalg.eigvalsh((s + s.conj().T) / 2), -1.0, 1.0))
    return np.angle(np.linalg.eigvals(w))


def _distance(ua: np.ndarray, ub: np.ndarray, atol: float, mode: str, full: bool = False) -> _Distance:
    """Operator-norm distance between ``ub`` and ``ua``, decided against ``atol``.

    ``mode``:

    * ``"phase"`` - ``min_theta ||U_b - e^{i theta} U_a||_op``: the largest
      distance between the two output states over all input states, after
      removing one global phase. Equals ``2 sin(arc/4)`` where ``arc`` is the
      smallest arc containing all eigenphases of ``U_a^dagger U_b``.
    * ``"strict"`` - ``||U_b - U_a||_op``.
    * ``"measured"`` - ``||U_b - D U_a||_op`` with the diagonal phase matrix
      ``D_yy = phase(sum_x U_b[y,x] conj(U_a[y,x]))`` (best fit per output row).

    Cheap bounds are tried first (columns of the difference from below, its
    Frobenius norm from above); the exact value is computed only when they do
    not settle ``distance <= atol``. ``full`` computes both bounds even when the
    first one already decides (for reporting).
    """
    dim = ua.shape[0]
    overlaps = np.einsum("yx,yx->x", ua.conj(), ub)  # <a_x|b_x> per basis input x
    if mode == "measured":
        rows = np.einsum("yx,yx->y", ua.conj(), ub)
        mag = np.abs(rows)
        ok = mag > 1e-12
        phase = np.where(ok, rows / np.where(ok, mag, 1.0), 1.0)
        diff = ub - phase[:, None] * ua
        upper = float(np.linalg.norm(diff))
        if upper <= atol and not full:
            return _Distance(0.0, upper, True)
        lower = float(np.sqrt(np.max(np.sum(np.abs(diff) ** 2, axis=0))))
        if upper <= atol:
            return _Distance(lower, upper, True)
        if lower > atol:
            return _Distance(lower, upper, False)
        exact = math.sqrt(max(float(np.linalg.eigvalsh(diff.conj().T @ diff)[-1]), 0.0))
        return _Distance(exact, exact, exact <= atol)
    if mode == "strict":
        rho = 1.0 + 0.0j
    else:
        # quick exit for clearly different circuits: some basis input has output fidelity well below 1
        # (1 - |overlap| carries a rounding error of about 1e-15, hence the 1e-12 floor; the bound
        # returned here is only good to a few digits, so it is not used when bounds are reported)
        if not full and 1.0 - float(np.min(np.abs(overlaps))) > max(atol * atol, 1e-12):
            lower = math.sqrt(max(2.0 - 2.0 * float(np.min(np.abs(overlaps))) - 1e-14, 0.0))
            return _Distance(lower, 2.0, False)
        tr = complex(np.sum(overlaps))
        rho = tr / abs(tr) if abs(tr) > 1e-12 else 1.0 + 0.0j
    diff = ub - rho * ua
    upper = float(np.linalg.norm(diff))
    if upper <= atol and not full:
        return _Distance(0.0, upper, True)
    nd = np.sum(np.abs(diff) ** 2, axis=0)
    if mode == "strict":
        lower = math.sqrt(float(np.max(nd)))
    else:
        na = np.sum(np.abs(ua) ** 2, axis=0)
        c = np.einsum("yx,yx->x", diff.conj(), ua) * rho
        lower = _joint_phase_bound(nd, na, c, atol, tight=full)
    if upper <= atol:
        return _Distance(min(lower, upper), upper, True)
    if lower > atol:
        return _Distance(lower, upper, False)
    phases = _eigenphase_spread(np.conj(rho) * (ua.conj().T @ ub), upper < 0.5)
    if mode == "strict":
        exact = float(np.max(2.0 * np.abs(np.sin(phases / 2.0))))
    else:
        ordered = np.sort(phases)
        gaps = np.diff(np.concatenate([ordered, ordered[:1] + 2.0 * np.pi]))
        arc = 2.0 * np.pi - float(np.max(gaps)) if dim > 1 else 0.0
        exact = 2.0 * math.sin(min(arc, 2.0 * np.pi) / 4.0)
    return _Distance(exact, exact, exact <= atol)


def _mode(up_to_global_phase: bool, measured: bool) -> str:
    return "measured" if measured else ("phase" if up_to_global_phase else "strict")


def _same(ua: np.ndarray, ub: np.ndarray, atol: float, up_to_global_phase: bool, measured: bool = False) -> bool:
    return _distance(ua, ub, atol, _mode(up_to_global_phase, measured)).within


def _conjugate_permutation(u: np.ndarray, perm: tuple[int, ...], n: int) -> np.ndarray:
    """``P U P^dagger`` where P relabels qubit ``i`` to ``perm[i]``."""
    rows = _sim.permute_qubits(u, perm, n)
    return _sim.permute_qubits(rows.T, perm, n).T


def _permutation_finding(
    ua: np.ndarray, ub: np.ndarray, frame: _Frame, atol: float, up_to_global_phase: bool, measured: bool
) -> Finding | None:
    """QA202: reversal first, then all other permutations in lexicographic order."""
    n = frame.n
    if n < 2:
        return None
    reverse = tuple(range(n - 1, -1, -1))
    identity = tuple(range(n))
    perms = [reverse]
    if 2 < n <= MAX_PERMUTATION_QUBITS:
        perms += [p for p in itertools.permutations(range(n)) if p not in (identity, reverse)]
    # Cheap necessary condition, evaluated for many permutations at once:
    # P U_a P^dagger = e^{i theta} U_b  implies  |<P U_a r, U_b P r>| = 1 for any unit vector r
    # (measured comparison: the two vectors have equal entry magnitudes).
    dim = 2**n
    rng = np.random.default_rng(PROBE_SEED)
    probe = rng.normal(size=dim) + 1j * rng.normal(size=dim)
    probe /= np.linalg.norm(probe)
    image = ua @ probe
    bits = (np.arange(dim)[:, None] >> np.arange(n)[None, :]) & 1
    found = None
    for start in range(0, len(perms), 2048):
        chunk = perms[start : start + 2048]
        # maps[p, x] = index of basis state x after relabelling qubit i -> perm[i]
        maps = (1 << np.array(chunk)) @ bits.T
        p_probe = np.empty((len(chunk), dim), dtype=complex)
        p_image = np.empty((len(chunk), dim), dtype=complex)
        np.put_along_axis(p_probe, maps, np.broadcast_to(probe, maps.shape), axis=1)
        np.put_along_axis(p_image, maps, np.broadcast_to(image, maps.shape), axis=1)
        other = p_probe @ ub.T
        if measured:
            candidates = np.flatnonzero(np.max(np.abs(np.abs(other) - np.abs(p_image)), axis=1) <= 1e-6)
        else:
            scores = np.abs(np.einsum("px,px->p", p_image.conj(), other))
            candidates = np.flatnonzero(np.abs(scores - 1.0) <= 1e-6)
        for index in candidates:
            perm = chunk[int(index)]
            if _same(_conjugate_permutation(ua, perm, n), ub, atol, up_to_global_phase, measured):
                found = perm
                break
        if found is not None:
            break
    if found is None:
        return None
    moves = ", ".join(f"{frame.labels[i]}->{frame.labels[j]}" for i, j in enumerate(found) if i != j)
    whole = frame.n == frame.full
    if found == reverse and whole:
        message = "b equals a with the qubit order reversed."
        hint = (
            "Qiskit is little-endian (qubit 0 is the rightmost bit). One circuit uses the opposite "
            "qubit order: reverse its qubit indices (circuit.reverse_bits())."
        )
    else:
        message = f"b equals a after relabelling qubits ({moves})."
        hint = f"Each a->b in [{moves}] means: qubit a of circuit a plays the role of qubit b in circuit b."
    full_perm = list(range(frame.full))
    for i, j in enumerate(found):
        full_perm[frame.labels[i]] = frame.labels[j]
    return Finding(
        "QA202",
        message,
        hint=hint,
        data={
            "kind": "reversed" if found == reverse and whole else "permutation",
            "permutation": full_perm,
            "convention": "permutation[i] = j: qubit i of circuit a corresponds to qubit j of circuit b",
        },
    )


def _single_gate_finding(
    ua: np.ndarray, ub: np.ndarray, frame: _Frame, atol: float, up_to_global_phase: bool, measured: bool
) -> Finding | None:
    """QA203: ``b == a`` with one extra gate at the start, then at the end
    (qubit ascending, gates in the order x, y, z, h, s, sdg, t, tdg)."""
    n = frame.n
    found: list[dict[str, Any]] = []
    for position in ("start", "end"):
        for qubit in range(n):
            for name, gate in SINGLE_QUBIT_GATES.items():
                if position == "start":  # U_a . G
                    candidate = _sim.apply_matrix(ua.T, gate.T, [qubit], n).T
                else:  # G . U_a
                    candidate = _sim.apply_matrix(ua, gate, [qubit], n)
                if _same(candidate, ub, atol, up_to_global_phase, measured):
                    found.append({"gate": name, "qubit": frame.labels[qubit], "position": position})
    if not found:
        return None
    first = found[0]
    return Finding(
        "QA203",
        f"b equals a with one extra {first['gate'].upper()} gate on qubit {first['qubit']} "
        f"at the {first['position']} of the circuit.",
        hint=f"Look for a missing or extra {first['gate'].upper()} (or its inverse) on qubit {first['qubit']} "
        f"near the {first['position']} of one of the circuits.",
        data={"gate": first["gate"], "qubit": first["qubit"], "position": first["position"], "all_matches": found},
    )


def _counterexample(ua: np.ndarray, ub: np.ndarray, frame: _Frame, strict_phase: bool) -> dict[str, Any]:
    """Input on which the two circuits differ most.

    Basis inputs are ranked by output fidelity (lowest first, ties to the smaller
    index). If every basis input gives the same output up to a phase, the
    circuits differ by relative phases between inputs; then a two-state
    superposition (|x1> + |x2>)/sqrt(2) is returned (or, with
    ``strict_phase``, the basis input whose output phase is most off).
    """
    overlaps = np.einsum("yx,yx->x", ua.conj(), ub)
    fid = np.clip(np.abs(overlaps) ** 2, 0.0, 1.0)
    worst = _sim.top_indices(1.0 - fid, 1)[0]
    if 1.0 - fid[worst] > SEPARATION:
        return _cex_record("basis", [worst], ua[:, worst], ub[:, worst], frame)
    phases = overlaps / np.abs(overlaps)
    x1 = 0
    x2 = _sim.top_indices(np.abs(phases - phases[x1]), 1)[0]
    if abs(phases[x2] - phases[x1]) > SEPARATION:
        out_a = (ua[:, x1] + ua[:, x2]) / math.sqrt(2)
        out_b = (ub[:, x1] + ub[:, x2]) / math.sqrt(2)
        record = _cex_record("superposition", [x1, x2], out_a, out_b, frame)
        record["separates_outputs"] = bool(1.0 - record["output_fidelity"] > SEPARATION)
        return record
    record = _cex_record("basis", [x1], ua[:, x1], ub[:, x1], frame)
    if strict_phase:
        record["output_phase_difference_radians"] = float(np.angle(phases[x1]))
    # No basis input (or pair of basis inputs) separates the circuits: they differ only by a
    # global phase (strict_phase) or by a small numerical amount. This input is not a witness.
    record["separates_outputs"] = False
    return record


def _tv(out_a: np.ndarray, out_b: np.ndarray) -> float:
    """Total-variation distance between the two outcome distributions."""
    return 0.5 * float(np.sum(np.abs(np.abs(out_a) ** 2 - np.abs(out_b) ** 2)))


def _measured_counterexample(ua: np.ndarray, ub: np.ndarray, frame: _Frame) -> dict[str, Any]:
    """Input on which the two *measured* circuits differ most (outcome distributions).

    Basis inputs are ranked by total-variation distance (largest first, ties to
    the smaller index). If every basis input gives the same distribution, the
    row phases are inconsistent between inputs and a superposition
    (|x1> + c|x2>)/sqrt(2), c in {1, i}, is returned.
    """
    pa, pb = np.abs(ua) ** 2, np.abs(ub) ** 2
    tv = 0.5 * np.sum(np.abs(pa - pb), axis=0)
    worst = _sim.top_indices(tv, 1)[0]
    if tv[worst] > SEPARATION:
        return _cex_record("basis", [worst], ua[:, worst], ub[:, worst], frame, measured=True)
    # Row y needs phase(U_b[y,x] conj(U_a[y,x])) to be the same for all x. Find the entry whose phase
    # is most off its row's best-fit phase, then the partner input that separates the distributions most.
    cross = ub * ua.conj()
    row = np.sum(cross, axis=1)
    mag = np.abs(row)
    row_phase = np.where(mag > 1e-12, row / np.where(mag > 1e-12, mag, 1.0), 1.0)
    deviation = np.abs(cross - np.abs(cross) * row_phase[:, None])
    x1 = int(_sim.top_indices(np.max(deviation, axis=0), 1)[0])
    best: tuple[float, int, complex] | None = None
    for coefficient in (1.0, 1j):
        sup_a = (ua[:, [x1]] + coefficient * ua) / math.sqrt(2)
        sup_b = (ub[:, [x1]] + coefficient * ub) / math.sqrt(2)
        tvs = 0.5 * np.sum(np.abs(np.abs(sup_a) ** 2 - np.abs(sup_b) ** 2), axis=0)
        tvs[x1] = 0.0
        x2 = int(_sim.top_indices(tvs, 1)[0])
        if best is None or round(float(tvs[x2]), 12) > round(best[0], 12):
            best = (float(tvs[x2]), x2, coefficient)
    assert best is not None
    if best[0] > SEPARATION:
        _, x2, coefficient = best
        out_a = (ua[:, x1] + coefficient * ua[:, x2]) / math.sqrt(2)
        out_b = (ub[:, x1] + coefficient * ub[:, x2]) / math.sqrt(2)
        return _cex_record("superposition", [x1, x2], out_a, out_b, frame, measured=True, imaginary=coefficient != 1.0)
    record = _cex_record("basis", [worst], ua[:, worst], ub[:, worst], frame, measured=True)
    record["separates_outputs"] = False
    return record


def _cex_record(
    kind: str,
    inputs: list[int],
    out_a: np.ndarray,
    out_b: np.ndarray,
    frame: _Frame,
    *,
    measured: bool = False,
    imaginary: bool = False,
) -> dict[str, Any]:
    labels = [frame.bits(x) for x in inputs]
    if kind == "basis":
        text = labels[0]
    else:
        text = f"(|{labels[0]}> + {'i' if imaginary else ''}|{labels[1]}>)/sqrt(2)"
    record = {
        "input_kind": kind,
        "input": text,
        "input_basis_states": labels,
        "output_fidelity": float(min(abs(np.vdot(out_a, out_b)) ** 2, 1.0)),
        "output_a": frame.top(out_a),
        "output_b": frame.top(out_b),
        "bit_order": "qubit 0 is the rightmost bit",
    }
    if measured:
        record["output_distribution_distance"] = _tv(out_a, out_b)
    return record


def _not_equivalent_finding(
    cex: dict[str, Any] | None, process_fidelity: float | None, measured: bool = False, note: str = ""
) -> Finding:
    message = (
        "The circuits give different measurement statistics"
        if measured
        else "The circuits implement different unitaries"
    )
    if process_fidelity is not None:
        message += f" (process fidelity {fmt(process_fidelity)})"
    message += "."
    data: dict[str, Any] = {}
    if cex is not None:
        data["counterexample"] = cex
        top_a = cex["output_a"][0]["basis"] if cex["output_a"] else "?"
        top_b = cex["output_b"][0]["basis"] if cex["output_b"] else "?"
        searched = "searched" in cex
        if cex.get("separates_outputs") is False:
            if searched:
                message += (
                    f" None of the {cex['searched']} simulated inputs separates the outputs by more than "
                    f"{SEPARATION:g} in fidelity: the difference is small, a pure phase, or confined to inputs "
                    "that were not tried."
                )
            elif measured:
                message += (
                    " The difference is small: every input tried gives the same outcome distribution to within "
                    f"{SEPARATION:g} (see metrics.measured_distance_lower_bound)."
                )
            else:
                message += (
                    " The difference is small or a pure phase: every computational-basis input gives the same "
                    "output to within 1e-9 in fidelity, so no basis-state counterexample exists "
                    "(see metrics.operator_distance_lower_bound)."
                )
        elif measured:
            message += (
                f" Counterexample: on input {_input_text(cex)} the outcome distributions differ by "
                f"{fmt(cex['output_distribution_distance'])} in total variation "
                f"(a's most likely outcome |{top_a}>, b's |{top_b}>)."
            )
        elif cex["input_kind"] == "basis":
            message += (
                f" Counterexample: on input |{cex['input']}> the outputs have fidelity "
                f"{fmt(cex['output_fidelity'])} (a's most likely outcome |{top_a}>, b's |{top_b}>)."
            )
        elif cex["input_kind"] == "superposition":
            message += (
                f" Every {'simulated ' if searched else ''}basis input gives the same output up to a phase, "
                "but those phases differ between "
                f"inputs: on input {cex['input']} the outputs have fidelity {fmt(cex['output_fidelity'])}."
            )
        else:
            message += (
                f" Counterexample: on the product-state input described in data.counterexample the outputs "
                f"have fidelity {fmt(cex['output_fidelity'])}."
            )
    if note:
        message += " " + note
    return Finding("QA201", message, data=data or None)


def _input_text(cex: dict[str, Any]) -> str:
    if cex["input_kind"] == "basis":
        return f"|{cex['input']}>"
    if cex["input_kind"] == "superposition":
        return str(cex["input"])
    return "the product state in data.counterexample"


# --------------------------------------------------------------------------- QCEC


def _qcec_options(atol: float, factor: float = 1.0) -> dict[str, Any]:
    """QCEC settings that make its tolerance match ``atol`` (see :func:`qassert.engines.qcec.qcec_options`)."""
    return _qcec_engine.qcec_options(atol, factor)


def _run_qcec(
    a: QuantumCircuit,
    b: QuantumCircuit,
    timeout: float,
    *,
    engine: Any = None,
    atol: float | None = None,
    factor: float = 1.0,
    **options: Any,
) -> tuple[str, str | None]:
    """Ask the equivalence engine about ``a`` and ``b``: ``(criterion | 'timeout' | 'error', message)``.

    ``engine`` is the selected equivalence engine, which derives its own
    settings from ``atol`` and ``factor``. Without one (or without ``atol``)
    QCEC is run directly with ``options``.
    """
    if engine is None or atol is None:
        return _qcec_engine.run_qcec(a, b, timeout, **options)
    outcome = engine.equivalence(a, b, atol=atol, timeout=timeout, tolerance_factor=factor)
    return str(outcome.criterion), outcome.message


def _backing(raw: str, engine: Any) -> str:
    """Guarantee of an equivalence engine's answer: its declared one for a decision, else heuristic."""
    declared = None if engine is None else engine.guarantee(_engines.EQUIVALENCE)
    return (declared or "formal") if raw in _engines.DECISIVE_CRITERIA else "heuristic"


def _fanout_circuit(prepared: Prepared) -> QuantumCircuit | None:
    """``U^dagger . CNOT-fan-out . U`` on 2n qubits, or None when U cannot be inverted gate by gate.

    This equals ``sum_y (U^dagger |y><y| U) (x) X^y``. Two circuits have equal
    fan-out circuits iff their measurement operators ``U^dagger |y><y| U`` agree
    for every outcome y, i.e. iff ``U_b = D U_a`` with D diagonal.
    """
    n = prepared.num_qubits
    core = _sim.build_circuit(prepared)
    try:
        inverse = core.inverse()
    except Exception:  # noqa: BLE001
        return None
    qc = QuantumCircuit(2 * n)
    qc.compose(core, qubits=range(n), inplace=True)
    for q in range(n):
        qc.cx(q, n + q)
    qc.compose(inverse, qubits=range(n), inplace=True)
    return qc


# --------------------------------------------------------------------------- probing by simulation


@dataclass
class _ProbeInput:
    kind: str  # "basis" | "product"
    index: int  # basis index, or number of the product state
    origin: str


@dataclass
class _ProbeReport:
    """What simulating both circuits on the probe inputs established (all of it exact)."""

    count: int = 0
    inputs: list[str] = field(default_factory=list)
    #: Rigorous: the unitary criterion D > atol / the strict criterion / the measured criterion fails.
    proven_unitary: bool = False
    proven_strict: bool = False
    proven_measured: bool = False
    #: Rigorous lower bounds on the three operator distances (0 when nothing was established).
    entry_bound: float = 0.0
    strict_bound: float = 0.0
    measured_bound: float = 0.0
    min_fidelity: float = 1.0
    max_tv: float = 0.0
    global_phase: float | None = None
    counterexample: dict[str, Any] | None = None
    measured_counterexample: dict[str, Any] | None = None


class _Same:
    """Equal only to a wrapper of the very same object. It keeps the object alive: a bare ``id()``
    could be reused by another object once this one is collected."""

    __slots__ = ("obj",)

    def __init__(self, obj: Any) -> None:
        self.obj = obj

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Same) and other.obj is self.obj

    def __hash__(self) -> int:
        return id(self.obj)


def _op_key(op: Op) -> tuple[Any, ...]:
    operation = op.operation
    params: list[Any] = []
    for p in getattr(operation, "params", []) or []:
        if isinstance(p, np.ndarray):
            # (only float and complex arrays can be rounded: a LinearFunction holds a boolean matrix)
            rounded = np.round(p, 12) if p.dtype.kind in "fc" else p
            params.append((p.dtype.str, p.shape, rounded.tobytes()))
            continue
        try:
            params.append(round(float(p), 12))
        except (TypeError, ValueError):
            params.append(_Same(p))
    return (
        operation.name,
        op.qubits,
        tuple(params),
        getattr(operation, "ctrl_state", None),
        getattr(operation, "num_ctrl_qubits", None),
    )


def _differing_region(pa: Prepared, pb: Prepared) -> tuple[int, set[int]]:
    """Length of the common gate prefix and the qubits of the gates between it and the common suffix."""
    ka, kb = [_op_key(op) for op in pa.ops], [_op_key(op) for op in pb.ops]
    prefix = 0
    while prefix < min(len(ka), len(kb)) and ka[prefix] == kb[prefix]:
        prefix += 1
    suffix = 0
    while suffix < min(len(ka), len(kb)) - prefix and ka[-1 - suffix] == kb[-1 - suffix]:
        suffix += 1
    qubits: set[int] = set()
    for prepared in (pa, pb):
        for op in prepared.ops[prefix : len(prepared.ops) - suffix]:
            qubits.update(op.qubits)
    return prefix, qubits


def _basis_state(index: int, n: int) -> np.ndarray:
    state = np.zeros(2**n, dtype=complex)
    state[index] = 1.0
    return state


def _pull_back(prepared: Prepared, prefix: int, index: int, n: int) -> int | None:
    """Basis input that the first ``prefix`` gates map to basis state ``index``, if it is one."""
    state = _basis_state(index, n)
    for op in reversed(prepared.ops[:prefix]):
        try:
            inverse = op.operation.inverse()
        except Exception:  # noqa: BLE001
            return None
        result = _sim.apply_operation(state, inverse, op.qubits, n)
        if result is None:
            return None
        state = result
    probs = np.abs(state) ** 2
    best = int(np.argmax(probs))
    return best if probs[best] > 1.0 - 1e-12 else None


def _product_angles(number: int, n: int) -> np.ndarray:
    """Bloch angles (theta, phi) per qubit of deterministic product state ``number`` (Haar-random qubits)."""
    rng = np.random.default_rng([PROBE_SEED, number, n])
    theta = np.arccos(rng.uniform(-1.0, 1.0, size=n))
    phi = rng.uniform(0.0, 2.0 * np.pi, size=n)
    return np.stack([theta, phi], axis=1)


def _product_state(angles: np.ndarray) -> np.ndarray:
    """``(x)_q (cos(theta_q/2)|0> + e^{i phi_q} sin(theta_q/2)|1>)``, qubit 0 least significant."""
    state = np.ones(1, dtype=complex)
    for theta, phi in angles:
        qubit = np.array([np.cos(theta / 2.0), np.exp(1j * phi) * np.sin(theta / 2.0)], dtype=complex)
        state = np.kron(qubit, state)
    return state


def _probe_inputs(pa: Prepared, pb: Prepared, n: int) -> list[_ProbeInput]:
    """Deterministic probe inputs, most informative first; truncated to the work budget.

    Order: |0...0>, a random product state, |1...1>, inputs that switch on every
    qubit of the gates in which the circuits differ (also pulled back through
    the common gate prefix when that gives a basis state, and with one of those
    qubits off), every single-qubit flip of |0...0>, seeded random basis
    states, more random product states.
    """
    dim = 2**n
    out = [_ProbeInput("basis", 0, "all zeros"), _ProbeInput("product", 0, "random product state")]
    seen = {0}

    def add(index: int, origin: str) -> None:
        if index not in seen:
            seen.add(index)
            out.append(_ProbeInput("basis", index, origin))

    add(dim - 1, "all ones")
    cache: dict[Any, float] = {}
    cost = (sum(_op_cost(op.operation, cache) for op in pa.ops + pb.ops) + 1.0) * dim
    budget = int(PROBE_BUDGET // cost)
    minimum = 2 if n <= 22 else 1
    if budget > len(out):
        prefix, region = _differing_region(pa, pb)
        ordered = sorted(region)
        if ordered:
            on = sum(1 << q for q in ordered)
            add(on, "all qubits of the differing gates set to 1")
            variants = [on] + [on ^ (1 << q) for q in ordered[:8]]
            if prefix:
                for value in variants[:4]:
                    pulled = _pull_back(pa, prefix, value, n)
                    if pulled is not None:
                        add(pulled, "input mapped onto the differing gates by the common gate prefix")
            for value in variants[1:]:
                add(value, "qubits of the differing gates set to 1, one off")
        for q in range(n):
            add(1 << q, "single qubit set to 1")
        rng = np.random.default_rng([PROBE_SEED, n])
        for value in rng.integers(0, dim, size=PROBE_RANDOM_BASIS):
            add(int(value), "random basis state")
        out += [_ProbeInput("product", i, "random product state") for i in range(1, PROBE_RANDOM_PRODUCT)]
    count = max(minimum, min(len(out), budget))
    if count == 1:
        return [out[1]]  # a product state exposes generic differences best
    return out[:count]


def _op_cost(operation: Any, cache: dict[Any, float]) -> float:
    """Rough cost of applying one operation to a statevector, in units of a one-qubit gate."""
    k = operation.num_qubits
    if k <= 2:
        return 1.0
    try:
        key: Any = (operation.name, k, tuple(float(p) for p in getattr(operation, "params", []) or []))
    except (TypeError, ValueError):
        key = None
    if key is not None and key in cache:
        return cache[key]
    if k <= _sim._SMALL_GATE_QUBITS or (k <= _sim.MAX_DENSE_GATE_QUBITS and hasattr(operation, "to_matrix")):
        cost = float(2 ** (k - 1))  # dense matrix on k qubits
    else:
        definition = getattr(operation, "definition", None)
        if definition is None:
            cost = float(2 ** (min(k, _sim.MAX_DENSE_GATE_QUBITS) - 1))
        else:
            cost = sum(_op_cost(sub.operation, cache) for sub in definition.data)
    if key is not None:
        cache[key] = cost
    return cost


def _run_probes(pa: Prepared, pb: Prepared, frame: _Frame, atol: float) -> _ProbeReport | None:
    """Simulate both circuits on the probe inputs. None when a gate cannot be simulated.

    For every input r with outputs ``a = U_a r`` and ``b = U_b r`` (exact):

    * ``min_theta max_r ||b_r - e^{i theta} a_r||`` is a lower bound on the
      unitary distance ``min_theta ||U_b - e^{i theta} U_a||_op``;
    * ``max_r ||b_r - a_r||`` bounds the strict distance from below;
    * ``max_r || |b_r| - |a_r| ||`` (entrywise magnitudes) bounds
      ``||U_b - D U_a||_op`` from below for every diagonal unitary D.
    """
    n = frame.n
    dim = 2**n
    inputs = _probe_inputs(pa, pb, n)
    report = _ProbeReport(count=len(inputs))
    chunk = max(1, min(len(inputs), (2**22) // dim))
    rho: complex | None = None  # reference phase, fixed by the first probe
    nd: list[float] = []
    na: list[float] = []
    cs: list[complex] = []
    basis_phases: list[tuple[int, complex]] = []
    best_fid: tuple[Any, ...] | None = None  # best basis input (a product state only if no basis input ran)
    best_tv: tuple[Any, ...] | None = None
    best_product: tuple[tuple[float, int], dict[str, Any]] | None = None
    best_product_tv: tuple[tuple[float, int], dict[str, Any]] | None = None
    min_fidelity, max_tv = 1.0, 0.0
    best_fid_record: dict[str, Any] | None = None
    best_tv_record: dict[str, Any] | None = None
    angles = {p.index: _product_angles(p.index, n) for p in inputs if p.kind == "product"}

    def record(p: _ProbeInput, a: np.ndarray, b: np.ndarray, measured: bool) -> dict[str, Any]:
        if p.kind == "basis":
            rec = _cex_record("basis", [p.index], a, b, frame, measured=measured)
        else:
            rec = {
                "input_kind": "product",
                "input": "product state: on each qubit q apply ry(theta_q) then rz(phi_q) to |0>",
                "input_angles": [
                    {"qubit": frame.labels[q], "theta": float(t), "phi": float(f)}
                    for q, (t, f) in enumerate(angles[p.index])
                ],
                "output_fidelity": float(min(abs(np.vdot(a, b)) ** 2, 1.0)),
                "output_a": frame.top(a),
                "output_b": frame.top(b),
                "bit_order": "qubit 0 is the rightmost bit",
            }
            if measured:
                rec["output_distribution_distance"] = _tv(a, b)
        rec["found_by"] = p.origin
        rec["searched"] = len(inputs)
        return rec

    def vector(p: _ProbeInput) -> np.ndarray:
        return _basis_state(p.index, n) if p.kind == "basis" else _product_state(angles[p.index])

    for start in range(0, len(inputs), chunk):
        group = inputs[start : start + chunk]
        if chunk == 1:
            initial = vector(group[0])
        else:
            initial = np.stack([vector(p) for p in group], axis=1)
        outs_a, outs_b = _sim.simulate(pa, initial), _sim.simulate(pb, initial)
        if isinstance(outs_a, Unsupported) or isinstance(outs_b, Unsupported):
            return None
        if chunk == 1:
            outs_a, outs_b = outs_a[:, None], outs_b[:, None]
        for offset, p in enumerate(group):
            number = start + offset
            a, b = outs_a[:, offset], outs_b[:, offset]
            overlap = complex(np.vdot(a, b))
            fid = round(min(abs(overlap) ** 2, 1.0), 12)
            tv = round(_tv(a, b), 12)
            if rho is None:
                rho = overlap / abs(overlap) if abs(overlap) > 1e-12 else 1.0 + 0.0j
                report.global_phase = float(np.angle(rho)) if abs(overlap) > 1e-12 else None
            delta = b - rho * a
            nd.append(float(np.vdot(delta, delta).real))
            na.append(float(np.vdot(a, a).real))
            cs.append(complex(np.vdot(delta, a)) * rho)
            report.strict_bound = max(report.strict_bound, float(np.linalg.norm(b - a)))
            report.measured_bound = max(report.measured_bound, float(np.linalg.norm(np.abs(b) - np.abs(a))))
            if p.kind == "basis" and abs(overlap) > 1e-12:
                basis_phases.append((number, overlap / abs(overlap)))
            # A basis input that separates the outputs is preferred to a product state (easier to
            # reproduce); among inputs of one kind the lowest fidelity wins, ties to the smaller index.
            rank = (0 if p.kind == "basis" else 1, 0 if 1.0 - fid > SEPARATION else 1, fid, p.index)
            if best_fid is None or rank < best_fid:
                best_fid = rank
                best_fid_record = record(p, a, b, False)
            rank = (0 if p.kind == "basis" else 1, 0 if tv > SEPARATION else 1, -tv, p.index)
            if best_tv is None or rank < best_tv:
                best_tv = rank
                best_tv_record = record(p, a, b, True)
            min_fidelity, max_tv = min(min_fidelity, fid), max(max_tv, tv)
            if p.kind == "product":
                if best_product is None or (fid, p.index) < best_product[0]:
                    best_product = ((fid, p.index), record(p, a, b, False))
                if best_product_tv is None or (-tv, p.index) < best_product_tv[0]:
                    best_product_tv = ((-tv, p.index), record(p, a, b, True))

    assert best_fid_record is not None and best_tv_record is not None
    report.min_fidelity = min_fidelity
    report.max_tv = max_tv
    report.inputs = [p.origin for p in inputs]
    report.entry_bound = _joint_phase_bound(np.array(nd), np.array(na), np.array(cs), atol)
    report.proven_unitary = report.entry_bound > atol
    report.proven_strict = report.strict_bound > atol
    report.proven_measured = report.measured_bound > atol

    # Unitary counterexample, in order of preference: a basis input, a superposition of two basis
    # inputs whose outputs pick up different phases, a product state; else the best basis input, unseparated.
    report.counterexample = best_fid_record
    if 1.0 - best_fid_record["output_fidelity"] > SEPARATION:
        report.counterexample["separates_outputs"] = True
    else:
        report.counterexample["separates_outputs"] = False
        pair_record = None
        if len(basis_phases) >= 2:
            first_number, first_phase = basis_phases[0]
            gaps = [abs(phase - first_phase) for _, phase in basis_phases]
            other = int(np.argmax(np.round(gaps, 12)))
            if gaps[other] > SEPARATION:
                x1, x2 = inputs[first_number].index, inputs[basis_phases[other][0]].index
                pair = np.stack([_basis_state(x1, n), _basis_state(x2, n)], axis=1)
                outs_a, outs_b = _sim.simulate(pa, pair), _sim.simulate(pb, pair)
                if isinstance(outs_a, np.ndarray) and isinstance(outs_b, np.ndarray):
                    sup_a = (outs_a[:, 0] + outs_a[:, 1]) / math.sqrt(2)
                    sup_b = (outs_b[:, 0] + outs_b[:, 1]) / math.sqrt(2)
                    rec = _cex_record("superposition", [x1, x2], sup_a, sup_b, frame)
                    rec["separates_outputs"] = bool(1.0 - rec["output_fidelity"] > SEPARATION)
                    rec["phase_difference_radians"] = float(np.angle(basis_phases[other][1] * np.conj(first_phase)))
                    rec["found_by"] = "two basis inputs whose outputs pick up different phases"
                    rec["searched"] = len(inputs)
                    pair_record = rec
        if pair_record is not None and pair_record["separates_outputs"]:
            report.counterexample = pair_record
        elif best_product is not None and 1.0 - best_product[0][0] > SEPARATION:
            report.counterexample = best_product[1]
            report.counterexample["separates_outputs"] = True
        elif pair_record is not None:
            report.counterexample = pair_record
    report.measured_counterexample = best_tv_record
    report.measured_counterexample["separates_outputs"] = bool(
        best_tv_record["output_distribution_distance"] > SEPARATION
    )
    if not report.measured_counterexample["separates_outputs"] and best_product_tv is not None:
        if -best_product_tv[0][0] > SEPARATION:
            report.measured_counterexample = best_product_tv[1]
            report.measured_counterexample["separates_outputs"] = True
    return report


# --------------------------------------------------------------------------- entry point


def equiv(
    a: QuantumCircuit,
    b: QuantumCircuit,
    *,
    up_to_global_phase: bool = True,
    method: str = "auto",
    timeout: float = 30.0,
    atol: float = 1e-8,
    compare: str = "auto",
    input_qubits: Sequence[int] | None = None,
    output_qubits: Sequence[int] | None = None,
    output_clbits: Sequence[int] | None = None,
    engine: str = "auto",
    certificate: Any = False,
    bindings: Any = None,
) -> CheckResult:
    """Check whether circuits ``a`` and ``b`` are equivalent.

    Parameterised circuits (:mod:`qassert.core._params`): with ``bindings`` (a
    ``{parameter or name: number}`` dict, or a list of them) the circuits are
    compared at those parameter values. Without ``bindings``, circuits with
    unbound parameters are compared for **all** parameter values: "pass" only
    with a proof (confidence "proven"), "fail" with a concrete binding (QA209),
    "inconclusive" (QA210) otherwise.

    Dynamic circuits (mid-circuit measurement, reset, classical control), and any
    comparison that passes ``input_qubits``, ``output_qubits`` or
    ``output_clbits``, are compared as quantum instruments: same outcome
    probabilities and post-measurement states for every input, see
    :mod:`qassert.core._dynequiv`. ``input_qubits`` are the qubits whose input is
    arbitrary (the rest start in |0>), ``output_qubits`` the qubits whose output
    is compared (the rest are traced out), ``output_clbits`` the classical bits
    whose value is compared (the rest are ignored). The rest of this docstring
    is about unitary circuits.

    ``compare`` selects what is compared: ``"unitary"`` (the unitaries, up to a
    global phase), ``"measured"`` (equal outcome distributions on every input:
    ``U_b = D U_a`` with D diagonal) or ``"auto"`` (measured when both circuits
    end in final measurements of every non-ancilla qubit, else unitary).
    ``method`` is ``"auto"``, ``"operator"`` or ``"qcec"``. ``timeout`` (seconds)
    bounds each QCEC run: it is the budget of the equivalence checker and of
    nothing else. A proof engine does not look at it (``auto`` only uses one
    when its proof is cheap; one that is asked for by name runs until it is
    done), nor does the dense comparison. For a wall-clock limit on the whole
    check use ``qassert.run_check(..., timeout=)``, as the command line, the
    MCP server and the pytest helpers do. ``atol`` bounds the operator-norm distance between
    the circuits (the largest distance between their output states over all
    inputs), with the same meaning for every method and width (see the module
    docstring). For instrument comparisons it bounds the diamond distance.

    ``engine`` chooses what does the work: ``"auto"`` (default: as ``method``
    says; with ``method="auto"`` and more than 10 qubits a proof engine first
    when its proof is cheap, then QCEC), an engine name (``"statevector"`` is
    the dense-operator method, ``"qcec"`` the QCEC method, ``"branch"`` the
    instrument comparison, ``"tableau"`` / ``"phasepoly"`` / ``"interval"`` /
    ``"symbolic"`` a proof or "inconclusive"; verdict
    "error" with QA906 when the engine cannot handle the input) or
    ``"cross-check"`` (two independent engines must agree). ``details.engine``
    records what ran. See :mod:`qassert.engines`.

    ``certificate`` asks for a proof certificate of the verdict
    (:mod:`qassert.certificate`, format in ``docs/certificates.md``): ``True``
    returns it as ``result.certificate``, a path also writes it to that file.
    A result of confidence ``proven`` (``engine="exact"``) has a version 1.0
    certificate; a result that a proof engine decided (``tableau``,
    ``phasepoly``, ``interval``, ``symbolic``: :mod:`qassert.engines.proof`)
    has a version 1.1 certificate made of the evidence it decided with; for
    another pass or fail a version 1.1 certificate is built where a proof of
    the verdict exists (:mod:`qassert.core._cert11`);
    ``details.certificate`` says whether it was emitted and, if not, why.
    """
    from qassert import certificate as _certificate
    from qassert.convert import convert_args

    (a, b), rejected = convert_args(TOOL, a, b)  # Cirq / PennyLane inputs, before parameters
    if rejected is not None:
        return _session.no_engine(rejected, "a Cirq / PennyLane input could not be converted to a Qiskit circuit")

    if bindings is not None or any(getattr(c, "parameters", None) for c in (a, b)):
        from qassert.core import _params

        if bindings is not None or _params.has_parameters(a, b):
            if certificate not in (False, None):
                return _session.no_engine(
                    input_error(TOOL, "certificate cannot be combined with bindings or with unbound parameters",
                                hint="Bind the parameters with circuit.assign_parameters({...}) and ask for the "
                                     "certificate of that circuit."),
                    "the certificate argument was rejected",
                )

            # engine="symbolic" with unbound parameters asks for the proof for all parameter values: the
            # checks at single bindings (samples, counterexamples) are then the ordinary ones
            all_values = bindings is None and engine == "symbolic" and _symbolic_engine_available()
            member_engine = "auto" if all_values else engine

            def plain(x: Any, y: Any) -> CheckResult:
                return equiv(
                    x, y, up_to_global_phase=up_to_global_phase, method=method, timeout=timeout, atol=atol,
                    compare=compare, input_qubits=input_qubits, output_qubits=output_qubits,
                    output_clbits=output_clbits, engine=member_engine,
                )

            if bindings is not None:
                return _params.with_bindings(TOOL, plain, [a, b], bindings, ["circuit a", "circuit b"])
            return _params.symbolic_equiv(
                a, b, plain, up_to_global_phase=bool(up_to_global_phase),
                instrument=any(x is not None for x in (input_qubits, output_qubits, output_clbits)),
                forced=all_values,
            )
    try:
        request = _certificate.parse_request(certificate)
    except ValueError as exc:
        return _session.no_engine(input_error(TOOL, str(exc)), "the certificate argument was rejected")
    collector = None if request is None else _certificate.Collector(request)
    result = _session.run(
        TOOL,
        engine,
        lambda session: _equiv(
            a,
            b,
            up_to_global_phase=up_to_global_phase,
            method=method,
            timeout=timeout,
            atol=atol,
            compare=compare,
            input_qubits=input_qubits,
            output_qubits=output_qubits,
            output_clbits=output_clbits,
            session=session,
            certificate=collector,
        ),
    )
    if collector is None:
        return result
    if _certificate.retry_without_exact(request, engine, result):
        return equiv(
            a, b, up_to_global_phase=up_to_global_phase, method=method, timeout=timeout, atol=atol, compare=compare,
            input_qubits=input_qubits, output_qubits=output_qubits, output_clbits=output_clbits,
            certificate=_certificate.without_fallback(request),
        )

    def fallback(verdict: str, rewrite: bool = True) -> Any:
        from qassert.core import _cert11

        plain = all(x is None for x in (input_qubits, output_qubits, output_clbits))
        compared = result.details.get("compare")
        layouts = result.details.get("layout_applied")
        undone = any(layouts.values()) if isinstance(layouts, dict) else bool(layouts)
        if not plain or compared not in ("unitary", "measured") or undone:
            raise _cert11.Declined("the comparison is not one of two circuits as given (qubit maps, a layout or "
                                   "an instrument comparison)")
        return _cert11.equivalence(
            a, b, atol=float(atol), up_to_global_phase=bool(up_to_global_phase), measured=compared == "measured",
            verdict=verdict, result=result, sources=request.sources,
            methods=_cert11.METHODS if rewrite else _cert11.METHODS_1_1,
        )

    return _certificate.finish(result, collector, fallback)


def _symbolic_engine_available() -> bool:
    from qassert.engines import registry

    return "symbolic" in registry.names()


def _equiv(
    a: QuantumCircuit,
    b: QuantumCircuit,
    *,
    up_to_global_phase: bool,
    method: str,
    timeout: float,
    atol: float,
    compare: str,
    input_qubits: Sequence[int] | None,
    output_qubits: Sequence[int] | None,
    output_clbits: Sequence[int] | None,
    session: _session.Session,
    certificate: Any = None,
) -> CheckResult:
    """The check behind :func:`equiv`; ``session`` selects the engine."""
    if method not in METHODS:
        return input_error(TOOL, f"unknown method {method!r}", hint="Use one of: " + ", ".join(METHODS) + ".")
    if compare not in COMPARE_MODES:
        return input_error(
            TOOL, f"unknown compare mode {compare!r}", hint="Use one of: " + ", ".join(COMPARE_MODES) + "."
        )
    for name, value in (("timeout", timeout), ("atol", atol)):
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value <= 0:
            return input_error(TOOL, f"{name} must be a positive finite number, got {value!r}")
    timeout, atol = float(timeout), float(atol)

    def instrument() -> CheckResult:
        from qassert.core import _dynequiv

        return _dynequiv.check(
            a,
            b,
            atol=atol,
            up_to_global_phase=up_to_global_phase,
            method=method,
            compare=compare,
            input_qubits=input_qubits,
            output_qubits=output_qubits,
            output_clbits=output_clbits,
            session=session,
        )

    explicit_instrument = any(x is not None for x in (input_qubits, output_qubits, output_clbits))
    prepared: list[Prepared] = []
    dynamic = False
    logical: list[int] = []
    for label, circuit in (("a", a), ("b", b)):
        try:
            prep = _sim.prepare(circuit, allow_state_prep=False, what=f"circuit {label}")
            if prep.num_qubits == 0:
                return input_error(TOOL, f"circuit {label} has no qubits")
            if prep.unsupported is None:
                prep = _sim.to_virtual_order(circuit, prep)
        except CircuitInputError as exc:
            return input_error(TOOL, exc.message, exc.hint)
        if prep.unsupported is not None or _sim.hides_nonunitary(prep):
            dynamic = True  # (a composite instruction that measures or resets inside counts too)
        prepared.append(prep)
        logical.append(prep.logical_qubits if prep.logical_qubits is not None else prep.num_qubits)
    if dynamic or explicit_instrument:
        return instrument()
    pa, pb = prepared
    na, nb = pa.num_qubits, pb.num_qubits
    full = max(na, nb)
    pa.num_qubits = pb.num_qubits = full

    metrics: dict[str, Any] = {"num_qubits_a": na, "num_qubits_b": nb}
    details: dict[str, Any] = {
        "bit_order": BIT_ORDER_NOTE,
        "num_qubits_compared": full,
        "up_to_global_phase": bool(up_to_global_phase),
        "layout_applied": {"a": getattr(a, "layout", None) is not None, "b": getattr(b, "layout", None) is not None},
    }
    if na != nb:
        details["padding"] = (
            f"circuit {'a' if na < nb else 'b'} was padded with {abs(na - nb)} idle qubit(s); "
            "the extra qubits must be left unchanged by the other circuit"
        )

    # ---- measurements
    info: list[Finding] = []
    map_a, map_b = pa.measurement_map(), pb.measurement_map()
    mapping_finding: Finding | None = None
    fully_measured = False
    stripped = pa.stripped_measurements + pb.stripped_measurements
    if stripped:
        details["measurements_stripped"] = {"a": pa.stripped_measurements, "b": pb.stripped_measurements}
        details["measurement_map"] = {
            "a": {c: map_a[c] for c in sorted(map_a)},
            "b": {c: map_b[c] for c in sorted(map_b)},
            "convention": "{classical bit: logical qubit whose final measurement it holds}",
        }
        if map_a and map_b:
            # does each circuit measure every non-ancilla qubit?
            needed = set(range(min(logical)))
            fully_measured = needed <= set(map_a.values()) and needed <= set(map_b.values())
            if map_a == map_b:
                text = (
                    f"{stripped} final measurement(s) were removed; both circuits measure the same qubits "
                    "into the same classical bits."
                )
            else:
                mapping_finding = _mapping_finding(pa, pb, map_a, map_b, full, atol)
                text = f"{stripped} final measurement(s) were removed; the measurement mappings differ (QA205)."
        else:
            only = "a" if map_a else "b"
            text = (
                f"{stripped} final measurement(s) were removed. Only circuit {only} has final measurements, "
                "so they were ignored and no measurement mapping was compared."
            )
        info.append(Finding("QA103", text, severity="info"))

    measured = compare == "measured" or (compare == "auto" and fully_measured)
    details["compare"] = "measured" if measured else "unitary"
    details["atol"] = float(atol)

    # ---- leave out qubits that are idle in both circuits
    active = sorted(_sim.touched_qubits(pa) | _sim.touched_qubits(pb)) or [0]
    if len(active) < full:
        pa, pb = _sim.restrict_qubits(pa, active), _sim.restrict_qubits(pb, active)
        details["idle_qubits_skipped"] = full - len(active)
    frame = _Frame(tuple(active), full)
    n = frame.n

    # ---- engine: dense operators (`auto` up to AUTO_OPERATOR_QUBITS qubits), else an equivalence checker
    # (exact-arithmetic unitaries come first for the engines that provide them; `auto` only considers
    # those that ask for it, see Capability.auto_min_qubits)
    strategies = []
    if method in ("auto", "operator"):
        strategies.append(Strategy(_engines.EXACT_UNITARY, (pa, pb), auto_max_qubits=AUTO_EXACT_QUBITS))
        limit = AUTO_OPERATOR_QUBITS if method == "auto" else None
        strategies.append(Strategy(_engines.UNITARY, (pa, pb), auto_max_qubits=limit))
    if method == "auto":
        # a proof of the claim about the circuits as given (the qucert 1.1 proof methods): `auto` takes it
        # before an equivalence checker when it is cheap, and goes on when the proof engine does not decide
        claim = _engines.EquivalenceClaim(a, b, bool(up_to_global_phase), bool(measured),
                                          within_auto_cost=session.mode != "forced")
        strategies.append(Strategy(_engines.EQUIVALENCE_PROOF, (claim,)))
    if method in ("auto", "qcec"):
        strategies.append(Strategy(_engines.EQUIVALENCE, (pa, pb)))
    choice = session.select(strategies)
    memo: dict[str, Any] = {}
    proved: CheckResult | None = None
    while choice is not None and choice.operation == _engines.EQUIVALENCE_PROOF:
        attempt = _proof_check(
            claim, pa, pb, frame, atol, up_to_global_phase, measured, metrics, details, info, choice, session,
            certificate,
        )
        if isinstance(attempt, CheckResult):
            proved = attempt
            break
        following = session.retry(strategies, attempt)
        if following is None and session.forced:
            details["method"] = choice.name
            proved = _session.undecided_result(TOOL, choice.name, attempt, metrics, details, info)
            break
        choice = following
    use_operator = (
        method == "operator" if choice is None else choice.operation in (_engines.UNITARY, _engines.EXACT_UNITARY)
    )
    if proved is not None:
        result = proved
    elif choice is None:
        if use_operator:
            message = f"{n} qubits is too large for method='operator' (limit {MAX_OPERATOR_QUBITS})."
            hint = "Use method='auto' or method='qcec'."
        else:
            message = f"No engine can compare these {n}-qubit circuits."
            hint = "See details.engine.selection for the reason each engine gave."
            fake = _sim.impersonated_gate(pa) or _sim.impersonated_gate(pb)
            if fake is not None:
                message += (
                    f" A user-defined gate is named '{fake}' like a standard gate; equivalence checkers that "
                    "identify gates by name would check the standard gate instead, so they are not used."
                )
                hint = (
                    f"Give the gate a name of its own, or compare with method='operator' (up to "
                    f"{MAX_OPERATOR_QUBITS} qubits)."
                )
        result = CheckResult(
            TOOL,
            "inconclusive",
            message,
            confidence="none",
            metrics=metrics,
            findings=[Finding("QA902", message, severity="warning", hint=hint)] + info,
            details=details,
        )
    elif use_operator:
        details["method"] = "operator"
        try:
            if choice.operation == _engines.EXACT_UNITARY:
                result = _exact_operator_check(
                    pa, pb, frame, atol, up_to_global_phase, measured, metrics, details, info, choice, session,
                    certificate,
                )
            else:
                result = _operator_check(
                    pa, pb, frame, atol, up_to_global_phase, measured, metrics, details, info, engine=choice.engine
                )
        except _NotUnitary:
            return instrument()  # a composite instruction that resets or measures inside
    else:
        details["method"] = "qcec" if choice.name == "qcec" else choice.name
        details["timeout_seconds"] = float(timeout)
        result = _qcec_check(
            pa, pb, frame, atol, up_to_global_phase, measured, timeout, metrics, details, info,
            engine=choice.engine, session=session, memo=memo,
        )

    if result.verdict == "inconclusive" and method == "auto" and not session.forced and proved is None:
        # nothing decided: a proof that is a search (`zx`, a derivation in the ZX calculus), which `auto`
        # keeps for this point (Capability.auto_last_resort). Only a decision is taken from it.
        saved = session.snapshot()
        kept = dict(details)
        rescued: CheckResult | str | None = None
        last = session.select(strategies, only=_engines.EQUIVALENCE_PROOF, last_resort=True)
        if last is not None and last.operation == _engines.EQUIVALENCE_PROOF:
            rescued = _proof_check(
                claim, pa, pb, frame, atol, up_to_global_phase, measured, metrics, details, info, last, session,
                certificate, memo,
            )
        if isinstance(rescued, CheckResult):
            result = rescued
        else:
            session.restore(saved)
            details.clear()
            details.update(kept)
            if isinstance(rescued, str) and last is not None:
                session.undecided.append({"name": last.name, "operation": last.operation,
                                          "reason": rescued[:500]})

    if mapping_finding is None or result.verdict == "error":
        return result
    # Different measurement mappings: never a pass, whatever the unitaries are.
    if result.verdict == "pass":
        summary = "The gates are equivalent, but the circuits measure qubits into different classical bits."
        findings = [mapping_finding] + result.findings
    elif mapping_finding.data.get("equivalent_after_renaming_qubits"):
        summary = (
            "The circuits use different qubits for the same roles: renaming b's qubits makes them the same "
            "measured program, but as given the gates and the measurement mapping both differ."
        )
        findings = [mapping_finding] + result.findings
    elif result.verdict == "fail":
        summary = result.summary.rstrip(".") + "; the measurement mappings differ too."
        findings = result.findings[:1] + [mapping_finding] + result.findings[1:]
    else:
        summary = "The circuits measure qubits into different classical bits (the unitaries could not be compared)."
        findings = [mapping_finding] + result.findings
    # the measurement maps differ whatever any engine says: this fail rests on comparing them
    session.back("exact", by="measurement-map comparison")
    return CheckResult(
        TOOL, "fail", summary, confidence="exact", metrics=result.metrics, findings=findings, details=result.details
    )


def _mapping_finding(
    pa: Prepared, pb: Prepared, map_a: dict[int, int], map_b: dict[int, int], full: int, atol: float
) -> Finding:
    """QA205: describe how the two measurement maps differ (and whether a relabelling explains it)."""
    rows = []
    for clbit in sorted(set(map_a) | set(map_b)):
        qa, qb = map_a.get(clbit), map_b.get(clbit)
        if qa != qb:
            rows.append({"clbit": clbit, "qubit_a": qa, "qubit_b": qb})

    def side(q: int | None) -> str:
        return "nothing" if q is None else f"qubit {q}"

    shown = "; ".join(
        f"classical bit {r['clbit']} holds {side(r['qubit_a'])} in a but {side(r['qubit_b'])} in b" for r in rows[:4]
    )
    if len(rows) > 4:
        shown += f"; and {len(rows) - 4} more"
    message = f"The circuits measure qubits into different classical bits: {shown}."
    hint = (
        "Qubit numbers are those of the original (logical) circuits, after undoing any transpiler layout. "
        "Make the measure(qubit, clbit) pairs agree, or drop the measurements to compare the unitaries only."
    )
    data: dict[str, Any] = {"differences": rows}
    # Would renaming b's qubits make the two programs identical? (same clbits, each measured once)
    relabelled: bool | None = None
    if (
        set(map_a) == set(map_b)
        and len(set(map_a.values())) == len(map_a)
        and len(set(map_b.values())) == len(map_b)
        and set(map_a.values()) == set(map_b.values())
    ):
        rename = {map_b[c]: map_a[c] for c in map_a}  # qubit of b -> qubit of a
        pb2 = Prepared(
            num_qubits=full,
            ops=[Op(op.index, op.operation, tuple(rename.get(q, q) for q in op.qubits)) for op in pb.ops],
            global_phase=pb.global_phase,
        )
        active = sorted(_sim.touched_qubits(pa) | _sim.touched_qubits(pb2)) or [0]
        if len(active) <= AUTO_OPERATOR_QUBITS:
            ua = _sim.unitary(_sim.restrict_qubits(pa, active))
            ub = _sim.unitary(_sim.restrict_qubits(pb2, active))
            if isinstance(ua, np.ndarray) and isinstance(ub, np.ndarray):
                relabelled = _distance(ua, ub, atol, "measured").within
                data["equivalent_after_renaming_qubits"] = relabelled
                data["renaming_b_to_a"] = {q: rename[q] for q in sorted(rename) if rename[q] != q}
    if relabelled:
        moves = ", ".join(f"{q}->{r}" for q, r in data["renaming_b_to_a"].items())
        hint = (
            f"Renaming b's qubits ({moves}) makes the two circuits identical as measured programs (verified): "
            "from |0...0> they produce the same classical results, and only the qubit names differ. "
            "If the qubit names matter (the circuits are compared as unitaries or run on other inputs), "
            "make the gate and measure qubit indices agree."
        )
    return Finding("QA205", message, hint=hint, data=data)


class _NotUnitary(Exception):
    """An operation turned out not to be unitary while building a circuit's matrix."""

    def __init__(self, label: str, problem: Unsupported) -> None:
        super().__init__(problem.reason)
        self.label = label
        self.problem = problem


def _phase_only_finding(theta: float, up_to_global_phase: bool) -> Finding:
    if up_to_global_phase:
        return Finding(
            "QA204",
            f"The circuits are equivalent up to a global phase of {fmt(theta)} rad (b = e^(i*theta) * a).",
            severity="info",
            data={"global_phase_radians": theta},
        )
    return Finding(
        "QA204",
        f"The circuits differ only by a global phase of {fmt(theta)} rad (b = e^(i*theta) * a).",
        hint="A global phase is not observable. Pass up_to_global_phase=True to ignore it, "
        "or adjust circuit.global_phase.",
        data={"global_phase_radians": theta},
    )


def _measured_only_finding(as_diagnosis: bool) -> Finding:
    """QA206: U_b = D U_a with D diagonal but not a global phase."""
    if as_diagnosis:
        return Finding(
            "QA206",
            "The circuits differ only by a diagonal phase operator at the output (b = D * a): measured in the "
            "computational basis they give identical outcome distributions on every input.",
            hint="If both circuits are measured right after these gates the difference is unobservable (transpilers "
            "remove diagonal gates in front of measurements): pass compare='measured', or add the final "
            "measurements to both circuits. If the phases matter, look for a missing or extra diagonal gate "
            "(Z, S, T, RZ, P, CZ, ...) at the end.",
        )
    return Finding(
        "QA206",
        "The unitaries differ by a diagonal phase operator in front of the measurements (b = D * a); "
        "the measured circuits are equivalent.",
        severity="info",
        hint="Typical cause: a transpiler removed diagonal gates before the final measurements. "
        "Use compare='unitary' if the phases before measurement matter.",
    )


def _diagnose(
    ua: np.ndarray,
    ub: np.ndarray,
    frame: _Frame,
    atol: float,
    up_to_global_phase: bool,
    process_fidelity: float,
    measured: bool,
) -> list[Finding]:
    """QA201 with counterexample, then QA202 and QA203 when they hold."""
    if measured:
        cex = _measured_counterexample(ua, ub, frame)
    else:
        cex = _counterexample(ua, ub, frame, not up_to_global_phase)
    findings = [_not_equivalent_finding(cex, process_fidelity, measured)]
    perm = _permutation_finding(ua, ub, frame, atol, up_to_global_phase, measured)
    if perm is not None:
        findings.append(perm)
    if frame.n <= MAX_SINGLE_GATE_QUBITS:
        gate = _single_gate_finding(ua, ub, frame, atol, up_to_global_phase, measured)
        if gate is not None:
            findings.append(gate)
    return findings


def _operator_check(
    pa: Prepared,
    pb: Prepared,
    frame: _Frame,
    atol: float,
    up_to_global_phase: bool,
    measured: bool,
    metrics: dict[str, Any],
    details: dict[str, Any],
    info: list[Finding],
    engine: Any = None,
) -> CheckResult:
    """Decide exactly from the two dense unitaries (``engine`` provides them; default: the built-in kernel)."""
    matrices = []
    for label, prepared in (("a", pa), ("b", pb)):
        if engine is None:
            result = _sim.unitary(prepared)
            if isinstance(result, Unsupported):
                raise _NotUnitary(label, result)
        else:
            try:
                # a bounded engine's error bound is dropped here: without it the verdict rule
                # refuses to pass or fail, which is the safe outcome
                result, _bound = _engines.unwrap(engine.unitary(prepared))
            except _engines.EngineUnsupported as exc:
                problem = exc.detail if isinstance(exc.detail, Unsupported) else Unsupported(-1, "non_unitary", exc.reason)
                raise _NotUnitary(label, problem) from exc
        matrices.append(result)
    ua, ub = matrices
    assert isinstance(ua, np.ndarray) and isinstance(ub, np.ndarray)
    process_fidelity, theta, entry = _compare_unitaries(ua, ub)
    metrics["process_fidelity"] = process_fidelity
    metrics["max_entry_difference"] = entry
    unitary = _distance(ua, ub, atol, "phase", full=True)
    metrics["operator_distance_lower_bound"] = unitary.lower
    metrics["operator_distance_upper_bound"] = unitary.upper
    as_measured = _distance(ua, ub, atol, "measured", full=True) if measured or not unitary.within else None
    if measured and as_measured is not None:
        metrics["measured_distance_lower_bound"] = as_measured.lower
        metrics["measured_distance_upper_bound"] = as_measured.upper
    tail = " as measured circuits" if measured else ""

    def done(verdict: str, summary: str, findings: list[Finding]) -> CheckResult:
        return CheckResult(
            TOOL,
            verdict,  # type: ignore[arg-type]
            summary,
            metrics=metrics,
            findings=findings + info,
            details=details,
        )

    if unitary.within:
        exact = _distance(ua, ub, atol, "strict").within
        if exact:
            return done("pass", "The circuits are equivalent.", [])
        details["global_phase_radians"] = theta
        if up_to_global_phase or measured:
            return done(
                "pass",
                f"The circuits are equivalent up to a global phase ({fmt(theta)} rad).",
                [_phase_only_finding(theta, True)],
            )
        return done(
            "fail",
            f"The circuits differ by a global phase ({fmt(theta)} rad) and up_to_global_phase=False.",
            [_phase_only_finding(theta, False)],
        )
    if measured and as_measured is not None and as_measured.within:
        return done(
            "pass",
            "The circuits are equivalent as measured circuits (they differ only by phases before measurement).",
            [_measured_only_finding(False)],
        )
    findings = _diagnose(ua, ub, frame, atol, up_to_global_phase, process_fidelity, measured)
    if not measured and as_measured is not None and as_measured.within:
        findings.append(_measured_only_finding(True))
    summary = f"The circuits are not equivalent{tail} (process fidelity {fmt(process_fidelity)})"
    summary += f"; likely cause: {findings[1].message}" if len(findings) > 1 else "."
    return done("fail", summary, findings)


#: A proven pass is contradicted by the probe inputs when they show a distance above atol by more than this.
PROOF_TRIPWIRE = 1e-9


def _proof_check(
    claim: Any,
    pa: Prepared,
    pb: Prepared,
    frame: _Frame,
    atol: float,
    up_to_global_phase: bool,
    measured: bool,
    metrics: dict[str, Any],
    details: dict[str, Any],
    info: list[Finding],
    choice: Any,
    session: Any,
    certificate: Any = None,
    memo: dict[str, Any] | None = None,
) -> CheckResult | str:
    """Equivalence decided by a proof engine (operation ``equivalence_proof``).

    ``memo``: probe simulations that an earlier attempt of the same check made (``"probes"``), used
    instead of simulating again.

    Returns the result when the engine proved a pass or a fail, else the reason
    why it did not decide (the caller then selects another engine). The verdict
    is the engine's proof alone. Up to ``MAX_PROBE_QUBITS`` qubits the probe
    inputs of the QCEC method are simulated as well, with the built-in dense
    kernel: they give the global phase and the counterexample of the diagnosis,
    and they are a tripwire (a proven pass that a simulated input contradicts
    is an engine fault, verdict "error"); they never decide.
    """
    name = choice.name
    try:
        outcome = choice.engine.prove_equivalence(claim, atol=atol)
    except _engines.EngineUnsupported as exc:
        return f"it cannot take these circuits ({exc})"
    if not isinstance(outcome, _engines.ProofOutcome):
        raise _session.EngineFailure(name, "prove_equivalence", TypeError(f"returned {outcome!r}, not a ProofOutcome"))
    if outcome.verdict is None:
        return outcome.reason or "its method does not settle this claim"
    n = frame.n
    details["method"] = name
    details["proof"] = dict(outcome.details or {"evidence": outcome.evidence, "scope": outcome.scope})
    label = f"proof by {outcome.evidence}, engine '{name}'"
    if memo is not None and "probes" in memo:
        probes = memo["probes"]
    else:
        probes = _run_probes(pa, pb, frame, atol) if n <= MAX_PROBE_QUBITS else None
    cex = None
    theta = None
    if probes is not None:
        details["probes"] = {
            "inputs_simulated": probes.count,
            "min_output_fidelity": probes.min_fidelity,
            "operator_distance_lower_bound": probes.measured_bound if measured else probes.entry_bound,
        }
        cex = probes.measured_counterexample if measured else probes.counterexample
        theta = probes.global_phase
        # rigorous lower bounds on the distance the claim is about, from float simulation: a contradiction is
        # one that rounding cannot explain
        bound = (
            probes.measured_bound if measured
            else probes.entry_bound if up_to_global_phase
            else max(probes.entry_bound, probes.strict_bound)
        )
        if outcome.verdict == "pass" and bound > atol + PROOF_TRIPWIRE:
            raise _session.EngineFailure(name, "prove_equivalence", RuntimeError(
                "its proof of a pass is contradicted by the exact simulation of a probe input (outputs differ by "
                "more than atol)"))
    findings: list[Finding] = []
    tail = " as measured circuits" if measured else ""
    if outcome.verdict == "pass":
        if measured:
            # QA206, as on the other paths: the measured circuits are equivalent; are the unitaries not?
            # (the same engine, the claim about the unitaries up to a phase; only a proven difference counts)
            differ = False
            try:
                unitary = choice.engine.prove_equivalence(
                    _engines.EquivalenceClaim(claim.a, claim.b, True, False, claim.within_auto_cost), atol=atol)
                differ = isinstance(unitary, _engines.ProofOutcome) and unitary.verdict == "fail"
            except _engines.EngineUnsupported:
                differ = False
            if differ:
                findings.append(_measured_only_finding(False))
                summary = (f"The circuits are equivalent as measured circuits ({label}): they differ only by "
                           "phases before measurement.")
            else:
                summary = f"The circuits are equivalent as measured circuits ({label})."
        elif not up_to_global_phase:
            summary = f"The circuits are equivalent, global phase included ({label})."
        elif theta is not None and abs(np.exp(1j * theta) - 1.0) > max(atol, 1e-9):
            details["global_phase_radians"] = theta
            findings.append(_phase_only_finding(theta, True))
            summary = f"The circuits are equivalent up to a global phase ({fmt(theta)} rad) ({label})."
        elif theta is not None:
            details["global_phase_radians"] = theta
            summary = f"The circuits are equivalent ({label})."
        else:
            summary = f"The circuits are equivalent up to a global phase ({label})."
    else:
        phase_only = False
        if not up_to_global_phase and not measured:
            # is the difference a global phase alone? (the same engine, the claim up to a phase)
            try:
                loose = choice.engine.prove_equivalence(
                    _engines.EquivalenceClaim(claim.a, claim.b, True, False, claim.within_auto_cost), atol=atol)
                phase_only = isinstance(loose, _engines.ProofOutcome) and loose.verdict == "pass"
            except _engines.EngineUnsupported:
                phase_only = False
        if phase_only:
            summary = f"The circuits differ by a global phase and up_to_global_phase=False ({label})."
            if theta is not None:
                details["global_phase_radians"] = theta
                findings.append(_phase_only_finding(theta, False))
            else:
                findings.append(Finding(
                    "QA204",
                    "The circuits differ only by a global phase.",
                    hint="A global phase is not observable. Pass up_to_global_phase=True to ignore it, "
                    "or adjust circuit.global_phase.",
                ))
        else:
            summary = f"The circuits are not equivalent{tail} ({label})."
            findings.append(_not_equivalent_finding(cex, None, measured))
    result = CheckResult(
        TOOL,
        outcome.verdict,  # type: ignore[arg-type]
        summary,
        confidence="proven",
        metrics=metrics,
        findings=findings + info,
        details=details,
    )
    if certificate is not None:
        _offer_proof_certificate(certificate, result, outcome)
    return result


def _offer_proof_certificate(collector: Any, result: CheckResult, outcome: Any) -> None:
    """Give ``collector`` the certificate of a proof engine's decision (or the reason there is none)."""
    if outcome.certificate is None:
        collector.offer(result, "the engine that proved the verdict does not provide a certificate")
        return
    try:
        collector.offer(result, outcome.certificate(collector.request.sources))
    except Exception as exc:  # noqa: BLE001 - the verdict is proven without its certificate
        from qassert.core import _cert11

        if isinstance(exc, _cert11.Declined):
            collector.offer(result, str(exc)[:2000])
        else:
            collector.offer(
                result, f"internal error while building the certificate ({type(exc).__name__}: {exc})"[:500]
            )


class _Matrices:
    """Stands in for an engine in :func:`_operator_check`: hands out matrices computed beforehand."""

    def __init__(self, matrices: dict[int, np.ndarray]) -> None:
        self._matrices = matrices

    def unitary(self, prepared: Prepared) -> np.ndarray:
        return self._matrices[id(prepared)]


def _exact_operator_check(
    pa: Prepared,
    pb: Prepared,
    frame: _Frame,
    atol: float,
    up_to_global_phase: bool,
    measured: bool,
    metrics: dict[str, Any],
    details: dict[str, Any],
    info: list[Finding],
    choice: Any,
    session: _session.Session,
    certificate: Any = None,
) -> CheckResult:
    """The operator check on unitaries computed in exact arithmetic.

    The dense comparison (:func:`_operator_check`) runs on the exact unitaries converted to floats
    and gives the verdict, metrics and diagnoses; the criterion is then decided again in exact
    arithmetic (:mod:`qassert.core._exactcheck`).
    """
    from qassert.core import _exactcheck

    exact = []
    for label, prepared in (("a", pa), ("b", pb)):
        try:
            exact.append(_exactcheck.exact_unitary(choice, prepared, f"circuit {label}"))
        except _engines.EngineUnsupported as exc:
            problem = exc.detail if isinstance(exc.detail, Unsupported) else Unsupported(-1, "non_unitary", exc.reason)
            raise _NotUnitary(label, problem) from exc
    xa, xb = exact
    floats = _Matrices({id(pa): xa.to_dense(), id(pb): xb.to_dense()})
    result = _operator_check(pa, pb, frame, atol, up_to_global_phase, measured, metrics, details, info, engine=floats)
    decision: str | None = None
    reason: str | None = None
    evidence: dict[str, Any] = {}
    if result.verdict in ("pass", "fail"):
        try:
            decision = _exactcheck.decide_unitary(xa, xb, atol, up_to_global_phase, measured, evidence=evidence)
        except _exactcheck.Undecided as exc:
            reason = exc.reason
        except ArithmeticError as exc:  # the sign of an exact number was not found within the precision limit
            reason = str(exc)
        except Exception as exc:  # noqa: BLE001 - a fault in the exact decision must not escape as a traceback
            raise _session.EngineFailure(choice.name, "the exact decision", exc) from exc
    block = _exactcheck.record(
        max(xa.order, xb.order), _exactcheck.labelled(xa, "a") + _exactcheck.labelled(xb, "b")
    )
    # float distances the dense comparison measured: phase-free and measured bounds, and the strict
    # distance |e^{i theta} - 1| of a pure global phase
    measured_distances = [metrics.get(key) for key in (
        "operator_distance_lower_bound", "operator_distance_upper_bound",
        "measured_distance_lower_bound", "measured_distance_upper_bound",
    )]
    theta = _compare_unitaries(floats.unitary(pa), floats.unitary(pb))[1]
    measured_distances.append(2.0 * abs(math.sin(theta / 2.0)))
    result = _exactcheck.combine(
        result, decision, reason, block, session, what="unitaries", mismatch_code="QA201",
        margin=_exactcheck.at_margin(atol, measured_distances),
    )
    if result.confidence != "proven" or block.get("decision") != "exact_arithmetic":
        return result
    # ---- proven: is the same verdict proven for the circuits with their float angles? (and the certificate)
    assert decision is not None
    try:
        block["float_circuit"] = scope = _exactcheck.float_circuit(
            [(xa.lowering, 1), (xb.lowering, 1)], decision, atol,
            lambda tolerance: _exactcheck.decide_unitary(
                xa, xb, atol, up_to_global_phase, measured, tolerance=tolerance
            ),
        )
        if certificate is not None:
            from qassert import certificate as _certificate

            try:
                certificate.offer(result, _certificate.equivalence_certificate(
                    a=xa, b=xb, atol=atol, up_to_global_phase=bool(up_to_global_phase), measured=bool(measured),
                    verdict=decision, scope="float" if scope.get("holds") else "interpreted", evidence=evidence,
                    engine=choice.engine, details=result.details, compared_qubits=frame.labels, result=result,
                    sources=certificate.request.sources,
                ))
            except _certificate.NoCertificate as exc:
                certificate.offer(result, str(exc))
            except Exception as exc:  # noqa: BLE001 - the verdict is proven without its certificate
                certificate.offer(
                    result, f"internal error while building the certificate ({type(exc).__name__}: {exc})"[:500]
                )
    except Exception as exc:  # noqa: BLE001 - a fault here must not escape as a traceback
        raise _session.EngineFailure(choice.name, "the float-circuit bound", exc) from exc
    return result


def _qcec_check(
    pa: Prepared,
    pb: Prepared,
    frame: _Frame,
    atol: float,
    up_to_global_phase: bool,
    measured: bool,
    timeout: float,
    metrics: dict[str, Any],
    details: dict[str, Any],
    info: list[Finding],
    engine: Any = None,
    session: Any = None,
    memo: dict[str, Any] | None = None,
) -> CheckResult:
    """Equivalence by an equivalence engine (QCEC by default), with exact post-checks by simulation.

    ``memo``: the probe simulations are left there (``"probes"``) for a proof engine that the check asks
    after this one has not decided.

    The post-checks (probe inputs, the dense decision for small widths) always
    use qassert's built-in dense kernel, whichever engine was selected.

    With the QCEC engine the result carries ``details.qcec_outcome`` (and
    ``qcec_tolerance``, ``qcec_outcome_measured``, ``qcec_outcome_loose_tolerance``)
    and its summaries say "(QCEC)", as before engines could be chosen. With any
    other equivalence engine the same records are ``details.equivalence_outcome``
    etc. and the summaries name that engine.
    """
    n = frame.n
    started = time.monotonic()
    options = _qcec_options(atol)
    engine_name = "qcec" if engine is None else str(getattr(engine, "name", "qcec"))
    is_qcec = engine_name == "qcec"
    label = "QCEC" if is_qcec else f"engine '{engine_name}'"
    key = "qcec_" if is_qcec else "equivalence_"
    if is_qcec:
        details["qcec_tolerance"] = options
    circuit_a, circuit_b = _sim.build_circuit(pa), _sim.build_circuit(pb)

    def back(guarantee: str, by: str | None = None) -> None:
        if session is not None:
            session.back(guarantee, by)

    raw, message = _run_qcec(circuit_a, circuit_b, timeout, engine=engine, atol=atol, **options)
    outcome = QCEC_OUTCOMES.get(raw, "inconclusive")
    # the verdict rests on this answer unless a branch below says otherwise
    back(_backing(raw, engine))
    # "equivalent" and "equivalent_up_to_global_phase" are reported inconsistently with respect to
    # circuit.global_phase (and depend on which checker finishes first): the phase is measured below.
    details[key + "outcome"] = "equivalent_up_to_global_phase" if outcome == "equivalent" else raw

    def result(verdict: str, summary: str, findings: list[Finding], confidence: str = "formal") -> CheckResult:
        return CheckResult(
            TOOL,
            verdict,  # type: ignore[arg-type]
            summary,
            confidence=confidence,  # type: ignore[arg-type]
            metrics=metrics,
            findings=findings + info,
            details=details,
        )

    def inconclusive(code: str, text: str, confidence: str, hint: str | None = None) -> CheckResult:
        return result("inconclusive", text, [Finding(code, text, severity="warning", hint=hint)], confidence)

    probes = _run_probes(pa, pb, frame, atol) if n <= MAX_PROBE_QUBITS else None
    if memo is not None:
        memo["probes"] = probes
    if probes is not None:
        details["probes"] = {
            "inputs_simulated": probes.count,
            "min_output_fidelity": probes.min_fidelity,
            "operator_distance_lower_bound": probes.measured_bound if measured else probes.entry_bound,
        }
        witness = probes.proven_measured if measured else probes.proven_unitary
        cex = probes.measured_counterexample if measured else probes.counterexample
    else:
        witness, cex = False, None
    tail = " as measured circuits" if measured else ""

    def witness_failure() -> CheckResult:
        # Decided by exact simulation alone, so the result does not depend on what the engine reported
        # (its checkers race each other, and near its tolerance the reported outcome can vary).
        assert probes is not None
        bound = probes.measured_bound if measured else probes.entry_bound
        metrics["operator_distance_lower_bound"] = bound
        details["decided_by"] = "simulation"
        back("exact", by="exact simulation of probe inputs (built-in dense kernel)")
        del details[key + "outcome"]
        what = "outcome-amplitude magnitudes" if measured else "output states"
        note = (
            f"Exact simulation of {probes.count} input(s) shows {what} differing by at least "
            f"{bound:.3g} in norm, more than atol = {atol:g}."
        )
        finding = _not_equivalent_finding(cex, None, measured, note)
        return result(
            "fail",
            f"The circuits are not equivalent{tail} (outputs differ by at least {bound:.3g} in norm; "
            f"atol is {atol:g}).",
            [finding],
            "exact",
        )

    smaller = f"Try a longer timeout, or check a smaller instance (<= {MAX_OPERATOR_QUBITS} qubits) exactly."

    def undecided() -> CheckResult:
        if raw == "timeout":
            return inconclusive("QA903", f"{message}; equivalence is undecided.", "none", smaller)
        if raw == "error":
            return inconclusive("QA903", f"{label} could not check the circuits: {message}", "none")
        if raw == "probably_equivalent":
            text = (
                "QCEC found no difference in random simulations but could not prove equivalence (probably equivalent)."
                if is_qcec
                else f"{label} could not prove equivalence (it reports: probably equivalent)."
            )
            return inconclusive("QA903", text, "heuristic", smaller)
        if raw == "probably_not_equivalent":
            text = (
                "QCEC could not reduce the circuits to the identity but found no proof of a difference "
                "(probably not equivalent)."
                if is_qcec
                else f"{label} found no proof of a difference (it reports: probably not equivalent)."
            )
            return inconclusive("QA903", text, "heuristic", smaller)
        if raw == "equivalent_up_to_phase":
            return inconclusive(
                "QA903",
                f"{label} only established equivalence up to a phase that may be relative (input-dependent), "
                "which is not equivalence.",
                "heuristic",
                smaller,
            )
        return inconclusive("QA903", f"{label} returned no information ({raw}).", "none", smaller)

    def decide_exactly() -> CheckResult:
        details["decided_by"] = "operator"
        exact = _operator_check(pa, pb, frame, atol, up_to_global_phase, measured, metrics, details, info)
        if exact.verdict != "fail":
            # the dense comparison overrules the engine's "not equivalent" (a difference within atol)
            back("exact", by="dense operator comparison (built-in dense kernel)")
        if exact.verdict == "fail":
            exact.confidence = "formal"  # the engine and the dense comparison agree
        return exact

    def remaining() -> float:
        return timeout - (time.monotonic() - started)

    # ---- the unitaries are equivalent according to the engine
    if outcome == "equivalent":
        if probes is not None and 1.0 - probes.min_fidelity > DISAGREEMENT:
            return inconclusive(
                "QA903",
                f"{label} reported equivalence, but simulating a probe input gives different outputs "
                f"(fidelity {fmt(probes.min_fidelity)}); the checkers disagree.",
                "none",
                "Re-run with method='operator' on a smaller instance and report this circuit pair.",
            )
        if witness:
            return witness_failure()
        theta = probes.global_phase if probes is not None else None
        details["global_phase_radians"] = theta
        if measured:
            return result("pass", f"The circuits are equivalent ({label}).", [])
        if theta is None:
            if up_to_global_phase:
                return result(
                    "pass",
                    f"The circuits are equivalent up to a global phase ({label}; the phase was not measured at this "
                    "size).",
                    [],
                )
            return inconclusive(
                "QA902",
                f"{label} proved equivalence up to a global phase, but the exact global phase cannot be measured "
                f"above {MAX_PROBE_QUBITS} qubits.",
                "formal",
                "Use up_to_global_phase=True; a global phase is not observable.",
            )
        assert probes is not None
        if abs(np.exp(1j * theta) - 1.0) <= max(atol, 1e-9) and not probes.proven_strict:
            return result("pass", f"The circuits are equivalent ({label}).", [])
        finding = _phase_only_finding(theta, up_to_global_phase)
        if up_to_global_phase:
            return result(
                "pass", f"The circuits are equivalent up to a global phase ({fmt(theta)} rad) ({label}).", [finding]
            )
        return result(
            "fail",
            f"The circuits differ by a global phase ({fmt(theta)} rad) and up_to_global_phase=False.",
            [finding],
        )

    # ---- not proven equivalent as unitaries
    if outcome == "not_equivalent" and n <= AUTO_OPERATOR_QUBITS:
        # Cheap to decide exactly, with the full diagnosis (worst input, QA202, QA203).
        return decide_exactly()
    if witness:
        return witness_failure()
    if n <= MAX_OPERATOR_QUBITS and outcome == "not_equivalent":
        # Small enough to decide exactly (and to give the full diagnosis).
        return decide_exactly()
    if measured:
        fan_a, fan_b = _fanout_circuit(pa), _fanout_circuit(pb)
        left = remaining()
        if fan_a is None or fan_b is None or left <= 0.5:
            if outcome == "inconclusive":
                return undecided()
            return inconclusive(
                "QA903",
                f"The unitaries differ ({label}), and the measured comparison could not be run "
                + ("in the remaining time." if left <= 0.5 else "because a gate has no inverse."),
                "none",
                smaller,
            )
        raw2, message2 = _run_qcec(fan_a, fan_b, left, engine=engine, atol=atol, **_qcec_options(atol))
        outcome2 = QCEC_OUTCOMES.get(raw2, "inconclusive")
        back(_backing(raw2, engine))  # the measured comparison rests on this second answer
        details[key + "outcome_measured"] = "equivalent" if outcome2 == "equivalent" else raw2
        if outcome2 == "equivalent":
            findings = [_measured_only_finding(False)] if outcome == "not_equivalent" else []
            return result(
                "pass",
                f"The circuits are equivalent as measured circuits ({label})"
                + (": they differ only by phases before measurement." if findings else "."),
                findings,
            )
        if outcome2 == "not_equivalent":
            return result(
                "fail",
                f"The circuits are not equivalent as measured circuits ({label}).",
                [_not_equivalent_finding(cex, None, True)],
            )
        raw, message = raw2, message2
        return undecided()
    if outcome == "inconclusive":
        return undecided()

    # The engine says "not equivalent" and no simulated input shows a difference above atol. Either the
    # difference is confined to inputs that were not tried, or it is comparable to atol: re-check
    # with a looser tolerance to tell the two apart.
    left = remaining()
    if left > 0.5:
        loose = _qcec_options(atol, QCEC_LOOSE_FACTOR)
        raw2, _ = _run_qcec(circuit_a, circuit_b, left, engine=engine, atol=atol, factor=QCEC_LOOSE_FACTOR, **loose)
        details[key + "outcome_loose_tolerance"] = raw2
        if QCEC_OUTCOMES.get(raw2, "inconclusive") == "equivalent":
            return inconclusive(
                "QA903",
                f"The circuits differ by an amount comparable to atol = {atol:g}: {label} reports a difference at "
                f"tolerance {atol:g} but none at {QCEC_LOOSE_FACTOR * atol:g}, and "
                + (f"none of the {probes.count} simulated inputs" if probes is not None else "no simulation")
                + " shows a difference above atol.",
                "heuristic",
                f"Pass a clearly smaller or larger atol, or check a smaller instance (<= {MAX_OPERATOR_QUBITS} "
                "qubits), where the tolerance is applied exactly.",
            )
    return result("fail", f"The circuits are not equivalent ({label}).", [_not_equivalent_finding(cex, None, False)])
