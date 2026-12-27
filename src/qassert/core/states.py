"""assert_state: does a circuit prepare the state you expect?

The circuit is simulated exactly from |0...0> and compared with a target.

Pass criterion (``atol``):

* statevector target, all qubits: the trace distance
  ``sqrt(1 - |<target|actual>|^2)`` is ``<= atol`` (a global phase is ignored);
  with ``up_to_global_phase=False`` the plain distance ``||actual - target||_2``
  must be ``<= atol`` instead.
* statevector target on a strict subset of qubits: trace distance between the
  reduced density matrix and ``|target><target|`` is ``<= atol``.
* probability target: total-variation distance ``<= atol``.

Bit ordering is Qiskit's (little-endian) everywhere: qubit 0 is the rightmost
bit of a bitstring. With ``qubits=[a, b, ...]`` the compared state has
``qubits[0]`` as its qubit 0 (rightmost bit), ``qubits[1]`` as its qubit 1, etc.

Transpiled circuits (``apply_layout=True``, the default): a circuit that carries
a transpiler ``.layout`` is mapped back to the qubits of the original circuit
exactly as ``equiv`` does (initial layout, then the routing permutation). All
qubit indices - ``qubits=``, the target, every finding - are then those of the
original (logical) circuit. Ancilla qubits added by the transpiler are not part
of the compared state; they must end in |0> (the norm of the state's component
with any ancilla not in |0> must be ``<= atol``), otherwise the check fails with
QA108. Ancillas that no gate touches are |0> trivially and are not simulated, so
a small circuit transpiled for a large device is still checked exactly.

Target normalisation: a statevector whose norm (or a probability dict whose
sum) is within ``max(atol, 1e-9)`` of 1 is renormalised silently. A larger
deviation is accepted only when it is explained by decimal rounding of the
entries - renormalising changes no entry by more than ``ROUNDING_TOLERANCE``
(5e-5, i.e. numbers typed to 4 decimals such as 0.7071) - and is then reported
with a QA107 info finding. Anything else is rejected (QA904).
"""

from __future__ import annotations

import itertools
import math
import numbers
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import HGate, SdgGate, SGate, XGate, YGate, ZGate
from qiskit.quantum_info import Clifford, DensityMatrix, Operator, Pauli, StabilizerState, Statevector, state_fidelity

from qassert.core import _sim
from qassert.core._sim import (
    BIT_ORDER_NOTE,
    MAX_STATEVECTOR_QUBITS,
    SINGLE_QUBIT_GATES,
    CircuitInputError,
    Prepared,
    Unsupported,
    bitstring,
    fmt,
)
from qassert.engines import base as _engines
from qassert.engines import session as _session
from qassert.engines.select import Strategy
from qassert.result import CheckResult, Finding, input_error

TOOL = "assert_state"

#: Number of differing basis states reported in QA101.
TOP_K = 8
#: Qubit permutations are searched exhaustively up to this many compared qubits.
MAX_PERMUTATION_QUBITS = 8
#: Same, when a reduced density matrix (strict subset of qubits) is compared.
MAX_PERMUTATION_QUBITS_MIXED = 6
#: Single-gate corrections are searched up to this many compared qubits.
MAX_CORRECTION_QUBITS = 12
#: Reduced density matrices are built for subsets of at most this many qubits.
MAX_SUBSET_QUBITS = 10
#: Subset marginals on the stabilizer path are enumerated up to this many qubits.
MAX_STABILIZER_MARGINAL_QUBITS = 16
#: A target is renormalised (with QA107) when that changes no entry by more than this:
#: the deviation is then explained by entries rounded to about 4 decimals.
ROUNDING_TOLERANCE = 5e-5
#: A norm this close to 1 is float noise and never reported.
NORM_NOISE = 1e-9
#: Stabilizer-path diagnoses are attempted up to this many compared qubits.
MAX_STABILIZER_DIAGNOSIS_QUBITS = 512
#: Candidate qubit swaps verified by the stabilizer-path QA102 search.
MAX_STABILIZER_SWAP_CANDIDATES = 2000
#: Most probability-target entries compared on the query-state (MPS) path.
MAX_QUERY_OUTCOMES = 4096
#: `auto` uses an exact-arithmetic engine (when one asks to be used by `auto`) up to this width.
AUTO_EXACT_QUBITS = 12

LAYOUT_APPLIED_NOTE = (
    "The circuit carries a transpiler layout, which was undone: qubit indices are those of the original "
    "(logical) circuit, and transpiler ancillas were checked to end in |0> and left out of the compared state."
)
LAYOUT_NOTE = (
    "The circuit carries a transpiler layout, which was not undone because apply_layout=False: qubit indices "
    "are the circuit's own (physical) qubits, so the state can be permuted and padded with ancillas relative "
    "to the original circuit. Use apply_layout=True (the default) to compare against the original circuit's state."
)

NAMED_STATES = ("zero", "one", "plus", "minus", "bell", "phi+", "phi-", "psi+", "psi-", "ghz", "w")


class _TargetError(ValueError):
    """Invalid target (maps to QA904)."""

    def __init__(self, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


@dataclass
class _Target:
    kind: str  # "state" | "probabilities"
    values: np.ndarray  # amplitudes or probabilities, length 2**k
    description: str
    norm: float = 1.0
    #: Set when the target was renormalised because of decimal rounding (QA107).
    renormalised: Finding | None = None


@dataclass
class _Comparison:
    match: bool
    fidelity: float
    trace_distance: float
    phase: float | None = None  # arg(<target|actual>), pure-state comparisons only
    phase_free_match: bool = False
    #: The distance `match` compared with atol, when it is not `trace_distance` (strict global phase).
    strict_distance: float | None = None

    @property
    def distance(self) -> float:
        return self.trace_distance if self.strict_distance is None else self.strict_distance


# --------------------------------------------------------------------------- targets


def _named_circuit(name: str, k: int) -> QuantumCircuit | None:
    """Clifford circuit preparing a named state on ``k`` qubits (None for W with k > 2)."""
    qc = QuantumCircuit(k)
    if name == "zero":
        return qc
    if name == "one":
        qc.x(range(k))
        return qc
    if name == "plus":
        qc.h(range(k))
        return qc
    if name == "minus":
        qc.x(range(k))
        qc.h(range(k))
        return qc
    if name in ("bell", "phi+", "phi-", "psi+", "psi-"):
        if k != 2:
            raise _TargetError(
                f"named state '{name}' is a 2-qubit state but {k} qubit(s) are being compared",
                hint="Use qubits=[i, j] to pick the pair, or 'ghz' for more qubits.",
            )
        if name in ("phi-", "psi-"):
            qc.x(0)
        qc.h(0)
        qc.cx(0, 1)
        if name in ("psi+", "psi-"):
            qc.x(1)
        return qc
    if name == "ghz":
        qc.h(0)
        for i in range(1, k):
            qc.cx(0, i)
        return qc
    if name == "w":
        if k == 1:
            qc.x(0)
            return qc
        if k == 2:
            qc.h(0)
            qc.cx(0, 1)
            qc.x(1)
            return qc
        return None
    raise _TargetError(
        f"unknown named state '{name}'",
        hint="Known names: " + ", ".join(NAMED_STATES) + ".",
    )


def _named_vector(name: str, k: int) -> np.ndarray:
    if name == "w" and k > 2:
        vec = np.zeros(2**k, dtype=complex)
        for i in range(k):
            vec[1 << i] = 1.0 / math.sqrt(k)
        return vec
    circuit = _named_circuit(name, k)
    assert circuit is not None
    state = _sim.simulate(_sim.prepare(circuit))
    assert isinstance(state, np.ndarray)
    return state


def _check_normalisation(what: str, total: float, largest: float, atol: float, hint: str) -> Finding | None:
    """Decide what to do with a target whose norm / probability sum is ``total``.

    Returns None (within ``max(atol, NORM_NOISE)`` of 1: renormalise silently) or a
    QA107 info finding (renormalising changes no entry by more than
    ``ROUNDING_TOLERANCE``, ``largest`` being the largest entry magnitude).
    Raises ``_TargetError`` otherwise.
    """
    if abs(total - 1.0) <= max(atol, NORM_NOISE):
        return None
    change = largest * abs(1.0 - 1.0 / total) if total > 0 else math.inf
    if change <= ROUNDING_TOLERANCE:
        noun = "norm" if what == "statevector" else "sum"
        lead = (
            f"The target statevector has norm {total:.10g}, not 1; it was renormalised"
            if what == "statevector"
            else f"The target probabilities sum to {total:.10g}, not 1; they were renormalised"
        )
        return Finding(
            "QA107",
            f"{lead} (largest change to an entry: {change:.3g}, consistent with entries rounded to about 4 decimals).",
            severity="info",
            hint="Give more digits (or exact expressions such as 1/sqrt(2)) to avoid relying on renormalisation.",
            data={"original_" + noun: total, "largest_entry_change": change},
        )
    if what == "statevector":
        message = f"target statevector is not normalised (norm {fmt(total)})"
    else:
        message = f"target probabilities sum to {fmt(total)}, not 1"
    raise _TargetError(message, hint=hint)


def _parse_probabilities(
    target: dict[Any, Any], k: int, atol: float = 0.0, notes: list[Finding] | None = None
) -> dict[int, float]:
    """Validate a ``{bitstring: probability}`` dict; returns ``{basis index: probability}``.

    A QA107 finding is appended to ``notes`` when the sum needed rounding-level renormalisation.
    """
    if not target:
        raise _TargetError("probability target is empty", hint='Example: {"00": 0.5, "11": 0.5}.')
    out: dict[int, float] = {}
    for key, value in target.items():
        if not isinstance(key, str):
            raise _TargetError(
                f"probability target keys must be bitstrings, got {key!r}",
                hint=f'Use strings of {k} characters 0/1, qubit 0 rightmost, e.g. "{"0" * k}".',
            )
        bits = key.replace(" ", "").replace("_", "")
        if len(bits) != k or set(bits) - {"0", "1"}:
            raise _TargetError(
                f"bitstring {key!r} is not a string of {k} characters 0/1 ({k} qubit(s) are being compared)",
                hint="Bitstrings use Qiskit order: qubit 0 is the rightmost character.",
            )
        try:
            prob = float(value)
        except (TypeError, ValueError):
            raise _TargetError(
                f"probability for {key!r} is not a real number: {value!r}",
                hint="A dict target holds probabilities. For amplitudes pass a statevector (array) instead.",
            ) from None
        if not math.isfinite(prob) or prob < 0:
            raise _TargetError(f"probability for {key!r} must be a finite number >= 0, got {value!r}")
        index = int(bits, 2)
        if index in out:
            raise _TargetError(f"bitstring {bits!r} appears more than once in the probability target")
        out[index] = prob
    total = sum(out.values())
    note = _check_normalisation(
        "probabilities",
        total,
        max(out.values()),
        atol,
        "Give probabilities that sum to 1 (a sum off by more than rounding to about 4 decimals is rejected). "
        "If these numbers are amplitudes, pass a statevector (array of 2**n amplitudes) instead of a dict.",
    )
    if note is not None and notes is not None:
        notes.append(note)
    return {i: p / total for i, p in out.items()}


def _target_prepared(target: QuantumCircuit, k: int, apply_layout: bool) -> tuple[Prepared, int]:
    """Prepare a target circuit for simulation: ``(prepared, logical qubits)``.

    A transpiled target (one with a ``.layout``) is mapped back to its original
    qubits like the checked circuit; ``prepared`` then holds the ``logical``
    original qubits followed by the transpiler ancillas that gates act on.
    """
    try:
        prepared = _sim.prepare(target, what="target circuit")
        if prepared.unsupported is not None:
            raise _TargetError(
                f"target circuit is not unitary: {prepared.unsupported.reason}",
                hint="The target circuit may only contain gates and final measurements.",
            )
        logical = prepared.num_qubits
        if apply_layout and getattr(target, "layout", None) is not None:
            physical = prepared.num_qubits
            prepared = _sim.to_virtual_order(target, prepared)
            logical = prepared.logical_qubits if prepared.logical_qubits is not None else physical
            used = _sim.touched_qubits(prepared)
            keep = list(range(logical)) + [w for w in range(logical, physical) if w in used]
            if len(keep) < physical:
                prepared = _sim.restrict_qubits(prepared, keep)
    except CircuitInputError as exc:
        raise _TargetError(exc.message, exc.hint) from exc
    if logical != k:
        what = "target circuit" if prepared.logical_qubits is None else "target circuit (after undoing its layout)"
        raise _TargetError(
            f"{what} has {logical} qubit(s) but {k} qubit(s) are being compared",
            hint="The target circuit must act on exactly the compared qubits.",
        )
    return prepared, logical


def _resolve_target(target: Any, k: int, n: int, atol: float = 0.0, apply_layout: bool = True) -> _Target:
    """Turn any accepted target form into amplitudes or probabilities over ``k`` qubits."""
    dim = 2**k
    if isinstance(target, str):
        name = target.strip().lower()
        return _Target("state", _named_vector(name, k), f"named state '{name}' on {k} qubit(s)")
    if isinstance(target, dict):
        notes: list[Finding] = []
        probs = _parse_probabilities(target, k, atol, notes)
        values = np.zeros(dim, dtype=float)
        for index, prob in probs.items():
            values[index] = prob
        return _Target(
            "probabilities",
            values,
            "probability distribution",
            norm=float(sum(map(float, target.values()))),
            renormalised=notes[0] if notes else None,
        )
    if isinstance(target, QuantumCircuit):
        prepared, logical = _target_prepared(target, k, apply_layout)
        state = _sim.simulate(prepared)
        if isinstance(state, Unsupported):
            raise _TargetError(
                f"target circuit is not unitary: {state.reason}",
                hint="The target circuit may only contain gates and final measurements.",
            )
        description = "output state of the target circuit"
        if prepared.logical_qubits is not None:
            description += " (its transpiler layout undone)"
        if prepared.num_qubits > logical:
            leak = float(np.sum(np.abs(state[2**logical :]) ** 2))
            if math.sqrt(leak) > max(atol, NORM_NOISE):
                raise _TargetError(
                    "the transpiled target circuit does not return its ancilla qubits to |0> "
                    f"(probability {fmt(leak)} of finding an ancilla in 1), so it does not define a state of "
                    f"the {logical} original qubit(s)",
                    hint="Pass the target circuit exactly as returned by qiskit.transpile, or remove its layout.",
                )
            state = state[: 2**logical]
            state = state / np.linalg.norm(state)
        return _Target("state", state, description)
    if isinstance(target, DensityMatrix):
        raise _TargetError(
            "density-matrix targets are not supported",
            hint="Pass a statevector, a probability dict, a circuit or a named state.",
        )
    try:
        raw = target.data if isinstance(target, Statevector) else target
        vec = np.asarray(raw, dtype=complex)
    except (TypeError, ValueError):
        raise _TargetError(
            f"could not interpret target of type {type(target).__name__} as a statevector",
            hint="Pass an array of 2**n amplitudes, a Statevector, a {bitstring: probability} dict, "
            "a QuantumCircuit or a named state (" + ", ".join(NAMED_STATES) + ").",
        ) from None
    if vec.ndim != 1:
        raise _TargetError(
            f"target statevector must be one-dimensional, got shape {vec.shape}",
            hint=f"Pass a flat list of {dim} complex amplitudes.",
        )
    if vec.size != dim:
        hint = f"{k} qubit(s) are being compared, so the target needs 2**{k} = {dim} amplitudes."
        if k != n and vec.size == 2**n:
            hint += " With qubits=..., the target describes only the selected qubits."
        elif vec.size & (vec.size - 1) == 0 and vec.size > 0:
            hint += f" Your target has {vec.size} = 2**{vec.size.bit_length() - 1} amplitudes; check the circuit width."
        raise _TargetError(f"target has {vec.size} amplitudes but {dim} are needed", hint=hint)
    if not np.all(np.isfinite(vec)):
        raise _TargetError("target statevector contains NaN or infinite amplitudes")
    norm = float(np.linalg.norm(vec))
    note = _check_normalisation(
        "statevector",
        norm,
        float(np.max(np.abs(vec))),
        atol,
        "Divide by the norm, e.g. v / numpy.linalg.norm(v); amplitudes like 1/sqrt(2) "
        "need at least 4 decimals (0.7071).",
    )
    return _Target("state", vec / norm, "statevector", norm=norm, renormalised=note)


# --------------------------------------------------------------------------- comparison


def _is_density(actual: np.ndarray) -> bool:
    return actual.ndim == 2


def _probabilities(actual: np.ndarray) -> np.ndarray:
    if _is_density(actual):
        return np.clip(np.real(np.diagonal(actual)), 0.0, None)
    return np.abs(actual) ** 2


def _compare(actual: np.ndarray, target: _Target, atol: float, up_to_global_phase: bool) -> _Comparison:
    """Compare a pure vector or a density matrix with the target."""
    if target.kind == "probabilities":
        p = _probabilities(actual)
        q = target.values
        tv = 0.5 * float(np.sum(np.abs(p - q)))
        fid = float(np.sum(np.sqrt(p * q)) ** 2)
        return _Comparison(tv <= atol, min(fid, 1.0), tv, phase_free_match=tv <= atol)
    t = target.values
    if _is_density(actual):
        fid = float(state_fidelity(DensityMatrix(actual), Statevector(t), validate=False))
        diff = actual - np.outer(t, t.conj())
        dist = 0.5 * float(np.sum(np.abs(np.linalg.eigvalsh((diff + diff.conj().T) / 2))))
        return _Comparison(dist <= atol, min(max(fid, 0.0), 1.0), dist, phase_free_match=dist <= atol)
    overlap = complex(np.vdot(t, actual))
    fid = min(abs(overlap) ** 2, 1.0)
    # sqrt(1 - F), computed stably as the norm of the part of `actual` orthogonal to the target
    dist = min(float(np.linalg.norm(actual - t * overlap)), 1.0)
    phase_free = dist <= atol
    strict = None if up_to_global_phase else float(np.linalg.norm(actual - t))
    match = phase_free if strict is None else strict <= atol
    phase = float(np.angle(overlap)) if abs(overlap) > 1e-12 else None
    return _Comparison(match, fid, dist, phase, phase_free, strict)


def _permute(actual: np.ndarray, perm: Sequence[int], k: int) -> np.ndarray:
    """Relabel compared qubits: new qubit ``perm[i]`` carries old qubit ``i``."""
    out = _sim.permute_qubits(actual, perm, k)
    if _is_density(actual):
        out = _sim.permute_qubits(out.T, perm, k).T
    return out


def _apply_gate(actual: np.ndarray, gate: np.ndarray, qubit: int, k: int) -> np.ndarray:
    out = _sim.apply_matrix(actual, gate, [qubit], k)
    if _is_density(actual):
        out = _sim.apply_matrix(out.conj().T, gate, [qubit], k).conj().T
    return out


# --------------------------------------------------------------------------- diagnoses


def _mismatch_finding(
    actual: np.ndarray, target: _Target, cmp: _Comparison, k: int, up_to_global_phase: bool
) -> Finding:
    """QA101 with the basis states that differ most."""
    rows: list[dict[str, Any]] = []
    act_p = _probabilities(actual)
    if target.kind == "state" and not _is_density(actual):
        aligned = actual
        if up_to_global_phase and cmp.phase is not None:
            aligned = actual * np.exp(-1j * cmp.phase)
        diffs = np.abs(aligned - target.values)
        for i in _sim.top_indices(diffs, TOP_K):
            if rows and diffs[i] <= 1e-12:
                break
            rows.append(
                {
                    "basis": bitstring(i, k),
                    "expected": complex(target.values[i]),
                    "actual": complex(aligned[i]),
                    "expected_prob": float(abs(target.values[i]) ** 2),
                    "actual_prob": float(act_p[i]),
                }
            )
        compared = "amplitudes"
    else:
        exp_p = target.values if target.kind == "probabilities" else np.abs(target.values) ** 2
        diffs = np.abs(act_p - exp_p)
        for i in _sim.top_indices(diffs, TOP_K):
            if rows and diffs[i] <= 1e-12:
                break
            rows.append({"basis": bitstring(i, k), "expected": float(exp_p[i]), "actual": float(act_p[i])})
        compared = "probabilities"
    worst = rows[0]
    if compared == "amplitudes":
        example = f"|{worst['basis']}>: expected amplitude {_fmt_c(worst['expected'])}, got {_fmt_c(worst['actual'])}"
    else:
        example = f"|{worst['basis']}>: expected probability {fmt(worst['expected'])}, got {fmt(worst['actual'])}"
    difference = f"Largest difference at {example}."
    if compared == "probabilities" and target.kind == "state" and float(np.max(diffs)) <= 1e-9:
        # a (reduced or averaged) state with the right basis-state probabilities: naming one would mislead
        difference = (
            "The basis-state probabilities agree with the target; the state differs in its phases or is mixed "
            "where the target is pure."
        )
    hint = None
    if cmp.fidelity > 0.999:
        hint = (
            f"The states are close (fidelity {cmp.fidelity:.9f}). If the target was typed with rounded "
            "numbers, give more digits or pass a larger atol."
        )
    return Finding(
        "QA101",
        f"State does not match the target (fidelity {fmt(cmp.fidelity)}). {difference}",
        hint=hint,
        data={
            "compared": compared,
            "phase_aligned": bool(compared == "amplitudes" and up_to_global_phase),
            "bit_order": "qubit 0 is the rightmost bit",
            "top_differences": rows,
        },
    )


def _fmt_c(z: complex) -> str:
    z = complex(z)
    re, im = round(z.real, 6) + 0.0, round(z.imag, 6) + 0.0
    if im == 0:
        return f"{re:g}"
    if re == 0:
        return f"{im:g}j"
    return f"{re:g}{im:+g}j"


def _permutation_finding(
    actual: np.ndarray, matches: Callable[[np.ndarray], bool], sel: Sequence[int], target: _Target, atol: float
) -> Finding | None:
    """QA102: reversal first, then every other permutation in lexicographic order."""
    k = len(sel)
    if k < 2:
        return None
    reverse = tuple(range(k - 1, -1, -1))
    found: tuple[int, ...] | None = None
    if matches(_permute(actual, reverse, k)):
        found = reverse
    elif 2 < k <= (MAX_PERMUTATION_QUBITS_MIXED if _is_density(actual) else MAX_PERMUTATION_QUBITS):
        act_p = _probabilities(actual)
        tgt_p = target.values if target.kind == "probabilities" else np.abs(target.values) ** 2
        identity = tuple(range(k))
        for perm in itertools.permutations(range(k)):
            if perm == identity or perm == reverse:
                continue
            # cheap necessary condition: probabilities must already agree
            if np.max(np.abs(_sim.permute_qubits(act_p, perm, k) - tgt_p)) > 2 * atol + 1e-9:
                continue
            if matches(_permute(actual, perm, k)):
                found = perm
                break
    if found is None:
        return None
    mapping = {int(sel[i]): int(sel[found[i]]) for i in range(k) if found[i] != i}
    if found == reverse:
        message = "The state matches the target with the qubit order reversed (endianness)."
        hint = (
            "Qiskit is little-endian: qubit 0 is the rightmost bit of a bitstring and the least-significant "
            "bit of a statevector index. Reverse the bit order of the target, or apply circuit.reverse_bits()."
        )
        kind = "reversed"
    else:
        moves = ", ".join(f"{a}->{b}" for a, b in mapping.items())
        message = f"The state matches the target after relabelling qubits ({moves})."
        hint = (
            f"What the target expects on qubit b is prepared on qubit a for each a->b in: {moves}. "
            "Swap those qubit indices in the circuit (or in the target)."
        )
        kind = "permutation"
    return Finding(
        "QA102",
        message,
        hint=hint,
        data={
            "kind": kind,
            "permutation": list(found),
            "circuit_qubit_to_target_qubit": mapping,
            "convention": "permutation[i] = j: the i-th compared qubit holds what the target expects on the j-th",
        },
    )


def _relative_phase_finding(actual: np.ndarray, target: _Target, k: int) -> Finding:
    """QA105 data: per-basis-state phases, aligned on the target's largest amplitude."""
    data: dict[str, Any] = {}
    example = ""
    if not _is_density(actual):
        t = target.values
        ref = _sim.top_indices(np.abs(t), 1)[0]
        rel_t = t * np.exp(-1j * np.angle(t[ref]))
        rel_a = actual * np.exp(-1j * np.angle(actual[ref]))
        rows = []
        for i in _sim.top_indices(np.abs(rel_a - rel_t), TOP_K):
            if abs(rel_a[i] - rel_t[i]) <= 1e-9:
                continue
            rows.append(
                {
                    "basis": bitstring(i, k),
                    "expected_phase": float(np.angle(rel_t[i])),
                    "actual_phase": float(np.angle(rel_a[i])),
                }
            )
        data = {"reference_basis": bitstring(ref, k), "phases_radians": rows}
        if rows:
            r = rows[0]
            example = (
                f" For example |{r['basis']}>: expected phase {r['expected_phase']:.4g} rad, "
                f"got {r['actual_phase']:.4g} rad (relative to |{data['reference_basis']}>)."
            )
    return Finding(
        "QA105",
        "All measurement probabilities match the target, but the relative phases differ." + example,
        hint="Look for a wrong or missing phase-type gate (Z, S, T, RZ, P, CZ, controlled-phase) "
        "or a rotation angle with the wrong sign.",
        data=data or None,
    )


def _correction_finding(
    prepared: Prepared,
    logical: int,
    actual: np.ndarray,
    reduce: Callable[[np.ndarray], np.ndarray],
    matches: Callable[[np.ndarray], bool],
    sel: Sequence[int],
) -> Finding | None:
    """QA106: one gate at the end (qubit ascending, gate order x,y,z,h,s,sdg,t,tdg),
    then one H or X at the start (qubit ascending)."""
    k = len(sel)
    found: list[dict[str, Any]] = []
    for pos in range(k):
        for name, gate in SINGLE_QUBIT_GATES.items():
            if matches(_apply_gate(actual, gate, pos, k)):
                found.append({"gate": name, "qubit": int(sel[pos]), "position": "end"})
    n = prepared.num_qubits  # simulated wires; start gates are only tried on the logical qubits
    for qubit in range(logical):
        if qubit in prepared.reset_qubits:
            continue  # the circuit's own reset/initialize would undo a gate placed before it
        for name in ("h", "x"):
            start = np.zeros(2**n, dtype=complex)
            start[0] = 1.0
            start = _sim.apply_matrix(start, SINGLE_QUBIT_GATES[name], [qubit], n)
            state = _sim.simulate(prepared, initial=start)
            if isinstance(state, np.ndarray) and matches(reduce(state)):
                found.append({"gate": name, "qubit": qubit, "position": "start"})
    if not found:
        return None
    first = found[0]
    where = "at the end of" if first["position"] == "end" else "at the start of"
    return Finding(
        "QA106",
        f"The state matches the target after applying {first['gate'].upper()} on qubit {first['qubit']} "
        f"{where} the circuit.",
        hint=f"A single {first['gate'].upper()} gate on qubit {first['qubit']} is probably missing or extra "
        f"{'near the end' if first['position'] == 'end' else 'near the start'} of the circuit.",
        data={"gate": first["gate"], "qubit": first["qubit"], "position": first["position"], "all_matches": found},
    )


def _parse_qubits(
    qubits: Sequence[int] | None, n: int, physical: int, layout_info: dict[str, Any] | None
) -> list[int] | CheckResult:
    """Validate ``qubits=`` against the ``n`` (logical) qubits; all qubits when None."""
    if qubits is None:
        return list(range(n))
    try:
        sel = [int(q) for q in qubits]
        if any(isinstance(q, bool) or int(q) != q for q in qubits):
            raise ValueError
    except (TypeError, ValueError):
        return input_error(TOOL, f"qubits must be a list of qubit indices, got {qubits!r}")
    if not sel or len(set(sel)) != len(sel) or min(sel) < 0 or max(sel) >= n:
        hint = f"The circuit has {n} qubit(s)."
        if layout_info is not None and layout_info["applied"] and n < physical:
            hint = (
                f"The transpiled circuit has {physical} physical qubits, but its layout was undone, so qubits "
                f"are the {n} qubit(s) of the original circuit. Pass apply_layout=False to address physical qubits."
            )
        return input_error(TOOL, f"qubits={sel} is not a non-empty list of distinct indices in 0..{n - 1}", hint=hint)
    return sel


# --------------------------------------------------------------------------- entry point


def assert_state(
    circuit: QuantumCircuit,
    target: Any,
    *,
    atol: float = 1e-6,
    up_to_global_phase: bool = True,
    qubits: Sequence[int] | None = None,
    apply_layout: bool = True,
    per_outcome: bool | None = None,
    clbits: Sequence[int] | None = None,
    engine: str = "auto",
    certificate: Any = False,
    bindings: Any = None,
) -> CheckResult:
    """Check that ``circuit`` prepares ``target`` from |0...0>.

    ``bindings`` (a ``{parameter or name: number}`` dict, or a list of them: one
    check per dict and an aggregate verdict) binds the parameters of a
    parameterised circuit, and of a target circuit, first; see
    :mod:`qassert.core._params`.

    ``target`` is a statevector (array-like or ``Statevector``, little-endian), a
    ``{bitstring: probability}`` dict (probabilities only), a ``QuantumCircuit``
    or a named state (see ``NAMED_STATES``). ``qubits`` restricts the check to a
    subset; the target then describes only those qubits, ``qubits[0]`` being its
    qubit 0. ``apply_layout`` (default True) maps a transpiled circuit (and a
    transpiled target circuit) back to the original circuit's qubits first;
    ancillas must then end in |0>. See the module docstring for the exact pass
    criterion.

    Dynamic circuits (mid-circuit measurement, reset, classical control) are
    simulated exactly over all measurement outcomes; see
    :mod:`qassert.core._dynstate`. ``per_outcome`` (default: True) requires a
    state target to hold for every classical outcome and not only on average.
    ``clbits`` compares a ``{bitstring: probability}`` target with the
    distribution of those classical bits (final measurements included) instead
    of a quantum state; on a dynamic circuit with classical bits a dict target
    without ``qubits`` means all classical bits.

    ``engine`` chooses what does the simulation: ``"auto"`` (default; the
    strongest guarantee that supports the input, and a proof engine where the
    engine it took does not decide), an engine name such as
    ``"statevector"`` or ``"stabilizer"`` (verdict "error" with QA906 when it
    cannot handle the input), a proof engine (``"tableau"`` for Clifford
    circuits of any width, ``"interval"`` for any gates up to 16 qubits: a
    proven pass or fail, or "inconclusive"), or ``"cross-check"`` (two
    independent engines must agree). ``details.engine`` records what ran. See
    :mod:`qassert.engines`.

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

    (circuit, target), rejected = convert_args(TOOL, circuit, target)  # Cirq / PennyLane inputs, before bindings
    if rejected is not None:
        return _session.no_engine(rejected, "a Cirq / PennyLane input could not be converted to a Qiskit circuit")

    if bindings is not None:
        from qassert.core import _params

        if certificate not in (False, None):
            return _session.no_engine(
                input_error(TOOL, "certificate cannot be combined with bindings",
                            hint="Bind the parameters with circuit.assign_parameters({...}) and ask for the "
                                 "certificate of that circuit."),
                "the certificate argument was rejected",
            )
        target_is_circuit = isinstance(target, QuantumCircuit)

        def plain(bound: Any, *bound_target: Any) -> CheckResult:
            return assert_state(
                bound, bound_target[0] if bound_target else target, atol=atol,
                up_to_global_phase=up_to_global_phase, qubits=qubits, apply_layout=apply_layout,
                per_outcome=per_outcome, clbits=clbits, engine=engine,
            )

        return _params.with_bindings(
            TOOL, plain, [circuit, target] if target_is_circuit else [circuit], bindings, ["circuit", "target"]
        )
    try:
        request = _certificate.parse_request(certificate)
    except ValueError as exc:
        return _session.no_engine(input_error(TOOL, str(exc)), "the certificate argument was rejected")
    collector = None if request is None else _certificate.Collector(request)
    result = _session.run(
        TOOL,
        engine,
        lambda session: _assert_state(
            circuit,
            target,
            atol=atol,
            up_to_global_phase=up_to_global_phase,
            qubits=qubits,
            apply_layout=apply_layout,
            per_outcome=per_outcome,
            clbits=clbits,
            session=session,
            certificate=collector,
        ),
    )
    if collector is None:
        return result
    if _certificate.retry_without_exact(request, engine, result):
        return assert_state(
            circuit, target, atol=atol, up_to_global_phase=up_to_global_phase, qubits=qubits,
            apply_layout=apply_layout, per_outcome=per_outcome, clbits=clbits,
            certificate=_certificate.without_fallback(request),
        )

    def fallback(verdict: str, rewrite: bool = True) -> Any:  # (no state claim has a rewrite proof)
        from qassert.core import _cert11

        if per_outcome is not None or clbits is not None:
            raise _cert11.Declined("the check is about measurement outcomes of a dynamic circuit")
        return _cert11.state(
            circuit, target, atol=float(atol), up_to_global_phase=bool(up_to_global_phase), qubits=qubits,
            verdict=verdict, result=result, sources=request.sources,
        )

    return _certificate.finish(result, collector, fallback)


def _assert_state(
    circuit: QuantumCircuit,
    target: Any,
    *,
    atol: float,
    up_to_global_phase: bool,
    qubits: Sequence[int] | None,
    apply_layout: bool,
    per_outcome: bool | None,
    clbits: Sequence[int] | None,
    session: _session.Session,
    certificate: Any = None,
) -> CheckResult:
    """The check behind :func:`assert_state`; ``session`` selects the engine.

    With an engine that simulates in exact arithmetic (operation ``exact_state``) the dense
    comparison below runs on the exact state converted to floats, and the same criterion is then
    decided again in exact arithmetic (:mod:`qassert.core._exactcheck`).
    """
    exact: dict[str, Any] = {}
    context: dict[str, Any] = {"certificate": certificate}
    result = _assert_state_dense(
        circuit,
        target,
        atol=atol,
        up_to_global_phase=up_to_global_phase,
        qubits=qubits,
        apply_layout=apply_layout,
        per_outcome=per_outcome,
        clbits=clbits,
        session=session,
        exact=exact,
        context=context,
    )
    if not exact:
        if (result.verdict == "inconclusive" and context.get("claim") is not None and not session.forced
                and not context.get("proof_tried")):
            # no engine decided: a proof of the claim, when a proof engine can give one cheaply
            saved = session.snapshot()
            proved = _prove_state(context, session.select(context["strategies"], only=_engines.STATE_PROOF),
                                  session, rescue=True)
            if proved is not None:
                return proved
            session.restore(saved)
        return result
    from qassert.core import _exactcheck

    x, choice = exact["state"], exact["choice"]
    notes = _exactcheck.labelled(x, "circuit")
    order = x.order
    decision: str | None = None
    reason: str | None = None
    source: str | None = None
    tgt = None
    if result.verdict in ("pass", "fail"):
        try:
            tgt = _exactcheck.exact_target(target, len(exact["sel"]), choice, apply_layout)
            source = tgt.source
            notes += tgt.interpretations
            if tgt.state is not None:
                order = max(order, tgt.state.order)
            decision = _exactcheck.decide_state(x, exact["n"], exact["sel"], tgt, float(atol), bool(up_to_global_phase))
        except _exactcheck.Undecided as exc:
            reason = exc.reason
        except ArithmeticError as exc:  # the sign of an exact number was not found within the precision limit
            reason = str(exc)
        except (_session.EngineFailure, _engines.EngineUnsupported):
            raise
        except Exception as exc:  # noqa: BLE001 - a fault in the exact decision must not escape as a traceback
            raise _session.EngineFailure(choice.name, "the exact decision", exc) from exc
    block = _exactcheck.record(order, notes, target=source)
    measured = [session._evidence.get("distance"), result.metrics.get("trace_distance"), exact.get("leak")]
    result = _exactcheck.combine(
        result, decision, reason, block, session, what="state", mismatch_code="QA101",
        margin=_exactcheck.at_margin(float(atol), measured),
    )
    if result.confidence != "proven" or block.get("decision") != "exact_arithmetic" or tgt is None:
        return result
    # ---- proven: is the same verdict proven for the circuit with its float angles? (and the certificate)
    assert decision is not None
    n, sel = exact["n"], exact["sel"]
    lowerings = [(x.lowering, 1)]
    if tgt.from_circuit:
        assert tgt.state is not None
        lowerings.append((tgt.state.lowering, 2))  # the normalised target moves by at most twice its shift
    try:
        block["float_circuit"] = scope = _exactcheck.float_circuit(
            lowerings, decision, float(atol),
            lambda tolerance: _exactcheck.decide_state(
                x, n, sel, tgt, float(atol), bool(up_to_global_phase), tolerance=tolerance
            ),
        )
        if certificate is not None:
            from qassert import certificate as _certificate

            try:
                certificate.offer(result, _certificate.state_certificate(
                    state=x, logical_qubits=n, qubits=sel, target=tgt, atol=float(atol),
                    up_to_global_phase=bool(up_to_global_phase), verdict=decision,
                    scope="float" if scope.get("holds") else "interpreted",
                    engine=choice.engine, details=result.details, result=result,
                    sources=certificate.request.sources,
                ))
            except _certificate.NoCertificate as exc:
                certificate.offer(result, str(exc))
            except Exception as exc:  # noqa: BLE001 - the verdict is proven without its certificate
                certificate.offer(
                    result, f"internal error while building the certificate ({type(exc).__name__}: {exc})"[:500]
                )
    except (_session.EngineFailure, _engines.EngineUnsupported):
        raise
    except Exception as exc:  # noqa: BLE001 - a fault here must not escape as a traceback
        raise _session.EngineFailure(choice.name, "the float-circuit bound", exc) from exc
    return result


def _assert_state_dense(
    circuit: QuantumCircuit,
    target: Any,
    *,
    atol: float,
    up_to_global_phase: bool,
    qubits: Sequence[int] | None,
    apply_layout: bool,
    per_outcome: bool | None,
    clbits: Sequence[int] | None,
    session: _session.Session,
    exact: dict[str, Any],
    context: dict[str, Any] | None = None,
) -> CheckResult:
    """The dense comparison. When the selected engine is an exact one, ``exact`` receives its state.
    ``context`` receives what a proof engine needs to decide the same claim (:func:`_prove_state`)."""
    context = {} if context is None else context
    if isinstance(atol, bool) or not isinstance(atol, numbers.Real) or not math.isfinite(atol) or atol <= 0:
        return input_error(TOOL, f"atol must be a positive finite number, got {atol!r}")
    atol = float(atol)
    if per_outcome is not None and not isinstance(per_outcome, (bool, np.bool_)):
        return input_error(TOOL, f"per_outcome must be True, False or None, got {per_outcome!r}")
    try:
        prepared = _sim.prepare(circuit)
    except CircuitInputError as exc:
        return input_error(TOOL, exc.message, exc.hint)
    if prepared.num_qubits == 0:
        return input_error(TOOL, "circuit has no qubits")

    def dynamic() -> CheckResult:
        from qassert.core import _dynstate

        return _dynstate.check(
            circuit,
            target,
            atol=atol,
            up_to_global_phase=up_to_global_phase,
            qubits=qubits,
            apply_layout=apply_layout,
            per_outcome=per_outcome,
            clbits=clbits,
            session=session,
        )

    if prepared.unsupported is not None or clbits is not None:
        return dynamic()

    # Undo a transpiler layout: afterwards qubits 0..n-1 are the original (logical) qubits and
    # the remaining wires are ancillas. Ancillas no gate touches are trivially |0> and dropped.
    physical = prepared.num_qubits
    n = physical
    has_layout = getattr(circuit, "layout", None) is not None
    layout_info: dict[str, Any] | None = None
    if has_layout and apply_layout:
        try:
            prepared = _sim.to_virtual_order(circuit, prepared)
        except CircuitInputError as exc:
            return input_error(TOOL, exc.message, exc.hint)
        n = prepared.logical_qubits if prepared.logical_qubits is not None else physical
        used = _sim.touched_qubits(prepared)
        keep = list(range(n)) + [w for w in range(n, physical) if w in used]
        if len(keep) < physical:
            prepared = _sim.restrict_qubits(prepared, keep)
        layout = circuit.layout
        layout_info = {
            "applied": True,
            "logical_qubits": n,
            "physical_qubits": physical,
            "ancillas": physical - n,
            "ancillas_used_by_gates": prepared.num_qubits - n,
            "initial_physical_qubit_of_logical": list(layout.initial_index_layout(filter_ancillas=True)),
            "final_physical_qubit_of_logical": list(layout.final_index_layout(filter_ancillas=True)),
            "note": LAYOUT_APPLIED_NOTE,
        }
    elif has_layout:
        layout_info = {"applied": False, "physical_qubits": physical, "note": LAYOUT_NOTE}
    total = prepared.num_qubits  # simulated wires: n compared-from qubits plus used ancillas

    parsed = _parse_qubits(qubits, n, physical, layout_info)
    if isinstance(parsed, CheckResult):
        return parsed
    sel = parsed
    k = len(sel)
    is_subset = k < n

    details: dict[str, Any] = {
        "bit_order": BIT_ORDER_NOTE,
        "qubits": sel,
        "up_to_global_phase": bool(up_to_global_phase),
        "atol": float(atol),
        "measurements_stripped": prepared.stripped_measurements,
    }
    if qubits is not None:
        details["qubit_order"] = "qubits[0] is qubit 0 (rightmost bit) of the compared state"
    if layout_info is not None:
        details["layout"] = layout_info
        details["layout_note"] = layout_info["note"]
    info: list[Finding] = []
    if prepared.stripped_measurements:
        info.append(
            Finding(
                "QA103",
                f"{prepared.stripped_measurements} final measurement(s) were removed; "
                "the state just before measurement was compared.",
                severity="info",
            )
        )

    # ---- engine: a dense statevector when one fits, else a stabilizer state, else a query state (MPS).
    # An exact-arithmetic state comes first for the engines that provide one; `auto` only considers
    # them when they ask for it (Capability.auto_min_qubits), so by default it starts at the dense one.
    strategies = [
        Strategy(_engines.EXACT_STATE, (prepared,), auto_max_qubits=AUTO_EXACT_QUBITS),
        Strategy(_engines.STATEVECTOR, (prepared,)),
        Strategy(_engines.STABILIZER_STATE, (prepared,)),
        Strategy(_engines.QUERY_STATE, (prepared,)),
    ]
    if layout_info is None and isinstance(target, (str, dict, QuantumCircuit)):
        # a proof of the claim about the circuit as given (the qucert 1.1 proof methods). It is the last
        # strategy: `auto` comes to it when no engine above supports the input, and again when the engine
        # it chose did not decide (see _assert_state)
        claim = _engines.StateClaim(circuit, target, None if qubits is None else tuple(sel), bool(up_to_global_phase),
                                    within_auto_cost=session.mode != "forced")
        strategies.append(Strategy(_engines.STATE_PROOF, (claim,)))
        context.update(claim=claim, strategies=strategies, n=n, sel=sel, atol=atol, details=details, info=info,
                       apply_layout=apply_layout, subset=qubits is not None, prepared=prepared)
        if session.forced and _offers_state_proof(session.requested):
            # a forced proof engine: a bad target is an input error, as with any engine, not a refusal
            try:
                _validate_proof_target(target, k, atol, apply_layout)
            except _TargetError as exc:
                return input_error(TOOL, exc.message, exc.hint)
    choice = session.select(strategies)
    # A wide Clifford circuit that `auto` would hand to an external dense engine (Aer, above the built-in
    # width): the exact stabilizer comparison first, which needs no floating-point state. Only its pass
    # or fail is kept; when it cannot decide (global phase asked for, a statevector or non-stabilizer
    # target, ...), the dense engine runs as before.
    if (
        session.mode == _session.AUTO and choice is not None and choice.operation == _engines.STATEVECTOR
        and total > MAX_STATEVECTOR_QUBITS
    ):
        dense = choice.name
        stabilizer = session.select([Strategy(_engines.STABILIZER_STATE, (prepared,))])
        if stabilizer is not None:
            early = _stabilizer_check(
                prepared, n, target, sel, atol, up_to_global_phase, dict(details), list(info), apply_layout,
                engine=stabilizer.engine,
            )
            if early.verdict in ("pass", "fail"):
                session.reason += f" (a Clifford circuit above {MAX_STATEVECTOR_QUBITS} qubits: tried before '{dense}')"
                return early
        choice = session.select(strategies)
    if choice is not None and choice.operation == _engines.STATE_PROOF:
        context["proof_tried"] = True
        proved = _prove_state(context, choice, session)
        if proved is not None:
            return proved
        choice = None  # no proof engine decided: reported as "no engine supports this circuit" below
    if choice is not None and choice.operation == _engines.QUERY_STATE:
        return _query_state_check(
            prepared, n, target, sel, qubits is not None, atol, up_to_global_phase, details, info, apply_layout,
            choice, session,
        )
    if choice is None or choice.operation == _engines.STABILIZER_STATE:
        return _stabilizer_check(
            prepared, n, target, sel, atol, up_to_global_phase, details, info, apply_layout,
            engine=None if choice is None else choice.engine,
        )

    try:
        tgt = _resolve_target(target, k, n, atol, apply_layout)
    except _TargetError as exc:
        return input_error(TOOL, exc.message, exc.hint)
    if tgt.renormalised is not None:
        info.append(tgt.renormalised)
    if is_subset and k > MAX_SUBSET_QUBITS:
        return CheckResult(
            TOOL,
            "inconclusive",
            f"Subset of {k} qubits is too large for a reduced-density-matrix comparison.",
            confidence="none",
            metrics={"num_qubits": n, "num_qubits_compared": k},
            findings=[
                Finding(
                    "QA902",
                    f"Reduced states are compared exactly for subsets of at most {MAX_SUBSET_QUBITS} qubits.",
                    severity="warning",
                    hint="Check fewer qubits at a time, or all qubits at once.",
                )
            ]
            + info,
            details=details,
        )

    try:
        if choice.operation == _engines.EXACT_STATE:
            from qassert.core import _exactcheck

            exact_state = _exactcheck.exact_state(choice, prepared, "the circuit")
            raw = exact_state.to_dense()
            exact.update(state=exact_state, choice=choice, n=n, sel=sel)
        else:
            raw = choice.engine.statevector(prepared)
        state, error_bound = _engines.unwrap(raw)
        if choice.guarantee == "bounded" and not isinstance(raw, _engines.Bounded):
            error_bound = None  # an approximate engine that reports no bound cannot back a verdict
    except _engines.EngineUnsupported as exc:
        if choice.guarantee == "bounded" and not isinstance(exc.detail, _sim.Unsupported):
            # an approximate engine gave up (e.g. its error bound grew too large): nothing is decided,
            # and the circuit is not a dynamic one
            message = f"Engine '{choice.name}' could not simulate the circuit: {exc}."
            return CheckResult(
                TOOL,
                "inconclusive",
                message,
                confidence="none",
                metrics={"num_qubits": n, "num_qubits_compared": k},
                findings=[
                    Finding(
                        "QA902",
                        message,
                        severity="warning",
                        hint="Use engine='auto' (an exact engine at this width), or raise the engine's accuracy "
                        "(for 'mps': QASSERT_MPS_MAX_BOND).",
                    )
                ]
                + info,
                details=details,
            )
        return dynamic()  # e.g. a composite instruction that resets or measures inside

    leak_norm = 0.0
    if total > n:
        # Ancillas are the high bits: the part of the state with every ancilla in |0> is state[:2**n].
        leak = float(np.sum(np.abs(state[2**n :]) ** 2))
        leak_norm = math.sqrt(leak)
        if exact:
            exact["leak"] = leak_norm
        if leak_norm > atol:
            session.evidence(atol=atol, distance=leak_norm, error_bound=error_bound)
            return _ancilla_failure(state, n, total, leak, atol, k, details, info)

    def reduce(full: np.ndarray) -> np.ndarray:
        logical = full[: 2**n] if total > n else full  # projection onto ancillas = |0...0>
        if is_subset:
            return _sim.reduced_density(logical, sel, n)
        return _sim.select_qubits(logical, sel, n)[:, 0]

    def compare(candidate: np.ndarray) -> _Comparison:
        return _compare(candidate, tgt, atol, up_to_global_phase)

    projector = np.outer(tgt.values, tgt.values.conj()) if is_subset and tgt.kind == "state" else None

    def matches(candidate: np.ndarray) -> bool:
        # cheap necessary condition before the eigenvalue computation: entries differ by at most 2 * distance
        if projector is not None and float(np.max(np.abs(candidate - projector))) > 2 * atol:
            return False
        return compare(candidate).match

    actual = reduce(state)
    cmp = compare(actual)
    # Every criterion above is 1-Lipschitz in the 2-norm of the state, so the engine's bound carries
    # over. A pass asserts two things, that the ancillas end in |0> and that the state matches: both
    # distances must clear atol by the bound, so the larger one is the evidence of a pass.
    session.evidence(
        atol=atol, distance=max(cmp.distance, leak_norm) if cmp.match else cmp.distance, error_bound=error_bound
    )
    if tgt.kind == "probabilities":
        details["compared"] = "probabilities"
    elif is_subset:
        details["compared"] = "reduced_density_matrix"
    else:
        details["compared"] = "statevector"
    details["method"] = "statevector"
    details["target"] = tgt.description
    if abs(tgt.norm - 1.0) > NORM_NOISE:
        details["target_renormalised_from"] = tgt.norm
    if cmp.phase is not None:
        details["global_phase_radians"] = cmp.phase
    if details["compared"] != "statevector" and not up_to_global_phase:
        details["note"] = "A global phase is not observable in this comparison; up_to_global_phase has no effect."
    metrics = {
        "fidelity": cmp.fidelity,
        "trace_distance": cmp.trace_distance,
        "num_qubits": n,
        "num_qubits_compared": k,
    }
    if layout_info is not None and layout_info["applied"]:
        metrics["num_qubits_physical"] = physical
    what = "probabilities" if tgt.kind == "probabilities" else "state"
    verb_ok, verb_bad = ("match", "do not match") if tgt.kind == "probabilities" else ("matches", "does not match")
    scope = f" on qubits {sel}" if qubits is not None else ""

    if cmp.match:
        return CheckResult(
            TOOL,
            "pass",
            f"The circuit's {what}{scope} {verb_ok} the target (fidelity {fmt(cmp.fidelity)}).",
            metrics=metrics,
            findings=info,
            details=details,
        )

    findings = [_mismatch_finding(actual, tgt, cmp, k, up_to_global_phase)]
    if layout_info is not None:
        first = findings[0]
        first.hint = (first.hint + " " if first.hint else "") + layout_info["note"]
    perm = _permutation_finding(actual, matches, sel, tgt, atol)
    if perm is not None:
        findings.append(perm)
    # (cmp.phase is None when the state is orthogonal to the target: with atol >= 1 that still "matches"
    # up to a phase, but there is no phase to report)
    phase_only = (
        tgt.kind == "state" and not _is_density(actual) and not up_to_global_phase and cmp.phase_free_match
        and cmp.phase is not None
    )
    if phase_only:
        findings.append(
            Finding(
                "QA104",
                f"The state equals the target up to a global phase of {fmt(cmp.phase)} rad.",
                hint="A global phase is not physically observable. Pass up_to_global_phase=True to ignore it, "
                "or fix the phase (e.g. circuit.global_phase).",
                data={"global_phase_radians": cmp.phase},
            )
        )
    if tgt.kind == "state" and not phase_only:
        tgt_p = np.abs(tgt.values) ** 2
        if 0.5 * float(np.sum(np.abs(_probabilities(actual) - tgt_p))) <= atol:
            phase_finding = _relative_phase_finding(actual, tgt, k)
            if prepared.stripped_measurements:
                phase_finding.hint = (phase_finding.hint or "") + (
                    " The circuit ends in measurements: if it was transpiled, the transpiler may have removed "
                    "diagonal gates in front of them, which changes phases but no measurement probability. "
                    "Compare probabilities (a {bitstring: probability} target) if only the measured "
                    "distribution matters."
                )
            findings.append(phase_finding)
    if k <= MAX_CORRECTION_QUBITS and total <= MAX_CORRECTION_QUBITS and not phase_only:
        fix = _correction_finding(prepared, n, actual, reduce, matches, sel)
        if fix is not None:
            findings.append(fix)
    extra = [f.code for f in findings[1:]]
    summary = f"The circuit's {what}{scope} {verb_bad} the target (fidelity {fmt(cmp.fidelity)})"
    summary += f"; likely cause: {findings[1].message}" if extra else "."
    return CheckResult(TOOL, "fail", summary, metrics=metrics, findings=findings + info, details=details)


def _offers_state_proof(name: str) -> bool:
    from qassert.engines import registry

    try:
        return registry.get(name).supports(_engines.STATE_PROOF)
    except registry.EngineNotFound:
        return False


def _validate_proof_target(target: Any, k: int, atol: float, apply_layout: bool,
                           notes: list[Finding] | None = None) -> tuple[str, str]:
    """Validate the target of a claim for a proof engine the way the other paths validate it (raises
    ``_TargetError``); returns ``(what is compared, description of the target)``."""
    if isinstance(target, dict):
        _parse_probabilities(target, k, atol, notes)
        return "probabilities", "probability distribution"
    if isinstance(target, str):
        _named_circuit(target.strip().lower(), k)
        return "state", f"named state '{target.strip().lower()}' on {k} qubit(s)"
    _target_prepared(target, k, apply_layout)
    return "state", "output state of the target circuit"


#: A proved verdict is contradicted by the dense simulation when the distance it measures lies on the other
#: side of atol by more than this (plus the bound on the shift of the angles the proof was made with).
PROOF_TRIPWIRE = 1e-9
#: The dense simulation next to a proof is run when it costs at most this (in amplitude updates: a fraction
#: of a second), or at most the estimate of the proof itself.
PROOF_TRIPWIRE_COST = float(2**26)


def _proof_tripwire(context: dict[str, Any], choice: Any, outcome: Any) -> dict[str, Any]:
    """The dense simulation of a claim that a proof engine has decided, as a tripwire (it never decides).

    Up to ``_sim.MAX_STATEVECTOR_QUBITS`` qubits the circuit is simulated with the built-in dense kernel and
    the check's own distance is measured; a proved verdict that this distance contradicts by more than float
    rounding explains is an engine fault (:class:`EngineFailure`: verdict "error", QA906), as for a proved
    equivalence (``equiv._proof_check``). Returns what is recorded as ``details.dense_check``. The simulation
    is left out when it would cost more than ``PROOF_TRIPWIRE_COST`` and more than the proof.
    """
    prepared, n, sel, atol = context["prepared"], context["n"], context["sel"], context["atol"]
    claim = context["claim"]
    k = len(sel)
    is_subset = k < n

    def skipped(reason: str) -> dict[str, Any]:
        return {"simulated": False, "reason": reason}

    if prepared.num_qubits != n or n > _sim.MAX_STATEVECTOR_QUBITS:
        return skipped(f"more than {_sim.MAX_STATEVECTOR_QUBITS} qubits")
    if is_subset and k > MAX_SUBSET_QUBITS:
        return skipped(f"a reduced state on more than {MAX_SUBSET_QUBITS} qubits")
    cost = (len(prepared.ops) + 1) * 2.0**n
    if cost > max(PROOF_TRIPWIRE_COST, float(getattr(choice.candidate, "cost", 0.0) or 0.0)):
        return skipped("the dense simulation would cost more than the proof")
    try:
        tgt = _resolve_target(claim.target, k, n, atol, context["apply_layout"])
    except _TargetError:
        return skipped("the target has no dense form")
    if tgt.renormalised is not None:
        return skipped("the dense comparison would renormalise the target")
    state = _sim.simulate(prepared)
    if isinstance(state, Unsupported):
        return skipped("the built-in dense kernel does not simulate the circuit")
    actual = _sim.reduced_density(state, sel, n) if is_subset else _sim.select_qubits(state, sel, n)[:, 0]
    distance = _compare(actual, tgt, atol, claim.up_to_global_phase).distance
    shift = float((outcome.details or {}).get("angle_shift_bound", 0.0) or 0.0)
    margin = PROOF_TRIPWIRE + 4 * shift
    if (outcome.verdict == "pass" and distance > atol + margin) or (
            outcome.verdict == "fail" and distance < atol - margin):
        raise _session.EngineFailure(choice.name, "prove_state", RuntimeError(
            f"its proof of a {outcome.verdict} is contradicted by the dense simulation of the circuit (distance "
            f"{distance!r} from the target, atol {atol!r})"))
    return {"simulated": True, "distance": distance, "kernel": "qassert-dense"}


def _prove_state(context: dict[str, Any], choice: Any, session: _session.Session, rescue: bool = False
                 ) -> CheckResult | None:
    """The claim decided by a proof engine (operation ``state_proof``): the result, or None when no proof
    engine decided it. Engines that do not decide are followed by the next one (``Session.retry``); a forced
    engine that does not decide gives "inconclusive". ``rescue``: another engine has run already and did
    not decide; then nothing but a decision is reported."""
    claim, strategies = context["claim"], context["strategies"]
    n, sel, atol = context["n"], context["sel"], context["atol"]
    k = len(sel)
    target = claim.target
    info = list(context["info"])
    # the target, validated the way the other paths validate it
    try:
        compared, description = _validate_proof_target(target, k, atol, context["apply_layout"], info)
    except _TargetError as exc:
        return None if rescue else input_error(TOOL, exc.message, exc.hint)
    metrics: dict[str, Any] = {"num_qubits": n, "num_qubits_compared": k}
    while choice is not None and choice.operation == _engines.STATE_PROOF:
        name = choice.name
        try:
            outcome = choice.engine.prove_state(claim, atol=atol)
            if not isinstance(outcome, _engines.ProofOutcome):
                raise _session.EngineFailure(name, "prove_state", TypeError(f"returned {outcome!r}, not a ProofOutcome"))
            reason = outcome.reason or "its method does not settle this claim"
        except _engines.EngineUnsupported as exc:
            outcome, reason = None, f"it cannot take this claim ({exc})"
        if outcome is not None and outcome.verdict is not None:
            details = dict(context["details"])
            details["dense_check"] = _proof_tripwire(context, choice, outcome)
            details["method"] = name
            details["compared"] = compared
            details["target"] = description
            details["proof"] = dict(outcome.details or {"evidence": outcome.evidence, "scope": outcome.scope})
            what = "probabilities" if compared == "probabilities" else "state"
            scope = f" on qubits {sel}" if context["subset"] else ""
            label = f"proof by {outcome.evidence}, engine '{name}'"
            if outcome.verdict == "pass":
                verb = "match" if what == "probabilities" else "matches"
                result = CheckResult(
                    TOOL, "pass", f"The circuit's {what}{scope} {verb} the target ({label}).", confidence="proven",
                    metrics=metrics, findings=info, details=details,
                )
            else:
                verb = "do not match" if what == "probabilities" else "does not match"
                message = f"The circuit's {what}{scope} {verb} the target ({label})."
                finding = Finding(
                    "QA101",
                    ("Probabilities differ from the target" if what == "probabilities"
                     else "State does not match the target") + f" by more than atol = {atol:g} ({label}).",
                    hint="The proof decides the verdict; for the amplitudes or stabilizers that differ, check a "
                    "smaller instance with engine='auto'.",
                    data={"compared": compared, "proof": details["proof"]},
                )
                result = CheckResult(
                    TOOL, "fail", message, confidence="proven", metrics=metrics, findings=[finding] + info,
                    details=details,
                )
            collector = context.get("certificate")
            if collector is not None:
                from qassert.core.equiv import _offer_proof_certificate

                _offer_proof_certificate(collector, result, outcome)
            return result
        following = session.retry(strategies, reason, only=_engines.STATE_PROOF)
        if following is None and session.forced:
            details = dict(context["details"])
            details["method"] = name
            return _session.undecided_result(TOOL, name, reason, metrics, details, info)
        choice = following
    return None


def _ancilla_failure(
    state: np.ndarray,
    n: int,
    total: int,
    leak: float,
    atol: float,
    k: int,
    details: dict[str, Any],
    info: list[Finding],
) -> CheckResult:
    """QA108: transpiler ancillas (wires n..total-1) do not end in |0>."""
    layout = details["layout"]
    used_wires = list(range(n, total))
    rows = []
    for wire in used_wires:
        p1 = float(np.real(_sim.reduced_density(state, [wire], total)[1, 1]))
        rows.append({"ancilla": wire - n, "p1": p1})
    worst = max(rows, key=lambda r: (round(r["p1"], 12), -r["ancilla"]))
    message = (
        f"The transpiled circuit does not return its ancilla qubits to |0>: with probability {fmt(leak)} "
        f"at least one ancilla is measured as 1 (allowed: atol**2 = {atol * atol:g})."
    )
    return CheckResult(
        TOOL,
        "fail",
        message,
        metrics={
            "num_qubits": n,
            "num_qubits_compared": k,
            "num_qubits_physical": layout["physical_qubits"],
            "ancilla_leakage": leak,
        },
        findings=[
            Finding(
                "QA108",
                message,
                hint="The circuit's layout says only the original qubits carry the state, yet gates leave population "
                "(or entanglement) on an ancilla. The layout does not belong to this circuit, or gates were added "
                "on ancilla qubits after transpiling. Pass apply_layout=False to compare the physical qubits as "
                "they are.",
                data={
                    "ancilla_leakage": leak,
                    "ancillas_used_by_gates": rows,
                    "worst_ancilla": worst["ancilla"],
                    "convention": "ancilla i is the i-th ancilla in the layout's virtual-qubit order (among those "
                    "that gates act on)",
                },
            )
        ]
        + info,
        details=details,
    )


# --------------------------------------------------------------------------- query-state (MPS) path
#
# Used for unitary circuits that no dense engine can simulate and that are not Clifford circuits
# (in practice: wider than 24 qubits, with the ``mps`` engine). The engine returns the final state
# phi as a QueryState with a bound eps >= ||psi - phi||_2 on its distance to the exact state psi
# (phi need not be normalised; ||psi|| = 1). Every reported distance d comes with a bound e such
# that the exact criterion D lies in [d - e, d + e]; the verdict rule then passes only when
# d + e <= atol and fails only when d - e > atol. The derivations (|x| is the 2-norm):
#
# * Lipschitz functions. If f(v) = ||P v|| for a projector P (or any contraction), then
#   |f(psi) - f(phi)| <= ||P(psi - phi)|| <= eps.
# * Ancilla leakage: L(v) = ||(1 - P0) v||, P0 the projector onto "every ancilla in |0>":
#   |L(psi) - L(phi)| <= eps. The compared state is then P0 v (ancillas dropped), and
#   ||P0 psi - P0 phi|| <= eps, so every bound below holds with phi replaced by P0 phi.
# * State target t (normalised), all qubits, up to a global phase: D = sqrt(1 - |<t|psi>|^2)
#   = ||P_t^perp psi|| (the trace distance of two pure states). With the target itself simulated
#   as tau, ||tau - t|| <= eps_t, and tau^ = tau / ||tau||:
#       d = ||P_{tau^}^perp phi|| = ||phi - tau <tau|phi> / ||tau||^2||,
#       |D - d| <= eps + ||(P_t - P_{tau^}) phi|| <= eps + ||phi|| * eps_t / (1 - eps_t),
#   because ||P_t - P_u||_op = sqrt(1 - |<t|u>|^2) = ||P_t^perp u|| = ||P_t^perp (tau - t)|| / ||tau||
#   <= eps_t / ||tau|| and ||tau|| >= 1 - eps_t. Named targets are prepared by nearest-neighbour
#   circuits whose MPS never truncates (eps_t = 0).
# * Same, global phase included: D = ||psi - t||, d = ||phi - tau^||,
#   |D - d| <= eps + ||t - tau^|| <= eps + ||t - tau|| + (1 - ||tau||) <= eps + 2 eps_t.
# * Probability target q on qubits S: D = TV(p_psi, q) with p_v(x) = ||Pi_x v||^2. For any phi,
#   sum_x |p_psi(x) - p_phi(x)| = sum_x |a_x - b_x| (a_x + b_x)   (a_x = ||Pi_x psi||, b_x = ||Pi_x phi||)
#       <= sqrt(sum_x (a_x - b_x)^2) * sqrt(sum_x (a_x + b_x)^2)                       (Cauchy-Schwarz)
#       <= ||psi - phi|| * (||psi|| + ||phi||)                                           (Minkowski)
#   so |TV(p_psi, q) - TV(p_phi, q)| <= eps (1 + ||phi||) / 2. TV(p_phi, q) is computed exactly as
#   (sum over listed x of |p_phi(x) - q(x)| + (||phi||^2 - sum over listed x of p_phi(x))) / 2.
# Distances are computed with QueryState.difference_norm, which has no cancellation.


def _nearest_neighbour_named_circuit(name: str, k: int) -> QuantumCircuit:
    """A circuit preparing a named state whose two-qubit gates act on neighbouring qubits.

    An MPS simulates these with bond dimension <= 2 and no SWAPs (GHZ by a CX chain, W by the
    linear cascade of controlled RY and CX, which leaves every amplitude 1/sqrt(k) and positive).
    """
    if name == "ghz":
        qc = QuantumCircuit(k)
        qc.h(0)
        for i in range(k - 1):
            qc.cx(i, i + 1)
        return qc
    if name == "w" and k > 2:
        qc = QuantumCircuit(k)
        qc.x(0)
        for i in range(k - 1):
            qc.cry(2.0 * math.acos(math.sqrt(1.0 / (k - i))), i, i + 1)
            qc.cx(i + 1, i)
        return qc
    circuit = _named_circuit(name, k)
    assert circuit is not None
    return circuit


class _CheckedState:
    """Wraps an engine's QueryState: an exception or a non-finite number from one of its queries
    becomes an ``EngineFailure`` (verdict "error", QA906) instead of escaping the check."""

    def __init__(self, state: Any, engine: str) -> None:
        self._state = state
        self._engine = engine
        self.info = getattr(state, "info", None)

    def _call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        args = tuple(a._state if isinstance(a, _CheckedState) else a for a in args)
        try:
            value = getattr(self._state, method)(*args, **kwargs)
            numbers_ = value if isinstance(value, list) else [value]
            if method != "project_zero" and not all(
                isinstance(v, numbers.Number) and math.isfinite(abs(complex(v))) for v in numbers_
            ):
                raise ValueError(f"{method}() returned a value that is not a finite number: {value!r}")
        except _engines.EngineUnsupported:
            raise
        except Exception as exc:  # noqa: BLE001 - a faulty engine must not crash the check
            raise _session.EngineFailure(self._engine, f"query_state().{method}", exc) from exc
        return _CheckedState(value, self._engine) if method == "project_zero" else value

    def norm_squared(self) -> float:
        return float(complex(self._call("norm_squared")).real)

    def overlap(self, other: Any) -> complex:
        return complex(self._call("overlap", other))

    def difference_norm(self, other: Any, coefficient: complex = 1.0) -> float:
        return float(abs(self._call("difference_norm", other, coefficient)))

    def probabilities(self, outcomes: Sequence[int], qubits: Sequence[int]) -> list[float]:
        values = list(self._call("probabilities", list(outcomes), list(qubits)))
        if len(values) != len(outcomes):
            raise _session.EngineFailure(
                self._engine, "query_state().probabilities",
                ValueError(f"returned {len(values)} values for {len(outcomes)} outcomes"),
            )
        return [float(v) for v in values]

    def project_zero(self, qubits: Sequence[int], *, drop: bool) -> "_CheckedState":
        return self._call("project_zero", list(qubits), drop=drop)


def _query_state_check(
    prepared: Prepared,
    logical: int,
    target: Any,
    sel: list[int],
    subset_given: bool,
    atol: float,
    up_to_global_phase: bool,
    details: dict[str, Any],
    info: list[Finding],
    apply_layout: bool,
    choice: Any,
    session: _session.Session,
) -> CheckResult:
    """Check with an engine's ``query_state`` (see the derivations above)."""
    total = prepared.num_qubits
    n = logical
    k = len(sel)
    engine = choice.engine
    bounded = choice.guarantee == "bounded"
    metrics: dict[str, Any] = {"num_qubits": n, "num_qubits_compared": k}
    if "layout" in details and details["layout"]["applied"]:
        metrics["num_qubits_physical"] = details["layout"]["physical_qubits"]
    details["method"] = "query_state"
    scope = f" on qubits {sel}" if subset_given else ""

    def inconclusive(message: str, hint: str | None = None, code: str = "QA902") -> CheckResult:
        return CheckResult(
            TOOL,
            "inconclusive",
            message,
            confidence="none",
            metrics=metrics,
            findings=[Finding(code, message, severity="warning", hint=hint)] + info,
            details=details,
        )

    def simulate(what: Prepared) -> tuple[Any, float | None]:
        raw = engine.query_state(what)
        value, bound = _engines.unwrap(raw)
        value = _CheckedState(value, choice.name)
        if bounded and not isinstance(raw, _engines.Bounded):
            return value, None  # an approximate engine that reports no bound cannot back a verdict
        return value, bound

    # ---- the target (validated before anything is simulated)
    probs: dict[int, float] | None = None
    target_prepared: Prepared | None = None
    if isinstance(target, dict):
        try:
            probs = _parse_probabilities(target, k, atol, info)
        except _TargetError as exc:
            return input_error(TOOL, exc.message, exc.hint)
        if len(probs) > MAX_QUERY_OUTCOMES:
            return inconclusive(
                f"The probability target lists {len(probs)} outcomes; at most {MAX_QUERY_OUTCOMES} are compared "
                f"for circuits this large (engine '{choice.name}').",
                hint="List fewer outcomes (those with non-zero probability), or check fewer qubits.",
            )
        details["compared"] = "probabilities"
        details["target"] = "probability distribution"
    else:
        if k < n:
            return inconclusive(
                f"Reduced states of a subset of qubits are not compared for circuits this large (engine "
                f"'{choice.name}' gives the state of all {n} qubits).",
                hint="Compare all qubits, or give a {bitstring: probability} target for the subset.",
            )
        try:
            if isinstance(target, str):
                name = target.strip().lower()
                _named_circuit(name, k)  # validates the name and the width
                target_prepared = _sim.prepare(_nearest_neighbour_named_circuit(name, k))
                details["target"] = f"named state '{name}' on {k} qubit(s)"
            elif isinstance(target, QuantumCircuit):
                target_prepared, _logical = _target_prepared(target, k, apply_layout)
                if target_prepared.num_qubits != k:
                    return inconclusive(
                        "The transpiled target circuit acts on ancilla qubits, which are not projected out at "
                        "this size.",
                        hint="Give the target as the original (untranspiled) circuit.",
                    )
                details["target"] = "output state of the target circuit"
            elif k <= MAX_STATEVECTOR_QUBITS:
                vector = _resolve_target(target, k, n, atol, apply_layout)
                if vector.renormalised is not None:
                    info.append(vector.renormalised)
                details["target"] = vector.description
                # an exact preparation of the vector: initialize() is expanded into gates
                qc = QuantumCircuit(k)
                qc.initialize(vector.values, range(k))
                target_prepared = _sim.prepare(qc)
            else:
                return inconclusive(
                    f"A statevector target of {k} qubits (2**{k} amplitudes) is not compared for circuits this "
                    "large.",
                    hint="Give the target as a circuit, a named state or a {bitstring: probability} dict.",
                )
        except _TargetError as exc:
            return input_error(TOOL, exc.message, exc.hint)
        details["compared"] = "statevector"

    # ---- the circuit
    try:
        state, eps = simulate(prepared)
    except _engines.EngineUnsupported as exc:
        return inconclusive(
            f"Engine '{choice.name}' could not simulate the circuit: {exc}.",
            hint="Raise the engine's bond dimension (for 'mps': QASSERT_MPS_MAX_BOND), check a smaller "
            "instance, or compare probabilities of fewer qubits.",
        )
    record = dict(getattr(state, "info", {}) or {})
    record["error_bound"] = eps
    details["query_state"] = record
    if eps is not None:
        metrics["error_bound"] = eps

    # ---- transpiler ancillas must end in |0>
    if total > n:
        ancillas = list(range(n, total))
        leak = state.difference_norm(state.project_zero(ancillas, drop=False), 1.0)
        metrics["ancilla_leakage_norm"] = leak
        if leak > atol:
            session.evidence(atol=atol, distance=leak, error_bound=eps)
            message = (
                f"The transpiled circuit does not return its ancilla qubits to |0>: the part of the state with an "
                f"ancilla in |1> has norm {fmt(leak)} (allowed: atol = {atol:g})."
            )
            return CheckResult(
                TOOL,
                "fail",
                message,
                metrics=metrics,
                findings=[
                    Finding(
                        "QA108",
                        message,
                        hint="The layout does not belong to this circuit, or gates were added on ancilla qubits "
                        "after transpiling. Pass apply_layout=False to compare the physical qubits as they are.",
                        data={"ancilla_leakage_norm": leak, "error_bound": eps},
                    )
                ]
                + info,
                details=details,
            )
        if eps is None or leak + eps > atol:
            return inconclusive(
                "Not decided: the ancilla qubits cannot be shown to end in |0> within atol = "
                f"{atol:g} (leakage {fmt(leak)}, error bound {'none' if eps is None else f'{eps:.3g}'}).",
                hint="Use an engine with a stronger guarantee, a larger atol, or a smaller instance.",
                code="QA908",
            )
        state = state.project_zero(ancillas, drop=True)

    norm = math.sqrt(max(0.0, state.norm_squared()))
    approx = f"engine '{choice.name}'" + ("" if eps is None else f", error bound {eps:.3g}")

    if probs is not None:
        outcomes = sorted(probs)
        actual = state.probabilities(outcomes, sel)
        listed = math.fsum(abs(p - probs[i]) for i, p in zip(outcomes, actual))
        unlisted = max(0.0, norm * norm - math.fsum(actual))
        tv = min(1.0, 0.5 * (listed + unlisted))
        bound = None if eps is None else eps * (1.0 + norm) / 2.0
        session.evidence(atol=atol, distance=tv, error_bound=bound)
        metrics["trace_distance"] = tv
        metrics["fidelity"] = min(1.0, math.fsum(math.sqrt(max(p, 0.0) * probs[i]) for i, p in zip(outcomes, actual)) ** 2)
        details["distance_error_bound"] = bound
        if tv <= atol:
            return CheckResult(
                TOOL,
                "pass",
                f"The circuit's probabilities{scope} match the target (total-variation distance {fmt(tv)}; {approx}).",
                metrics=metrics,
                findings=info,
                details=details,
            )
        order = sorted(range(len(outcomes)), key=lambda j: (-round(abs(actual[j] - probs[outcomes[j]]), 12), outcomes[j]))
        rows = [
            {"basis": bitstring(outcomes[j], k), "expected": probs[outcomes[j]], "actual": actual[j]}
            for j in order[:TOP_K]
        ]
        return CheckResult(
            TOOL,
            "fail",
            f"The circuit's probabilities{scope} do not match the target (total-variation distance {fmt(tv)}; "
            f"{approx}).",
            metrics=metrics,
            findings=[
                Finding(
                    "QA101",
                    f"Probabilities differ from the target; largest difference at |{rows[0]['basis']}>: "
                    f"expected {fmt(rows[0]['expected'])}, got {fmt(rows[0]['actual'])}.",
                    data={
                        "compared": "probabilities",
                        "bit_order": "qubit 0 is the rightmost bit",
                        "top_differences": rows,
                        "probability_outside_listed_states": unlisted,
                        "error_bound": bound,
                    },
                )
            ]
            + info,
            details=details,
        )

    assert target_prepared is not None
    try:
        reference, eps_t = simulate(target_prepared)
    except _engines.EngineUnsupported as exc:
        return inconclusive(
            f"Engine '{choice.name}' could not simulate the target: {exc}.",
            hint="Give a simpler target, or check a smaller instance.",
        )
    details["query_state"]["target_error_bound"] = eps_t
    tnorm_sq = reference.norm_squared()
    if not tnorm_sq > 0.25:
        return inconclusive(f"Engine '{choice.name}' lost most of the target state's norm; it cannot be compared.")
    tnorm = math.sqrt(tnorm_sq)
    overlap = complex(reference.overlap(state))  # <tau|phi>
    fidelity = min(1.0, abs(overlap) ** 2 / (tnorm_sq * max(norm * norm, 1e-300)))
    phase_free = min(1.0, state.difference_norm(reference, overlap / tnorm_sq))
    known = eps is not None and eps_t is not None
    if up_to_global_phase:
        distance = phase_free
        bound = None if not known else (eps + max(1.0, norm) * eps_t / (1.0 - eps_t) if eps_t < 1.0 else 2.0)
    else:
        distance = state.difference_norm(reference, 1.0 / tnorm)
        bound = None if not known else eps + 2.0 * eps_t
    session.evidence(atol=atol, distance=distance, error_bound=bound)
    details["distance_error_bound"] = bound
    phase = float(np.angle(overlap)) if abs(overlap) > 1e-12 else None
    if phase is not None:
        details["global_phase_radians"] = phase
    metrics["fidelity"] = fidelity
    metrics["trace_distance"] = phase_free
    if distance <= atol:
        return CheckResult(
            TOOL,
            "pass",
            f"The circuit's state matches the target (fidelity {fmt(fidelity)}; {approx}).",
            metrics=metrics,
            findings=info,
            details=details,
        )
    findings = [
        Finding(
            "QA101",
            f"State does not match the target (fidelity {fmt(fidelity)}, distance {fmt(distance)}).",
            hint="Amplitudes of circuits this large are not listed; check a smaller instance of the same "
            "construction for the full diagnosis.",
            data={"compared": "statevector", "distance": distance, "error_bound": bound},
        )
    ]
    if not up_to_global_phase and phase_free <= atol and phase is not None:
        findings.append(
            Finding(
                "QA104",
                f"The state equals the target up to a global phase of {fmt(phase)} rad.",
                hint="A global phase is not physically observable. Pass up_to_global_phase=True to ignore it, "
                "or fix the phase (e.g. circuit.global_phase).",
                data={"global_phase_radians": phase},
            )
        )
    summary = f"The circuit's state does not match the target (fidelity {fmt(fidelity)}; {approx})"
    summary += f"; likely cause: {findings[1].message}" if len(findings) > 1 else "."
    return CheckResult(TOOL, "fail", summary, metrics=metrics, findings=findings + info, details=details)


# --------------------------------------------------------------------------- stabilizer path

#: Parameter-free gates that are Clifford gates exactly.
_EXACT_CLIFFORD_GATES = frozenset(
    {"id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg", "cx", "cy", "cz", "swap", "iswap", "ecr", "dcx"}
)  # (the stabilizer engine keeps its own copy: qassert.engines.stabilizer.EXACT_CLIFFORD_GATES)
#: Gates up to this width are compared with their Clifford as dense matrices.
_MAX_CLIFFORD_MATRIX_QUBITS = 6


def _clifford_deviation(operation: Any, cache: dict[Any, float | None]) -> float | None:
    """Distance between a gate and the Clifford gate qiskit simulates in its place.

    ``Clifford``/``StabilizerState`` accept rotation gates whose angle is only
    *close* to a multiple of pi/2 (e.g. ``rx(pi/2 + 1e-5)``) and silently round
    them. This returns an upper bound (Frobenius norm, global phase aligned) on
    the error that rounding introduces, or None when it cannot be bounded.
    """
    name = operation.name
    params = list(getattr(operation, "params", []) or [])
    # Only a Qiskit standard gate is known by its name. A user-defined gate that is merely called
    # "s" is simulated by qiskit as S; its own matrix is compared with that below, every time.
    standard = _sim.is_standard_gate(operation)
    if standard and name in _EXACT_CLIFFORD_GATES and not params:
        return 0.0
    key: Any = None
    if standard:
        try:
            key = (name, operation.num_qubits, tuple(float(p) for p in params))
        except (TypeError, ValueError):
            key = None
    if key is not None and key in cache:
        return cache[key]
    result: float | None
    if operation.num_qubits <= _MAX_CLIFFORD_MATRIX_QUBITS:
        mat = _sim.op_matrix(operation)
        try:
            wrapper = QuantumCircuit(operation.num_qubits)
            wrapper.append(operation, range(operation.num_qubits))
            cliff = np.asarray(Operator(Clifford(wrapper)).data, dtype=complex)
        except Exception:  # noqa: BLE001
            cliff = None
        if mat is None or cliff is None:
            result = None
        else:
            overlap = complex(np.vdot(cliff, mat))
            phase = overlap / abs(overlap) if abs(overlap) > 1e-12 else 1.0
            result = float(np.linalg.norm(mat - phase * cliff))
    else:
        definition = getattr(operation, "definition", None)
        if definition is None:
            result = None
        else:
            result = 0.0
            for sub in definition.data:
                if sub.operation.name in ("barrier", "delay"):
                    continue
                part = _clifford_deviation(sub.operation, cache)
                if part is None:
                    result = None
                    break
                result += part
    if key is not None:
        cache[key] = result
    return result


def _circuit_clifford_deviation(prepared: Prepared, cache: dict[Any, float | None]) -> float | None:
    total = 0.0
    for op in prepared.ops:
        part = _clifford_deviation(op.operation, cache)
        if part is None:
            return None
        total += part
    return total


def _stabilizer_check(
    prepared: Prepared,
    logical: int,
    target: Any,
    sel: list[int],
    atol: float,
    up_to_global_phase: bool,
    details: dict[str, Any],
    info: list[Finding],
    apply_layout: bool = True,
    engine: Any = None,
) -> CheckResult:
    """Exact check for Clifford circuits, used when no dense statevector fits (or on request).

    ``prepared`` has ``logical`` compared-from qubits followed by transpiler ancillas (if any).
    ``engine`` provides ``stabilizer_state``; None means that no engine supports the circuit.
    """
    n = prepared.num_qubits
    k = len(sel)
    metrics: dict[str, Any] = {"num_qubits": logical, "num_qubits_compared": k}
    if "layout" in details and details["layout"]["applied"]:
        metrics["num_qubits_physical"] = details["layout"]["physical_qubits"]
    details["method"] = "stabilizer"
    #: wider than any dense simulation (the only case before engines could be chosen by hand)
    wide = n > MAX_STATEVECTOR_QUBITS

    def inconclusive(message: str, hint: str | None = None) -> CheckResult:
        return CheckResult(
            TOOL,
            "inconclusive",
            message,
            confidence="none",
            metrics=metrics,
            findings=[Finding("QA902", message, severity="warning", hint=hint)] + info,
            details=details,
        )

    try:
        if engine is None:
            raise _engines.EngineUnsupported("no engine supports this circuit")
        actual = engine.stabilizer_state(prepared)
    except _engines.EngineUnsupported:
        if not wide:
            return inconclusive(
                "No engine can simulate this circuit: it is not a Clifford circuit and no dense simulation of "
                f"its {n} qubits is available.",
                hint="Use engine='auto', or check a smaller instance of the same construction.",
            )
        return inconclusive(
            f"The circuit has {n} qubits (more than {MAX_STATEVECTOR_QUBITS}) and is not a Clifford circuit, "
            "so it cannot be simulated exactly.",
            hint=f"Check a smaller instance (<= {MAX_STATEVECTOR_QUBITS} qubits) of the same construction.",
        )

    # qiskit rounds near-Clifford rotations; `deviation` bounds how far the true state can be
    # from the stabilizer state simulated here (and likewise for a target circuit below).
    cache: dict[Any, float | None] = {}

    def not_exactly_clifford(what: str, deviation: float | None) -> CheckResult:
        size = "" if deviation is None else f" (total deviation about {deviation:.3g}, atol is {atol:g})"
        if not wide:
            return inconclusive(
                f"{what} contains gates that are only approximately Clifford{size}, so the stabilizer engine "
                "cannot check it exactly.",
                hint="Use exact multiples of pi/2 for rotation angles, or engine='auto' (dense simulation).",
            )
        return inconclusive(
            f"{what} has {n} qubits (more than {MAX_STATEVECTOR_QUBITS}) and contains gates that are only "
            f"approximately Clifford{size}, so it cannot be checked exactly.",
            hint="Use exact multiples of pi/2 for rotation angles, or check a smaller instance "
            f"(<= {MAX_STATEVECTOR_QUBITS} qubits) of the same construction.",
        )

    deviation = _circuit_clifford_deviation(prepared, cache)
    if deviation is None or deviation > atol:
        return not_exactly_clifford("The circuit", deviation)
    details["clifford_rounding_error_bound"] = deviation

    # Transpiler ancillas (wires logical..n-1) must be in |0>: <Z> = +1 on each.
    bad_ancillas = []
    for wire in range(logical, n):
        value = float(np.real(actual.expectation_value(Pauli("Z"), qargs=[wire])))
        if abs(value - 1.0) > 1e-9:
            bad_ancillas.append({"ancilla": wire - logical, "p1": (1.0 - value) / 2.0})
    if bad_ancillas:
        message = (
            f"The transpiled circuit does not return its ancilla qubits to |0> "
            f"({len(bad_ancillas)} ancilla(s) can be measured as 1)."
        )
        return CheckResult(
            TOOL,
            "fail",
            message,
            metrics=metrics,
            findings=[
                Finding(
                    "QA108",
                    message,
                    hint="The layout does not belong to this circuit, or gates were added on ancilla qubits after "
                    "transpiling. Pass apply_layout=False to compare the physical qubits as they are.",
                    data={"ancillas_used_by_gates": bad_ancillas[:TOP_K]},
                )
            ]
            + info,
            details=details,
        )

    if isinstance(target, dict):
        try:
            probs = _parse_probabilities(target, k, atol, info)
        except _TargetError as exc:
            return input_error(TOOL, exc.message, exc.hint)
        details["compared"] = "probabilities"
        details["target"] = "probability distribution"
        if k == logical:
            # `i` indexes the compared state (bit j = qubit sel[j]); the stabilizer state wants circuit order
            def circuit_index(i: int) -> int:
                return sum(((i >> j) & 1) << q for j, q in enumerate(sel))

            actual_p = {
                i: float(next(iter(actual.probabilities_dict_from_bitstring(bitstring(circuit_index(i), n)).values())))
                for i in probs
            }
        elif k <= MAX_STABILIZER_MARGINAL_QUBITS:
            marginal = actual.probabilities_dict(qargs=sel)
            actual_p = {i: float(marginal.get(bitstring(i, k), 0.0)) for i in probs}
        else:
            return inconclusive(
                f"Marginal probabilities of {k} of {logical} qubits are not computed on the stabilizer path.",
                hint=f"Check at most {MAX_STABILIZER_MARGINAL_QUBITS} qubits, or all qubits.",
            )
        listed = sum(abs(actual_p[i] - probs[i]) for i in probs)
        unlisted = max(0.0, 1.0 - sum(actual_p.values()))
        tv = 0.5 * (listed + unlisted)
        metrics["trace_distance"] = tv
        if abs(tv - atol) <= deviation and deviation > 0:
            return not_exactly_clifford("The circuit", deviation)
        if tv <= atol:
            metrics["fidelity"] = 1.0
            return CheckResult(
                TOOL,
                "pass",
                "The circuit's probabilities match the target (stabilizer simulation).",
                metrics=metrics,
                findings=info,
                details=details,
            )
        order = sorted(probs, key=lambda i: (-round(abs(actual_p[i] - probs[i]), 12), i))[:TOP_K]
        rows = [{"basis": bitstring(i, k), "expected": probs[i], "actual": actual_p[i]} for i in order]
        return CheckResult(
            TOOL,
            "fail",
            f"The circuit's probabilities do not match the target (total-variation distance {fmt(tv)}).",
            metrics=metrics,
            findings=[
                Finding(
                    "QA101",
                    f"Probabilities differ from the target; largest difference at |{rows[0]['basis']}>: "
                    f"expected {fmt(rows[0]['expected'])}, got {fmt(rows[0]['actual'])}.",
                    data={
                        "compared": "probabilities",
                        "bit_order": "qubit 0 is the rightmost bit",
                        "top_differences": rows,
                        "probability_outside_listed_states": unlisted,
                    },
                )
            ]
            + info,
            details=details,
        )

    target_circuit: QuantumCircuit | None
    if isinstance(target, str):
        try:
            target_circuit = _named_circuit(target.strip().lower(), k)
        except _TargetError as exc:
            return input_error(TOOL, exc.message, exc.hint)
        details["target"] = f"named state '{target.strip().lower()}' on {k} qubit(s)"
    elif isinstance(target, QuantumCircuit):
        try:
            tprep, _logical = _target_prepared(target, k, apply_layout)
        except _TargetError as exc:
            return input_error(TOOL, exc.message, exc.hint)
        if tprep.num_qubits != k:
            return inconclusive(
                "The transpiled target circuit acts on ancilla qubits, which cannot be projected out exactly at "
                "this size.",
                hint="Give the target as the original (untranspiled) circuit.",
            )
        target_circuit = _sim.build_circuit(tprep)
        details["target"] = "output state of the target circuit"
    else:
        if not wide:
            return inconclusive(
                "The stabilizer engine can only compare stabilizer targets, not a statevector.",
                hint="Give the target as a Clifford circuit, a named stabilizer state (zero, one, plus, minus, "
                "bell, ghz) or a {bitstring: probability} dict, or use engine='auto' (dense simulation).",
            )
        return inconclusive(
            f"The circuit has {n} qubits; above {MAX_STATEVECTOR_QUBITS} qubits only stabilizer targets "
            "can be compared.",
            hint="Give the target as a Clifford circuit, a named stabilizer state (zero, one, plus, minus, "
            "bell, ghz) or a {bitstring: probability} dict.",
        )
    try:
        if target_circuit is None:
            raise ValueError("not a stabilizer state")
        target_state = StabilizerState(target_circuit)
    except Exception:  # noqa: BLE001
        if not wide:
            return inconclusive(
                "The target is not a stabilizer state, so the stabilizer engine cannot compare it.",
                hint="Use engine='auto' (dense simulation).",
            )
        return inconclusive(
            "The target is not a stabilizer state, so it cannot be compared exactly at this size.",
            hint=f"Check a smaller instance (<= {MAX_STATEVECTOR_QUBITS} qubits).",
        )
    target_deviation = _circuit_clifford_deviation(_sim.prepare(target_circuit), cache)
    if target_deviation is None or deviation + target_deviation > atol:
        return not_exactly_clifford(
            "The circuit" if target_deviation == 0 else "The comparison (circuit and target circuit together)",
            None if target_deviation is None else deviation + target_deviation,
        )
    details["clifford_rounding_error_bound"] = deviation + target_deviation
    if not up_to_global_phase:
        return inconclusive(
            "Stabilizer simulation does not track the global phase.",
            hint="Use up_to_global_phase=True for circuits this large.",
        )
    details["compared"] = "stabilizers"
    # The reduced state on `sel` equals the pure target iff every target stabilizer has expectation +1.
    violated: list[dict[str, Any]] = []
    labels = list(target_state.clifford.to_labels(mode="S"))
    values: list[float] = []
    for index, label in enumerate(labels):
        value = float(np.real(actual.expectation_value(Pauli(label), qargs=sel)))
        values.append(value)
        if abs(value - 1.0) > 1e-9:
            violated.append({"stabilizer": label, "expected": 1.0, "actual": value, "index": index})
    if not violated:
        metrics["fidelity"] = 1.0
        metrics["trace_distance"] = 0.0
        return CheckResult(
            TOOL,
            "pass",
            "The circuit's state matches the target (exact stabilizer comparison).",
            metrics=metrics,
            findings=info,
            details=details,
        )
    first = violated[0]
    mismatch = Finding(
        "QA101",
        f"State does not match the target: target stabilizer {first['stabilizer']} has expectation "
        f"{first['actual']:g} instead of +1.",
        hint="Pauli labels are written with the last compared qubit on the left (Qiskit order).",
        data={"compared": "stabilizers", "violated_stabilizers": violated[:TOP_K]},
    )
    findings = [mismatch]
    if k <= MAX_STABILIZER_DIAGNOSIS_QUBITS:
        findings += _stabilizer_diagnoses(actual, target_state, labels, [v["index"] for v in violated], values, sel)
        mismatch.data["pauli_correction"] = _stabilizer_pauli_correction(
            actual, target_state, labels, [v["index"] for v in violated], values, sel
        )
        if mismatch.data["pauli_correction"] is None:
            del mismatch.data["pauli_correction"]
        else:
            fix = mismatch.data["pauli_correction"]
            mismatch.hint += (
                " The state equals the target up to a Pauli operator (verified by applying it): "
                + _describe_pauli(fix)
                + " at the end of the circuit gives the target."
            )
    for v in violated:
        del v["index"]
    summary = f"The circuit's state does not match the target ({len(violated)} of {k} target stabilizers violated)"
    summary += f"; likely cause: {findings[1].message}" if len(findings) > 1 else "."
    return CheckResult(TOOL, "fail", summary, metrics=metrics, findings=findings + info, details=details)


# --------------------------------------------------------------------------- stabilizer diagnoses
#
# All of these work on the target's stabilizer generators S_1..S_k (Pauli labels on the k compared
# qubits). The compared state equals the target iff <S_i> = +1 for every i. Every diagnosis is
# verified by that same test on the corrected state before it is reported.

_STABILIZER_GATES = {"x": XGate(), "y": YGate(), "z": ZGate(), "h": HGate(), "s": SGate(), "sdg": SdgGate()}


def _expectations_ok(state: StabilizerState, labels: list[str], qargs: Sequence[int], first: Sequence[int]) -> bool:
    """True iff every target stabilizer has expectation +1 on ``qargs`` (``first`` are tested first)."""
    seen = set()
    for i in list(first) + list(range(len(labels))):
        if i in seen:
            continue
        seen.add(i)
        if abs(float(np.real(state.expectation_value(Pauli(labels[i]), qargs=list(qargs)))) - 1.0) > 1e-9:
            return False
    return True


def _describe_pauli(fix: dict[str, list[int]]) -> str:
    parts = [f"{name.upper()} on qubit(s) {fix[name]}" for name in ("x", "y", "z") if fix[name]]
    return ", ".join(parts)


def _stabilizer_pauli_correction(
    actual: StabilizerState,
    target_state: StabilizerState,
    labels: list[str],
    violated: list[int],
    values: list[float],
    sel: Sequence[int],
) -> dict[str, list[int]] | None:
    """A Pauli operator P with P|actual> = |target> on the compared qubits, or None.

    It exists iff every violated stabilizer has expectation exactly -1. The
    target's destabilizer D_i anticommutes with S_i and commutes with every other
    generator, so P = product of D_i over the violated i flips exactly the wrong
    signs. P is one valid choice (it is only defined up to target stabilizers)
    and is verified by applying it.
    """
    if any(abs(values[i] + 1.0) > 1e-9 for i in violated):
        return None
    k = len(sel)
    cliff = target_state.clifford
    x = np.zeros(k, dtype=bool)
    z = np.zeros(k, dtype=bool)
    for i in violated:
        x ^= np.asarray(cliff.destab_x[i], dtype=bool)
        z ^= np.asarray(cliff.destab_z[i], dtype=bool)
    return _verified_pauli(actual, labels, violated, sel, x, z)


def _verified_pauli(
    actual: StabilizerState, labels: list[str], violated: list[int], sel: Sequence[int], x: np.ndarray, z: np.ndarray
) -> dict[str, list[int]] | None:
    """``{"x": [...], "y": [...], "z": [...]}`` (circuit qubits) if applying that Pauli gives the target."""
    k = len(sel)
    chars = ["I"] * k
    fix: dict[str, list[int]] = {"x": [], "y": [], "z": []}
    for j in range(k):
        if x[j] and z[j]:
            chars[j], name = "Y", "y"
        elif x[j]:
            chars[j], name = "X", "x"
        elif z[j]:
            chars[j], name = "Z", "z"
        else:
            continue
        fix[name].append(int(sel[j]))
    if not any(fix.values()):
        return None
    corrected = actual.evolve(Pauli("".join(reversed(chars))), qargs=list(sel))
    if not _expectations_ok(corrected, labels, sel, violated):
        return None
    return fix


def _solve_gf2(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray | None:
    """One solution ``v`` of ``matrix @ v = rhs`` over GF(2) (free variables 0), or None."""
    a = np.concatenate([matrix.astype(np.uint8) & 1, (rhs.astype(np.uint8) & 1)[:, None]], axis=1)
    rows, cols = matrix.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r == rows:
            break
        hit = np.flatnonzero(a[r:, c])
        if hit.size == 0:
            continue
        p = r + int(hit[0])
        if p != r:
            a[[r, p]] = a[[p, r]]
        others = np.flatnonzero(a[:, c])
        others = others[others != r]
        a[others] ^= a[r]
        pivots.append(c)
        r += 1
    if np.any(a[r:, cols]):
        return None
    solution = np.zeros(cols, dtype=bool)
    for row, c in enumerate(pivots):
        solution[c] = bool(a[row, cols])
    return solution


def _stabilizer_diagnoses(
    actual: StabilizerState,
    target_state: StabilizerState,
    labels: list[str],
    violated: list[int],
    values: list[float],
    sel: Sequence[int],
) -> list[Finding]:
    """QA102, QA105 and QA106 for the stabilizer path (each verified by applying the fix)."""
    k = len(sel)
    findings: list[Finding] = []
    # paulis[i][j] = Pauli character of generator i on compared qubit j
    paulis = np.array([list(reversed(label.lstrip("+-"))) for label in labels])

    # ---- QA102: reversal, then single swaps of two compared qubits
    perm: list[int] | None = None
    if k >= 2:
        reverse = list(range(k - 1, -1, -1))
        if _expectations_ok(actual, labels, [sel[j] for j in reverse], violated):
            perm = reverse
        else:
            # swapping positions i < j can only repair generator g if its Paulis on i and j differ
            need = paulis[violated]  # (v, k)
            tried = 0
            for i in range(k):
                differs = np.all(need != need[:, [i]], axis=0)
                for j in np.flatnonzero(differs):
                    j = int(j)
                    if j <= i:
                        continue
                    tried += 1
                    if tried > MAX_STABILIZER_SWAP_CANDIDATES:
                        break
                    order = list(sel)
                    order[i], order[j] = order[j], order[i]
                    if _expectations_ok(actual, labels, order, violated):
                        perm = list(range(k))
                        perm[i], perm[j] = j, i
                        break
                if perm is not None or tried > MAX_STABILIZER_SWAP_CANDIDATES:
                    break
    if perm is not None:
        mapping = {int(sel[i]): int(sel[perm[i]]) for i in range(k) if perm[i] != i}
        if perm == list(range(k - 1, -1, -1)):
            kind = "reversed"
            message = "The state matches the target with the qubit order reversed (endianness)."
            hint = (
                "Qiskit is little-endian: qubit 0 is the rightmost bit of a bitstring and the least-significant "
                "bit of a statevector index. Reverse the qubit order of the target, or apply circuit.reverse_bits()."
            )
        else:
            kind = "permutation"
            moves = ", ".join(f"{a}->{b}" for a, b in mapping.items())
            message = f"The state matches the target after relabelling qubits ({moves})."
            hint = (
                f"What the target expects on qubit b is prepared on qubit a for each a->b in: {moves}. "
                "Swap those qubit indices in the circuit (or in the target)."
            )
        findings.append(
            Finding(
                "QA102",
                message,
                hint=hint,
                data={
                    "kind": kind,
                    "permutation": perm if k <= 64 else None,
                    "circuit_qubit_to_target_qubit": mapping if len(mapping) <= 64 else None,
                    "convention": "permutation[i] = j: the i-th compared qubit holds what the target expects "
                    "on the j-th",
                },
            )
        )

    # ---- QA105: a Z-type Pauli fixes it <=> only signs of the superposition are wrong.
    # Z^v anticommutes with generator i iff x_i . v = 1 (mod 2), so solve X v = (violated) over GF(2).
    if all(abs(values[i] + 1.0) <= 1e-9 for i in violated):
        flags = np.zeros(k, dtype=bool)
        flags[violated] = True
        v = _solve_gf2(np.asarray(target_state.clifford.stab_x, dtype=bool), flags)
        if v is not None:
            fix = _verified_pauli(actual, labels, violated, sel, np.zeros(k, dtype=bool), v)
            if fix is not None:
                findings.append(
                    Finding(
                        "QA105",
                        "All measurement probabilities match the target, but the relative phases differ: "
                        f"applying Z on qubit(s) {fix['z']} gives the target.",
                        hint="Look for a wrong or missing phase-type gate (Z, S, CZ) on those qubits. "
                        "Z gates never change computational-basis probabilities.",
                        data={"z_correction_qubits": fix["z"]},
                    )
                )

    # ---- QA106: one X/Y/Z/H/S/Sdg at the end. A gate on qubit j can only repair generators that
    # act on j, so j must be in the support of every violated generator.
    support = np.all(paulis[violated] != "I", axis=0)
    found: list[dict[str, Any]] = []
    for j in np.flatnonzero(support):
        j = int(j)
        for name, gate in _STABILIZER_GATES.items():
            # cheap filter: <actual| G^dagger S G |actual> for the first violated generator
            try:
                moved = Pauli(labels[violated[0]]).evolve(gate, qargs=[j], frame="h")
                if abs(float(np.real(actual.expectation_value(moved, qargs=list(sel)))) - 1.0) > 1e-9:
                    continue
            except Exception:  # noqa: BLE001 - filter only; the real test follows
                pass
            corrected = actual.evolve(gate, qargs=[int(sel[j])])
            if _expectations_ok(corrected, labels, sel, violated):
                found.append({"gate": name, "qubit": int(sel[j]), "position": "end"})
    if found:
        best = found[0]
        findings.append(
            Finding(
                "QA106",
                f"The state matches the target after applying {best['gate'].upper()} on qubit {best['qubit']} "
                "at the end of the circuit.",
                hint=f"A single {best['gate'].upper()} gate on qubit {best['qubit']} is probably missing or extra "
                "near the end of the circuit.",
                data={"gate": best["gate"], "qubit": best["qubit"], "position": "end", "all_matches": found},
            )
        )
    return findings
