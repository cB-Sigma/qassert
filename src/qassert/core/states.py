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
"""

from __future__ import annotations

import itertools
import math
import numbers
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from qiskit import QuantumCircuit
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
#: A target whose norm (or probability sum) is off by more than this is rejected.
NORMALISATION_TOLERANCE = 1e-3

LAYOUT_NOTE = (
    "The circuit carries a transpiler layout, which assert_state does not undo: qubit indices are the "
    "circuit's own (physical) qubits, so the state can be permuted and padded with ancillas relative to "
    "the original circuit. Check the circuit before transpiling, or select the physical qubits with qubits=[...]."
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


@dataclass
class _Comparison:
    match: bool
    fidelity: float
    trace_distance: float
    phase: float | None = None  # arg(<target|actual>), pure-state comparisons only
    phase_free_match: bool = False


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


def _parse_probabilities(target: dict[Any, Any], k: int) -> dict[int, float]:
    """Validate a ``{bitstring: probability}`` dict; returns ``{basis index: probability}``."""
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
    if abs(total - 1.0) > NORMALISATION_TOLERANCE:
        raise _TargetError(
            f"target probabilities sum to {fmt(total)}, not 1",
            hint="Give probabilities that sum to 1. If these numbers are amplitudes, pass a statevector "
            "(array of 2**n amplitudes) instead of a dict.",
        )
    return {i: p / total for i, p in out.items()}


def _resolve_target(target: Any, k: int, n: int) -> _Target:
    """Turn any accepted target form into amplitudes or probabilities over ``k`` qubits."""
    dim = 2**k
    if isinstance(target, str):
        name = target.strip().lower()
        return _Target("state", _named_vector(name, k), f"named state '{name}' on {k} qubit(s)")
    if isinstance(target, dict):
        probs = _parse_probabilities(target, k)
        values = np.zeros(dim, dtype=float)
        for index, prob in probs.items():
            values[index] = prob
        return _Target("probabilities", values, "probability distribution", norm=float(sum(map(float, target.values()))))
    if isinstance(target, QuantumCircuit):
        if target.num_qubits != k:
            raise _TargetError(
                f"target circuit has {target.num_qubits} qubit(s) but {k} qubit(s) are being compared",
                hint="The target circuit must act on exactly the compared qubits.",
            )
        try:
            prepared = _sim.prepare(target, what="target circuit")
        except CircuitInputError as exc:
            raise _TargetError(exc.message, exc.hint) from exc
        state = prepared.unsupported if prepared.unsupported is not None else _sim.simulate(prepared)
        if isinstance(state, Unsupported):
            raise _TargetError(
                f"target circuit is not unitary: {state.reason}",
                hint="The target circuit may only contain gates and final measurements.",
            )
        return _Target("state", state, "output state of the target circuit")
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
    if abs(norm - 1.0) > NORMALISATION_TOLERANCE:
        raise _TargetError(
            f"target statevector is not normalised (norm {fmt(norm)})",
            hint="Divide by the norm, e.g. v / numpy.linalg.norm(v); amplitudes like 1/sqrt(2) "
            "need at least 4 significant digits (0.7071).",
        )
    return _Target("state", vec / norm, "statevector", norm=norm)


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
    match = phase_free if up_to_global_phase else float(np.linalg.norm(actual - t)) <= atol
    phase = float(np.angle(overlap)) if abs(overlap) > 1e-12 else None
    return _Comparison(match, fid, dist, phase, phase_free)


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
        example = (
            f"|{worst['basis']}>: expected amplitude {_fmt_c(worst['expected'])}, got {_fmt_c(worst['actual'])}"
        )
    else:
        example = f"|{worst['basis']}>: expected probability {fmt(worst['expected'])}, got {fmt(worst['actual'])}"
    hint = None
    if cmp.fidelity > 0.999:
        hint = (
            f"The states are close (fidelity {cmp.fidelity:.9f}). If the target was typed with rounded "
            "numbers, give more digits or pass a larger atol."
        )
    return Finding(
        "QA101",
        f"State does not match the target (fidelity {fmt(cmp.fidelity)}). Largest difference at {example}.",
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
    n = prepared.num_qubits
    for qubit in range(n):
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


# --------------------------------------------------------------------------- entry point


def assert_state(
    circuit: QuantumCircuit,
    target: Any,
    *,
    atol: float = 1e-6,
    up_to_global_phase: bool = True,
    qubits: Sequence[int] | None = None,
) -> CheckResult:
    """Check that ``circuit`` prepares ``target`` from |0...0>.

    ``target`` is a statevector (array-like or ``Statevector``, little-endian), a
    ``{bitstring: probability}`` dict (probabilities only), a ``QuantumCircuit``
    or a named state (see ``NAMED_STATES``). ``qubits`` restricts the check to a
    subset; the target then describes only those qubits, ``qubits[0]`` being its
    qubit 0. See the module docstring for the exact pass criterion.
    """
    if isinstance(atol, bool) or not isinstance(atol, numbers.Real) or not math.isfinite(atol) or atol <= 0:
        return input_error(TOOL, f"atol must be a positive finite number, got {atol!r}")
    atol = float(atol)
    try:
        prepared = _sim.prepare(circuit)
    except CircuitInputError as exc:
        return input_error(TOOL, exc.message, exc.hint)
    n = prepared.num_qubits
    if n == 0:
        return input_error(TOOL, "circuit has no qubits")
    if prepared.unsupported is not None:
        return _unsupported(prepared.unsupported)

    if qubits is None:
        sel = list(range(n))
    else:
        try:
            sel = [int(q) for q in qubits]
            if any(isinstance(q, bool) or int(q) != q for q in qubits):
                raise ValueError
        except (TypeError, ValueError):
            return input_error(TOOL, f"qubits must be a list of qubit indices, got {qubits!r}")
        if not sel or len(set(sel)) != len(sel) or min(sel) < 0 or max(sel) >= n:
            return input_error(
                TOOL,
                f"qubits={sel} is not a non-empty list of distinct indices in 0..{n - 1}",
                hint=f"The circuit has {n} qubit(s).",
            )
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
    if getattr(circuit, "layout", None) is not None:
        details["layout_note"] = LAYOUT_NOTE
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

    if n > MAX_STATEVECTOR_QUBITS:
        return _stabilizer_check(prepared, target, sel, atol, up_to_global_phase, details, info)

    try:
        tgt = _resolve_target(target, k, n)
    except _TargetError as exc:
        return input_error(TOOL, exc.message, exc.hint)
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

    state = _sim.simulate(prepared)
    if isinstance(state, Unsupported):
        return _unsupported(state)

    def reduce(full: np.ndarray) -> np.ndarray:
        if is_subset:
            return _sim.reduced_density(full, sel, n)
        return _sim.select_qubits(full, sel, n)[:, 0]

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
    if tgt.kind == "probabilities":
        details["compared"] = "probabilities"
    elif is_subset:
        details["compared"] = "reduced_density_matrix"
    else:
        details["compared"] = "statevector"
    details["method"] = "statevector"
    details["target"] = tgt.description
    if abs(tgt.norm - 1.0) > 1e-9:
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
    if "layout_note" in details:
        first = findings[0]
        first.hint = (first.hint + " " if first.hint else "") + LAYOUT_NOTE
    perm = _permutation_finding(actual, matches, sel, tgt, atol)
    if perm is not None:
        findings.append(perm)
    phase_only = tgt.kind == "state" and not _is_density(actual) and not up_to_global_phase and cmp.phase_free_match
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
            findings.append(_relative_phase_finding(actual, tgt, k))
    if k <= MAX_CORRECTION_QUBITS and n <= MAX_CORRECTION_QUBITS and not phase_only:
        fix = _correction_finding(prepared, actual, reduce, matches, sel)
        if fix is not None:
            findings.append(fix)
    extra = [f.code for f in findings[1:]]
    summary = f"The circuit's {what}{scope} {verb_bad} the target (fidelity {fmt(cmp.fidelity)})"
    summary += f"; likely cause: {findings[1].message}" if extra else "."
    return CheckResult(TOOL, "fail", summary, metrics=metrics, findings=findings + info, details=details)


def _unsupported(problem: Unsupported) -> CheckResult:
    hints = {
        "measure": "Only final measurements are supported. Remove the mid-circuit measurement, or check the "
        "circuit up to that point.",
        "reset": "Resets are only supported on qubits that are still in |0>.",
        "control_flow": "Classical control flow (if_test, while_loop, ...) is not supported in v0.1.",
        "classical": "Classically-conditioned and classical operations are not supported in v0.1.",
        "non_unitary": "Only unitary gates (and final measurements) can be simulated exactly.",
    }
    return CheckResult(
        TOOL,
        "error",
        f"Unsupported circuit feature: {problem.reason}.",
        confidence="none",
        findings=[
            Finding(
                "QA901",
                f"Unsupported circuit feature: {problem.reason}.",
                hint=hints.get(problem.kind),
                location={"instruction": problem.index},
            )
        ],
    )


# --------------------------------------------------------------------------- stabilizer path

#: Parameter-free gates that are Clifford gates exactly.
_EXACT_CLIFFORD_GATES = frozenset(
    {"id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg", "cx", "cy", "cz", "swap", "iswap", "ecr", "dcx"}
)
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
    if name in _EXACT_CLIFFORD_GATES and not params:
        return 0.0
    key: Any = None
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
    target: Any,
    sel: list[int],
    atol: float,
    up_to_global_phase: bool,
    details: dict[str, Any],
    info: list[Finding],
) -> CheckResult:
    """Exact check for Clifford circuits wider than the statevector limit."""
    n = prepared.num_qubits
    k = len(sel)
    metrics: dict[str, Any] = {"num_qubits": n, "num_qubits_compared": k}
    details["method"] = "stabilizer"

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
        actual = StabilizerState(_sim.build_circuit(prepared))
    except Exception:  # noqa: BLE001 - qiskit raises QiskitError for non-Clifford gates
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

    if isinstance(target, dict):
        try:
            probs = _parse_probabilities(target, k)
        except _TargetError as exc:
            return input_error(TOOL, exc.message, exc.hint)
        details["compared"] = "probabilities"
        details["target"] = "probability distribution"
        if k == n:
            # `i` indexes the compared state (bit j = qubit sel[j]); the stabilizer state wants circuit order
            def circuit_index(i: int) -> int:
                return sum(((i >> j) & 1) << q for j, q in enumerate(sel))

            actual_p = {
                i: float(
                    next(iter(actual.probabilities_dict_from_bitstring(bitstring(circuit_index(i), n)).values()))
                )
                for i in probs
            }
        elif k <= MAX_STABILIZER_MARGINAL_QUBITS:
            marginal = actual.probabilities_dict(qargs=sel)
            actual_p = {i: float(marginal.get(bitstring(i, k), 0.0)) for i in probs}
        else:
            return inconclusive(
                f"Marginal probabilities of {k} of {n} qubits are not computed on the stabilizer path.",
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
        if target.num_qubits != k:
            return input_error(
                TOOL, f"target circuit has {target.num_qubits} qubit(s) but {k} qubit(s) are being compared"
            )
        try:
            tprep = _sim.prepare(target, what="target circuit")
        except CircuitInputError as exc:
            return input_error(TOOL, exc.message, exc.hint)
        if tprep.unsupported is not None:
            return input_error(TOOL, f"target circuit is not unitary: {tprep.unsupported.reason}")
        target_circuit = _sim.build_circuit(tprep)
        details["target"] = "output state of the target circuit"
    else:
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
    for label in target_state.clifford.to_labels(mode="S"):
        value = float(np.real(actual.expectation_value(Pauli(label), qargs=sel)))
        if abs(value - 1.0) > 1e-9:
            violated.append({"stabilizer": label, "expected": 1.0, "actual": value})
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
    return CheckResult(
        TOOL,
        "fail",
        f"The circuit's state does not match the target ({len(violated)} of {k} target stabilizers violated).",
        metrics=metrics,
        findings=[
            Finding(
                "QA101",
                f"State does not match the target: target stabilizer {first['stabilizer']} has expectation "
                f"{first['actual']:g} instead of +1.",
                hint="Pauli labels are written with the last compared qubit on the left (Qiskit order).",
                data={"compared": "stabilizers", "violated_stabilizers": violated[:TOP_K]},
            )
        ]
        + info,
        details=details,
    )
