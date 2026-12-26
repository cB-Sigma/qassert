"""assert_state for dynamic circuits (mid-circuit measurement, reset, classical feed-forward).

The circuit is simulated exactly by :mod:`qassert.core._dynamic`; its output is
a classical-quantum state ``{c: p_c, rho_c}``: for every value ``c`` of the
classical bits, the probability ``p_c`` and the quantum state ``rho_c`` of the
qubits given that outcome. Final measurements (see
``_dynamic.trailing_measurements``) are left out of the quantum state, as for
static circuits, and included in the classical distribution.

What is compared:

* **Quantum target** (statevector, named state, circuit): on the compared qubits,

  - the *averaged* state ``rho = sum_c p_c rho_c`` (the state when the classical
    bits are ignored) must be within trace distance ``atol`` of the target, and
  - with ``per_outcome=True`` (the default) every outcome ``c`` with
    ``p_c > atol**2`` must have ``rho_c`` within trace distance ``atol`` of the
    target on its own. Outcomes that fail are listed in a QA109 finding.
    (An outcome of probability ``<= atol**2`` is an amplitude ``<= atol``, the
    same size as the leakage tolerated elsewhere.)

  The averaged test alone is much weaker than ``atol`` suggests. For a pure
  target ``|t>``, ``D(rho, t) >= 1 - <t|rho|t> = sum_c p_c (1 - F_c)`` and
  ``D(rho_c, t) <= sqrt(1 - F_c)``, so an average within ``atol`` only bounds
  each outcome by ``D(rho_c, t) <= sqrt(atol / p_c)``. Example: two outcomes of
  probability 1/2 left in ``ry(+-0.002)|0>`` instead of ``|0>`` are each at
  trace distance 1e-3, yet their average is at distance 1e-6.
  ``per_outcome`` therefore matters for outcomes of any probability, and names
  the failing ones. A global phase is not observable here;
  ``up_to_global_phase`` has no effect.
* **Probability dict with ``qubits=``**: computational-basis probabilities of
  those qubits in the averaged state (total-variation distance ``<= atol``), as
  for static circuits.
* **Probability dict over classical bits** (``clbits=`` given, or a dict target
  without ``qubits=`` on a dynamic circuit that has classical bits): the joint
  distribution of the classical bits at the end of the circuit, final
  measurements included, i.e. what ``counts`` would converge to. Keys are
  bitstrings with classical bit 0 rightmost (for ``clbits=[a, b, ...]``,
  ``clbits[0]`` rightmost); spaces and underscores are ignored, so Qiskit counts
  keys such as ``"1 01"`` are accepted for circuits whose classical registers
  do not overlap. Total-variation distance ``<= atol``.
"""

from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np
from qiskit import QuantumCircuit

from qassert.core import _dynamic as dyn
from qassert.core import _sim, states
from qassert.core._sim import BIT_ORDER_NOTE, MAX_STATEVECTOR_QUBITS, SINGLE_QUBIT_GATES, CircuitInputError, fmt
from qassert.engines.base import DYNAMIC
from qassert.engines.select import Strategy
from qassert.result import CheckResult, Finding, input_error

TOOL = "assert_state"

#: Rows listed in ``details.outcomes`` / ``details.distribution``.
MAX_OUTCOME_ROWS = 32
#: Failing outcomes for which a single-gate fix is searched.
MAX_OUTCOME_DIAGNOSES = 16
#: Classical-bit permutations are searched up to this many compared classical bits.
MAX_CLBIT_PERMUTATION = 6
#: Distinct classical outcomes enumerated for a classical distribution.
MAX_DISTRIBUTION_OUTCOMES = 2**20

#: The simulator may drop at most this much probability (loop tails, pruned branches) ...
MIN_MASS_TOL = 1e-20
#: ... and the total simulation error bound must stay below this fraction of ``atol``.
SLACK_FRACTION = 1e-3

CLBIT_ORDER_NOTE = (
    "Classical bitstrings have classical bit 0 rightmost (with clbits=[a, b, ...], clbits[0] rightmost). "
    "This is a Qiskit counts key with the spaces removed."
)
DYNAMIC_NOTE = (
    "The circuit is dynamic (mid-circuit measurement, reset or classical control): it was simulated exactly "
    "by enumerating every measurement outcome, no sampling."
)


def failure_result(
    tool: str,
    exc: Exception,
    *,
    metrics: dict[str, Any] | None = None,
    details: dict[str, Any] | None = None,
    info: list[Finding] | None = None,
    label: str | None = None,
) -> CheckResult:
    """CheckResult for a simulator exception (QA901 / QA902 / QA905)."""
    where = f" in circuit {label}" if label else ""
    location: dict[str, Any] = {}
    if label:
        location["circuit"] = label
    index = getattr(exc, "index", None)
    if index is not None:
        location["instruction"] = index
    extra = list(info or [])
    if isinstance(exc, dyn.DynamicUnsupported):
        message = f"Unsupported circuit feature{where}: {exc.reason}."
        return CheckResult(
            tool,
            "error",
            message,
            confidence="none",
            findings=[
                Finding(
                    "QA901",
                    message,
                    hint=exc.hint
                    or "Supported: gates, measure, reset, initialize, if_test/if_else, switch, while_loop, "
                    "for_loop, box, break/continue, store and classical expressions on bits, registers and "
                    "Bool/Uint/Float variables.",
                    location=location or None,
                )
            ],
        )
    if isinstance(exc, dyn.LoopNotTerminated):
        message = f"Not decided{where}: {exc.message}."
        return CheckResult(
            tool,
            "inconclusive",
            message,
            confidence="none",
            metrics=metrics or {},
            findings=[
                Finding(
                    "QA905",
                    message,
                    severity="warning",
                    hint=f"Loops are unrolled exactly for at most {dyn.MAX_LOOP_ITERATIONS} iterations; the "
                    "probability of still being in the loop must then be negligible. Check the loop's exit "
                    "condition, or bound the loop (for_loop with a break).",
                    location=location or None,
                    data={"remaining_probability": exc.remaining, "max_iterations": dyn.MAX_LOOP_ITERATIONS},
                )
            ]
            + extra,
            details=details or {},
        )
    assert isinstance(exc, dyn.DynamicTooLarge)
    message = exc.message if not label else f"Circuit {label}: {exc.message}"
    return CheckResult(
        tool,
        "inconclusive",
        message,
        confidence="none",
        metrics=metrics or {},
        findings=[Finding("QA902", message, severity="warning", hint=exc.hint)] + extra,
        details=details or {},
    )


SIMULATION_ERRORS = (dyn.DynamicUnsupported, dyn.DynamicTooLarge, dyn.LoopNotTerminated)


def _int_list(values: Any, limit: int, what: str) -> list[int] | str:
    try:
        out = [int(v) for v in values]
        if any(isinstance(v, bool) or int(v) != v for v in values):
            raise ValueError
    except (TypeError, ValueError):
        return f"{what} must be a list of indices, got {values!r}"
    if not out or len(set(out)) != len(out) or min(out) < 0 or max(out) >= limit:
        return f"{what}={out} is not a non-empty list of distinct indices in 0..{limit - 1}"
    return out


def classical_distribution(
    ensemble: dyn.Ensemble, finals: Sequence[tuple[int | None, int]]
) -> dict[int, float]:
    """Distribution of the classical bits after the final measurements ``finals``.

    ``finals`` lists ``(wire, clbit)`` in circuit order (``wire`` None: a qubit
    known to be |0>). A classical bit written several times keeps the last
    measurement, as in the circuit.
    """
    n = ensemble.num_wires
    last: dict[int, int | None] = {}
    for wire, clbit in finals:
        last[clbit] = wire
    wires = sorted({w for w in last.values() if w is not None})
    position = {w: j for j, w in enumerate(wires)}
    written = sum(1 << c for c in last)
    out: dict[int, float] = {}
    small = max(last, default=0) < 62
    for clbits, state in ensemble.branches:
        base = clbits & ~written
        if not wires:
            out[base] = out.get(base, 0.0) + dyn.probability(state)
            continue
        probs = np.abs(state) ** 2 if state.ndim == 1 else np.clip(np.real(np.diagonal(state)), 0.0, None)
        marginal = _sim.select_qubits(probs, wires, n).sum(axis=1)
        indices = np.flatnonzero(marginal > 0.0)
        if small:
            keys = np.zeros(indices.shape, dtype=np.int64)
            for clbit, wire in last.items():
                if wire is not None:
                    keys |= ((indices >> position[wire]) & 1) << clbit
            pairs = zip((keys | np.int64(0)).tolist(), marginal[indices].tolist())
        else:
            rows = []
            for x in indices.tolist():
                key = 0
                for clbit, wire in last.items():
                    if wire is not None and (x >> position[wire]) & 1:
                        key |= 1 << clbit
                rows.append(key)
            pairs = zip(rows, marginal[indices].tolist())
        for key, p in pairs:
            key |= base
            out[key] = out.get(key, 0.0) + p
        if len(out) > MAX_DISTRIBUTION_OUTCOMES:
            raise dyn.DynamicTooLarge(
                f"The classical distribution has more than {MAX_DISTRIBUTION_OUTCOMES} outcomes.",
                hint="Compare fewer classical bits (clbits=...), or a smaller instance.",
            )
    return out


def check(
    circuit: QuantumCircuit,
    target: Any,
    *,
    atol: float,
    up_to_global_phase: bool,
    qubits: Sequence[int] | None,
    apply_layout: bool,
    per_outcome: bool | None,
    clbits: Sequence[int] | None,
    session: Any,
) -> CheckResult:
    """assert_state through a dynamic-circuit engine (``session`` selects it).

    Arguments are validated by the caller where shared.
    """
    m = circuit.num_clbits
    try:
        plan = dyn.plan_wires(circuit, apply_layout)
    except CircuitInputError as exc:
        return input_error(TOOL, exc.message, exc.hint)
    physical = plan.physical
    n = plan.logical
    keep = list(range(n)) + [w for w in range(n, physical) if w in plan.busy]
    total = len(keep)
    has_layout = getattr(circuit, "layout", None) is not None
    layout_info: dict[str, Any] | None = None
    if plan.applied:
        layout = circuit.layout
        layout_info = {
            "applied": True,
            "logical_qubits": n,
            "physical_qubits": physical,
            "ancillas": physical - n,
            "ancillas_used_by_gates": total - n,
            "initial_physical_qubit_of_logical": list(layout.initial_index_layout(filter_ancillas=True)),
            "final_physical_qubit_of_logical": list(layout.final_index_layout(filter_ancillas=True)),
            "note": states.LAYOUT_APPLIED_NOTE,
        }
    elif has_layout:
        layout_info = {"applied": False, "physical_qubits": physical, "note": states.LAYOUT_NOTE}

    # ---- what is compared
    clsel: list[int] | None = None
    if clbits is not None:
        if m == 0:
            return input_error(TOOL, "clbits= was given but the circuit has no classical bits")
        parsed = _int_list(clbits, m, "clbits")
        if isinstance(parsed, str):
            return input_error(TOOL, parsed, hint=f"The circuit has {m} classical bit(s).")
        clsel = parsed
        if qubits is not None:
            return input_error(
                TOOL,
                "qubits= and clbits= cannot be combined",
                hint="clbits= compares the distribution of classical bits; qubits= compares the quantum state "
                "(or, with a dict target, the basis-state probabilities) of those qubits.",
            )
        if not isinstance(target, dict):
            return input_error(
                TOOL,
                "clbits= needs a {bitstring: probability} target",
                hint='Example: target={"00": 0.5, "11": 0.5}, clbits=[0, 1].',
            )
    elif isinstance(target, dict) and qubits is None and m > 0:
        clsel = list(range(m))
    classical = clsel is not None

    sel = states._parse_qubits(qubits, n, physical, layout_info)
    if isinstance(sel, CheckResult):
        return sel

    details: dict[str, Any] = {
        "bit_order": BIT_ORDER_NOTE,
        "atol": float(atol),
        "dynamic": True,
        "note": DYNAMIC_NOTE,
    }
    if layout_info is not None:
        details["layout"] = layout_info
        details["layout_note"] = layout_info["note"]
    metrics: dict[str, Any] = {"num_qubits": n, "num_clbits": m}
    if plan.applied:
        metrics["num_qubits_physical"] = physical

    choice = session.select([Strategy(DYNAMIC, (circuit,), num_qubits=total)])
    if choice is None:
        message = (
            f"The dynamic circuit has {total} qubits; dynamic circuits are simulated exactly up to "
            f"{MAX_STATEVECTOR_QUBITS} qubits."
        )
        return CheckResult(
            TOOL,
            "inconclusive",
            message,
            confidence="none",
            metrics=metrics,
            findings=[
                Finding(
                    "QA902", message, severity="warning", hint="Check a smaller instance of the same construction."
                )
            ],
            details=details,
        )

    # ---- simulate
    finals = dyn.trailing_measurements(circuit)
    qubit_map, perm = plan.compress(keep)
    mass_tol = max(min(dyn.LOOP_MASS_TOL, atol**3), MIN_MASS_TOL)
    try:
        ensemble = choice.engine.simulate_dynamic(
            circuit, qubit_map=qubit_map, num_wires=total, skip=sorted(finals), mass_tol=mass_tol
        ).permuted(perm)
    except SIMULATION_ERRORS as exc:
        return failure_result(TOOL, exc, metrics=metrics, details=details)
    if ensemble.slack > SLACK_FRACTION * atol:
        message = (
            f"The simulation dropped or merged probability {ensemble.slack:.3g}, too much to decide at "
            f"atol={atol:g}."
        )
        return CheckResult(
            TOOL,
            "inconclusive",
            message,
            confidence="none",
            metrics=metrics,
            findings=[Finding("QA903", message, severity="warning", hint="Use a larger atol.")],
            details=details,
        )
    details["method"] = "density_matrix" if ensemble.density else "branch_enumeration"
    details["num_branches"] = len(ensemble.branches)
    if ensemble.loop_iterations:
        details["loop_iterations"] = ensemble.loop_iterations
    if ensemble.dropped > 0:
        details["dropped_probability"] = ensemble.dropped
    try:
        if classical:
            assert clsel is not None
            index = {w: i for i, w in enumerate(keep)}
            final_wires = [(index.get(plan.measured(q)), c) for _i, (q, c) in sorted(finals.items())]
            return _classical_check(circuit, ensemble, final_wires, target, clsel, atol, metrics, details)
        details["qubits"] = sel
        details["up_to_global_phase"] = bool(up_to_global_phase)
        details["measurements_stripped"] = len(finals)
        if qubits is not None:
            details["qubit_order"] = "qubits[0] is qubit 0 (rightmost bit) of the compared state"
        info: list[Finding] = []
        if finals:
            info.append(
                Finding(
                    "QA103",
                    f"{len(finals)} final measurement(s) were removed; the state just before them was compared.",
                    severity="info",
                )
            )
        return _quantum_check(
            ensemble, target, sel, n, total, atol, per_outcome, m, qubits is not None, metrics, details, info,
            apply_layout,
        )
    except dyn.DynamicTooLarge as exc:
        return failure_result(TOOL, exc, metrics=metrics, details=details)


# --------------------------------------------------------------------------- classical distribution


def _registers(circuit: QuantumCircuit) -> list[dict[str, Any]]:
    index = {c: i for i, c in enumerate(circuit.clbits)}
    return [{"name": reg.name, "clbits": [index[b] for b in reg]} for reg in circuit.cregs]


def _classical_check(
    circuit: QuantumCircuit,
    ensemble: dyn.Ensemble,
    final_wires: list[tuple[int | None, int]],
    target: dict[Any, Any],
    clsel: list[int],
    atol: float,
    metrics: dict[str, Any],
    details: dict[str, Any],
) -> CheckResult:
    m = circuit.num_clbits
    w = len(clsel)
    info: list[Finding] = []
    for key in target:
        bits = key.replace(" ", "").replace("_", "") if isinstance(key, str) else None
        if bits is not None and len(bits) != w and not set(bits) - {"0", "1"}:
            hint = (
                f"For a dynamic circuit a dict target is the distribution of its {m} classical bit(s) "
                "(classical bit 0 rightmost), like Qiskit counts. Use clbits=[...] to compare some of them"
            )
            if len(bits) == circuit.num_qubits:
                hint += ", or qubits=[...] to compare basis-state probabilities of qubits instead"
            return input_error(
                TOOL,
                f"bitstring {key!r} has {len(bits)} bit(s) but {w} classical bit(s) are being compared",
                hint=hint + ".",
            )
    try:
        expected = states._parse_probabilities(target, w, atol, info)
    except states._TargetError as exc:
        message = exc.message.replace("qubit(s) are being compared", "classical bit(s) are being compared")
        return input_error(TOOL, message, "Keys are bitstrings of classical bits, classical bit 0 rightmost.")

    full = classical_distribution(ensemble, final_wires)
    total = sum(full.values())
    actual: dict[int, float] = {}
    for value, p in full.items():
        key = sum(((value >> c) & 1) << j for j, c in enumerate(clsel))
        actual[key] = actual.get(key, 0.0) + p / total

    def tv(dist: dict[int, float]) -> float:
        keys = set(dist) | set(expected)
        return 0.5 * float(sum(abs(dist.get(x, 0.0) - expected.get(x, 0.0)) for x in keys))

    distance = tv(actual)
    fidelity = min(float(sum(np.sqrt(actual.get(x, 0.0) * p) for x, p in expected.items()) ** 2), 1.0)
    rows = sorted(actual.items(), key=lambda item: (-round(item[1], 12), item[0]))
    details.update(
        {
            "compared": "classical_distribution",
            "clbits": clsel,
            "clbit_order": CLBIT_ORDER_NOTE,
            "classical_registers": _registers(circuit),
            "distribution": [
                {"clbits": dyn.clbit_string(x, w), "probability": p} for x, p in rows[:MAX_OUTCOME_ROWS] if p > 1e-15
            ],
            "distribution_truncated": len(rows) > MAX_OUTCOME_ROWS,
            "target": "probability distribution over classical bits",
        }
    )
    metrics.update(
        {
            "total_variation_distance": distance,
            "fidelity": fidelity,
            "num_outcomes": sum(1 for _x, p in rows if p > 1e-15),
            "num_clbits_compared": w,
        }
    )
    bits = "the classical bits" if clsel == list(range(m)) else f"classical bits {clsel}"
    if distance <= atol:
        return CheckResult(
            TOOL,
            "pass",
            f"The distribution of {bits} matches the target "
            f"(total-variation distance {fmt(distance)}).",
            metrics=metrics,
            findings=info,
            details=details,
        )

    keys = sorted(set(actual) | set(expected))
    diffs = sorted(keys, key=lambda x: (-round(abs(actual.get(x, 0.0) - expected.get(x, 0.0)), 12), x))
    top = [
        {"clbits": dyn.clbit_string(x, w), "expected": expected.get(x, 0.0), "actual": actual.get(x, 0.0)}
        for i, x in enumerate(diffs[: states.TOP_K])
        if i == 0 or abs(actual.get(x, 0.0) - expected.get(x, 0.0)) > 1e-12  # (atol may be below 1e-12)
    ]
    worst = top[0]
    findings = [
        Finding(
            "QA110",
            f"The distribution of {bits} does not match the target (total-variation distance "
            f"{fmt(distance)}). Largest difference at outcome {worst['clbits']}: expected probability "
            f"{fmt(worst['expected'])}, got {fmt(worst['actual'])}.",
            hint="Outcomes are classical bitstrings with classical bit 0 rightmost, final measurements included.",
            data={"bit_order": "classical bit 0 is the rightmost bit", "top_differences": top},
        )
    ]

    def permuted(perm: Sequence[int]) -> dict[int, float]:
        out: dict[int, float] = {}
        for x, p in actual.items():
            y = sum(((x >> i) & 1) << perm[i] for i in range(w))
            out[y] = out.get(y, 0.0) + p
        return out

    found: tuple[int, ...] | None = None
    reverse = tuple(range(w - 1, -1, -1))
    if w >= 2 and tv(permuted(reverse)) <= atol:
        found = reverse
    elif 2 < w <= MAX_CLBIT_PERMUTATION:
        for perm in itertools.permutations(range(w)):
            if perm in (tuple(range(w)), reverse):
                continue
            if tv(permuted(perm)) <= atol:
                found = perm
                break
    if found is not None:
        mapping = {int(clsel[i]): int(clsel[found[i]]) for i in range(w) if found[i] != i}
        if found == reverse:
            message = "The distribution matches the target with the classical bit order reversed."
            hint = (
                "Classical bit 0 is the rightmost character of an outcome string. Reverse the target's "
                "bitstrings, or measure into the classical bits in the opposite order."
            )
        else:
            moves = ", ".join(f"{a}->{b}" for a, b in mapping.items())
            message = f"The distribution matches the target after relabelling classical bits ({moves})."
            hint = (
                f"What the target expects in classical bit b is written to classical bit a for each a->b in: "
                f"{moves}. Swap those classical bits in the measurements (or in the target)."
            )
        findings.append(
            Finding(
                "QA102",
                message,
                hint=hint,
                data={
                    "kind": "reversed_clbits" if found == reverse else "clbit_permutation",
                    "permutation": list(found),
                    "circuit_clbit_to_target_clbit": mapping,
                },
            )
        )
    summary = (
        f"The distribution of {bits} does not match the target "
        f"(total-variation distance {fmt(distance)})"
    )
    summary += f"; likely cause: {findings[1].message}" if len(findings) > 1 else "."
    return CheckResult(TOOL, "fail", summary, metrics=metrics, findings=findings + info, details=details)


# --------------------------------------------------------------------------- quantum state


def _scaled(op: tuple[str, np.ndarray], p: float) -> tuple[str, np.ndarray]:
    kind, mat = op
    return (kind, mat / np.sqrt(p)) if kind == "factor" else (kind, mat / p)


def _fidelity(op: tuple[str, np.ndarray], t: np.ndarray) -> float:
    """<t| A |t> for ``A`` given as a factor or a dense matrix."""
    kind, mat = op
    if kind == "factor":
        return float(np.sum(np.abs(t.conj() @ mat) ** 2))
    return float(np.real(t.conj() @ mat @ t))


def _quantum_check(
    ensemble: dyn.Ensemble,
    target: Any,
    sel: list[int],
    n: int,
    total: int,
    atol: float,
    per_outcome: bool | None,
    m: int,
    explicit_qubits: bool,
    metrics: dict[str, Any],
    details: dict[str, Any],
    info: list[Finding],
    apply_layout: bool = True,
) -> CheckResult:
    k = len(sel)
    density = ensemble.density
    metrics["num_qubits_compared"] = k
    try:
        tgt = states._resolve_target(target, k, n, atol, apply_layout)
    except states._TargetError as exc:
        return input_error(TOOL, exc.message, exc.hint)
    if tgt.renormalised is not None:
        info.append(tgt.renormalised)
    is_subset = k < n
    if is_subset and k > states.MAX_SUBSET_QUBITS:
        raise dyn.DynamicTooLarge(
            f"Subset of {k} qubits is too large for a reduced-density-matrix comparison "
            f"(limit {states.MAX_SUBSET_QUBITS}).",
            hint="Check fewer qubits at a time, or all qubits at once.",
        )

    # ---- transpiler ancillas (wires n..total-1) must be |0>; then they are projected out
    branches = ensemble.branches
    if total > n:
        dim = 2**n
        if density:
            leak = float(sum(np.real(np.trace(s[dim:, dim:])) for _c, s in branches))
        else:
            leak = float(sum(np.sum(np.abs(s[dim:]) ** 2) for _c, s in branches))
        if np.sqrt(max(leak, 0.0)) > atol:
            message = (
                f"The transpiled circuit does not return its ancilla qubits to |0>: with probability {fmt(leak)} "
                f"at least one ancilla is measured as 1 (allowed: atol**2 = {atol * atol:g})."
            )
            metrics["ancilla_leakage"] = leak
            return CheckResult(
                TOOL,
                "fail",
                message,
                metrics=metrics,
                findings=[
                    Finding(
                        "QA108",
                        message,
                        hint="The circuit's layout says only the original qubits carry the state, yet operations "
                        "leave population on an ancilla. Pass apply_layout=False to compare the physical qubits "
                        "as they are.",
                        data={"ancilla_leakage": leak},
                    )
                ]
                + info,
                details=details,
            )
        branches = [(c, s[:dim, :dim] if density else s[:dim]) for c, s in branches]

    groups: dict[int, list[np.ndarray]] = {}
    for c, s in branches:
        groups.setdefault(c, []).append(s)
    everything = [s for _c, s in branches]
    p_total = dyn.group_probability(everything)
    probabilities_target = tgt.kind == "probabilities"
    dense_ok = 2**k <= dyn.MAX_DENSE_DIM

    def compare_dense(rho: np.ndarray) -> states._Comparison:
        return states._compare(rho, tgt, atol, True)

    average: np.ndarray | None = None
    if dense_ok:
        average = dyn.group_density(everything, sel, n, density) / p_total
        cmp = compare_dense(average)
    elif probabilities_target:
        probs = sum(np.sum(np.abs(_sim.select_qubits(s, sel, n)) ** 2, axis=1) for s in everything) / p_total
        tv = 0.5 * float(np.sum(np.abs(probs - tgt.values)))
        fid = min(float(np.sum(np.sqrt(probs * tgt.values)) ** 2), 1.0)
        cmp = states._Comparison(tv <= atol, fid, tv, phase_free_match=tv <= atol)
    else:
        op = dyn.group_operator(everything, sel, n, density)
        assert op is not None
        op = _scaled(op, p_total)
        dist = dyn.half_trace_norm(op, ("factor", tgt.values.reshape(-1, 1)))
        cmp = states._Comparison(dist <= atol, min(max(_fidelity(op, tgt.values), 0.0), 1.0), dist)

    if probabilities_target:
        details["compared"] = "probabilities"
    elif is_subset:
        details["compared"] = "reduced_density_matrix"
    else:
        details["compared"] = "density_matrix"
    details["target"] = tgt.description
    if abs(tgt.norm - 1.0) > states.NORM_NOISE:
        details["target_renormalised_from"] = tgt.norm
    metrics["fidelity"] = cmp.fidelity
    metrics["trace_distance"] = cmp.trace_distance
    metrics["num_outcomes"] = len(groups)

    # ---- per classical outcome
    use_outcomes = not probabilities_target and (per_outcome is None or bool(per_outcome))
    details["per_outcome"] = bool(use_outcomes)
    # An outcome is certified only if what the simulator dropped is negligible relative to it.
    floor = max(atol * atol, ensemble.dropped / (SLACK_FRACTION * atol))
    rows: list[dict[str, Any]] = []
    failing: list[dict[str, Any]] = []
    ignored = 0
    if not probabilities_target:
        tgt_op = ("factor", tgt.values.reshape(-1, 1))
        for c, group in groups.items():
            p = dyn.group_probability(group)
            row: dict[str, Any] = {"clbits": dyn.clbit_string(c, m), "probability": p / p_total}
            if p <= floor:
                ignored += 1
                row["ignored"] = True
                rows.append(row)
                continue
            op = dyn.group_operator(group, sel, n, density)
            assert op is not None
            op = _scaled(op, p)
            dist = dyn.half_trace_norm(op, tgt_op)
            row["fidelity"] = min(max(_fidelity(op, tgt.values), 0.0), 1.0)
            row["trace_distance"] = dist
            row["matches"] = bool(dist <= atol)
            rows.append(row)
            if not row["matches"]:
                failing.append({"key": c, "row": row})
        checked = [r for r in rows if "matches" in r]
        if checked:
            metrics["min_outcome_fidelity"] = min(r["fidelity"] for r in checked)
            metrics["max_outcome_trace_distance"] = max(r["trace_distance"] for r in checked)
        metrics["num_outcomes_failing"] = len(failing)
        shown = sorted(rows, key=lambda r: (-round(r["probability"], 12), r["clbits"]))
        details["outcomes"] = shown[:MAX_OUTCOME_ROWS]
        details["outcomes_truncated"] = len(shown) > MAX_OUTCOME_ROWS
        details["outcomes_ignored_below_probability"] = floor
        details["clbit_order"] = CLBIT_ORDER_NOTE
    elif per_outcome:
        details["per_outcome_note"] = "per_outcome applies to state targets only; probabilities were averaged."

    what = "probabilities" if probabilities_target else "state"
    verb_ok, verb_bad = ("match", "do not match") if probabilities_target else ("matches", "does not match")
    scope = f" on qubits {sel}" if explicit_qubits else ""
    outcomes_ok = not (use_outcomes and failing)
    if cmp.match and outcomes_ok:
        tail = ""
        if not probabilities_target and len(groups) > 1:
            tail = (
                f" for every one of the {len(groups) - ignored} measurement outcome(s)"
                if use_outcomes
                else " averaged over the measurement outcomes"
            )
        findings = list(info)
        if failing:  # only possible with per_outcome=False
            findings.insert(0, _outcome_finding(failing, groups, tgt, sel, n, k, m, density, atol, "warning"))
        return CheckResult(
            TOOL,
            "pass",
            f"The circuit's {what}{scope} {verb_ok} the target{tail} (fidelity {fmt(cmp.fidelity)}).",
            metrics=metrics,
            findings=findings,
            details=details,
        )

    findings: list[Finding] = []
    if not cmp.match:
        if average is not None:
            findings.append(states._mismatch_finding(average, tgt, cmp, k, True))
        else:
            findings.append(
                Finding(
                    "QA101",
                    f"State does not match the target (fidelity {fmt(cmp.fidelity)}, trace distance "
                    f"{fmt(cmp.trace_distance)}).",
                )
            )
        findings[0].message = findings[0].message.replace(
            "State does not match", "The state averaged over the measurement outcomes does not match", 1
        )
    if failing:
        findings.append(
            _outcome_finding(failing, groups, tgt, sel, n, k, m, density, atol, "error" if use_outcomes else "warning")
        )
    if average is not None and not cmp.match:

        def matches(candidate: np.ndarray) -> bool:
            return compare_dense(candidate).match

        perm = states._permutation_finding(average, matches, sel, tgt, atol)
        if perm is not None:
            findings.append(perm)
        if k <= states.MAX_CORRECTION_QUBITS:
            found = []
            for pos in range(k):
                for name, gate in SINGLE_QUBIT_GATES.items():
                    if matches(states._apply_gate(average, gate, pos, k)):
                        found.append({"gate": name, "qubit": int(sel[pos]), "position": "end"})
            if found:
                first = found[0]
                findings.append(
                    Finding(
                        "QA106",
                        f"The averaged state matches the target after applying {first['gate'].upper()} on qubit "
                        f"{first['qubit']} at the end of the circuit.",
                        hint=f"A single {first['gate'].upper()} gate on qubit {first['qubit']} is probably missing "
                        "or extra near the end of the circuit (for every measurement outcome).",
                        data={**first, "all_matches": found},
                    )
                )
    if not cmp.match:
        summary = (
            f"The circuit's {what}{scope} {verb_bad} the target (fidelity {fmt(cmp.fidelity)} averaged over "
            f"the measurement outcomes)"
        )
        if failing and not probabilities_target:
            summary += f"; {len(failing)} of {len(rows) - ignored} outcome(s) fail"
        summary += f"; likely cause: {findings[1].message}" if len(findings) > 1 else "."
    else:
        summary = (
            f"The circuit's state{scope} fails for {len(failing)} of {len(rows) - ignored} measurement outcome(s): "
            f"{findings[0].message}"
        )
    return CheckResult(TOOL, "fail", summary, metrics=metrics, findings=findings + info, details=details)


def _outcome_finding(
    failing: list[dict[str, Any]],
    groups: dict[int, list[np.ndarray]],
    tgt: Any,
    sel: list[int],
    n: int,
    k: int,
    m: int,
    density: bool,
    atol: float,
    severity: str,
) -> Finding:
    """QA109: which classical outcomes leave the wrong state, and a one-gate fix for each when there is one."""
    ordered = sorted(failing, key=lambda f: (-round(f["row"]["probability"], 12), f["key"]))
    rows = []
    for item in ordered[:MAX_OUTCOME_ROWS]:
        row = dict(item["row"])
        if len(rows) < MAX_OUTCOME_DIAGNOSES and 2**k <= dyn.MAX_DENSE_DIM and k <= states.MAX_CORRECTION_QUBITS:
            group = groups[item["key"]]
            rho = dyn.group_density(group, sel, n, density) / dyn.group_probability(group)
            for pos in range(k):
                for name, gate in SINGLE_QUBIT_GATES.items():
                    if states._compare(states._apply_gate(rho, gate, pos, k), tgt, atol, True).match:
                        row["fix"] = {"gate": name, "qubit": int(sel[pos])}
                        break
                if "fix" in row:
                    break
        rows.append(row)
    names = ", ".join(r["clbits"] or "(no classical bits)" for r in rows[:6])
    if len(ordered) > 6:
        names += f", and {len(ordered) - 6} more"
    first = rows[0]
    message = (
        f"The state does not match the target for {len(ordered)} measurement outcome(s): {names}. "
        f"Outcome {first['clbits']} (probability {fmt(first['probability'])}) has fidelity {fmt(first['fidelity'])}"
    )
    hint = "Each listed outcome is a value of the classical bits (classical bit 0 rightmost)."
    fixes = [r for r in rows if "fix" in r]
    if fixes:
        f0 = fixes[0]
        message += (
            f"; outcome {f0['clbits']} matches after applying {f0['fix']['gate'].upper()} on qubit "
            f"{f0['fix']['qubit']}"
        )
        hint += (
            " For the outcomes with a 'fix', one gate conditioned on that outcome repairs the state: a "
            "classically-controlled correction is probably missing, extra, or conditioned on the wrong value."
        )
    return Finding(
        "QA109",
        message + ".",
        severity=severity,  # type: ignore[arg-type]
        hint=hint,
        data={"outcomes": rows, "num_failing": len(ordered), "clbit_order": "classical bit 0 is the rightmost bit"},
    )
