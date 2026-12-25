"""equiv: do two circuits implement the same unitary?

Both circuits are first brought to a common form:

* final measurements, barriers and delays are removed (the unitaries *before*
  measurement are compared);
* a transpiled circuit (one with a ``.layout``) is mapped back to its original
  qubit order, including the routing permutation, exactly like
  ``Operator.from_circuit``;
* the narrower circuit is padded with idle qubits. Extra qubits (ancillas) must
  therefore be left unchanged: ``b == a (x) identity``.

Methods:

* ``"operator"`` - dense unitaries (up to ``MAX_OPERATOR_QUBITS`` qubits),
  compared entry by entry after aligning the global phase: equivalent iff
  ``max |U_b - e^{i*theta} U_a| <= atol``. Confidence ``exact``.
* ``"qcec"`` - MQT QCEC decision-diagram / ZX checkers, run in a worker process
  that is killed at the timeout. Confidence ``formal``; only ``equivalent``,
  ``equivalent_up_to_global_phase`` and ``not_equivalent`` are treated as
  verdicts. Every other outcome is ``inconclusive``.
* ``"auto"`` - operator up to ``AUTO_OPERATOR_QUBITS`` qubits, QCEC above.

Bitstrings and qubit indices in the result use the common (original/virtual)
qubit order, Qiskit little-endian: qubit 0 is the rightmost bit.
"""

from __future__ import annotations

import itertools
import math
import numbers
from typing import Any

import numpy as np
from qiskit import QuantumCircuit

from qassert.core import _sim
from qassert.core._sim import (
    BIT_ORDER_NOTE,
    SINGLE_QUBIT_GATES,
    CircuitInputError,
    Prepared,
    Unsupported,
    bitstring,
    fmt,
)
from qassert.result import CheckResult, Finding, input_error

TOOL = "equiv"

#: "auto" uses dense operators up to this width and QCEC above it.
AUTO_OPERATOR_QUBITS = 10
#: Largest width for method="operator" and for counterexample search.
MAX_OPERATOR_QUBITS = 12
#: Qubit permutations (QA202) are searched exhaustively up to this width.
MAX_PERMUTATION_QUBITS = 8
#: Single-gate differences (QA203) are searched up to this width.
MAX_SINGLE_GATE_QUBITS = 10
#: The exact global phase after a QCEC verdict is measured up to this width.
MAX_PHASE_QUBITS = 20
#: Basis inputs are probed for a counterexample after QCEC up to this width.
MAX_PROBE_QUBITS = 16
#: Amplitudes listed per output state in a counterexample.
TOP_K = 8
#: Extra seconds granted to the QCEC worker process for start-up.
QCEC_GRACE_SECONDS = 2.0
#: Fixed seed for QCEC's random stimuli (0 would mean "non-deterministic").
QCEC_SEED = 1

METHODS = ("auto", "operator", "qcec")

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


# --------------------------------------------------------------------------- operator maths


def _compare_unitaries(ua: np.ndarray, ub: np.ndarray) -> tuple[float, float, float]:
    """Return (process fidelity, best global phase theta, max |U_b - e^{i theta} U_a|)."""
    dim = ua.shape[0]
    tr = complex(np.vdot(ua, ub)) / dim
    theta = float(np.angle(tr)) if abs(tr) > 1e-12 else 0.0
    dist = float(np.max(np.abs(ub - np.exp(1j * theta) * ua)))
    return min(abs(tr) ** 2, 1.0), theta, dist


def _same(ua: np.ndarray, ub: np.ndarray, atol: float, up_to_global_phase: bool) -> bool:
    if up_to_global_phase:
        return _compare_unitaries(ua, ub)[2] <= atol
    return float(np.max(np.abs(ub - ua))) <= atol


def _conjugate_permutation(u: np.ndarray, perm: tuple[int, ...], n: int) -> np.ndarray:
    """``P U P^dagger`` where P relabels qubit ``i`` to ``perm[i]``."""
    rows = _sim.permute_qubits(u, perm, n)
    return _sim.permute_qubits(rows.T, perm, n).T


def _permutation_finding(
    ua: np.ndarray, ub: np.ndarray, n: int, atol: float, up_to_global_phase: bool
) -> Finding | None:
    """QA202: reversal first, then all other permutations in lexicographic order."""
    if n < 2:
        return None
    reverse = tuple(range(n - 1, -1, -1))
    identity = tuple(range(n))
    perms = [reverse]
    if 2 < n <= MAX_PERMUTATION_QUBITS:
        perms += [p for p in itertools.permutations(range(n)) if p not in (identity, reverse)]
    # Cheap necessary condition, evaluated for many permutations at once:
    # P U_a P^dagger = e^{i theta} U_b  implies  |<P U_a r, U_b P r>| = 1 for any unit vector r.
    dim = 2**n
    rng = np.random.default_rng(20240229)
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
        scores = np.abs(np.einsum("px,px->p", p_image.conj(), p_probe @ ub.T))
        for index in np.flatnonzero(np.abs(scores - 1.0) <= 1e-6):
            perm = chunk[int(index)]
            if _same(_conjugate_permutation(ua, perm, n), ub, atol, up_to_global_phase):
                found = perm
                break
        if found is not None:
            break
    if found is None:
        return None
    moves = ", ".join(f"{i}->{j}" for i, j in enumerate(found) if i != j)
    if found == reverse:
        message = "b equals a with the qubit order reversed."
        hint = (
            "Qiskit is little-endian (qubit 0 is the rightmost bit). One circuit uses the opposite "
            "qubit order: reverse its qubit indices (circuit.reverse_bits())."
        )
    else:
        message = f"b equals a after relabelling qubits ({moves})."
        hint = f"Each a->b in [{moves}] means: qubit a of circuit a plays the role of qubit b in circuit b."
    return Finding(
        "QA202",
        message,
        hint=hint,
        data={
            "kind": "reversed" if found == reverse else "permutation",
            "permutation": list(found),
            "convention": "permutation[i] = j: qubit i of circuit a corresponds to qubit j of circuit b",
        },
    )


def _single_gate_finding(
    ua: np.ndarray, ub: np.ndarray, n: int, atol: float, up_to_global_phase: bool
) -> Finding | None:
    """QA203: ``b == a`` with one extra gate at the start, then at the end
    (qubit ascending, gates in the order x, y, z, h, s, sdg, t, tdg)."""
    found: list[dict[str, Any]] = []
    for position in ("start", "end"):
        for qubit in range(n):
            for name, gate in SINGLE_QUBIT_GATES.items():
                if position == "start":  # U_a . G
                    candidate = _sim.apply_matrix(ua.T, gate.T, [qubit], n).T
                else:  # G . U_a
                    candidate = _sim.apply_matrix(ua, gate, [qubit], n)
                if _same(candidate, ub, atol, up_to_global_phase):
                    found.append({"gate": name, "qubit": qubit, "position": position})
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


def _counterexample(ua: np.ndarray, ub: np.ndarray, n: int, strict_phase: bool) -> dict[str, Any]:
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
    if 1.0 - fid[worst] > 1e-9:
        return _cex_record("basis", [worst], ua[:, worst], ub[:, worst], n)
    phases = overlaps / np.abs(overlaps)
    x1 = 0
    x2 = _sim.top_indices(np.abs(phases - phases[x1]), 1)[0]
    if abs(phases[x2] - phases[x1]) > 1e-9:
        out_a = (ua[:, x1] + ua[:, x2]) / math.sqrt(2)
        out_b = (ub[:, x1] + ub[:, x2]) / math.sqrt(2)
        return _cex_record("superposition", [x1, x2], out_a, out_b, n)
    record = _cex_record("basis", [x1], ua[:, x1], ub[:, x1], n)
    if strict_phase:
        record["output_phase_difference_radians"] = float(np.angle(phases[x1]))
    # No basis input (or pair of basis inputs) separates the circuits: they differ only by a
    # global phase (strict_phase) or by a small numerical amount. This input is not a witness.
    record["separates_outputs"] = False
    return record


def _cex_record(kind: str, inputs: list[int], out_a: np.ndarray, out_b: np.ndarray, n: int) -> dict[str, Any]:
    labels = [bitstring(x, n) for x in inputs]
    return {
        "input_kind": kind,
        "input": labels[0] if kind == "basis" else f"(|{labels[0]}> + |{labels[1]}>)/sqrt(2)",
        "input_basis_states": labels,
        "output_fidelity": float(min(abs(np.vdot(out_a, out_b)) ** 2, 1.0)),
        "output_a": _sim.top_amplitudes(out_a, n, TOP_K),
        "output_b": _sim.top_amplitudes(out_b, n, TOP_K),
        "bit_order": "qubit 0 is the rightmost bit",
    }


def _not_equivalent_finding(cex: dict[str, Any] | None, process_fidelity: float | None) -> Finding:
    message = "The circuits implement different unitaries"
    if process_fidelity is not None:
        message += f" (process fidelity {fmt(process_fidelity)})"
    message += "."
    data: dict[str, Any] = {}
    if cex is not None:
        data["counterexample"] = cex
        top_a = cex["output_a"][0]["basis"] if cex["output_a"] else "?"
        top_b = cex["output_b"][0]["basis"] if cex["output_b"] else "?"
        if cex.get("separates_outputs") is False:
            message += (
                " The difference is small or a pure phase: every computational-basis input gives the same "
                "output to within 1e-9 in fidelity, so no basis-state counterexample exists "
                "(see metrics.max_entry_difference)."
            )
        elif cex["input_kind"] == "basis":
            message += (
                f" Counterexample: on input |{cex['input']}> the outputs have fidelity "
                f"{fmt(cex['output_fidelity'])} (a's most likely outcome |{top_a}>, b's |{top_b}>)."
            )
        else:
            message += (
                " Every basis input gives the same output up to a phase, but those phases differ between "
                f"inputs: on input {cex['input']} the outputs have fidelity {fmt(cex['output_fidelity'])}."
            )
    return Finding("QA201", message, data=data or None)


# --------------------------------------------------------------------------- QCEC


def _run_qcec(a: QuantumCircuit, b: QuantumCircuit, timeout: float) -> tuple[str, str | None]:
    """Run QCEC in a killable worker. Returns (EquivalenceCriterion name | 'timeout' | 'error', message)."""
    try:
        from mqt.qcec import verify_with_hard_timeout
    except ImportError as exc:
        return "error", f"mqt.qcec is not available: {exc}"
    try:
        result = verify_with_hard_timeout(a, b, timeout + QCEC_GRACE_SECONDS, timeout=float(timeout), seed=QCEC_SEED)
    except TimeoutError:
        return "timeout", f"QCEC did not finish within {timeout:g} s"
    except Exception as exc:  # noqa: BLE001 - worker failures must not crash the check
        lines = [line for line in str(exc).strip().splitlines() if line.strip()]
        return "error", lines[-1] if lines else type(exc).__name__
    return str(result.get("equivalence", "no_information")), None


def _basis_state(index: int, n: int) -> np.ndarray:
    state = np.zeros(2**n, dtype=complex)
    state[index] = 1.0
    return state


def _probe_counterexample(pa: Prepared, pb: Prepared, n: int) -> dict[str, Any] | None:
    """Simulate |0..0> and each single-excitation input; return the worst if any differs."""
    best: tuple[float, int, np.ndarray, np.ndarray] | None = None
    for x in [0] + [1 << q for q in range(n)]:
        out_a = _sim.simulate(pa, _basis_state(x, n))
        out_b = _sim.simulate(pb, _basis_state(x, n))
        if isinstance(out_a, Unsupported) or isinstance(out_b, Unsupported):
            return None
        fid = round(min(abs(np.vdot(out_a, out_b)) ** 2, 1.0), 12)
        if best is None or fid < best[0]:
            best = (fid, x, out_a, out_b)
    if best is None or 1.0 - best[0] <= 1e-9:
        return None
    record = _cex_record("basis", [best[1]], best[2], best[3], n)
    record["search"] = "probed |0...0> and single-excitation inputs only"
    return record


# --------------------------------------------------------------------------- entry point


def equiv(
    a: QuantumCircuit,
    b: QuantumCircuit,
    *,
    up_to_global_phase: bool = True,
    method: str = "auto",
    timeout: float = 30.0,
    atol: float = 1e-8,
) -> CheckResult:
    """Check whether circuits ``a`` and ``b`` implement the same unitary.

    ``method`` is ``"auto"``, ``"operator"`` or ``"qcec"`` (see module docstring).
    ``timeout`` (seconds) bounds the QCEC run. ``atol`` is the entrywise tolerance
    of the operator comparison; QCEC uses its own numerical tolerance.
    """
    if method not in METHODS:
        return input_error(TOOL, f"unknown method {method!r}", hint="Use one of: " + ", ".join(METHODS) + ".")
    for name, value in (("timeout", timeout), ("atol", atol)):
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or value <= 0:
            return input_error(TOOL, f"{name} must be a positive finite number, got {value!r}")
    timeout, atol = float(timeout), float(atol)

    prepared: list[Prepared] = []
    for label, circuit in (("a", a), ("b", b)):
        try:
            prep = _sim.prepare(circuit, allow_state_prep=False, what=f"circuit {label}")
            if prep.num_qubits == 0:
                return input_error(TOOL, f"circuit {label} has no qubits")
            if prep.unsupported is None:
                prep = _sim.to_virtual_order(circuit, prep)
        except CircuitInputError as exc:
            return input_error(TOOL, exc.message, exc.hint)
        if prep.unsupported is not None:
            return _unsupported(label, prep.unsupported)
        prepared.append(prep)
    pa, pb = prepared
    na, nb = pa.num_qubits, pb.num_qubits
    n = max(na, nb)
    pa.num_qubits = pb.num_qubits = n

    metrics: dict[str, Any] = {"num_qubits_a": na, "num_qubits_b": nb}
    details: dict[str, Any] = {
        "bit_order": BIT_ORDER_NOTE,
        "num_qubits_compared": n,
        "up_to_global_phase": bool(up_to_global_phase),
        "layout_applied": {"a": getattr(a, "layout", None) is not None, "b": getattr(b, "layout", None) is not None},
    }
    if na != nb:
        details["padding"] = (
            f"circuit {'a' if na < nb else 'b'} was padded with {abs(na - nb)} idle qubit(s); "
            "the extra qubits must be left unchanged by the other circuit"
        )
    info: list[Finding] = []
    stripped = pa.stripped_measurements + pb.stripped_measurements
    if stripped:
        details["measurements_stripped"] = {"a": pa.stripped_measurements, "b": pb.stripped_measurements}
        info.append(
            Finding(
                "QA103",
                f"{stripped} final measurement(s) were removed; the unitaries before measurement were compared.",
                severity="info",
            )
        )

    use_operator = method == "operator" or (method == "auto" and n <= AUTO_OPERATOR_QUBITS)
    if use_operator and n > MAX_OPERATOR_QUBITS:
        message = f"{n} qubits is too large for method='operator' (limit {MAX_OPERATOR_QUBITS})."
        return CheckResult(
            TOOL,
            "inconclusive",
            message,
            confidence="none",
            metrics=metrics,
            findings=[Finding("QA902", message, severity="warning", hint="Use method='auto' or method='qcec'.")] + info,
            details=details,
        )
    if use_operator:
        details["method"] = "operator"
        details["atol"] = float(atol)
        return _operator_check(pa, pb, n, atol, up_to_global_phase, metrics, details, info)
    details["method"] = "qcec"
    details["timeout_seconds"] = float(timeout)
    return _qcec_check(pa, pb, n, atol, up_to_global_phase, timeout, metrics, details, info)


def _unsupported(label: str, problem: Unsupported) -> CheckResult:
    message = f"Unsupported feature in circuit {label}: {problem.reason}."
    return CheckResult(
        TOOL,
        "error",
        message,
        confidence="none",
        findings=[
            Finding(
                "QA901",
                message,
                hint="equiv compares unitaries: only gates and final measurements are supported "
                "(no mid-circuit measurement, reset, initialize or classical control).",
                location={"circuit": label, "instruction": problem.index},
            )
        ],
    )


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


def _diagnose(
    ua: np.ndarray, ub: np.ndarray, n: int, atol: float, up_to_global_phase: bool, process_fidelity: float
) -> list[Finding]:
    """QA201 with counterexample, then QA202 and QA203 when they hold."""
    findings = [_not_equivalent_finding(_counterexample(ua, ub, n, not up_to_global_phase), process_fidelity)]
    perm = _permutation_finding(ua, ub, n, atol, up_to_global_phase)
    if perm is not None:
        findings.append(perm)
    if n <= MAX_SINGLE_GATE_QUBITS:
        gate = _single_gate_finding(ua, ub, n, atol, up_to_global_phase)
        if gate is not None:
            findings.append(gate)
    return findings


def _operator_check(
    pa: Prepared,
    pb: Prepared,
    n: int,
    atol: float,
    up_to_global_phase: bool,
    metrics: dict[str, Any],
    details: dict[str, Any],
    info: list[Finding],
) -> CheckResult:
    ua, ub = _sim.unitary(pa), _sim.unitary(pb)
    for label, result in (("a", ua), ("b", ub)):
        if isinstance(result, Unsupported):
            return _unsupported(label, result)
    assert isinstance(ua, np.ndarray) and isinstance(ub, np.ndarray)
    process_fidelity, theta, dist = _compare_unitaries(ua, ub)
    metrics["process_fidelity"] = process_fidelity
    metrics["max_entry_difference"] = dist
    if dist <= atol:
        exact = float(np.max(np.abs(ub - ua))) <= atol
        if exact:
            return CheckResult(
                TOOL, "pass", "The circuits are equivalent.", metrics=metrics, findings=info, details=details
            )
        details["global_phase_radians"] = theta
        finding = _phase_only_finding(theta, up_to_global_phase)
        if up_to_global_phase:
            return CheckResult(
                TOOL,
                "pass",
                f"The circuits are equivalent up to a global phase ({fmt(theta)} rad).",
                metrics=metrics,
                findings=[finding] + info,
                details=details,
            )
        return CheckResult(
            TOOL,
            "fail",
            f"The circuits differ by a global phase ({fmt(theta)} rad) and up_to_global_phase=False.",
            metrics=metrics,
            findings=[finding] + info,
            details=details,
        )
    findings = _diagnose(ua, ub, n, atol, up_to_global_phase, process_fidelity)
    summary = f"The circuits are not equivalent (process fidelity {fmt(process_fidelity)})"
    summary += f"; likely cause: {findings[1].message}" if len(findings) > 1 else "."
    return CheckResult(TOOL, "fail", summary, metrics=metrics, findings=findings + info, details=details)


def _qcec_check(
    pa: Prepared,
    pb: Prepared,
    n: int,
    atol: float,
    up_to_global_phase: bool,
    timeout: float,
    metrics: dict[str, Any],
    details: dict[str, Any],
    info: list[Finding],
) -> CheckResult:
    raw, message = _run_qcec(_sim.build_circuit(pa), _sim.build_circuit(pb), timeout)
    outcome = QCEC_OUTCOMES.get(raw, "inconclusive")

    def inconclusive(code: str, text: str, confidence: str, hint: str | None = None) -> CheckResult:
        return CheckResult(
            TOOL,
            "inconclusive",
            text,
            confidence=confidence,  # type: ignore[arg-type]
            metrics=metrics,
            findings=[Finding(code, text, severity="warning", hint=hint)] + info,
            details=details,
        )

    if outcome == "inconclusive":
        details["qcec_outcome"] = raw
        smaller = f"Try a longer timeout, or check a smaller instance (<= {MAX_OPERATOR_QUBITS} qubits) exactly."
        if raw == "timeout":
            return inconclusive("QA903", f"{message}; equivalence is undecided.", "none", smaller)
        if raw == "error":
            return inconclusive("QA903", f"QCEC could not check the circuits: {message}", "none")
        if raw == "probably_equivalent":
            return inconclusive(
                "QA903",
                "QCEC found no difference in random simulations but could not prove equivalence "
                "(probably equivalent).",
                "heuristic",
                smaller,
            )
        if raw == "probably_not_equivalent":
            return inconclusive(
                "QA903",
                "QCEC could not reduce the circuits to the identity but found no proof of a difference "
                "(probably not equivalent).",
                "heuristic",
                smaller,
            )
        if raw == "equivalent_up_to_phase":
            return inconclusive(
                "QA903",
                "QCEC only established equivalence up to a phase that may be relative (input-dependent), "
                "which is not equivalence.",
                "heuristic",
                smaller,
            )
        return inconclusive("QA903", f"QCEC returned no information ({raw}).", "none", smaller)

    if outcome == "not_equivalent":
        details["qcec_outcome"] = "not_equivalent"
        findings: list[Finding]
        summary = "The circuits are not equivalent (QCEC)"
        cex = None
        if AUTO_OPERATOR_QUBITS < n <= MAX_PROBE_QUBITS:
            cex = _probe_counterexample(pa, pb, n)
        if n <= AUTO_OPERATOR_QUBITS or (cex is None and n <= MAX_OPERATOR_QUBITS):
            # full diagnosis from dense unitaries (slow for 11-12 qubits, so probes are tried first)
            ua, ub = _sim.unitary(pa), _sim.unitary(pb)
            if isinstance(ua, np.ndarray) and isinstance(ub, np.ndarray):
                process_fidelity = _compare_unitaries(ua, ub)[0]
                metrics["process_fidelity"] = process_fidelity
                findings = _diagnose(ua, ub, n, atol, up_to_global_phase, process_fidelity)
            else:
                findings = [_not_equivalent_finding(None, None)]
        else:
            findings = [_not_equivalent_finding(cex, None)]
        summary += f"; likely cause: {findings[1].message}" if len(findings) > 1 else "."
        return CheckResult(
            TOOL, "fail", summary, confidence="formal", metrics=metrics, findings=findings + info, details=details
        )

    # QCEC proved equivalence up to a global phase. It reports "equivalent" and
    # "equivalent_up_to_global_phase" inconsistently with respect to
    # circuit.global_phase, so the phase itself is measured by simulating |0...0>.
    details["qcec_outcome"] = "equivalent_up_to_global_phase"
    theta: float | None = None
    if n <= MAX_PHASE_QUBITS:
        out_a, out_b = _sim.simulate(pa), _sim.simulate(pb)
        if isinstance(out_a, np.ndarray) and isinstance(out_b, np.ndarray):
            overlap = complex(np.vdot(out_a, out_b))
            if abs(abs(overlap) - 1.0) > 1e-6:
                return inconclusive(
                    "QA903",
                    "QCEC reported equivalence, but simulating input |0...0> gives different outputs "
                    f"(fidelity {fmt(abs(overlap) ** 2)}); the checkers disagree.",
                    "none",
                    "Re-run with method='operator' on a smaller instance and report this circuit pair.",
                )
            theta = float(np.angle(overlap))
    if theta is None:
        details["global_phase_radians"] = None
        if up_to_global_phase:
            return CheckResult(
                TOOL,
                "pass",
                "The circuits are equivalent up to a global phase (QCEC; the phase was not measured at this size).",
                confidence="formal",
                metrics=metrics,
                findings=info,
                details=details,
            )
        return inconclusive(
            "QA902",
            "QCEC proved equivalence up to a global phase, but the exact global phase cannot be measured "
            f"above {MAX_PHASE_QUBITS} qubits.",
            "formal",
            "Use up_to_global_phase=True; a global phase is not observable.",
        )
    details["global_phase_radians"] = theta
    if abs(np.exp(1j * theta) - 1.0) <= max(atol, 1e-9):
        return CheckResult(
            TOOL,
            "pass",
            "The circuits are equivalent (QCEC).",
            confidence="formal",
            metrics=metrics,
            findings=info,
            details=details,
        )
    finding = _phase_only_finding(theta, up_to_global_phase)
    if up_to_global_phase:
        return CheckResult(
            TOOL,
            "pass",
            f"The circuits are equivalent up to a global phase ({fmt(theta)} rad) (QCEC).",
            confidence="formal",
            metrics=metrics,
            findings=[finding] + info,
            details=details,
        )
    return CheckResult(
        TOOL,
        "fail",
        f"The circuits differ by a global phase ({fmt(theta)} rad) and up_to_global_phase=False.",
        confidence="formal",
        metrics=metrics,
        findings=[finding] + info,
        details=details,
    )
