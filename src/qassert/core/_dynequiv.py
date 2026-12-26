"""equiv for dynamic circuits: do two circuits implement the same quantum instrument?

A circuit with measurements, resets and classical control maps an input state
``rho`` of its qubits (classical bits start at 0) to a classical-quantum state
``{c: E_c(rho)}``: for every final value ``c`` of the classical bits, an
unnormalised output state whose trace is the probability of ``c``. The family
``{E_c}`` is a quantum instrument. Two circuits are equivalent here iff they
implement the same instrument, i.e. the same outcome probabilities *and* the
same post-measurement states for every input state, including inputs entangled
with other systems. All measurements are performed, final ones included.

What is compared can be narrowed:

* ``input_qubits``: the qubits whose input state is arbitrary (default: all).
  Every other qubit starts in |0>.
* ``output_qubits``: the qubits whose output state is compared (default: all).
  The others are traced out. ``[]`` compares classical outcomes only.
* ``output_clbits``: the classical bits whose value is compared (default: all).
  The others are ignored (marginalised). ``[]`` compares the quantum channel
  only.

Teleportation of qubit 0 onto qubit 2 is thus equivalent to ``swap(0, 2)`` with
``input_qubits=[0], output_qubits=[2], output_clbits=[]`` (deferred measurement).

Method. Each input qubit is entangled with a reference qubit (a maximally
entangled pair), the circuit is simulated exactly by branch enumeration
(:mod:`qassert.core._dynamic`), and the resulting unnormalised states of
(output qubits + references), one per classical outcome ``c``, are the blocks
``J_c`` of the instrument's normalised Choi state. With

    D = 1/2 * sum_c || J_c(a) - J_c(b) ||_1        (Choi trace distance)

and ``k`` input qubits, the diamond distance ``d`` between the two instruments
(the largest trace distance between their outputs over all input states, with
or without an entangled reference) satisfies ``D <= d <= 2**k * D``. Verdict:

* ``2**k * D <= atol``: pass (``d <= atol`` is certain);
* ``D > atol``: fail (``d > atol`` is certain) with QA207;
* otherwise the difference is comparable to ``atol``: inconclusive (QA903).

``D`` carries the simulator's error bound (``Ensemble.slack``) on both sides.
Limits: ``len(compared qubits) + len(input_qubits) <= MAX_INSTRUMENT_WIRES``
after leaving out qubits that are idle in both circuits; the simulator's branch
limits apply. Beyond them the result is inconclusive (QA902).
"""

from __future__ import annotations

import itertools
from typing import Any, Sequence

import numpy as np
from qiskit import QuantumCircuit

from qassert.core import _dynamic as dyn
from qassert.core import _sim
from qassert.core._dynstate import SIMULATION_ERRORS, _int_list, failure_result
from qassert.core._sim import BIT_ORDER_NOTE, CircuitInputError, bitstring, fmt
from qassert.engines.base import DYNAMIC
from qassert.engines.select import Strategy
from qassert.result import CheckResult, Finding, input_error

TOOL = "equiv"

#: Largest number of simulated wires: compared qubits plus one reference per input qubit.
MAX_INSTRUMENT_WIRES = 16
#: Classical-bit relabellings (QA205) are searched up to this many compared classical bits.
MAX_CLBIT_PERMUTATION = 6
#: Basis inputs tried when looking for a concrete counterexample input.
MAX_COUNTEREXAMPLE_INPUTS = 24
#: Outputs further apart than this (trace distance) count as separated by an input.
SEPARATION = 1e-9
#: Outcomes listed per circuit in a counterexample.
TOP_OUTCOMES = 6

_H = _sim.SINGLE_QUBIT_GATES["h"]
_S = _sim.SINGLE_QUBIT_GATES["s"]
_CX = np.array([[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0], [0, 1, 0, 0]], dtype=complex)  # control = bit 0

INSTRUMENT_NOTE = (
    "Compared as quantum instruments: same classical outcome probabilities and same post-measurement states "
    "for every input state. All measurements are performed, final ones included; a global phase is not "
    "observable."
)


def _optional_list(values: Any, limit: int, what: str) -> list[int] | None | str:
    if values is None:
        return None
    try:
        if len(values) == 0:
            return []
    except TypeError:
        return f"{what} must be a list of indices, got {values!r}"
    if limit == 0:
        return f"{what}={list(values)!r} was given but there is nothing to index"
    return _int_list(values, limit, what)


def _choi_input(num_keep: int, inputs: Sequence[int]) -> np.ndarray:
    """|0...0> with every input wire maximally entangled with its reference wire."""
    n = num_keep + len(inputs)
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0
    for j, wire in enumerate(inputs):
        ref = num_keep + j
        state = _sim.apply_matrix(state, _H, [ref], n)
        state = _sim.apply_matrix(state, _CX, [ref, wire], n)
    return state


def _distance(
    ea: dyn.Ensemble, eb: dyn.Ensemble, keep: Sequence[int], clsel: Sequence[int], relabel: Sequence[int] | None = None
) -> tuple[float, list[tuple[int, float, float, float]]]:
    """``(D, rows)``: ``D = 1/2 sum_c ||A_c - B_c||_1`` on wires ``keep``, outcomes on ``clsel``.

    ``rows`` holds ``(outcome, probability in a, probability in b, 1/2 ||A_c - B_c||_1)``.
    With ``relabel``, bit ``i`` of b's outcome is moved to bit ``relabel[i]`` first.
    """
    ga = ea.groups(clsel)
    gb = eb.groups(clsel)
    if relabel is not None:
        moved: dict[int, list[np.ndarray]] = {}
        for key, states in gb.items():
            new = sum(((key >> i) & 1) << relabel[i] for i in range(len(clsel)))
            moved.setdefault(new, []).extend(states)
        gb = moved
    total = 0.0
    rows = []
    for key in sorted(set(ga) | set(gb)):
        sa, sb = ga.get(key, []), gb.get(key, [])
        d = dyn.half_trace_norm(
            dyn.group_operator(sa, keep, ea.num_wires, ea.density),
            dyn.group_operator(sb, keep, eb.num_wires, eb.density),
        )
        total += d
        rows.append((key, dyn.group_probability(sa), dyn.group_probability(sb), d))
    return total, rows


def check(
    a: QuantumCircuit,
    b: QuantumCircuit,
    *,
    atol: float,
    up_to_global_phase: bool,
    method: str,
    compare: str,
    input_qubits: Sequence[int] | None,
    output_qubits: Sequence[int] | None,
    output_clbits: Sequence[int] | None,
    session: Any,
) -> CheckResult:
    """Instrument comparison of ``a`` and ``b`` (see the module docstring); ``session`` selects the engine."""
    if method == "qcec":
        return input_error(
            TOOL,
            "method='qcec' cannot compare dynamic circuits or use input_qubits/output_qubits/output_clbits",
            hint="Use method='auto': dynamic circuits are compared exactly as quantum instruments.",
        )
    if compare != "auto":
        return input_error(
            TOOL,
            f"compare={compare!r} applies to unitary circuits only",
            hint="For dynamic circuits use output_qubits=[...] / output_clbits=[...] to choose what is compared "
            "(output_qubits=[] compares classical outcomes only, output_clbits=[] the quantum channel only).",
        )
    plans = []
    for label, circuit in (("a", a), ("b", b)):
        if circuit.num_qubits == 0:
            return input_error(TOOL, f"circuit {label} has no qubits")
        try:
            plans.append(dyn.plan_wires(circuit, True))
        except CircuitInputError as exc:
            return input_error(TOOL, exc.message, exc.hint)
    full = max(p.physical for p in plans)
    plans = [p.padded(full) for p in plans]
    m = max(a.num_clbits, b.num_clbits)

    parsed = []
    for values, limit, what in (
        (input_qubits, full, "input_qubits"),
        (output_qubits, full, "output_qubits"),
        (output_clbits, m, "output_clbits"),
    ):
        item = _optional_list(values, limit, what)
        if isinstance(item, str):
            return input_error(TOOL, item, hint=f"The circuits have {full} qubit(s) and {m} classical bit(s).")
        parsed.append(item)
    ins = list(range(full)) if parsed[0] is None else parsed[0]
    outs = list(range(full)) if parsed[1] is None else parsed[1]
    clsel = list(range(m)) if parsed[2] is None else parsed[2]

    metrics: dict[str, Any] = {"num_qubits_a": a.num_qubits, "num_qubits_b": b.num_qubits, "num_clbits": m}
    details: dict[str, Any] = {
        "bit_order": BIT_ORDER_NOTE,
        "compare": "instrument",
        "note": INSTRUMENT_NOTE,
        "num_qubits_compared": full,
        "input_qubits": ins,
        "output_qubits": outs,
        "output_clbits": clsel,
        "atol": float(atol),
        "layout_applied": {"a": plans[0].applied, "b": plans[1].applied},
        "clbit_order": "classical bitstrings list output_clbits[0] rightmost",
    }
    if not up_to_global_phase:
        details["global_phase_note"] = "A global phase is not observable in this comparison."
    if a.num_qubits != b.num_qubits:
        details["padding"] = (
            f"circuit {'a' if a.num_qubits < b.num_qubits else 'b'} was padded with "
            f"{abs(a.num_qubits - b.num_qubits)} idle qubit(s)"
        )

    # qubits idle in both circuits carry the identity in both: leave them out
    keep = sorted(plans[0].busy | plans[1].busy)
    if len(keep) < full:
        details["idle_qubits_skipped"] = full - len(keep)
    index = {w: i for i, w in enumerate(keep)}
    in_w = [index[q] for q in ins if q in index]
    out_w = [index[q] for q in outs if q in index]
    num_keep = len(keep)
    total = num_keep + len(in_w)
    choice = None
    if total <= MAX_INSTRUMENT_WIRES:
        choice = session.select([Strategy(DYNAMIC, (a, b), num_qubits=total)])
    if choice is None:
        message = (
            f"Comparing these circuits as instruments needs {num_keep} qubit(s) plus {len(in_w)} reference "
            f"qubit(s); the limit is {MAX_INSTRUMENT_WIRES} in total."
        )
        return CheckResult(
            TOOL,
            "inconclusive",
            message,
            confidence="none",
            metrics=metrics,
            findings=[
                Finding(
                    "QA902",
                    message,
                    severity="warning",
                    hint="Restrict input_qubits to the qubits that carry the input (the others start in |0>), "
                    "or compare a smaller instance.",
                )
            ],
            details=details,
        )

    dim_in = 2 ** len(in_w)
    mass_tol = max(min(dyn.LOOP_MASS_TOL, atol * 1e-3 / dim_in), 1e-20)
    initial = _choi_input(num_keep, in_w) if num_keep else None
    ensembles: list[dyn.Ensemble] = []
    for label, circuit, plan in (("a", a, plans[0]), ("b", b, plans[1])):
        qubit_map, perm = plan.compress(keep)
        try:
            ensemble = choice.engine.simulate_dynamic(
                circuit, qubit_map=qubit_map, num_wires=total, initial=initial, mass_tol=mass_tol
            ).permuted(perm + list(range(num_keep, total)))
        except SIMULATION_ERRORS as exc:
            return failure_result(TOOL, exc, metrics=metrics, details=details, label=label)
        ensembles.append(ensemble)
    ea, eb = ensembles
    details["method"] = "choi_" + ("density_matrix" if ea.density or eb.density else "branch_enumeration")
    details["num_branches"] = {"a": len(ea.branches), "b": len(eb.branches)}
    compared = out_w + list(range(num_keep, total))
    try:
        distance, rows = _distance(ea, eb, compared, clsel)
        slack = ea.slack + eb.slack
        upper = min(1.0, dim_in * (distance + slack))
        lower = max(0.0, distance - slack)
        metrics.update(
            {
                "choi_trace_distance": distance,
                "diamond_distance_lower_bound": lower,
                "diamond_distance_upper_bound": upper,
                "num_outcomes_a": sum(1 for r in rows if r[1] > 1e-15),
                "num_outcomes_b": sum(1 for r in rows if r[2] > 1e-15),
            }
        )
        if upper <= atol:
            return CheckResult(
                TOOL,
                "pass",
                "The circuits implement the same instrument"
                + _scope_text(full, m, ins, outs, clsel)
                + f" (diamond distance at most {fmt(upper)}).",
                metrics=metrics,
                details=details,
            )
        if lower <= atol:
            message = (
                f"The instruments differ by a Choi trace distance of {distance:.3g}: the diamond distance is "
                f"between {lower:.3g} and {upper:.3g}, which does not settle the comparison at atol={atol:g}."
            )
            return CheckResult(
                TOOL,
                "inconclusive",
                message,
                confidence="none",
                metrics=metrics,
                findings=[
                    Finding(
                        "QA903",
                        message,
                        severity="warning",
                        hint="The difference is comparable to atol. Use a clearly larger or smaller atol.",
                    )
                ],
                details=details,
            )
        return _fail(a, b, plans, keep, in_w, out_w, clsel, ea, eb, rows, distance, atol, dim_in, metrics, details)
    except dyn.DynamicTooLarge as exc:
        return failure_result(TOOL, exc, metrics=metrics, details=details)


def _scope_text(full: int, m: int, ins: list[int], outs: list[int], clsel: list[int]) -> str:
    parts = []
    if ins != list(range(full)):
        parts.append(f"inputs on qubits {ins} (other qubits start in |0>)")
    if outs != list(range(full)):
        parts.append(f"outputs on qubits {outs}" if outs else "no qubit outputs (classical outcomes only)")
    if clsel != list(range(m)):
        parts.append(f"classical bits {clsel}" if clsel else "classical bits ignored")
    return " for " + ", ".join(parts) if parts else ""


def _fail(
    a: QuantumCircuit,
    b: QuantumCircuit,
    plans: list[dyn.WirePlan],
    keep: list[int],
    in_w: list[int],
    out_w: list[int],
    clsel: list[int],
    ea: dyn.Ensemble,
    eb: dyn.Ensemble,
    rows: list[tuple[int, float, float, float]],
    distance: float,
    atol: float,
    dim_in: int,
    metrics: dict[str, Any],
    details: dict[str, Any],
) -> CheckResult:
    num_keep = len(keep)
    total = num_keep + len(in_w)
    w = len(clsel)
    compared = out_w + list(range(num_keep, total))
    slack = ea.slack + eb.slack
    worst = sorted(rows, key=lambda r: (-round(r[3], 12), r[0]))[:TOP_OUTCOMES]
    outcome_rows = [
        {
            "clbits": dyn.clbit_string(key, w),
            "probability_a": pa,
            "probability_b": pb,
            "distance": d,
        }
        for i, (key, pa, pb, d) in enumerate(worst)
        if i == 0 or d > 1e-12  # the largest difference is always listed (atol may be below 1e-12)
    ]
    cex = _counterexample(a, b, plans, keep, in_w, out_w, clsel, atol)
    first = outcome_rows[0]
    message = (
        f"The circuits implement different instruments (Choi trace distance {fmt(distance)}). With a maximally "
        f"mixed input, outcome {first['clbits'] or '(none)'} has probability {fmt(first['probability_a'])} in a and "
        f"{fmt(first['probability_b'])} in b."
    )
    if cex is not None and cex["separates_outputs"]:
        message += f" Input {cex['input_text']} separates them (output trace distance {fmt(cex['distance'])})."
    findings = [
        Finding(
            "QA207",
            message,
            hint="Outcome strings list the compared classical bits, output_clbits[0] rightmost. Compare the "
            "outcome probabilities and conditional states of the two circuits on the counterexample input.",
            data={
                "choi_trace_distance": distance,
                "outcomes": outcome_rows,
                "outcome_probabilities_are_for": "a maximally mixed input on the input qubits",
                "counterexample": cex,
            },
        )
    ]
    # ---- diagnoses
    if clsel:
        try:
            d0, _r = _distance(ea, eb, compared, [])
            if dim_in * (d0 + slack) <= atol:
                if out_w:  # without output qubits nothing is left once the classical bits are ignored
                    findings.append(
                        Finding(
                            "QA208",
                            "Ignoring the classical bits, the circuits implement the same quantum channel on the "
                            "compared qubits: only the classical outcomes differ.",
                            hint="Check which classical bit each measurement writes and the values conditions "
                            "test. Pass output_clbits=[] if the classical bits are not part of what must match.",
                        )
                    )
                found = _clbit_relabelling(ea, eb, compared, clsel, atol, dim_in, slack)
                if found is not None:
                    mapping = {int(clsel[i]): int(clsel[found[i]]) for i in range(w) if found[i] != i}
                    moves = ", ".join(f"{x}->{y}" for x, y in mapping.items())
                    findings.append(
                        Finding(
                            "QA205",
                            f"The circuits are equivalent after relabelling b's classical bits ({moves}).",
                            hint=f"What a writes to classical bit y, b writes to classical bit x for each x->y in: "
                            f"{moves}. Make the measure(qubit, clbit) pairs agree.",
                            data={"permutation": list(found), "clbit_b_to_clbit_a": mapping},
                        )
                    )
        except dyn.DynamicTooLarge:
            pass
    summary = f"The circuits implement different instruments (Choi trace distance {fmt(distance)})"
    summary += f"; likely cause: {findings[-1].message}" if len(findings) > 1 else "."
    return CheckResult(TOOL, "fail", summary, metrics=metrics, findings=findings, details=details)


def _clbit_relabelling(
    ea: dyn.Ensemble,
    eb: dyn.Ensemble,
    compared: list[int],
    clsel: list[int],
    atol: float,
    dim_in: int,
    slack: float,
) -> tuple[int, ...] | None:
    w = len(clsel)
    if not 2 <= w <= MAX_CLBIT_PERMUTATION:
        return None
    pa = {key: dyn.group_probability(states) for key, states in ea.groups(clsel).items()}
    pb = {key: dyn.group_probability(states) for key, states in eb.groups(clsel).items()}
    identity = tuple(range(w))
    reverse = tuple(range(w - 1, -1, -1))
    for perm in [reverse] + [p for p in itertools.permutations(range(w)) if p not in (identity, reverse)]:
        moved: dict[int, float] = {}
        for key, p in pb.items():
            new = sum(((key >> i) & 1) << perm[i] for i in range(w))
            moved[new] = moved.get(new, 0.0) + p
        if sum(abs(pa.get(x, 0.0) - moved.get(x, 0.0)) for x in set(pa) | set(moved)) > 2 * atol + 1e-9:
            continue  # outcome probabilities must already agree
        d, _rows = _distance(ea, eb, compared, clsel, relabel=perm)
        if dim_in * (d + slack) <= atol:
            return perm
    return None


def _counterexample(
    a: QuantumCircuit,
    b: QuantumCircuit,
    plans: list[dyn.WirePlan],
    keep: list[int],
    in_w: list[int],
    out_w: list[int],
    clsel: list[int],
    atol: float,
) -> dict[str, Any] | None:
    """The tried input state on which the two output ensembles are furthest apart."""
    n = len(keep)
    k = len(in_w)
    w = len(clsel)
    full = len(plans[0].holder)
    if n == 0:
        return None
    candidates: list[tuple[str, int]] = []
    if k <= 4:
        candidates = [("basis", x) for x in range(2**k)]
    else:
        seen = []
        for x in [0, 2**k - 1] + [1 << j for j in range(k)] + list(range(1, 2**k)):
            if x not in seen:
                seen.append(x)
            if len(seen) >= MAX_COUNTEREXAMPLE_INPUTS:
                break
        candidates = [("basis", x) for x in seen]
    if k:
        candidates += [("plus", 0), ("plus_i", 0)]

    def initial(kind: str, x: int) -> np.ndarray:
        state = np.zeros(2**n, dtype=complex)
        if kind == "basis":
            state[sum(((x >> j) & 1) << wire for j, wire in enumerate(in_w))] = 1.0
            return state
        state[0] = 1.0
        for wire in in_w:
            state = _sim.apply_matrix(state, _H, [wire], n)
            if kind == "plus_i":
                state = _sim.apply_matrix(state, _S, [wire], n)
        return state

    best: dict[str, Any] | None = None
    mass_tol = max(min(dyn.LOOP_MASS_TOL, atol * 1e-3), 1e-20)
    for kind, x in candidates:
        outputs = []
        try:
            for circuit, plan in ((a, plans[0]), (b, plans[1])):
                qubit_map, perm = plan.compress(keep)
                outputs.append(
                    dyn.simulate(
                        circuit, qubit_map=qubit_map, num_wires=n, initial=initial(kind, x), mass_tol=mass_tol
                    ).permuted(perm)
                )
            d, rows = _distance(outputs[0], outputs[1], out_w, clsel)
        except SIMULATION_ERRORS:
            continue
        if best is None or d > best["distance"] + 1e-12:
            if kind == "basis":
                value = sum(((x >> j) & 1) << keep[wire] for j, wire in enumerate(in_w))
                text = f"|{bitstring(value, full)}>"
                record: dict[str, Any] = {"input_kind": "basis", "input": bitstring(value, full)}
            else:
                name = "|+>" if kind == "plus" else "(|0>+i|1>)/sqrt(2)"
                text = f"{name} on every input qubit"
                record = {"input_kind": kind, "input": text}
            ordered = sorted(rows, key=lambda r: (-round(max(r[1], r[2]), 12), r[0]))[:TOP_OUTCOMES]
            record.update(
                {
                    "input_text": text,
                    "distance": d,
                    "separates_outputs": bool(d > SEPARATION),
                    "outcomes": [
                        {
                            "clbits": dyn.clbit_string(key, w),
                            "probability_a": pa,
                            "probability_b": pb,
                            "state_distance": dist,
                        }
                        for key, pa, pb, dist in ordered
                    ],
                    "note": "distance = 1/2 sum over outcomes of the trace norm of the difference of the "
                    "(unnormalised) output states on the compared qubits",
                }
            )
            best = record
    return best
