"""trace: step through a circuit and report the exact state after every gate.

For each instruction (barriers and delays are skipped) the record holds the most
probable basis states, per-qubit marginals (P(1), purity, Bloch vector) and the
pairs of qubits that are correlated.

``entangled_pairs`` lists pairs ``[i, j]`` (``i < j``) whose two-qubit reduced
state is *not a product state*, detected as quantum mutual information
``S(i) + S(j) - S(ij) > 1e-6`` bits. For a pure two-qubit state this is exactly
entanglement. Inside a larger entangled state (e.g. GHZ on 3+ qubits) a listed
pair can be only classically correlated once the other qubits are ignored.
Pairs are computed for circuits of at most ``MAX_PAIR_QUBITS`` qubits.

Transpiled circuits are reported on the original circuit's qubits
(``apply_layout=True``) and dynamic circuits are traced through every
measurement outcome; see :func:`trace`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qiskit import QuantumCircuit

from qassert.core import _dynamic as _dyn
from qassert.core import _sim
from qassert.core._sim import BIT_ORDER_NOTE, CircuitInputError
from qassert.engines import base as _engines
from qassert.engines import session as _session
from qassert.engines.select import Strategy
from qassert.result import CheckResult, Finding, input_error

TOOL = "trace"

#: Pairwise correlations are computed up to this many qubits.
MAX_PAIR_QUBITS = 10
#: Mutual information (bits) above which a pair counts as correlated.
MUTUAL_INFORMATION_TOL = 1e-6


def _entropy(rho: np.ndarray) -> float:
    """Von Neumann entropy in bits."""
    evals = np.linalg.eigvalsh((rho + rho.conj().T) / 2)
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log2(evals)))


def _snapshot(state: np.ndarray, n: int, top_k: int, with_pairs: bool) -> dict[str, Any]:
    """State summary: top basis states, single-qubit marginals, correlated pairs."""
    marginals: list[dict[str, Any]] = []
    entropies: list[float] = []
    for q in range(n):
        rho = _sim.reduced_density(state, [q], n)
        marginals.append(
            {
                "qubit": q,
                "p1": float(np.real(rho[1, 1])),
                "purity": float(np.real(np.trace(rho @ rho))),
                "bloch": [
                    float(2 * np.real(rho[1, 0])),
                    float(2 * np.imag(rho[1, 0])),
                    float(np.real(rho[0, 0] - rho[1, 1])),
                ],
            }
        )
        if with_pairs:
            entropies.append(_entropy(rho))
    pairs: list[list[int]] | None = None
    if with_pairs:
        pairs = []
        for i in range(n):
            for j in range(i + 1, n):
                # two pure qubits (zero entropy) are always in a product state
                if entropies[i] <= MUTUAL_INFORMATION_TOL / 2 or entropies[j] <= MUTUAL_INFORMATION_TOL / 2:
                    continue
                joint = _entropy(_sim.reduced_density(state, [i, j], n))
                if entropies[i] + entropies[j] - joint > MUTUAL_INFORMATION_TOL:
                    pairs.append([i, j])
    return {
        "top_states": _sim.top_amplitudes(state, n, top_k),
        "qubit_marginals": marginals,
        "entangled_pairs": pairs,
    }


LAYOUT_STEP = "layout_permutation"


def _relabel(snapshot: dict[str, Any], labels: list[int]) -> None:
    for marginal in snapshot["qubit_marginals"]:
        marginal["qubit"] = labels[marginal["qubit"]]
    if snapshot.get("entangled_pairs") is not None:
        snapshot["entangled_pairs"] = [[labels[i], labels[j]] for i, j in snapshot["entangled_pairs"]]


def _too_many(n: int, limit: int) -> CheckResult:
    message = f"The circuit has {n} qubits; trace simulates at most {limit}."
    return CheckResult(
        TOOL,
        "inconclusive",
        message,
        confidence="none",
        metrics={"num_qubits": n},
        findings=[
            Finding(
                "QA902",
                message,
                severity="warning",
                hint="Trace a smaller instance of the same construction"
                + (f", or raise max_qubits (up to {_sim.MAX_STATEVECTOR_QUBITS})." if limit < 24 else "."),
            )
        ],
    )


def trace(
    circuit: QuantumCircuit,
    *,
    max_qubits: int = 16,
    top_k: int = 4,
    apply_layout: bool = True,
    max_branches: int = 8,
    engine: str = "auto",
    bindings: Any = None,
) -> CheckResult:
    """Record the exact state after each instruction of ``circuit``.

    ``bindings`` (a ``{parameter or name: number}`` dict, or a list of them: one
    trace per dict, in ``details.results``) binds the parameters of a
    parameterised circuit first; see :mod:`qassert.core._params`.

    ``details.steps[i]`` is ``{index, gate, qubits, params, top_states,
    qubit_marginals, entangled_pairs}`` where ``index`` is the instruction's
    position in ``circuit.data``. Final measurements are ignored.

    Transpiled circuits (``apply_layout=True``, the default): qubit numbers are
    those of the original circuit. Physical qubit ``p`` is reported as the
    virtual qubit the layout placed on it, transpiler ancillas that no gate
    touches are left out, and when routing left the qubits permuted a last step
    (``gate == "layout_permutation"``, ``index`` null) shows the final state with
    that permutation undone. In between, a routing SWAP moves states between
    wires like any other gate.

    Dynamic circuits (mid-circuit measurement, reset, classical control) are
    traced through every measurement outcome: each step lists the branches
    ``{probability, clbits, top_states}`` (the ``max_branches`` most probable;
    ``num_branches`` counts all) and the state averaged over the branches in
    ``top_states`` (probabilities only) and ``qubit_marginals``. One step is one
    top-level instruction; a control-flow block is a single step. The trace
    stops early (QA301) only at a construct the simulator does not support.

    ``engine`` is ``"auto"`` (default), an engine name (``"statevector"`` for
    unitary circuits, ``"branch"`` for dynamic ones; "error" with QA906 when it
    cannot handle the circuit) or ``"cross-check"``. See :mod:`qassert.engines`.
    """
    from qassert.convert import convert_args

    (circuit,), rejected = convert_args(TOOL, circuit)  # Cirq / PennyLane inputs
    if rejected is not None:
        return _session.no_engine(rejected, "a Cirq / PennyLane input could not be converted to a Qiskit circuit")
    if bindings is not None:
        from qassert.core import _params

        return _params.with_bindings(
            TOOL,
            lambda bound: trace(bound, max_qubits=max_qubits, top_k=top_k, apply_layout=apply_layout,
                                max_branches=max_branches, engine=engine),
            [circuit], bindings,
        )
    return _session.run(
        TOOL,
        engine,
        lambda session: _trace(
            circuit, max_qubits=max_qubits, top_k=top_k, apply_layout=apply_layout, max_branches=max_branches,
            session=session,
        ),
    )


def _trace(
    circuit: QuantumCircuit,
    *,
    max_qubits: int,
    top_k: int,
    apply_layout: bool,
    max_branches: int,
    session: _session.Session,
) -> CheckResult:
    """The check behind :func:`trace`; ``session`` selects the engine."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        return input_error(TOOL, f"top_k must be a positive integer, got {top_k!r}")
    if isinstance(max_qubits, bool) or not isinstance(max_qubits, int) or max_qubits < 1:
        return input_error(TOOL, f"max_qubits must be a positive integer, got {max_qubits!r}")
    if isinstance(max_branches, bool) or not isinstance(max_branches, int) or max_branches < 1:
        return input_error(TOOL, f"max_branches must be a positive integer, got {max_branches!r}")
    try:
        prepared = _sim.prepare(circuit)
        if prepared.num_qubits == 0:
            return input_error(TOOL, "circuit has no qubits")
        if prepared.unsupported is not None:
            return _dynamic_trace(circuit, max_qubits, top_k, apply_layout, max_branches, session)
        has_layout = getattr(circuit, "layout", None) is not None
        undo = has_layout and bool(apply_layout)
        if undo:
            prepared = _sim.to_virtual_order(circuit, prepared)
    except CircuitInputError as exc:
        return input_error(TOOL, exc.message, exc.hint)
    n = prepared.num_qubits
    limit = min(max_qubits, _sim.MAX_STATEVECTOR_QUBITS)
    # A circuit that is too wide but leaves most qubits idle (typically one transpiled for a large
    # device) is traced on the qubits its gates act on; idle qubits stay in |0> and are left out.
    labels = list(range(n))
    total = n
    logical = prepared.logical_qubits if undo and prepared.logical_qubits is not None else n
    touched = _sim.touched_qubits(prepared)
    if undo:
        # original qubits are always shown; transpiler ancillas only when a gate acts on them
        active = sorted(set(range(logical)) | touched)
        if len(active) > limit and len(touched) <= limit:
            active = sorted(touched) or [0]
    else:
        active = sorted(touched) or [0]
    if (undo and len(active) < n) or (n > limit and len(active) <= limit):
        prepared = _sim.restrict_qubits(prepared, active)
        labels = active
        n = len(active)
    if n > limit:
        return _too_many(n, limit)
    choice = session.select([Strategy(_engines.TRAJECTORY, (prepared,))])
    if choice is None:
        return _too_many(n, limit)

    with_pairs = n <= MAX_PAIR_QUBITS
    notes = _notes(n, total, with_pairs, circuit, undo, logical)

    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0
    steps: list[dict[str, Any]] = []
    pending_layout: list[int] = []
    trajectory = iter(choice.engine.trajectory(prepared))
    while True:
        try:
            op, state = next(trajectory)
        except StopIteration:
            break
        except _engines.EngineUnsupported:
            # e.g. a composite instruction that resets or measures inside
            return _dynamic_trace(circuit, max_qubits, top_k, apply_layout, max_branches, session)
        state, _bound = _engines.unwrap(state)
        if op.index < 0:  # SWAPs appended by to_virtual_order: reported as one step below
            pending_layout.extend(q for q in op.qubits if q not in pending_layout)
            continue
        record: dict[str, Any] = {
            "index": op.index,
            "gate": op.operation.name,
            "qubits": [labels[q] for q in op.qubits],
            "params": [_param(p) for p in getattr(op.operation, "params", [])],
        }
        snapshot = _snapshot(state, n, top_k, with_pairs)
        _relabel(snapshot, labels)
        record.update(snapshot)
        steps.append(record)
    if pending_layout:
        record = {"index": None, "gate": LAYOUT_STEP, "qubits": sorted(labels[q] for q in pending_layout), "params": []}
        snapshot = _snapshot(state, n, top_k, with_pairs)
        _relabel(snapshot, labels)
        record.update(snapshot)
        steps.append(record)

    findings: list[Finding] = []
    details: dict[str, Any] = {
        "num_qubits": logical if undo else total,
        "notes": notes,
        "steps": steps,
        "truncated": False,
        "measurements_stripped": prepared.stripped_measurements,
    }
    metrics: dict[str, Any] = {"num_qubits": logical if undo else total, "num_steps": len(steps)}
    if undo:
        details["layout"] = {"applied": True, "logical_qubits": logical, "physical_qubits": total}
        metrics["num_qubits_physical"] = total
    elif has_layout:
        details["layout"] = {"applied": False, "physical_qubits": total}
    if n < total or labels != list(range(n)):
        details["qubits_traced"] = labels
        details["idle_qubits_skipped"] = total - n
        metrics["num_qubits_traced"] = n
    summary = f"Traced {len(steps)} instruction(s) on {n} qubit(s)."
    if prepared.stripped_measurements:
        findings.append(
            Finding(
                "QA103",
                f"{prepared.stripped_measurements} final measurement(s) were ignored.",
                severity="info",
            )
        )
    if steps:
        final = steps[-1]["top_states"]
        if final:
            summary += f" Most probable final basis state: |{final[0]['basis']}> (p={final[0]['prob']:.4g})."
    return CheckResult(TOOL, "pass", summary, metrics=metrics, findings=findings, details=details)


def _notes(n: int, total: int, with_pairs: bool, circuit: QuantumCircuit, undo: bool, logical: int) -> list[str]:
    notes = [
        BIT_ORDER_NOTE,
        "Each step shows the state after that instruction, starting from |0...0>; 'index' is the "
        "instruction's position in circuit.data (barriers, delays and final measurements are skipped).",
        "bloch is the single-qubit Bloch vector [<X>, <Y>, <Z>]; purity < 1 means the qubit is "
        "entangled with other qubits.",
        "entangled_pairs lists pairs whose two-qubit reduced state is not a product state (mutual "
        f"information > {MUTUAL_INFORMATION_TOL:g} bits). In states like GHZ on 3+ qubits such a pair can be "
        "only classically correlated once the other qubits are ignored.",
    ]
    if n < total:
        notes.append(
            f"The circuit has {total} qubits but only {n} of them are traced (details.qubits_traced). Idle "
            "qubits stay in |0> and are left out: bit i (from the right) of every basis label is qubit "
            "qubits_traced[i]."
        )
    if undo:
        notes.append(
            "The circuit carries a transpiler layout, which was undone (apply_layout=True): qubit numbers are "
            f"those of the original circuit (0..{logical - 1}; higher numbers are transpiler ancillas). A physical "
            "qubit is shown as the original qubit the layout placed on it, so after a routing SWAP a wire holds "
            f"another qubit's state until the last step ('{LAYOUT_STEP}'), which undoes the final permutation."
        )
    elif getattr(circuit, "layout", None) is not None:
        notes.append(
            "The circuit carries a transpiler layout: qubit numbers are its own (physical) qubits, "
            "not those of the original circuit (apply_layout=False)."
        )
    if not with_pairs:
        notes.append(f"entangled_pairs is null: it is only computed for circuits of at most {MAX_PAIR_QUBITS} qubits.")
    return notes


# --------------------------------------------------------------------------- dynamic circuits


def _mixed_snapshot(states: list[np.ndarray], n: int, top_k: int, density: bool) -> dict[str, Any]:
    """Averaged-state summary of several branches (unnormalised states whose weights sum to ~1)."""
    weight = sum(_dyn.probability(s) for s in states)
    probs = np.zeros(2**n)
    for s in states:
        probs += np.clip(np.real(np.diagonal(s)), 0.0, None) if density else np.abs(s) ** 2
    probs = probs / weight
    marginals = []
    for q in range(n):
        rho = _dyn.group_density(states, [q], n, density) / weight
        marginals.append(
            {
                "qubit": q,
                "p1": float(np.real(rho[1, 1])),
                "purity": float(np.real(np.trace(rho @ rho))),
                "bloch": [
                    float(2 * np.real(rho[1, 0])),
                    float(2 * np.imag(rho[1, 0])),
                    float(np.real(rho[0, 0] - rho[1, 1])),
                ],
            }
        )
    return {
        "top_states": [
            {"basis": _sim.bitstring(i, n), "prob": float(probs[i])}
            for i in _sim.top_indices(probs, top_k)
            if probs[i] > 1e-12
        ],
        "qubit_marginals": marginals,
        "entangled_pairs": None,
    }


def _dynamic_trace(
    circuit: QuantumCircuit, max_qubits: int, top_k: int, apply_layout: bool, max_branches: int, session: Any
) -> CheckResult:
    try:
        plan = _dyn.plan_wires(circuit, apply_layout)
    except CircuitInputError as exc:
        return input_error(TOOL, exc.message, exc.hint)
    total = plan.physical
    limit = min(max_qubits, _sim.MAX_STATEVECTOR_QUBITS)
    logical = plan.logical
    m = circuit.num_clbits
    if plan.applied:
        keep = sorted(set(range(logical)) | plan.busy)
        if len(keep) > limit and len(plan.busy) <= limit:
            keep = sorted(plan.busy) or [0]
    else:
        keep = list(range(total))
        if total > limit and len(plan.busy) <= limit:
            keep = sorted(plan.busy) or [0]
    n = len(keep)
    if n > limit:
        return _too_many(n, limit)
    choice = session.select([Strategy(_engines.DYNAMIC, (circuit,), num_qubits=n)])
    if choice is None:
        return _too_many(n, limit)
    qubit_map, perm = plan.compress(keep)
    finals = _dyn.trailing_measurements(circuit)
    with_pairs = n <= MAX_PAIR_QUBITS
    steps: list[dict[str, Any]] = []
    mode = {"density": False}

    def snapshot(branches: list[tuple[int, np.ndarray]]) -> dict[str, Any]:
        density = mode["density"]
        states = [s for _c, s in branches]
        rows = []
        order = sorted(range(len(branches)), key=lambda j: (-round(_dyn.probability(states[j]), 12), branches[j][0], j))
        for j in order[:max_branches]:
            clbits, state = branches[j]
            p = _dyn.probability(state)
            row: dict[str, Any] = {"probability": p, "clbits": _dyn.clbit_string(clbits, m)}
            if density:
                diag = np.clip(np.real(np.diagonal(state)), 0.0, None) / p
                row["top_states"] = [
                    {"basis": _sim.bitstring(i, n), "prob": float(diag[i])}
                    for i in _sim.top_indices(diag, top_k)
                    if diag[i] > 1e-12
                ]
            else:
                row["top_states"] = _sim.top_amplitudes(state / np.sqrt(p), n, top_k)
            rows.append(row)
        if len(branches) == 1 and not density:
            out = _snapshot(states[0] / np.sqrt(_dyn.probability(states[0])), n, top_k, with_pairs)
        else:
            out = _mixed_snapshot(states, n, top_k, density)
        _relabel(out, keep)
        out["num_branches"] = len(branches)
        out["branches"] = rows
        return out

    def observer(index: int, inst: Any, wires: tuple[int, ...], branches: list) -> None:
        if not branches:
            return
        op = inst.operation
        record: dict[str, Any] = {
            "index": index,
            "gate": op.name,
            "qubits": [keep[w] for w in wires],
            "params": [_param(p) for p in getattr(op, "params", [])],
        }
        if inst.clbits:
            record["clbits"] = [circuit.find_bit(c).index for c in inst.clbits]
        record.update(snapshot([(classical[0], state) for classical, state in branches]))
        steps.append(record)

    def on_restart() -> None:
        steps.clear()
        mode["density"] = True

    notes = _notes(n, total, with_pairs, circuit, plan.applied, logical)
    notes.append(
        "The circuit is dynamic: every measurement outcome is followed exactly. Each step lists its branches "
        "(probability, classical bits with classical bit 0 rightmost, and that branch's normalised state); "
        "top_states and qubit_marginals describe the state averaged over the branches when there are several "
        "(then top_states holds probabilities only, purity < 1 can also mean a classical mixture, and "
        "entangled_pairs is null). A control-flow block is one step."
    )
    findings: list[Finding] = []
    verdict = "pass"
    confidence = "exact"
    problem: str | None = None
    ensemble = None
    try:
        ensemble = choice.engine.simulate_dynamic(
            circuit,
            qubit_map=qubit_map,
            num_wires=n,
            skip=sorted(finals),
            observer=observer,
            on_restart=on_restart,
        )
    except _dyn.DynamicUnsupported as exc:
        problem = exc.reason
        findings.append(
            Finding(
                "QA301",
                f"Trace stopped: {exc.reason}.",
                severity="warning",
                hint=exc.hint or "The steps before this instruction are exact.",
                location=None if exc.index is None else {"instruction": exc.index},
            )
        )
    except _dyn.LoopNotTerminated as exc:
        problem = exc.message
        verdict, confidence = "inconclusive", "none"
        findings.append(
            Finding(
                "QA905",
                f"Trace stopped: {exc.message}.",
                severity="warning",
                hint=f"Loops are unrolled for at most {_dyn.MAX_LOOP_ITERATIONS} iterations.",
                location=None if exc.index is None else {"instruction": exc.index},
            )
        )
    except _dyn.DynamicTooLarge as exc:
        problem = exc.message
        verdict, confidence = "inconclusive", "none"
        findings.append(Finding("QA902", f"Trace stopped: {exc.message}", severity="warning", hint=exc.hint))
    if ensemble is not None and list(perm) != list(range(n)):
        mode["density"] = ensemble.density
        moved = sorted(keep[i] for i in range(n) if perm[i] != i)
        record = {"index": None, "gate": LAYOUT_STEP, "qubits": moved, "params": []}
        record.update(snapshot(ensemble.permuted(perm).branches))
        steps.append(record)

    details: dict[str, Any] = {
        "num_qubits": logical if plan.applied else total,
        "num_clbits": m,
        "dynamic": True,
        "notes": notes,
        "steps": steps,
        "truncated": problem is not None,
        "measurements_stripped": len(finals),
    }
    metrics: dict[str, Any] = {"num_qubits": logical if plan.applied else total, "num_steps": len(steps)}
    if plan.applied:
        details["layout"] = {"applied": True, "logical_qubits": logical, "physical_qubits": total}
        metrics["num_qubits_physical"] = total
    elif getattr(circuit, "layout", None) is not None:
        details["layout"] = {"applied": False, "physical_qubits": total}
    if n < total or keep != list(range(n)):
        details["qubits_traced"] = keep
        details["idle_qubits_skipped"] = total - n
        metrics["num_qubits_traced"] = n
    if ensemble is not None:
        metrics["num_branches"] = len(ensemble.branches)
        details["method"] = "density_matrix" if ensemble.density else "branch_enumeration"
    summary = f"Traced {len(steps)} instruction(s) on {n} qubit(s)"
    if ensemble is not None:
        summary += f" through {len(ensemble.branches)} measurement branch(es)."
    else:
        summary += f", then stopped: {str(problem).rstrip('.')}."
    if finals:
        findings.append(Finding("QA103", f"{len(finals)} final measurement(s) were ignored.", severity="info"))
    if steps and steps[-1]["top_states"]:
        final = steps[-1]["top_states"][0]
        summary += f" Most probable final basis state: |{final['basis']}> (p={final['prob']:.4g})."
    return CheckResult(
        TOOL, verdict, summary, confidence=confidence, metrics=metrics, findings=findings, details=details  # type: ignore[arg-type]
    )


def _param(value: Any) -> Any:
    """Gate parameter as a JSON-friendly value."""
    if isinstance(value, (int, float, complex, np.integer, np.floating, np.complexfloating)):
        return value.item() if hasattr(value, "item") else value
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.ndarray):
        return f"<array shape={value.shape}>"
    return f"<{type(value).__name__}>"
