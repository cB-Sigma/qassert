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
"""

from __future__ import annotations

from typing import Any

import numpy as np
from qiskit import QuantumCircuit

from qassert.core import _sim
from qassert.core._sim import BIT_ORDER_NOTE, CircuitInputError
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


def trace(circuit: QuantumCircuit, *, max_qubits: int = 16, top_k: int = 4) -> CheckResult:
    """Record the exact state after each instruction of ``circuit``.

    ``details.steps[i]`` is ``{index, gate, qubits, params, top_states,
    qubit_marginals, entangled_pairs}`` where ``index`` is the instruction's
    position in ``circuit.data``. Final measurements are ignored; the trace
    stops (QA301) at a mid-circuit measurement or any other non-unitary step.
    """
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        return input_error(TOOL, f"top_k must be a positive integer, got {top_k!r}")
    if isinstance(max_qubits, bool) or not isinstance(max_qubits, int) or max_qubits < 1:
        return input_error(TOOL, f"max_qubits must be a positive integer, got {max_qubits!r}")
    try:
        prepared = _sim.prepare(circuit)
    except CircuitInputError as exc:
        return input_error(TOOL, exc.message, exc.hint)
    n = prepared.num_qubits
    if n == 0:
        return input_error(TOOL, "circuit has no qubits")
    limit = min(max_qubits, _sim.MAX_STATEVECTOR_QUBITS)
    # A circuit that is too wide but leaves most qubits idle (typically one transpiled for a large
    # device) is traced on the qubits its gates act on; idle qubits stay in |0> and are left out.
    labels = list(range(n))
    active = sorted(_sim.touched_qubits(prepared)) or [0]
    total = n
    if n > limit and len(active) <= limit:
        prepared = _sim.restrict_qubits(prepared, active)
        labels = active
        n = len(active)
    if n > limit:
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

    with_pairs = n <= MAX_PAIR_QUBITS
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
            f"The circuit has {total} qubits but gates act on only {n} of them (details.qubits_traced). Idle "
            "qubits stay in |0> and are left out: bit i (from the right) of every basis label is qubit "
            "qubits_traced[i]; all other qubit numbers are the circuit's own."
        )
    if getattr(circuit, "layout", None) is not None:
        notes.append(
            "The circuit carries a transpiler layout: qubit numbers are its own (physical) qubits, "
            "not those of the original circuit."
        )
    if not with_pairs:
        notes.append(f"entangled_pairs is null: it is only computed for circuits of at most {MAX_PAIR_QUBITS} qubits.")

    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0
    steps: list[dict[str, Any]] = []
    problem = None
    for op in prepared.ops:
        result = _sim.apply_operation(state, op.operation, op.qubits, n)
        if result is None:
            problem = _sim.not_unitary(op)
            break
        state = result
        record: dict[str, Any] = {
            "index": op.index,
            "gate": op.operation.name,
            "qubits": [labels[q] for q in op.qubits],
            "params": [_param(p) for p in getattr(op.operation, "params", [])],
        }
        snapshot = _snapshot(state, n, top_k, with_pairs)
        if n < total:
            for marginal in snapshot["qubit_marginals"]:
                marginal["qubit"] = labels[marginal["qubit"]]
            if snapshot["entangled_pairs"] is not None:
                snapshot["entangled_pairs"] = [[labels[i], labels[j]] for i, j in snapshot["entangled_pairs"]]
        record.update(snapshot)
        steps.append(record)
    if problem is None:
        problem = prepared.unsupported

    findings: list[Finding] = []
    details: dict[str, Any] = {
        "num_qubits": total,
        "notes": notes,
        "steps": steps,
        "truncated": problem is not None,
        "measurements_stripped": prepared.stripped_measurements,
    }
    if n < total:
        details["qubits_traced"] = labels
        details["idle_qubits_skipped"] = total - n
    summary = f"Traced {len(steps)} instruction(s) on {n} qubit(s)."
    if problem is not None:
        findings.append(
            Finding(
                "QA301" if problem.kind in ("measure", "reset") else "QA901",
                f"Trace stopped: {problem.reason}. Collapse and classical control are not modelled.",
                severity="warning",
                hint="The steps before this instruction are exact. Trace the remaining part as a separate circuit.",
                location={"instruction": problem.index},
            )
        )
        summary = f"Traced {len(steps)} instruction(s) on {n} qubit(s), then stopped: {problem.reason}."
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
    return CheckResult(
        TOOL,
        "pass",
        summary,
        metrics={"num_qubits": total, "num_steps": len(steps), **({"num_qubits_traced": n} if n < total else {})},
        findings=findings,
        details=details,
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
