"""cost(): gate counts and depth before and after transpiling to a target.

Backends
--------
``backend`` names one of:

* a fake IBM backend from ``qiskit_ibm_runtime.fake_provider`` (for example
  ``"FakeSherbrooke"``), only when ``qiskit-ibm-runtime`` is installed;
* a built-in generic target, built with
  ``qiskit.providers.fake_provider.GenericBackendV2``. Every generic target uses
  the basis ``["cx", "rz", "sx", "x"]`` (plus measure/reset/delay and control
  flow), no noise model, and a fixed seed:

  ``"generic-heavyhex"``  57-qubit heavy-hex lattice (distance 5, IBM Eagle-like)
  ``"generic-line"``      linear chain sized to the circuit
  ``"generic-line-N"``    linear chain of N qubits
  ``"generic-ring-N"``    ring of N qubits
  ``"generic-grid-RxC"``  R x C square grid
  ``"all-to-all"``        fully connected, sized to the circuit
  ``"all-to-all-N"``      fully connected, N qubits

``backend=None`` means ``"generic-heavyhex"`` (``"all-to-all"`` if the circuit is
wider than 57 qubits).

Results are deterministic for a given (circuit, backend, optimization_level,
seed): ``seed`` is passed both to the generic backend and as
``seed_transpiler``.
"""

from __future__ import annotations

import re
from typing import Any

from qassert.result import CheckResult, Finding, input_error

TOOL = "cost"

GENERIC_BASIS = ["cx", "rz", "sx", "x"]
HEAVYHEX_DISTANCE = 5  # 57 qubits
DEFAULT_BACKEND = "generic-heavyhex"
GENERIC_NAMES = [
    "generic-heavyhex",
    "generic-line",
    "generic-line-N",
    "generic-ring-N",
    "generic-grid-RxC",
    "all-to-all",
    "all-to-all-N",
]
BUDGET_KEYS = ("two_qubit_gates", "depth", "size")
#: Budget keys judged on the circuit as given (see :mod:`qassert.core._tcount`), not on the transpiled one.
T_BUDGET_KEYS = ("t_count", "t_depth")
_MAX_GENERIC_QUBITS = 1000


class _BackendError(ValueError):
    pass


def _ibm_fake_names() -> list[str]:
    try:
        from qiskit_ibm_runtime import fake_provider  # type: ignore[import-not-found]
    except Exception:
        return []
    names = []
    for name in dir(fake_provider):
        if not name.startswith("Fake"):
            continue
        obj = getattr(fake_provider, name)
        if isinstance(obj, type) and hasattr(obj, "num_qubits") and "Provider" not in name:
            names.append(name)
    return sorted(names)


def available_backends() -> list[str]:
    """Backend names accepted by :func:`cost` in this environment."""
    return GENERIC_NAMES + _ibm_fake_names()


def _generic(num_qubits: int, edges: list[list[int]] | None, seed: int, label: str, topology: str):
    from qiskit.providers.fake_provider import GenericBackendV2

    if num_qubits < 1 or num_qubits > _MAX_GENERIC_QUBITS:
        raise _BackendError(f"backend {label!r}: qubit count must be between 1 and {_MAX_GENERIC_QUBITS}")
    if edges is not None and not edges and num_qubits > 1:
        raise _BackendError(f"backend {label!r} has no couplings")
    backend = GenericBackendV2(
        num_qubits,
        basis_gates=list(GENERIC_BASIS),
        coupling_map=edges if edges else None,
        seed=seed,
        noise_info=False,
        control_flow=True,
    )
    info = {
        "name": label,
        "kind": "generic",
        "num_qubits": num_qubits,
        "basis_gates": list(GENERIC_BASIS),
        "topology": topology,
        "noise_model": False,
    }
    return backend, info


def resolve_backend(name: str | None, circuit_qubits: int, seed: int = 0):
    """Return ``(backend, info_dict)`` for a backend name. Raises ValueError."""
    from qiskit.transpiler import CouplingMap

    if name is None:
        heavy = CouplingMap.from_heavy_hex(HEAVYHEX_DISTANCE)
        name = DEFAULT_BACKEND if circuit_qubits <= heavy.size() else "all-to-all"
    if not isinstance(name, str):
        raise _BackendError(f"backend must be a string name, got {type(name).__name__}")
    key = name.strip()
    low = key.lower()
    n_circ = max(circuit_qubits, 1)

    if low == "generic-heavyhex":
        cmap = CouplingMap.from_heavy_hex(HEAVYHEX_DISTANCE)
        return _generic(cmap.size(), [list(e) for e in cmap.get_edges()], seed, key,
                        f"heavy-hex lattice, distance {HEAVYHEX_DISTANCE}")
    if low == "generic-line":
        cmap = CouplingMap.from_line(n_circ)
        return _generic(n_circ, [list(e) for e in cmap.get_edges()], seed, key, "linear chain")
    m = re.fullmatch(r"generic-line-(\d+)", low)
    if m:
        n = int(m.group(1))
        cmap = CouplingMap.from_line(n)
        return _generic(n, [list(e) for e in cmap.get_edges()], seed, key, "linear chain")
    m = re.fullmatch(r"generic-ring-(\d+)", low)
    if m:
        n = int(m.group(1))
        if n < 3:
            raise _BackendError("generic-ring-N needs N >= 3")
        cmap = CouplingMap.from_ring(n)
        return _generic(n, [list(e) for e in cmap.get_edges()], seed, key, "ring")
    m = re.fullmatch(r"generic-grid-(\d+)x(\d+)", low)
    if m:
        r, c = int(m.group(1)), int(m.group(2))
        cmap = CouplingMap.from_grid(r, c)
        return _generic(r * c, [list(e) for e in cmap.get_edges()], seed, key, f"{r}x{c} square grid")
    if low == "all-to-all":
        return _generic(n_circ, None, seed, key, "fully connected")
    m = re.fullmatch(r"all-to-all-(\d+)", low)
    if m:
        return _generic(int(m.group(1)), None, seed, key, "fully connected")

    ibm = _ibm_fake_names()
    if key in ibm:
        from qiskit_ibm_runtime import fake_provider  # type: ignore[import-not-found]

        backend = getattr(fake_provider, key)()
        info = {
            "name": key,
            "kind": "qiskit_ibm_runtime.fake_provider",
            "num_qubits": backend.num_qubits,
            "basis_gates": sorted(
                op for op in backend.operation_names
                if op not in ("measure", "reset", "delay", "barrier")
                and op not in ("if_else", "while_loop", "for_loop", "switch_case", "break", "continue", "box")
            ),
            "topology": "device coupling map",
            "noise_model": True,
        }
        return backend, info

    valid = ", ".join(available_backends())
    hint = "Valid backends: " + valid
    if not ibm:
        hint += " (install qiskit-ibm-runtime to also use IBM fake backends such as FakeSherbrooke)"
    raise _BackendError(f"unknown backend {name!r}. {hint}")


def circuit_stats(circuit) -> dict[str, Any]:
    """Counts for one circuit. Directives (barriers) do not count toward size/depth/2q."""
    two_q = 0
    multi_q = 0
    active: set[int] = set()
    for inst in circuit.data:
        op = inst.operation
        if getattr(op, "_directive", False) or op.name == "barrier":
            continue
        nq = len(inst.qubits)
        for q in inst.qubits:
            active.add(circuit.find_bit(q).index)
        if op.name in ("measure", "reset", "delay"):
            continue
        if nq == 2:
            two_q += 1
        elif nq > 2:
            multi_q += 1

    def is_2q(x):
        op = x.operation
        return len(x.qubits) == 2 and not getattr(op, "_directive", False) and op.name != "barrier"

    return {
        "num_qubits": circuit.num_qubits,
        "active_qubits": len(active),
        "depth": circuit.depth(),
        "two_qubit_depth": circuit.depth(is_2q) if two_q else 0,
        "size": circuit.size(),
        "two_qubit_gates": two_q,
        "multi_qubit_gates": multi_q,
        "count_ops": {k: int(v) for k, v in sorted(circuit.count_ops().items())},
    }


def cost(circuit, *, backend: str | None = None, optimization_level: int = 2, seed: int = 0,
         budget: dict[str, int] | None = None, bindings: Any = None,
         synthesis_epsilon: float | None = None) -> CheckResult:
    """Transpile ``circuit`` to ``backend`` and report counts before and after.

    Verdict is "pass" unless the input is invalid ("error", QA904) or a
    ``budget`` is exceeded ("fail", QA401). Budget keys ``two_qubit_gates``,
    ``depth`` and ``size`` are compared against the transpiled circuit.

    T-count and T-depth (:mod:`qassert.core._tcount` has the exact
    definitions) are reported for the circuit as given (``metrics.t_count``,
    ``metrics.t_depth``, ``details.t.before``) and for the transpiled circuit
    (``details.t.after``). Budget keys ``t_count`` and ``t_depth`` are judged
    on the circuit **as given**: "fail" (QA401) when the T gates that are
    there already exceed the budget; "pass" only when the circuit is a
    Clifford+T circuit within it; "inconclusive" (QA402) when the budget is
    not exceeded by the T gates but the circuit also has rotations by other
    angles, unbound parameters or gates that cannot be expanded, whose T cost
    is not a count. ``synthesis_epsilon`` adds a labelled *estimate* of the
    T-count after approximating every rotation to that accuracy
    (``details.t.before.synthesis_estimate``); it never enters a verdict.

    ``bindings`` (a ``{parameter or name: number}`` dict, or a list of them)
    binds a parameterised circuit first; see :mod:`qassert.core._params`.

    No simulation engine is involved (the numbers are gate counts), so there is
    no ``engine`` argument; ``details.engine`` says so.
    """
    from qassert.convert import convert_args
    from qassert.engines.session import no_engine

    (circuit,), rejected = convert_args(TOOL, circuit)  # Cirq / PennyLane inputs
    if rejected is not None:
        return no_engine(rejected, "a Cirq / PennyLane input could not be converted to a Qiskit circuit")

    def run(bound):
        return no_engine(
            _cost(bound, backend=backend, optimization_level=optimization_level, seed=seed, budget=budget,
                  synthesis_epsilon=synthesis_epsilon),
            "cost counts the gates of the transpiled circuit; no simulation engine is involved",
        )

    if bindings is not None:
        from qassert.core import _params

        return _params.with_bindings(TOOL, run, [circuit], bindings)
    return run(circuit)


def _cost(circuit, *, backend: str | None, optimization_level: int, seed: int,
          budget: dict[str, int] | None, synthesis_epsilon: float | None = None) -> CheckResult:
    from qiskit import QuantumCircuit, transpile

    from qassert.core import _tcount

    if not isinstance(circuit, QuantumCircuit):
        return input_error(TOOL, f"expected a QuantumCircuit, got {type(circuit).__name__}")
    from qassert.core import _sim

    misnamed = _sim.misnamed_instruction(circuit)
    if misnamed is not None:  # the transpiler and the counts would take it for that instruction
        return input_error(
            TOOL, f"circuit has a user-defined operation named '{misnamed[0]}' that is not Qiskit's "
                  f"{misnamed[1]} instruction",
            hint="Rename it: operations with this name are not counted as gates.")
    if optimization_level not in (0, 1, 2, 3):
        return input_error(TOOL, f"optimization_level must be 0, 1, 2 or 3, got {optimization_level!r}")
    if not isinstance(seed, int) or isinstance(seed, bool):
        return input_error(TOOL, f"seed must be an integer, got {seed!r}")
    if budget is not None:
        if not isinstance(budget, dict):
            return input_error(TOOL, "budget must be a dict like {\"two_qubit_gates\": 20, \"depth\": 50}")
        bad = [k for k in budget if k not in BUDGET_KEYS + T_BUDGET_KEYS]
        if bad:
            return input_error(TOOL, f"unknown budget keys {bad}; valid keys: {list(BUDGET_KEYS + T_BUDGET_KEYS)}")
        for k, v in budget.items():
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                return input_error(TOOL, f"budget[{k!r}] must be a non-negative integer, got {v!r}")
    if synthesis_epsilon is not None:
        if (isinstance(synthesis_epsilon, bool) or not isinstance(synthesis_epsilon, (int, float))
                or not 0 < float(synthesis_epsilon) < 1):
            return input_error(TOOL, f"synthesis_epsilon must be a number in (0, 1), got {synthesis_epsilon!r}")

    try:
        be, info = resolve_backend(backend, circuit.num_qubits, seed)
    except ValueError as exc:
        msg = str(exc)
        hint = None
        if ". Valid backends:" in msg:
            msg, hint = msg.split(". ", 1)
        return input_error(TOOL, msg, hint=hint)

    if circuit.num_qubits > info["num_qubits"]:
        return input_error(
            TOOL,
            f"circuit has {circuit.num_qubits} qubits but backend {info['name']!r} has {info['num_qubits']}",
            hint="Pick a larger backend, e.g. 'all-to-all' or 'generic-line' (sized to the circuit).",
        )

    before = circuit_stats(circuit)
    try:
        out = transpile(circuit, backend=be, optimization_level=optimization_level, seed_transpiler=seed)
    except Exception as exc:  # transpiler rejects some inputs (e.g. unsupported ops)
        return input_error(TOOL, f"transpilation failed: {type(exc).__name__}: {exc}")
    after = circuit_stats(out)
    t_before, t_after = _tcount.analyse(circuit), _tcount.analyse(out)
    if synthesis_epsilon is not None:
        t_before["synthesis_estimate"] = _tcount.synthesis_estimate(t_before, float(synthesis_epsilon))
        t_after["synthesis_estimate"] = _tcount.synthesis_estimate(t_after, float(synthesis_epsilon))

    layout: dict[str, Any] | None = None
    if out.layout is not None:
        try:
            layout = {
                "initial": list(out.layout.initial_index_layout(filter_ancillas=True)),
                "final": list(out.layout.final_index_layout(filter_ancillas=True)),
                "note": "initial[i] is the physical qubit virtual qubit i starts on; "
                        "final[i] is where it ends after routing swaps.",
            }
        except Exception:
            layout = None

    metrics = {
        "num_qubits": before["num_qubits"],
        "depth_before": before["depth"],
        "depth_after": after["depth"],
        "size_before": before["size"],
        "size_after": after["size"],
        "two_qubit_gates_before": before["two_qubit_gates"],
        "two_qubit_gates_after": after["two_qubit_gates"],
        "two_qubit_depth_after": after["two_qubit_depth"],
        "active_qubits_after": after["active_qubits"],
        "t_count": t_before["t_count"],
        "t_depth": t_before["t_depth"],
        "rotation_count": t_before["rotation_count"],
        "parameterized_rotation_count": t_before["parameterized_rotation_count"],
        "t_count_after": t_after["t_count"],
        "t_depth_after": t_after["t_depth"],
        "rotation_count_after": t_after["rotation_count"],
    }

    findings: list[Finding] = []
    exceeded = []
    for key in BUDGET_KEYS:
        if budget and key in budget and after[key] > budget[key]:
            exceeded.append(key)
            findings.append(Finding(
                "QA401",
                f"{key} after transpilation is {after[key]}, budget is {budget[key]}",
                hint="Reduce gate count (cancel adjacent gates, choose a better decomposition or layout), "
                     "try optimization_level=3, or raise the budget if it was too strict.",
                data={"metric": key, "actual": after[key], "budget": budget[key]},
            ))

    undecided = []
    for key in T_BUDGET_KEYS:
        if not budget or key not in budget:
            continue
        known = t_before[key + "_lower_bound"]
        data = {"metric": key, "actual": t_before[key], "lower_bound": known, "budget": budget[key],
                "circuit": "as given", "clifford_plus_t": t_before["clifford_plus_t"],
                "rotation_count": t_before["rotation_count"],
                "parameterized_rotation_count": t_before["parameterized_rotation_count"],
                "unknown_gates": t_before["unknown_gates"]}
        label = "T-count" if key == "t_count" else "T-depth"
        if known > budget[key]:
            exceeded.append(key)
            findings.append(Finding(
                "QA401",
                f"{label} of the circuit as given is "
                + (f"{known}" if t_before["clifford_plus_t"] else f"at least {known}")
                + f", budget is {budget[key]}",
                hint="Remove T gates (cancel adjacent t/tdg, merge rotations, use a decomposition with fewer T "
                     "gates), or raise the budget if it was too strict. details.t.before.by_gate shows where "
                     "they come from.",
                data=data,
            ))
        elif not t_before["clifford_plus_t"]:
            undecided.append(key)
            parts = []
            if t_before["rotation_count"]:
                parts.append(f"{t_before['rotation_count']} rotation(s) by angles that are not multiples of pi/4")
            if t_before["parameterized_rotation_count"]:
                parts.append(f"{t_before['parameterized_rotation_count']} rotation(s) by unbound parameters")
            if t_before["unknown_gates"]:
                parts.append(f"{t_before['unknown_gates']} gate(s) that cannot be expanded")
            have = (f"its T gates give T-depth {known}" if key == "t_depth" else f"the circuit has {known} T gate(s)")
            findings.append(Finding(
                "QA402",
                f"{label} budget {budget[key]} cannot be decided: {have}, within the budget, "
                + "but also " + ", ".join(parts) + ", whose T cost is not a count",
                severity="warning",
                hint="Synthesise the rotations into Clifford+T first (their T cost depends on the accuracy; "
                     "synthesis_epsilon gives an estimate), bind the parameters with bindings=, or replace "
                     "the gates without a definition.",
                data=data,
            ))

    details = {
        "backend": info,
        "optimization_level": optimization_level,
        "seed": seed,
        "before": before,
        "after": after,
        "layout": layout,
        "budget": budget,
        "t": {"semantics": _tcount.SEMANTICS, "before": t_before, "after": t_after},
        "notes": "Barriers are excluded from size, depth and two-qubit counts but listed in count_ops. "
                 "two_qubit_gates excludes measure/reset; gates on 3+ qubits are counted in multi_qubit_gates.",
    }
    summ = (f"on {info['name']} (opt level {optimization_level}): "
            f"depth {before['depth']} -> {after['depth']}, "
            f"2q gates {before['two_qubit_gates']} -> {after['two_qubit_gates']}, "
            f"size {before['size']} -> {after['size']}")
    if exceeded:
        return CheckResult(TOOL, "fail", "budget exceeded (" + ", ".join(exceeded) + ") " + summ,
                           confidence="exact", metrics=metrics, findings=findings, details=details)
    if undecided:
        return CheckResult(TOOL, "inconclusive",
                           "budget not decided (" + ", ".join(undecided) + ": the circuit is not Clifford+T) " + summ,
                           confidence="none", metrics=metrics, findings=findings, details=details)
    return CheckResult(TOOL, "pass", summ, confidence="exact", metrics=metrics, findings=findings,
                       details=details)
