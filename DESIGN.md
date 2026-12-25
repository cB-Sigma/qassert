# qassert design (v0.1)

qassert is a deterministic checker for quantum circuits. It never calls an LLM.
Its main users are AI coding agents (via MCP and the CLI) and CI (via pytest), so
every result is structured JSON first and readable text second.

Target stack: Python >= 3.10, Qiskit 2.x, mqt.qcec 3.x, mcp (Python SDK) 2.x.

## Package layout

```
src/qassert/
  __init__.py        public API re-exports: assert_state, trace, equiv, cost, CheckResult
  result.py          CheckResult, Finding, Verdict, codes          (shared, already written)
  core/
    states.py        assert_state()                                  (core)
    trace.py         trace()                                         (core)
    equiv.py         equiv()                                         (core)
    _sim.py          shared simulation helpers                       (core)
    cost.py          cost()                                          (infra)
  io.py              load_circuit(), load_target()                   (infra)
  cli.py             `qassert` command                               (infra)
  mcp_server.py      MCP server `qassert-mcp`                        (infra)
  pytest_plugin.py   pytest helpers / fixtures                       (infra)
tests/
```

Core functions take `qiskit.QuantumCircuit` objects (and numpy arrays / dicts for
targets) and return `CheckResult`. They do no file or string parsing. `io.py`
converts from OpenQASM 2/3 strings, `.qasm` files and Python files that define a
circuit, and the CLI and MCP layers call `io` then the core.

## Core function contracts

All return `CheckResult` (see `result.py`). None raise on a failed check; they
raise only for programming errors. Bad user input becomes `verdict="error"` with a
`QA9xx` finding.

### assert_state(circuit, target, *, atol=1e-6, up_to_global_phase=True, qubits=None) -> CheckResult
- `circuit`: QuantumCircuit. Final measurements and barriers are stripped before
  simulation (record a QA103 info finding if measurements were stripped). Mid-circuit
  measurement or classical control: verdict "error" with QA901 in v0.1.
- `target`: one of
  - array-like statevector (length 2**n, Qiskit little-endian ordering),
  - `qiskit.quantum_info.Statevector`,
  - dict mapping bitstrings to probabilities, e.g. `{"00": 0.5, "11": 0.5}`
    (bitstrings in Qiskit order, qubit 0 rightmost) -> compares probabilities only,
    and says so in the result (`details.compared="probabilities"`),
  - QuantumCircuit whose output state is the target,
  - a named state string: "bell" (Phi+), "ghz", "w", "plus", "zero" for the
    circuit's width (or `qubits` width).
- `qubits`: optional subset of qubits to check; then compare the reduced state
  (density matrix fidelity) of that subset.
- metrics: `fidelity`, `trace_distance` (where defined), `num_qubits`.
- On fail, findings must try to diagnose, in this order:
  - QA101 state mismatch (always on fail), with the top-k (k=8) amplitudes or
    probabilities that differ most: basis state, expected, actual.
  - QA102 qubit ordering: the actual state equals the target after reversing qubit
    order (endianness), or after some other permutation of qubits (search all
    permutations only for n <= 8). Hint names the permutation.
  - QA104 global phase only (when up_to_global_phase=False and it matches up to phase).
  - QA105 relative phase error: probabilities match but amplitudes do not.
  - QA106 single-qubit correction: the state matches after applying one
    X/Z/Y/H/S/Sdg on one qubit (n <= 12). Hint names the gate and qubit.
- Exact statevector simulation up to 24 qubits; above that, if the circuit is
  Clifford use stabilizer methods, else verdict "inconclusive" with QA902.

### trace(circuit, *, max_qubits=16, top_k=4) -> CheckResult
Step through the circuit instruction by instruction (ignoring barriers). For each
step, a record in `details.steps`:
`{index, gate, qubits, params, top_states: [{basis, amplitude:[re,im], prob}],
 qubit_marginals: [{qubit, p1, purity, bloch:[x,y,z]}], entangled_pairs: [[i,j]...]}`
plus `details.notes` (bit-ordering explanation: Qiskit is little-endian, qubit 0 is
the rightmost bit). verdict is "pass" (trace is informational), unless input error.
Mid-circuit measurement: record collapse is not modelled; stop the trace there with
QA301 warning. Above max_qubits: "inconclusive" QA902.

### equiv(a, b, *, up_to_global_phase=True, method="auto", timeout=30.0) -> CheckResult
- Check whether two circuits implement the same unitary. Handles different
  qubit counts caused by transpilation (ancillas, layouts) via QCEC's own handling;
  if layouts differ (a transpiled circuit), take layout info from the circuit's
  `.layout` when present.
- method "auto": exact `qiskit.quantum_info.Operator.equiv` for <= 10 qubits, plus
  `mqt.qcec.verify` for anything larger, or always QCEC if requested ("qcec"),
  or "operator".
- verdict mapping: equivalent -> pass; equivalent up to global phase -> pass with
  QA204 info (or fail if up_to_global_phase=False); not equivalent -> fail;
  probably equivalent / timeout / no information -> "inconclusive" (QA902/QA903),
  with `confidence` set accordingly.
- On fail: QA201 not equivalent, plus a counterexample: a computational basis
  input |x> where the outputs differ most, with both output states' top amplitudes
  (for <= 12 qubits). QA202 if b equals a with qubits permuted (n <= 8). QA203 if
  b equals a up to a single-qubit gate on one wire at the start or the end.
- metrics: `process_fidelity` when computed, `num_qubits_a`, `num_qubits_b`.

### cost(circuit, *, backend=None, optimization_level=2, seed=0) -> CheckResult
Counts before and after transpilation: depth, size, two-qubit gate count, gate
counts by name, number of qubits. `backend` is a fake backend name like
"FakeSherbrooke" from `qiskit_ibm_runtime.fake_provider` if installed, else a
generic target from `qiskit.providers.fake_provider.GenericBackendV2` with a stated
basis and coupling map. Always verdict "pass" unless input error. Optional
`budget={"two_qubit_gates": int, "depth": int}`: fail with QA401 if exceeded.

## Determinism

Simulation is exact (statevector, operator) or formally checked (QCEC). No
sampling in v0.1. `seed` fixes transpiler randomness in `cost`. Same input, same
JSON output.

## JSON result shape

See `result.py`. Every result has: `tool`, `qassert_version`, `verdict`
(pass|fail|inconclusive|error), `confidence` (exact|formal|heuristic|none),
`summary` (one line), `metrics` (dict of numbers), `findings` (list), `details`
(tool-specific, JSON-serialisable). Complex numbers are `[re, im]`. Floats rounded
to 10 decimal places.

## Finding codes

| Code | Meaning |
|---|---|
| QA101 | State mismatch |
| QA102 | Matches after qubit permutation (e.g. endianness reversal) |
| QA103 | Final measurements stripped before comparing states (info) |
| QA104 | Differs only by global phase |
| QA105 | Probabilities match, phases differ |
| QA106 | Matches after one single-qubit gate correction |
| QA201 | Circuits not equivalent (with counterexample) |
| QA202 | Equivalent after qubit permutation |
| QA203 | Equivalent up to one single-qubit gate at start or end |
| QA204 | Equivalent up to global phase (info) |
| QA301 | Trace stopped at mid-circuit measurement |
| QA401 | Cost budget exceeded |
| QA901 | Unsupported circuit feature (mid-circuit measurement, classical control) |
| QA902 | Too large for exact checking |
| QA903 | Checker timed out or returned no information |
| QA904 | Invalid input (could not parse circuit or target, width mismatch, etc.) |
