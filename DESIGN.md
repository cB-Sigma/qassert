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

### assert_state(circuit, target, *, atol=1e-6, up_to_global_phase=True, qubits=None, apply_layout=True) -> CheckResult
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
- **Transpiled circuits** (`apply_layout=True`, the default): a circuit with a
  transpiler `.layout` is mapped back to the original circuit's qubits exactly as
  `equiv` does (`_sim.to_virtual_order`: initial layout, then the routing
  permutation). Afterwards qubits `0..n-1` are the original (logical) qubits and
  every index in the API (`qubits=`, the target, findings) refers to them;
  `details.layout` records the mapping and `metrics.num_qubits_physical` the
  device width. Transpiler ancillas are not part of the compared state. They must
  end in |0>: the norm of the state's component with any ancilla not in |0> must
  be `<= atol` (stabilizer path: `<Z> = +1` on every ancilla), otherwise verdict
  "fail" with QA108. Ancillas that no gate touches are |0> trivially and are not
  simulated, so a 3-qubit circuit transpiled for a 127-qubit device is still an
  exact 3-qubit statevector check. `apply_layout=False` compares the physical
  qubits as they are (and says so in `details.layout_note`).
- **Target normalisation**: a statevector whose norm (or a probability dict whose
  sum) is within `max(atol, 1e-9)` of 1 is renormalised silently. A larger
  deviation is accepted only when it is explained by decimal rounding of the
  entries: renormalising changes no entry by more than 5e-5 (numbers typed to 4
  decimals, e.g. 0.7071). The target is then renormalised and a QA107 info
  finding states the original norm. Anything else is QA904. (`io.load_target`
  does not renormalise; the core decides.)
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
- **Stabilizer-path diagnoses** (> 24 qubits, stabilizer target). The compared
  state equals the target iff every target stabilizer generator `S_i` has
  expectation +1; every diagnosis is verified with that same test on the
  corrected state before it is reported:
  - `QA101.data.pauli_correction`: when every violated generator has expectation
    exactly -1 the state is `P|target>` for a Pauli `P`; one valid `P` is the
    product of the target's destabilizers of the violated generators.
  - QA102: qubit-order reversal, or one swap of two compared qubits (candidate
    pairs are those on which every violated generator has different Paulis).
  - QA105: a Z-type Pauli repairs it (solve `X v = violated` over GF(2), `X` the
    X-part of the generators): probabilities match, only signs differ.
  - QA106: one X/Y/Z/H/S/Sdg at the end, tried on every qubit in the support of
    all violated generators.
  - QA104 is not available: stabilizer simulation does not track the global
    phase (`up_to_global_phase=False` is "inconclusive" at this size).

### trace(circuit, *, max_qubits=16, top_k=4) -> CheckResult
Step through the circuit instruction by instruction (ignoring barriers). For each
step, a record in `details.steps`:
`{index, gate, qubits, params, top_states: [{basis, amplitude:[re,im], prob}],
 qubit_marginals: [{qubit, p1, purity, bloch:[x,y,z]}], entangled_pairs: [[i,j]...]}`
plus `details.notes` (bit-ordering explanation: Qiskit is little-endian, qubit 0 is
the rightmost bit). verdict is "pass" (trace is informational), unless input error.
Mid-circuit measurement: record collapse is not modelled; stop the trace there with
QA301 warning. Above max_qubits: "inconclusive" QA902.

### equiv(a, b, *, up_to_global_phase=True, method="auto", timeout=30.0, atol=1e-8, compare="auto") -> CheckResult
- Check whether two circuits implement the same unitary, or the same measured
  circuit. Both are first brought to a common form: final measurements stripped
  (their qubit -> clbit map is kept), transpiler layouts undone (`.layout`:
  initial layout and routing permutation, measurements follow the qubits), the
  narrower circuit padded with idle qubits (extra qubits must be left unchanged),
  and qubits idle in both circuits left out of the computation (results keep
  full-width bitstrings and original qubit indices).
- **Measurements.** The measurement map of a circuit is `{clbit: logical qubit
  whose final measurement it holds}`.
  - both circuits have final measurements: the maps must be equal, otherwise
    verdict "fail" with QA205 (which lists the differing classical bits, and says
    whether renaming b's qubits would make the two measured programs identical);
  - only one has measurements: they are ignored, QA103 (info) says so;
  - `compare="unitary"`: compare the unitaries before measurement;
  - `compare="measured"`: compare the circuits as measured in the computational
    basis: `U_b = D U_a` for a diagonal unitary `D`. This is exactly "same outcome
    distribution on every input state" (equal measurement operators
    `U^dagger |y><y| U` for all outcomes `y`). Transpilers remove diagonal gates
    in front of measurements, which keeps this but changes the unitary;
  - `compare="auto"` (default): "measured" when both circuits end in final
    measurements of every non-ancilla qubit, else "unitary".
  - A pass that holds only as measured circuits carries QA206 (info); a unitary
    fail whose difference is only such a diagonal carries QA206 as a diagnosis.
- **Tolerance.** One definition for every width and method: the distance between
  the circuits is an operator norm, i.e. the largest distance between the two
  output states over all normalised input states,
  - unitary: `d = min_theta ||U_b - e^{i theta} U_a||_op` (`= 2 sin(arc/4)`,
    `arc` the smallest arc containing every eigenphase of `U_a^dagger U_b`);
    with `up_to_global_phase=False`, `||U_b - U_a||_op`;
  - measured: `d = ||U_b - D U_a||_op`, `D_yy = phase(sum_x U_b[y,x] conj(U_a[y,x]))`;

  and the circuits are equivalent iff `d <= atol`. An extra `rz(eps)` anywhere is
  at `d = 2 sin(eps/4)` whatever the width. (The largest matrix-entry difference,
  the criterion of v0.1.0, is not used: it shrinks with the number of qubits for
  the same physical error. It is still reported as `metrics.max_entry_difference`.)
- method "auto": dense operators for <= 10 qubits, `mqt.qcec` for anything
  larger, or always QCEC if requested ("qcec"), or "operator" (<= 12 qubits).
  - operator: `d <= atol` is decided exactly. Cheap rigorous bounds first
    (Frobenius norm of the difference from above; the columns of the difference,
    minimised jointly over the global phase, from below), eigenvalues only when
    the bounds do not settle it. `metrics.operator_distance_lower_bound` /
    `_upper_bound` bracket `d`.
  - QCEC: run with `trace_threshold = atol` (measured: its alternating checker
    then flags an `rz(eps)` error exactly when `eps/2 > atol`) and
    `fidelity_threshold = max(1e-8, atol**2)`. Then an exact post-check: both
    circuits are simulated on a deterministic set of inputs (<= 24 qubits; work
    budget `PROBE_BUDGET`), which gives a rigorous lower bound
    `min_theta max_r ||U_b r - e^{i theta} U_a r||` on `d`
    (measured: `max_r || |U_b r| - |U_a r| ||`).
    - bound `> atol`: "fail", confidence "exact", decided by simulation alone
      (whatever QCEC reported: equivalent within its own numerics, undecided, ...);
    - QCEC "equivalent", no such witness: "pass", confidence "formal";
    - QCEC "not equivalent", no witness: decided exactly by dense operators
      (<= 12 qubits); above that QCEC is re-run with a 4x looser tolerance: still
      different -> "fail" ("formal"); equivalent at the looser tolerance ->
      "inconclusive" QA903 (the difference is comparable to `atol`);
    - a simulated fidelity more than 1e-6 below 1 after QCEC said "equivalent" is
      a checker disagreement: "inconclusive" QA903.
    - measured comparison: QCEC first checks the unitaries; if they differ it
      checks the 2n-qubit circuits `U^dagger . CNOT-fan-out . U`
      `= sum_y (U^dagger |y><y| U) (x) X^y`, which are equal iff `U_b = D U_a`.
    - Known limits: QCEC's ZX checker treats phases within about 5e-8 rad as
      equal, so with `atol < 5e-8` a difference below 5e-8 that no probe input
      exposes can pass. QCEC's checkers race each other; near its tolerance the
      reported `details.qcec_outcome` can vary between runs (results decided by
      simulation do not include it).
- verdict mapping: equivalent -> pass; equivalent up to global phase -> pass with
  QA204 info (or fail if up_to_global_phase=False and compare is unitary);
  not equivalent -> fail; probably equivalent / timeout / no information ->
  "inconclusive" (QA902/QA903), with `confidence` set accordingly.
- On fail: QA201 not equivalent, plus a counterexample.
  - operator path: the computational-basis input whose outputs differ most (ties
    to the smaller index), or a superposition of two basis inputs when the
    circuits differ only by input-dependent phases. Measured comparison: the
    input whose outcome distributions differ most (total variation).
  - QCEC path (11-24 qubits): the best input among the simulated probes:
    |0...0>, |1...1>, inputs that switch on the qubits of the gates in which the
    two circuits differ (also pulled back through the common gate prefix), every
    single-qubit flip, seeded random basis states and seeded random product
    states. Preference: a basis input, then a two-basis-state superposition, then
    a product state (given as per-qubit `ry`/`rz` angles).
  - `counterexample.separates_outputs` is true only when the reported input's
    output fidelity is below `1 - 1e-9` (or the distributions differ by more than
    1e-9); otherwise the message says that no tried input separates the circuits.
  - QA202 if b equals a with qubits permuted (n <= 8). QA203 if b equals a up to
    a single-qubit gate on one wire at the start or the end.
- metrics: `process_fidelity`, `max_entry_difference`,
  `operator_distance_lower_bound`, `operator_distance_upper_bound` (operator
  path), `num_qubits_a`, `num_qubits_b`.

### cost(circuit, *, backend=None, optimization_level=2, seed=0) -> CheckResult
Counts before and after transpilation: depth, size, two-qubit gate count, gate
counts by name, number of qubits. `backend` is a fake backend name like
"FakeSherbrooke" from `qiskit_ibm_runtime.fake_provider` if installed, else a
generic target from `qiskit.providers.fake_provider.GenericBackendV2` with a stated
basis and coupling map. Always verdict "pass" unless input error. Optional
`budget={"two_qubit_gates": int, "depth": int}`: fail with QA401 if exceeded.

## Determinism

Simulation is exact (statevector, operator) or formally checked (QCEC). No
sampling: the probe inputs `equiv` simulates after QCEC are a fixed, seeded list
and each is simulated exactly. `seed` fixes transpiler randomness in `cost`. Same
input, same JSON output (one caveat: QCEC runs its checkers in parallel, so the
informational `details.qcec_outcome` can vary for differences near its tolerance).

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
| QA107 | Target renormalised: its norm / sum was off by decimal rounding (info) |
| QA108 | Transpiler ancilla qubits not returned to \|0> |
| QA201 | Circuits not equivalent (with counterexample) |
| QA202 | Equivalent after qubit permutation |
| QA203 | Equivalent up to one single-qubit gate at start or end |
| QA204 | Equivalent up to global phase (info) |
| QA205 | Measurement mapping (qubit -> classical bit) differs |
| QA206 | Differs only by a diagonal phase before measurement (info on a measured pass, diagnosis on a unitary fail) |
| QA301 | Trace stopped at mid-circuit measurement |
| QA401 | Cost budget exceeded |
| QA901 | Unsupported circuit feature (mid-circuit measurement, classical control) |
| QA902 | Too large for exact checking |
| QA903 | Checker timed out or returned no information |
| QA904 | Invalid input (could not parse circuit or target, width mismatch, etc.) |
