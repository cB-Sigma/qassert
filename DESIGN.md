# qassert design

qassert is a deterministic checker for quantum circuits. It never calls an LLM.
Its main users are AI coding agents (via MCP and the CLI) and CI (via pytest), so
every result is structured JSON first and readable text second.

Target stack: Python >= 3.11.5, Qiskit 2.x, mqt.qcec >= 3.12, mcp (Python SDK) 2.x.

## Package layout

```
src/qassert/
  __init__.py        public API re-exports: assert_state, trace, equiv, cost, run_check, CheckResult
  result.py          CheckResult, Finding, Verdict, codes
  core/
    states.py        assert_state()
    trace.py         trace()
    equiv.py         equiv()
    _sim.py          shared exact simulation of unitary circuits, layouts
    _dynamic.py      exact simulation of dynamic circuits (branch enumeration, density fallback)
    _dynstate.py     assert_state for dynamic circuits and classical distributions
    _dynequiv.py     equiv for dynamic circuits (quantum instruments)
    cost.py          cost()
  _deadline.py       run_check(): any core check under a wall-clock limit
  io.py              load_circuit(), load_target(), load_target_for()
  cli.py             `qassert` command
  mcp_server.py      MCP server `qassert-mcp`
  pytest_plugin.py   pytest helpers / fixtures
tests/
```

Core functions take `qiskit.QuantumCircuit` objects (and numpy arrays / dicts for
targets) and return `CheckResult`. They do no file or string parsing. `io.py`
converts from OpenQASM 2/3 strings, `.qasm` files and Python files that define a
circuit. It validates targets (format, length, finite, not all zero) and never
changes their values: whether a norm away from 1 is acceptable is decided by
`assert_state` alone. The CLI, the MCP server and the pytest helpers call `io`,
then run the core check through `run_check`.

### run_check(name, *args, timeout=None, **kwargs) -> CheckResult
`_deadline.run_check` runs core check `name` (`"assert_state"`, `"equiv"`,
`"trace"`, `"cost"`) with `args` / `kwargs` passed through unchanged, so every
option of a core function is available to every front end. With a `timeout`,
inputs above 14 qubits or 2,000 instructions run in a fresh worker process
(`python -m qassert._deadline`) that is killed at the limit; the result is then
verdict "inconclusive" with QA903. For `equiv`, QCEC's own time budget is set
slightly below the wall-clock limit. The plain core functions have no limit.
Inputs are pickled; a circuit that cannot be pickled is sent as OpenQASM 3,
unless that would change it (a layout, or qubits / classical bits outside
registers, which the exporter declares first and so renumbers): then the check
runs in-process and `details.timeout_enforced` is false.

## Core function contracts

All return `CheckResult` (see `result.py`). None raise on a failed check; they
raise only for programming errors. Bad user input becomes `verdict="error"` with a
`QA9xx` finding.

### assert_state(circuit, target, *, atol=1e-6, up_to_global_phase=True, qubits=None, apply_layout=True, per_outcome=None, clbits=None) -> CheckResult
- `circuit`: QuantumCircuit. Final measurements and barriers are stripped before
  simulation (record a QA103 info finding if measurements were stripped). Circuits
  with mid-circuit measurement, reset or classical control are *dynamic* and
  handled as described under "Dynamic circuits" below.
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
  qubits as they are (and says so in `details.layout_note`). A *target* circuit
  with a layout is treated the same way: its layout is undone, its width is its
  number of original qubits, and its ancillas must end in |0> (else QA904).
- **Target normalisation**: a statevector whose norm (or a probability dict whose
  sum) is within `max(atol, 1e-9)` of 1 is renormalised silently. A larger
  deviation is accepted only when it is explained by decimal rounding of the
  entries: renormalising changes no entry by more than 5e-5 (numbers typed to 4
  decimals, e.g. 0.7071). The target is then renormalised and a QA107 info
  finding states the original norm. Anything else is QA904.
- metrics: `fidelity`, `trace_distance` (where defined), `num_qubits`.
- On fail, findings must try to diagnose, in this order:
  - QA101 state mismatch (always on fail), with the top-k (k=8) amplitudes or
    probabilities that differ most: basis state, expected, actual.
  - QA102 qubit ordering: the actual state equals the target after reversing qubit
    order (endianness), or after some other permutation of qubits (search all
    permutations only for n <= 8, n <= 6 for reduced states). Hint names the
    permutation.
  - QA104 global phase only (when up_to_global_phase=False and it matches up to phase).
  - QA105 relative phase error: probabilities match but amplitudes do not.
  - QA106 single-qubit correction: the state matches after applying one
    X/Y/Z/H/S/Sdg/T/Tdg on one qubit at the end, or one H/X on one qubit at the
    start (n <= 12). Hint names the gate, qubit and position.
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

#### Dynamic circuits (assert_state)

A circuit is dynamic when it has a measurement that is not final, a reset (or
`initialize`) of a qubit after a gate has acted on it, a control-flow
operation, a `store`, or a composite instruction that is not a plain unitary. It is simulated exactly by
`_dynamic.simulate` (next section). Its output is a classical-quantum state
`{c: (p_c, rho_c)}`: for every value `c` of the classical bits, its probability
and the state of the qubits given `c`.

- **Final measurements.** A top-level measurement is final when every later
  top-level instruction is a barrier, a delay, another final measurement, or an
  operation without classical bits that does not act on the measured qubit, and
  no control-flow or classical operation follows. Final measurements are left
  out of the compared quantum state (QA103) and included in classical
  distributions.
- **State target** (statevector, named state, circuit), on `qubits` (default
  all): the averaged state `rho = sum_c p_c rho_c` must be within trace distance
  `atol` of the target, and with `per_outcome=True` (the default, `None` means
  True) every outcome with `p_c > atol**2` must have `rho_c` within trace
  distance `atol` of the target on its own. The average alone is a weak test:
  for a pure target `D(rho, t) >= sum_c p_c (1 - F_c)` and
  `D(rho_c, t) <= sqrt(1 - F_c)`, so an average within `atol` only gives
  `D(rho_c, t) <= sqrt(atol / p_c)` per outcome (two outcomes of probability
  1/2 left in `ry(+-0.002)|0>` instead of `|0>` are each at distance 1e-3;
  their average is at distance 1e-6). `per_outcome=False`
  only requires the average. A global phase is not observable in this
  comparison: `up_to_global_phase` has no effect.
  - `details.outcomes`: `{clbits, probability, fidelity, trace_distance,
    matches}` per outcome (the 32 most probable; `ignored` marks outcomes at or
    below the probability floor). The floor is `atol**2`, raised to
    `dropped / (atol / 1000)` when the simulator dropped probability `dropped`
    (a loop tail): an outcome is only judged when what was dropped is negligible
    next to it. It is reported in `details.outcomes_ignored_below_probability`. metrics: `fidelity`, `trace_distance` (of the
    average), `num_outcomes`, `num_outcomes_failing`, `min_outcome_fidelity`,
    `max_outcome_trace_distance`.
  - Findings on fail: QA101 (average differs), QA109 (outcomes that differ,
    each with the single-qubit gate `fix` that repairs it when one of
    X/Y/Z/H/S/Sdg/T/Tdg does), QA102 / QA106 on the averaged state. With
    `per_outcome=False`, failing outcomes are reported as a QA109 warning.
- **Probability dict with `qubits=`**: basis-state probabilities of those
  qubits in the averaged state, total-variation distance `<= atol`.
- **Probability dict over classical bits**: used when `clbits=[...]` is given
  (any circuit, static ones included), or for a dict target without `qubits=`
  on a dynamic circuit that has classical bits (then all classical bits).
  Compared: the joint distribution of those classical bits at the end of the
  circuit, final measurements included; total-variation distance `<= atol`.
  Keys have classical bit 0 rightmost (`clbits[0]` rightmost with `clbits=`);
  spaces and underscores are ignored, so Qiskit counts keys (`"1 01"`) work for
  circuits whose classical registers do not overlap. Mismatch: QA110 with the
  outcomes that differ most; QA102 when reversing or permuting the classical
  bits (up to 6) explains it. `qubits=` and `clbits=` cannot be combined.
- Transpiled dynamic circuits: the layout is undone as above (ancilla leakage
  is summed over all branches).
- Limits: 24 simulated qubits; the simulator's branch limits; reduced states on
  at most 10 qubits (a full-register comparison above 10 qubits needs fewer
  branches than basis states). Beyond them: "inconclusive" QA902. A loop still
  running at the iteration bound: "inconclusive" QA905. Unsupported constructs:
  "error" QA901. The simulator's own error bound must stay below `atol/1000`,
  otherwise "inconclusive" QA903.

### Dynamic-circuit simulation (`_dynamic.simulate`)

Exact branch enumeration, no sampling. State: a list of branches
`(classical bits, classical variables, unnormalised statevector)`; the squared
norm of the vector is the branch probability.

- `measure q -> c` splits every branch by the two projectors (Born weights) and
  writes the outcome to `c`. `reset q` is a measurement whose outcome is not
  recorded, followed by X when it was 1.
- `if_test`/`if_else`, `switch` (first matching case, else default, else
  nothing), `while_loop`, `for_loop` (loop parameter bound per iteration),
  `box`, `break_loop`, `continue_loop`, `store`: evaluated per branch on its
  classical state. Conditions are `(Clbit, value)`, `(ClassicalRegister, value)`
  or `expr` expressions over bits, registers and Bool/Uint/Float variables.
  Unsigned `+ - *`, shifts and bitwise not wrap to the type's width; `/` on
  unsigned integers is floor division. Division by zero, reading an input or
  uninitialised variable, Duration values and anything else without a defined
  value raise "unsupported" (QA901) instead of guessing.
- Composite instructions that are not plain unitaries (e.g. `initialize`, or a
  custom instruction containing measurements) run through their definition.
- After every splitting instruction, branches with the same classical state and
  the same quantum state (2-norm distance `<= 1e-13` after phase alignment) are
  merged, and branches of probability `<= 1e-24` are dropped. Both are
  accounted for: `Ensemble.slack` bounds the trace-norm distance between the
  computed and the exact ensemble.
- Limits: at most 4096 branches and 2**25 amplitudes in total. Beyond that,
  circuits of at most 10 qubits are re-simulated with one density matrix per
  classical state (at most 2**24 matrix entries in total); anything larger is
  QA902. A work budget of 2e9 amplitude updates bounds the run time.
- `while_loop`: the body is executed at most 1000 times. The probability of
  still being in the loop must then be at most the run's mass tolerance
  (`min(1e-12, atol**3)`, at least 1e-20, for assert_state); it is dropped and
  counted in the slack. Otherwise QA905.
- Global phases are not tracked (unobservable in a classical-quantum state).
- The classical outcome of a run is the value of its classical bits; variables
  are internal.

### trace(circuit, *, max_qubits=16, top_k=4, apply_layout=True, max_branches=8) -> CheckResult
Step through the circuit instruction by instruction (ignoring barriers). For each
step, a record in `details.steps`:
`{index, gate, qubits, params, top_states: [{basis, amplitude:[re,im], prob}],
 qubit_marginals: [{qubit, p1, purity, bloch:[x,y,z]}], entangled_pairs: [[i,j]...]}`
plus `details.notes` (bit-ordering explanation: Qiskit is little-endian, qubit 0 is
the rightmost bit). verdict is "pass" (trace is informational), unless input error.
Final measurements are ignored (QA103). Above max_qubits: "inconclusive" QA902.

- **Transpiled circuits** (`apply_layout=True`, the default): qubit numbers are
  those of the original circuit. Physical qubit `p` is reported as the virtual
  qubit the layout placed on it; ancillas that no gate touches are left out;
  when routing left the qubits permuted, a last step (`gate ==
  "layout_permutation"`, `index` null) shows the final state with the
  permutation undone. In between, a routing SWAP moves states between wires
  like any gate. `details.layout`, `metrics.num_qubits_physical`.
  `apply_layout=False` reports the physical qubits.
- **Dynamic circuits** are followed through every measurement outcome. One step
  is one top-level instruction (a control-flow block is a single step). Each
  step adds `num_branches`, `branches: [{probability, clbits, top_states}]`
  (the `max_branches` most probable, ties to the lower classical value) and,
  for instructions with classical bits, `clbits`. While there is one branch the
  usual fields describe its pure state; with several, `top_states` holds the
  averaged probabilities (no amplitudes), `qubit_marginals` the averaged
  reduced states and `entangled_pairs` is null.
- The trace stops early only at a construct the simulator does not support:
  QA301 (warning), verdict "pass", `details.truncated` true. A loop that does
  not terminate (QA905) or a branch limit (QA902) gives "inconclusive" with the
  steps traced so far.

### equiv(a, b, *, up_to_global_phase=True, method="auto", timeout=30.0, atol=1e-8, compare="auto", input_qubits=None, output_qubits=None, output_clbits=None) -> CheckResult
- Check whether two circuits implement the same unitary, or the same measured
  circuit. Dynamic circuits, and any call that passes `input_qubits`,
  `output_qubits` or `output_clbits`, are compared as quantum instruments (see
  "Dynamic circuits (equiv)" below). Unitary circuits are first brought to a
  common form: final measurements stripped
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

#### Dynamic circuits (equiv)

A circuit with measurements, resets and classical control implements a quantum
instrument: input state `rho` (classical bits start at 0) to `{c: E_c(rho)}`,
one unnormalised output state per final value `c` of the classical bits. Two
circuits are equivalent iff they implement the same instrument: same outcome
probabilities and same post-measurement states for every input, including
inputs entangled with other systems. All measurements are performed, final
ones included.

For `equiv` a circuit is dynamic as soon as it has a mid-circuit measurement,
any `reset` or `initialize` (also at the start: they are not unitary), classical
control, or a composite instruction whose definition measures or resets
(`_sim.hides_nonunitary`, checked before a method is chosen, so such circuits
never reach QCEC).

- `input_qubits` (default all): qubits whose input is arbitrary; the others
  start in |0>. `output_qubits` (default all): qubits whose output state is
  compared; the others are traced out (`[]`: classical outcomes only).
  `output_clbits` (default all): classical bits whose value is compared; the
  others are marginalised (`[]`: the quantum channel only). Example:
  teleportation of qubit 0 onto qubit 2 equals `swap(0, 2)` with
  `input_qubits=[0], output_qubits=[2], output_clbits=[]`.
- Method: every input qubit is entangled with a reference qubit, the circuit is
  simulated by branch enumeration, and the unnormalised states of (output
  qubits + references) per outcome `c` are the blocks `J_c` of the instrument's
  normalised Choi state. `D = 1/2 sum_c ||J_c(a) - J_c(b)||_1` is the Choi trace
  distance. With `k` input qubits the diamond distance `d` (largest trace
  distance between the two outputs over all inputs) satisfies
  `D <= d <= 2**k D`.
- Verdict: `2**k D <= atol` -> pass; `D > atol` -> fail (QA207);
  otherwise the difference is comparable to `atol` -> "inconclusive" (QA903).
  The simulator's error bound is added on the pass side and subtracted on the
  fail side. metrics: `choi_trace_distance`, `diamond_distance_lower_bound`,
  `diamond_distance_upper_bound`, `num_outcomes_a`, `num_outcomes_b`.
- QA207 data: the outcomes whose blocks differ most (with their probabilities
  for a maximally mixed input) and a counterexample input: the input among the
  tried ones (computational-basis inputs, all of them up to 4 input qubits, and
  the product states |+>^k and |+i>^k) whose two output ensembles are furthest
  apart. Diagnoses: QA208 when the circuits agree once the classical bits are
  ignored (not reported with `output_qubits=[]`, where nothing would be left to
  compare); QA205 when relabelling b's classical bits (up to 6) makes them
  equal.
- Layouts are undone, the narrower circuit is padded with idle qubits, and
  qubits idle in both circuits are left out. `method` must be "auto" or
  "operator" and `compare` "auto" (else QA904); `up_to_global_phase` has no
  effect.
- Limits: (compared qubits) + (input qubits) <= 16 simulated wires, plus the
  simulator's limits; beyond them "inconclusive" QA902. Loops: QA905.

### cost(circuit, *, backend=None, optimization_level=2, seed=0) -> CheckResult
Counts before and after transpilation: depth, size, two-qubit gate count, gate
counts by name, number of qubits. `backend` is a fake backend name like
"FakeSherbrooke" from `qiskit_ibm_runtime.fake_provider` if installed, else a
generic target from `qiskit.providers.fake_provider.GenericBackendV2` with a stated
basis and coupling map. Always verdict "pass" unless input error. Optional
`budget={"two_qubit_gates": int, "depth": int}`: fail with QA401 if exceeded.

## Determinism

Simulation is exact (statevector, operator, branch enumeration over measurement
outcomes) or formally checked (QCEC). No sampling: measurements are never drawn
at random, every outcome is followed; the probe inputs `equiv` simulates after QCEC are a fixed, seeded list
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
| QA109 | Dynamic circuit: the state is wrong for some measurement outcomes (listed, with a one-gate fix where there is one) |
| QA110 | Distribution of the classical bits differs from the target |
| QA201 | Circuits not equivalent (with counterexample) |
| QA202 | Equivalent after qubit permutation |
| QA203 | Equivalent up to one single-qubit gate at start or end |
| QA204 | Equivalent up to global phase (info) |
| QA205 | Measurement mapping (qubit -> classical bit) differs; for dynamic circuits: equal after relabelling classical bits |
| QA206 | Differs only by a diagonal phase before measurement (info on a measured pass, diagnosis on a unitary fail) |
| QA207 | Dynamic circuits implement different instruments (with outcomes and a counterexample input) |
| QA208 | Same quantum channel once the classical bits are ignored; only the classical outcomes differ |
| QA301 | Trace stopped early at an unsupported construct |
| QA401 | Cost budget exceeded |
| QA901 | Unsupported circuit feature (e.g. input variables, an operation without a unitary or a definition) |
| QA902 | Too large for exact checking |
| QA903 | Checker timed out or returned no information |
| QA904 | Invalid input (could not parse circuit or target, width mismatch, etc.) |
| QA905 | A while_loop was still running with non-negligible probability at the iteration bound |
