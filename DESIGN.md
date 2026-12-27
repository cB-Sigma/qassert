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
    _sim.py          circuit preparation, layouts, the dense kernel (used by the statevector engine)
    _dynamic.py      exact simulation of dynamic circuits (used by the branch engine)
    _dynstate.py     assert_state for dynamic circuits and classical distributions
    _dynequiv.py     equiv for dynamic circuits (quantum instruments)
    _mps.py          matrix-product-state simulation with a rigorous error bound (used by the mps engine)
    _cyclo.py        exact arithmetic in Z[1/2][zeta_N]: ring elements, exact sign, angle recognition
    _exactsim.py     exact simulation of Clifford+T+pi/2^k circuits (used by the exact engine)
    _exactcheck.py   assert_state / equiv decided in exact arithmetic (confidence "proven")
    cost.py          cost()
    _tcount.py       T-count, T-depth and rotation counts of a circuit as written (used by cost)
    _params.py       parameterised circuits: bindings, and equivalence for all parameter values
    function.py      assert_function(): a circuit against a classical function (oracles)
    _funcspec.py     assert_function's registers, truth tables and the expression evaluator
    _bitsim.py       bit-sliced simulation of monomial circuits (classical reversible + phase gates)
  engines/           pluggable simulation / verification engines (see "Engines")
    base.py          Engine, Capability, guarantee scale, operations
    verdict.py       decide(): the verdict rule
    select.py        Strategy, candidates, auto / forced / cross-check selection
    session.py       run(): select, apply the verdict rule, record details.engine, cross-check
    registry.py      register / get / available, entry-point discovery
    statevector.py   built-in: dense statevector and operator
    stabilizer.py    built-in: Clifford circuits of any width
    qcec.py          built-in: MQT QCEC equivalence checking
    branch.py        built-in: dynamic circuits (branch enumeration, density fallback)
    aer.py           bundled adapter (plugin): Qiskit Aer statevector / unitary, needs qassert[aer]
    mps.py           bundled adapter (plugin): matrix-product states, guarantee "bounded"
    exact.py         bundled engine (plugin): exact arithmetic, guarantee "proven"
    proof.py         bundled engines (plugins): tableau, phasepoly, interval, symbolic; proofs, guarantee "proven"
  _deadline.py       run_check(): any core check under a wall-clock limit
  io.py              load_circuit(), load_target(), load_target_for()
  convert.py         from_cirq(), from_pennylane(), to_qiskit(): exact conversion to QuantumCircuit
  _function_io.py    text forms of assert_function's arguments for the CLI (qubit ranges, truth-table JSON)
  cli.py             `qassert` command
  mcp_server.py      MCP server `qassert-mcp`
  pytest_plugin.py   pytest helpers / fixtures
  lint/              `qassert lint`: static analysis of Python source for Qiskit API drift (see "Lint")
    rules.py         the rules: metadata (versions, sources, precision) and detection
    _analysis.py     scopes, import resolution, value kinds of one module (ast only)
    _engine.py       targets, severities, findings, autofix, CheckResult; lint_source / lint_paths
    _notebook.py     .ipynb: code cells as one module, positions mapped back to cells
    sarif.py         SARIF 2.1.0 output
tests/
```

Core functions take `qiskit.QuantumCircuit` objects (and numpy arrays / dicts for
targets) and return `CheckResult`. They do no file or string parsing. `io.py`
converts from OpenQASM 2/3 strings, `.qasm` files and Python files that define a
circuit. It validates targets (format, length, finite, not all zero) and never
changes their values: whether a norm away from 1 is acceptable is decided by
`assert_state` alone. The CLI, the MCP server and the pytest helpers call `io`,
then run the core check through `run_check`.

### Cirq and PennyLane conversion (`convert.py`)

`to_qiskit(obj)` converts a `cirq.AbstractCircuit`, a PennyLane `QuantumScript`
or a `QNode` (called without arguments) and returns anything else unchanged.
It is called on the circuit arguments of `assert_state` (circuit and target),
`equiv`, `trace`, `cost` and `assert_function` before anything else, on every argument of
`run_check` (so the size estimate and the worker see Qiskit), and by
`io.load_circuit_source` / `io.load_target` and the `.py` loader. Neither
library is imported unless an object of it is passed (detection is by the
object's module). A failure is `verdict="error"`: QA901 for an operation that
cannot be converted exactly, QA904 for bad arguments or a missing library.
`from_cirq(circuit, qubit_order=None, big_endian=False)` and
`from_pennylane(obj, wires=None, big_endian=False, args=(), kwargs=None,
measurements=True)` are the explicit forms.

**Rule: exact or refused.** A converter that changes a circuit gives a wrong
verdict, the worst failure qassert can have. Every operation is mapped to Qiskit
gates whose product is its matrix exactly, global phase included (the phase is
added to the circuit's `global_phase`; under controls it becomes a phase gate
on the controls; inside a classically controlled block a `GlobalPhaseGate`).
Every converted operation on at most `VERIFY_MAX_QUBITS` (10) qubits is then
compared with the library's own matrix (`cirq.unitary`, `qml.matrix`) to
1e-10, phase included; a mismatch raises (a converter bug never becomes a
verdict). An operation with no direct mapping is converted through the
library's decomposition (each part mapped and checked, the whole checked),
else as a `UnitaryGate` of its matrix; above 10 qubits such an operation is
refused, since the result could not be checked. Direct mappings (controlled X
on 12 qubits, `MultiRZ`) are built exactly and need no matrix. PennyLane
operations are mapped by `op.name`, so a direct mapping that cannot be checked
(no matrix, or more than 10 wires) is used only for PennyLane's own classes: a
user-defined operation that carries a library name is refused there (below
that size the matrix check catches it). Cirq gates are mapped by class and
every direct mapping has at most 3 qubits, so each one is checked.

**Angles.** Cirq `EigenGate`s are `exp(i pi t s) G**t` (exponent `t`, global
shift `s`); `G**t` depends on `t` modulo the period (2; 4 for `ISWAP`), so `t`
is reduced exactly (`math.fmod`) to `r` in `(-p/2, p/2]` and the shift phase
`pi t s` uses the unreduced `t`. Angles are `math.pi * r`: for a dyadic
exponent `m/2^k` this is within one ulp of `pi m/2^k`, inside the exact
engine's 8-ulp rule, so converted Clifford+T+`pi/2^k` circuits are proven.
`r` in `{0, ±1/4, ±1/2, 1}` gives named gates. `cirq.rx/ry/rz` use their
radians (`_rads`) unchanged, not `pi * (rads/pi)`. PennyLane angles are radians
and are used as given.

**Qubit order.** Qiskit qubit `i` = `i`-th element of the order:
`cirq.QubitOrder.DEFAULT.order_for(circuit.all_qubits())` or `qubit_order`
(a `QubitOrder` or a sequence, which may add idle qubits); PennyLane `wires`,
else the QNode device's wires (when they cover the tape), else the tape's wires
(sorted if all `int`, else first use). `big_endian=True` maps element `i` to
qubit `n-1-i`, which makes the Qiskit statevector equal to Cirq's
`final_state_vector(qubit_order=order)` / PennyLane's `qml.state()` (both
big-endian). Targets stay in qassert's little-endian convention.
`metadata["qassert_conversion"]` = `{source, qubit_order (qiskit index ->
name), registers (qiskit name -> key), big_endian, ignored}`.

Cirq gate table (`t` exponent, `s` global shift, `r` reduced exponent,
`phase += pi t s` for every EigenGate):

| Cirq | Qiskit |
|---|---|
| `X/Y/Z/H**t`, `r = 1` | `x` / `y` / `z` / `h` |
| `Z**t`, `r = ±1/2, ±1/4`; other `r` | `s`/`sdg`/`t`/`tdg`; `p(pi r)` |
| `X**t`, `r = ±1/2`; other `r` | `sx`/`sxdg`; `rx(pi r)`, phase `+pi r/2` |
| `Y**t` (`r != 1`) | `ry(pi r)`, phase `+pi r/2` |
| `H**t` (`r != 1`) | `ry(-pi/4) p(pi r) ry(pi/4)` |
| `rx/ry/rz(rads)` | `rx/ry/rz(rads)` |
| `PhasedXPowGate(p, t, s)` | `Z**-p`, `X**t` (shift `s`), `Z**p` |
| `PhasedXZGate(x, z, a)` | `Z**-a`, `X**x`, `Z**a`, `Z**z` |
| `CZ**t`, `r = 1, ±1/2`; other | `cz`, `cs`/`csdg`; `cp(pi r)` |
| `CNOT**t`, `r = 1`; other | `cx`; controlled `X**r` (`crx(pi r)` + `p(pi r/2)` on the control) |
| `SWAP**t`, `r = 1`; other | `swap`; `cx(1,0) C(X**r)(0,1) cx(1,0)` |
| `ISWAP**t`, `r = 1`; other | `iswap`; `xx_plus_yy(-pi r)` |
| `FSimGate(theta, phi)` | `xx_plus_yy(2 theta)`, `cp(-phi)` |
| `CCZ**t` / `CCX**t` / `CSWAP` | `ccz` / `mcphase(pi r)`; `ccx` / controlled `X**r`; `cswap` |
| `ControlledGate` / `ControlledOperation` | sub-operation's gates each `.control(n, ctrl_state)`, phase -> `p` / `mcphase` on the controls |
| `MatrixGate`, unknown unitary gates | decomposition (checked) or `UnitaryGate` (qubits reversed: Cirq's first qubit is its most significant) |
| `GlobalPhaseGate(c)` | `global_phase += arg c` (`1j` -> `pi/2` exactly) |
| `I`, `IdentityGate`, `WaitGate` | nothing |
| `measure(key, invert_mask)` | register `key`; inverted bit: `x, measure, x` |
| `ResetChannel` | `reset` |
| `ClassicallyControlledOperation` | `if_test` (tabulated condition, see below) |
| `CircuitOperation` | flattened (`cirq.unroll_circuit_op(deep=True)`) |

PennyLane gate table:

| PennyLane | Qiskit |
|---|---|
| `PauliX/Y/Z, Hadamard, S, T, SX` | `x y z h s t sx` |
| `CNOT CZ CY CH SWAP ISWAP ECR CSWAP Toffoli CCZ` | `cx cz cy ch swap iswap ecr cswap ccx ccz` |
| `RX RY RZ PhaseShift/U1 U2 U3` | `rx ry rz p u2 u` |
| `Rot(phi, theta, omega)` | `rz(phi) ry(theta) rz(omega)` (`CRot`: the controlled forms) |
| `CRX CRY CRZ ControlledPhaseShift` | `crx cry crz cp` |
| `IsingXX/YY/ZZ`, `IsingXY(phi)`, `SISWAP` | `rxx/ryy/rzz`, `xx_plus_yy(-phi)`, `xx_plus_yy(-pi/2)` |
| `MultiRZ`, `PauliRot` | basis change, CX ladder, `rz` (exact, any width) |
| `QubitUnitary`, `DiagonalQubitUnitary` | `UnitaryGate` (wires reversed) |
| `ControlledQubitUnitary`, `MultiControlledX`, `qml.ctrl(op)` | base op's gates under controls, open controls as `ctrl_state` (work wires ignored) |
| `qml.adjoint(op)` | inverse of the base op's gates, phase negated |
| `qml.pow(op, n)`, integer `0 <= n <= 64` | `n` copies (other powers: decomposition or matrix) |
| `GlobalPhase(phi)` | `global_phase -= phi` (its matrix is `exp(-i phi)`) |
| `BasisState`, `StatePrep` on untouched wires | `x` gates; `StatePreparation` (checked) |
| `Identity`, `Snapshot`; `Barrier` | nothing; `barrier` |
| `qml.measure(w, reset)` | one-bit register `mK`; `reset` |
| `qml.cond(expr, op)` | `if_test` |
| other operations (`QFT`, excitations, templates) | decomposition (checked) or `UnitaryGate` |

**Conditions.** A classical condition (Cirq `KeyCondition`: key value non-zero;
`SympyCondition`: the sympy expression with each key's big-endian integer
value; PennyLane: the `MeasurementValue`'s branch table) is tabulated over
all values of the classical bits it uses (at most `MAX_CONDITION_BITS` = 10)
and written as a Qiskit condition: `(clbit, value)` for one bit, else an
OR of AND terms of bit literals (or its negation, whichever is shorter), so it
is exact for every outcome. Always-true conditions apply the operation
unconditionally, never-true ones drop it.

**Refused** (QA901): non-unitary operations other than measurement and reset
(noise channels, `PauliMeasurementGate`, `QubitDensityMatrix`), unresolved
parameters, confusion maps, a Cirq key measured twice (Cirq keeps every
record, Qiskit bits only the last), conditions on an earlier record or a key
not measured yet, classically controlled measurement / reset / state
preparation, qudits, sum-of-products and multi-valued controls, post-selection,
broadcasting, complex or non-scalar parameters, state preparation on a wire
already in use, unchecked operations above 10 qubits. Any unexpected exception
in a converter is turned into a QA901 refusal.

### run_check(name, *args, timeout=None, **kwargs) -> CheckResult
`_deadline.run_check` runs core check `name` (`"assert_state"`, `"equiv"`,
`"trace"`, `"cost"`, `"assert_function"`) with `args` / `kwargs` passed through unchanged, so every
option of a core function is available to every front end. With a `timeout`,
inputs above 14 qubits or 2,000 instructions run in a fresh worker process
(`python -m qassert._deadline`) that is killed at the limit; the result is then
verdict "inconclusive" with QA903. For `equiv`, QCEC's own time budget is set
slightly below the wall-clock limit. The plain core functions have no limit.
Inputs are pickled; a circuit that cannot be pickled is sent as OpenQASM 3,
unless that would change it (a layout, or qubits / classical bits outside
registers, which the exporter declares first and so renumbers): then the check
runs in-process and `details.timeout_enforced` is false. `engine=` is a keyword
like any other and reaches the worker; engines registered at run time
(`qassert.engines.register`) are pickled into the job, and if one cannot be
pickled the check runs in-process (same `details.timeout_enforced` note).

## Core function contracts

All return `CheckResult` (see `result.py`). None raise on a failed check; they
raise only for programming errors. Bad user input becomes `verdict="error"` with a
`QA9xx` finding.

**Instructions recognised by name.** Barriers and delays are dropped, and
measurements, resets and `initialize` are treated as such, by the name of the
operation (as Qiskit and its transpiler do). A user-defined operation that
merely carries one of these names (`QuantumCircuit(1, name="barrier")` holding
gates, appended as a gate) would be dropped or misread, so every check refuses
it: `_sim.prepare` (and `cost`) return QA904 when
`_sim.misnamed_instruction(circuit)` finds an operation called `barrier`,
`delay`, `measure`, `reset` or `initialize` that is not an instance of that
Qiskit class. The search covers the circuit, control-flow blocks, and the
definitions and base gates of operations that can hold user-defined content
(`Gate` / `Instruction` / `ControlledGate` objects, annotated operations,
classes outside Qiskit); definitions of Qiskit's own gate classes are the
library's.

### assert_state(circuit, target, *, atol=1e-6, up_to_global_phase=True, qubits=None, apply_layout=True, per_outcome=None, clbits=None, engine="auto") -> CheckResult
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

### trace(circuit, *, max_qubits=16, top_k=4, apply_layout=True, max_branches=8, engine="auto") -> CheckResult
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

### equiv(a, b, *, up_to_global_phase=True, method="auto", timeout=30.0, atol=1e-8, compare="auto", input_qubits=None, output_qubits=None, output_clbits=None, engine="auto") -> CheckResult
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

### assert_function(circuit, function, *, inputs, outputs=None, kind="xor", ancillas=None, borrowed=None, garbage=None, bit_order="little", atol=1e-8, up_to_global_phase=True, method="auto", max_basis_states=None, apply_layout=True, engine="auto", certificate=False) -> CheckResult

Does a circuit implement a classical function as an oracle? `run_check` name
`"assert_function"` (alias `"function"`). Code: `core/function.py`.

**Roles.** Every qubit has one: *input* registers hold `x`; *output* registers
receive the value; *ancillas* start in |0> and must end in |0>; *borrowed*
qubits may start in any basis state `b` and must be returned unchanged;
*garbage* qubits start in |0> and are not looked at afterwards. A qubit that
is not listed is an ancilla (`details.registers.implicit_ancillas`), and so
are the ancillas of a transpiler layout, which is undone as in `assert_state`.
A register is a list of qubits; `bit_order` "little" (default) puts the least
significant bit of its value on the first listed qubit, "big" on the last.

**Claim.** `S` is the span of the basis inputs listed below, `W` the circuit
restricted to `S`, `V` the wanted map on `S`:

| kind | basis inputs of `S` | `V` |
|---|---|---|
| `xor` | every `x`, every `y`, every `b` | `\|x>\|y>\|0>\|b> -> \|x>\|y XOR f(x)>\|0>\|b>` |
| `compute` | every `x`, `b` (outputs in \|0>) | `\|x>\|0>\|0>\|b> -> \|x>\|f(x)>\|0>\|b>` |
| `permutation` | every `x`, `b` | `\|x>\|0>\|b> -> \|f(x)>\|0>\|b>` (`f` injective, else QA904) |
| `phase` | every `x`, `b` | `\|x>\|0>\|b> -> (-1)^f(x) \|x>\|0>\|b>` |

The circuit implements the oracle iff
`d = min_theta ||W - e^{i theta} V||_op <= atol` (`up_to_global_phase=False`:
`theta = 0`). This is `equiv`'s distance restricted to the subspace where the
ancillas start in |0>: the largest distance between the two outputs over all
normalised *superpositions* of inputs. Consequences, all intended:

- `xor` must hold for every `y`, not only `y = 0` (phase kickback uses
  `y = |->`). `compute` is the weaker claim for a register known to start
  in |0>.
- Phases that depend on `x` fail although every basis state maps correctly:
  for phases spread over an arc `a`, `d = 2 sin(a / 4)`. A single global phase
  is allowed by default. For `phase` that includes -1, i.e. the oracle of
  `1 - f` passes (QA508 info says so); `up_to_global_phase=False` separates
  the two.
- `f(x) = None` is a don't-care input: `x` is left out of `S`.
- With `garbage` qubits listed, the claim is weaker and stated as such
  (`details.phases_compared: false`, and in the summary): for every basis
  input, the state of all qubits except the garbage must be the expected basis
  state (total weight elsewhere `<= atol**2`). Phases between inputs are not
  compared, because whatever they are they can be attributed to the unknown
  garbage states. This depends only on the roles, not on what the circuit does
  with the garbage qubits.

**The function.** `_funcspec.Spec` evaluates one input at a time: a callable
(one integer per input register), a truth table (dict, or list indexed by the
flat input with register 0 in the lowest bits) or an expression. Every value
is type- and range-checked; nothing is truncated (QA904). Text in a table is
exactly `width` binary digits or a canonical decimal / `0b` / `0x` number: the
two readings cannot both apply to one string except for a 1-bit register, where
they agree (a decimal of `width >= 2` digits without leading zero is
`>= 2**width`). Expressions are parsed with `ast` and evaluated by a tree walk
over a closed set of integer operations (`_funcspec.Expression`); no `eval`,
no attribute access, bounded shifts and powers, so the MCP server can take
them from an agent.

**Deciding it.** For every basis input `s` the output is summarised by the
most probable basis state `j` of the qubits that are not garbage, its
amplitude `z_s` and the squared norm `r_s` of the rest (with garbage: `z_s = 1`,
`r_s` the weight outside `j`'s block). Input `s` is *wrong* when `j` is not the
expected state `t`; then at most half the weight is on `t`, so its column of
`W - cV` has norm `>= sqrt(1/2)` for every `c`. Otherwise the column for phase
`c` has norm exactly `sqrt(r_s + |z_s - c|**2)`. So

- `lower = max(sqrt(1/2) if some input is wrong, max_s sqrt(r_s + (1 - |z_s|)**2), |z_s - z_t| / 2)`
  for a pair `s, t` found greedily (largest column of an operator from below,
  and `max(|z_s - c|, |z_t - c|) >= |z_s - z_t| / 2`);
- `upper = sqrt(sum_s r_s + |z_s - c|**2)` with `c` the phase of `sum_s z_s`
  and 4 for a wrong input (Frobenius norm from above; any `c` gives a bound).

`lower <= d <= upper`. Verdict: `upper <= atol` pass; `lower > atol` fail;
otherwise inconclusive (QA903). `atol <= 0.5` is required so that one wrong
input always fails. The band between the bounds is at most a factor
`2 sqrt(inputs)` wide; it is only met when the error is comparable to `atol`
(for an exactly right circuit `upper` is rounding noise, about
`1e-15 sqrt(inputs)`). Considered and not done: the exact value of `d` (a
numerical-range computation on the `inputs x inputs` matrix `V^dagger W`), which
would need every pair of columns. `metrics`: `num_basis_inputs`,
`num_basis_inputs_checked`, `num_failing_inputs`,
`operator_distance_lower_bound`, `operator_distance_upper_bound`,
`global_phase`.

**Methods** (`details.method`).

- `bitstring` (`core/_bitsim.py`; no engine). A gate is *monomial* when its
  matrix has one non-zero entry of modulus 1 (within 1e-14) per column and
  exact zeros elsewhere: a permutation of basis states times phases. A circuit
  of such gates maps a basis input to one bitstring and one phase, so all
  inputs are simulated at once: wire `q` is a packed bit-vector with one bit
  per input, a Toffoli is `t ^= c1 & c2` on whole vectors, phases are one
  float per input. Cost: (gates) x (inputs / 8) bytes of bitwise work, whatever
  the width. Gates are read by the rule of the dense kernel
  (`_sim.apply_operation`), so both methods see the same circuit: up to 3
  qubits the matrix `Operator(op)`; `MCXGate` / `C3XGate` / `C4XGate` /
  `MCPhaseGate` objects (by class, never by name, open controls included) as
  an X or phase under controls; 4-12 qubits with a matrix of their own, that
  matrix (monomial, at most 6 qubits); otherwise the definition, recursively.
  One operation that does not fit sends the whole circuit to an engine. The
  bits are exact integer work; phases are float sums. The result is reported
  with confidence `exact` (not `proven`: that name is kept for results of the
  `exact` engine, which a certificate can carry), `details.engine.name` null
  and `backed_by` naming the bitstring simulation.
- engine. The circuit is restricted to the qubits some gate touches plus the
  role qubits and simulated from every basis input: strategies `exact_state`
  (only engines that opt in under `auto`, up to 12 qubits) then `statevector`.
  The built-in dense kernel takes the inputs as a batch of columns; any other
  engine gets the circuit preceded by X gates. A `bounded` engine reports
  `sqrt(sum_s eps_s**2)` as its error bound next to `upper` (pass) or `lower`
  (fail), which the verdict rule then applies. Work budget:
  `inputs x (gates + 1) x 2**qubits <= 2**32` amplitude updates.
- `method="auto"` uses bitstrings when the circuit is monomial and no engine
  was asked for; `engine="<name>"` and `engine="cross-check"` always use
  engines (a cross-check therefore needs a circuit within their reach);
  `method="bitstring"` / `"simulate"` force one (QA904 when it cannot apply).

**Exact arithmetic.** With an `exact_state` engine every output state is an
`ExactArray` (validated and compared with the dense kernel as for
`assert_state`). The float decision above runs on their float values; then
`_decide_exact` decides again without floats, by sufficient conditions:
pass iff every output is exactly `v` times its expected basis state with one
ring element `v` for all inputs (`v = 1` with the global phase; with garbage:
all weight exactly inside the expected block), which is `d = 0`; fail iff one
exact number proves `d > atol`: `1 - w_s > atol**2` for the weight `w_s` of
one input on its expected state, `|v_s - v_t|**2 > 4 atol**2` for two inputs,
or `|v_s - 1|**2 > atol**2` with the global phase. The candidates are the
inputs the float analysis found worst. `_exactcheck.combine` merges the two as
for the other checks (`proven`, or `exact` with
`details.exact.decision = "floating_point"` when neither condition holds, or
QA907 on a disagreement away from `atol`). `details.exact.float_circuit` is
not computed for this check.

**Too many inputs.** Every input is checked when there are at most
`max_basis_states` (default 2**24; 2**22 when the bitstring path has to keep a
phase per input), the function can be tabulated (2**24 evaluations) and, on
the engine path, the work budget allows. Otherwise `details.exhaustive` is
false and a fixed list of inputs is simulated (4096 on bitstrings, up to 256
with an engine): all zeros, all ones, every register at its boundary values
alone and in pairs, single bits, then `random.Random(0x5EED)`. A wrong input
or a phase difference among them is a fail (it is a rigorous lower bound on
`d`). Otherwise the verdict is inconclusive with confidence `heuristic` and
QA509; `upper` is infinite, so a sample can never pass. This is the one place
in qassert where "not every case was looked at" can occur, and it cannot
produce a pass.

**Findings.** QA501 (wrong output; also "the most probable output is right
but not certain", and a phase oracle whose signs are on the wrong inputs),
QA502 (input or borrowed qubits changed; a phase oracle that is not diagonal),
QA503 (ancillas not |0>), QA504 (input-dependent phase), QA508 (only the
global phase; error with `up_to_global_phase=False`, info on a pass). Each
carries up to 4 counterexamples `{input, input_bits, output_register_before,
borrowed_before, f, expected, wrong, observed: [{probability, inputs,
outputs, ancillas, ancilla_qubits_not_zero, borrowed}]}`. Diagnoses, tried
when every input was checked, there are at most 2**16 values of `x`, 2**20
inputs and no don't-cares; each is a function `g` for which the *same
observation* passes the full criterion above, so it is verified:

- QA505 (`xor`): every wrong input has `y != 0`;
- QA506: `g` = `f` with the bits of one register (each alone, all inputs, all
  outputs, everything) reversed, or with two input registers of equal width
  exchanged; `data.bit_order` / `data.swap_registers` is the fix;
- QA507: `g = f XOR mask` (inverted output bits), `g = f + c` per result
  register (mod its size), or `g(x) = f(x +- 1)` for a single input register.

**Certificates.** qucert 1.0 has two claims: a state, and the equivalence of
two circuits. The oracle claim is about a subspace (ancillas in |0>), which
neither expresses, except when the subspace is the whole space: kinds `xor`
and `phase`, every gate-touched qubit an input, output or borrowed qubit, no
don't-cares, no layout. Then the claim *is* `equiv(circuit, reference)` with
the same `atol` and phase convention, `reference` being the truth table written
out (`function.reference_circuit`: one X on output bit `j` controlled on the
inputs holding `x` for every `x` and set bit `j` of `f(x)`; for `phase` one
multi-controlled Z per marked `x`). For a `proven` result with
`certificate=`, `assert_function` runs that `equiv` with the `exact` engine
and attaches its certificate if it states the same verdict;
`details.certificate` adds `claim` (in words) and `truth_table`. The
certificate proves the equivalence; that circuit `b` is the truth table is
for the reader to check (it is a list of multi-controlled X / Z gates).
Everything else (`permutation`, `compute`, ancillas, garbage, don't-cares) has
`emitted: false` with the reason; the format is not extended.

Limits: unitary circuits only (QA901 for mid-circuit measurement, reset,
classical control; a leading reset is not accepted either, since the oracle
must work for every `y`); 24 active qubits on the engine path (QA902); no
width limit on the bitstring path. With a `timeout`, the CLI, the MCP tool and
the pytest helper run circuits above 8 qubits in the worker process (every
basis input is simulated, so "small circuit" does not mean "fast").

### cost(circuit, *, backend=None, optimization_level=2, seed=0) -> CheckResult
Counts before and after transpilation: depth, size, two-qubit gate count, gate
counts by name, number of qubits. `backend` is a fake backend name like
"FakeSherbrooke" from `qiskit_ibm_runtime.fake_provider` if installed, else a
generic target from `qiskit.providers.fake_provider.GenericBackendV2` with a stated
basis and coupling map. Always verdict "pass" unless input error. Optional
`budget={"two_qubit_gates": int, "depth": int}`: fail with QA401 if exceeded.

#### T-count and T-depth (`_tcount.analyse`)

`cost` adds `details.t = {semantics, before, after}` (the circuit as given and
the transpiled one, analysed the same way) and the metrics `t_count`,
`t_depth`, `rotation_count`, `parameterized_rotation_count`, `t_count_after`,
`t_depth_after`, `rotation_count_after`. Existing fields are unchanged.

Definitions (exact; nothing is optimised or resynthesised):

- **Expansion.** Each instruction is expanded until only leaves are left. A
  gate is identified by its class (`_sim.is_standard_gate`), as in the exact
  engine. Leaves: the Clifford gates `id x y z h s sdg sx sxdg cx cy cz swap
  iswap ecr dcx`; `t`, `tdg`; the one-angle rotations `p u1 rz rx ry rzz rxx
  ryy rzx` (each is `rz(angle)` up to Clifford gates); `u`/`u3(theta, phi,
  lam) = rz(phi) ry(theta) rz(lam)` and `u2(phi, lam) = u(pi/2, phi, lam)`
  as three rotations, or as the single rotation by `phi + lam` (`phi - lam`)
  when `theta` is an even (odd) multiple of pi; `Measure`/`Reset` (no cost);
  `Barrier`, `Delay`, `global_phase` (ignored). These too are recognised by
  class: a user-defined gate called `measure` or `barrier` is expanded like
  any other gate (and `cost` refuses such a circuit, see "Instructions
  recognised by name"). Every other operation is
  replaced by its `definition`, recursively (up to 64 levels). No definition,
  or a control-flow operation: *unknown*. Expansions are cached only for the
  gates of Qiskit's `StandardGate` enumeration, which class, parameters, width
  and `ctrl_state` determine (they do not for e.g. `MCXVChain`, whose
  `dirty_ancillas` option changes the definition).
- **Angle classes** (`_cyclo.recognise_angle(angle, 2)`, i.e. the float is
  within 8 ulp of `pi*m/4`): `m` even: Clifford; `m` odd: one T; not on the
  grid: *rotation*; an unbound expression: *parameterised rotation*.
- `t_count` = number of T components; `rotation_count`,
  `parameterized_rotation_count` likewise; `clifford_gates` /
  `non_clifford_gates` count leaves; `clifford_plus_t` iff no rotation, no
  parameterised rotation and no unknown gate. `by_gate` gives the counts per
  top-level gate name.
- **`t_depth`**: every qubit has a level (0 at the start); a leaf with `w` T
  components on qubits `Q` sets the level of all of `Q` to `max(levels of Q)
  + w`; the T-depth is the largest level. This is the largest number of T
  gates on a path of the circuit DAG, i.e. the number of T layers when the
  gates keep their order. Clifford leaves, measurements and non-T rotations
  have `w = 0`. `non_clifford_depth`: the same with `w` = T components +
  rotations.
- **Unknown gates** are skipped; `t_count`, `t_depth` and
  `non_clifford_depth` are then `null` and `t_count_lower_bound`,
  `t_depth_lower_bound` hold the values without them. They are lower bounds
  for any replacement of the unknown gates: adding gates to a circuit cannot
  remove T gates or shorten a DAG path.
- **Estimate.** `synthesis_epsilon=eps` adds `synthesis_estimate` to both
  records: `ceil(3 log2(1/eps))` T gates per rotation (leading term of
  Ross-Selinger), `"exact": false`. It is never a metric and never decides a
  budget.
- **Budgets** `t_count`, `t_depth` are judged on the circuit as given (the
  transpiler rewrites rotations numerically, which moves angles off the
  grid): lower bound `>` budget: "fail", QA401 (sound: every count that
  includes the rotations and unknown gates is at least the lower bound);
  otherwise `clifford_plus_t`: "pass"; otherwise "inconclusive", QA402,
  confidence "none".

### Parameterised circuits (`_params`)

`prepare` still rejects unbound parameters (QA904). Two ways around it:

#### Bindings

`assert_state`, `equiv`, `trace`, `cost` take `bindings=`: a dict
`{Parameter or name: value}` or a list of dicts. Values: real finite numbers,
or strings `[+-][c*]pi[/d]` / decimal numbers. Parameters are matched by
name; all of every circuit's parameters must be bound and no other name may
appear (QA904). A target circuit of `assert_state` is bound too. One dict:
the result of the ordinary check on the bound circuit(s), plus
`details.bindings` and `details.bindings_repr` (the floats as text that
reads back exactly; JSON numbers are rounded to 10 decimals). A list: all
dicts are validated first, then one check per dict;

- verdict: "error" if any is "error"; else "fail" if any is "fail"; else
  "pass" if all are "pass"; else "inconclusive";
- confidence: pass: the weakest of the members; fail: the strongest of the
  failing members; otherwise "none";
- `details.results[i] = {index, bindings, bindings_repr, verdict,
  confidence, summary, metrics, findings, details}`; the findings of the
  first five members that decide the verdict are copied to the top level
  with `location.binding_index`; `details.aggregate = {rule, counts,
  verdicts}`; `details.engine.name` is null (each member has its own).

`certificate=` cannot be combined with `bindings` or unbound parameters
(QA904). `run_check` runs a call with more than 16 bindings, or an `equiv`
for all parameter values, in a worker process whatever the circuit size.

#### Equivalence for all parameter values (`_params.symbolic_equiv`)

`equiv(a, b)` with unbound parameters and no `bindings`. The question: does
`equiv(a(theta), b(theta))` pass for every real `theta`? Steps:

1. `SAMPLES = 3` fixed pseudo-random bindings in (-pi, pi): the ordinary
   check at each. A "fail" is the answer (QA209). An "error" is returned,
   except QA906 from a forced engine that cannot simulate generic angles
   (`engine="exact"`): the samples are then skipped.
2. The proof (below). It also runs the ordinary check at the first grid
   point (all parameters 0): a "fail" there is the answer (this is how
   differing measurement mappings, QA205, fail), and its `details.compare`
   selects the criterion.
3. No proof and no failing binding: "inconclusive", QA210, confidence
   "heuristic" when sampled bindings passed (else "none").

A fail is therefore always the ordinary check's fail at a concrete binding,
with that check's confidence and diagnosis. A pass is always the proof.

**Setting.** After expanding the definitions of parameterised gates, every
parameter-dependent operation must be one of the gates the exact engine has
a matrix for: `rz rx ry rzz` (angle role *half*), `p u1 global_phase`
(*full*), `r(theta: half, phi)`, `u/u3(theta: half, phi: full, lam: full)`,
`u2(phi, lam: full)`, the standard controlled gates built on them
(`cp cu1 cu3 crx cry crz mcphase mcu1`), `cu(theta, phi, lam, gamma: full)`,
or the circuit's (a definition's) global phase. Every angle must be affine,
`alpha = c0 + sum_j c_j theta_j`. The form is read exactly from the
expression's operation list (`ParameterExpression._qpy_replay`: add, sub, mul,
div by constants): integers and `a/3` are exact rationals. A float is, in
this order: a binary fraction with denominator up to 2^20 (itself);
`pi*m/2^k` when `recognise_angle` reads it so; `p/q` with `q <= 64` when it
is exactly the double nearest to `p/q` (Qiskit folds `(4*a)/3` into
`1.3333333333333333*a`); `pi*p/q` with `q <= 64` when within 8 ulp of it;
else the binary fraction it is. Every reading of a float as a number it is
not exactly is listed in `details.symbolic.floats_read_as`. The parsed form
is compared with Qiskit's evaluation at three points as a guard. For each parameter all coefficients must be
rational, or all rational multiples of pi (then `pi*theta_j` takes the place
of `theta_j`). The constant `c0` must be `pi * dyadic`.

**Theorem.** Let `q_j` be a common denominator of the coefficients of
`theta_j`, `theta_j = 2 q_j phi_j`, `z_j = e^{i phi_j}`, so that
`alpha/2 = c0/2 + sum_j n_j phi_j` with `n_j = c_j q_j` integers. The entries
of a gate are Laurent polynomials in `z_j` with exponents in

    half:  {-n_j, +n_j}        (e^{-+i alpha/2}, cos(alpha/2), sin(alpha/2))
    full:  {0, 2 n_j}          (1, e^{i alpha})
    r phi: {-2 n_j, 0, 2 n_j}

(sums of these over the angles of one gate; a controlled gate adds 0). So
the entries of `U_a` have exponents in the Minkowski sum `S_j(a)` of the
gates' sets, likewise `S_j(b)`. Then:

- `U_a = U_b` for all `theta` iff `U_a - U_b = 0` identically; exponents in
  `E_j = S_j(a) | S_j(b)` (criterion "strict", `up_to_global_phase=False`);
- for every `theta` there is a phase `c` with `U_b = c U_a` iff every 2x2
  minor `U_a[i,j] U_b[k,l] - U_a[k,l] U_b[i,j]` is 0 identically (unitaries
  are non-zero, and proportional unitaries differ by a phase); exponents in
  `E_j = S_j(a) + S_j(b)` (criterion "phase"). The phase `c(theta)` may
  depend on the parameters: `p(a)` and `rz(a)` are equivalent up to phase;
- `U_b = D U_a` with `D(theta)` diagonal iff the minors within each row
  vanish; same `E_j` (criterion "measured", used when the ordinary check
  compares measured circuits).

A Laurent polynomial `f` with exponents of `z_j` in `E_j`, where `E_j` lies
in `min E_j + g_j {0, ..., K_j - 1}` (`g_j` = gcd of the differences,
`K_j = (max - min)/g_j + 1`), equals `z_j^min P(z_j^{g_j})` with
`deg P < K_j`, and vanishes identically iff it vanishes at `K_j` points
with distinct `z_j^{g_j}`; with several parameters, iff it vanishes on the
product grid (induction over the parameters, fixing the others at grid
values). Grid: `phi_j = 2 pi t/(g_j N_j)`, `t = 0..K_j-1`, `N_j` the power
of two `>= K_j`. Since `g_j` divides `2 n_j` for every gate, every angle at a
grid point is `c0` plus a dyadic multiple of pi.

**Evaluation.** At each grid point both circuits are rebuilt with every
parameterised angle set to the float of its exact value `pi*m/2^k` (checked
to be read back as `(m, k)`), brought to the frame `equiv` uses (layouts
undone, padding, idle qubits dropped), and their unitaries are computed by
the `exact` engine with `max_k` raised as needed (at most 24). "Equal",
"proportional" and "rows proportional" are then decided on integer arrays.
In the phase and measured criteria global phases are not simulated and do
not enter the degrees. A tripwire compares every exact unitary with the
dense unitary of the circuit bound by Qiskit at the same values (1e-8); a
disagreement is "inconclusive", never a verdict. A grid point where the
circuits are not exactly equal/proportional is given to the ordinary check:
"fail" there is the answer; a difference within `atol` at every such point
(at most 16 are tried) is "inconclusive".

**Scope.** The proof is about the ideal circuits: angles as exact affine
expressions, other float angles as the exact engine reads them. The float
circuits differ from them by rounding of the angles (about 1e-16 per gate),
which is not bounded here. Edge cases: `rz(a) rz(b)` vs `rz(a + b)` up to
phase: `E = {-2, 0, 2}` per parameter, 3 x 3 points; strict: `{-1, 1}`, 2 x 2.
`crz(a)`: `{-1, 0, 1}`, step 1. `rz(a/3)` three times vs `rz(a)`: `q = 3`,
`{-3, -1, 1, 3}`, 4 points. `rz(a)` vs `rz(a) rz(k a)` agree on every grid
of multiples of `2 pi/k`; the grid has `k + 3` points (tested without the
sampled bindings).

**Not proved** ("inconclusive" with the reason unless a binding fails):
non-affine angles; mixed rational / pi-rational coefficients of one
parameter; constants that are not `pi * dyadic`; other float angles the
exact engine does not read; parameterised control flow; dynamic circuits
and instrument comparisons; more than `MAX_GRID_POINTS = 4096` points or
`MAX_WORK` estimated work; more than 7 qubits; the `exact` engine disabled.
`details.symbolic`: `parameters`, `samples`, `criterion`, `grid` (per
parameter: denominators, exponent range and step, points, values),
`grid_points`, `max_k`, `floats_read_as`, `scope`, `estimated_work`,
`identical_including_global_phase_on_grid`, `decided_by`
("proof" / "counterexample" / null), `not_proven_because`.

## Engines

Every numerical or formal computation behind `assert_state`, `equiv` and
`trace` is done by an *engine*. A check owns the comparison, the tolerance and
the diagnoses; it asks an engine for one *operation* and decides from what
comes back. An engine never produces a verdict. `cost` involves no engine.

### Interface (`qassert.engines.base`)

```python
class Engine(ABC):
    name: str                 # [a-z0-9][a-z0-9_-]*, not "auto" / "cross-check"
    version: str              # version of the code that does the work
    implementation: str       # engines with the same value share code (never cross-checked against each other)
    capabilities: Mapping[str, Capability]          # {operation: Capability}

    def estimate(self, circuit, operation, *, num_qubits=None) -> float | None
    def explain(self, circuit, operation, *, num_qubits=None) -> str | None   # optional: why estimate is None
    def supports(self, operation) -> bool
    def guarantee(self, operation) -> str | None
    def describe(self) -> dict

    # one method per operation; implement those listed in `capabilities`
    def statevector(self, prepared, initial=None) -> ndarray
    def trajectory(self, prepared) -> Iterator[tuple[Op, ndarray]]
    def reduced_density(self, prepared, qubits) -> ndarray
    def probabilities(self, prepared, qubits=None) -> ndarray
    def unitary(self, prepared) -> ndarray
    def stabilizer_state(self, prepared) -> StabilizerState
    def equivalence(self, a, b, *, atol, timeout, tolerance_factor=1.0) -> EquivalenceOutcome
    def simulate_dynamic(self, circuit, **options) -> Ensemble
    def query_state(self, prepared) -> QueryState
    def exact_state(self, prepared, initial=None) -> ExactArray
    def exact_unitary(self, prepared) -> ExactArray
    def prove_state(self, claim, *, atol) -> ProofOutcome
    def prove_equivalence(self, claim, *, atol) -> ProofOutcome

@dataclass(frozen=True)
class Capability:
    operation: str            # one of OPERATIONS
    guarantee: str            # strongest guarantee the engine can give for it
    gate_set: str = "any"     # "any" | "clifford" | "clifford+t" | other documented name
    max_qubits: int | None = None
    notes: str = ""
    auto_min_qubits: int | None = None   # `auto` ignores the engine below this width
    auto_max_cost: float | None = None   # `auto` and `cross-check` do not use it above this estimate
```

- **Operations** (`OPERATIONS`): `statevector` (final state of a unitary
  circuit), `trajectory` (state after every operation; used by `trace`),
  `reduced_density`, `probabilities` (marginals), `unitary` (operator),
  `stabilizer_state`, `equivalence` (decision for two unitary circuits),
  `dynamic` (classical-quantum output state, i.e. the instrument, of a dynamic
  circuit), `query_state` (final state of a unitary circuit as an object that
  answers `norm_squared`, `overlap`, `difference_norm` (no cancellation),
  `probabilities` of chosen outcomes and `project_zero`, for widths no dense
  simulation reaches; `qassert.engines.QueryState`), `exact_state` and
  `exact_unitary` (the final state / the unitary in exact arithmetic, as a
  `qassert.engines.ExactArray`; see "Exact arithmetic"), `state_proof` and
  `equivalence_proof` (a decision of the check's criterion with a proof, as a
  `qassert.engines.ProofOutcome`; see "Proof engines").
- **`explain`** (optional) returns the reason `estimate` is None for an input
  in one sentence; it becomes the rejection reason in
  `details.engine.selection.rejected` and the QA906 message of a forced
  engine. Without it the reason is derived from the capability (width limit,
  gate set).
- **`auto_min_qubits`** on a capability: `engine="auto"` does not consider the
  engine for that operation below that width (it is neither a candidate nor
  listed as rejected); forced engines and cross-check ignore it. It lets an
  engine that is only worth using where another one stops be installed without
  changing any result below that width.
- **`auto_max_cost`** on a capability: `engine="auto"` and
  `engine="cross-check"` do not use the engine for that operation when its
  estimate is above that cost (it is listed as rejected, with the reason); a
  forced engine ignores it. It bounds what `auto` spends on an engine whose run
  time has no other bound (the proof engines: about a second).
- **Inputs.** Static operations receive a `core._sim.Prepared`: the circuit
  with final measurements stripped, layout undone and idle qubits removed, as a
  flat list `ops` of `Op(index, operation, qubits)` on `num_qubits` wires plus
  `global_phase` (`_sim.build_circuit(prepared)` gives a `QuantumCircuit`).
  `equivalence` receives two `QuantumCircuit`s built that way; `dynamic`
  receives the original `QuantumCircuit` and the options of
  `core._dynamic.simulate` (`qubit_map`, `num_wires`, `initial`, `skip`,
  `mass_tol`, `observer`, ...); the proof operations receive the claim
  (`StateClaim`, `EquivalenceClaim`: the `QuantumCircuit`s as given and what
  is asserted), which is also what `estimate` gets for them.
- **`estimate(circuit, operation, *, num_qubits=None)`** returns a cost in
  "complex amplitude updates" (a gate on an n-qubit statevector is `2**n`), or
  None when the engine cannot run that operation on that circuit (wrong gate
  set, too wide, not offered). None is definite. A number is a promise to try:
  an operation may still raise `EngineUnsupported` for what only shows while
  running, and the check then falls back as it did before engines existed
  (e.g. a composite instruction hiding a reset sends `assert_state` to the
  dynamic path). `estimate` must be cheap, deterministic and must not raise.
- **Approximate results.** An engine whose guarantee is `bounded` returns
  `Bounded(value, error_bound)`: a rigorous bound on the distance to the exact
  result in the operation's natural norm (2-norm of a statevector, trace norm
  of a density matrix, total variation of probabilities, operator norm of a
  unitary). A bare value from an exact engine means bound 0; from a `bounded`
  engine it means "no bound", which the verdict rule answers with inconclusive.
  A single result can be weaker than the declared guarantee, never stronger: a
  `Bounded` with a non-zero bound from an engine that declares `exact` (or
  stronger) is treated as `bounded` (`details.engine.guarantee` says so).
- **Equivalence answers.** `EquivalenceOutcome(criterion, message)`, criterion
  in QCEC's vocabulary: `equivalent`, `equivalent_up_to_global_phase`,
  `not_equivalent` (decisive: they carry the engine's declared guarantee), and
  `equivalent_up_to_phase`, `probably_equivalent`, `probably_not_equivalent`,
  `no_information`, `timeout`, `error` (always `heuristic`).

Built-in engines:

| name | implementation | operations | gate set | limit | guarantee |
|---|---|---|---|---|---|
| `statevector` | `qassert-dense` | statevector, trajectory, reduced_density, probabilities | any | 24 qubits | exact |
| | | unitary | any | 12 qubits | exact |
| `stabilizer` | `qiskit-stabilizer` | stabilizer_state | clifford | none | exact |
| `qcec` | `mqt-qcec` | equivalence | any | none | formal (decisive answers), heuristic (the rest) |
| `branch` | `qassert-dense` | dynamic | any | 24 simulated qubits | exact (reports `Ensemble.slack`) |

`statevector` and `branch` share the dense kernel (`core._sim`), so they are
not independent of each other.

Gate names. Qiskit's `Clifford` / `StabilizerState` and the MQT circuit
importer identify gates by *name*: a user-defined gate that is called `s`,
`cx`, ... (or contains one in its definition) would be replaced by the
standard gate of that name. `_sim.is_standard_gate` is true only for an
operation whose class is the Qiskit class that owns its name, and
`_sim.impersonated_gate(prepared)` finds an operation that carries a known
gate name without being that gate. `stabilizer` and `qcec` decline such a
circuit in `estimate` (it then goes to an engine that uses the gate's own
matrix, or the check is inconclusive), and the Clifford-rounding bound of the
stabilizer path trusts and caches by name only for standard gates. The dense
kernel, `aer` and `mps` never go by the name.

`qcec` and thread timing. QCEC runs its checkers in parallel and returns
`no_information` when the two incomplete ones (ZX: cannot prove a difference;
random simulation: cannot prove equivalence) finish before the complete
decision-diagram checker and the ZX checker did not reduce the circuit to the
identity. That depends on the load of the machine, so the engine asks once
more in the remaining time with `run_zx_checker=False` and reports the second
answer unless it is a timeout or an error.

Bundled adapters, loaded as plugins through qassert's own entry points (not
built-ins: they lose exact ties to built-ins and can be switched off with
`QASSERT_DISABLE_ENGINES`):

| name | implementation | operations | gate set | limit | guarantee | auto |
|---|---|---|---|---|---|---|
| `aer` | `qiskit-aer` | statevector | any | 28 qubits, capped by physical memory (8 dense copies), or `QASSERT_AER_MAX_QUBITS` | exact | from 25 qubits |
| | | trajectory | any | 24 qubits | exact | never (trace stops at 24) |
| | | unitary | any | 12 qubits | exact | never (auto's operator limit is 10) |
| `mps` | `qassert-mps` | query_state | any | none (bond dimension `QASSERT_MPS_MAX_BOND`, 256) | bounded | from 25 qubits |
| | | statevector | any | 24 qubits | bounded | never |
| `exact` | `qassert-exact` | exact_state | clifford+t+pi/2^k | 14 qubits, less for large rings | proven | never (opt-in: `QASSERT_EXACT_AUTO=1`, then up to 12 qubits) |
| | | exact_unitary | clifford+t+pi/2^k | 7 qubits, less for large rings | proven | never (opt-in, then up to 6 qubits) |
| `tableau` | `qassert-certprove` | state_proof, equivalence_proof | clifford-form | 16384 qubits | proven | while the estimate is at most `2^28` |
| `phasepoly` | `qassert-certprove` | equivalence_proof | cnot+diagonal | 16384 qubits | proven | likewise |
| `interval` | `qassert-certprove` | state_proof | any | 16 qubits | proven | likewise |
| | | equivalence_proof | any | 8 qubits | proven | likewise |
| `symbolic` | `qassert-exact` | equivalence_proof | any | 7 qubits | proven | likewise |

`aer` needs `qiskit-aer` (`qassert[aer]`); without it the registry lists it as
a plugin that failed to load. `mps` is numpy only (`core._mps`); its error
bound is `sum_t sqrt(delta_t)` over every SVD split, `delta_t` the discarded
weight, which bounds the 2-norm error of the final state (derivation in
`core/_mps.py`: each split is an orthogonal projection in canonical form with
error exactly `sqrt(delta_t)`, and the triangle inequality accumulates them
through unitary gates). A run whose bound exceeds 1 stops and is inconclusive.
`exact` is pure Python and numpy; it is described under "Exact arithmetic".
`tableau`, `phasepoly`, `interval` and `symbolic` are pure Python; they are
described under "Proof engines".

### Guarantee scale and confidence

Ordered, strongest first:

| guarantee | meaning | `confidence` of a pass / fail it backs |
|---|---|---|
| `proven` | exact arithmetic, no floating point (the `exact` engine), or a proof of the verdict in exact arithmetic (the proof engines) | `proven` |
| `formal` | a decision procedure (QCEC equivalent / not equivalent) | `formal` |
| `exact` | an exact algorithm in floating point, within the stated tolerance | `exact` |
| `bounded` | an approximation with a rigorous, reported error bound | `bounded` |
| `heuristic` | no guarantee (QCEC "probably ...") | never backs a pass or fail |

The mapping is the identity on names. Precisely, for a result with verdict
pass or fail: `confidence = weaker(claim, guarantee)`, where `guarantee` is the
guarantee of the engine result the verdict rests on and `claim` is what the
check itself states (default `exact`: checks compare in floating point, so a
`proven` or `formal` object compared densely is `exact`; the QCEC path claims
`formal`; the exact-arithmetic path claims `proven` only for a verdict that an
exact decision procedure confirmed; the proof path claims `proven` for the
verdict a `ProofOutcome` states). For inconclusive and error results the confidence is the check's
own (`none`, or `heuristic` / `formal` where the check knows something), capped
at the guarantee. `Confidence` gained `"proven"` and `"bounded"`; `exact`,
`formal`, `heuristic` and `none` keep their meaning.

The guarantee a verdict rests on is normally the selected engine's declared
guarantee for the operation. On the exact-arithmetic path a check lowers it to
`exact` with `Session.back(...)` when the comparison had to be done in floating
point (see "Exact arithmetic"). Otherwise a check overrides it in
three places, all in `equiv`: a QCEC answer that is not decisive (`heuristic`);
a fail decided by exact simulation of probe inputs, or a pass decided by the
dense comparison, after QCEC (`exact`, `details.engine.backed_by` says so); a
measurement-map mismatch, which no engine is involved in (`exact`).

### Verdict rule (`qassert.engines.verdict.decide`)

One function, applied by `engines.session.finalize` to every result of
`assert_state`, `equiv` and `trace` after the check has run. Checks and engines
cannot bypass it.

`decide(verdict, claimed, guarantee, *, atol=None, distance=None, error_bound=None) -> Decision(verdict, confidence, reason)`

| guarantee | check says pass | check says fail |
|---|---|---|
| proven / formal / exact | pass | fail |
| bounded | pass iff `distance + error_bound <= atol`, else inconclusive | fail iff `distance - error_bound > atol`, else inconclusive |
| heuristic | inconclusive (`confidence` heuristic) | inconclusive (`confidence` heuristic) |
| none (no engine result) | error | error |

- `distance` is the measured distance the check compared with `atol`,
  `error_bound` the engine's bound in the same norm (`Session.evidence`). If any
  of the three numbers is missing for a bounded result: inconclusive.
- inconclusive and error are never changed.
- A changed verdict gets a QA908 finding in front (with the numbers) and the
  check's own summary is kept in the new summary.
- "No engine result" turning a pass/fail into an error is a guard against a
  check that forgets to select an engine: it cannot happen through the public
  API (the test-suite exercises every path).

`assert_state` (dense path) reports evidence: every criterion it uses (trace
distance, strict 2-norm distance, total variation, reduced-state trace
distance, ancilla leakage) is 1-Lipschitz in the 2-norm of the state, so a
statevector bound carries over unchanged. A pass asserts both that the
ancillas end in |0> and that the state matches, so the distance reported for a
pass is the larger of the leakage norm and the compared distance. An
approximate engine that gives up while running (`EngineUnsupported` from a
`bounded` engine, e.g. `mps` once its bound exceeds 1) makes the check
inconclusive (QA902). The `query_state` path reports
evidence with derived bounds, `eps` the circuit's and `eps_t` the target
circuit's bound: ancilla leakage `eps`; whole-register state target up to a
global phase `eps + max(1, ||phi||) eps_t / (1 - eps_t)`; with the phase
`eps + 2 eps_t`; probability target `eps (1 + ||phi||) / 2` (Cauchy-Schwarz
and Minkowski over the outcome projectors). The derivations are in
`core/states.py`. Named targets are prepared by nearest-neighbour circuits that
an MPS never truncates (`eps_t = 0`). Reduced states of a strict subset and
statevector targets wider than 24 qubits are inconclusive there. `equiv` and
`trace` report none; a bounded engine used there yields inconclusive.

### Exact arithmetic (the `exact` engine, guarantee `proven`)

`engines/exact.py` simulates in the ring `Z[1/2][zeta_N]`, `zeta_N =
exp(2 pi i / N)`, `N` a power of two: every amplitude is `2^-e sum_j c_j
zeta_N^j` with Python integers `c_j` (`0 <= j < N/2`, a basis of `Q(zeta_N)`,
so a number has exactly one such form and equality needs no tolerance).
`sqrt(2) = zeta_8 - zeta_8^3` is in the ring, so `1/sqrt(2) = sqrt(2)/2` needs
nothing extra. `core/_cyclo.py` is the arithmetic, `core/_exactsim.py` the
simulator, `core/_exactcheck.py` the exact decisions. No float takes part in
the simulation or in a decision.

**Result type.** `ExactArray(coefficients, order, exponent, interpretations)`:
an integer numpy array whose last axis has length `order / 2` (`int64` while a
bound on the largest coefficient proves that the next gate cannot overflow,
Python integers from then on), the ring order `N` and the common denominator
`2^exponent`. `exact_state` returns shape `(2^n,)`, `exact_unitary`
`(2^n, 2^n)`; `to_dense()` converts to floats for display.

**Gate set** (`clifford+t+pi/2^k`). Clifford gates, T, and phases / rotations
by multiples of `pi/2^k`, `k <= max_k` (10; `QASSERT_EXACT_MAX_K`):
`p u1 rz rx ry r u u2 u3 rzz`, their controlled forms (`cx ccx mcx cp crz cu
cswap mcphase ...`, open controls), and everything whose definition reduces to
these (`rxx`, `ecr`, `QFTGate`, user-defined gates). The ring order is the
smallest that holds the circuit's phases: 8 for Clifford+T, `2^(k+1)` for
`p(pi/2^k)`, `2^(k+2)` for `rz(pi/2^k)` (half angles).

**How an operation is read: by class, never by name.** A Qiskit standard gate
(`_sim.is_standard_gate`: the class that owns the name) with a matrix written
out in `_exactsim` is applied from that matrix; a standard controlled gate is
its base gate under controls (`CUGate` adds its fourth parameter as a phase).
Any other standard gate and any gate without a matrix of its own (a
user-defined gate, `qc.to_gate()`, a gate from an OpenQASM file) is expanded
through its `definition`, the definition's global phase included (under
controls it becomes a controlled phase). So a user-defined gate *called* `h`
whose definition is an X is an X. A gate defined by a float matrix that is not
a standard gate (`UnitaryGate`, a custom class with `__array__`, a standard
gate that was renamed) is declined: its entries are floats. "A matrix of its
own" is `_sim.has_own_matrix`: `__array__`, or a `to_matrix` that is not the
one every `Gate` inherits. That matrix, not the definition, is what `Operator`
and the dense kernel take, and the two can differ: `PauliEvolutionGate`
(`to_matrix` is the exact exponential, the definition a product formula), a
user class whose `to_matrix` and `_define` disagree. Reading such a gate
through its definition would prove something about another circuit.

**The one interpretation step: angles.** Qiskit stores angles as floats, and
no non-zero float is a rational multiple of pi. `_cyclo.recognise_angle` reads
a float `theta` as `pi m / 2^k` only when `|theta - pi m / 2^k| <= 8 ulp(theta)`
(decided with rational arithmetic and 150-digit bounds on pi; 8 units in the
last place is what `3*pi/4 - pi` and similar one- or two-step float
expressions need). `0.0` is exactly 0; a tiny non-zero gate angle is never 0.
The tolerance grows with the angle, so it must also be negligible against the
grid: an angle is read only where `8 ulp(theta) <= 2^-20 * pi / 2^max_k`
(`_cyclo.GRID_TO_TOLERANCE`; `|theta| < 2^21` at the default `max_k = 10`,
where an angle is never moved by more than 2.9e-9 rad and an ordinary one by
about 1e-15). Without that, one arbitrary float in eight near 1e11 is "within
8 ulps" of a grid point, up to 5e-4 rad from it; such an angle is declined
like any other that is not on the grid.
For a *global phase* (of the circuit or of a definition) the tolerance is 8
ulps of `2 pi` (7.1e-15) in absolute terms, because Qiskit itself keeps global
phases modulo `2 pi` in floating point (`qc.compose(qc.inverse())` has a phase
like `4e-16`). Any other angle (`0.3`, `pi/4 + 1e-10`, `pi/3`, a finer grid than
`max_k`, a symbolic parameter) makes the engine decline the whole circuit:
`estimate` returns None, `explain` names the angle, a forced engine gives
QA906, and `auto` / cross-check simply do not use it. Every angle that was read
this way is in `details.exact.interpreted_angles` (`circuit`, `instruction`,
`gate` with the path through definitions, `qubits`, `parameter`, `value`,
`value_repr` (all digits), `interpreted_as`, `m`, `k`), together with
`angle_rule`. "Proven" therefore means: proven for the circuit with those
angles read as stated; nothing else is assumed.

**What the checks do with it** (`core/_exactcheck.py`). With an engine chosen
for `exact_state` / `exact_unitary`, `assert_state` and `equiv` (operator
method)

1. convert the exact result to floats and run the ordinary dense comparison:
   verdict, metrics, diagnoses and JSON are those of the dense path;
2. decide the same pass criterion again in exact arithmetic. `atol` is a
   float, i.e. an exact binary rational, and is used as that number. Signs of
   real ring elements (`x <= atol^2` and the like) are decided by integer
   interval arithmetic with certified bounds on `cos(2 pi j / N)`, the
   precision doubling until the interval excludes 0 (zero itself is recognised
   exactly first);
3. combine: equal verdicts give the dense result with confidence `proven`; no
   exact decision gives the dense result with confidence `exact`
   (`details.engine.guarantee = "exact"`, `backed_by = "floating-point
   comparison of the exactly simulated state"`, `details.exact.reason`);
   different verdicts where the dense comparison measured a distance within
   rounding error of `atol` (1e-12 + 1e-9 atol) give the exact verdict with
   confidence `proven` and a summary that says so; different verdicts anywhere
   else mean one of the two comparisons is wrong and give verdict **error**
   (QA907), never a verdict.

Exact decisions (`a` is the state with ancillas projected on |0>, `t` the
target, both exact):

| comparison | decided exactly as |
|---|---|
| ancillas returned to \|0> | `leak^2 <= atol^2` |
| state, all qubits, up to global phase | `(\|\|a\|\|^2 - atol^2) \|\|t\|\|^2 <= \|<t\|a>\|^2` |
| state, all qubits, with the phase | `(\|\|a\|\|^2 + 1 - atol^2) \|\|t\|\| <= 2 Re<t\|a>` (squared with the signs taken into account, so `\|\|t\|\| = sqrt(3)` of a W state is no obstacle) |
| probabilities | `1/2 sum_i \|p_i - q_i\| <= atol`, each sign exact |
| state on a subset of qubits | pass if `sqrt(1 - F) <= atol`, fail if `1 - F > atol` (`1 - F <= D <= sqrt(1 - F)` for a pure target), undecided in between |
| `equiv`, `U_b = c U_a` exactly | phase-free distance 0; strict distance `\|c - 1\| <= atol` |
| `equiv`, not proportional | fail if `sqrt(2 - 2 \|<psi\|U_a^dagger U_b\|psi>\|) > atol` for a witness `psi` (a basis state, or `(\|x> + i^s \|y>)/sqrt(2)`) picked from the float matrices and then evaluated exactly; undecided otherwise |
| `equiv`, `compare="measured"` | pass if every row of `U_b` is an exact multiple of the row of `U_a`; undecided otherwise |

**Targets, and the rule for float targets.** A target is *exact* when nothing
about it was rounded or renormalised:

- a named state (the same Clifford circuit as the dense path, simulated
  exactly; W on more than two qubits as an integer vector with its norm
  `sqrt(k)` handled exactly);
- a target circuit the engine can simulate (its angles are listed too);
- a `{bitstring: probability}` dict whose values, taken as the exact numbers
  they are (an `int`, a `Fraction`, or a float as the binary rational it is),
  sum to exactly 1: `{"00": 0.5, "11": 0.5}`;
- a float statevector whose entries, as binary rationals, have squared norm
  exactly 1: `[0.5, 0.5, 0.5, 0.5]`, `[0, 1j]`.

Any other float target (`[0.7071067811865476, 0, 0, 0.7071067811865476]`,
`{"0": 1/3, "1": 2/3}`) is a floating-point object that the check renormalises
in floating point. The state is still simulated exactly, but the comparison
with such a target is a floating-point comparison, so the result is confidence
`exact`, not `proven`. Considered and rejected: comparing the exact state with
the float target read as exact rationals and calling that `proven` (it would
be a proof about numbers the user did not mean, a rounded `1/sqrt(2)`), and
guessing the intended exact value of each float entry (a second interpretation
step, much less clear-cut than the one for angles).

**Tripwire.** Every `ExactArray` an engine returns is validated (type, shape,
integers), must have exact unit norm (columns of a unitary), and is compared
with the dense float kernel (`1e-8`). A failure is an `EngineFailure` (verdict
"error", QA906). These checks can only turn a result into an error; they never
contribute to a pass or fail.

**Limits.** `exact_state` up to 14 qubits, `exact_unitary` up to 7; with
`d = N/2` integers per amplitude, `entries * d <= 2^22` and `entries * d^2 <=
2^26` (the work of an exact norm or overlap). So Clifford+T (`d = 4`) reaches
the width limits; a QFT on `n` qubits (`d = 2^(n-1)`) is checked as a state up
to 9 qubits and as a unitary up to 7; `p(pi/1024)` (`d = 1024`) up to 6 qubits
as a state. Speed: about 1 ms per gate at 14 qubits while the coefficients fit
`int64`, 10-100 times slower once they do not (long non-Clifford sequences:
the coefficients grow by about one bit per two T gates). Not offered: `trace`,
dynamic circuits, `method="qcec"` (QA906 when forced).

**Selection: `auto` does not use `exact` unless asked.** The capabilities set
`auto_min_qubits` above their own width limit, so with default settings the
engine is neither a candidate nor listed as rejected under `engine="auto"`:
every `auto` result is byte-for-byte what it is without the engine (tested).
It is used with `engine="exact"` and as the strongest candidate of
`engine="cross-check"`. `QASSERT_EXACT_AUTO=1` (or `ExactEngine(auto=True)`)
makes `auto` prefer it where it applies (up to 12 qubits for states, 6 for
unitaries): the results are then the dense ones with confidence `proven`
instead of `exact`, `details.engine` naming `exact`, plus `details.exact`.
Reasons for the default: (1) every existing output stays as it is, which is
the rule the adapters already follow (`auto_min_qubits`); (2) the engine is
pure Python, 10 to 1000 times slower than the dense kernel, and `auto` has no
time budget for `assert_state`; (3) `proven` rests on the angle
interpretation, which a user should opt into knowingly rather than get from a
default; (4) the dense verdict and the exact verdict differ only within
rounding error of `atol` (that of the float comparison plus the distance the
angles were moved by reading them, at most 8 ulps each), so for a yes/no
answer `auto` loses nothing.

**Certificates.** A `proven` verdict can be re-verified without qassert:
[docs/certificates.md](docs/certificates.md) specifies the `qucert` certificate
format (version 1.0) and the procedure of an independent checker (pure Python,
standard library only). A certificate holds the circuits as the engine read
them (a closed gate vocabulary, every angle `pi*m/2^k` next to the float it was
read from), the claim with `atol` as an exact rational, and the evidence a
checker needs (nothing for a state check, the phase `zeta_N^j` for an
equivalence, a witness state for a non-equivalence). The checker repeats the
angle reading with integer arithmetic, bounds the operator-norm distance
`delta` between the circuit as read and the circuit with the float angles, and
can so confirm the verdict for the float circuit too (decided at `atol -
delta` for a pass, `atol + delta` for a fail; "scope `float`"). The lowering
from the user's circuit to the gate list is bound by hash, not proven.
Examples: `docs/examples/`, schema: `schemas/qucert-v1.schema.json`.

*Version 1.1* ([docs/certificates.md](docs/certificates.md) part II) adds, without
changing 1.0: angles as exact rationals in radians; evidence `interval`
(fixed-point simulation with one global error bound; the tests of 1.0 decided
with the thresholds moved by that bound, three-valued), `symbolic` (an exact
identity in the angles, by the all-values theorem of `_params`: the checker
evaluates on the grid), `stabilizer-tableau` (Pauli propagation and
post-selected Z measurements, 16384 wires) and `phase-polynomial` (affine map
plus phases on parities, compared exactly; 16384 wires); and the source text
(profile `qasm2-flat`: the checker parses the program and lowers it by a
table, so the gate list is derived, not trusted). Code:

- `core/_certprove.py`: the decision procedures on gate lists, integers and
  fractions only (`trig`, `simulate`, `Tableau`, `StabilizerState`,
  `PhasePolynomial` and the tests of sections 18 to 21).
- `core/_certsource.py`: the profile (`lower`, `export`, `read_angle`).
- `core/_cert11.py`: Qiskit circuit to gate list, the search for evidence
  (`prove_state`, `prove_equivalence` -> `Proof`), work estimates, assembly
  (`Proof.certificate`). Entered from `certificate.finish(result, collector,
  fallback)` after a check that ended with pass or fail and no certificate
  (the result's verdict and confidence are then never changed), and from the
  proof engines, which decide a check with the same search (see "Proof
  engines").
- Source text by default (0.3.0): `finish` also passes every 1.0 certificate
  of the exact engine to `_cert11.link_sources` unless `Request.link_source`
  is False (CLI `--no-certificate-source`, MCP `certificate_source: false`).
  The linked file has the same claim and evidence and is kept only if it
  states the verdict that was proven and passes `check_limits`; otherwise,
  and when no circuit has a program in the profile or linking raises, the 1.0
  certificate is kept with `context.sources` saying why per circuit
  (`_cert11.not_linked`), and `details.certificate.source_not_linked` repeats
  it. Linking never turns a certificate into none.
- ZX rewrite proofs are version 1.2 of the format (part III), with their own
  modules and engine, and version 1.3 (part IV) adds one rule to them: see
  "Rewrite proofs".
- Tests: `tests/test_certificates_v11.py` (procedures against numpy/Qiskit,
  emitted certificates re-decided from their JSON, the examples in
  `docs/examples/v1.1/`). Schema: `schemas/qucert-v1.1.schema.json`.

*Emission* (`qassert.certificate`; the checker is a separate package).

- The gate list is written by the compiler that builds the matrices
  (`_exactsim._Compiler`: every `emit` of a matrix has a `lower` of the same
  gate next to it, `Program.lowered`), and travels with the result
  (`ExactArray.lowering = {"num_qubits", "gates", "max_k"}`). So the certificate
  holds the circuit that was simulated, not a second reading of the input. One
  matrix may be two gates of the vocabulary (`CUGate`: a controlled `u` and a
  `gphase` under the same controls) and a gate may have no matrix (a global
  phase whose float is not 0 but was read as 0 is written as `gphase [0, 0, f]`
  because the shift bound has to count it; `id` has a matrix and is not
  written). A test rebuilds a Qiskit circuit from the gate list and compares
  unitaries.
- The claim is the criterion `_exactcheck.decide_state` / `decide_unitary`
  decided, and the evidence is read off that decision (`decide_unitary` reports
  whether it found the unitaries proportional, the rows proportional, or a
  witness). Powers of `zeta` are converted from the ring the simulation used to
  the ring order the format derives from the gate list; the two can differ.
- `details.exact.float_circuit` is computed for every `proven` result: the
  shift bound from the gate lists (rational arithmetic with the bounds on pi
  that read the angles), and the exact criterion decided once more at `atol -+
  delta` (skipped when `delta = 0`). It never changes a verdict or a
  confidence; it sets the certificate's scope.
- A certificate is built inside the check (so it crosses the `--timeout` worker
  as plain data) and attached at the very end, by identity of the result
  object, only if the final result is still a `proven` pass or fail: a
  cross-check, a measurement-map mismatch or the verdict rule may have replaced
  or downgraded it. Every other result carries the reason instead.
- qassert validates what it writes against the vocabulary (`NoCertificate` for
  anything that does not fit, which then is a reason, not an error) and against
  the JSON Schema in the tests. It does not run a checker on it: the checker's
  value is that it is someone else's arithmetic.
- The CLI exits with 4 when `--certificate` was given, the verdict is pass or
  fail and nothing was written, so that a script cannot mistake an unproven
  pass for a certified one. `--certificate` (CLI) and `certificate: true` (MCP)
  select the engine `exact` when none is named; the Python API does not, since
  it cannot tell a default `engine="auto"` from an explicit one.

### Proof engines (`tableau`, `phasepoly`, `interval`, `symbolic`; guarantee `proven`)

`engines/proof.py`. The four proof methods of the certificate format, version
1.1 ([docs/certificates.md](docs/certificates.md) part II, sections 16 to 28),
are engines: what was run only to *certify* a verdict that another engine had
reached is run to *reach* it. A check that no other engine decides is decided
by a proof where one of the methods applies, with confidence `proven` and a
certificate that is the evidence of the decision.

**Two operations.** `state_proof` and `equivalence_proof`
(`base.PROOF_OPERATIONS`). They differ from the other operations in what they
take and return:

- *Input: the claim.* `StateClaim(circuit, target, qubits, up_to_global_phase)`
  and `EquivalenceClaim(a, b, up_to_global_phase, measured)` hold the
  `QuantumCircuit` objects as given, not a `Prepared`: the gate list of a
  certificate is the lowering of the circuit as given (`_cert11.lower`), so a
  certificate can carry the caller's program text. `estimate` / `explain`
  receive the same object, so a cost is the cost of the whole claim.
- *Output: a decision.* `ProofOutcome(verdict, evidence, scope, reason,
  certificate, details)`. `verdict` is `pass` or `fail` only when the method
  *proves* that the check's criterion holds / is violated at the `atol` given;
  otherwise `None` ("not decided", with the reason). The engine does not
  return an object for the check to compare, because the object of a proof (a
  tableau, a canonical form, an interval) is not one the check's float
  comparison could use without losing the proof. `equivalence` (QCEC) is the
  precedent: it also returns a decision. The check still owns everything
  else: which claim is made (`measured`, padding, the measurement maps), the
  result, the diagnoses.

`ProofOutcome` cannot express anything but pass, fail and not decided, and a
decided outcome must state its scope. A third-party engine that returns
something else is an engine fault (QA906).

**The engines.**

| engine | evidence (section) | operations and claims | circuits | limits |
|---|---|---|---|---|
| `tableau` | `stabilizer-tableau` (20) | `state_proof`: target a named state, a target circuit or exact probabilities; all qubits or a subset; up to a global phase. `equivalence_proof`: up to a global phase (pass, fail); phase counting (fail only); measured (pass only) | Clifford form (20.2): `h s sdg x y z sx sxdg swap iswap`, `cx cy cz` (also with an open control), `p rz rx ry rzz r u` with angles that are multiples of `pi/2`, `gphase` | 16384 qubits; work `<= 2^32` |
| `phasepoly` | `phase-polynomial` (21) | `equivalence_proof`: up to a global phase and with it (pass, fail), measured (pass only) | `x`, `cx` (also open), `swap`, and `z s sdg t tdg p rz rzz gphase` under any controls, at most 6 qubits per diagonal gate; any angles | 16384 qubits |
| `interval` | `interval` (18), precision 128 bits | `state_proof`: the targets above, with and without the global phase. `equivalence_proof`: with and without the global phase (not measured) | the whole vocabulary of section 4 (every gate that has gates as its definition), any angles | 16 qubits (state), 8 (equivalence); `eps <= 1/4` (18.3); work `<= 2^32` |
| `symbolic` | `symbolic` (19) | `equivalence_proof`, pass only: up to a global phase, with it, measured | as `interval`, with at least one angle that is not a multiple of `pi/2^k` | 7 qubits, 8 symbols, 256 grid points, the ring limits of section 23 |

All four declare `proven` and are loaded as plugins through qassert's own
entry points, like `exact` (they can be switched off with
`QASSERT_DISABLE_ENGINES`; the test suite pins the built-in behaviour with
them off). Parameterised all-values equivalence is `symbolic`'s too:
`equiv(a, b, engine="symbolic")` with unbound parameters is the proof of
`_params.symbolic_equiv` (the theorem is that of section 19; samples and
counterexamples are then ordinary checks with `auto`), and `details.engine`
names `symbolic`. Without `engine=` that proof runs as before and its record
keeps naming `exact` (the engine that evaluates the grid), so that no existing
output changes. Which proof it was is said by `details.proof` in both cases:
`{"evidence": "symbolic", "engine": "symbolic", "scope": "all parameter
values", "grid_points": ..., "evaluated_by": "exact"}`, the same member a
result of a proof engine has, so a reader of `details.proof.evidence` finds
the method without knowing which name the engine record carries.

Not claims of any proof engine: a statevector (array) target, circuits with a
transpiler layout, `equiv` with qubit maps, dynamic circuits, `trace`,
`assert_function`. `method="qcec"` and `method="operator"` of `equiv` name
their strategy and leave the proofs out (a forced proof engine is then QA906).

**How `atol` and the verdict map.** The claim is the check's own criterion,
the one the dense path computes and section 8 of the certificate format
states: for a state `leak <= atol` and `D <= atol` (`D` the trace distance to
the target, the 2-norm distance when the phase counts, the total variation
for probabilities, the trace distance of the reduced state on a subset); for
an equivalence the operator-norm distance up to a phase, with the phase, or
up to a diagonal (measured). `atol` is a float and is taken as the binary
rational it is. With `delta` the bound of section 9 on what reading float
angles as `pi*m/2^k` moved (0 when no angle was read that way: an angle that
is not within 8 ulp of the grid is the exact rational the double is, 16.3),
each method is asked, in this order,

1. pass for the float circuits: the pass test at `tau = atol - delta`;
2. pass for the circuits as read: the pass test at `tau = atol` (only when
   `delta > 0`);
3. fail for the float circuits: the fail test at `tau = atol + delta`;
4. fail for the circuits as read: the fail test at `tau = atol`.

The first that is *proven* is the verdict, with `details.proof.scope` `float`
(1, 3) or `interpreted` (2, 4): as for the `exact` engine, "proven" for a
circuit whose angles had to be read means proven for the circuit as read, and
the result says which it is. None proven: not decided. A pass test and a fail
test cannot both be proven (each is sound for the same distance and the
thresholds are ordered: `atol - delta <= atol <= atol + delta`).

For `interval` the mapping to the tolerance is the three-valued rule of
section 17: with `e` the rigorous bound on the distance between the
fixed-point quantities and the true ones (18.3: `eps = G_e (2^ceil((n+1)/2) +
12) / 2^128` per circuit, about `1e-36` per gate at 16 qubits), a pass needs
the measured distance to be at most `tau - e`, a fail more than `tau + e`;
in between nothing is reported. This is the rule the verdict rule applies to
a `bounded` engine (`distance + bound <= atol`, `distance - bound > atol`),
and the reason the result is nevertheless `proven` and not `bounded` is what
is being bounded: `mps` bounds the error of a floating-point computation it
does not control further (the distance itself is computed in floats, and the
verdict rule adds the two), whereas here every number is an exact integer or
fraction and the inequality that is decided is a theorem about the true
state (section 18.4, *Soundness*). No float takes part, so there is nothing
left for a weaker confidence to express. The guarantee scale has no level
between `proven` and `formal` for "exact arithmetic on enclosures", and the
certificate format does not distinguish either: an `interval` certificate is
`valid` or not.

**Soundness, per engine.** In each case the engine reports pass (fail) only
when the pass (fail) test of the cited section holds in exact arithmetic for
the gate lists `_cert11.lower` produced, at the `tau` above; the argument
that the test implies the criterion is the cited one. What is *not* proven is
the lowering itself (the reading of a `QuantumCircuit` as a gate list, by the
gate's class and Qiskit's definitions): the same trust as for the `exact`
engine, discharged for flat OpenQASM 2 sources by the source text of a
certificate (section 22), which a checker lowers itself. The lowering reads
by class throughout (`Barrier` and `Measure` too, so that an engine called
directly does not drop a gate that is merely named like them) and declines a
gate with a matrix of its own, as the `exact` engine does (above, *How an
operation is read*).

- `tableau`, equivalence (20.6). *Pass, up to a phase:* the tableaux (the
  images of every `X_q`, `Z_q` under conjugation, with signs) are equal, so
  `U_a^dagger U_b` commutes with all Paulis and is a scalar: distance exactly
  0. *Pass, measured:* every `Z_q` is fixed by `U_b U_a^dagger`, which is
  therefore diagonal: distance 0. *Fail:* the tableaux differ, so some unit
  vector `w` has `|<w|U_a^dagger U_b|w>|^2 <= 1/2` (the three cases of 20.6),
  and by the witness bound of 8.2 both unitary distances are at least
  `sqrt(2 - sqrt(2))`; the test requires `tau^2 < 2 - sqrt(2)` (as `(2 -
  tau^2)^2 > 2`, no square root). A fail is therefore also sound when the
  phase counts (the strict distance is at least the phase-free one). *Never
  reported:* a pass when the phase counts (a tableau does not hold it: equal
  tableaux prove neither a pass nor a fail there), a measured fail, a fail at
  `atol >= 0.765`. A global phase of the circuits takes no part (20.2, *Why
  any angle for a global phase*).
- `tableau`, states (20.5). The tableau of "circuit, then the inverse of the
  target circuit on the compared qubits" and post-selected `Z` measurements
  (20.3, Aaronson-Gottesman) give `W`, `G = |<t|a>|^2` or `<t|rho|t>`, and
  the outcome probabilities as exact rationals (0, 1 or `1/2^j`), and the
  tests are those of 8.1 on these numbers: complete for all qubits and for
  probabilities; for a subset `1 - tau^2 <= G` proves a pass (`D <=
  sqrt(1 - F)`, pure target) and `G < 1 - tau` a fail (`D >= 1 - F`), and
  between the two nothing is reported. The circuit has no ancillas here (no
  layout), so `W = 1`. Only claims up to a phase (the engine does not decide
  `up_to_global_phase=False` on all qubits).
- `phasepoly` (21). Both circuits are brought to `U|x> = e^(i Phi(x)) |Ax +
  b>` exactly (21.1; angles as pairs `r + pi d` of rationals, no rounding).
  *Different linear parts:* some basis state is mapped to two different basis
  states, the overlap is 0, all three distances are at least `sqrt(2)`: fail
  when `tau^2 < 2` (21.2); for measured circuits nothing is reported.
  *Equal linear parts, pass:* `Phi_b - Phi_a` is constant modulo `2 pi` iff
  the rational parts of all parity coefficients agree and every monomial
  coefficient of the dyadic residue is an even integer (21.3: pi is
  irrational, parities are linearly independent, Moebius inversion); then
  `U_b = e^(ig) U_a`, distance 0 up to a phase, and `|e^(ig) - 1| <= tau`
  when the phase counts, decided by exact enclosures of the cosine (21.4; not
  decided if `2^-380` does not separate them). *Equal linear parts, measured
  pass:* `U_b U_a^dagger` is diagonal. *Fail:* a witness: an input `x` with
  `|e^(i D(x)) - 1| > tau` when the phase counts, a pair `(0, x)` with
  `cos(D(x) - D(0)) < 2 (1 - tau^2/2)^2 - 1` otherwise (the overlap bound of
  8.2 for `(|0> + |x>)/sqrt(2)`), `D` evaluated exactly. The witness is
  *searched for* (`_cert11._pp_witness_inputs`: the lowest bit of differing
  parities, the support of a smallest monomial with an odd coefficient, a
  fixed pseudo-random sample) and then put to the exact test, so the search
  can only cost completeness: no witness found means not decided, never a
  pass. The smallest-monomial input makes the search find a witness whenever
  the dyadic parts of the phases differ by more than the tolerance on it.
- `interval` (18). States and unitaries are simulated with integers in units
  of `2^-128`; cosines and sines are within one unit (18.2), every rounding
  is counted, and the distance between the result and the true vector is at
  most `eps(circuit)` (18.3, with proof). *States* (18.4): `leak`, `D`, the
  subspace distance and the total variation are 1-Lipschitz (resp.
  `(1 + e/2)`-Lipschitz) in the state and in the normalised target, so with
  `e = 2 e_c + 4 e_t` the pass test at `tau - e` and the fail test at
  `tau + e` hold for the true state; for a subset a pass needs
  `D <= sqrt(1 - F)` and a fail `D >= 1 - F`. *Equivalence, pass* (18.5): for
  a candidate phase `c~` (from the trace; any value is sound, `kappa = ||c~|^2
  - 1|` accounts for its modulus) the Frobenius distance of all `2^n` columns
  plus `kappa` is at most `tau - e`; the operator norm is at most the
  Frobenius norm. So a pass is sound, and incomplete: an operator distance
  within `atol` whose Frobenius distance is not stays undecided.
  *Equivalence, fail:* a witness state `(|x> + i^s |y>)/sqrt(2)` found in
  floating point and then tested with the fixed-point overlap and its bound
  `e = 2 (e_a + e_b)` against the inequality of 8.2. Floats only choose the
  witness.
- `symbolic` (19). Every angle given in radians is an integer combination of
  symbols (19.1, checked exactly); the entries of both unitaries are Laurent
  polynomials in `z_j = e^(i phi_j)` with exponents in computed ranges
  (19.2); the circuits are evaluated *exactly* (the `exact` kernel) on a grid
  with more points per symbol than the range is long (19.3), and equal /
  proportional / row-proportional there means identically so (19.4), in
  particular at the actual angles: distance exactly 0, a pass at every `tau
  >= 0`. It never reports a fail: a difference at a grid point says nothing
  about the actual angles. The grid points are decided by `equiv(...,
  engine="exact", atol=1e-300)` being a `proven` pass, which for that engine
  is exact proportionality (and equality when the phase counts: `|zeta^j - 1|
  <= 1e-300` forces `j = 0`).

**Tripwire.** For an equivalence up to 24 qubits the probe inputs of the QCEC
method are simulated as well (the built-in dense kernel). They give the
diagnosis (`global_phase_radians`, QA204, the counterexample of QA201) and a
lower bound on the distance (QA206 on a measured pass comes from the engine
itself: it is asked for the claim about the unitaries, and a proven fail
there is the diagonal): a proven pass with a bound above `atol + 1e-9`
is an `EngineFailure` (verdict "error", QA906). They never decide.

A state proof has the same tripwire (`states._proof_tripwire`): up to 24
qubits the circuit is simulated with the built-in dense kernel and the
check's own distance is measured (`_compare`, the function of the dense
path). A proven pass with a distance above `atol + 1e-9 + 4 delta`, or a
proven fail with one below `atol - 1e-9 - 4 delta` (`delta` the angle-shift
bound of the proof), is an `EngineFailure`. `details.dense_check` records
`{"simulated": true, "distance": ...}` or why the simulation was left out. It
is left out when it would cost more than `2^26` amplitude updates (a fraction
of a second) *and* more than the estimate of the proof: a tableau proof of a
24-qubit state takes milliseconds and its dense simulation a minute, while an
`interval` proof always costs more than the simulation next to it. Above 24
qubits, and for those cases, `engine="cross-check"` is the independent second
opinion.

**Selection.**

- *`auto`, `equiv`* (`method="auto"`): the strategies are `exact_unitary`,
  `unitary` (up to 10 qubits), `equivalence_proof`, `equivalence`. So up to
  10 qubits nothing changes (dense operators, with all diagnoses). Above,
  a proof engine whose estimate is within `Capability.auto_max_cost` (`2^28`
  amplitude updates, about a second; in practice `tableau` and `phasepoly`
  at any width, `interval` and `symbolic` never, their limits being below 10
  qubits) is run *before* QCEC: it is a proof where QCEC's answer is `formal`
  at best and, for wide circuits, often a timeout. If it does not decide, the
  check calls `Session.retry`, which records the attempt
  (`details.engine.selection.undecided`) and selects again without that
  engine: the next proof engine, then QCEC exactly as before.
- *`auto`, `assert_state`*: `state_proof` is the last strategy, and it is
  tried a second time when the engine `auto` chose ends "inconclusive"
  (`_assert_state`: the first selection is put back if no proof engine
  decides, so an inconclusive result is what it was, plus `undecided`). So a
  result that was a pass or a fail is untouched (the test suite compares the
  JSON with and without the proof engines), and one that was inconclusive is
  decided where a cheap proof exists: marginal probabilities of more than 16
  qubits of a wide Clifford circuit, a circuit with a user-defined gate named
  like a standard one, a reduced state on a subset too large for the dense
  comparison.
- *Never slower by more than the reading of what a proof can use.* Where
  `auto` reaches the proof strategy, `tableau` and `phasepoly` read the
  circuits through `_cert11.scouted`: the lowering runs with a watch
  (`Profile`) that tests every gate against the Clifford form and the
  phase-polynomial gate set and *stops at the first gate that is outside
  both* (for a state claim: outside the Clifford form). Nothing a wide proof
  could use lies beyond that gate, so a generic circuit costs a few gates and
  not a pass over all of them: the 30-qubit pair of 20,000 gates of `h cx rx
  rz ry t` takes 1.2 s with QCEC as in 0.3.0, where lowering both circuits
  for two estimates that were None made it 1.9 to 2.1 s. A circuit that one
  of the two engines takes is read to the end once (10 to 25 microseconds per
  gate), the profile holds the counts both estimates need, and the gate list
  is remembered between estimate and run while the check runs and at no other
  time: `session.run` empties the memory when a check starts and when it
  ends, and an engine that is called directly reads the circuit every time.
  `interval` and `symbolic` need the whole gate list, and are asked only
  where their width limits allow (they are rejected on the number of qubits
  before anything is read). Whoever needs the gate list after a reading that
  stopped (the certificate after a check by another engine) reads the circuit
  to the end then.
- *The monomials of `phasepoly`.* A pass between equal linear parts needs
  the monomials of the dyadic residue (section 21.3): none when the parity
  coefficients agree, but up to `C(w, k+1)` for a parity of `w` qubits whose
  coefficients differ by a multiple of `pi/2^k`. They are expanded by size,
  smallest first, and the first odd coefficient ends the test, so two
  circuits that *differ* on a wide parity cost the monomials of one
  variable. A true identity between wide parities at the level of `t` costs
  all of them (2.4 million for `t` on the 15 parities of four blocks of 40
  qubits, which is the identity: 6 s). Two things keep `auto` from paying
  that. The claim says whether the engine was asked for by name
  (`EquivalenceClaim.within_auto_cost`, True for `auto` and `cross-check`);
  if not, `phasepoly` expands a size only while the monomials so far fit in
  what is left of `auto_max_cost` after the canonical forms (`_COST_MONOMIAL`
  each: about 10^5 monomials), and stops *without a decision* at the first
  size that does not (`_certprove.MonomialCap`; the reason in
  `selection.undecided` gives the number and says that `engine="phasepoly"`
  runs it). QCEC then decides as in 0.3.0. A circuit that differs is still
  told apart, by the small monomials or by a witness. And the estimate of a
  *forced* `phasepoly` builds the canonical forms (kept for the run) and
  counts the monomials the pass test will expand, so its cost and its work
  (section 23) are those of the run; for `auto` the estimate stays what
  reading the circuits gives, since the run is capped.
- *Forced* (`engine="tableau"` ...): the engine or QA906, as for every engine;
  `auto_max_cost` does not apply, the work limit of a certificate checker
  does (`2^32`, section 23: `estimate` is None above it), so that every
  decision has a certificate that can be checked. All four engines hold the
  `W` of section 23 against that limit, with the functions the certificate
  is assembled with (`_cert11.equivalence_tableau_work`, `state_tableau_work`,
  `phase_polynomial_work`, `_interval_work` and `probabilities_work`,
  `symbolic_work`): for `symbolic` the grid of 256 points was the only limit,
  and a proof of 253 exact evaluations in the ring of order 256 on 5 qubits
  (`W = 1.7e10`) was a proven pass without a certificate. As a second line,
  the engine asks `Proof.beyond_limits()` of what it found and reports "not
  decided" when the certificate would be beyond the work limit or the file
  limit of section 11 (64 MiB), also when it is called without its estimate.
  The file limit is reached only by gate lists of several hundred thousand
  gates; the program text goes first (`Proof.certificate` writes the file
  with qassert's text in place of the caller's, then without a text, and
  `context.sources` says so), and a proof whose gate lists alone do not fit
  is not a decision. The test is a serialisation of the gate lists, and the
  whole certificate is only assembled for it when four times that size is
  near the limit. An undecided claim is "inconclusive" with QA908 and
  `details.engine.name` the engine.
- *Time limits.* A proof engine has no time budget of its own. The core
  `equiv(timeout=)` is the budget of the equivalence checker (QCEC) and of
  nothing else; `auto` and `cross-check` bound a proof by `auto_max_cost`, a
  forced engine by the work limit, which for `interval` at 8 qubits is
  minutes. The wall-clock limit is `run_check(timeout=)`, the path of the
  command line, the MCP server and the pytest helpers: it runs a check in a
  worker process that is killed at the limit (QA903). It used to run small
  inputs (at most 14 qubits and 2000 instructions) in-process, where nothing
  can stop them; with `engine="interval"` or `engine="symbolic"` the size of
  the circuits says little about the run time, so those always go to the
  worker when a timeout is set (`_deadline.WORKER_PROOF_ENGINES`), and so
  does any other engine forced for a proof operation whose own estimate is
  above `INLINE_MAX_PROOF_COST` (`2^24`, about a tenth of a second;
  `_deadline._slow_proof` asks the engine). The price is the start of a
  worker (about a second) for a forced `interval` or `symbolic` check that
  has a timeout.
- *Cross-check*: proof engines are in the pool, after the engines that
  compute the compared object (`select.pool_key`), and only while their
  estimate is within `auto_max_cost`. So a pair that existed is unchanged,
  and where there was a single engine (`stabilizer` for a wide Clifford
  state, `qcec` for a wide equivalence) the partner is a proof engine. A
  proof engine that does not decide is not a member: the next candidate
  takes its place (`cross_check.undecided`). One exception to the order: when
  the engine `auto` chose is a proof engine *and it decided*, it is the first
  member and the strongest candidate independent of it the second
  (`select.choose_pair(lead=)`). At 11 and 12 qubits the pool also holds the
  dense operator, the pair by the order was `qcec` + `statevector`, and the
  proof that `auto` had just found was run and then left out of the result;
  now the pair is `tableau` (or `phasepoly`) + `qcec`, as at every larger
  width. Where no proof engine decides, the pairs are what they are without
  the proof engines (tested with them switched off). Pass against fail is
  QA907 as for any pair. `tableau`, `phasepoly` and `interval` share the lowering and
  `core/_certprove.py` and declare one `implementation`
  (`qassert-certprove`): they are never paired with each other. `symbolic`
  declares `qassert-exact`.

Considered and rejected: (1) a proof engine before the dense engines below 25
qubits (it would trade the diagnoses of the dense path for a stronger
confidence, and `interval` is pure Python: two seconds at 16 qubits and 60
gates against milliseconds); (2) ordering the cross-check pool by guarantee
alone (proof engines would replace the existing partner on every small
circuit and change those results); (3) calling an `interval` decision
`bounded` (see above); (4) one engine `proof` that tries all four methods
(the user could not force a method, and `auto` could not order them by cost).

**Costs** (`estimate`), in dense amplitude updates, fitted to measured run
times (about 4 ns per unit): reading a gate 2000 and an angle 4000; `tableau`
150 + 1.2 per 64-bit word per primitive, 5 per bit of the tableau and 20 per
row and post-selection for states; `phasepoly` 1000 + 2 per word per parity
term and 2500 per monomial of the residue test; `interval` the work of section 23 (72 units per fixed-point amplitude
and gate), times 1.5 and `2^n` columns for an equivalence; `symbolic` the
exact evaluations. Measured: a 16384-qubit Clifford equivalence with 20000
gates 0.6 s, a 16384-qubit CNOT+rz equivalence 1.7 s, a 16-qubit state with
60 gates 2 s, an 8-qubit equivalence with 40 gates 2 s.

**Measured** (`scripts/bench_proof_engines.py`, seed 20261227, the same cases
with qassert 0.3.0 and with the proof engines; QCEC timeout 30 s; 4 cores;
every certificate checked by `qucert`, all `valid`; no verdict differs from
the one known by construction):

| cases | decided before | decided after | proven before / after | time before | time after |
|---|---|---|---|---|---|
| 40 Clifford equivalences, 50 to 1000 qubits, dense random circuits of `h s sdg x y z sx cx cz cy swap` (identity inserted, one `z` appended, another circuit, measured with `s` appended) | 13 (all 8 at 50 qubits, 5 of 8 at 100, none above) | 40 | 0 / 40 | 886 s | 1.5 s |
| 40 CNOT + `rz`/`p`/`cp` equivalences with arbitrary angles, 65 to 1000 qubits (`rz` and its inverse, a global phase, `rz(1e-3)` appended, `cp(0.25)` appended) | 4 (at 65 qubits) | 40 | 0 / 40 | 1169 s | 3.3 s |
| 6 marginal probabilities of 30 qubits of a Clifford circuit, 60 to 1000 qubits | 0 | 6 | 0 / 6 | 0.2 s | 0.4 s |
| 12 checks with arbitrary angles and a certificate asked for: 16-qubit states, 8-qubit equivalences (after: `engine="interval"`) | 12 (`statevector`, no certificate: declined) | 12, each with a certificate | 0 / 12 | 1.4 s | 20.9 s |

The last row is the price of the proof where a dense simulation decides in
milliseconds: about two seconds per check, which is why `auto` does not pay
it unasked.

**Certificates.** `_cert11.prove_state` / `prove_equivalence` return a `Proof`
(verdict, scope, evidence, the gate lists); `Proof.certificate(sources)`
assembles the file. The engine's `ProofOutcome.certificate` is that method,
and the check offers its result to the collector when a certificate was
asked for: `certificate.finish` takes a version 1.1 certificate as it is (no
linking step: it already holds the program text where there is one). So the
evidence is found once. `_cert11.equivalence` / `state`, the path after a
check by another engine, are the same two steps for the one verdict that
engine reported, with the smaller budgets of `EMIT_BUDGET` (for `interval` a
work of `2^28`, for the residue test of a phase-polynomial pass `2^18`
monomials: building a certificate stays a matter of seconds); a declined
`interval` or phase-polynomial proof there says that the engine of that name
takes the claim. The
certificate of a proof engine's decision and the one built after a check by
another engine are the same file when the same evidence type is found
(tested). Fixed-point simulations are remembered while one claim is searched
(`_certprove.remembered_simulations`): the pass test, the fail test and the
two scopes use one simulation per circuit and start vector.

### Rewrite proofs (`zx`; guarantee `proven`)

`engines/proof.py` (`ZXEngine`), `core/_zx.py` (diagrams, translation, rules,
replay), `core/_zxprove.py` (the search), `core/_zxcheck.py` (a reference
checker for the files). The proof method of version 1.2 of the certificate
format ([docs/certificates.md](docs/certificates.md) part III, sections 29 to
37): an equivalence up to a global phase proven by a *derivation*, a sequence
of rewrite steps of the ZX calculus on the diagram of "circuit `a`, then the
inverse of circuit `b`" that ends in bare wires. It covers what the four 1.1
methods do not: exact equivalence of circuits that are wider than 8 qubits
and neither Clifford nor CNOT+phase (a Clifford+T circuit against its
optimised version, Toffoli gates against their decomposition, rotations by
arbitrary angles moved through the circuit).

**Design decisions.**

- *One diagram, built by the checker.* The certificate holds no diagram. The
  checker translates the gate list `a + inverse(b)` (the inverse is the table
  of section 20.4, which part II already had) into a diagram by a fixed
  procedure (section 31), so the only things it trusts are its own
  translation and its own replay. The alternative, two diagrams rewritten to
  a common form, needs a graph comparison under a vertex map at the end; this
  needs a test of `n` edges.
- *Graph-like diagrams only.* Z spiders, Hadamard edges between spiders (a
  simple graph), plain or Hadamard edges at the boundaries. No X spiders, no
  H-boxes, no parallel edges, no self-loops: the translation fuses as it goes
  (one spider per run of diagonal gates on a wire, a pending-Hadamard bit per
  wire, `TOGGLE` for parallel Hadamard edges), so it produces that form
  directly and a derivation does not start with one fusion step per gate.
  Colour change, the Hopf and bialgebra laws and Hadamard cancellation are
  therefore not rules: they are what makes the translation and `FUSE` right,
  used once in the soundness argument.
- *Seven rules.* `id` (identity removal, with the fusion and the removal of
  parallel edges and self-loops it leads to), `lc` (local complementation on
  an interior spider of phase `+-pi/2`), `pivot` (on an edge between interior
  spiders of phase 0 or `pi`), `unfuse` (split a spider in two joined through
  an identity: the one rule that enlarges a diagram, and what lets `lc` and
  `pivot` be stated for interior spiders only and still be used at the
  boundary and on spiders of any phase), `gf` (fusion of two phase gadgets on
  the same spiders), `neg` (a hub of phase `pi` negates its leaf), `copy` (a
  leaf of phase 0 or `pi` is copied through its hub). Each has a condition
  that is tested on the vertices the step names and their neighbours, and an
  effect on the same.
- *Scalars: not tracked; every factor is provably non-zero.* A rule is an
  equation `[D] = c [D']` between linear maps. The checker does not compute
  `c`, so the method proves equality up to a factor, which for unitaries is a
  phase; the claim must have `up_to_global_phase: true`, and a strict or
  measured claim with this evidence is `malformed`. What this needs is that
  no `c` can be zero, for any instance that passes the condition: section
  32.8 derives each `c` from the sum that defines the map (a power of
  `sqrt(2)` times a number of modulus 1, including the degenerate instances),
  and the tests compare every one of them numerically. No rule drops a part
  of a diagram: a spider of phase `pi` without neighbours, whose value is 0,
  satisfies no condition, and the final test asks for no spider at all.
  Tracking the factor exactly (a second quantity through every rule and every
  row of the gate table, with half-angles) would roughly double what a
  checker has to get right, to prove a statement that `tableau` cannot make
  either; it can be added by a minor version without touching 1.2.
- *Phases are exact.* A phase is `r + pi d` with `r`, `d` dyadic rationals
  (`d` modulo 2), the pair of 16.3: a double that is not within 8 ulp of
  `pi m/2^k` is the rational it is. "Phase 0" is `r = 0` and `d = 0`, which
  is exact because pi is irrational. So `rz(0.3)` against `rz(-0.3)` cancels
  and `rz(0.1) rz(0.2)` against `rz(0.3)` does not. Angle values are scaled
  (`-theta/2` on the controls of a controlled `rz`) before they are reduced
  modulo `2 pi`.
- *Vertex numbers by a counter.* Inputs are `0..n-1`, outputs `n..2n-1`, and
  every new vertex (of the translation, in the order of section 31; of
  `unfuse`, two per step) takes the next number. Numbers are never reused,
  so a step that names a removed vertex fails instead of meaning another
  one. `FUSE` keeps the smaller number. Nothing depends on a choice a checker
  could make differently.
- *A broken derivation is `invalid`, and never a verdict.* A step whose
  condition fails is `rewrite_step`, a derivation that does not end in the
  identity is `not_proven`; neither says that the circuits differ. A fail
  claim with this evidence is `malformed`. An unknown rule name is
  `unsupported` (`rewrite_rule`), so that a later version can add rules.

**Soundness.** `valid` is returned when the replay of section 33 ends in the
identity diagram. Then: (1) the translation's diagram has the map `c U_b^-1
U_a` with `c != 0` (31.4: each primitive is a gate up to a unit factor, a run
of diagonal gates on a wire is one spider, a gadget is the hub with its leaf);
(2) every step keeps the map up to a non-zero factor (32.8); (3) the identity
diagram's map is the identity. So `U_b^-1 U_a` is a non-zero multiple of the
identity, and being unitary, a phase times it: the distance of section 8.2 is
exactly 0. With scope `float` the tolerance is reduced by the shift bound
first, as for the other methods. What is *not* proven is the lowering from
the `QuantumCircuit` (the same trust as for the other proof engines,
discharged by the source text for flat OpenQASM 2 programs).

What stands behind (1) and (2) in the tests (`tests/test_zx.py`):

- the translation of every gate of the vocabulary, with 0 to 4 controls and
  open controls, and of random circuits, is compared with `Operator` (the
  diagram is evaluated as a tensor network with numpy, `tests/zxref.py`);
- every rule is applied to random small diagrams (700 diagrams, about 12700
  applications, at least 200 per rule) and the map before is compared with the
  *stated* factor times the map after, so the factors of 32.8 are tested and
  not only "some non-zero factor"; diagrams whose map is zero stay zero;
- `tests/zxspec.py` is a second implementation of sections 30 to 34 written
  from the text of the specification, with other data structures (a
  dictionary of edges, no adjacency sets, nothing of `_zx`). Diagrams after
  the translation (vertex numbers included), after every step, the work, and
  the result for every certificate and every tampered certificate of the
  tests are required to be the same in both. It is not the independent
  checker (same author, same reading of the text), but it found the places
  where the code and the text could drift;
- no pass of the engine on 150 random pairs of small circuits is false
  against `Operator`; a changed gate in either circuit of a certificate never
  leaves the certificate `valid` (60 changes); random sequences of
  *applicable* steps on diagrams of circuits that differ never reach the
  identity.

**The search** (`_zxprove.Search`). Graph-like simplification in the order of
PyZX's `full_reduce`, with qassert's own matching (PyZX is not used, not even
optionally: its simplifiers apply rules in parallel batches and do not log
them, and a trace translated from them would have to be replayed anyway):
`id`, `lc`, `pivot` on interior spiders from a work list until none applies;
`unfuse(v, [], 1)` + `pivot`, which turns the phase of an interior spider
that is not a multiple of `pi/2` into a gadget and removes a neighbour of
phase 0 or `pi`; `unfuse(w, [b], 0)` + `pivot` + `id` for a spider `w` with
one boundary neighbour `b` (the boundary pivot: one vertex fewer); `neg`,
`gf`, `copy` on leaves. Every change goes through the rule methods of
`_zx.Diagram`, which test the condition first, so a step is recorded only if
a checker accepts it, and the finished derivation is replayed from the gate
lists (`_zx.replay`) before it is returned. The search stops at a work limit
(the work of section 34, which it accumulates as it goes), at `2^22` steps,
and at the two limits on the size of a diagram (`2^22` spiders, `2^22`
edges), which the rule methods test before they change anything: the count
of edges is kept by every change (`Diagram.size`), and for `lc` and `pivot`
the number a step would leave is computed from set intersections only when
the bound without them is above the limit, so the limit costs nothing on
the way. It is a heuristic and not complete: when it ends without the
identity nothing is known. It never reports a fail.

**The rule `pp`** (format 1.3, part IV; `Diagram.rule_pp`,
`Search.phase_polynomial`). The seven rules add two phases that are not
multiples of `pi/2` only when they sit on the same set of spiders (`gf`), and
section 37 of the format shows that this cannot prove a *spider nest*: the
15, 31 or 63 gadgets with phases `+-pi/4`, `pi/8`, `pi/16` that a gate with a
phase product of four, five or six wires leaves when it meets itself, which
are the identity only as a polynomial identity. 36 of the 271 cases "a gate
of the vocabulary with 0 to 5 controls against itself" had no derivation for
that reason. Design:

- *The rule is a re-phasing, not a removal.* A step lists leaves of gadgets
  with new phases `pi m/2^k`; its condition is that
  `sum_i (old_i - new_i) * parity(P_i)` is an even multiple of pi for every
  assignment of bits to the spiders, decided by the monomial coefficients of
  section 21.3 (every coefficient an even integer). Removal is the case "new
  phase 0, then `copy`". Re-phasing costs a checker nothing more (the same
  sums, from differences) and covers what removal does not: gadgets that are
  not the identity but more than they need to be. A controlled `iswap`
  against itself needs exactly that: a pivot carries gadgets onto sums of
  spiders, where a controlled `s` on `u + v`, one on `v` and a controlled
  `z` on both are a controlled `s` on `u`; a first version of the search,
  which only looked for the new phases 0 and `pi/2`, closed 30 of the 36
  cases and none of the six with `iswap`.
- *The factor is 1.* Nothing is made or removed, so no scalar and no question
  of a zero. The conditions on the gadgets (hub of phase 0, interior, hubs
  pairwise different and not joined) are what makes the gadgets independent
  factors `e^(i beta parity)`; the one instance that would go wrong without
  them is two spiders that are each other's leaf and hub, which a step naming
  both could turn into the number 0 (`pi/2` and `3 pi/2`).
- *Cost is bounded before it is spent.* The number of sets a step sums over
  can be astronomical (a hub with 100 neighbours and a phase with denominator
  `2^29`). It is a closed formula of degrees and denominators, so the checker
  computes it first, refuses above `2^22` (a limit on memory, like the limits
  on the size of a diagram), charges it as work, and only then enumerates.
  That puts a part of the condition after the work, which no other rule does;
  section 40.4 fixes the order.
- *The search* runs the 1.2 search unchanged first, and goes on with `pp`
  from the diagram where that stopped, within the same work limit. For each
  group of gadgets that share spiders it solves for new phases: a linear
  system modulo `2^(K+1)`, one equation per set of at most `K + 1` spiders,
  one unknown per gadget and one per spider (the phase of a spider enters and
  leaves a step through `unfuse` and `id`). Elimination with the rows packed
  into Python integers, pivots chosen by 2-adic valuation, and the columns
  ordered so that the unknowns that are wanted 0 come last: gadgets on large
  sets, and before all others the gadgets on a spider that the polynomial
  does not depend on. The solution is applied only if it leaves fewer
  gadgets with a phase, or fewer with a phase that is not a multiple of
  `pi/2`. Systems above `2^22` coefficients are not attempted (a tenth of a
  second).
- *Version.* 1.3, with the feature `zx-pp` in `requires` so that a 1.2
  checker stops with `unsupported` (`feature`). A derivation without a `pp`
  step is written as 1.2 and is byte for byte what it was (the examples of
  `docs/examples/v1.2` and the 56 proofs of the benchmark are unchanged).

Tested (`tests/test_zx13.py`): on 1500 random diagrams with gadgets, a step
is accepted exactly when (A) holds and the two polynomials agree on every
assignment (brute force), and every accepted step leaves the numpy tensor of
the diagram unchanged; `tests/zxspec.py` implements sections 40 to 42 from
the text and agrees on every step, work count and refusal. What stays open:
identities that hold only through Hadamard edges between spiders with phases
that are not multiples of `pi/2` (a gate with four or more controls against
Qiskit's decomposition, which for `c4x` is built with relative-phase
Toffolis). The polynomial of a `pp` step is over independent bits, and those
identities are not polynomial identities in them.

Measured for the rule (`scripts/bench_zx.py --vocabulary`, and the benchmark
below run with 0.5.0 and with this version):

- every gate of the vocabulary against itself, with 0 to 5 controls, closed
  and open, angles `pi/8` and in radians: 235 of 271 claims proven with the
  seven rules, 271 of 271 with `pp`. The 36 are `x`, `y`, `z`, `h` with 3 to
  5 controls and `swap`, `iswap` with 2 to 4. One `pp` step each (two for
  `iswap` with 3 or 4 controls), of 15 to 135 entries and 64 to 2618 terms;
  the largest work of a new proof is 22283. The search over all 271 takes
  0.73 s with the seven rules and 0.84 s with `pp`, the 36 new proofs
  included.
- the 56 pairs of the benchmark below: all proven before and after, with the
  same derivations (steps, work and certificate bytes are equal pair by
  pair), in 19.2 s and 19.5 s for the proofs alone. `pp` is not reached by
  any of them. In `auto` the 56 have the same verdicts; one pair (rotation
  layers on 200 qubits) is decided by QCEC in 7 s in two runs of three and
  by `zx` after QCEC's time limit in the third, with either version.
- 250 random claims about a gate with 1 to 5 controls and a random control
  state (against the same with `x` gates around closed controls, against
  Qiskit's decomposition, against itself; 216 of them true): 163 proven
  before, 205 now, none of the 34 false ones. The 11 true ones that are left
  are gates with 4 or 5 controls against Qiskit's decomposition. On the
  other families of that sweep (Clifford+T against rearranged, optimised and
  PyZX-reduced versions, rotation layers, controlled global phases, wide
  circuits; 1500 claims) nothing changed, in result or in time.

**Why the size of a diagram is limited** (section 34, added as a
clarification within 1.2). The work bounds time, not memory: `lc` on a
spider with `k` neighbours makes up to `k (k - 1) / 2` edges, for `k` gates
and a work of `k^2 / 2`. A certificate of 137 kB (4000 `rzz` on one spider of
phase `pi/2`, then `["lc", 5]`) made 8 million edges and took 0.6 GB in both
checkers; one of 1.4 MB would have asked for 800 million within the budget.
With the limit, a step that would leave more than `2^22` edges is refused
before anything is allocated (the 137 kB file: `unsupported` in 0.1 s with
36 MB; a diagram at both limits needs a file of 45 MB and takes 2.3 GB, which
is linear in the file). The
value is the smallest power of two that leaves the benchmark below a wide
margin (its largest diagram has 167601 edges, a 25th); what it costs is
width for dense diagrams: the search leaves about `n^2` edges on `n` qubits
for the circuits of the benchmark, so those are refused from about 2000
qubits on, where the work is still near `10^8`. Raising it later is
compatible (a checker with the old limit answers `unsupported`); lowering it
would not be.

**What the rules cannot prove.** Self-equivalence of `x`, `y`, `z`, `h` with
three or more controls and of `swap`, `iswap` with two or more fails, and
not for want of a better search. "`g`, then `g`" leaves `PHASE(2 pi; Q)` on
four or more wires: `2^m - 1` gadgets with phases `+-pi/2^(m-2)` on
different sets of wires, a spider-nest identity. The rules treat a phase
that is not a multiple of `pi/2` as an atom: they add multiples of `pi/2` to
it, negate it, move it, add two of them (`FUSE`, `gf`), or drop a hub under
a leaf of phase 0 or `pi`. Every rule is sound for all values of the phases
it does not test, so a derivation that added two such phases, or dropped
one, would prove that the map depends on the two only through their sum, or
not on the one. For a diagonal circuit `e^(i f(x))` with `f` the sum of the
phases on the sets of odd parity in `x`, phases on different sets never
enter through a sum alone. So only phases on the same set are ever added,
and 15 phases `+-pi/4` on 15 different sets stay. (Measured: 235 of 271
gate-against-itself pairs over the vocabulary with 0 to 5 controls are
proven; the 36 that are not are exactly this family.) Proving them needs a
rule that the format does not have; that is a matter for a minor version.

**Selection: a last resort.** The engine declares
`Capability(auto_last_resort=True)`, a new capability flag: `auto` does not
consider it at all in a selection (not a candidate, not listed as rejected)
unless the check asks with `Session.select(..., last_resort=True)`. `equiv`
asks at exactly one point: when the result it is about to return is
"inconclusive" in `auto` mode (QCEC timed out or gave no information, or no
engine took the circuits). The selection is saved, `zx` is run with a work
limit of `2^23` (`ZX_AUTO_WORK`; two to three seconds), and either its proven pass
becomes the result or the saved selection and details are put back and the
attempt is recorded in `details.engine.selection.undecided`. The probe
simulations of the QCEC path are reused (`memo`), not repeated.

Why not an ordinary proof-engine candidate: the other four decide quickly or
decline from the gate set; `zx` accepts almost any circuit and may then
search for its whole budget and find nothing. As a candidate of the strategy
`equivalence_proof` it would run before QCEC on every equivalence above 10
qubits, and cost up to a second where QCEC answers in milliseconds. As a last
resort, a check that another engine decides is byte for byte what it was
(tested: the same engine, candidates and summary with and without `zx`), and
only a result that was "inconclusive" can change, to a proven pass. In a
cross-check the pool holds it like every proof engine (after the engines that
compute the compared object); its `implementation` is `qassert-zx`, so it is
the independent partner that `tableau` and `phasepoly` (one implementation)
are not for each other.

**Certificates.** `_cert11` treats `zx-rewrite` as a fifth evidence type,
tried last: `Proof.certificate` writes a version 1.2 file with the feature
`zx-rewrite` in `requires` (29.1), or a version 1.3 file with `zx-pp` as
well when the derivation has a `pp` step (39.1), with the program texts as
for the other types. After a check by another engine a derivation is searched for only when
no 1.1 evidence proves the verdict, with the cap of `auto`; and where a
certificate of version 1.0 or 1.1 exists, it is kept (the path that puts idle
wires back, `link_sources`, calls the fallback without the rewrite method),
because a 1.2 file needs a checker that reads 1.2. `Request(version_1_2=False)`
leaves the method out. `_zxcheck.check` re-decides a 1.2 file from its JSON
(structure, hashes, `requires`, angles, source text, then the replay) and
returns status and reason code as a checker does; it is what the tests and
the examples are checked with until the independent checker reads 1.2, and it
is *not* independent: it shares `_zx` with the prover.

**Costs.** `estimate`: reading the circuits, 12000 per gate (translated for
the search and for the replay) and 100 per unit of work up to the limit of
the mode (`2^23` in `auto` and `cross-check`; the engine's
`auto_max_cost` is `2^30`, four times that of the other proof engines,
because it runs only where the check has no answer; what a search will take
is not known before it is made). Measured: about
0.3 microseconds per unit of work for search and replay together on dense
diagrams (60 qubits, 2400 gates: work `3.6e6`, 1.0 s), more per unit on
sparse ones where the per-step overhead dominates. Local complementation and
pivoting toggle whole neighbourhoods with set operations (`adj[a] ^= others`),
which is 3 times faster than toggling pair by pair.

**Measured** (`scripts/bench_zx.py`, seed 20261227; the same 56 pairs with
qassert 0.4.0 and with the engine `zx`; QCEC time limit 20 s; 4 cores). Every
pair is equal up to a global phase and none is a Clifford or a CNOT+phase
circuit (`tableau` and `phasepoly` decline all): Clifford+T circuits of 12 to
400 qubits and `10 n` gates against (a) themselves rewritten by exact
identities, (b) Qiskit's transpiler at level 3, (c) PyZX `full_reduce` +
`extract_circuit` (12 to 100 qubits); circuits of `ccx`, `cswap`, `ch`, `crz`,
`cp` against their decomposition; layers of `rzz` and `rx` with random angles
against `cx rz cx` and `h rz h`.

| family | cases | decided by 0.4.0 (QCEC, `formal`) | inconclusive in 0.4.0 | of those: proven by `auto` now | proven by `engine="zx"` (all cases) | time 0.4.0 | time `auto` now | time `engine="zx"` | of it: the proof alone |
|---|---|---|---|---|---|---|---|---|---|
| rearranged | 12 | 12 | 0 | - | 12 | 32.1 s | 26.9 s | 27.4 s | 4.9 s |
| Qiskit level 3 | 12 | 12 | 0 | - | 12 | 22.3 s | 19.3 s | 16.8 s | 4.4 s |
| PyZX | 8 | 7 | 1 | 1 | 8 | 47.7 s | 46.6 s | 20.2 s | 4.6 s |
| Toffoli and controlled gates | 12 | 4 | 8 | 8 | 12 | 183.3 s | 184.4 s | 7.8 s | 1.9 s |
| rotations | 12 | 10 | 2 | 2 | 12 | 81.4 s | 75.3 s | 13.9 s | 3.1 s |
| all | 56 | 45 | 11 | 11 | 56 | 366.8 s | 352.5 s | 86.2 s | 18.9 s |

- All 11 pairs that 0.4.0 leaves "inconclusive" (QCEC at its time limit: the
  Toffoli circuits from 50 qubits, the rotation layers at 400, one PyZX pair
  at 100) are proven by `auto` now, 0.05 to 2.3 s after QCEC gives up. With
  the first cap that was tried (`2^20`) it was 8 of 11; the other three need
  a work of 3.2 and 6.9 million, which is why the cap is `2^23`.
- The 45 pairs that 0.4.0 decides have the same verdict from the same engine
  (QCEC) now: 123.7 s before, 103.1 s after, the difference being QCEC's own
  variation. `zx` was not run for any of them.
- `engine="zx"` proves all 56, with a certificate each (all `valid` by
  `_zxcheck`; up to 8841 steps, a work of at most `7.0e6`, files of at most
  0.9 MB; checking one takes at most 1.2 s). The proof itself (lowering,
  search, replay) takes 0.34 s per pair on average and at most 2.2 s; the
  rest of the 86 s is the probe simulation that `equiv` runs next to any
  proof up to 24 qubits (10 s at 20 qubits) and writing the certificate.
- Where it does not help: a pair that is equal only approximately. Qiskit at
  level 3 re-synthesises a long single-qubit run of Clifford+T gates to
  about `1e-12` (20 gates became 610 in one test circuit); that pair has no
  derivation, and `interval` proves it only up to 8 qubits. None of the 12
  Qiskit pairs above was of that kind.

Considered and rejected: (1) PyZX as the search, as an optional extra (see
above; also a dependency for something a few hundred lines do); (2) general
ZX diagrams with a dozen rules (more for a checker to get wrong, nothing
gained for circuits); (3) exact scalars for strict claims (above); (4) `zx`
before QCEC in `auto` (it would make decided checks slower); (5) a diagram or
intermediate diagrams in the certificate (the file would grow by the size of
the diagram per checkpoint, and each would have to be checked against the
replay anyway); (6) an approximate end test ("the identity up to phases
within `atol`") for circuits whose floats do not add up: it needs a distance
bound through every rule, which is the scalar tracking again.

### Selection (`qassert.engines.select`, `Session.select`)

A check describes what it could use as an ordered list of *strategies*, most
informative first; a strategy is one operation on one or more circuits:

| check | strategies, in order |
|---|---|
| `assert_state`, unitary circuit | `exact_state` (`auto`: only for engines that opt in, up to 12 qubits); `statevector`; `stabilizer_state`; `query_state`; `state_proof` (target a named state, a circuit or a probability dict, no layout; `auto` returns to it when the engine it chose did not decide) |
| `assert_state`, dynamic circuit or `clbits=` | `dynamic` |
| `equiv`, unitary circuits | `exact_unitary` (`auto`: only for engines that opt in, up to 6 qubits; `method="qcec"` omits it); `unitary` (`auto`: only up to 10 qubits; `method="qcec"` omits it); `equivalence_proof` (`method="auto"` only); `equivalence` (`method="operator"` omits it) |
| `equiv`, instruments | `dynamic` |
| `trace` | `trajectory`, or `dynamic` for a dynamic circuit |
| `assert_function`, circuit that is not monomial (or an engine was asked for) | `exact_state` (`auto`: only for engines that opt in, up to 12 qubits); `statevector`. One selection, then one simulation per basis input |

Every registered engine that declares a strategy's operation is asked for
`estimate` (summed over the strategy's circuits). A cost makes it a
*candidate*; None, an exception, a non-number or a cost above the budget
(`select.AUTO_BUDGET`, default None: no limit beyond the engines' own) is a
*rejection* with a reason. The budget is `select.AUTO_BUDGET` or, when that is
None, the environment variable `QASSERT_AUTO_BUDGET` (a positive number;
anything else is ignored). A cost above the capability's own `auto_max_cost`
is a rejection for `auto` and `cross-check`, not for a forced engine.

An engine of a proof operation may not decide. The check then calls
`Session.retry(strategies, reason)`: the attempt is recorded
(`details.engine.selection.undecided = [{name, operation, reason}]`) and, for
`auto`, the selection is repeated without the engines recorded so far; a
forced engine has no successor and the check reports "inconclusive" (QA908,
`session.undecided_result`). `Session.select(strategies, only=operation)`
restricts `auto` to the strategies of one operation (used when
`assert_state` returns to `state_proof` after an inconclusive result;
`Session.snapshot` / `restore` put the first selection back when no proof
engine decides either).

- **`engine="auto"`**: the first strategy that has a candidate; within it the
  strongest guarantee; ties by lowest cost; then a built-in engine before any
  other; then by engine name. Later
  strategies are not evaluated. No candidate at all: the check reports
  inconclusive (QA902) exactly as before engines existed, with
  `details.engine.name` null and the rejections listed.

  The strategy order comes first, before the guarantee, deliberately: the
  dense strategies are the ones that carry the diagnoses (fidelity, QA102-106,
  counterexamples, QA202/203), and it keeps every verdict and JSON field what
  it was (dense statevector up to 24 qubits, stabilizer above; dense operators
  up to 10 qubits, QCEC above). Ordering by guarantee alone would send every
  small `equiv` to QCEC (formal > exact) and lose the diagnoses.
- **`engine="<name>"`**: the first strategy the named engine is a candidate
  for (the `auto`-only width limit does not apply). If there is none: verdict
  "error", QA906, with the engine's reason and `data.engines_that_can`. An
  unknown name is QA904. `method=` of `equiv` still restricts the strategies,
  so `method="operator", engine="qcec"` is QA906.
- **`engine="cross-check"`**: see below.

`details.engine`:

```json
{"name": "statevector", "version": "0.1.0", "guarantee": "exact", "operation": "statevector",
 "selection": {"mode": "auto", "requested": "auto",
               "reason": "'statevector' runs 'statevector' with guarantee 'exact'; no other engine supports this input that way",
               "candidates": [{"name": "statevector", "operation": "statevector", "guarantee": "exact", "cost": 32.0}],
               "rejected": [{"name": "...", "operation": "...", "reason": "..."}]}}
```

`selection.undecided` lists the proof engines that ran and did not decide.
`details.proof` (`evidence`, `scope`, `format`, `specification`,
`angle_shift_bound`, and `precision`, `witness`, `symbols`, `grid_points`
where the evidence has them) is present when a proof engine decided.
`name` / `version` / `operation` are null when no engine ran (input error,
nothing supports the input, `cost`, a timeout); `selection.mode` is then
`auto`, `forced`, `cross-check` or `none`. `guarantee` is the guarantee the
verdict rests on; `backed_by` is present when that is not the engine's own
declared one; `error_bound` when a bounded engine reported one;
`cross_check` in cross-check mode. Everything in it is deterministic.

### Cross-check

`engine="cross-check"` first runs the check as `auto` would, but evaluates all
strategies. The candidates are pooled (one per engine) and ordered by
guarantee, then strategy, cost, built-in first and name, with the candidates
of the proof operations after all others (and only those within their
`auto_max_cost`). The pair is the first of the pool
and the next one that is *independent* of it: a different `implementation`.
Both are run (the `auto` run is reused when its engine is one of the two).
A proof engine that does not decide is not a member of the pair: it is
recorded in `cross_check.undecided` and the pair is chosen again without it
(so a cross-check is never less decided than without the proof engines).

| the two verdicts | result |
|---|---|
| pass, pass | pass (the result of the engine `auto` would use, plus the record) |
| fail, fail | fail (likewise) |
| pass, fail | **error**, QA907, both results in `findings[0].data.results` |
| equal, both inconclusive or both error | that result |
| anything else (one engine did not decide) | inconclusive, QA908 |
| only one independent engine supports the input | inconclusive, QA908, with that engine's own verdict in the message |
| rejected before any engine ran | the error as usual |

`details.engine.cross_check = {engines: [{name, version, guarantee, operation,
verdict, confidence, summary}, ...], agree, status}` with `status` one of
`run`, `disagreement`, `incomplete`, `single_engine`, `not_run`.

With the built-in engines the pairs are: `statevector` + `stabilizer`
(`assert_state` on a Clifford circuit of at most 24 qubits with a stabilizer
or probability target) and `statevector` + `qcec` (`equiv` up to 12 qubits).
Dynamic circuits and `trace` have a single engine. With the bundled adapters:
`statevector` + `aer` for `assert_state` up to 24 qubits and for `trace`
(`aer` is exact, so it precedes `stabilizer`), `statevector` + `mps`
(bounded) without Aer for non-Clifford circuits, and still `qcec` +
`statevector` for `equiv` (formal comes first). With `exact` enabled (the
default installation) and a circuit in its gate set and within its limits,
`exact` (proven) is the strongest candidate: `assert_state` pairs
`statevector` + `exact` and reports the `statevector` result as before
(`auto`'s engine; same verdict, same confidence `exact`, the partner in the
record is `exact` instead of `stabilizer` / `aer` / `mps`), and `equiv` pairs
`exact` + `qcec` and reports the `exact` result (confidence `proven` instead
of `exact`). The exact engine's float tripwire uses the dense kernel, but its
verdict does not. Caveat: the QCEC method's
exact post-checks (probe inputs; the dense decision up to 12 qubits when QCEC
says "not equivalent") use the built-in dense kernel whatever engine was
selected, so in an `equiv` cross-check the QCEC side is independent for its
"equivalent" answers and only partly for its fails. The same holds for any
other equivalence engine; its results carry `details.equivalence_outcome`
(and `equivalence_outcome_measured`, `equivalence_outcome_loose_tolerance`)
and summaries that name it ("(engine 'x')"), while the QCEC engine keeps
`details.qcec_*` and "(QCEC)". With the proof engines the pairs above are
unchanged, and two cases that had a single engine have a pair: `stabilizer` +
`tableau` for `assert_state` on a Clifford circuit above 24 qubits (when
`mps` is not there to be the partner), and `tableau` or `phasepoly` + `qcec`
for `equiv` above 12 qubits (`auto`'s engine there is the proof engine, so
its result is the one reported).

### Registry and plugins (`qassert.engines.registry`)

`register(engine, *, replace=False)`, `unregister(name)`, `get(name)`,
`available(details=False)`, `names()`, `refresh()`.

- Built-ins are known by name at import and instantiated on first use;
  importing `qassert.engines` imports neither qiskit nor numpy nor mqt.
- Third-party engines: entry-point group `qassert.engines`, read once, lazily
  (first `available()` / `get()` of a non-built-in / engine selection). An
  entry point resolves to an `Engine` instance, an `Engine` subclass or a
  zero-argument factory. A plugin that fails to import, raises, exits, does
  not pass `base.validate`, or uses a name that is taken, is skipped and listed
  by `available(details=True)` as `{name, source, status: "error", error}`.
  It never affects a check. `QASSERT_ENGINE_PLUGINS=0` disables discovery;
  `QASSERT_DISABLE_ENGINES=a,b` skips the named plugins (not loaded, not
  reported; built-ins cannot be disabled). The test suite runs with
  `aer,mps,exact,tableau,phasepoly,interval,symbolic` disabled except in the
  adapters' and the proof engines' own tests, so it pins the behaviour of the
  built-in engines.
- Built-in names and `auto` / `cross-check` cannot be registered or replaced.
- Third-party engines run behind a proxy: an exception in an operation (other
  than `EngineUnsupported`), or a result that cannot be right, becomes verdict
  "error" with QA906: a statevector / unitary of the wrong shape or with
  non-finite entries; a statevector from |0...0> whose norm (a unitary whose
  column norms) differs from 1 by more than its error bound plus 1e-9 (the
  comparison up to a global phase measures the part of the state orthogonal to
  the target, which is zero for the zero vector); trajectory items that are
  not `(prepared.ops[i], statevector)` in order, one per operation; an
  `equivalence` result that is not an `EquivalenceOutcome`. Exceptions of
  built-in engines propagate as before (programming errors).
- An installed plugin takes part in `auto` like any engine: one that declares
  a stronger guarantee, or the same guarantee at lower cost, is selected. Its
  guarantee is its author's promise (see the plugin contract).

### Plugin contract

A third-party engine must:

1. subclass `Engine`, set `name`, `version`, `implementation`, `capabilities`,
   and implement `estimate` and the method of every declared operation
   (`base.validate(engine) == []`);
2. declare for each operation a guarantee it can actually back: `exact` only
   for an exact algorithm whose floating-point error is far below any `atol` a
   user would pass; `bounded` when the result is approximate, returning
   `Bounded(value, error_bound)` with a rigorous bound; `formal` only for a
   decision procedure; `proven` only for exact arithmetic, returned as an
   `ExactArray` from `exact_state` / `exact_unitary`, with every float that
   had to be read as an exact number listed in `interpretations`, or for a
   `ProofOutcome` of `state_proof` / `equivalence_proof` that says pass or
   fail only for what the engine proved in exact arithmetic about the
   check's criterion at the given `atol` (and `None` otherwise);
   `heuristic` otherwise;
3. follow Qiskit conventions: little-endian statevectors, gate matrix bit `j`
   on `qubits[j]`, global phase included in `statevector` / `unitary`;
4. be deterministic (fixed seeds, no dependence on thread timing) and free of
   side effects; `estimate` cheap and never raising;
5. return None from `estimate`, or raise `EngineUnsupported`, for inputs it
   cannot handle; never return a guess;
6. for `equivalence`: return within about `timeout`, never raise, and report
   anything short of a decision as a non-decisive criterion;
7. use a distinct `implementation` only if it shares no simulation code with
   another engine of a different `implementation`.

## Lint

`qassert lint` (CLI), `qassert_lint` (MCP), `qassert.lint.lint_source` /
`lint_paths` and `assert_lint_ok` (pytest) find uses of Qiskit APIs that were
removed or changed, in Python source and notebooks. Unlike every other check
it does not take a circuit, and it is the only one that reads user *programs*
without running them. Rules, versions and sources: `docs/lint-rules.md`
(a test keeps it in step with `lint/rules.py`).

**No execution, ever.** Source text is parsed with `compile(..., PyCF_ONLY_AST)`
and analysed as a tree. Nothing is imported, no bytecode is produced, no
`__pycache__` is written. `lint_source` (and so the MCP tool) touches no file:
`filename` is a label. `lint_paths` reads the files it is given, and with
`fix=True` writes back those that change. (Contrast: `qassert state file.py`
runs the file, as documented.)

**Why a rule table and not "import it and see".** Importing would run the
code, would only find what the *installed* Qiskit lacks, and would stop at the
first error. A table answers for any target version, reports everything at
once, and can say what to write instead. The price is recall: the linter knows
a list of drift, not Qiskit's API. That limit is stated in every front end.

### Analysis (`lint/_analysis.py`)

One `Module` per source: the scope tree (module, functions, classes,
comprehensions) with every binding of every name, built in one pass. Three
queries, all flow-insensitive and all answering "unknown" (None) unless the
source settles the matter:

- `resolve(expr)`: the dotted name an expression refers to *through imports*.
  `qk.QuantumCircuit` after `import qiskit as qk` is `qiskit.QuantumCircuit`.
  A name resolves only if **every** binding of it in its scope is an import of
  the same dotted name, so a function called `execute`, or `Aer = None` in an
  `except` branch, ends the resolution. With exactly one `from x import *` a
  name that is bound nowhere in the file and is not a builtin resolves to
  `x.name`.
- `kind(expr)`: what a value certainly is, from a small closed set (`circuit`,
  `sampler_v2`, `estimator_v2`, the jobs and results that follow from them,
  `runtime_service`, `ibm_backend`, `pass_manager`). Constructors are recognised
  by resolved name; a name has a kind iff all its bindings (assignments,
  annotated parameters) have that same kind; `self.attr` is followed within its
  class; methods known to return a circuit carry the kind on. A binding that
  refers to itself (`qc = qc.compose(x)`) neither proves nor disproves.
- `origin(expr)`: the expression a name was assigned from, when it has exactly
  one plain assignment. Used to follow `result = job.result()` back to the
  `run([...])` call and its pubs.

Flow-insensitivity is deliberate: it cannot say "at this line `qc` is a
circuit", only "`qc` is a circuit everywhere", which is the condition under
which a report is certain.

### Rules (`lint/rules.py`)

A `Rule` is data: `id` (`QL001` ...), `name`, `package`, `deprecated_in`,
`removed_in` (or `since` + fixed `severity` for semantic rules, `retired_on`
for a retired service), `sources` (URLs of the release notes / migration guide
it was verified against), `fix` (the concrete suggestion), `autofix` (what
`--fix` rewrites, if anything), `precision` and `precision_note`, `detection`.
Detection is a handful of checkers that yield `Match` objects:

| checker | rules | fires on |
|---|---|---|
| names | QL001-QL013, QL019-QL021, QL032-QL035, QL037-QL039, QL050, QL056 | an import, or an attribute chain / star-imported name, that resolves to a removed module or object (longest dotted prefix in the `NAMES` table). `from removed.module import a, b` is one finding; an import that fired silences the uses of that name |
| circuit methods | QL014-QL018, QL033 | a removed method called on a value of kind `circuit` (`info`, without fix, on an unproven receiver for the few names nothing else has, in a file that imports qiskit and no other circuit framework) |
| conditions | QL030, QL031 | `.c_if(...)`; `.operation.condition` / `.condition_bits` |
| keywords | QL036, QL053, QL054 | removed keyword arguments of a callee that resolves to `transpile`, `generate_preset_pass_manager`, `QiskitRuntimeService`, the runtime primitives |
| runtime | QL051, QL052, QL055 | `.run` on a backend that came from a `QiskitRuntimeService`; `.get_backend` on the service; the literal name of a retired cloud simulator |
| V2 primitives | QL070, QL071 | V1 attributes on a V2 result; V1-style `run(...)` on a V2 primitive |
| registers | QL072, QL073 | `measure_all()` on a circuit whose constructor certainly created classical bits that nothing else uses; `result[i].data.<name>` when the classical registers of pub `i` are known and `<name>` is not one of them |
| in-place | QL074, QL075 | a circuit-returning method called as a statement; the None of an in-place method used as a value |

The register rules need the registers of a circuit *name*: one assignment from
`QuantumCircuit(...)` with literal sizes or named `ClassicalRegister`s,
followed through `transpile`, `pass_manager.run`, `copy`, `decompose`,
`assign_parameters`; `measure_all()` adds `meas`. The facts are dropped
("unknown", no report) as soon as the name is passed to a function defined in
the file, aliased, or has `add_register` / `measure_active` /
`remove_final_measurements` called on it.

### Targets, severities, verdict (`lint/_engine.py`)

Each package with version-dependent rules has a target version (`qiskit`:
option, else installed, else `LATEST_QISKIT`; `qiskit-ibm-runtime`,
`qiskit-ibm-provider`: option, else installed, else "latest"). For a match with
versions (D deprecated, R removed) and target T: `T >= R` -> `error`;
`D <= T < R` -> `warning`; else no finding. Semantic rules have a fixed
severity and a first version. Versions are compared as `(major, minor, patch)`
of the leading digits; pre-1.0 versions are the `qiskit` package's.

Verdict of a run over several documents, in this order:

1. `error` for a bad option (unknown rule, malformed version; QA904), or when
   nothing could be linted (every input unreadable / not Python);
2. `fail` when a rule finding has severity `>= fail_on` (default `warning`;
   `never` disables this);
3. `inconclusive` when some document or notebook cell could not be parsed
   (QA904 for a file, QL900 for a cell) and nothing failed;
4. `pass`.

`confidence` is always `none`. The scale (see "Guarantee scale") describes
what backs a statement about a circuit; a lint verdict is a statement about
which rules fired. Reporting `exact` would invite reading a lint pass as
"this program is correct".

Findings are `LintFinding` objects with the JSON shape of `Finding` (`code`,
`title`, `severity`, `message`, `hint`, `location`, `data`). They are a class
of their own so that `result.CODES` (the QA codes of the circuit checks, also
served as `qassert://codes`) stays what it is; the lint rules are listed by
`qassert lint --list-rules`. Input problems use the existing QA904.

### Autofix

A fix is a list of text edits attached to a match. Only two kinds exist:
renaming an attribute or keyword token in place, and replacing one import
statement by one or two import statements. A rewrite is offered only when the
change is documented as a drop-in replacement (table in `docs/lint-rules.md`)
and the code is proven to refer to the thing (resolved import, proven
receiver). Applying: edits of findings that do not overlap are applied in one
round, the text is linted again, and so on until no fix is left; a round whose
result does not parse at least as well as its input is discarded. The parse is
syntax only (no bytecode), so a rule must not offer edits that the compiler
would reject later: a call with both `session=` and `backend=` gets no rename,
since two `mode=` keywords parse but do not compile. Unchanged
text is preserved byte for byte (edits are by position; line endings are kept).

Considered and rejected: rewriting `x.c_if(c, v)` to a `with qc.if_test` block
(the same behaviour, but a different instruction in the circuit, so not
"equivalent" for code that inspects `qc.data`; the rewritten text is in the
hint instead); `qc.qasm()` -> `qasm2.dumps(qc)` (needs an import and the old
method had formatting arguments); `Sampler` -> `StatevectorSampler` (the result
type changes).

### Notebooks (`lint/_notebook.py`)

A notebook is one program, so its code cells are concatenated in document
order and analysed as one module; positions are mapped back to `(cell, line in
cell)`. A cell that parses as Python is taken as is. Otherwise line magics and
shell escapes are replaced by `pass` on the same line (line numbers stay), a
cell magic that still runs Python (`%%time` ...) loses its first line, and a
cell of another language (`%%bash`) is left out. A cell that still does not
parse is reported as QL900 and left out, which makes the verdict at best
`inconclusive`. Top-level `await` is allowed. Notebooks whose kernel language
is not Python are skipped. Outputs are never read. For SARIF, which must point
into the `.ipynb` file itself, a small JSON scanner records the file line of
every element of `cells[i].source`.

### Output

Text, JSON (the CheckResult) and SARIF 2.1.0 (`lint/sarif.py`): one run, all
rules in `tool.driver.rules` (stable `ruleIndex`), `level` error / warning /
note, `columnKind: unicodeCodePoints`, `partialFingerprints` that do not depend
on line numbers, QA904 input problems as `toolExecutionNotifications`. The
tests validate the output against the OASIS schema
(`tests/data/sarif-schema-2.1.0.json`).

## Determinism

Simulation is exact (statevector, operator, branch enumeration over measurement
outcomes; in exact arithmetic with the `exact` engine) or formally checked (QCEC). Engine selection is deterministic (fixed
strategy order, guarantee, cost, built-in first, name) and recorded in `details.engine`. No sampling of outcomes: measurements are never drawn
at random, every outcome is followed; the probe inputs `equiv` simulates after QCEC are a fixed, seeded list
and each is simulated exactly; likewise the fixed input list `assert_function` falls back to above
`max_basis_states` inputs, which can fail but never pass. `seed` fixes transpiler randomness in `cost`. Same
input, same JSON output (one caveat: QCEC runs its checkers in parallel, so the
informational `details.qcec_outcome` can vary for differences near its tolerance).

## JSON result shape

See `result.py`. Every result has: `tool`, `qassert_version`, `verdict`
(pass|fail|inconclusive|error), `confidence`
(proven|formal|exact|bounded|heuristic|none; see "Engines"),
`summary` (one line), `metrics` (dict of numbers), `findings` (list), `details`
(tool-specific, JSON-serialisable; always contains `engine`). Complex numbers are `[re, im]`. Floats rounded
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
| QA209 | Parameterised circuits are not equivalent at a concrete binding (`data.counterexample`); the ordinary findings at that binding follow |
| QA210 | Equivalence for all parameter values is not proven (inconclusive): `data.reason`, `data.samples` |
| QA301 | Trace stopped early at an unsupported construct |
| QA401 | Cost budget exceeded |
| QA402 | A `t_count` / `t_depth` budget cannot be decided: within the budget, but the circuit is not Clifford+T (inconclusive) |
| QA501 | Function mismatch: wrong output for some basis input (counterexamples: input, expected, observed), an output that is right but not certain, or a phase oracle with signs on the wrong inputs |
| QA502 | Input or borrowed qubits not preserved; a phase oracle that is not diagonal |
| QA503 | Work qubits (ancillas, listed or implicit) not returned to \|0> |
| QA504 | Input-dependent phase: every basis output is right, the phases are not one common phase |
| QA505 | Bit-flip oracle right when the output register starts in \|0>, wrong for other values of it |
| QA506 | The function is implemented with the opposite bit order of a register, or with two registers exchanged (verified) |
| QA507 | The function is implemented up to a constant: inverted output bits, a constant added to a result register, an input off by one (verified) |
| QA508 | Differs from the oracle only by a global phase (error with `up_to_global_phase=False`, info on a pass) |
| QA509 | Too many inputs: a fixed sample was simulated without finding a counterexample (inconclusive, confidence heuristic) |
| QA901 | Unsupported circuit feature (e.g. input variables, an operation without a unitary or a definition) |
| QA902 | Too large for exact checking |
| QA903 | Checker timed out or returned no information |
| QA904 | Invalid input (could not parse circuit or target, width mismatch, etc.) |
| QA905 | A while_loop was still running with non-negligible probability at the iteration bound |
| QA906 | Engine cannot handle this input: a forced engine does not support it (data lists the engines that can), or a third-party engine raised / returned nonsense |
| QA907 | Engines disagree: a cross-check got "pass" from one engine and "fail" from the other (both results in data), or the exact-arithmetic decision and the floating-point comparison of the same exact result disagree away from `atol`; a bug in qassert or an engine |
| QA908 | Engine result cannot decide the check: the verdict rule turned a pass/fail into "inconclusive" (heuristic result, insufficient error bound), a forced proof engine did not decide the claim, or a cross-check could not be completed |

The lint rules have their own codes, `QL001` ... (`docs/lint-rules.md`, `qassert lint --list-rules`).
