# qassert

[![CI](https://github.com/cB-Sigma/qassert/actions/workflows/ci.yml/badge.svg)](https://github.com/cB-Sigma/qassert/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/qassert)](https://pypi.org/project/qassert/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25701956.svg)](https://doi.org/10.5281/zenodo.25701956)

Deterministic checks for quantum circuits, built for AI coding agents and CI.

When an agent writes quantum code, it needs a reliable oracle to tell it whether
the circuit is right. qassert is that oracle. It uses exact statevector and
operator simulation, exact enumeration of measurement outcomes for dynamic
circuits, and formal equivalence checking through
[MQT QCEC](https://github.com/cda-tum/mqt-qcec). **It makes no AI or LLM calls.**
The same input always gives the same JSON output.

It answers five questions:

| Check | Question | CLI | MCP tool |
|---|---|---|---|
| state | Does this circuit prepare the state I intended? | `qassert state` | `assert_state` |
| equivalence | Does my rewritten / optimised / transpiled circuit still implement the same unitary (or, with measurements and feed-forward, the same instrument)? | `qassert equiv` | `check_equivalence` |
| trace | What is the state after each gate, and where does it go wrong? | `qassert trace` | `trace_circuit` |
| cost | How many gates and how much depth after transpiling to a hardware-like target? | `qassert cost` | `circuit_cost` |
| function | Does this oracle, adder or comparator compute the classical function I intended, for every input, with clean ancillas and no input-dependent phase? | `qassert function` | `assert_function` |

Another command works on Python source instead of a circuit: `qassert lint`
(MCP tool `qassert_lint`) finds Qiskit APIs that were removed or changed
(`execute`, `qiskit.Aer`, `qc.cnot`, `c_if`, V1 primitives ...) without running
the code. See [Lint](#lint-qiskit-api-drift).

On a failure, qassert tries to diagnose common bugs. These include qubit-order
(endianness) mistakes, phase-only errors, a single missing or extra single-qubit
gate, and permuted wires. Each diagnosis comes as a coded finding with a hint.

Dynamic circuits are supported: mid-circuit measurement, reset, `if`/`else`,
`switch`, `while` and `for` loops and classical expressions (teleportation,
repeat-until-success, error-correction rounds). Every measurement outcome is
followed exactly; nothing is sampled. See [Dynamic circuits](#dynamic-circuits).

## Install

```bash
pip install qassert            # library, CLI, pytest plugin
pip install "qassert[mcp]"     # plus the MCP server
pip install "qassert[aer]"     # plus Qiskit Aer as an engine (see Engines)
pip install "qassert[cirq]"    # accept cirq.Circuit input (see Cirq and PennyLane input)
pip install "qassert[pennylane]"  # accept PennyLane tapes, QNodes and quantum functions
```

Requires Python >= 3.11.5 (tested on 3.11–3.13 on Linux in CI, and on macOS with
Python 3.12 in a separate weekly workflow, `.github/workflows/macos.yml`), Qiskit 2.x,
mqt.qcec 3.x and `qiskit_qasm3_import` (the OpenQASM 3 parser, installed
automatically). One package is optional:

- `qiskit-ibm-runtime` lets `cost` use IBM fake backends such as `FakeSherbrooke`.

## Circuit input

Every front end (CLI, MCP, pytest helpers) accepts circuits as:

- **OpenQASM 2** text or `.qasm`/`.qasm2` files, parsed by `qiskit.qasm2` with the
  legacy `qelib1.inc` gate set (so `qiskit.qasm2.dumps` output round-trips).
- **OpenQASM 3** text or `.qasm3` files (detected by the `OPENQASM 3` header),
  parsed by `qiskit.qasm3.loads`. `include "stdgates.inc";`, `gate` definitions,
  `ctrl @` / `inv @` modifiers, `U(...)`, measurements (`c = measure q;`), `reset`,
  `if`/`else`, `while` and `for` work, and `qiskit.qasm3.dumps` output round-trips
  for these. Includes other than `stdgates.inc` are read from the `.qasm3` file's
  directory. Qiskit's importer does not support every OpenQASM 3 feature (for
  example subroutines, `int` declarations (which `qiskit.qasm3.dumps` emits for
  `switch`), conditions other than `bit`, `!bit`, `bit == true/false` and
  `register == integer`, or gates outside `stdgates.inc` such as `sxdg`): those
  come back as an input error (QA904).
- On the CLI and in pytest also a `QuantumCircuit`, or a Python file (see below).
- In Python (and in `.py` files) also a `cirq.Circuit` or a PennyLane tape / QNode,
  converted exactly to Qiskit; see [Cirq and PennyLane input](#cirq-and-pennylane-input).

When file access is disabled (always, in the MCP server), only `qelib1.inc` and
`stdgates.inc` may be included, so program text cannot make qassert read files.

### Cirq and PennyLane input

With the `cirq` / `pennylane` extras installed, every check (`assert_state`,
`equiv`, `trace`, `cost`, `assert_function`, a circuit `target`, `run_check`, the pytest helpers,
`qassert.io.load_circuit`) accepts a `cirq.Circuit`, a PennyLane
`QuantumScript` / tape, or a QNode that takes no arguments, and converts it with
`qassert.convert`. Call the converters yourself to choose the qubit order or to
pass arguments:

```python
from qassert.convert import from_cirq, from_pennylane

qc = from_cirq(circuit)                                   # qiskit qubit i = i-th sorted Cirq qubit
qc = from_cirq(circuit, qubit_order=[q2, q0, q1])        # explicit order (may list idle qubits)
qc = from_pennylane(qnode, args=(0.3,))                   # QNode / tape / quantum function
qc = from_pennylane(qfunc, wires=["a", "b"], big_endian=True)
qassert.assert_state(from_cirq(circuit, big_endian=True), cirq.final_state_vector(circuit))
```

- **Exact, including global phase.** Every gate becomes Qiskit gates with
  exactly its matrix, global phase included (`cirq.X**t` is
  `exp(i pi t/2) RX(pi t)`; PennyLane's `GlobalPhase(phi)` is `exp(-i phi)`).
  Every converted operation on at most 10 qubits is compared with
  `cirq.unitary` / `qml.matrix` before it is used; a mismatch is refused, never
  passed on.
- **Angles.** A Cirq exponent `t` becomes the angle `math.pi * t`; for exponents
  `m/2^k` (`0.25`, `-0.5`, `0.375`, ...) that is the float `pi m/2^k` that the
  `exact` engine recognises, so converted Clifford+T circuits can be `proven`.
  Whole and half turns become named gates (`Z**0.25` -> `t`, `X**0.5` -> `sx`,
  `CNOT` -> `cx`). Radians (`cirq.rx(0.3)`, PennyLane parameters) are kept as
  given.
- **Qubit order.** qassert stays little-endian (Qiskit qubit `i` is bit `i` of a
  state-vector index). Qiskit qubit `i` is the `i`-th Cirq qubit in
  `cirq.QubitOrder.DEFAULT` order (`LineQubit(0) < LineQubit(1)`, `GridQubit`
  row-major, `NamedQubit` by name), or of `qubit_order=`; for PennyLane the
  `i`-th wire of `wires=`, else the device's wires (QNode), else the tape's
  wires (sorted if all integers, else in order of first use). Cirq's
  `final_state_vector` and PennyLane's `qml.state()` are big-endian (the first
  qubit is the most significant bit): pass `big_endian=True` to reverse the
  mapping so the Qiskit statevector equals theirs, or give targets in Qiskit
  order. Only qubits the circuit uses are included unless the order lists
  more. `qc.metadata["qassert_conversion"]` records the order.
- **Measurements.** A Cirq measurement key becomes a classical register (bit `j`
  = the key's `j`-th qubit; registers in order of first measurement);
  `invert_mask` flips the recorded bit only. Classically controlled operations
  (`KeyCondition`, `SympyCondition`) and `qml.cond` (any expression of
  measurement values) become exact `if_test` blocks. `qml.measure` gives
  one-bit registers `m0, m1, ...` (`reset=True` adds a reset). Terminal
  `qml.probs` / `qml.sample` / `qml.counts` on wires add final measurements
  (register `meas`; `measurements=False` leaves them out); `qml.state`,
  `qml.expval` and others do not change the circuit.
- **Refused (QA901), never guessed:** noise channels and other non-unitary
  operations, unresolved symbols (resolve them first), measurement confusion
  maps, a Cirq key measured twice, qudits, sum-of-products or multi-valued
  controls, conditions on more than 10 classical bits, PennyLane
  post-selection, broadcast (batched) parameters, `StatePrep` / `BasisState`
  on a wire that is already in use, and an operation on more than 10 qubits
  that has no direct Qiskit equivalent. A missing library is an input error
  (QA904) that names the extra to install.

The MCP server only accepts OpenQASM text, so these inputs are for the Python
API, `.py` files on the CLI and pytest. Gate tables:
[DESIGN.md](DESIGN.md#cirq-and-pennylane-conversion-convertpy).

## CLI

A `CIRCUIT` argument can be any of these:

- OpenQASM 2 or 3 text
- a `.qasm`, `.qasm2` or `.qasm3` file
- a Python file, as `file.py` or `file.py:NAME`
- `-` to read from stdin

For a `.py` file, qassert uses the single module-level `QuantumCircuit` (or
`cirq.Circuit`, PennyLane tape or QNode), or else a zero-argument `build()` or
`circuit()` function returning one, or a zero-argument PennyLane quantum function
(the operations it records). **Loading a `.py` file runs it.**

```bash
qassert state bell.qasm --target bell
qassert state circuit.py:qc --target '{"00": 0.5, "11": 0.5}'
qassert state prep.qasm --target '[0.7071, 0, 0, 0.7071]' --qubits 0,1
qassert state bell.qasm3 --target bell --timeout 60
qassert state transpiled.py:qc --target ghz --no-apply-layout
qassert equiv original.qasm optimised.qasm --method auto --timeout 30
qassert equiv measured_a.qasm3 measured_b.qasm3 --compare measured
qassert trace bell.qasm --top-k 4
qassert state teleport.qasm3 --target '[0.6, 0.8]' --qubits 2          # every measurement outcome must give the state
qassert state teleport.qasm3 --target '{"0": 0.5, "1": 0.5}' --clbits 0  # distribution of classical bit 0
qassert equiv protocol.qasm3 swap02.qasm3 --input-qubits 0 --output-qubits 2 --output-clbits none
qassert trace teleport.qasm3 --max-branches 4
qassert cost circuit.qasm --backend generic-heavyhex --opt-level 2 --seed 0 --max-2q 40 --max-depth 120
qassert cost toffoli.qasm --max-t-count 7 --max-t-depth 4              # T budgets, on the circuit as given
qassert equiv ansatz.qasm3 ansatz_opt.qasm3                              # unbound parameters: for ALL values
qassert equiv ansatz.qasm3 ansatz_opt.qasm3 --bindings '{"theta": 0.3, "phi": "pi/4"}'
qassert state ansatz.qasm3 --target bell --bindings '[{"theta": "pi/2"}, {"theta": "5*pi/2"}]'
qassert backends      # backend names accepted by cost
qassert codes         # finding codes
```

Classical functions and oracles (see [assert_function](#assert_function)):

```bash
# bit-flip oracle |x>|y> -> |x>|y XOR f(x)>, checked for every x and every y
qassert function oracle.qasm --expr 'x == 5' --inputs 0-2 --outputs 3
qassert function xor.qasm --truth-table '{"00": 0, "01": 1, "10": 1, "11": 0}' --inputs 0-1 --outputs 2
qassert function oracle.qasm --truth-table tt.json --inputs 0-2 --outputs 3 --ancillas 4,5   # tt.json: [0,0,0,0,0,1,0,0]
# phase oracle |x> -> (-1)^f(x) |x>
qassert function grover_oracle.qasm --kind phase --expr 'x == 5' --inputs 0-2
# in-place adder on registers a and b (b one qubit wider: it takes the carry), any width
qassert function adder.qasm --kind permutation --expr '(a, (a + b) % 32)' --inputs a=1-4 --inputs b=5-9
# |x>|0> -> |x>|f(x)> with leftover work qubits allowed
qassert function square.qasm --kind compute --expr '(x * x) % 16' --inputs 0-3 --outputs 4-7 --garbage 8-11
```

In the dynamic-circuit examples, `teleport.qasm3` prepares `0.6|0> + 0.8|1>` on
qubit 0 and teleports it to qubit 2; `protocol.qasm3` is the same program
without the preparation line, so its input on qubit 0 is arbitrary;
`swap02.qasm3` is a single `swap q[0], q[2];`:

```
OPENQASM 3.0;
include "stdgates.inc";
bit[2] c;
qubit[3] q;
ry(1.8545904360032244) q[0];   // 2*atan(4/3): 0.6|0> + 0.8|1>  (left out in protocol.qasm3)
h q[1];
cx q[1], q[2];
cx q[0], q[1];
h q[0];
c[0] = measure q[0];
c[1] = measure q[1];
if (c[1]) { x q[2]; }
if (c[0]) { z q[2]; }
```

**Transpiler layouts** only exist on `QuantumCircuit` objects (Python API,
`.py` files, pytest helpers). OpenQASM text has no layout, so a transpiled
circuit written out as OpenQASM is checked on the physical qubits written in
it, and `--no-apply-layout` / `apply_layout` change nothing for it. Use a `.py`
file (as `transpiled.py:qc` above) to check a transpiled circuit against the
original qubits.

- **Output.** `--format json|text`. The default is `json` when stdout is not a
  terminal, and `text` when it is. In JSON mode, every run prints exactly one
  JSON document. Usage errors print one too.
- **Exit codes.** `0` pass, `1` fail, `2` inconclusive, `3` error (invalid input
  or internal error). With `--certificate` only: `4` when the check reached
  pass or fail but no certificate was written (see below).
- **`--certificate PATH`** (`state`, `equiv`, `function`): write a proof certificate of the
  verdict to `PATH`; see [Proof certificates](#proof-certificates). Without
  `--engine` it selects the engine `exact`, the only one whose verdicts have
  certificates. A `proven` pass or fail writes the file and exits `0` or `1` as
  usual. A pass or fail that is not `proven` (another engine, a rounded float
  target, a criterion the exact engine could not decide) writes nothing, prints
  the reason on stderr and in `details.certificate`, and exits `4`. An existing
  file at `PATH` is left as it was, with a warning on stderr that it is not a
  certificate of this run. A certificate is written to a temporary file and
  moved into place, so `PATH` never holds half of one. `inconclusive` and
  `error` keep `2` and `3`.
- **`--no-certificate-source`** (with `--certificate`): a certificate of the
  exact engine carries the program text of each circuit by default (a format
  1.1 file; see *the source program* under
  [Proof certificates](#proof-certificates)); this flag leaves the text out,
  so the file stays version 1.0 for a 1.0 checker. `--certificate-source` is
  accepted for compatibility and does nothing (it is the default).
- **`--timeout SECONDS`** (`state`, `equiv`, `trace`, `cost`): wall-clock limit.
  A check that runs longer is stopped; the verdict is `inconclusive` with QA903
  (exit code 2). Default: no limit. For `equiv`, QCEC gets slightly less than the
  limit (otherwise its own default of 30 s applies).
- **`state --no-apply-layout`**: for a transpiled circuit that carries a layout,
  compare the physical qubits as they are instead of undoing the layout first.
- **`trace --no-apply-layout`**: report a transpiled circuit's own (physical)
  qubits. **`trace --max-branches N`**: measurement branches listed per step of
  a dynamic circuit (default 8).
- **`equiv --compare auto|unitary|measured`**: what has to match: the full
  unitary, or only the measured behaviour of circuits that end in measurements.
  Omitted, the check's default (`auto`) applies.
- **`state --clbits 0,1`**: compare a probability target with the distribution
  of these classical bits (the first is the rightmost character of a key).
  **`state --average-outcomes`**: for a dynamic circuit, only the state averaged
  over the measurement outcomes has to match (`per_outcome=False`).
- **`equiv --input-qubits`, `--output-qubits`, `--output-clbits`**: what an
  instrument comparison covers (comma-separated indices; `none` for an empty
  list). See [Dynamic circuits](#dynamic-circuits).

These options are only passed to the check when given. If the installed check
does not support one of them, the result is an input error (exit 3) that says
so.

### Targets (`--target`)

- **A named state:** `zero`, `one`, `plus`, `minus` (product states), `ghz`, `w`,
  each sized to the circuit or to `--qubits`; and the two-qubit Bell states
  `bell` (= `phi+`), `phi-`, `psi+`, `psi-`. The list is defined once, in
  `qassert.core.states.NAMED_STATES`.
- **A JSON list of 2**n amplitudes.** Each amplitude is a number, an `[re, im]`
  pair, or a string such as `"0.7071+0.7071j"`.
- **A JSON dict mapping bitstrings to probabilities.** Only probabilities are
  compared: basis-state probabilities of the qubits for a circuit without
  classical control, the distribution of the classical bits for a dynamic
  circuit or with `--clbits` (see [Checks](#checks)).
- **A `.json` file** holding any of the above.
- **A circuit**, given in any form `CIRCUIT` accepts. Its output state is the
  target.

**Bit ordering follows Qiskit (little-endian).** Qubit 0 is the rightmost
character of a bitstring and the least significant bit of a statevector index.

**Normalisation.** The input layer (`qassert.io.load_target`) checks the format,
the length (2**n), that values are finite, and that they are not all zero. It
does **not** renormalise. `assert_state` decides: a target whose norm (or
probability sum) is off from 1 only by decimal rounding of its entries
(e.g. `0.7071`) is renormalised, and the result carries an info finding (QA107,
"Target renormalised") with the original norm. Anything further off is an input
error (QA904). See [Checks](#checks) for the exact rule.

## MCP server (for agents)

`qassert-mcp` runs an MCP server over stdio. It has these tools:

- `assert_state`
- `check_equivalence`
- `trace_circuit`
- `circuit_cost`
- `qassert_lint` (Python source or notebook text, not a circuit; see [Lint](#lint-qiskit-api-drift))
- `assert_function` (oracles, adders, comparators: a truth table or an
  expression, checked on every basis input)
- `qassert_info` (conventions, finding codes, backend names)

It also has a resource, `qassert://codes`.

`assert_state` and `check_equivalence` take `certificate: true` and then return
the [proof certificate](#proof-certificates) inline, as the member `certificate`
of the result (and select the engine `exact` unless `engine` is given).
`details.certificate` says whether one was emitted and, if not, why.
A certificate of the engine `exact` carries the program text by default;
`certificate_source: false` leaves it out (a version 1.0 certificate).

Every tool takes **OpenQASM 2 or 3 text**. The server never accepts file paths or
Python files, and only `qelib1.inc` / `stdgates.inc` may be included, so an agent
cannot use it to make the server run code or read files. Every tool returns the
result JSON below. Bad input comes back as `verdict: "error"` and does not crash
the server.

Tool arguments:

| Tool | Arguments (required in bold) |
|---|---|
| `assert_state` | **`circuit`**, **`target`**, `atol` (1e-6), `qubits`, `up_to_global_phase` (true), `apply_layout`, `per_outcome`, `clbits`, `timeout` |
| `check_equivalence` | **`circuit_a`**, **`circuit_b`**, `up_to_global_phase` (true), `method` (`auto`\|`operator`\|`qcec`), `compare` (`auto`\|`unitary`\|`measured`), `input_qubits`, `output_qubits`, `output_clbits`, `timeout` |
| `trace_circuit` | **`circuit`**, `top_k` (4), `max_qubits` (16), `apply_layout`, `max_branches`, `timeout` |
| `circuit_cost` | **`circuit`**, `backend`, `optimization_level` (2), `seed` (0), `max_two_qubit_gates`, `max_depth`, `max_t_count`, `max_t_depth`, `synthesis_epsilon`, `timeout` |
| `qassert_info` | none |

Every check tool also takes `bindings` (parameter values, see
[Parameterised circuits](#parameterised-circuits)).

- **`timeout`** (seconds) is a wall-clock limit per call. The default is 60 s,
  or the value of the `QASSERT_MCP_TIMEOUT` environment variable of the server
  process. A check that runs longer is stopped and returns `inconclusive` with
  QA903; the finding says which limit was hit and how to raise it. For
  `check_equivalence`, QCEC gets slightly less than the limit.
- **`apply_layout`**, **`compare`**, **`per_outcome`**, **`clbits`**,
  **`input_qubits`**, **`output_qubits`**, **`output_clbits`** and
  **`max_branches`** are passed to the check only when given, so the server
  works with checks that predate them (they then return an input error naming
  the argument).
- OpenQASM text carries no transpiler layout, so `apply_layout` has no effect
  on circuits given to the server (see [CLI](#cli)).

Claude Code:

```bash
claude mcp add qassert -- qassert-mcp
```

Generic `mcpServers` config:

```json
{
  "mcpServers": {
    "qassert": {
      "command": "qassert-mcp",
      "args": []
    }
  }
}
```

From Qiskit, get the text with `qiskit.qasm3.dumps(circuit)` or
`qiskit.qasm2.dumps(circuit)`.

To change the default limit:

```json
{
  "mcpServers": {
    "qassert": {"command": "qassert-mcp", "env": {"QASSERT_MCP_TIMEOUT": "300"}}
  }
}
```

## pytest

The pytest plugin is registered automatically when qassert is installed.

```python
from qiskit import QuantumCircuit
from qassert.pytest_plugin import assert_state_ok, assert_equiv_ok, assert_function_ok

def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def test_bell_state():
    assert_state_ok(bell(), "bell")

def test_optimiser_preserves_unitary():
    assert_equiv_ok(bell(), my_optimiser(bell()))

def test_grover_oracle():
    assert_function_ok(grover_oracle(), lambda x: x == 5, inputs=[0, 1, 2], kind="phase")

def test_with_fixture(qassert):
    qassert.assert_cost_ok(bell(), budget={"two_qubit_gates": 1}, backend="generic-line")
    result = qassert.state(bell(), "bell")   # returns the CheckResult, no assert
```

On failure, the helpers raise `AssertionError` with the verdict, the findings and
their hints. They treat `inconclusive` as a failure unless you pass
`allow_inconclusive=True`.

**Time limits.** Every helper (`assert_state_ok`, `assert_equiv_ok`,
`assert_function_ok`, `assert_cost_ok`, and the fixture's `state`, `equiv`,
`function`, `trace`, `cost`) takes
`timeout=` in seconds (`None` = no limit). The default comes from the ini option
or the command line, and is no limit if neither is set:

```ini
# pytest.ini / [tool.pytest.ini_options]
qassert_timeout = 120
```

```bash
pytest --qassert-timeout 120     # overrides the ini option; 0 = no limit
```

A check that exceeds the limit is `inconclusive` (QA903), so the assertion fails
unless `allow_inconclusive=True`. In `assert_equiv_ok`, `timeout` is the
wall-clock limit (QCEC gets slightly less); `qcec_timeout=` sets QCEC's own limit.

## Library and time limits

```python
from qassert import run_check
from qassert.io import load_circuit, load_target

qc = load_circuit("prep.qasm3")
result = run_check("assert_state", qc, load_target("ghz"), timeout=60)
if result.verdict == "inconclusive":
    print(result.findings[0].message)   # QA903: which limit, and how to raise it
```

`run_check(name, *args, timeout=None, **kwargs)` runs a core check (`"assert_state"`,
`"equiv"`, `"trace"` or `"cost"`) with the given arguments and returns its
`CheckResult`. Keyword arguments are passed to the check unchanged, so every
option listed under [Checks](#checks) works here. The plain functions
(`qassert.assert_state`, …) have no time limit.

- With a `timeout`, the check runs in a separate worker process (a fresh
  `python -m qassert._deadline`, not `fork`, so it behaves the same on Linux and
  macOS). At the limit the worker and its process group are killed and reaped,
  and the result is verdict `inconclusive`, confidence `none`, finding QA903.
- Small inputs run in-process even with a `timeout`, because they finish faster
  than a worker starts (about 0.4 s): at most 14 qubits and 2,000 instructions in
  total (`inline_max_qubits`, `inline_max_ops`). Not so with a proof engine
  asked for by name whose run time the size of the circuits does not bound:
  `engine="interval"` and `engine="symbolic"` always run in the worker when a
  `timeout` is set, and so does any proof engine whose estimate is above
  `2**24`.
- Inputs are pickled to the worker. A circuit that cannot be pickled (for example
  a gate class defined inside a function) is sent as OpenQASM 3 with its global
  phase. If neither works (an unpicklable gate in a circuit with a layout, or in
  one whose qubits or classical bits are not all in registers, which OpenQASM
  would renumber), the check runs in-process without the limit and
  `details.timeout_enforced` is `false`.
- Exact statevector checks double in cost with each qubit: a 22-qubit check takes
  about a minute.

## Result JSON

```json
{
  "tool": "assert_state",
  "qassert_version": "0.6.0",
  "verdict": "fail",
  "confidence": "exact",
  "summary": "one line",
  "metrics": {"fidelity": 0.5, "num_qubits": 2},
  "findings": [
    {"code": "QA102", "title": "Matches after qubit permutation", "severity": "error",
     "message": "...", "hint": "...", "data": {}}
  ],
  "details": {}
}
```

- **`verdict`**: `pass`, `fail`, `inconclusive` or `error`. Never treat
  `inconclusive` as a pass. It means the checker could not decide, for example
  because the circuit is too large or the check timed out.
- **`confidence`**, strongest first:
  - `proven`: decided in exact arithmetic, no floating point (the `exact` engine; `details.exact`
    lists the float angles that were read as multiples of pi/2^k), or by a proof engine (`tableau`,
    `phasepoly`, `interval`, `symbolic`, `zx`; `details.proof` names the evidence)
  - `formal`: from a decision procedure (QCEC)
  - `exact`: from exact simulation in floating point
  - `bounded`: from an approximate engine with a rigorous error bound (the `mps` engine; see
    [Engines](#engines))
  - `heuristic`
  - `none`
- **`details.engine`**: which engine did the work (`name`, `version`,
  `guarantee`, `operation`) and why it was selected (`selection`). Every check
  takes `engine="auto"` (default), an engine name (`statevector`,
  `stabilizer`, `qcec`, `branch`, `aer`, `mps`, `exact`, `tableau`, `phasepoly`,
  `interval`, `symbolic`, `zx`, or a plugin) or
  `engine="cross-check"`; see [Engines](#engines).
- **Numbers**: complex numbers are `[re, im]`, and floats are rounded to 10
  decimal places.
- **`certificate`** (only when one was asked for and emitted): the proof
  certificate, see [Proof certificates](#proof-certificates).
  `details.certificate` then says `{"emitted": true, "sha256", "scope",
  "source_text"}` (and `path` when it was written to a file; `version` and
  `evidence` for a 1.1 or 1.2 certificate; `source_not_linked`, circuit name to
  reason, when a circuit has no program text), or `{"emitted": false,
  "reason"}`.

## Checks

What each check decides, its options and its limits. Bit ordering is Qiskit's
everywhere: qubit 0 (classical bit 0) is the rightmost character of a bitstring.

### assert_state

`assert_state(circuit, target, *, atol=1e-6, up_to_global_phase=True, qubits=None, apply_layout=True, per_outcome=None, clbits=None)`

The circuit is simulated exactly from |0…0> and compared with the target. Final
measurements and barriers are removed first (QA103, info). This section is
about circuits without mid-circuit measurement or classical control; for those,
and for `per_outcome` and `clbits`, see [Dynamic circuits](#dynamic-circuits).

- **Pass criterion.**
  - Statevector, named state or circuit target on all qubits: trace distance
    `sqrt(1 - |<target|actual>|^2) <= atol`. With `up_to_global_phase=False`:
    `||actual - target||_2 <= atol`.
  - Same targets with `qubits=[...]`: trace distance between the reduced density
    matrix of those qubits and the target `<= atol`. `qubits[0]` is qubit 0 of
    the target.
  - Probability dict: total-variation distance `<= atol`.
- **Target normalisation.** A norm (or probability sum) within
  `max(atol, 1e-9)` of 1 is renormalised silently. A larger deviation is
  accepted only when renormalising changes no entry by more than 5e-5 (entries
  typed to about 4 decimals, such as `0.7071`); the result then carries QA107
  (info) with the original norm. Anything else is an input error (QA904).
- **Transpiled circuits** (`apply_layout=True`, the default). A circuit with a
  transpiler layout is mapped back to the original circuit's qubits (initial
  layout, then the routing permutation); `qubits=`, the target and all findings
  use the original qubit numbers. Transpiler ancillas are left out of the
  compared state and must end in |0> (leakage amplitude `<= atol`), otherwise
  the check fails with QA108. A transpiled *target* circuit is mapped back the
  same way. `apply_layout=False` compares the physical qubits as they are.
- **Diagnoses on fail.** QA101 lists the basis states that differ most. Then,
  when they apply: QA102 (the state matches after reversing or permuting the
  compared qubits; all permutations up to 8 qubits, 6 for reduced states),
  QA104 (global phase only, with `up_to_global_phase=False`), QA105
  (probabilities match, relative phases differ), QA106 (one X/Y/Z/H/S/Sdg/T/Tdg
  on one qubit at the end, or one H/X at the start, repairs it; up to 12
  qubits).
- **Limits.** Exact statevector simulation up to 24 qubits. Reduced states
  (`qubits=`) on at most 10 qubits. Above 24 qubits only Clifford circuits with
  stabilizer targets (a Clifford target circuit, `zero`, `one`, `plus`,
  `minus`, `bell`, `ghz`, or a probability dict on at most 16 qubits) are
  checked, by stabilizer simulation, and only with `up_to_global_phase=True`.
  Everything else at that size is `inconclusive` (QA902).

### equiv

`equiv(a, b, *, up_to_global_phase=True, method="auto", timeout=30.0, atol=1e-8, compare="auto", input_qubits=None, output_qubits=None, output_clbits=None)`

For circuits made of gates and final measurements (dynamic circuits, and
calls with `input_qubits` / `output_qubits` / `output_clbits`, are compared as
instruments: see [Dynamic circuits](#dynamic-circuits)). Final measurements are
removed and their qubit-to-classical-bit maps recorded, transpiler layouts are
undone, and the narrower circuit is padded with idle qubits (which the other
circuit must leave unchanged).

- **What is compared (`compare`).**
  - `"unitary"`: the unitaries, up to one global phase.
  - `"measured"`: the circuits as measured in the computational basis:
    `U_b = D U_a` for a diagonal unitary `D`, i.e. the same outcome distribution
    on every input state. Transpilers that drop diagonal gates in front of
    measurements preserve this but not the unitary.
  - `"auto"` (default): `"measured"` when both circuits end in final
    measurements of every non-ancilla qubit, otherwise `"unitary"`.
- **Measurement maps.** When both circuits have final measurements, the maps
  `{classical bit: qubit}` must be equal; otherwise the verdict is `fail` with
  QA205, whatever the unitaries are. When only one circuit has measurements
  they are ignored (QA103).
- **Tolerance.** The distance between the circuits is an operator norm: the
  largest distance between the two output states over all input states.
  Unitary: `d = min_theta ||U_b - e^{i theta} U_a||` (without the minimum when
  `up_to_global_phase=False`); measured: `d = ||U_b - D U_a||` with the best-fit
  diagonal `D`. The circuits are equivalent iff `d <= atol`. An extra
  `rz(eps)` anywhere gives `d = 2 sin(eps/4)` at every width.
- **Methods.** `"operator"`: dense unitaries, decided exactly, up to 12 qubits.
  `"qcec"`: MQT QCEC with its tolerances set from `atol`, followed by an exact
  simulation of both circuits on a fixed set of inputs (up to 24 qubits); a
  simulated difference above `atol` is a `fail` whatever QCEC reported.
  `"auto"`: operator up to 10 qubits, QCEC above. `timeout` bounds each QCEC
  run and nothing else (for a wall-clock limit on the whole check, a proof
  engine included, see [Library and time limits](#library-and-time-limits)). Confidence is `exact` for results decided by simulation and `formal` for
  results that rest on QCEC.
- **Findings.** QA201 (not equivalent, with a counterexample input), QA202
  (equal after permuting qubits, up to 8 qubits), QA203 (equal up to one
  single-qubit gate at the start or end, up to 10 qubits), QA204 (differ by a
  global phase only), QA205 (measurement maps differ), QA206 (differ only by a
  diagonal phase before measurement: info on a measured pass, diagnosis on a
  unitary fail).
- **Limits.** With `atol < 5e-8`, QCEC's ZX checker can accept a phase
  difference below 5e-8 that none of the simulated inputs exposes. QCEC results
  near its tolerance, timeouts and "no information" are `inconclusive`
  (QA902/QA903), never a pass. Circuits with a user-defined gate that is named
  like a standard gate (`s`, `cx`, ...) are not given to QCEC, which identifies
  gates by name: above the operator limit they are `inconclusive` (QA902).

### trace

`trace(circuit, *, max_qubits=16, top_k=4, apply_layout=True, max_branches=8)`

The exact state after every instruction (`details.steps`): the `top_k` most
probable basis states, each qubit's P(1), purity and Bloch vector, and the
pairs of qubits whose joint state is not a product state (computed up to 10
qubits). Final measurements are ignored. The verdict is `pass` unless the
input is invalid or too large (`inconclusive`, QA902, above
`min(max_qubits, 24)` traced qubits; idle qubits of a wide circuit are left
out).

- **Transpiled circuits** (`apply_layout=True`, the default): qubit numbers
  are those of the original circuit. A physical qubit is reported as the
  original qubit the layout placed on it, and untouched ancillas are left out.
  If routing left the qubits permuted, a last step (`gate:
  "layout_permutation"`) shows the final state with that permutation undone;
  before it, a routing SWAP moves states between wires like any other gate.

### cost

`cost(circuit, *, backend=None, optimization_level=2, seed=0, budget=None,
bindings=None, synthesis_epsilon=None)`: see [Cost backends](#cost-backends).
Fails with QA401 when a budget is exceeded.

#### T-count and T-depth

`cost` also reports the non-Clifford cost of the circuit **as given**
(`metrics.t_count`, `t_depth`, `rotation_count`,
`parameterized_rotation_count`; everything in `details.t.before`) and of the
transpiled circuit (`metrics.*_after`, `details.t.after`). Nothing is
optimised or resynthesised: the numbers are exact counts of one documented
expansion, and so upper bounds on the minimum T-count of the unitary.

- **Expansion.** Every gate that is not a leaf is replaced by its Qiskit
  definition, recursively (`ccx`, `ccz`, `cswap`: 7 T; `cs`, `csdg`, `csx`: 3 T;
  `ch`: 2 T; a `to_gate()` gate: its body). Leaves are the Clifford gates
  `id x y z h s sdg sx sxdg cx cy cz swap iswap ecr dcx`, `t`/`tdg`, the
  rotations `p u1 rz rx ry rzz rxx ryy rzx`, and `u`/`u2`/`u3` read as
  `rz(phi) ry(theta) rz(lam)`. A gate is recognised by its class, not its name.
- **What is a T.** `t`, `tdg`, and any rotation by an odd multiple of pi/4 (it
  is one T up to Clifford gates). A rotation by a multiple of pi/2 is Clifford.
  Angles are read with the exact rule of the `exact` engine (a float within
  8 units in the last place of `pi*m/4`); there is no other tolerance.
- **Rotations.** A rotation by any other angle (`rz(0.3)`, also `rz(pi/8)`,
  which has no exact Clifford+T implementation without ancillas) is counted
  in `rotation_count` and never in `t_count`; a rotation by an unbound
  parameter in `parameterized_rotation_count`. `clifford_plus_t` is true when
  there are none of either and no unknown gate. `synthesis_epsilon=1e-10`
  adds `details.t.before.synthesis_estimate`: `3*log2(1/epsilon)` T gates per
  rotation, marked `"exact": false`. It is an estimate and never enters a
  metric or a verdict.
- **T-depth.** The largest number of T gates on a path of the circuit's DAG
  (gates in the order given, no commutation). Clifford gates, measurements
  and non-T rotations add no layer but still order the T gates on the qubits
  they touch. `non_clifford_depth` counts rotations as layers too.
- **Transpiled circuit.** `details.t.after` applies the same rules to the
  transpiler's output. The transpiler merges rotations in floating point, so
  an angle can end up a few ulps too far from `pi/4` to be read as it; it is
  then reported as a rotation, not as a T.
- **Unknown gates** (no definition, control flow): `t_count` and `t_depth` are
  `null`; `t_count_lower_bound` / `t_depth_lower_bound` hold the count without
  them.
- **Budgets** `t_count` and `t_depth` (`--max-t-count`, `--max-t-depth`;
  `max_t_count`, `max_t_depth` in MCP) are judged on the circuit as given, not
  the transpiled one: `fail` (QA401) when the T gates that are there exceed the
  budget; `pass` only when the circuit is Clifford+T and within it;
  `inconclusive` (QA402) when it is within the budget but has other
  rotations, unbound parameters or unknown gates.

### Parameterised circuits

Circuits with unbound parameters (Qiskit `Parameter`s; OpenQASM 3
`input float theta;`) are checked in two ways.

**At given values.** `assert_state`, `equiv`, `trace` and `cost` take
`bindings=` (CLI `--bindings JSON-or-file`, MCP `bindings`):

- one dict `{name: value}`: the ordinary check on the bound circuit(s);
  `details.bindings` records the values.
- a list of dicts: one check per dict and an aggregate verdict: `error` if any
  binding errors, else `fail` if any fails, else `pass` only if all pass, else
  `inconclusive`. The confidence of a pass is the weakest among the bindings.
  `details.results` holds each result, `details.aggregate` the tally.

The pytest helpers pass `bindings=` through (`assert_equiv_ok(a, b,
bindings={...})`). A value is a number or a string such as `"pi/4"`, `"-3*pi/8"`. Every
parameter must be given and every name must exist (QA904 otherwise). In
`equiv`, parameters of the two circuits with the same name are the same
parameter. Without `bindings`, `assert_state`, `trace` and a `cost` T budget
do not guess values: QA904 (or QA402 for the budget).

**For all values.** `equiv(a, b)` on circuits with unbound parameters and no
`bindings` asks whether `equiv(a(theta), b(theta))` passes for every real
value of the parameters:

- `fail`: a concrete binding where the ordinary check fails. QA209 carries
  it (`data.counterexample.bindings`, and `bindings_repr` with the exact
  floats), followed by the ordinary diagnosis at that binding.
- `pass`: only with a proof, confidence `proven`. `details.symbolic` records
  the grid, the criterion and how constants were read, and `details.proof`
  names the method (`"evidence": "symbolic"`), as for every result that a
  proof decided. `details.engine.name` is `exact`, the engine that evaluated
  the grid (`symbolic` with `engine="symbolic"`).
- `inconclusive` (QA210) otherwise, with the reason and the sampled bindings.
  Agreement at sampled values is evidence, never a pass.

The proof: when every parameter-dependent angle is an affine function of
the parameters with rational coefficients (`a + b`, `2*a - b/3 + pi/2`),
in the gates `rz rx ry rzz p u1 r u u2 u3`, their controlled versions, a
global phase, or gates defined by those, every matrix entry of both circuits
is a trigonometric polynomial in each parameter. "Equal", "equal up to a
global phase" (all 2x2 minors of the pair vanish, so the phase may depend on
the parameters) and "equal as measured circuits" are then polynomial
identities of known degree, and such an identity holds everywhere iff it
holds on a grid with enough points per parameter. qassert picks grid points
at which every angle is a multiple of pi/2^k, evaluates both unitaries there
in exact arithmetic (the `exact` engine's kernel) and decides exactly. The
number of evaluations is the product over the parameters of (degree + 1):
`rz(a) rz(b)` against `rz(a + b)` takes 9. Limits: 4096 grid points, 7 qubits,
and constants must be multiples of pi/2^k. Non-affine angles (`a*b`,
`sin(a)`), dynamic circuits and anything over the limits are `inconclusive`
unless a sampled binding fails. The proof is about the circuits with their
angles as exact expressions: integers and `a/3` are exact; a float is read
as `pi*m/2^k` (the exact engine's rule), or as `p/q` / `pi*p/q` with
`q <= 64` when it is the double for that number (Qiskit stores `(4*a)/3` as
`1.3333333333333333*a`), else as the binary fraction it is.
`details.symbolic.floats_read_as` lists every such reading. DESIGN.md has
the statement and the degree bounds.

```python
from qiskit.circuit import Parameter
a, b = Parameter("a"), Parameter("b")
qc1 = QuantumCircuit(1); qc1.rz(a, 0); qc1.rz(b, 0)
qc2 = QuantumCircuit(1); qc2.rz(a + b, 0)
qassert.equiv(qc1, qc2)                               # pass, confidence "proven"
qassert.equiv(qc1, qc2, bindings={"a": 0.3, "b": "pi/4"})   # pass at these values
qassert.assert_state(qc1, "zero", bindings=[{"a": 0.1, "b": 0.2}, {"a": 1, "b": 2}])
```

### assert_function

`assert_function(circuit, function, *, inputs, outputs=None, kind="xor",
ancillas=None, borrowed=None, garbage=None, bit_order="little", atol=1e-8,
up_to_global_phase=True, method="auto", max_basis_states=None,
apply_layout=True, engine="auto", certificate=False)`

Checks that a circuit implements a classical function as an oracle. This is
where generated circuits most often go wrong: a Grover oracle that marks the
bit-reversed value, an adder that leaves a carry in a work qubit, a
"Toffoli" that is only right up to phases.

```python
from qassert import assert_function

assert_function(oracle, lambda x: x == 5, inputs=[0, 1, 2], outputs=[3])              # bit-flip oracle
assert_function(oracle, "x == 5", inputs=[0, 1, 2], kind="phase")                     # phase oracle
assert_function(adder, lambda a, b: (a, (a + b) % 32), kind="permutation",
                inputs={"a": [1, 2, 3, 4], "b": [5, 6, 7, 8, 9]})                     # in place
assert_function(circ, {"00": 0, "01": 1, "10": 1, "11": 0}, inputs="x", outputs="y")  # truth table, registers by name
```

| `kind` | The circuit must map | for |
|---|---|---|
| `"xor"` (default) | `\|x>\|y> -> \|x>\|y XOR f(x)>` | every `x` **and every `y`** |
| `"compute"` | `\|x>\|0> -> \|x>\|f(x)>` | every `x` (the output register starts in \|0>) |
| `"permutation"` | `\|x> -> \|f(x)>` on the input qubits | every `x` (`f` must be injective) |
| `"phase"` | `\|x> -> (-1)^f(x) \|x>` | every `x` |

- **The function** is a Python callable (one integer per input register; a
  tuple for several result registers), a truth table (`{x: f(x)}` or a list
  whose entry `x` is `f(x)`) or an expression string over the register names
  (`"(a + b) % 16"`, `"x[0] ^ x[1]"`, `"popcount(x) >= 2"`; integers only,
  evaluated by qassert's own evaluator, never by `eval`). In a table, text is
  either exactly as many binary digits as the register has qubits (`"011"`,
  most significant first) or a decimal number (`"3"`). `None` (JSON `null`)
  marks a **don't-care** input, which is left out of the check. A value that
  does not fit its register is an error, never truncated: write `% 16`.
- **Qubits by role.** `inputs` / `outputs`: one register (`[0, 1, 2]`), several
  (`[[0, 1], [2, 3]]`, `{"a": [0, 1], "b": [2, 3]}`) or names of the circuit's
  registers. The first listed qubit is the least significant bit
  (`bit_order="big"` reverses that, for all registers or per name).
  `ancillas` start in |0> and must end in |0>; `borrowed` qubits may start in
  any state and must be returned unchanged (the check covers every value of
  them); `garbage` qubits start in |0> and are not checked afterwards. Every
  qubit without a role is an ancilla.
- **Phases count.** The pass criterion is the operator-norm distance between
  the circuit and the oracle on the whole input subspace,
  `min_theta ||W - e^{i theta} V|| <= atol`: the largest error over every
  *superposition* of inputs. A circuit that is right on each basis state but
  attaches a phase that depends on `x` (a relative-phase Toffoli that is not
  uncomputed, a stray CZ or T) fails with QA504: inside an algorithm it is a
  different unitary. One global phase is ignored
  (`up_to_global_phase=False`: not even that); for a phase oracle the global
  phase -1 is the oracle of `1 - f`, which passes with a QA508 note. With
  `garbage` qubits no phases are compared (the garbage is entangled with the
  input) and the summary says so.
- **How it is checked.** Every basis input is simulated; nothing is taken on
  trust from a subset.
  - Circuits made of classical reversible gates (X, CX, CCX, MCX with any
    controls, SWAP, CSWAP, any gate whose matrix is a permutation) and phase
    gates (Z, S, T, P, CZ, CP, RZ, MCPhase, ...) are simulated **on
    bitstrings**, all inputs at once: exact, and independent of the width. A
    40-qubit circuit with 2 million inputs takes a few seconds
    (`details.method: "bitstring"`, confidence `exact`).
  - Any other circuit (H-MCX-H, a Toffoli decomposed into Clifford+T, a
    transpiled circuit) is simulated from every basis input by an engine, up
    to 24 active qubits and a work budget (`details.method: "statevector"`).
    With `engine="exact"` the decision is repeated in exact arithmetic and
    the result is `proven`.
  - Above `max_basis_states` inputs (default 2**24; e.g. an in-place 20-bit
    adder has 2**40) a fixed list of inputs is simulated instead: register
    corners and boundaries, single bits, then seeded random ones. A
    counterexample found there is a definite **fail**. Finding none is
    **inconclusive** (QA509, confidence `heuristic`), never a pass: check a
    smaller instance of the same construction exhaustively.
- **Findings on a fail**, each with concrete counterexamples (input, expected,
  observed output with its probability): QA501 wrong output, QA502 input
  qubits changed, QA503 work qubits not returned to |0>, QA504
  input-dependent phase, QA505 right for `y = 0` but not a XOR for other `y`,
  QA506 right with the opposite bit order or with two registers exchanged,
  QA507 right up to a constant (an inverted output bit, an off-by-one in the
  result or in the input), QA508 only the global phase differs. QA505-QA507
  are verified: each names a function for which the same circuit passes the
  full check.
- `certificate=`: a [proof certificate](#proof-certificates) exists for a
  `proven` result of kind `"xor"` or `"phase"` when no qubit has to start in
  |0> (no ancillas). It certifies the equivalence of the circuit with a
  reference circuit that spells out the truth table (one multi-controlled X or
  Z per input), which is what the certificate format can express;
  `details.certificate` gives the truth table and the reason when there is
  none.
- Final measurements are ignored (QA103). Mid-circuit measurement, reset and
  classical control are not allowed (QA901): an oracle has to be unitary.
  `atol` is at most 0.5.

### Dynamic circuits

A circuit is dynamic when it has a measurement that is not final, a reset of a
qubit after a gate has acted on it, classical control flow or classical
assignments (also inside custom instructions). For `equiv`, any reset counts.
A measurement is *final* when nothing afterwards touches its qubit and no
control-flow or classical operation follows it.

**Simulation.** Every measurement splits the simulation into its two outcomes
with their Born probabilities, so the result is the exact set of branches
(classical bits, quantum state, probability). Supported: `measure`, `reset`,
`initialize`, `if_test`/`if_else`, `switch`, `while_loop`, `for_loop`, `box`,
`break`/`continue`, `store`, and conditions on classical bits, registers and
`expr` expressions with Bool/Uint/Float variables (unsigned arithmetic wraps to
the type's width).

**assert_state.**

- State targets: the state *averaged over the outcomes* must be within trace
  distance `atol` of the target, and by default (`per_outcome=True`) so must
  the state of *every outcome* with probability above `atol**2`. Outcomes that
  fail are listed in QA109, each with the single-qubit gate that would repair
  it when there is one (a missing or wrong conditional correction).
  `per_outcome=False` (CLI `--average-outcomes`) only requires the average,
  which is a much weaker test: an average within `atol` only guarantees that an
  outcome of probability `p` is within about `sqrt(atol / p)` of the target
  (two equally likely outcomes left in `ry(±0.002)|0>` instead of `|0>` are
  each at trace distance 1e-3, yet their average is at distance 1e-6). `details.outcomes` lists probability, fidelity and trace
  distance per outcome. `up_to_global_phase` has no effect here.
- Probability dict with `qubits=`: basis-state probabilities of those qubits,
  averaged over the outcomes.
- Probability dict over classical bits: with `clbits=[...]` (any circuit), or
  for a dict target without `qubits=` on a dynamic circuit that has classical
  bits (then all of them). Compared: the joint distribution of the classical
  bits at the end of the circuit, final measurements included: what `counts`
  converges to. Keys have classical bit 0 rightmost (`clbits[0]` rightmost with
  `clbits=`); spaces are ignored, so Qiskit counts keys such as `"1 01"` work
  when the classical registers do not overlap. A mismatch is QA110; QA102 is
  added when reversing or permuting the classical bits (up to 6) explains it.
  Note the difference from circuits without classical control, where a dict
  target without `clbits=` is about qubits.

**equiv.** Dynamic circuits (and any call with `input_qubits`, `output_qubits`
or `output_clbits`) are compared as quantum instruments: the same outcome
probabilities and the same post-measurement states for every input state. All
measurements are performed, final ones included.

- `input_qubits`: qubits whose input is arbitrary (default all); the others
  start in |0>. `output_qubits`: qubits whose output state is compared (default
  all); the others are traced out. `output_clbits`: classical bits whose value
  is compared (default all); the others are ignored. Teleportation of qubit 0
  onto qubit 2 equals `swap(0, 2)` with
  `input_qubits=[0], output_qubits=[2], output_clbits=[]`.
- Tolerance: with `D` the trace distance between the two (normalised) Choi
  states and `k` input qubits, the worst-case (diamond) distance `d` between
  the instruments satisfies `D <= d <= 2**k * D`. Verdict: `2**k * D <= atol`
  is a pass, `D > atol` a fail (QA207), anything in between `inconclusive`
  (QA903). `metrics` holds `choi_trace_distance` and both bounds.
- QA207 carries the outcomes that differ most and the input, among those tried
  (computational-basis inputs and two product states), on which the outputs
  are furthest apart. QA208 is added when the circuits agree once classical
  bits are ignored (and output qubits are compared), QA205 when relabelling
  classical bits (up to 6) makes them equal.
- `method="qcec"` and `compare` other than `"auto"` do not apply (QA904).

**trace** follows every outcome: each step lists `num_branches` and `branches`
(probability, classical bits, state; the `max_branches` most probable). With
several branches, `top_states` and `qubit_marginals` describe the averaged
state and `entangled_pairs` is null. A control-flow block is one step. At an
unsupported construct the trace stops there with QA301 (verdict `pass`,
`details.truncated` true); a loop that does not end (QA905) or a branch limit
(QA902) gives `inconclusive` with the steps traced so far.

**Limits.**

- At most 24 qubits, 4096 simultaneous branches and 2**25 amplitudes in total.
  Circuits of at most 10 qubits that exceed the branch limits are simulated
  with density matrices instead (at most 2**24 matrix entries). Larger cases
  are `inconclusive` (QA902).
- `while` loops are unrolled for at most 1000 iterations; if the loop is then
  still running with more than negligible probability (`min(1e-12, atol**3)`
  for `assert_state`), the result is `inconclusive` (QA905).
- `equiv`: compared qubits plus input qubits at most 16 (qubits idle in both
  circuits do not count).
- State targets on dynamic circuits: reduced states on at most 10 qubits; a
  comparison of all qubits above 10 qubits needs fewer branches than basis
  states.
- Not supported (QA901, or QA301 in `trace`): classical input variables,
  uninitialised variables, `Duration` values, division by zero, operations
  that are neither unitary nor defined through supported operations. Classical
  variables are internal: an outcome is the value of the classical bits.
- No stabilizer simulation of dynamic circuits: above 24 qubits they are
  `inconclusive`.

### Finding codes

| Code | Meaning |
|---|---|
| QA101 | State mismatch |
| QA102 | Matches after qubit permutation (e.g. endianness reversal); also classical-bit order for classical distributions |
| QA103 | Final measurements stripped before comparing states (info) |
| QA104 | Differs only by global phase |
| QA105 | Probabilities match, phases differ |
| QA106 | Matches after one single-qubit gate correction |
| QA107 | Target renormalised (info) |
| QA108 | Ancilla qubits not returned to \|0> |
| QA109 | Dynamic circuit: the state is wrong for some measurement outcomes |
| QA110 | Distribution of the classical bits differs from the target |
| QA201 | Circuits not equivalent (with counterexample) |
| QA202 | Equivalent after qubit permutation |
| QA203 | Equivalent up to one single-qubit gate at start or end |
| QA204 | Equivalent up to global phase (info) |
| QA205 | Measurement mapping (qubit to classical bit) differs |
| QA206 | Differs only by a diagonal phase before measurement |
| QA207 | Dynamic circuits implement different instruments |
| QA208 | Same quantum channel; only the classical outcomes differ |
| QA209 | Parameterised circuits differ at a concrete binding (the counterexample is in the finding) |
| QA210 | Equivalence for all parameter values is not proven (inconclusive; the reason and the sampled bindings are in the finding) |
| QA301 | Trace stopped early at an unsupported construct |
| QA401 | Cost budget exceeded |
| QA402 | A T-count / T-depth budget cannot be decided: the circuit is within it but is not a Clifford+T circuit (inconclusive) |
| QA501 | Function mismatch: a wrong output for some input (with counterexamples), or a phase oracle that marks the wrong inputs |
| QA502 | Input (or borrowed) qubits are not preserved; a phase oracle that is not diagonal |
| QA503 | Work qubits (ancillas) not returned to \|0> |
| QA504 | Input-dependent phase: every basis output is right, but the circuit is not the oracle on superpositions |
| QA505 | Bit-flip oracle right when the output register starts in \|0>, wrong for other values of it |
| QA506 | Correct with the opposite bit order of a register, or with two registers exchanged |
| QA507 | Correct up to a constant: inverted output bit(s), a constant added to the result, or an input off by one |
| QA508 | Differs from the oracle only by a global phase (info on a pass) |
| QA509 | Too many inputs: only a fixed sample was simulated and no counterexample was found (inconclusive) |
| QA901 | Unsupported circuit feature |
| QA902 | Too large for exact checking |
| QA903 | Checker timed out or returned no information (including a `timeout` / `--timeout` wall-clock limit) |
| QA904 | Invalid input (could not parse circuit or target, width mismatch, etc.) |
| QA905 | A loop did not terminate within the iteration bound |
| QA906 | The requested engine cannot handle this input (the finding lists the engines that can), or a third-party engine failed |
| QA907 | Engines disagree in a cross-check (a bug in qassert or in an engine; both results are attached) |
| QA908 | The engine's result cannot decide the check (heuristic or approximate engine, a proof engine whose method does not settle the claim, or a cross-check with only one engine) |

## Cost backends

All built-in targets use Qiskit's `GenericBackendV2`. They share the basis
`cx, rz, sx, x`, have no noise model, and are seeded.

| Name | Topology |
|---|---|
| `generic-heavyhex` (default) | 57-qubit heavy-hex lattice (distance 5) |
| `generic-line`, `generic-line-N` | linear chain (sized to the circuit, or N qubits) |
| `generic-ring-N` | ring of N qubits |
| `generic-grid-RxC` | R × C square grid |
| `all-to-all`, `all-to-all-N` | fully connected |

If `qiskit-ibm-runtime` is installed, its fake backends (`FakeSherbrooke`, …) are
accepted too.

A circuit run through `cost` gets counts before and after transpilation:

- depth
- size
- two-qubit gate count
- two-qubit depth
- gate counts by name
- layout

How the counts work:

- Barriers are excluded from size, depth and two-qubit counts.
- Gates on three or more qubits are counted separately.
- Budgets are checked against the transpiled circuit: `two_qubit_gates`, `depth`
  and `size`. The budgets `t_count` and `t_depth` are checked against the
  circuit as given (see [T-count and T-depth](#t-count-and-t-depth)).

## Engines

Every check (`assert_state`, `equiv`, `trace`) hands the simulation or the
formal reasoning to an *engine* and decides from what comes back. You normally
do not choose one: `engine="auto"` takes the first strategy that some engine
supports (dense statevector, then stabilizer, then matrix-product state for
`assert_state`; dense operators, then a cheap proof, then QCEC for `equiv`)
and within it the strongest guarantee. Where the engine it took does not
decide, it tries a proof engine before it answers `inconclusive`.

| engine | what it does | guarantee | limit | needs |
|---|---|---|---|---|
| `statevector` | dense statevectors and operators (qassert's own kernel) | exact | 24 qubits (12 for operators) | - |
| `stabilizer` | Clifford circuits (Qiskit's stabilizer simulator) | exact | none | - |
| `qcec` | equivalence by MQT QCEC | formal (decisive answers) | none | - |
| `branch` | dynamic circuits, every measurement outcome | exact | 24 qubits | - |
| `aer` | dense statevectors and operators by Qiskit Aer | exact | 28 qubits, lowered to what memory holds; `QASSERT_AER_MAX_QUBITS` | `qassert[aer]` |
| `mps` | matrix-product states with a rigorous error bound | bounded | none (bond dimension 256: `QASSERT_MPS_MAX_BOND`) | - |
| `exact` | exact arithmetic for Clifford+T circuits with angles that are multiples of pi/2^k | proven | 14 qubits (7 for operators), fewer for fine angles | - |
| `tableau` | proof by stabilizer tableaux: `assert_state` and `equiv` of Clifford circuits, up to a global phase, and `equiv` of measured circuits | proven | 16384 qubits | - |
| `phasepoly` | proof by phase polynomials: `equiv` of circuits of `x`, `cx`, `swap` and diagonal gates (`rz`, `p`, `t`, `cz`, `cp`, `ccz`, ...) with any angles, with or without the global phase | proven | 16384 qubits | - |
| `interval` | proof by fixed-point simulation with a rigorous error bound: any gates and angles | proven | 16 qubits for `assert_state`, 8 for `equiv` | - |
| `symbolic` | proof of an exact identity in the angles (`equiv`, pass only); with unbound parameters, the proof for all parameter values | proven | 7 qubits, 8 symbols | `exact` |
| `zx` | proof by a derivation in the ZX calculus: `equiv` up to a global phase (pass only) of circuits with any gates and angles, for example a Clifford+T circuit against its optimised version | proven | 16384 qubits; a controlled gate on at most 6 qubits | - |

```bash
qassert engines                       # what is installed, with operations, guarantees and limits
qassert state c.qasm -t ghz --engine stabilizer
qassert equiv a.qasm b.qasm --engine cross-check
```

```python
qassert.assert_state(qc, "ghz", engine="mps")       # this engine, or verdict "error" (QA906)
qassert.equiv(a, b, engine="exact").confidence      # "proven": decided without floating point
qassert.equiv(wide_a, wide_b).details["engine"]     # {"name": "tableau", "guarantee": "proven", ...}
qassert.assert_state(qc16, target, engine="interval", certificate="proof.json")
qassert.equiv(circuit, optimised, engine="zx", certificate="proof.json")   # a rewrite proof (qucert 1.2 or 1.3)
qassert.engines.available(details=True)             # the same list as `qassert engines`
```

MCP tools take the same `engine` argument, `qassert_info` lists the engines,
and the pytest helpers accept `engine=`.

**How to choose.** Leave it on `auto`. Up to 24 qubits it always uses the exact
built-in engines, whether or not the adapters are installed (their results are
byte-for-byte the same). Above that:

- Clifford circuits go to `stabilizer` (any width). In `assert_state`, when the
  stabilizer comparison cannot decide (`up_to_global_phase=False`, a
  statevector or non-stabilizer target), Aer takes them densely (25 to 28
  qubits, memory permitting).
- Other unitary circuits go to `aer` up to its limit, then to `mps`. The MPS
  path compares whole-register state targets (named states, target circuits)
  and `{bitstring: probability}` targets on any qubits; it lists no
  amplitude-level diagnoses, and reduced states of a qubit subset are
  `inconclusive` there.
- `equiv` above 10 qubits: Clifford circuits go to `tableau` and circuits of
  CNOTs and diagonal gates to `phasepoly` when the proof is cheap (about a
  second of work; in practice always), whatever their width. They decide in
  milliseconds what QCEC often does not finish (of 24 pairs of dense random
  Clifford circuits with `sdg`, `sx`, `cy` and `swap` gates on 200 to 1000
  qubits it decided none within 30 s, and 5 of 8 at 100 qubits), and
  the result is `proven` instead of `formal`. When the proof engine does not
  decide (a pass in which the global phase of a Clifford circuit counts, a
  difference too close to `atol` for a witness), QCEC runs as before;
  `details.engine.selection.undecided` records the attempt.
- A check that would end `inconclusive` gets a second chance from a proof
  engine: outcome probabilities of many qubits of a wide Clifford circuit, a
  circuit with a user-defined gate that is merely called `h` or `cx`.
- `equiv` that would still end `inconclusive` (QCEC did not finish, or no
  engine took the circuits) is given to `zx` for a few seconds at most: if it finds
  a derivation, the result is a `proven` pass. `zx` is asked at no other
  point, so a check that another engine decides is exactly as fast, and has
  exactly the result, it had without it. (Of 56 pairs of equal circuits with
  `h` and `t`, Toffoli gates or arbitrary rotations on 12 to 400 qubits,
  qassert 0.4.0 left 11 `inconclusive` at QCEC's time limit; all 11 are
  proven now, and `--engine zx` proves each of the 56 in a third of a second
  on average. `scripts/bench_zx.py`, DESIGN.md.)

**Proof engines.** `tableau`, `phasepoly`, `interval`, `symbolic` and `zx`
are the proof methods of the certificate format (below; the first four of
version 1.1, `zx` of versions 1.2 and 1.3), run as the decision of the check. They differ from the other engines in one way: they answer `pass`
or `fail` only when the method proves it, and otherwise do not decide.
`engine="tableau"` on a claim it cannot settle is `inconclusive` (QA908), on a
circuit outside its gate set `error` (QA906). A decision has confidence
`proven`, `details.proof` names the evidence, and with `certificate=` the
certificate is that evidence: nothing is searched for twice.

- `interval` decides at a distance from `atol`: it simulates with 128-bit
  fixed-point numbers and a proven bound `e` on its own error (about 1e-36
  per gate), passes when the distance is at most `atol - e` and fails when
  it is more than `atol + e`. For `equiv` the pass test bounds the operator
  distance by the Frobenius norm, so a difference that is within `atol` but
  not far within it may stay undecided. It is pure Python: 16 qubits and 60
  gates take about two seconds, which is why `auto` leaves a dense simulation
  to `statevector`. Use it to get a proof (and a certificate) for circuits
  with arbitrary angles: `--engine interval`.
- `tableau` does not hold the global phase: with `up_to_global_phase=False`
  it proves a fail (different tableaux) but never a pass.
- `phasepoly` proves a pass by comparing canonical forms exactly, also for
  angles like `0.3` (the double is taken as the rational number it is). A fail
  needs an input on which the phases differ by more than `atol`, which it
  searches for. One kind of pass is expensive: an identity between `t`-level
  phases on parities of hundreds of qubits needs millions of monomials.
  `auto` stops the engine at what fits in its second of work and lets QCEC
  decide; `engine="phasepoly"` runs the whole comparison.
- `zx` proves an equivalence up to a global phase by rewriting: the ZX
  diagram of "`a`, then the inverse of `b`" is simplified step by step (local
  complementation, pivoting, fusion of phase gadgets) until it is bare wires,
  and the steps are the proof. It takes what the other wide engines do not:
  `h` and `t` together, Toffoli gates, rotations by any angle, on hundreds of
  qubits. Three things to know. It proves a pass only: when the search finds
  no derivation the result is `inconclusive` (QA908), never `fail`, and that
  says nothing about the circuits. It is exact: `rz(0.1) rz(0.2)` against
  `rz(0.3)` has no derivation (the doubles do not add up), and neither has
  the output of an optimiser that re-synthesises rotations approximately
  (Qiskit's level 3 does that to long single-qubit runs of Clifford+T
  gates, to about `1e-12`); those are for `interval`, up to 8 qubits. And it
  does not hold the global phase: `up_to_global_phase=False` and
  `compare="measured"` are QA906. Asked for by name it searches up to the
  work a checker accepts (`2^32`), which can take minutes on dense circuits;
  `qassert.run_check(..., timeout=)` runs it in a worker.
- In a cross-check a proof engine is the partner where there was a single
  engine before (`stabilizer` with `tableau` for a wide Clifford state,
  `qcec` with `tableau` or `phasepoly` for a wide equivalence). When `auto`
  itself decides with a proof engine, that proof is one of the two members
  (`tableau` and `qcec` for a Clifford equivalence above 10 qubits). The
  other pairs of the dense widths are unchanged.
- Every decision of a proof engine has a certificate that `qucert` can check:
  an engine takes on no proof whose check would be above the work a checker
  accepts (`2^32`, section 23 of the format); a claim beyond that is QA906
  when the engine is asked for by name.
- Up to 24 qubits a state proof is checked against a dense simulation where
  that is cheap (`details.dense_check`), as an equivalence proof is against
  simulated inputs: a proof that the simulation contradicts is an engine
  fault (`error`, QA906), never a verdict.
- Time limits: the `timeout` of `qassert.equiv` is QCEC's budget only, and a
  proof engine asked for by name runs until it is done (`interval` on 8
  qubits can take minutes). `--timeout` on the command line, the `timeout`
  of the MCP tools and of the pytest helpers, and `qassert.run_check(...,
  timeout=)` stop any check at the wall-clock limit (`inconclusive`, QA903),
  the proof engines included.

**Guarantees.** `exact` and `formal` results stand as computed. A `bounded`
engine reports a bound `e` on its own error, and the check states its distance
`d` in the same terms: the verdict is `pass` only if `d + e <= atol`, `fail`
only if `d - e > atol`, and `inconclusive` (QA908) in between. The bound is in
`details.engine.error_bound` and `details.distance_error_bound`. For `mps` it is
the sum, over every SVD it truncates, of the square root of the discarded
weight, which bounds the 2-norm error of the final state; an untruncated run
has bound 0. A highly entangled circuit with a small bond dimension is
therefore `inconclusive`, never a `pass`. The derivations are in
`qassert/core/_mps.py` and `qassert/core/states.py`.

**Proven results.** `engine="exact"` simulates in exact arithmetic: amplitudes
are integers over a power of two in the ring Z[1/2][e^(2 pi i/N)], and the pass
criterion (`distance <= atol`) is decided with integers too. It covers Clifford
gates, T, and phases and rotations by multiples of pi/2^k (`rz`, `p`, `rx`,
`ry`, `u`, `cp`, `crz`, `ccx`, `mcx`, ..., and gates defined from them, such as
a QFT), up to 14 qubits (7 for `equiv`).

```python
a = QuantumCircuit(3); a.ccx(0, 1, 2)
r = qassert.equiv(a, seven_t_decomposition, engine="exact", up_to_global_phase=False)
r.verdict, r.confidence        # ("pass", "proven")
```

- Angles are floats in Qiskit. One is read as pi*m/2^k only if it equals that
  value at machine precision (within 8 units in the last place: `math.pi/4`,
  `-math.pi/8`, `7*math.pi/4`). `0.3` or `pi/4 + 1e-10` make the engine decline
  the circuit (verdict `error`, QA906, naming the angle). Angles too large for
  that precision to single out one grid point (`|theta| >= 2^21` at the default
  `max_k = 10`) are declined the same way. Every angle that was
  read this way is listed in `details.exact.interpreted_angles`.
- A gate is identified by its class, never by its name: a custom gate called
  `h` is expanded through its own definition, and a gate given as a float
  matrix is declined.
- Exact targets give `proven`: named states, target circuits, and floats that
  are exact as given (`{"00": 0.5, "11": 0.5}`, `[0.5, 0.5, 0.5, 0.5]`). A
  rounded float target such as `[0.7071, 0, 0, 0.7071]` is compared in floating
  point, and the result says `exact` with the reason in `details.exact.reason`.
- `auto` does not use it (it is 10 to 1000 times slower than the dense kernel,
  and every `auto` result stays what it was); `QASSERT_EXACT_AUTO=1` makes
  `auto` prefer it up to 12 qubits. Details: [docs/engines.md](docs/engines.md)
  and DESIGN.md.

<a id="proof-certificates"></a>
**Proof certificates.** A verdict can be handed to someone who does not trust
qassert. A certificate is a JSON file with the circuits as plain gate
lists (20 gate names, every angle `pi*m/2^k` next to the float it was read
from), the claim with `atol` as an exact fraction, and what a checker needs to
re-derive the verdict: nothing for a state check, the phase between the two
unitaries for an equivalence, a witness state for a non-equivalence. The format
and the checker's procedure are in [docs/certificates.md](docs/certificates.md);
the checker ([`qucert`](https://github.com/cB-Sigma/qucert): `pip install
qucert`, then `qucert check proof.json`) is a separate program that uses
integers, JSON and SHA-256 only.

```python
r = qassert.equiv(a, b, engine="exact", certificate="proof.json")  # written to the file
r = qassert.assert_state(qc, "ghz", engine="exact", certificate=True)
r.certificate                      # the certificate (a dict), also in r.to_dict()
r.details["certificate"]           # {"emitted": True, "sha256": "...", "scope": "float", "version": "1.1",
                                   #  "evidence": "recompute", "source_text": ["circuit", "target"]}
r = qassert.assert_state(qc, "ghz", engine="exact",
                         certificate=qassert.certificate.Request(link_source=False))  # a 1.0 file, no program text
```

```
qassert equiv a.qasm b.qasm --certificate proof.json     # exit 4 if nothing could be certified
qassert state c.qasm -t '{"00": 0.5, "11": 0.5}' --certificate proof.json
qassert state c.qasm -t ghz --certificate proof.json --no-certificate-source   # 1.0, for a 1.0 checker
```

- The exact engine writes a certificate for its `proven` results. By default
  it carries the program text of each circuit (next list, *the source
  program*), which makes it a format version 1.1 file; with
  `--no-certificate-source` / `Request(link_source=False)` (MCP:
  `certificate_source: false`) it is a version 1.0 file, which a 1.0 checker
  also accepts. When a certificate is asked for and the check ends with pass or
  fail without one (another engine ran, the angles are not multiples of
  `pi/2^k`, the circuit is too wide), qassert looks for a **version 1.1**
  proof of the same verdict (next list). If there is none either,
  `r.certificate` is `None`, no file is written, and
  `details.certificate.reason` says why.
- Covered: `assert_state` with named states, target circuits, exact float
  vectors and probability dicts, on all qubits or a subset, with ancillas of a
  transpiled circuit, with and without the global phase; `equiv` passes (the
  unitaries, or `compare="measured"`) and fails of `compare="unitary"`.
- **Limits.** A certificate is emitted only within the default limits of a
  checker (section 11 of the specification): at most 14 wires per state
  simulation and 7 for a unitary, at the certificate's ring order, 2^20 gates
  per circuit, and an estimated checking work of at most 2^32
  ring-coefficient operations (`qassert.certificate.estimated_work`). Beyond
  them a `proven` result has no certificate and the reason says which limit.
- **Version 1.1: any angles, wide circuits, the source program.** For static
  circuits without layouts or qubit maps, a certificate can also be built
  from one of four further kinds of evidence, tried in this order:

  | evidence | covers | size |
  |---|---|---|
  | `phase-polynomial` | `equiv` of circuits made of `x`, `cx`, `swap` and diagonal gates (`rz`, `p`, `t`, `cz`, `cp`, `ccz`, ...) with any angles; exact | 16384 qubits |
  | `stabilizer-tableau` | `equiv` and `assert_state` (named states, target circuits, exact probabilities) for Clifford circuits; exact | 16384 qubits |
  | `symbolic` | an `equiv` that holds exactly as an identity in its angles (`h rz(0.3) h` against `rx(0.3)`) | 7 qubits |
  | `interval` | everything else: fixed-point simulation with a proven error bound, so `rx(0.3) rx(0.4)` against `rx(0.7)` is certified within `atol` although the doubles do not add up exactly | 8 qubits for `equiv`, 16 for `assert_state` |

  Such a certificate proves the verdict by itself, whatever engine reported it:
  the result keeps the engine's confidence, and `details.certificate` has
  `"version": "1.1"`, the evidence type and a note saying so. Each kind of
  evidence is also an engine (`phasepoly`, `tableau`, `symbolic`, `interval`,
  see [Engines](#engines)): when one of them decided the check, the result is
  `proven` and the certificate is the evidence it decided with. After a check
  by another engine qassert spends at most a second or two on `interval`
  evidence; `--engine interval` goes up to what a checker accepts (16 qubits
  for a state, 8 for an equivalence, an estimated work of 2^32). Angles that are
  not multiples of `pi/2^k` are written as the exact rational number the
  double is, so nothing is rounded. With `--certificate` and no `--engine`,
  the command line runs the exact engine first and falls back to the default
  engine when it cannot take the circuits.
- **The source program.** A 1.0 certificate is tied to your source file by a
  hash only. A 1.1 certificate carries the program itself: flat OpenQASM 2
  (no gate definitions, final measurements only; section 22 of the
  specification), from which the checker derives the gate list by fixed rules
  and compares it with the certified one. If the file you passed is such a
  program, the certificate holds it byte for byte and the chain from your
  file to the verdict is checked end to end. For anything else (a
  `QuantumCircuit` object, OpenQASM 3, gates that had to be expanded) qassert
  writes the circuit it analysed as such a program and embeds that; the
  certificate then proves the claim about that program, which you can read or
  load elsewhere, and `context.sources` says which case it is. Circuits with
  gates the profile cannot express (`iswap`, a global phase, open controls)
  get no program text. Certificates of the exact engine get the text by
  default, which makes them 1.1 files (a 1.0 checker reports them as
  `unsupported`); `--no-certificate-source` / `Request(link_source=False)` /
  MCP `certificate_source: false` turns that off. `--certificate-source` is
  still accepted and does nothing (it was the opt-in before 0.3.0). When no
  circuit has a program in the profile, or the text would take the
  certificate beyond the limits, the 1.0 certificate is written as before,
  without an error: `details.certificate.source_not_linked` (and the
  certificate's `context.sources`) says, per circuit, why it has no text, and
  `details.certificate.source_text` lists the circuits that have one.
- **Version 1.2: rewrite proofs.** An `equiv` pass up to a global phase can
  also be certified by a *derivation* (evidence `zx-rewrite`, part III of the
  specification): the checker builds the ZX diagram of "`a`, then the inverse
  of `b`" from the gate lists by a fixed translation and replays the rewrite
  steps of the certificate, each of which it tests before applying it, until
  the diagram is the identity. It covers what the 1.1 evidence does not:
  exact equivalence of wide circuits with `h`, `t`, Toffoli gates and
  rotations by any angle. `--engine zx` decides the check with such a proof;
  after a check by another engine it is tried last, for a few seconds at most, and
  only where there would be no certificate otherwise (a 1.0 or 1.1
  certificate is never replaced by a 1.2 one;
  `Request(version_1_2=False)` leaves it out). A 1.2 file needs a checker
  for 1.2: a checker for 1.0 or 1.1 answers `unsupported` for it, never
  `valid` or `invalid`. `qucert` reads version 1.2 from 0.2.0 on (the
  `qucert` extra pins it). `qassert.core._zxcheck.check(certificate)` is a
  reference checker for these files that comes with qassert (it shares the
  diagram code with the prover, so it is not an independent check, and it
  replays rewrite proofs only). A derivation is limited in work (`2^32`),
  in steps (`2^22`) and in the size of its diagrams (`2^22` spiders and
  `2^22` edges at any time), so that a checker's time and memory are
  bounded by the file; qassert hands out none beyond these.
- **Version 1.3: the rule `pp`.** The seven rewrite rules of 1.2 add the
  phases of two phase gadgets only when both are on the same wires. Some
  identities need more: an `x` with three controls applied twice leaves 15
  gadgets with phases `+-pi/4`, each on its own set of wires, that are the
  identity only together (a "spider nest"). Version 1.3 (part IV of the
  specification) adds one rule for that, *phase-polynomial rewriting*: a
  step gives any number of gadgets new phases when their phase polynomial
  stays the same function of the wires' bits modulo `2 pi`, which the
  checker decides exactly, with the test that 1.1 has for CNOT+phase
  circuits. The search turns to this rule only where the seven rules stop,
  so a claim that had a 1.2 certificate gets the same one, byte for byte; a
  derivation that uses the rule is a 1.3 file with the feature `zx-pp`, for
  which a checker of version 1.2 answers `unsupported`, never `valid` or
  `invalid`. With it every gate of the vocabulary, with every number of
  controls that a rewrite proof takes (up to five), is proven against
  itself (271 cases; 235 without the rule), among them
  `c3x`, `c4x`, a `z` with three controls on either target, and controlled
  `swap` and `iswap` with two or more controls.
  `qucert` reads version 1.3 from 0.3.0 on (the `qucert` extra pins it;
  0.2.0 answers `unsupported` for a 1.3 file), and
  `qassert.core._zxcheck` checks 1.3 files as well.
- **Not covered:** an equivalence that holds only within `atol` on more than
  8 qubits (the proofs for wide circuits are exact), strict global-phase
  passes of circuits outside the phase-polynomial gate set beyond 8 qubits,
  a proof that two wide Clifford+T circuits *differ*, vector targets,
  transpiled circuits with a layout.
- **Scope.** `proven` is a statement about the circuit with every angle read as
  `pi*m/2^k`. `details.exact.float_circuit` says whether the same verdict is
  also proven for the circuit with the floats themselves as angles:
  `shift_bound` bounds the operator-norm distance between the two (the sum of
  `|float - pi*m/2^k|` over the angles, about `1e-16` each; given as text
  because results round floats), and `holds` is true when the exact criterion
  also holds at `atol - shift_bound` (pass) or `atol + shift_bound` (fail). The
  certificate's claim then has scope `float`, otherwise `interpreted`. It fails
  only when `atol` is within the shift bound of the distance, for example
  `atol=1e-17` with any angle read from a float. This field is reported for
  every `proven` result, with or without a certificate; the meaning of `proven`
  is unchanged.
- **What is not proven by a 1.0 certificate.** That the gate list in the
  certificate is your circuit: gate definitions are expanded, final
  measurements stripped, layouts undone and idle qubits dropped by qassert,
  and a checker does not repeat that (a 1.1 certificate with the program text
  closes this, see above). The CLI and the MCP server record the SHA-256 of each source text or
  file in the certificate (`circuits.<name>.source`), so the two can be
  compared or the lowering redone. From Python, pass
  `certificate=qassert.certificate.Request(path=..., sources={"circuit":
  qassert.certificate.source_info(text, "openqasm2")})` to do the same.
- qassert does not check its own certificates; that would prove nothing.
  Examples as qassert writes them: [docs/examples/emitted/](docs/examples/emitted/)
  (1.0, written with `--no-certificate-source`, and the fallback when no
  program text exists) and [docs/examples/v1.1/emitted/](docs/examples/v1.1/emitted/) (1.1).

**Cross-check.** `engine="cross-check"` runs the two strongest *independent*
engines (different implementations) that support the input and compares their
verdicts; a pass against a fail is verdict `error` with QA907. With the
adapters installed, statevector checks pair `statevector` with `exact` when the
circuit is in its gate set and within its limits, otherwise with `aer` (or
`mps` without Aer); `equiv` pairs `exact` with `qcec` in that case (and
`qcec` with `statevector` otherwise); `trace` pairs `statevector` with `aer`.

**Extras and switches.** Without `qiskit-aer`, `aer` is listed as unavailable
and nothing else changes. `QASSERT_DISABLE_ENGINES=aer,mps,exact` hides plugins,
`QASSERT_ENGINE_PLUGINS=0` hides all of them, and `QASSERT_AUTO_BUDGET=<cost>`
makes `auto` refuse engines whose estimated cost (in amplitude updates) is
higher. Writing your own engine: [docs/engines.md](docs/engines.md).

## Lint (Qiskit API drift)

Qiskit 1.0 and 2.0 removed much of what older code, and most code written by a
language model, relies on. `qassert lint` finds those uses in Python files and
Jupyter notebooks **statically**: the files are parsed (`ast`), never imported
or run.

```console
$ qassert lint legacy.py
legacy.py:1:36: QL001 error: `qiskit.execute` was removed in Qiskit 1.0 (deprecated in 0.46).
    fix: Transpile, then run: `backend.run(transpile(qc, backend), shots=...)`, or use a V2 primitive: `StatevectorSampler().run([qc], shots=...)`.
    source: https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0
legacy.py:1:45: QL002 error: `qiskit.Aer` was removed in Qiskit 1.0 (deprecated in 0.46).
    fix: Use `qiskit_aer.Aer`.
    autofix (--fix): import `Aer` from `qiskit_aer`
    source: https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0
legacy.py:5:4: QL015 error: `qc.cnot()` was removed in Qiskit 1.0 (deprecated in 0.45).
    fix: Use `qc.cx(...)`.
    autofix (--fix): rename `.cnot(` to `.cx(`
    source: https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0
legacy.py:8:14: QL070 error: `.quasi_dists` on a V2 sampler result (PrimitiveResult).
    fix: Use `result[0].data.<register>.get_counts()` (register `meas` after `measure_all()`, `c` for `QuantumCircuit(n, n)`), or `result[0].join_data().get_counts()`.
    source: https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#migrate-to-v2
[FAIL] lint: 4 findings in 1 file (4 errors; target Qiskit 2.6.3)
```

```bash
qassert lint src/ notebooks/                 # .py and .ipynb, recursively
qassert lint job.py --qiskit-version 1.4     # judge against another Qiskit version
qassert lint job.py --fix                    # apply the rewrites that are provably equivalent
qassert lint . --format sarif > lint.sarif   # SARIF 2.1.0, e.g. for GitHub code scanning
qassert lint - < snippet.py                  # stdin
qassert lint --list-rules
```

- **Rules.** 45 rules (`QL001` ... `QL075`, `QL900`), each with the version that
  deprecated and removed the API, a source (release notes or migration guide),
  a concrete replacement and a statement of its precision:
  [docs/lint-rules.md](docs/lint-rules.md). They cover removals of Qiskit 1.0
  (`execute`, `qiskit.Aer`, `BasicAer`, `IBMQ`, `qiskit.providers.aer`,
  `qiskit.opflow`, `qiskit.algorithms`, `QuantumInstance`, `qiskit.extensions`,
  `qiskit.tools`, `qc.cnot` / `toffoli` / `mct` / `i`, `bind_parameters`,
  `qc.qasm()`, `u1` / `u2` / `u3`, fake backends ...), of Qiskit 2.0 (`c_if`,
  `Instruction.condition`, V1 `Sampler` / `Estimator`, `qiskit.pulse`,
  `assemble` / `qobj`, `BackendV1`, removed `transpile()` arguments and
  passes), deprecations of 2.x (circuit-library classes), qiskit-ibm-runtime
  (`backend.run` on IBM hardware, `channel="ibm_quantum"`, `session=` /
  `backend=`, `get_backend`, `ibmq_qasm_simulator`, `qiskit_ibm_provider`), and
  code that still treats V2 primitives like V1 or trips over a changed
  behaviour (`result.quasi_dists`, `run(circuits=...)`, a bare circuit instead
  of a list of pubs, `result[0].data.<wrong register>`, `measure_all()` on a
  circuit that already has classical bits, a discarded `qc.compose(...)`,
  `qc = qc.measure_all()`).
- **Target version.** `--qiskit-version` (default: the installed Qiskit). An API
  removed at or before the target is an `error`, one that is only deprecated
  there a `warning`, and a rule about a later version does not fire.
  `--package-version qiskit-ibm-runtime=0.30` does the same for the runtime.
- **Precision before recall.** Names are resolved through the file's imports
  (aliases, `from x import y as z`, attribute chains, one `import *`); method
  rules fire only on a receiver that is provably a `QuantumCircuit`; a name
  that is rebound, or an import inside `try/except ImportError`, is left alone.
  On Qiskit's own 701 source files and 143 current IBM documentation notebooks
  the only findings are 5 true deprecation warnings. A pass is therefore *not*
  a proof that the code runs: the linter knows a list of drift, not all of
  Qiskit.
- **Autofix.** `--fix` rewrites only what the release notes call a drop-in
  replacement (method renames such as `cnot` -> `cx` and `bind_parameters` ->
  `assign_parameters`; imports that moved unchanged, such as
  `qiskit.providers.aer` -> `qiskit_aer`). Everything else stays a suggestion.
- **Output.** The usual result JSON with `tool: "lint"`; findings carry
  `location` (`path`, 1-based `line` and `column`; `cell` for notebooks) and
  `data` (`deprecated_in`, `removed_in`, `source`, `fixable`). `confidence` is
  always `none`: a lint verdict says whether a rule fired, nothing about what
  the program computes. `--format sarif` gives SARIF 2.1.0.
- **Exit codes** as everywhere: 0 pass (no finding at or above `--fail-on`,
  default `warning`), 1 fail, 2 inconclusive (a notebook cell or one of several
  files could not be parsed), 3 error (bad option, or nothing could be linted).
- **Notebooks.** Code cells are linted as one program (an import in the first
  cell counts in the last); `%magics` and `!shell` lines are skipped, `%%bash`
  and other non-Python cells left out, notebooks of another language skipped.
- **MCP.** `qassert_lint` takes the source text (or notebook JSON) and the same
  options (`qiskit_version`, `select`, `ignore`, `fail_on`, `fix`, `sarif`). It
  reads no file and writes none; with `fix` the new text is returned in
  `details.fixed_source`.
- **Python / pytest.**

  ```python
  from qassert.lint import lint_source, lint_paths, to_sarif
  result = lint_paths(["src"], qiskit_version="2.1")     # CheckResult

  from qassert.pytest_plugin import assert_lint_ok
  def test_no_qiskit_drift():
      assert_lint_ok("src", "notebooks")
  ```

## Determinism and limits

- **No sampling and no AI.** Checks use exact statevector and operator
  simulation (in floating point, or in exact arithmetic with
  `engine="exact"`), exact enumeration of measurement outcomes, or a formal
  QCEC check. For a fixed `seed`, `cost` gives the same result every time. One
  caveat: QCEC races several checkers, so for differences close to its
  tolerance the informational `details.qcec_outcome` can vary between runs.
- **Size limits** (details under [Checks](#checks)).
  - Exact state checks run up to 24 qubits (Clifford circuits with stabilizer
    targets beyond that; up to 28 with `qassert[aer]`). Wider non-Clifford
    circuits go to the `mps` engine, whose verdicts are `bounded`.
  - Exact operator equivalence runs up to 10 qubits by default (12 with
    `method="operator"`). Larger circuits go to QCEC.
  - Dynamic circuits: 24 qubits, 4096 measurement branches; instrument
    equivalence up to 16 qubits including one reference per input qubit.
  - `assert_function` checks every basis input up to 2**24 of them: on
    bitstrings at any width for classical reversible and phase gates, with an
    engine up to 24 active qubits otherwise. Beyond that it simulates a fixed,
    seeded list of inputs, which can produce a counterexample (fail) but never
    a pass (QA509, `inconclusive`).
  - When a check is too large (QA902), exceeds a time limit (QA903) or meets a
    loop that does not terminate (QA905), the verdict is `inconclusive`.
- **Not supported:**
  - noise models
  - sampling-based checks
  - density-matrix (mixed-state) targets
- **Time limits** are enforced on POSIX systems (Linux, macOS). Other
  platforms are untested.

## License

Apache-2.0. See [LICENSE](LICENSE).
