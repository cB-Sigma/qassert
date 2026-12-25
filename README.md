# qassert

[![CI](https://github.com/cB-Sigma/qassert/actions/workflows/ci.yml/badge.svg)](https://github.com/cB-Sigma/qassert/actions/workflows/ci.yml)

Deterministic checks for quantum circuits, built for AI coding agents and CI.

When an agent writes quantum code, it needs a reliable oracle to tell it whether
the circuit is right. qassert is that oracle. It uses exact statevector and
operator simulation, plus formal equivalence checking through
[MQT QCEC](https://github.com/cda-tum/mqt-qcec). **It makes no AI or LLM calls.**
The same input always gives the same JSON output.

It answers four questions:

| Check | Question | CLI | MCP tool |
|---|---|---|---|
| state | Does this circuit prepare the state I intended? | `qassert state` | `assert_state` |
| equivalence | Does my rewritten / optimised / transpiled circuit still implement the same unitary? | `qassert equiv` | `check_equivalence` |
| trace | What is the state after each gate, and where does it go wrong? | `qassert trace` | `trace_circuit` |
| cost | How many gates and how much depth after transpiling to a hardware-like target? | `qassert cost` | `circuit_cost` |

On a failure, qassert tries to diagnose common bugs. These include qubit-order
(endianness) mistakes, phase-only errors, a single missing or extra single-qubit
gate, and permuted wires. Each diagnosis comes as a coded finding with a hint.

## Install

```bash
pip install qassert            # library, CLI, pytest plugin
pip install "qassert[mcp]"     # plus the MCP server
```

Requires Python >= 3.10 (tested on 3.10–3.13, Linux and macOS), Qiskit 2.x,
mqt.qcec 3.x and `qiskit_qasm3_import` (the OpenQASM 3 parser, installed
automatically). One package is optional:

- `qiskit-ibm-runtime` lets `cost` use IBM fake backends such as `FakeSherbrooke`.

## Circuit input

Every front end (CLI, MCP, pytest helpers) accepts circuits as:

- **OpenQASM 2** text or `.qasm`/`.qasm2` files, parsed by `qiskit.qasm2` with the
  legacy `qelib1.inc` gate set (so `qiskit.qasm2.dumps` output round-trips).
- **OpenQASM 3** text or `.qasm3` files (detected by the `OPENQASM 3` header),
  parsed by `qiskit.qasm3.loads`. `include "stdgates.inc";`, `gate` definitions,
  `ctrl @` / `inv @` modifiers, `U(...)` and measurements (`c = measure q;`) work,
  and `qiskit.qasm3.dumps` output round-trips. Includes other than `stdgates.inc`
  are read from the `.qasm3` file's directory. Qiskit's importer does not support
  every OpenQASM 3 feature (for example `for` loops, subroutines, or gates outside
  `stdgates.inc` such as `sxdg`): those come back as an input error (QA904).
- On the CLI and in pytest also a `QuantumCircuit`, or a Python file (see below).

When file access is disabled (always, in the MCP server), only `qelib1.inc` and
`stdgates.inc` may be included, so program text cannot make qassert read files.

## CLI

A `CIRCUIT` argument can be any of these:

- OpenQASM 2 or 3 text
- a `.qasm`, `.qasm2` or `.qasm3` file
- a Python file, as `file.py` or `file.py:NAME`
- `-` to read from stdin

For a `.py` file, qassert uses the single module-level `QuantumCircuit`, or else a
zero-argument `build()` or `circuit()` function. **Loading a `.py` file runs it.**

```bash
qassert state bell.qasm --target bell
qassert state circuit.py:qc --target '{"00": 0.5, "11": 0.5}'
qassert state prep.qasm --target '[0.7071, 0, 0, 0.7071]' --qubits 0,1
qassert state bell.qasm3 --target bell --timeout 60
qassert state transpiled.qasm --target ghz --no-apply-layout
qassert equiv original.qasm optimised.qasm --method auto --timeout 30
qassert equiv measured_a.qasm3 measured_b.qasm3 --compare measured
qassert trace bell.qasm --top-k 4
qassert cost circuit.qasm --backend generic-heavyhex --opt-level 2 --seed 0 --max-2q 40 --max-depth 120
qassert backends      # backend names accepted by cost
qassert codes         # finding codes
```

- **Output.** `--format json|text`. The default is `json` when stdout is not a
  terminal, and `text` when it is. In JSON mode, every run prints exactly one
  JSON document. Usage errors print one too.
- **Exit codes.** `0` pass, `1` fail, `2` inconclusive, `3` error (invalid input
  or internal error).
- **`--timeout SECONDS`** (`state`, `equiv`, `trace`, `cost`): wall-clock limit.
  A check that runs longer is stopped; the verdict is `inconclusive` with QA903
  (exit code 2). Default: no limit. For `equiv`, QCEC gets slightly less than the
  limit (otherwise its own default of 30 s applies).
- **`state --no-apply-layout`**: for a transpiled circuit that carries a layout,
  compare the physical qubits as they are instead of undoing the layout first.
- **`equiv --compare auto|unitary|measured`**: what has to match: the full
  unitary, or only the measured behaviour of circuits that end in measurements.
  Omitted, the check's default (`auto`) applies.

`--no-apply-layout` and `--compare` are only passed to the check when given. If
the installed check does not support one of them, the result is an input error
(exit 3) that says so.

### Targets (`--target`)

- **A named state:** `zero`, `one`, `plus`, `minus` (product states), `ghz`, `w`,
  each sized to the circuit or to `--qubits`; and the two-qubit Bell states
  `bell` (= `phi+`), `phi-`, `psi+`, `psi-`. The list is defined once, in
  `qassert.core.states.NAMED_STATES`.
- **A JSON list of 2**n amplitudes.** Each amplitude is a number, an `[re, im]`
  pair, or a string such as `"0.7071+0.7071j"`.
- **A JSON dict mapping bitstrings to probabilities.** Only probabilities are
  compared.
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
- `qassert_info` (conventions, finding codes, backend names)

It also has a resource, `qassert://codes`.

Every tool takes **OpenQASM 2 or 3 text**. The server never accepts file paths or
Python files, and only `qelib1.inc` / `stdgates.inc` may be included, so an agent
cannot use it to make the server run code or read files. Every tool returns the
result JSON below. Bad input comes back as `verdict: "error"` and does not crash
the server.

Tool arguments:

| Tool | Arguments (required in bold) |
|---|---|
| `assert_state` | **`circuit`**, **`target`**, `atol` (1e-6), `qubits`, `up_to_global_phase` (true), `apply_layout`, `timeout` |
| `check_equivalence` | **`circuit_a`**, **`circuit_b`**, `up_to_global_phase` (true), `method` (`auto`\|`operator`\|`qcec`), `compare` (`auto`\|`unitary`\|`measured`), `timeout` |
| `trace_circuit` | **`circuit`**, `top_k` (4), `max_qubits` (16), `timeout` |
| `circuit_cost` | **`circuit`**, `backend`, `optimization_level` (2), `seed` (0), `max_two_qubit_gates`, `max_depth`, `timeout` |
| `qassert_info` | none |

- **`timeout`** (seconds) is a wall-clock limit per call. The default is 60 s,
  or the value of the `QASSERT_MCP_TIMEOUT` environment variable of the server
  process. A check that runs longer is stopped and returns `inconclusive` with
  QA903; the finding says which limit was hit and how to raise it. For
  `check_equivalence`, QCEC gets slightly less than the limit.
- **`apply_layout`** and **`compare`** are passed to the check only when given,
  so the server works with checks that predate them (they then return an input
  error naming the argument).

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
from qassert.pytest_plugin import assert_state_ok, assert_equiv_ok

def bell():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.cx(0, 1)
    return qc

def test_bell_state():
    assert_state_ok(bell(), "bell")

def test_optimiser_preserves_unitary():
    assert_equiv_ok(bell(), my_optimiser(bell()))

def test_with_fixture(qassert):
    qassert.assert_cost_ok(bell(), budget={"two_qubit_gates": 1}, backend="generic-line")
    result = qassert.state(bell(), "bell")   # returns the CheckResult, no assert
```

On failure, the helpers raise `AssertionError` with the verdict, the findings and
their hints. They treat `inconclusive` as a failure unless you pass
`allow_inconclusive=True`.

**Time limits.** Every helper (`assert_state_ok`, `assert_equiv_ok`,
`assert_cost_ok`, and the fixture's `state`, `equiv`, `trace`, `cost`) takes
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
`CheckResult`. The plain functions (`qassert.assert_state`, …) have no time limit.

- With a `timeout`, the check runs in a separate worker process (a fresh
  `python -m qassert._deadline`, not `fork`, so it behaves the same on Linux and
  macOS). At the limit the worker and its process group are killed and reaped,
  and the result is verdict `inconclusive`, confidence `none`, finding QA903.
- Small inputs run in-process even with a `timeout`, because they finish faster
  than a worker starts (about 0.4 s): at most 14 qubits and 2,000 instructions in
  total (`inline_max_qubits`, `inline_max_ops`).
- Inputs are pickled to the worker. A circuit that cannot be pickled (for example
  a gate class defined inside a function) is sent as OpenQASM 3 with its global
  phase. If neither works (a circuit with a layout and an unpicklable gate), the
  check runs in-process without the limit and `details.timeout_enforced` is
  `false`.
- Exact statevector checks double in cost with each qubit: a 22-qubit check takes
  about a minute.

## Result JSON

```json
{
  "tool": "assert_state",
  "qassert_version": "0.1.0",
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
- **`confidence`**:
  - `exact`: from simulation
  - `formal`: from QCEC
  - `heuristic`
  - `none`
- **Numbers**: complex numbers are `[re, im]`, and floats are rounded to 10
  decimal places.

## Checks

<!-- COORDINATOR: reconcile this section with the core changes (QA107/QA108,
apply_layout, compare, renormalisation rule, size limits). -->

What each check guarantees, its options, and its finding codes. *(To be
reconciled with the current core.)*

- `assert_state(circuit, target, *, atol=1e-6, up_to_global_phase=True, qubits=None, apply_layout=...)`
- `equiv(a, b, *, up_to_global_phase=True, method="auto", timeout=30.0, compare=...)`
- `trace(circuit, *, max_qubits=16, top_k=4)`
- `cost(circuit, *, backend=None, optimization_level=2, seed=0, budget=None)`

Target renormalisation rule (core): renormalise only when the deviation is
consistent with decimal rounding of the entries (each entry within 5e-5 of its
renormalised value), and report it as QA107.

### Finding codes

| Code | Meaning |
|---|---|
| QA101 | State mismatch |
| QA102 | Matches after qubit permutation (e.g. endianness reversal) |
| QA103 | Final measurements stripped before comparing states (info) |
| QA104 | Differs only by global phase |
| QA105 | Probabilities match, phases differ |
| QA106 | Matches after one single-qubit gate correction |
| QA107 | Target renormalised (info) |
| QA108 | Ancilla qubits not returned to \|0> |
| QA201 | Circuits not equivalent (with counterexample) |
| QA202 | Equivalent after qubit permutation |
| QA203 | Equivalent up to one single-qubit gate at start or end |
| QA204 | Equivalent up to global phase (info) |
| QA301 | Trace stopped at mid-circuit measurement |
| QA401 | Cost budget exceeded |
| QA901 | Unsupported circuit feature (mid-circuit measurement, classical control) |
| QA902 | Too large for exact checking |
| QA903 | Checker timed out or returned no information (including a `timeout` / `--timeout` wall-clock limit) |
| QA904 | Invalid input (could not parse circuit or target, width mismatch, etc.) |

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
  and `size`.

## Determinism and limits

- **No sampling and no AI.** Checks use exact statevector and operator
  simulation, or a formal QCEC check. For a fixed `seed`, `cost` gives the same
  result every time.
- **Size limits.**
  - Exact state checks run up to 24 qubits.
  - Exact operator equivalence runs up to about 10 qubits by default. Larger
    circuits go to QCEC.
  - When a check is too large (QA902) or exceeds a time limit (QA903), the
    verdict is `inconclusive`.
- **Not supported in v0.1:**
  - mid-circuit measurement and classical control in state checks (QA901)
  - noise models
  - sampling-based checks
- **Time limits** are enforced on POSIX systems (Linux, macOS). Other
  platforms are untested.

## License

Apache-2.0. See [LICENSE](LICENSE).
