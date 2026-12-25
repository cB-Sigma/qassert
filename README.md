# qassert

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

Requires Python >= 3.10, Qiskit 2.x and mqt.qcec 3.x. Two packages are optional:

- `qiskit_qasm3_import` parses OpenQASM 3 input. OpenQASM 2 needs nothing extra.
- `qiskit-ibm-runtime` lets `cost` use IBM fake backends such as `FakeSherbrooke`.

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
qassert equiv original.qasm optimised.qasm --method auto --timeout 30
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

### Targets (`--target`)

- **A named state:** `bell` (Φ+), `ghz`, `w`, `plus`, `zero`. Each is sized to
  the circuit, or to `--qubits` if given.
- **A JSON list of 2**n amplitudes.** Each amplitude is a number, an `[re, im]`
  pair, or a string such as `"0.7071+0.7071j"`. Lists within 1e-3 of normalised
  are renormalised, so rounded values like `0.7071` work. Anything further off
  is an input error.
- **A JSON dict mapping bitstrings to probabilities.** Only probabilities are
  compared.
- **A `.json` file** holding any of the above.
- **A circuit**, given in any form `CIRCUIT` accepts. Its output state is the
  target.

**Bit ordering follows Qiskit (little-endian).** Qubit 0 is the rightmost
character of a bitstring and the least significant bit of a statevector index.

## MCP server (for agents)

`qassert-mcp` runs an MCP server over stdio. It has these tools:

- `assert_state`
- `check_equivalence`
- `trace_circuit`
- `circuit_cost`
- `qassert_info` (conventions, finding codes, backend names)

It also has a resource, `qassert://codes`.

Every tool takes **OpenQASM text**. The server never accepts file paths or Python
files, so an agent cannot use it to make the server run code. Every tool returns
the result JSON below. Bad input comes back as `verdict: "error"` and does not
crash the server.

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

From Qiskit, get the text with `qiskit.qasm2.dumps(circuit)`.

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

### Finding codes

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
  - When a check is too large or times out, the verdict is `inconclusive`.
- **Not supported in v0.1:**
  - mid-circuit measurement and classical control in state checks (QA901)
  - noise models
  - sampling-based checks
- **OpenQASM 3** needs `qiskit_qasm3_import`.

## License

Apache-2.0. See [LICENSE](LICENSE).
