# Writing an engine for qassert

qassert's checks (`assert_state`, `equiv`, `trace`) do the comparing and the
diagnosing; an *engine* does the simulation or the formal reasoning underneath.
Four engines are built in (`statevector`, `stabilizer`, `qcec`, `branch`). This
page is for people who want to add another one: a GPU simulator, a tensor
network, another equivalence checker.

The normative description is the "Engines" section of `DESIGN.md`. This page
is the short version, with a working example.

## Using engines

```python
import qassert
import qassert.engines as engines

engines.available()                    # ['statevector', 'stabilizer', 'qcec', 'branch']
engines.available(details=True)        # capabilities, where each engine comes from, load failures

qassert.assert_state(qc, "ghz")                          # engine="auto"
qassert.assert_state(qc, "ghz", engine="stabilizer")     # this engine, or verdict "error" (QA906)
qassert.equiv(a, b, engine="cross-check")                # two independent engines must agree

result.details["engine"]               # name, version, guarantee, operation, selection
```

`run_check(name, ..., engine=...)` passes the keyword on, also into its worker
process.

## A minimal engine

An engine is a subclass of `qassert.engines.Engine` that declares what it can
do and implements those operations. This one computes final statevectors with
Qiskit's own `Statevector` class:

```python
import numpy as np
from qiskit.quantum_info import Statevector

from qassert.core._sim import Prepared, build_circuit
from qassert.engines import STATEVECTOR, Capability, Engine, EngineUnsupported


class QiskitStatevectorEngine(Engine):
    name = "qiskit-sv"                    # what users pass as engine="qiskit-sv"
    version = "1.0.0"                     # reported in details.engine.version
    implementation = "qiskit-statevector" # see "Independence" below
    capabilities = {
        STATEVECTOR: Capability(STATEVECTOR, guarantee="exact", gate_set="any", max_qubits=20),
    }

    def estimate(self, circuit, operation, *, num_qubits=None):
        if operation != STATEVECTOR or not isinstance(circuit, Prepared) or circuit.unsupported is not None:
            return None                   # None = "I cannot do this"; it is definite
        n = circuit.num_qubits if num_qubits is None else num_qubits
        if n > 20:
            return None
        return (len(circuit.ops) + 1) * 2.0**n   # cost in amplitude updates

    def statevector(self, prepared, initial=None):
        n = prepared.num_qubits
        start = Statevector.from_int(0, 2**n) if initial is None else Statevector(np.asarray(initial))
        try:
            return np.asarray(start.evolve(build_circuit(prepared)).data)
        except Exception as exc:
            raise EngineUnsupported(f"qiskit could not simulate the circuit: {exc}") from exc
```

Try it without packaging anything:

```python
import qassert.engines as engines

engines.register(QiskitStatevectorEngine())
qassert.assert_state(qc, "ghz", engine="qiskit-sv")
```

## Shipping it as a plugin

Declare an entry point in the group `qassert.engines` in your package's
`pyproject.toml`. The value may point to the engine class, to an instance, or
to a zero-argument function that returns an instance:

```toml
[project.entry-points."qassert.engines"]
qiskit-sv = "my_package.engine:QiskitStatevectorEngine"
```

qassert reads the group once, the first time an engine is needed, not at
`import qassert`. If your plugin fails to import, raises while being created,
does not conform to the interface, or uses a name that is already taken, it is
skipped: no check fails because of it, and the reason shows up in

```python
[e for e in engines.available(details=True) if e["status"] == "error"]
```

Built-in names (`statevector`, `stabilizer`, `qcec`, `branch`) and the words
`auto` and `cross-check` cannot be used. `QASSERT_ENGINE_PLUGINS=0` in the
environment turns plugin discovery off.

## What you declare

| attribute | meaning |
|---|---|
| `name` | lower-case identifier, `[a-z0-9][a-z0-9_-]*` |
| `version` | version of the code that does the work |
| `implementation` | name of the underlying implementation |
| `capabilities` | `{operation: Capability(operation, guarantee, gate_set="any", max_qubits=None, notes="")}` |

### Operations

| operation | method | input | returns |
|---|---|---|---|
| `statevector` | `statevector(prepared, initial=None)` | `Prepared` | array of `2**n` amplitudes |
| `trajectory` | `trajectory(prepared)` | `Prepared` | iterator of `(op, statevector)` after each `prepared.ops[i]` (no global phase) |
| `reduced_density` | `reduced_density(prepared, qubits)` | `Prepared` | `2**k x 2**k` matrix, index bit `j` = `qubits[j]` |
| `probabilities` | `probabilities(prepared, qubits=None)` | `Prepared` | array of `2**k` probabilities |
| `unitary` | `unitary(prepared)` | `Prepared` | `2**n x 2**n` matrix, rows are outputs |
| `stabilizer_state` | `stabilizer_state(prepared)` | `Prepared` | `qiskit.quantum_info.StabilizerState` or an object with its `expectation_value`, `evolve`, `probabilities_dict`, `probabilities_dict_from_bitstring` |
| `equivalence` | `equivalence(a, b, *, atol, timeout, tolerance_factor=1.0)` | two `QuantumCircuit` | `EquivalenceOutcome(criterion, message=None)` |
| `dynamic` | `simulate_dynamic(circuit, **options)` | `QuantumCircuit`, options of `qassert.core._dynamic.simulate` | `qassert.core._dynamic.Ensemble` |

`Prepared` (`qassert.core._sim`) is the circuit after qassert has stripped
final measurements, undone a transpiler layout and dropped idle qubits:
`num_qubits`, `ops` (a list of `Op(index, operation, qubits)`: a Qiskit
operation and the wire indices it acts on), `global_phase`. Turn it into a
`QuantumCircuit` with `qassert.core._sim.build_circuit(prepared)`.

Conventions are Qiskit's: little-endian (qubit 0 is the least-significant bit
of a statevector index), and `statevector` / `unitary` include the circuit's
global phase.

Which checks use which operation today:

| operation | used by |
|---|---|
| `statevector` | `assert_state` on unitary circuits (any target, all diagnoses) |
| `stabilizer_state` | `assert_state` when no engine offers `statevector` for the circuit, or on request |
| `unitary` | `equiv` (`auto` up to 10 qubits, forced up to the engine's limit) |
| `equivalence` | `equiv` above that, or `method="qcec"` |
| `trajectory` | `trace` |
| `dynamic` | `assert_state`, `equiv` and `trace` on dynamic circuits |
| `reduced_density`, `probabilities` | declared by the `statevector` engine; no check requests them yet |

### Guarantees

Each capability carries one guarantee, from this scale (strongest first):

| guarantee | you promise | confidence of the result |
|---|---|---|
| `proven` | exact arithmetic, no floating point | `proven` (in practice `exact`: the checks compare in floating point) |
| `formal` | a decision procedure | `formal` |
| `exact` | an exact algorithm in floating point; error far below any tolerance | `exact` |
| `bounded` | an approximation plus a rigorous error bound | `bounded` |
| `heuristic` | nothing | never a pass or a fail |

What qassert does with it is fixed in one place
(`qassert.engines.verdict.decide`) and you cannot change it:

- `proven` / `formal` / `exact`: the check's pass or fail stands.
- `bounded`: return `Bounded(value, error_bound)`. A pass needs
  `distance + error_bound <= atol`, a fail needs `distance - error_bound > atol`;
  anything in between is "inconclusive" (QA908). `error_bound` is in the
  natural norm of the operation: 2-norm for a statevector, trace norm for a
  density matrix, total variation for probabilities, operator norm for a
  unitary. A bare value from a `bounded` operation has no bound, so the result
  is "inconclusive".
- `heuristic`: the result is always "inconclusive".
- For `equivalence`, only the criteria `equivalent`,
  `equivalent_up_to_global_phase` and `not_equivalent` carry your declared
  guarantee. Everything else (`probably_equivalent`,
  `probably_not_equivalent`, `equivalent_up_to_phase`, `no_information`,
  `timeout`, `error`) is heuristic.

Declare the weakest guarantee that is true. A wrong "pass" is the worst thing
qassert can produce, and with `engine="auto"` an installed engine that claims a
stronger guarantee than the built-in ones is preferred over them.

Today only `assert_state`'s dense path passes the error bound of a `bounded`
engine to the verdict rule. Used anywhere else, a `bounded` engine gives
"inconclusive".

### estimate

`estimate(circuit, operation, *, num_qubits=None) -> float | None`

- `circuit` is a `Prepared` for every operation except `dynamic`, where it is
  the `QuantumCircuit`. `num_qubits`, when given, is the number of wires that
  will actually be simulated.
- Return None when you cannot run the operation on this input: wrong gate set,
  too many qubits, operation not offered. None is final.
- Otherwise return a cost: roughly the number of complex amplitude updates
  (one gate on an n-qubit statevector is `2**n`). It is compared with other
  engines' costs to break ties, and with a budget if one is set.
- It must be cheap, deterministic, without side effects, and must not raise
  (an exception counts as "cannot", and is reported in
  `details.engine.selection.rejected`).

If something only turns out to be impossible while running, raise
`EngineUnsupported(reason)`. Any other exception from an operation, and a
statevector or unitary of the wrong shape, becomes verdict "error" with QA906
naming your engine; it never crashes the caller.

## How an engine gets selected

- `engine="auto"`: each check has an ordered list of strategies (see the table
  above: for `assert_state`, `statevector` then `stabilizer_state`). The first
  strategy for which some engine returns a cost is used; among those engines
  the strongest guarantee wins, then the lowest cost, then a built-in engine,
  then the name.
- `engine="your-name"`: your engine, or verdict "error" with QA906 and a list
  of the engines that can handle the input.
- `engine="cross-check"`: the two strongest *independent* engines that support
  the input are both run. Equal verdicts are returned; "pass" against "fail"
  is verdict "error" with QA907 and both results attached.

### Independence

Two engines are independent when their `implementation` strings differ. Use
the same string as another engine when you share its simulation code (the
built-in `statevector` and `branch` both say `qassert-dense`), and a new one
when you really are a separate implementation. A wrapper around Qiskit Aer
would say something like `qiskit-aer`. Cross-checks are only worth something
if this is honest.

## Checklist

- `qassert.engines.validate(engine) == []`
- every declared operation is implemented; undeclared ones are left alone
- guarantees are the weakest that are true; `bounded` results are `Bounded`
- same input, same output (fix seeds; no dependence on thread timing)
- `estimate` returns None rather than a number for anything doubtful
- the engine can be pickled if it should work with `run_check(timeout=...)`
  when registered with `engines.register` (entry-point plugins are found by
  the worker process on their own)
- run your engine against the built-in ones:
  `qassert.assert_state(qc, target, engine="cross-check")`
