# Writing an engine for qassert

qassert's checks (`assert_state`, `equiv`, `trace`) do the comparing and the
diagnosing; an *engine* does the simulation or the formal reasoning underneath.
Four engines are built in (`statevector`, `stabilizer`, `qcec`, `branch`), and
qassert ships two adapters that are loaded like plugins (`aer` for Qiskit Aer,
`mps` for matrix-product states; see [The bundled adapters](#the-bundled-adapters)).
This page is for people who want to add another one: a GPU simulator, a tensor
network, another equivalence checker.

The normative description is the "Engines" section of `DESIGN.md`. This page
is the short version, with a working example.

## Using engines

```python
import qassert
import qassert.engines as engines

engines.available()                    # ['statevector', 'stabilizer', 'qcec', 'branch', 'aer', 'mps']
engines.available(details=True)        # capabilities, where each engine comes from, load failures

qassert.assert_state(qc, "ghz")                          # engine="auto"
qassert.assert_state(qc, "ghz", engine="stabilizer")     # this engine, or verdict "error" (QA906)
qassert.equiv(a, b, engine="cross-check")                # two independent engines must agree

result.details["engine"]               # name, version, guarantee, operation, selection
```

`run_check(name, ..., engine=...)` passes the keyword on, also into its worker
process. On the command line: `qassert engines` lists them, and `qassert
state|equiv|trace --engine NAME` chooses one; the MCP tools take `engine` and
`qassert_info` lists the engines.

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
`auto` and `cross-check` cannot be used; `aer`, `mps`, `exact`, `tableau`,
`phasepoly`, `interval` and `symbolic` are taken by qassert's own bundled
engines. `QASSERT_ENGINE_PLUGINS=0` in the environment turns plugin
discovery off, and `QASSERT_DISABLE_ENGINES=name,name` skips particular plugins
(built-ins cannot be disabled).

## What you declare

| attribute | meaning |
|---|---|
| `name` | lower-case identifier, `[a-z0-9][a-z0-9_-]*` |
| `version` | version of the code that does the work |
| `implementation` | name of the underlying implementation |
| `capabilities` | `{operation: Capability(operation, guarantee, gate_set="any", max_qubits=None, notes="", auto_min_qubits=None, auto_max_cost=None)}` |

`auto_min_qubits` keeps `engine="auto"` from considering the engine for that
operation below that width (it is then neither a candidate nor listed as
rejected); a forced engine and `engine="cross-check"` ignore it. Use it for an
engine that is only worth running where another one stops: the `aer` adapter
sets it to 25 so that installing it changes no result up to 24 qubits.

`auto_max_cost` keeps `engine="auto"` and `engine="cross-check"` from using
the engine for that operation when its estimate is above that cost (it is then
listed as rejected, with the reason); a forced engine ignores it. Use it for an
engine whose run time has no other bound: the proof engines set it to `2**28`
(about a second), so that `auto` never waits long for a proof.

`auto_last_resort` (a boolean, default False) keeps `engine="auto"` from
considering the engine for that operation at all (it is then neither a
candidate nor listed as rejected) until the check would end "inconclusive":
every other engine has declined the input or has not decided it. The check
then asks for the engines that set it (`Session.select(..., last_resort=True)`)
and takes a decision from one of them, or keeps its result. A forced engine
and `engine="cross-check"` ignore it. Use it for a proof method that is a
search, which can add a decision where there was none and should cost nothing
where another engine decides: the engine `zx` sets it. Of the built-in checks
`equiv` asks for such engines (operation `equivalence_proof`).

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
| `query_state` | `query_state(prepared)` | `Prepared` | a `qassert.engines.QueryState` (see below) |
| `exact_state` | `exact_state(prepared, initial=None)` | `Prepared` | a `qassert.engines.ExactArray` of shape `(2**n,)` (see below) |
| `exact_unitary` | `exact_unitary(prepared)` | `Prepared` | an `ExactArray` of shape `(2**n, 2**n)`, rows are outputs |
| `state_proof` | `prove_state(claim, *, atol)` | a `qassert.engines.StateClaim` | a `qassert.engines.ProofOutcome` (see below) |
| `equivalence_proof` | `prove_equivalence(claim, *, atol)` | a `qassert.engines.EquivalenceClaim` | a `ProofOutcome` |

A `QueryState` is the final state of a unitary circuit that answers queries
without a dense vector: `num_qubits`, `norm_squared()`, `overlap(other)`
(`<self|other>`), `difference_norm(other, coefficient=1)` (`||self - c other||`,
computed without cancellation, so that a small difference is accurate),
`probabilities(outcomes, qubits)` (one probability per outcome index, other
qubits traced out) and `project_zero(qubits, drop=...)`. `other` is always a
state from the same engine. The state need not be normalised; a `bounded`
engine's `error_bound` bounds its 2-norm distance from the exact state.

An `ExactArray(coefficients, order, exponent=0, interpretations=(), lowering=None)` is an
array of complex numbers given exactly, in the ring `Z[1/2][zeta]`,
`zeta = exp(2 pi i / order)`, `order` a power of two >= 4: entry `x` is
`2**-exponent * sum_j coefficients[x, j] * zeta**j` for `0 <= j < order/2`.
`coefficients` is an integer numpy array (`int64`, or `object` dtype holding
Python integers) whose last axis has length `order // 2`. `interpretations`
lists every float of the circuit that had to be *read* as an exact number
(one dict per float with at least `gate`, `qubits`, `value`,
`interpreted_as`); qassert reports them in `details.exact`, because they are
the one step of a `proven` verdict that is not arithmetic. Do not return an
`ExactArray` for a circuit that contains a float you cannot read exactly.
qassert checks what you return: the type and shape, that a state (each column
of a unitary) has norm exactly 1, and that it agrees with dense floating-point
simulation to 1e-8; a failure is verdict "error" (QA906).

`lowering` is optional and only matters for [proof certificates](certificates.md):
the circuit you simulated as `{"num_qubits": n, "gates": [...], "max_k": K}`,
`gates` in the vocabulary of section 4 of that document (angles as
`[m, k, float64 bits]`, read under the rule `ulp8-grid20` with `max_k = K`).
Without it your `proven` results stand, but have no certificate and no
`details.exact.float_circuit` bound.

The two *proof operations* decide the check's own criterion and hand back the
evidence. Their input is the claim, with the circuits as the user gave them:
`StateClaim(circuit, target, qubits=None, up_to_global_phase=True)` (`target`
a named state, a `QuantumCircuit` or a `{bitstring: probability}` dict) and
`EquivalenceClaim(a, b, up_to_global_phase=True, measured=False)`; `estimate`
and `explain` receive the same object. The circuits are static and unitary and
have no transpiler layout (a check does not offer the operation otherwise);
final measurements are to be ignored, and the narrower circuit of an
equivalence is taken to be padded with idle qubits. The answer is a
`ProofOutcome(verdict, evidence, scope=None, reason=None, certificate=None,
details=None)`:

- `verdict` is `"pass"` or `"fail"` only when you have *proved* that the
  criterion of the check holds, respectively is violated, at the `atol` you
  were given; `None` means "not decided", with the `reason`. That is the only
  thing to report for a claim your method does not settle: the check then
  tries the next engine, or answers "inconclusive" (QA908 when your engine
  was forced). A guess is a wrong `proven` verdict.
- `scope` is `"float"` when the proof covers the circuits with their float
  angles, `"interpreted"` when it covers them with angles read as multiples
  of `pi/2^k` (see `exact` below).
- `certificate(sources)` (optional) returns the [certificate](certificates.md)
  built from the evidence you decided with; without it qassert looks for
  evidence itself when a certificate is asked for.
- `details` becomes `details.proof` of the result.

An equivalence proof is put next to the exact simulation of a few probe inputs
(up to 24 qubits): a proven pass that a simulated input contradicts is verdict
"error" (QA906), never a pass. A state proof is put next to the dense
simulation of the circuit, up to 24 qubits and where that simulation is cheap
or cheaper than the proof (`details.dense_check`): a proven pass or fail that
the simulated distance contradicts is the same error.

Both claims have a member `within_auto_cost` (default False). It is True when
the check was not asked for your engine by name (`engine="auto"`,
`"cross-check"`). If the run time of your method depends on something the
estimate cannot know, stop there at your `Capability.auto_max_cost` and
report "not decided"; you may ignore the member otherwise.

A proof engine gets no time budget (`equiv(timeout=)` is QCEC's). The
wall-clock limit of `qassert.run_check` is enforced in a worker process; a
check that forces a proof engine runs there, however small the circuits,
when the engine's `estimate` for the claim is above `2**24`.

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
| `exact_state` | `assert_state` on unitary circuits, for an engine that is forced, cross-checked or asks `auto` for it: the dense comparison runs on the exact state, then the criterion is decided again in exact arithmetic (confidence `proven`) |
| `exact_unitary` | `equiv` (operator method), in the same way |
| `statevector` | `assert_state` on unitary circuits (any target, all diagnoses) |
| `stabilizer_state` | `assert_state` when no engine offers `statevector` for the circuit, or on request |
| `query_state` | `assert_state` when neither of the above can run the circuit (wide, non-Clifford) |
| `unitary` | `equiv` (`auto` up to 10 qubits, forced up to the engine's limit) |
| `equivalence_proof` | `equiv` with `method="auto"`: `auto` above 10 qubits and before `equivalence`, when an engine's estimate is within its `auto_max_cost`; if that engine does not decide, the next one is asked |
| `equivalence` | `equiv` above that, or `method="qcec"` |
| `state_proof` | `assert_state` with a named state, a target circuit or a probability dict and no layout: when no engine above supports the circuit, and when the engine that ran did not decide ("inconclusive") |
| `trajectory` | `trace` |
| `dynamic` | `assert_state`, `equiv` and `trace` on dynamic circuits |
| `reduced_density`, `probabilities` | declared by the `statevector` engine; no check requests them yet |

### Guarantees

Each capability carries one guarantee, from this scale (strongest first):

| guarantee | you promise | confidence of the result |
|---|---|---|
| `proven` | exact arithmetic, no floating point; or a proof of the verdict itself (the proof operations) | `proven` for a verdict that qassert's exact decision procedure confirms (operations `exact_state`, `exact_unitary`) or that a proof operation reports; `exact` when the comparison had to be done in floating point, e.g. against a rounded float target |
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
  is "inconclusive". An engine that declares `exact` may still return
  `Bounded(value, error_bound)` for a single result; a non-zero bound makes that
  result `bounded`.
- `heuristic`: the result is always "inconclusive".
- For `equivalence`, only the criteria `equivalent`,
  `equivalent_up_to_global_phase` and `not_equivalent` carry your declared
  guarantee. Everything else (`probably_equivalent`,
  `probably_not_equivalent`, `equivalent_up_to_phase`, `no_information`,
  `timeout`, `error`) is heuristic.

Declare the weakest guarantee that is true. A wrong "pass" is the worst thing
qassert can produce, and with `engine="auto"` an installed engine that claims a
stronger guarantee than the built-in ones is preferred over them.

`assert_state` passes the error bound of a `bounded` engine to the verdict rule
on its dense path (`statevector`) and on its `query_state` path, where every
distance comes with a derived bound (the derivations are at the top of the
query-state section of `qassert/core/states.py`). Used anywhere else (`equiv`,
`trace`), a `bounded` engine gives "inconclusive".

### estimate and explain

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
`EngineUnsupported(reason)` (from a `bounded` engine the check is then
inconclusive; from the others `assert_state` and `trace` try the circuit as a
dynamic one). Any other exception from an operation becomes verdict "error"
with QA906 naming your engine; it never crashes the caller. So does a result
that cannot be right: a statevector or unitary of the wrong shape or with
non-finite entries, a statevector from |0...0> that is not normalised (a
unitary whose columns are not) to within its error bound plus 1e-9, trajectory
items that are not `(prepared.ops[i], statevector)` in order and one per
operation, or an `equivalence` result that is not an `EquivalenceOutcome`.

Do not identify gates by name. `operation.name == "cx"` does not make an
operation a CNOT: users can call their own gates anything. Use the operation's
matrix (`qassert.core._sim.op_matrix`), or check
`qassert.core._sim.is_standard_gate(operation)` before trusting the name. If
your back end goes by names internally, return None from `estimate` when
`qassert.core._sim.impersonated_gate(prepared)` is not None, as the built-in
`stabilizer` and `qcec` engines do.

`explain(circuit, operation, *, num_qubits=None)` is optional: return one
sentence saying why `estimate` is None for this input (or None). It becomes
the rejection reason in `details.engine.selection.rejected` and the QA906
message when your engine was forced. The `exact` engine uses it to name the
angle it could not read.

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
  is verdict "error" with QA907 and both results attached. Engines that
  compute the compared object come first; an engine of a proof operation is
  taken as the partner where there is no second one of the first kind, and is
  replaced by the next candidate when it does not decide.

### Independence

Two engines are independent when their `implementation` strings differ. Use
the same string as another engine when you share its simulation code (the
built-in `statevector` and `branch` both say `qassert-dense`), and a new one
when you really are a separate implementation. A wrapper around Qiskit Aer
says `qiskit-aer` (and the `mps` adapter `qassert-mps`). Cross-checks are only
worth something if this is honest.

## The bundled adapters

Seven engines ship with qassert in the same form as a third-party plugin: they
are declared in qassert's own `qassert.engines` entry-point group, are not
built-ins (a built-in wins an exact tie against them), and their code is a
good template.

### `aer`: wrapping an external exact simulator

`qassert/engines/aer.py` runs Qiskit Aer's statevector and unitary methods
(`pip install "qassert[aer]"`).

- *Optional dependency.* `qiskit_aer` is imported in `__init__`; without it the
  constructor raises `ImportError` with an install hint, the registry lists the
  engine as `{"status": "error"}`, and everything else works as before.
- *Guarantee.* `exact`: double precision, a fixed seed, nothing sampled. Tested
  against the dense kernel to 1e-12 on 220 random circuits.
- *Gates.* Standard gates are passed by name only when they are the standard
  class (a custom gate called `cx` is not a CNOT); anything else becomes a
  `UnitaryGate` of the matrix `Operator` gives it, or is expanded through its
  definition with the definition's phase kept. The circuit's global phase is
  applied to the result, not given to Aer.
- *Limits and selection.* `max_qubits` is 28, lowered to what physical memory
  holds for eight copies of the state, or exactly `QASSERT_AER_MAX_QUBITS`.
  `auto_min_qubits=25` keeps `auto` on the built-in engine up to 24 qubits; above
  that the dense strategy comes first, so Aer runs 25-28-qubit circuits with
  the full dense diagnoses. For a Clifford circuit `assert_state` first tries
  the exact stabilizer comparison and keeps its pass or fail.
- *Aer defects worked around.* qiskit-aer (0.17, 0.18) applies a one-qubit
  matrix that is exactly `diag(i, 1)` or `diag(-i, 1)` with its entries
  swapped, and gate fusion (on by default from 15 qubits, 8 for unitaries)
  builds such matrices from ordinary gates (`x; sdg; x`). Every Aer simulator
  is built with `fusion_enable=False`, and the two matrices are passed as
  `-matrix` followed by a global `-1`. qassert 0.1.1 to 0.3.0 had fusion on and
  could return wrong `exact` results with `engine="aer"` from 15 qubits and
  with `auto` at 25-28 qubits (fixed in 0.3.1).

### `mps`: a `bounded` engine

`qassert/engines/mps.py` (kernel: `qassert/core/_mps.py`, numpy only) keeps the
state as a matrix-product state in canonical form and truncates every SVD to
at most `max_bond` singular values (`QASSERT_MPS_MAX_BOND`, 256).

- *Guarantee.* `bounded`. Every result is `Bounded(value, error_bound)`.
- *The bound.* With the canonical center on the updated pair, a truncation is
  an orthogonal projection whose error is exactly `sqrt(delta_t)`, `delta_t`
  being the discarded weight; the triangle inequality and unitarity of the
  gates give `||psi - phi||_2 <= sum_t sqrt(delta_t)`. No truncation means a bound
  of exactly 0, and a pass then needs only `distance <= atol`.
- *Operations.* `query_state` at any width (the wide path of `assert_state`;
  `auto_min_qubits=25`, so `auto` uses it only above the dense limit), and
  `statevector` up to 24 qubits (`auto_min_qubits=25`: never chosen by `auto`,
  but available forced and as a cross-check partner).
- *Giving up.* Once the bound exceeds 1 nothing could be decided, so the run
  raises `EngineUnsupported` and the check is inconclusive.
- *Why its own kernel.* The bound needs the weight discarded by each SVD made
  with the rest of the MPS in canonical form; quimb's `CircuitMPS` (which
  reports a norm-based error *estimate*) and Aer's `matrix_product_state`
  method do not document per-truncation errors with that property.

### `exact`: exact arithmetic, guarantee `proven`

`qassert/engines/exact.py` (kernels: `qassert/core/_cyclo.py`,
`qassert/core/_exactsim.py`, pure Python and numpy) simulates in the ring
`Z[1/2][zeta_N]`: integers of any size over a power of two, no floats.

```python
r = qassert.equiv(a, b, engine="exact")
r.confidence                               # "proven"
r.details["exact"]["interpreted_angles"]   # every float angle that was read as pi*m/2^k
```

- *Gate set.* Clifford gates, T, and every phase or rotation by a multiple of
  `pi/2**k` with `k <= max_k` (10; `QASSERT_EXACT_MAX_K`, at most 24):
  `p u1 rz rx ry r u u2 u3 rzz`, controlled versions (`cx ccx mcx cp crz cu
  cswap mcphase`, open controls) and whatever reduces to these through gate
  definitions (`rxx`, `ecr`, `QFTGate`, your own gates). The ring order `N`
  is the smallest that holds the circuit's phases (8 for Clifford+T).
- *Gates are read by class, never by name.* A user-defined gate called `h` is
  expanded through its own definition. A gate defined by a float matrix
  (`UnitaryGate`) is declined.
- *Angles.* A float angle is read as `pi*m/2**k` only when it is within 8
  units in the last place of that value (`math.pi/4`, `-math.pi/8`,
  `7*math.pi/4`, `0.7853981633974483`, `3*math.pi/4 - math.pi`); a global
  phase, which Qiskit keeps modulo `2 pi` in floats, when it is within 8 ulps
  of `2 pi` (7.1e-15). An angle so large that 8 units in its last place are
  more than `2**-20` of the grid spacing `pi/2**max_k` is not read
  (`|theta| >= 2**21` at the default `max_k`). `0.3`, `pi/4 + 1e-10`, `pi/3`,
  `1e11`, a symbolic parameter:
  the engine declines the circuit (QA906 when forced, with the angle in the
  message). Every angle that was read is listed in
  `details.exact.interpreted_angles` with the float (`value_repr`), the gate,
  the qubits and `interpreted_as`.
- *Limits.* 14 qubits for `exact_state`, 7 for `exact_unitary`, less when the
  ring is large: with `d = N/2`, `entries * d <= 2**22` and
  `entries * d**2 <= 2**26`. A QFT on `n` qubits needs `N = 2**n`: as a state
  up to 9 qubits, as a unitary up to 7.
- *What is proven.* The dense comparison runs on the exact result (so the
  verdict, metrics and diagnoses are the usual ones), and the pass criterion
  is decided again in exact arithmetic against `atol` taken as the binary
  rational it is. Agreement gives confidence `proven`. Where no exact decision
  exists the dense verdict stands with confidence `exact` and
  `details.exact.reason` says why: a float target that is not exactly a valid
  target (`[0.7071..., 0, 0, 0.7071...]`, probabilities that do not sum to
  exactly 1; use a named state, a target circuit or exact values such as
  `{"00": 0.5, "11": 0.5}`), a reduced state whose distance lies between the
  exact fidelity bounds, unitaries that are not proportional but not provably
  further apart than `atol`. DESIGN.md ("Exact arithmetic") has the criteria.
- *Selection.* Not used by `engine="auto"` (so installing it changes no
  `auto` result); used with `engine="exact"` and as the strongest candidate of
  `engine="cross-check"` (paired with `statevector` for `assert_state`, with
  `qcec` for `equiv`). `QASSERT_EXACT_AUTO=1` makes `auto` prefer it up to 12
  qubits (6 for `equiv`).
- *Not offered.* `trace`, dynamic circuits, `equiv(method="qcec")`.

### `tableau`, `phasepoly`, `interval`, `symbolic`: proof engines

(The fifth proof engine, `zx`, has its own section below.)

`qassert/engines/proof.py`. Each is one proof method of the
[certificate format](certificates.md) (part II), run as the decision of the
check: the procedures are `qassert/core/_certprove.py` (integers and fractions
only), the search for the evidence is `qassert/core/_cert11.py`
(`prove_state`, `prove_equivalence`), and the certificate of a decision is
assembled from the evidence it was made with.

| engine | evidence (section) | claims | circuits | limit |
|---|---|---|---|---|
| `tableau` | `stabilizer-tableau` (20) | `assert_state` up to a global phase: named state, target circuit, exact probabilities, any subset of the qubits; `equiv` up to a global phase (pass and fail), with the phase counting (fail only), of measured circuits (pass only) | Clifford form: `h s sdg x y z sx sxdg swap iswap cx cy cz`, rotations by multiples of `pi/2`, open controls | 16384 qubits |
| `phasepoly` | `phase-polynomial` (21) | `equiv` with and without the global phase (pass and fail), of measured circuits (pass only) | `x`, `cx`, `swap` and diagonal gates with any controls (at most 6 qubits per diagonal gate): `z s t p rz rzz cz cp crz ccz mcp ...`, any angles | 16384 qubits |
| `interval` | `interval` (18) | `assert_state` (all targets above, with and without the global phase); `equiv` with and without the global phase | every gate with gates as its definition, any angles | 16 qubits (state), 8 (equiv); work `2**32` |
| `symbolic` | `symbolic` (19) | `equiv`, pass only: with and without the global phase, measured | as `interval`; at least one angle that is not a multiple of `pi/2^k` | 7 qubits, 8 symbols, 256 grid points |

```python
r = qassert.equiv(a, b)                      # 500-qubit Clifford circuits
r.confidence, r.details["engine"]["name"]    # ("proven", "tableau")
r.details["proof"]                           # {"evidence": "stabilizer-tableau", "scope": "float", ...}
r = qassert.assert_state(qc, target, engine="interval", certificate="proof.json")
```

- *Gates are read by class, never by name*, with the lowering of the
  certificates (`_cert11.lower`): a standard gate of the vocabulary by its
  class, a standard controlled gate as its base gate under controls,
  everything else through its definition. A gate given as a float matrix is
  declined. A user-defined gate called `h` is what its definition says.
- *Angles.* A float within 8 units in the last place of `pi*m/2^k` is read as
  that (the rule of `exact`); any other float is the exact rational number
  the double is, in radians. So `rz(0.3)` is not rounded. `details.proof.scope`
  is `float` when the verdict is proved for the float circuit (the tests were
  decided with `atol` moved by a bound on what reading the angles changed),
  else `interpreted`.
- *Not decided* (the check goes on to another engine; a forced engine gives
  "inconclusive", QA908): `tableau`, a pass with `up_to_global_phase=False`, a
  fail of measured circuits, a reduced state whose fidelity lies between the
  two bounds, a fail at `atol >= 0.765`; `phasepoly`, a fail for which the
  search finds no input with a phase difference above `atol`, a measured fail;
  `interval`, a distance within its error bound of `atol` (about 1e-36 per
  gate), and an equivalence whose operator distance is within `atol` but
  whose Frobenius distance is not; `symbolic`, everything but an exact
  identity.
- *Out of scope* (`estimate` is None; QA906 when forced): a gate outside the
  gate set, a width above the limit, a circuit with a layout, a statevector
  target, `trace`, dynamic circuits, `equiv` with `method="qcec"` or
  `method="operator"` or qubit maps.
- *Selection.* `auto` and `cross-check` use them only while the estimate is at
  most `2**28` (about a second); a forced engine goes up to the work a
  certificate checker accepts (`2**32`, section 23: all four engines hold the
  work of the certificate they would write against it, so every decision has
  a certificate that `qucert` checks). In a cross-check, a proof engine that
  `auto` decided with is the first member of the pair. `tableau`, `phasepoly`
  and `interval` share the lowering and the module of procedures and declare
  the same `implementation` (`qassert-certprove`), so they are never
  cross-checked against each other; `symbolic` evaluates its grid with the
  exact kernel and declares `qassert-exact`.
- *With unbound parameters* `engine="symbolic"` asks for the proof for all
  parameter values (`equiv(a, b)` without `bindings` gives the same proof by
  default; see the README). `details.engine.name` is then `symbolic` when the
  engine was asked for and `exact` (which evaluates the grid) by default;
  `details.proof.evidence` is `symbolic` in both cases.
- *The claim says who asks.* `StateClaim` and `EquivalenceClaim` have a member
  `within_auto_cost`: True when the check runs under `auto` or `cross-check`.
  An engine whose run time depends on more than its estimate can know should
  then stop without a decision rather than spend more than its
  `Capability.auto_max_cost`. `phasepoly` does: the pass test between equal
  linear parts may need millions of monomials (an identity between `t`-level
  phases on wide parities), and under `auto` it expands only as many as fit
  in the cost cap, then reports "not decided" and QCEC runs. Asked for by
  name, it counts the monomials in its estimate and runs the whole test.
- *Reading the circuits.* `tableau` and `phasepoly` read a circuit only as far
  as one of them could use it (`_cert11.scouted`): the reading stops at the
  first gate that is outside both gate sets, so `auto` on wide circuits that
  no proof method takes is as fast as without the proof engines.
- *Tripwires.* A proof never needs a simulation, but up to 24 qubits one is
  run next to it where that is cheap: the probe inputs for an equivalence
  (`details.probes`), the dense state for a state proof
  (`details.dense_check`). A proven verdict that the simulation contradicts
  beyond rounding is reported as an engine fault (QA906).
- *Time.* A proof engine has no time limit of its own, and the `timeout` of
  `qassert.equiv` is QCEC's. `qassert.run_check(..., timeout=)` (the command
  line, the MCP server, the pytest helpers) enforces a wall-clock limit in a
  worker process; `engine="interval"`, `engine="symbolic"` and `engine="zx"`
  always run there when a limit is set, whatever the size of the circuits,
  and so does any proof engine whose estimate is above `2**24`.

### `zx`: rewrite proofs

`qassert/engines/proof.py` (`ZXEngine`). The proof method of versions 1.2
and 1.3 of the [certificate format](certificates.md) (parts III and IV,
evidence `zx-rewrite`):
`equiv` up to a global phase, pass only. The diagrams, the translation and
the rules are `qassert/core/_zx.py`, the search is `qassert/core/_zxprove.py`,
and `qassert/core/_zxcheck.py` is a reference checker for the certificates.

```python
r = qassert.equiv(circuit, optimised, engine="zx", certificate="proof.json")
r.verdict, r.confidence          # ("pass", "proven"), or "inconclusive" when no derivation was found
r.details["proof"]               # {"evidence": "zx-rewrite", "format": "qucert 1.2", "steps": 1329,
                                 #  "work": 1452932, "spiders": 1931, "scope": "float", ...}
                                 # ("qucert 1.3" when the derivation has a step of the rule `pp`)
```

- *What it proves.* The ZX diagram of "circuit `a`, then the inverse of
  circuit `b`" is built from the gate lists (the lowering of the other proof
  engines, then the table of section 31) and rewritten with seven rules
  (section 32), and where those stop with an eighth (`pp`, section 40),
  until it is `n` bare wires. Every rule keeps the linear map up
  to a factor that is never zero, so the circuits are equal up to a phase.
  Nothing is simulated: 300 qubits and 6000 gates take seconds.
- *Circuits.* Every gate of the vocabulary with any angles; a controlled gate
  on at most 6 qubits (`ccx`, `cswap`, `mcp` with 5 controls; a gate with
  more is QA906). Angles as for the other proof engines: a float within 8 ulp
  of `pi*m/2^k` is that multiple, any other float is the exact rational it
  is, and the proof is about those numbers.
- *Not decided.* The derivation is searched for (graph-like simplification:
  local complementation and pivoting on interior Clifford spiders, phase
  gadgets, in the order of PyZX's `full_reduce`; PyZX itself is not used),
  and the search is a heuristic. When it ends without the identity the
  result is "inconclusive" (QA908) and nothing is known: the circuits may
  differ, may be equal only approximately (`rz(0.1) rz(0.2)` against
  `rz(0.3)`; a circuit whose single-qubit runs an optimiser re-synthesised
  to `1e-12`), or may be equal in a way the simplification does not find.
  The engine never reports a fail.
- *The rule `pp`.* One family has no derivation under the seven rules at all
  (section 37 of the format): a gate that is its own inverse against itself
  when it is `x`, `y`, `z` or `h` with three or more controls, or `swap` or
  `iswap` with two or more. What is left of such a pair is a "spider nest"
  of phases that are not multiples of `pi/2`, each on its own set of wires,
  which are the identity only together. Format 1.3 has a rule for that
  (*phase-polynomial rewriting*, section 40): one step gives the gadgets new
  phases when their phase polynomial stays the same function of the bits of
  their spiders, which a checker decides exactly (the test of section 21.3).
  The search uses it only where the seven rules stop: it solves a linear
  system modulo a power of two for phases that leave as few gadgets as it
  finds, applies them in one step, and goes on. A derivation without such a
  step is what it was before, and is a 1.2 file. With the rule, every gate
  of the vocabulary with every number of controls the engine takes is proven
  against itself (271 cases, 235 without it). What it does not reach: two
  groups of gadgets that cancel only through a part of the circuit that is
  neither diagonal nor Clifford, as in a gate with four or more controls
  against Qiskit's recursive decomposition of it.
- *Out of scope* (QA906 when forced): `up_to_global_phase=False`,
  `compare="measured"`, `assert_state`, and what is out of scope for every
  proof engine (layouts, qubit maps, dynamic circuits, a gate given as a
  float matrix).
- *Selection.* `auto` does not consider `zx` (`auto_last_resort`) until an
  `equiv` would end "inconclusive"; then it runs with a work limit of
  `2**23` (section 34 of the format; two to three seconds), and its decision, if
  it makes one, is the result (`details.engine.name` is `zx`,
  `details.engine.selection.undecided` records an attempt that found
  nothing). So no check that another engine decides changes, in result or in
  time. Asked for by name it searches up to the work a checker accepts
  (`2**32`). In a cross-check it is a proof engine like the others, and it
  is independent of all of them (`implementation` is `qassert-zx`): a wide
  Clifford circuit, which `tableau` and `phasepoly` could not be
  cross-checked on against each other, can be by `tableau` and `zx`.
- *Certificates.* A decision has a version 1.2 certificate with the
  derivation it found (a checker for 1.0 or 1.1 answers `unsupported` for
  such a file), or a version 1.3 certificate when the derivation has a `pp`
  step (a checker for 1.2 answers `unsupported` for that one). The derivation is replayed from the gate lists before it is
  returned, and one that would be beyond the limits of the format (work,
  file size, and the size of a diagram: at most `2**22` spiders and `2**22`
  edges at any time, section 34) is reported as "not decided". The search
  leaves diagrams of up to about `n**2` edges on `n` qubits for dense
  circuits, so the limit on edges is met at about 2000 qubits by those.

## Checklist

- `qassert.engines.validate(engine) == []`
- every declared operation is implemented; undeclared ones are left alone
- guarantees are the weakest that are true; `bounded` results are `Bounded`,
  `proven` results are `ExactArray`s with every interpreted float listed, or
  `ProofOutcome`s that say pass or fail only for what was proved
- same input, same output (fix seeds; no dependence on thread timing)
- `estimate` returns None rather than a number for anything doubtful
- the engine can be pickled if it should work with `run_check(timeout=...)`
  when registered with `engines.register` (entry-point plugins are found by
  the worker process on their own)
- run your engine against the built-in ones:
  `qassert.assert_state(qc, target, engine="cross-check")`
