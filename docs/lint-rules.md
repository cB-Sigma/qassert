# qassert lint: rules

`qassert lint` reads Python source and Jupyter notebooks and reports Qiskit APIs that
were removed or changed, with the version, the replacement and a link to the release
notes for each. It is aimed at code written against an older Qiskit, which is also what
language models tend to write. It parses the text (`ast`) and never imports or runs it.

```console
$ qassert lint examples/ notebooks/demo.ipynb
examples/bell.py:1:36: QL001 error: `qiskit.execute` was removed in Qiskit 1.0 (deprecated in 0.46).
    fix: Transpile, then run: `backend.run(transpile(qc, backend), shots=...)`, or use a V2 primitive: ...
    source: https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0
examples/bell.py:5:4: QL015 error: `qc.cnot()` was removed in Qiskit 1.0 (deprecated in 0.45).
    fix: Use `qc.cx(...)`.
    autofix (--fix): rename `.cnot(` to `.cx(`
    source: https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0
[FAIL] lint: 2 findings in 2 files (2 errors; target Qiskit 2.6.3)
```

Contents: [targets and severities](#target-versions-and-severities) ·
[output and exit codes](#output-and-exit-codes) · [autofix](#autofix) ·
[how precise it is](#precision) · [what is not checked](#what-is-not-checked) ·
[the rules](#rules)

## Target versions and severities

A rule about an API that was deprecated in version D and removed in version R is judged
against the *target* version T of its package:

| target | result |
|---|---|
| `T >= R` | `error` ("was removed in ...") |
| `D <= T < R` | `warning` ("is deprecated since ... and removed in ...") |
| `T < D` | the rule does not fire |

- Qiskit: `--qiskit-version` (MCP / Python: `qiskit_version`). Default: the installed
  `qiskit`; if none is installed, the newest 2.x the rules know (2.6).
  Versions before 1.0 are those of the release notes, i.e. of the `qiskit` package
  (0.46, 0.45, 0.44 ...; Terra's own numbers are mentioned where a source uses them).
- `qiskit-ibm-runtime` and `qiskit-ibm-provider`: `--package-version NAME=VERSION`
  (`package_versions`). Default: the installed version; if the package is not installed,
  "latest", so every removal applies.
- The semantic rules (QL07x) describe behaviour, not a removal: they have a fixed
  severity and, where they are about V2 primitives, apply from Qiskit 1.0.
- A finding whose receiver type could not be proven is reported as `info` (QL015-QL017
  only, see there). `info` never changes the verdict with the default `--fail-on`.

`details.target` in the result says which versions were used and where they came from
(`option`, `installed`, `default`).

## Output and exit codes

The result has qassert's usual shape (`tool: "lint"`, `verdict`, `summary`, `metrics`,
`findings`, `details`); a finding is `{code, title, severity, message, hint, location,
data}` like every qassert finding.

- `location`: `path`, `line`, `column`, `end_line`, `end_column`. Lines and columns are
  1-based, columns count characters, the end is exclusive. In a notebook they are
  relative to the code cell: `cell` is the cell's 1-based position among all cells
  (`cell_id` is added when the notebook has ids, `file_line` is the line of the `.ipynb`
  file that holds the source line).
- `data`: `rule` (the rule's name), `status` (`removed`, `deprecated`, `retired`,
  `applies`), `package`, `deprecated_in`, `removed_in`, `source` (URL), `fixable`, `fix`
  (what `--fix` would do), and rule-specific members (`symbol`, `method`, `registers` ...).
- `metrics`: `files`, `files_linted`, `findings`, `errors`, `warnings`, `infos`,
  `fixable`, and `fixed` with `--fix`.
- `confidence` is always `"none"`: the linter decides nothing about what a program
  computes. Its verdict only says whether a rule fired.

| verdict | exit code | meaning |
|---|---|---|
| `pass` | 0 | no finding at or above `--fail-on` (default `warning`) |
| `fail` | 1 | at least one such finding |
| `inconclusive` | 2 | nothing failed, but part of the input could not be analysed: a notebook cell that is not Python (QL900), or one of several files that is not valid Python |
| `error` | 3 | bad usage (unknown rule, malformed version), or nothing could be linted (the only input is not valid Python, QA904) |

`--fail-on error|warning|info|never` moves the threshold. `--select` / `--ignore` take
rule ids or names. `--format json|text|sarif`; `sarif` prints a SARIF 2.1.0 log
(validated against the OASIS schema in the tests) for GitHub code scanning:

```yaml
- run: qassert lint . --format sarif > qassert-lint.sarif || true
- uses: github/codeql-action/upload-sarif@v3
  with: {sarif_file: qassert-lint.sarif}
```

In SARIF, `ruleId` is the rule id, every rule is in `tool.driver.rules` (with `helpUri`
pointing at its source), `level` is `error` / `warning` / `note`, columns are Unicode
code points, and input that could not be parsed is a `toolExecutionNotifications` entry.
A notebook finding points at the line of the `.ipynb` file itself and carries the cell
and the line within it in `properties` and in the message.

## Autofix

`--fix` (MCP: `fix: true`, which returns the text in `details.fixed_source` and writes
nothing) applies only rewrites that are equivalent by the documentation of the change
itself, and only where the linter has proven what the code refers to:

| rule | rewrite | why it is safe |
|---|---|---|
| QL002 | `from qiskit import Aer` -> `from qiskit_aer import Aer` (the release notes call it a drop-in replacement) | release notes: "`qiskit_aer.Aer`, which is a drop-in replacement" |
| QL005 | `qiskit.providers.aer[.sub]` -> `qiskit_aer[.sub]` in `from ... import ...` and `import ... as ...` (the release notes call it a drop-in replacement) | release notes: "import from `qiskit_aer`, which is a drop-in replacement" |
| QL009 | `from qiskit.extensions import N` -> `from qiskit.circuit.library import N` for the classes the release notes list as moved | release notes: the listed classes "are available in `qiskit.circuit.library`" (same classes) |
| QL010 | `qiskit.tools.visualization` -> `qiskit.visualization`; `from qiskit.tools import parallel_map` -> `from qiskit.utils import parallel_map` | release notes: `qiskit.tools.visualization` was "a legacy redirect" to `qiskit.visualization`; `parallel_map` "now can be used from `qiskit.utils.parallel_map()`" |
| QL013 | `from qiskit.quantum_info.synthesis import N` -> `from qiskit.synthesis import N` for the four objects the release notes list as moved | release notes: the listed objects "have been moved to `qiskit.synthesis`" |
| QL015 | renames the method (the removed methods were aliases with the same signature) | the removed methods were aliases of the new ones ("duplicated"), same signature |
| QL016 | renames the method when it is called with positional arguments only | release notes: `assign_parameters` is "a drop-in replacement with all its defaults" |
| QL017 | `u1` -> `p`, `u3` -> `u`, `cu1` -> `cp`, `mcu1` -> `mcp` (identical matrices and argument order); `u2` and `cu3` need new arguments and are not rewritten | `U1Gate` = `PhaseGate`, `U3Gate` = `UGate`, `CU1Gate` = `CPhaseGate`, `MCU1Gate` = `MCPhaseGate` as matrices (checked in the tests), same argument order |
| QL054 | renames the keyword to `mode` (not when the value is a string literal, `mode=` is also given, or both `session=` and `backend=` are given) | release notes: the arguments were "replaced with `mode`"; a string value is not rewritten |
| QL055 | renames the method | release notes: "removed and replaced with `backend()`" |

Everything else is a suggestion (`hint`): `execute`, `c_if`, `qasm()`, V1 primitives,
`u2` / `cu3` (new arguments) and so on need a decision the linter cannot make. Further
limits, all on the side of not touching the file:

- an import statement is rewritten only if it is alone on its lines and contains no
  comment (the comment would be lost) or line continuation;
- `import a.b.c` without `as` binds `a`, so its uses would have to change too: not fixed;
- `bind_parameters(values=...)` is not renamed (the keyword is called `parameters` in
  `assign_parameters`);
- `info` findings (unproven receiver) are never fixed;
- after fixing, the file is parsed again; a result that parses worse than the original
  is never written.

Fixes are applied until none is left (an import statement with several moved names takes
several rounds). The rest of the file is untouched byte for byte, including line endings.
A notebook is written back in nbformat's own layout (indent 1, UTF-8), which is a no-op
for notebooks saved by Jupyter; only the `source` of changed cells differs.

## Precision

The rules prefer silence to a wrong report. Three mechanisms:

1. **Names are resolved, not matched.** `execute` is reported only if it is
   `qiskit.execute`: through `import qiskit as qk`, `from qiskit import execute as run`,
   `import qiskit.providers.aer as aer`, attribute chains, and a single `from qiskit
   import *`. A name that is assigned, redefined or shadowed anywhere in its scope is not
   resolved. An import inside `try: ... except ImportError` is not reported, and neither
   are uses of that module.
2. **Method rules need a proven receiver.** `x.cnot(...)` is an error only if `x` is
   certainly a `QuantumCircuit`: every assignment to the name in its scope must be a
   `QuantumCircuit(...)` call, a circuit-library class, a circuit derived from one
   (`copy`, `compose`, `transpile`, `pass_manager.run` ...), or the name is a parameter
   annotated `QuantumCircuit`. `self.x` is followed within a class. The analysis is
   flow-insensitive: two different kinds of value for one name mean "unknown".
3. **Result rules follow the whole chain.** `result.quasi_dists` is reported only if
   `result` provably comes from a V2 primitive through `.run(...)` and `.result()`.

Each rule states its precision below: **exact** means every report is the stated fact
(given that the file's imports mean what they say), **very high** / **high** means the
detection involves a named assumption, which is spelled out.

Measured on code that was not written for the linter (target Qiskit 2.6):

| corpus | files | findings |
|---|---|---|
| Qiskit 2.6.3 itself (`site-packages/qiskit`) | 701 | 2, both QL039 (its own use of deprecated library classes): true |
| qiskit-aer 0.18 | 74 | 1 (QL039): true |
| IBM Quantum documentation, current guides and tutorials (`Qiskit/documentation`, 143 Python notebooks) | 143 | 3 (QL039 `QFT`, `ZZFeatureMap` ...): true; no error-level finding |
| Qiskit textbook, archived 2023 (`qiskit-community/qiskit-textbook`, legacy code) | 177 | 793 (749 errors); `--fix` rewrote 162 of them in 86 files, all files still parse |
| qassert's own benchmark fixtures (`benchmarks/tasks/_validation/api_*`) | 26 | every `wrong_legacy_*` / `wrong_v1_*` file is flagged, no reference or alternative solution is |

The names a rule calls removed are also checked against the installed Qiskit in the
test-suite: none of them can be imported, every documented new location can.

## What is not checked

Left out because no sound static detection was found, not because they are rare:

- **Bit order when reading counts** (`counts["01"]` taken to mean qubit 0 = 0, or
  indexing a key from the left). Whether an index into a bitstring is wrong depends on
  what the author meant; `qassert state --clbits` checks the distribution itself.
- **`transpile(..., backend=...)` option changes** other than the removed arguments of
  QL036 (e.g. changed defaults of `optimization_level`): behaviour, not API.
- **`backend.run` on backends of unknown origin**, a function parameter called
  `backend` for instance: it is still valid for Aer and fake backends.
- **`Instruction.duration` / `.unit`, `Bit.index`, `Bit.register`**: attribute names too
  common to report without knowing the object's type.
- **`**kwargs`, `getattr`, strings passed to `exec`, names imported through another
  module of the project**: not followed.
- Removed names that are not in the table below. The linter is a list of known drift,
  not a model of Qiskit's API: a pass does not prove that the code runs.

## Rules

| id | name | package | deprecated | removed | default severity | autofix |
|---|---|---|---|---|---|---|
| [QL001](#ql001-removed-execute) | `removed-execute` | qiskit | 0.46 | 1.0 | error | - |
| [QL002](#ql002-removed-qiskit-aer-alias) | `removed-qiskit-aer-alias` | qiskit | 0.46 | 1.0 | error | yes |
| [QL003](#ql003-removed-basicaer) | `removed-basicaer` | qiskit | 0.46 | 1.0 | error | - |
| [QL004](#ql004-removed-ibmq) | `removed-ibmq` | qiskit | 0.40 | 1.0 | error | - |
| [QL005](#ql005-removed-providers-aer) | `removed-providers-aer` | qiskit | 0.46 | 1.0 | error | yes |
| [QL006](#ql006-removed-opflow) | `removed-opflow` | qiskit | 0.43 | 1.0 | error | - |
| [QL007](#ql007-removed-algorithms) | `removed-algorithms` | qiskit | 0.44 | 1.0 | error | - |
| [QL008](#ql008-removed-quantum-instance) | `removed-quantum-instance` | qiskit | 0.43 | 1.0 | error | - |
| [QL009](#ql009-removed-extensions) | `removed-extensions` | qiskit | 0.46 | 1.0 | error | yes |
| [QL010](#ql010-removed-tools) | `removed-tools` | qiskit | 0.46 | 1.0 | error | yes |
| [QL011](#ql011-removed-test) | `removed-test` | qiskit | 0.46 | 1.0 | error | - |
| [QL012](#ql012-removed-fake-backends) | `removed-fake-backends` | qiskit | - | 1.0 | error | - |
| [QL013](#ql013-removed-quantum-info-synthesis) | `removed-quantum-info-synthesis` | qiskit | 0.46 | 1.0 | error | yes |
| [QL014](#ql014-removed-circuit-qasm) | `removed-circuit-qasm` | qiskit | 0.46 | 1.0 | error | - |
| [QL015](#ql015-removed-duplicate-gate-methods) | `removed-duplicate-gate-methods` | qiskit | 0.45 | 1.0 | error | yes |
| [QL016](#ql016-removed-bind-parameters) | `removed-bind-parameters` | qiskit | 0.45 | 1.0 | error | yes |
| [QL017](#ql017-removed-u1-u2-u3-methods) | `removed-u1-u2-u3-methods` | qiskit | 0.23 | 0.40 | error | yes |
| [QL018](#ql018-removed-extension-methods) | `removed-extension-methods` | qiskit | 0.46 | 1.0 | error | - |
| [QL019](#ql019-removed-transpiler-passes-1-0) | `removed-transpiler-passes-1-0` | qiskit | 0.45 | 1.0 | error | - |
| [QL020](#ql020-removed-aqua) | `removed-aqua` | qiskit | 0.25 | 0.33 | error | - |
| [QL021](#ql021-removed-ignis) | `removed-ignis` | qiskit | 0.33 | 0.37 | error | - |
| [QL030](#ql030-removed-c-if) | `removed-c-if` | qiskit | 1.3 | 2.0 | error | - |
| [QL031](#ql031-removed-instruction-condition) | `removed-instruction-condition` | qiskit | 1.3 | 2.0 | error | - |
| [QL032](#ql032-removed-v1-primitives) | `removed-v1-primitives` | qiskit | 1.2 | 2.0 | error | - |
| [QL033](#ql033-removed-pulse) | `removed-pulse` | qiskit | 1.3 | 2.0 | error | - |
| [QL034](#ql034-removed-assemble-qobj) | `removed-assemble-qobj` | qiskit | 1.2 | 2.0 | error | - |
| [QL035](#ql035-removed-backend-v1) | `removed-backend-v1` | qiskit | 1.2 | 2.0 | error | - |
| [QL036](#ql036-removed-transpile-arguments) | `removed-transpile-arguments` | qiskit | 1.3 | 2.0 | error | - |
| [QL037](#ql037-removed-transpiler-passes-2-0) | `removed-transpiler-passes-2-0` | qiskit | 1.3 | 2.0 | error | - |
| [QL038](#ql038-removed-modules-2-0) | `removed-modules-2-0` | qiskit | 1.3 | 2.0 | error | - |
| [QL039](#ql039-deprecated-library-circuit-classes) | `deprecated-library-circuit-classes` | qiskit | 2.1 | 3.0 | error | - |
| [QL050](#ql050-deprecated-ibm-provider) | `deprecated-ibm-provider` | qiskit-ibm-provider | 0.11 | - | warning | - |
| [QL051](#ql051-removed-ibm-backend-run) | `removed-ibm-backend-run` | qiskit-ibm-runtime | 0.23 | 0.35 | error | - |
| [QL052](#ql052-retired-cloud-simulator) | `retired-cloud-simulator` | ibm-quantum-platform | - | retired 2024-05-15 | error | - |
| [QL053](#ql053-removed-ibm-quantum-channel) | `removed-ibm-quantum-channel` | qiskit-ibm-runtime | 0.38 | 0.41 | error | - |
| [QL054](#ql054-removed-primitive-session-backend-arguments) | `removed-primitive-session-backend-arguments` | qiskit-ibm-runtime | 0.24 | 0.30 | error | yes |
| [QL055](#ql055-removed-service-get-backend) | `removed-service-get-backend` | qiskit-ibm-runtime | 0.24 | 0.30 | error | yes |
| [QL056](#ql056-removed-runtime-v1-primitives) | `removed-runtime-v1-primitives` | qiskit-ibm-runtime | - | 0.28 | error | - |
| [QL070](#ql070-v1-result-access-on-v2-result) | `v1-result-access-on-v2-result` | qiskit | - | - | error | - |
| [QL071](#ql071-v1-run-call-on-v2-primitive) | `v1-run-call-on-v2-primitive` | qiskit | - | - | error | - |
| [QL072](#ql072-measure-all-adds-register) | `measure-all-adds-register` | qiskit | - | - | warning | - |
| [QL073](#ql073-wrong-data-register-name) | `wrong-data-register-name` | qiskit | - | - | error | - |
| [QL074](#ql074-discarded-circuit-result) | `discarded-circuit-result` | qiskit | - | - | warning | - |
| [QL075](#ql075-inplace-method-returns-none) | `inplace-method-returns-none` | qiskit | - | - | error | - |
| [QL900](#ql900-unparsed-cell) | `unparsed-cell` | qiskit | - | - | warning | - |

The default severity is the one at a target at or above the removal; see [targets](#target-versions-and-severities).

## Removed in Qiskit 1.0 and earlier

### QL001 `removed-execute`

**qiskit.execute() was removed.** `qiskit.execute` (and `qiskit.execute_function`) no longer exists.

- **Versions:** deprecated in qiskit 0.46; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.execute`, `qiskit.execute_function`.
- **Fix:** Transpile, then run: `backend.run(transpile(qc, backend), shots=...)`, or use a V2 primitive: `StatevectorSampler().run([qc], shots=...)`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.46>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#execute>

### QL002 `removed-qiskit-aer-alias`

**qiskit.Aer was removed.** `qiskit.Aer` no longer exists; the object lives in the `qiskit_aer` package.

- **Versions:** deprecated in qiskit 0.46; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.Aer`.
- **Fix:** `from qiskit_aer import Aer` (a drop-in replacement), or better `from qiskit_aer import AerSimulator`.
- **Autofix:** `from qiskit import Aer` -> `from qiskit_aer import Aer` (the release notes call it a drop-in replacement).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.46>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#Aer>

### QL003 `removed-basicaer`

**qiskit.BasicAer was removed.** `qiskit.BasicAer` and `qiskit.providers.basicaer` no longer exist.

- **Versions:** deprecated in qiskit 0.46; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.BasicAer`, `qiskit.providers.basicaer`.
- **Fix:** `from qiskit.providers.basic_provider import BasicProvider; backend = BasicProvider().get_backend('basic_simulator')`, or `qiskit.quantum_info.Statevector` / `qiskit.primitives.StatevectorSampler`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#providers.basicaer>

### QL004 `removed-ibmq`

**qiskit.IBMQ was removed.** `qiskit.IBMQ` and the `qiskit.providers.ibmq` package (qiskit-ibmq-provider) are gone.

- **Versions:** deprecated in qiskit 0.40; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.IBMQ`, `qiskit.providers.ibmq`.
- **Fix:** `from qiskit_ibm_runtime import QiskitRuntimeService; service = QiskitRuntimeService(); backend = service.backend(name)`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.40>

### QL005 `removed-providers-aer`

**qiskit.providers.aer was removed.** Importing Aer through `qiskit.providers.aer` no longer works.

- **Versions:** deprecated in qiskit 0.46; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.providers.aer`.
- **Fix:** Import from `qiskit_aer` instead (same submodules: `qiskit_aer.noise`, `qiskit_aer.primitives`, ...).
- **Autofix:** `qiskit.providers.aer[.sub]` -> `qiskit_aer[.sub]` in `from ... import ...` and `import ... as ...` (the release notes call it a drop-in replacement).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.46>

### QL006 `removed-opflow`

**qiskit.opflow was removed.** The `qiskit.opflow` module (PauliSumOp, StateFn, CircuitSampler, X/Y/Z/I ...) no longer exists.

- **Versions:** deprecated in qiskit 0.43; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.opflow`.
- **Fix:** Use `qiskit.quantum_info` (`SparsePauliOp`, `Statevector`, `Operator`) and the primitives.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.43>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#qiskit.utils>

### QL007 `removed-algorithms`

**qiskit.algorithms was removed.** `qiskit.algorithms` moved to the separate package `qiskit-algorithms`.

- **Versions:** deprecated in qiskit 0.44; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.algorithms`.
- **Fix:** `pip install qiskit-algorithms` and import from `qiskit_algorithms` (its classes take primitives, not a QuantumInstance).
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.44>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#qiskit.utils>

### QL008 `removed-quantum-instance`

**QuantumInstance was removed.** `qiskit.utils.QuantumInstance` (and `qiskit.utils.algorithm_globals`) no longer exists.

- **Versions:** deprecated in qiskit 0.43; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.utils.QuantumInstance`, `qiskit.utils.quantum_instance`, `qiskit.utils.algorithm_globals`.
- **Fix:** Pass a primitive (`StatevectorSampler`, `StatevectorEstimator`, or a backend primitive) where a QuantumInstance was used; `algorithm_globals` is `qiskit_algorithms.utils.algorithm_globals`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.43>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.45>

### QL009 `removed-extensions`

**qiskit.extensions was removed.** `qiskit.extensions` no longer exists; its gates are in `qiskit.circuit.library`.

- **Versions:** deprecated in qiskit 0.46; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.extensions`.
- **Fix:** `from qiskit.circuit.library import UnitaryGate` (also Initialize, HamiltonianGate, DiagonalGate, Isometry, UCGate, UCRXGate ...). `SingleQubitUnitary` -> `UnitaryGate`; `Snapshot` -> Aer's save instructions.
- **Autofix:** `from qiskit.extensions import N` -> `from qiskit.circuit.library import N` for the classes the release notes list as moved.
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#qiskit.extensions>

### QL010 `removed-tools`

**qiskit.tools was removed.** `qiskit.tools` (`job_monitor`, `qiskit.tools.jupyter`, `qiskit.tools.visualization`, `qiskit.tools.events`) no longer exists.

- **Versions:** deprecated in qiskit 0.46; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.tools`.
- **Fix:** `qiskit.tools.visualization` -> `qiskit.visualization`; `qiskit.tools.parallel_map` -> `qiskit.utils.parallel_map`; `job_monitor(job)` -> `job.status()` / `job.result()` (it blocks).
- **Autofix:** `qiskit.tools.visualization` -> `qiskit.visualization`; `from qiskit.tools import parallel_map` -> `from qiskit.utils import parallel_map`.
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#qiskit.tools>

### QL011 `removed-test`

**qiskit.test is not public any more.** `qiskit.test` (QiskitTestCase, `qiskit.test.mock`) was removed from the public package.

- **Versions:** deprecated in qiskit 0.46; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.test`.
- **Fix:** Use `unittest.TestCase` / pytest; fake backends: `qiskit_ibm_runtime.fake_provider` or `qiskit.providers.fake_provider.GenericBackendV2`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#qiskit.test>

### QL012 `removed-fake-backends`

**Fake backends left qiskit.providers.fake_provider.** The snapshot fake backends (`FakeManila`, `FakeSherbrooke`, `FakeProvider` ...) moved to qiskit-ibm-runtime.

- **Versions:** removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.providers.fake_provider.Fake*` other than the generic V1 fakes of Qiskit 1.x (those are QL035).
- **Fix:** `from qiskit_ibm_runtime.fake_provider import FakeManilaV2` (pip install qiskit-ibm-runtime), or `qiskit.providers.fake_provider.GenericBackendV2(num_qubits=...)`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported. Only names starting with `Fake` (and the `backends` / `fake_backends` submodules) are reported; `GenericBackendV2` is not.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#fake-backends-runtime>

### QL013 `removed-quantum-info-synthesis`

**qiskit.quantum_info.synthesis was removed.** `qiskit.quantum_info.synthesis` moved to `qiskit.synthesis`.

- **Versions:** deprecated in qiskit 0.46; removed in qiskit 1.0.
- **Detects:** import of / attribute access to `qiskit.quantum_info.synthesis`.
- **Fix:** `from qiskit.synthesis import OneQubitEulerDecomposer, TwoQubitBasisDecomposer, XXDecomposer, two_qubit_cnot_decompose`.
- **Autofix:** `from qiskit.quantum_info.synthesis import N` -> `from qiskit.synthesis import N` for the four objects the release notes list as moved.
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.46>

### QL014 `removed-circuit-qasm`

**QuantumCircuit.qasm() was removed.** `QuantumCircuit.qasm()` no longer exists.

- **Versions:** deprecated in qiskit 0.46; removed in qiskit 1.0.
- **Detects:** call of `.qasm(...)` on a proven QuantumCircuit.
- **Fix:** `from qiskit import qasm2; text = qasm2.dumps(qc)` (or `qasm2.dump(qc, path)`; OpenQASM 3: `qiskit.qasm3.dumps(qc)`).
- **Autofix:** none (suggestion only).
- **Precision:** exact. The receiver must be proven to be a QuantumCircuit: created by `QuantumCircuit(...)` or a circuit-library class, a parameter annotated `QuantumCircuit`, or derived from one by `copy`/`compose`/`transpile`/..., with every assignment to the name in its scope agreeing.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.46>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#QuantumCircuit.qasm>

### QL015 `removed-duplicate-gate-methods`

**Duplicate gate methods were removed.** `QuantumCircuit.cnot`, `.toffoli`, `.fredkin`, `.mct` and `.i` no longer exist.

- **Versions:** deprecated in qiskit 0.45; removed in qiskit 1.0.
- **Detects:** call of `.cnot` / `.toffoli` / `.fredkin` / `.mct` / `.i` on a proven QuantumCircuit.
- **Fix:** `cnot` -> `cx`, `toffoli` -> `ccx`, `fredkin` -> `cswap`, `mct` -> `mcx`, `i` -> `id` (same arguments).
- **Autofix:** renames the method (the removed methods were aliases with the same signature).
- **Precision:** exact. The receiver must be proven to be a QuantumCircuit: created by `QuantumCircuit(...)` or a circuit-library class, a parameter annotated `QuantumCircuit`, or derived from one by `copy`/`compose`/`transpile`/..., with every assignment to the name in its scope agreeing. When the receiver is not proven (e.g. an un-annotated function parameter), `cnot` / `toffoli` / `fredkin` / `mct` are still reported, but only as `info` without autofix, and only in a module that imports qiskit and no other circuit framework (Braket circuits have `.cnot` and `.i`); `.i` is never reported unproven.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.45>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#QuantumCircuit-gates>

### QL016 `removed-bind-parameters`

**QuantumCircuit.bind_parameters() was removed.** `QuantumCircuit.bind_parameters` no longer exists.

- **Versions:** deprecated in qiskit 0.45; removed in qiskit 1.0.
- **Detects:** call of `.bind_parameters(...)` on a proven QuantumCircuit.
- **Fix:** `qc.assign_parameters(values)` (a drop-in replacement with its defaults).
- **Autofix:** renames the method when it is called with positional arguments only.
- **Precision:** exact. The receiver must be proven to be a QuantumCircuit: created by `QuantumCircuit(...)` or a circuit-library class, a parameter annotated `QuantumCircuit`, or derived from one by `copy`/`compose`/`transpile`/..., with every assignment to the name in its scope agreeing. With an unproven receiver it is reported as `info` (see QL015).
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.45>

### QL017 `removed-u1-u2-u3-methods`

**QuantumCircuit.u1/u2/u3/cu1/cu3/mcu1 were removed.** The circuit methods `u1`, `u2`, `u3`, `cu1`, `cu3`, `mcu1` no longer exist (deprecated in Qiskit Terra 0.16 = Qiskit 0.23, removed in Terra 0.23 = Qiskit 0.40).

- **Versions:** deprecated in qiskit 0.23; removed in qiskit 0.40.
- **Detects:** call of `.u1` / `.u2` / `.u3` / `.cu1` / `.cu3` / `.mcu1` on a proven QuantumCircuit.
- **Fix:** `u1(l, q)` -> `p(l, q)`; `u3(t, p, l, q)` -> `u(t, p, l, q)`; `u2(p, l, q)` -> `u(pi/2, p, l, q)`; `cu1(l, c, t)` -> `cp(l, c, t)`; `cu3(t, p, l, c, t)` -> `cu(t, p, l, 0, c, t)`; `mcu1` -> `mcp`.
- **Autofix:** `u1` -> `p`, `u3` -> `u`, `cu1` -> `cp`, `mcu1` -> `mcp` (identical matrices and argument order); `u2` and `cu3` need new arguments and are not rewritten.
- **Precision:** exact. The receiver must be proven to be a QuantumCircuit: created by `QuantumCircuit(...)` or a circuit-library class, a parameter annotated `QuantumCircuit`, or derived from one by `copy`/`compose`/`transpile`/..., with every assignment to the name in its scope agreeing. With an unproven receiver it is reported as `info` (see QL015).
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.40>

### QL018 `removed-extension-methods`

**Extension circuit methods were removed.** `QuantumCircuit.squ`, `.diagonal`, `.hamiltonian`, `.isometry` / `.iso`, `.uc`, `.ucrx`, `.ucry`, `.ucrz` and `.snapshot` no longer exist.

- **Versions:** deprecated in qiskit 0.46; removed in qiskit 1.0.
- **Detects:** call of one of these methods on a proven QuantumCircuit.
- **Fix:** Append the gate: `qc.append(DiagonalGate(diag), qubits)`, `HamiltonianGate`, `Isometry`, `UCGate`, `UCRXGate` / `UCRYGate` / `UCRZGate`, `UnitaryGate` (all in `qiskit.circuit.library`); snapshots: Aer's `save_statevector()` etc.
- **Autofix:** none (suggestion only).
- **Precision:** exact. The receiver must be proven to be a QuantumCircuit: created by `QuantumCircuit(...)` or a circuit-library class, a parameter annotated `QuantumCircuit`, or derived from one by `copy`/`compose`/`transpile`/..., with every assignment to the name in its scope agreeing.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>

### QL019 `removed-transpiler-passes-1-0`

**Transpiler passes removed in Qiskit 1.0.** `Unroller`, `NoiseAdaptiveLayout` and `CrosstalkAdaptiveSchedule` no longer exist.

- **Versions:** deprecated in qiskit 0.45; removed in qiskit 1.0.
- **Detects:** import of / attribute access to these classes in `qiskit.transpiler.passes`.
- **Fix:** `Unroller(basis)` -> `BasisTranslator(SessionEquivalenceLibrary, basis)` (after `UnrollCustomDefinitions`); `NoiseAdaptiveLayout` -> `VF2Layout` / `VF2PostLayout`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.46>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#transpiler.passes>

### QL020 `removed-aqua`

**Qiskit Aqua is gone.** `qiskit.aqua` and its application modules (`qiskit.chemistry`, `qiskit.finance`, `qiskit.ml`, `qiskit.optimization`) were deprecated in Qiskit 0.25 and left the Qiskit package in 0.33.

- **Versions:** deprecated in qiskit 0.25; removed in qiskit 0.33.
- **Detects:** import of / attribute access to `qiskit.aqua`, `qiskit.chemistry`, `qiskit.finance`, `qiskit.ml`, `qiskit.optimization`.
- **Fix:** Use `qiskit_algorithms`, `qiskit_nature`, `qiskit_finance`, `qiskit_machine_learning`, `qiskit_optimization` (separate packages) and `qiskit.quantum_info` for operators.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.25>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.33>

### QL021 `removed-ignis`

**Qiskit Ignis is gone.** `qiskit.ignis` was deprecated in Qiskit 0.33 and left the Qiskit package in 0.37.

- **Versions:** deprecated in qiskit 0.33; removed in qiskit 0.37.
- **Detects:** import of / attribute access to `qiskit.ignis`.
- **Fix:** Use `qiskit_experiments` (pip install qiskit-experiments).
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.33>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/0.37>

## Removed in Qiskit 2.0

### QL030 `removed-c-if`

**c_if() was removed.** `Instruction.c_if` / `InstructionSet.c_if` no longer exist.

- **Versions:** deprecated in qiskit 1.3; removed in qiskit 2.0.
- **Detects:** call of `.c_if(...)` in a module that imports qiskit.
- **Fix:** Wrap the gate in `with qc.if_test((clbit_or_register, value)):`.
- **Autofix:** none (suggestion only).
- **Precision:** very high. Any call of a method named `c_if` in a module that imports qiskit; the receiver is not typed, because `c_if` is called on the value a gate method returns. No other library in the Qiskit ecosystem uses the name.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/2.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.3>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-2.0>

### QL031 `removed-instruction-condition`

**Instruction.condition was removed.** `Instruction.condition` and `Instruction.condition_bits` no longer exist.

- **Versions:** deprecated in qiskit 1.3; removed in qiskit 2.0.
- **Detects:** attribute `.operation.condition` or `.condition_bits` in a module that imports qiskit.
- **Fix:** Conditions are `IfElseOp` instructions now: test `isinstance(inst.operation, IfElseOp)` and read `inst.operation.condition` only there, or use `inst.operation.name == 'if_else'`.
- **Autofix:** none (suggestion only).
- **Precision:** high. Reported for `<x>.operation.condition`, and for `.condition_bits` on anything, in a module that imports qiskit. `IfElseOp.condition` and `WhileLoopOp.condition` still exist, so code that reads `.operation.condition` only after checking for a control-flow operation is a false positive; the rule therefore stays silent when the enclosing function or module mentions `IfElseOp`, `WhileLoopOp` or `ControlFlowOp`, or compares an operation name with `'if_else'` / `'while_loop'`.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/2.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.3>

### QL032 `removed-v1-primitives`

**V1 primitives were removed.** `qiskit.primitives.Sampler`, `Estimator`, `BackendSampler`, `BackendEstimator` and the aliases `BaseSampler` / `BaseEstimator` no longer exist.

- **Versions:** deprecated in qiskit 1.2; removed in qiskit 2.0.
- **Detects:** import of / attribute access to these names in `qiskit.primitives`.
- **Fix:** `Sampler` -> `StatevectorSampler`, `Estimator` -> `StatevectorEstimator`, `BackendSampler` -> `BackendSamplerV2`, `BackendEstimator` -> `BackendEstimatorV2`. V2 takes a list of pubs (`sampler.run([qc])`, `estimator.run([(qc, observable)])`) and returns `result[0].data.<register>.get_counts()` / `result[0].data.evs`; circuits must contain their measurements.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/2.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.2>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#migrate-to-v2>

### QL033 `removed-pulse`

**Qiskit Pulse was removed.** `qiskit.pulse`, `qiskit.scheduler`, `schedule()` / `sequence()`, circuit calibrations (`add_calibration`, `.calibrations`) and the pulse transpiler passes no longer exist.

- **Versions:** deprecated in qiskit 1.3; removed in qiskit 2.0.
- **Detects:** import of / attribute access to `qiskit.pulse`, `qiskit.scheduler`, `qiskit.schedule`, `qiskit.sequence`, `qiskit.compiler.schedule` / `.sequence`, the pulse passes; `qc.add_calibration(...)` and `qc.calibrations` on a proven QuantumCircuit.
- **Fix:** There is no replacement in Qiskit; pulse-level work moved to Qiskit Dynamics. Use fractional gates on IBM backends instead of calibrations.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported. `add_calibration` / `.calibrations` need a proven QuantumCircuit.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/2.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.3>, <https://quantum.cloud.ibm.com/docs/guides/pulse-migration>

### QL034 `removed-assemble-qobj`

**assemble() and Qobj were removed.** `qiskit.assemble`, `qiskit.assembler` and `qiskit.qobj` no longer exist.

- **Versions:** deprecated in qiskit 1.2; removed in qiskit 2.0.
- **Detects:** import of / attribute access to `qiskit.assemble`, `qiskit.compiler.assemble`, `qiskit.assembler`, `qiskit.qobj`.
- **Fix:** Pass circuits directly: `backend.run(transpile(qc, backend))` or a primitive's `run([...])`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/2.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.2>

### QL035 `removed-backend-v1`

**The BackendV1 model was removed.** `BackendV1`, `qiskit.providers.models` (`BackendConfiguration`, `BackendProperties` ...), `BackendV2Converter`, `convert_to_target` and the V1 fake backends (`Fake5QV1`, `Fake20QV1`, `Fake7QPulseV1` ...) no longer exist.

- **Versions:** deprecated in qiskit 1.2; removed in qiskit 2.0.
- **Detects:** import of / attribute access to these names.
- **Fix:** Use `BackendV2` and its `target` (`backend.target`, `backend.num_qubits`, `backend.target[gate][qargs].error`); for tests `GenericBackendV2(num_qubits=...)`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/2.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.2>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-backendv1-to-v2>

### QL036 `removed-transpile-arguments`

**transpile() arguments were removed.** `backend_properties`, `instruction_durations`, `timing_constraints` and `inst_map` are no longer accepted by `transpile()` and `generate_preset_pass_manager()`.

- **Versions:** deprecated in qiskit 1.3; removed in qiskit 2.0.
- **Detects:** these keyword arguments in a call of `transpile` / `generate_preset_pass_manager`.
- **Fix:** Pass `backend=` or `target=`; build a target with `Target.from_configuration(..., instruction_durations=..., timing_constraints=...)`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. The called function must resolve through imports to `qiskit.transpile` / `qiskit.compiler.transpile` / `generate_preset_pass_manager`; the keyword must be written literally (`**kwargs` is not followed).
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/2.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.3>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-2.0>

### QL037 `removed-transpiler-passes-2-0`

**Transpiler passes removed in Qiskit 2.0.** `StochasticSwap`, `CXCancellation`, `ConvertConditionsToIfOps`, `ASAPSchedule`, `ALAPSchedule`, `DynamicalDecoupling` and `AlignMeasures` no longer exist.

- **Versions:** deprecated in qiskit 1.3; removed in qiskit 2.0.
- **Detects:** import of / attribute access to these classes in `qiskit.transpiler.passes`.
- **Fix:** `StochasticSwap` -> `SabreSwap`; `CXCancellation()` -> `InverseCancellation([CXGate()])`; `ASAPSchedule` / `ALAPSchedule` -> `ASAPScheduleAnalysis` / `ALAPScheduleAnalysis` + `PadDelay`; `DynamicalDecoupling` -> `PadDynamicalDecoupling`; `AlignMeasures` -> `ConstrainedReschedule`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/2.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.3>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.1>

### QL038 `removed-modules-2-0`

**Modules removed in Qiskit 2.0.** `qiskit.circuit.classicalfunction` (deprecated in 1.4) and `qiskit.result.mitigation` / `LocalReadoutMitigator` / `CorrelatedReadoutMitigator` (deprecated in 1.3) no longer exist.

- **Versions:** deprecated in qiskit 1.3; removed in qiskit 2.0.
- **Detects:** import of / attribute access to these modules and classes.
- **Fix:** `classicalfunction` -> `qiskit.circuit.library.PhaseOracleGate` / `BitFlipOracleGate`; readout mitigation -> the `mthree` package or qiskit-experiments.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/2.0>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.4>, <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/1.3>

## Deprecated in Qiskit 2.x

### QL039 `deprecated-library-circuit-classes`

**Circuit-library circuit classes are deprecated.** The `QuantumCircuit` subclasses of `qiskit.circuit.library` named in the 2.1 release notes (`QFT`, `TwoLocal`, `EfficientSU2`, `RealAmplitudes`, `ZZFeatureMap`, `QuantumVolume`, `EvolvedOperatorAnsatz`, `MCXGrayCode`, `MCXRecursive`, `MCXVChain`, `BlueprintCircuit`) are deprecated and will be removed in Qiskit 3.0.

- **Versions:** deprecated in qiskit 2.1; removed in qiskit 3.0.
- **Detects:** import of / attribute access to these classes in `qiskit.circuit.library`.
- **Fix:** `QFT` -> `QFTGate`; `TwoLocal` -> `n_local()`; `EfficientSU2` -> `efficient_su2()`; `RealAmplitudes` -> `real_amplitudes()`; `ZZFeatureMap` -> `zz_feature_map()`; `QuantumVolume` -> `quantum_volume()`; `EvolvedOperatorAnsatz` -> `evolved_operator_ansatz()`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/2.1>

## IBM Quantum: qiskit-ibm-runtime, qiskit-ibm-provider, retired services

### QL050 `deprecated-ibm-provider`

**qiskit-ibm-provider is deprecated.** The `qiskit_ibm_provider` package (`IBMProvider`) was deprecated in its release 0.11.0 (April 2024) and is no longer supported.

- **Versions:** deprecated in qiskit-ibm-provider 0.11.
- **Detects:** import of / attribute access to `qiskit_ibm_provider`.
- **Fix:** `from qiskit_ibm_runtime import QiskitRuntimeService; service = QiskitRuntimeService(); backend = service.backend(name)`, then the V2 primitives.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://github.com/Qiskit/qiskit-ibm-provider#readme>

### QL051 `removed-ibm-backend-run`

**backend.run() on IBM backends was removed.** `IBMBackend.run()` no longer exists: IBM hardware only accepts primitives.

- **Versions:** deprecated in qiskit-ibm-runtime 0.23; removed in qiskit-ibm-runtime 0.35.
- **Detects:** call of `.run(...)` on a backend obtained from a `QiskitRuntimeService`.
- **Fix:** `from qiskit_ibm_runtime import SamplerV2; job = SamplerV2(mode=backend).run([isa_circuit])` (transpile to the backend first).
- **Autofix:** none (suggestion only).
- **Precision:** exact. The receiver must be proven to come from `QiskitRuntimeService(...).backend(...)` / `.least_busy(...)` (the service and the backend may be held in variables with a single consistent assignment). `backend.run` on Aer, fake or third-party backends is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit-ibm-runtime/release-notes>

### QL052 `retired-cloud-simulator`

**IBM cloud simulators were retired.** `ibmq_qasm_simulator` (and the other IBM cloud simulators) were retired on 15 May 2024.

- **Versions:** retired on 2024-05-15. Severity: error.
- **Detects:** string literal `"ibmq_qasm_simulator"` as an argument, default or assigned value.
- **Fix:** Simulate locally: `qiskit_aer.AerSimulator()`, `qiskit.primitives.StatevectorSampler()`, or a fake backend from `qiskit_ibm_runtime.fake_provider` (local testing mode).
- **Autofix:** none (suggestion only).
- **Precision:** very high. The exact string literal `'ibmq_qasm_simulator'` where it is used as a backend name: an argument of a call, a keyword or default value, or the value of an assignment. A comparison (`name != 'ibmq_qasm_simulator'`), a list of names, a docstring, or a longer string that mentions it are not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/guides/local-simulators>

### QL053 `removed-ibm-quantum-channel`

**The ibm_quantum channel was removed.** `QiskitRuntimeService(channel="ibm_quantum")` no longer works (IBM Quantum Platform Classic was shut down on 1 July 2025).

- **Versions:** deprecated in qiskit-ibm-runtime 0.38; removed in qiskit-ibm-runtime 0.41.
- **Detects:** keyword `channel="ibm_quantum"` in `QiskitRuntimeService(...)` / `QiskitRuntimeService.save_account(...)`.
- **Fix:** Use `channel="ibm_quantum_platform"` (the default) with an IBM Cloud API key and instance CRN.
- **Autofix:** none (suggestion only).
- **Precision:** exact. The callee must resolve to `QiskitRuntimeService` (or its `save_account`) and `channel` must be the literal string.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit-ibm-runtime/release-notes>

### QL054 `removed-primitive-session-backend-arguments`

**Sampler/Estimator session= and backend= were removed.** The `session=` and `backend=` arguments of the runtime `Sampler` / `Estimator` were replaced by `mode=`.

- **Versions:** deprecated in qiskit-ibm-runtime 0.24; removed in qiskit-ibm-runtime 0.30.
- **Detects:** keywords `session=` / `backend=` in a call of the runtime primitives.
- **Fix:** `SamplerV2(mode=backend)` / `SamplerV2(mode=session)`; pass a backend object, not its name (strings stopped being accepted in 0.34).
- **Autofix:** renames the keyword to `mode` (not when the value is a string literal, `mode=` is also given, or both `session=` and `backend=` are given).
- **Precision:** exact. The callee must resolve to `qiskit_ibm_runtime.Sampler` / `SamplerV2` / `Estimator` / `EstimatorV2`.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit-ibm-runtime/release-notes>

### QL055 `removed-service-get-backend`

**QiskitRuntimeService.get_backend() was removed.** `QiskitRuntimeService.get_backend()` was replaced by `backend()`.

- **Versions:** deprecated in qiskit-ibm-runtime 0.24; removed in qiskit-ibm-runtime 0.30.
- **Detects:** call of `.get_backend(...)` on a proven `QiskitRuntimeService`.
- **Fix:** `service.backend(name)`.
- **Autofix:** renames the method.
- **Precision:** exact. The receiver must be proven to be a `QiskitRuntimeService`. `get_backend` on Aer, BasicProvider or other providers is still valid and is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit-ibm-runtime/release-notes>

### QL056 `removed-runtime-v1-primitives`

**Runtime V1 primitives were removed.** `qiskit_ibm_runtime.SamplerV1` and `EstimatorV1` no longer exist.

- **Versions:** removed in qiskit-ibm-runtime 0.28.
- **Detects:** import of / attribute access to `qiskit_ibm_runtime.SamplerV1`, `.EstimatorV1`.
- **Fix:** `SamplerV2` / `EstimatorV2` with pubs.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or imported inside `try: ... except ImportError`, is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit-ibm-runtime/release-notes>

## Semantic drift: code that runs into a changed behaviour

### QL070 `v1-result-access-on-v2-result`

**V1 result attribute on a V2 primitive result.** A V2 `PrimitiveResult` has no `quasi_dists`, `values` or `get_counts()`; these raise AttributeError (after the job has run).

- **Versions:** applies from qiskit 1.0. Severity: error.
- **Detects:** `.quasi_dists` / `.get_counts` on a V2 sampler result or pub result; `.values` on a V2 estimator result or pub result.
- **Fix:** Sampler: `result[0].data.<register name>.get_counts()` (`meas` after `measure_all()`, `c` for `QuantumCircuit(n, n)`), or `result[0].join_data().get_counts()`. Estimator: `result[0].data.evs` (and `.stds`).
- **Autofix:** none (suggestion only).
- **Precision:** exact. The object must be proven to come from a V2 primitive: `StatevectorSampler` / `StatevectorEstimator`, `BackendSamplerV2` / `BackendEstimatorV2`, Aer's and the runtime's `SamplerV2` / `EstimatorV2` (and the runtime's unversioned `Sampler` / `Estimator`, which are V2 from qiskit-ibm-runtime 0.28), through `.run(...)` and `.result()`, inline or through variables with one consistent assignment.
- **Sources:** <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#migrate-to-v2>, <https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.primitives.PrimitiveResult>, <https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.primitives.SamplerPubResult>

### QL071 `v1-run-call-on-v2-primitive`

**V1-style run() call on a V2 primitive.** V2 `run()` takes one positional argument, a list of pubs. `run(circuits=...)`, `run(circuit, observable)` and `sampler.run(circuit)` with a bare circuit raise TypeError / ValueError.

- **Versions:** applies from qiskit 1.0. Severity: error.
- **Detects:** on a proven V2 primitive: `run` with the keywords `circuits` / `observables` / `parameter_values` / `parameters`, with two or more positional arguments, or (sampler and estimator) with a proven bare QuantumCircuit as the pubs argument.
- **Fix:** `sampler.run([qc], shots=1024)`, `sampler.run([(qc, parameter_values)])`, `estimator.run([(qc, observable)])`, `estimator.run([(qc, observable, parameter_values)])`.
- **Autofix:** none (suggestion only).
- **Precision:** exact. The object must be proven to come from a V2 primitive: `StatevectorSampler` / `StatevectorEstimator`, `BackendSamplerV2` / `BackendEstimatorV2`, Aer's and the runtime's `SamplerV2` / `EstimatorV2` (and the runtime's unversioned `Sampler` / `Estimator`, which are V2 from qiskit-ibm-runtime 0.28), through `.run(...)` and `.result()`, inline or through variables with one consistent assignment. A bare circuit argument is reported only when it is a proven QuantumCircuit.
- **Sources:** <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#migrate-to-v2>, <https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.primitives.StatevectorSampler>, <https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.primitives.StatevectorEstimator>

### QL072 `measure-all-adds-register`

**measure_all() adds a second classical register.** `measure_all()` on a circuit created with classical bits does not use them: it adds a new register `meas`. Counts keys then read `'11 00'` (new register, a space, the untouched old one) and V2 results have both `data.meas` and an all-zero `data.c`.

- **Versions:** all versions. Severity: warning.
- **Detects:** `qc.measure_all()` on a circuit created with classical bits that nothing else uses.
- **Fix:** Create the circuit without classical bits (`QuantumCircuit(n)`), or call `qc.measure_all(add_bits=False)`, or measure explicitly: `qc.measure(range(n), range(n))`.
- **Autofix:** none (suggestion only).
- **Precision:** very high. Reported only when the circuit name has exactly one assignment, from a `QuantumCircuit(...)` call that certainly creates classical bits (a second positional integer literal > 0, or a `ClassicalRegister(...)` argument); `measure_all()` is called on it without `add_bits=False`; and nothing else can write the original bits or change the registers: no `measure`, `append`, `compose`, `store`, `add_register`, `add_bits`, control flow or `c_if` on the name, and the name is not passed to a function defined in the module or aliased. What is certain is the extra register; whether it breaks the code that reads the results depends on that code, hence a warning.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.QuantumCircuit#measure_all>, <https://quantum.cloud.ibm.com/docs/guides/bit-ordering>

### QL073 `wrong-data-register-name`

**result data accessed under a register that does not exist.** `result[i].data.<name>` exists only for the names of the circuit's classical registers: `meas` after `measure_all()`, `c` for `QuantumCircuit(n, m)`. Any other name raises AttributeError after the job has run.

- **Versions:** applies from qiskit 1.0. Severity: error.
- **Detects:** `<V2 sampler result>[i].data.<attr>` where `<attr>` is not a classical register of pub `i`.
- **Fix:** Use the register name of the circuit that was run (the message lists them), or `result[i].join_data().get_counts()`, which needs no name.
- **Autofix:** none (suggestion only).
- **Precision:** very high. The object must be proven to come from a V2 primitive: `StatevectorSampler` / `StatevectorEstimator`, `BackendSamplerV2` / `BackendEstimatorV2`, Aer's and the runtime's `SamplerV2` / `EstimatorV2` (and the runtime's unversioned `Sampler` / `Estimator`, which are V2 from qiskit-ibm-runtime 0.28), through `.run(...)` and `.result()`, inline or through variables with one consistent assignment. In addition the pub at that index must be written literally in the `run([...])` call and must be a circuit whose classical registers are known: one assignment from `QuantumCircuit(...)` with literal sizes / named `ClassicalRegister`s, followed through `transpile`, `pass_manager.run`, `copy`, `decompose` and `assign_parameters`; no `add_register` / `add_bits` / `measure_active` / `remove_final_measurements`, and the circuit is not passed to a function defined in the module. Anything else: not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.primitives.SamplerPubResult>, <https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features#migrate-to-v2>

### QL074 `discarded-circuit-result`

**Result of a non-in-place circuit method is discarded.** `compose`, `tensor`, `assign_parameters`, `inverse`, `decompose`, `reverse_bits`, `reverse_ops`, `repeat`, `power` and `control` return a new circuit and leave the receiver unchanged. Called as a statement, they do nothing. (`compose` was in-place in early Qiskit code via `+=` / `extend`, which no longer exist.)

- **Versions:** all versions. Severity: warning.
- **Detects:** expression statement `qc.compose(...)` etc. on a proven QuantumCircuit, without `inplace`.
- **Fix:** Assign the result (`qc = qc.compose(other)`), or pass `inplace=True` where the method has it (`compose`, `tensor`, `assign_parameters`).
- **Autofix:** none (suggestion only).
- **Precision:** exact. The receiver must be proven to be a QuantumCircuit: created by `QuantumCircuit(...)` or a circuit-library class, a parameter annotated `QuantumCircuit`, or derived from one by `copy`/`compose`/`transpile`/..., with every assignment to the name in its scope agreeing. The call must be a whole statement and must not pass `inplace` at all. In a notebook the last statement of a cell is exempt (its value is displayed).
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.QuantumCircuit#compose>, <https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.QuantumCircuit#assign_parameters>

### QL075 `inplace-method-returns-none`

**In-place circuit method used for its return value.** `measure_all()`, `measure_active()` and `remove_final_measurements()` work in place by default and return None, as do `compose`, `tensor` and `assign_parameters` with `inplace=True`. Using the return value (`qc = qc.measure_all()`, `qc.measure_all().draw()`) gives None.

- **Versions:** all versions. Severity: error.
- **Detects:** value of `qc.measure_all()` / `measure_active()` / `remove_final_measurements()` without `inplace=False`, or of `compose` / `tensor` / `assign_parameters` with `inplace=True`, on a proven QuantumCircuit.
- **Fix:** Call the method as a statement and keep using the circuit, or pass `inplace=False` (drop `inplace=True`) to get a new circuit.
- **Autofix:** none (suggestion only).
- **Precision:** exact. The receiver must be proven to be a QuantumCircuit: created by `QuantumCircuit(...)` or a circuit-library class, a parameter annotated `QuantumCircuit`, or derived from one by `copy`/`compose`/`transpile`/..., with every assignment to the name in its scope agreeing. `inplace` must be absent (methods that are in place by default) or the literal `True`; a call whose value is not used (a statement of its own) is not reported.
- **Sources:** <https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.QuantumCircuit#measure_all>, <https://quantum.cloud.ibm.com/docs/api/qiskit/qiskit.circuit.QuantumCircuit#assign_parameters>

## Meta

### QL900 `unparsed-cell`

**Notebook cell could not be parsed.** A code cell is not valid Python (after removing IPython magics) and was skipped. The verdict is then at best `inconclusive`.

- **Versions:** all versions. Severity: warning.
- **Detects:** `ast.parse` of the cell fails.
- **Fix:** Fix the syntax error, or move shell / magic code into its own cell.
- **Autofix:** none (suggestion only).
- **Precision:** exact. Reported by Python's own parser.
