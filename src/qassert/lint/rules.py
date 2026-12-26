"""The lint rules: metadata (versions, sources, precision) and detection.

Every rule is checked against primary sources (the Qiskit release notes and migration guides,
the qiskit-ibm-runtime release notes); ``sources`` holds the URLs. ``docs/lint-rules.md`` is the
human-readable version of this table, and a test keeps the two in step.

Detection is on the ``ast`` only (see ``_analysis``). A checker yields :class:`Match` objects;
``_engine`` decides from the target versions whether a rule applies and with which severity.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from qassert.lint._analysis import (
    PASS_MANAGER_FACTORIES,
    QUANTUM_CIRCUIT,
    REGISTER_PRESERVING,
    RUNTIME_SERVICE,
    TRANSPILE,
    Binding,
    Module,
    _keyword,
    is_true,
)

_REL = "https://quantum.cloud.ibm.com/docs/api/qiskit/release-notes/"
_G10 = "https://quantum.cloud.ibm.com/docs/guides/qiskit-1.0-features"
_G20 = "https://quantum.cloud.ibm.com/docs/guides/qiskit-2.0"
_RT = "https://quantum.cloud.ibm.com/docs/api/qiskit-ibm-runtime/release-notes"
_API = "https://quantum.cloud.ibm.com/docs/api/qiskit/"


@dataclass(frozen=True)
class Rule:
    id: str
    name: str            # kebab-case, stable
    title: str
    category: str        # "removal" | "deprecation" | "service" | "semantic" | "meta"
    summary: str
    fix: str             # the concrete suggestion
    sources: tuple[str, ...]
    precision: str       # "exact" | "very high" | "high" + the reason in `precision_note`
    precision_note: str
    detection: str
    package: str = "qiskit"
    deprecated_in: str | None = None
    removed_in: str | None = None
    since: str | None = None      # semantic rules: first version of `package` they apply to
    severity: str | None = None   # fixed severity (semantic / service / meta rules)
    autofix: str | None = None    # what --fix rewrites, when there is a safe rewrite
    retired_on: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id, "name": self.name, "title": self.title, "category": self.category,
            "package": self.package, "deprecated_in": self.deprecated_in, "removed_in": self.removed_in,
            "summary": self.summary, "fix": self.fix, "autofix": self.autofix, "sources": list(self.sources),
            "precision": self.precision, "precision_note": self.precision_note, "detection": self.detection,
        }
        if self.since is not None:
            out["since"] = self.since
        if self.severity is not None:
            out["severity"] = self.severity
        if self.retired_on is not None:
            out["retired_on"] = self.retired_on
        return out


@dataclass
class Edit:
    """Replace the source between two positions (1-based lines, UTF-8 byte columns as in ``ast``)."""

    line: int
    col: int
    end_line: int
    end_col: int
    text: str


@dataclass
class Match:
    rule: str
    node: ast.AST
    message: str
    hint: str | None = None
    edits: list[Edit] | None = None
    fix_description: str | None = None
    data: dict[str, Any] = field(default_factory=dict)
    severity: str | None = None
    #: per-symbol versions, when they differ from the rule's
    deprecated_in: str | None = None
    removed_in: str | None = None
    span: tuple[int, int, int, int] | None = None


_IMPORT_PRECISION = (
    "Imports and attribute chains are resolved through the module's import statements (aliases, `from x import y "
    "as z`, `import a.b as c`, a single `from qiskit import *`). A name that is rebound anywhere in its scope, or "
    "imported inside `try: ... except ImportError`, is not reported."
)
_TYPED = (
    "The receiver must be proven to be a QuantumCircuit: created by `QuantumCircuit(...)` or a circuit-library "
    "class, a parameter annotated `QuantumCircuit`, or derived from one by `copy`/`compose`/`transpile`/..., with "
    "every assignment to the name in its scope agreeing."
)

RULES: dict[str, Rule] = {}


def _rule(**kw: Any) -> None:
    r = Rule(**kw)
    assert r.id not in RULES
    RULES[r.id] = r


_rule(id="QL001", name="removed-execute", title="qiskit.execute() was removed", category="removal",
      deprecated_in="0.46", removed_in="1.0",
      summary="`qiskit.execute` (and `qiskit.execute_function`) no longer exists.",
      fix="Transpile, then run: `backend.run(transpile(qc, backend), shots=...)`, or use a V2 primitive: "
          "`StatevectorSampler().run([qc], shots=...)`.",
      sources=(_REL + "1.0", _REL + "0.46", _G10 + "#execute"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.execute`, `qiskit.execute_function`")
_rule(id="QL002", name="removed-qiskit-aer-alias", title="qiskit.Aer was removed", category="removal",
      deprecated_in="0.46", removed_in="1.0",
      summary="`qiskit.Aer` no longer exists; the object lives in the `qiskit_aer` package.",
      fix="`from qiskit_aer import Aer` (a drop-in replacement), or better `from qiskit_aer import AerSimulator`.",
      autofix="`from qiskit import Aer` -> `from qiskit_aer import Aer` (the release notes call it a drop-in "
              "replacement)",
      sources=(_REL + "1.0", _REL + "0.46", _G10 + "#Aer"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.Aer`")
_rule(id="QL003", name="removed-basicaer", title="qiskit.BasicAer was removed", category="removal",
      deprecated_in="0.46", removed_in="1.0",
      summary="`qiskit.BasicAer` and `qiskit.providers.basicaer` no longer exist.",
      fix="`from qiskit.providers.basic_provider import BasicProvider; backend = "
          "BasicProvider().get_backend('basic_simulator')`, or `qiskit.quantum_info.Statevector` / "
          "`qiskit.primitives.StatevectorSampler`.",
      sources=(_REL + "1.0", _G10 + "#providers.basicaer"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.BasicAer`, `qiskit.providers.basicaer`")
_rule(id="QL004", name="removed-ibmq", title="qiskit.IBMQ was removed", category="removal",
      deprecated_in="0.40", removed_in="1.0",
      summary="`qiskit.IBMQ` and the `qiskit.providers.ibmq` package (qiskit-ibmq-provider) are gone.",
      fix="`from qiskit_ibm_runtime import QiskitRuntimeService; service = QiskitRuntimeService(); "
          "backend = service.backend(name)`.",
      sources=(_REL + "1.0", _REL + "0.40"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.IBMQ`, `qiskit.providers.ibmq`")
_rule(id="QL005", name="removed-providers-aer", title="qiskit.providers.aer was removed", category="removal",
      deprecated_in="0.46", removed_in="1.0",
      summary="Importing Aer through `qiskit.providers.aer` no longer works.",
      fix="Import from `qiskit_aer` instead (same submodules: `qiskit_aer.noise`, `qiskit_aer.primitives`, ...).",
      autofix="`qiskit.providers.aer[.sub]` -> `qiskit_aer[.sub]` in `from ... import ...` and `import ... as ...` "
              "(the release notes call it a drop-in replacement)",
      sources=(_REL + "1.0", _REL + "0.46"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.providers.aer`")
_rule(id="QL006", name="removed-opflow", title="qiskit.opflow was removed", category="removal",
      deprecated_in="0.43", removed_in="1.0",
      summary="The `qiskit.opflow` module (PauliSumOp, StateFn, CircuitSampler, X/Y/Z/I ...) no longer exists.",
      fix="Use `qiskit.quantum_info` (`SparsePauliOp`, `Statevector`, `Operator`) and the primitives.",
      sources=(_REL + "0.43", _G10 + "#qiskit.utils"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.opflow`")
_rule(id="QL007", name="removed-algorithms", title="qiskit.algorithms was removed", category="removal",
      deprecated_in="0.44", removed_in="1.0",
      summary="`qiskit.algorithms` moved to the separate package `qiskit-algorithms`.",
      fix="`pip install qiskit-algorithms` and import from `qiskit_algorithms` (its classes take primitives, "
          "not a QuantumInstance).",
      sources=(_REL + "0.44", _G10 + "#qiskit.utils"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.algorithms`")
_rule(id="QL008", name="removed-quantum-instance", title="QuantumInstance was removed", category="removal",
      deprecated_in="0.43", removed_in="1.0",
      summary="`qiskit.utils.QuantumInstance` (and `qiskit.utils.algorithm_globals`) no longer exists.",
      fix="Pass a primitive (`StatevectorSampler`, `StatevectorEstimator`, or a backend primitive) where a "
          "QuantumInstance was used; `algorithm_globals` is `qiskit_algorithms.utils.algorithm_globals`.",
      sources=(_REL + "0.43", _REL + "0.45"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.utils.QuantumInstance`, `qiskit.utils.quantum_instance`, "
                "`qiskit.utils.algorithm_globals`")
_rule(id="QL009", name="removed-extensions", title="qiskit.extensions was removed", category="removal",
      deprecated_in="0.46", removed_in="1.0",
      summary="`qiskit.extensions` no longer exists; its gates are in `qiskit.circuit.library`.",
      fix="`from qiskit.circuit.library import UnitaryGate` (also Initialize, HamiltonianGate, DiagonalGate, "
          "Isometry, UCGate, UCRXGate ...). `SingleQubitUnitary` -> `UnitaryGate`; `Snapshot` -> Aer's save "
          "instructions.",
      autofix="`from qiskit.extensions import N` -> `from qiskit.circuit.library import N` for the classes the "
              "release notes list as moved",
      sources=(_REL + "1.0", _G10 + "#qiskit.extensions"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.extensions`")
_rule(id="QL010", name="removed-tools", title="qiskit.tools was removed", category="removal",
      deprecated_in="0.46", removed_in="1.0",
      summary="`qiskit.tools` (`job_monitor`, `qiskit.tools.jupyter`, `qiskit.tools.visualization`, "
              "`qiskit.tools.events`) no longer exists.",
      fix="`qiskit.tools.visualization` -> `qiskit.visualization`; `qiskit.tools.parallel_map` -> "
          "`qiskit.utils.parallel_map`; `job_monitor(job)` -> `job.status()` / `job.result()` (it blocks).",
      autofix="`qiskit.tools.visualization` -> `qiskit.visualization`; `from qiskit.tools import parallel_map` "
              "-> `from qiskit.utils import parallel_map`",
      sources=(_REL + "1.0", _G10 + "#qiskit.tools"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.tools`")
_rule(id="QL011", name="removed-test", title="qiskit.test is not public any more", category="removal",
      deprecated_in="0.46", removed_in="1.0",
      summary="`qiskit.test` (QiskitTestCase, `qiskit.test.mock`) was removed from the public package.",
      fix="Use `unittest.TestCase` / pytest; fake backends: `qiskit_ibm_runtime.fake_provider` or "
          "`qiskit.providers.fake_provider.GenericBackendV2`.",
      sources=(_REL + "1.0", _G10 + "#qiskit.test"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.test`")
_rule(id="QL012", name="removed-fake-backends", title="Fake backends left qiskit.providers.fake_provider",
      category="removal", removed_in="1.0",
      summary="The snapshot fake backends (`FakeManila`, `FakeSherbrooke`, `FakeProvider` ...) moved to "
              "qiskit-ibm-runtime.",
      fix="`from qiskit_ibm_runtime.fake_provider import FakeManilaV2` (pip install qiskit-ibm-runtime), or "
          "`qiskit.providers.fake_provider.GenericBackendV2(num_qubits=...)`.",
      sources=(_REL + "1.0", _G10 + "#fake-backends-runtime"),
      precision="exact",
      precision_note=_IMPORT_PRECISION + " Only names starting with `Fake` (and the `backends` / `fake_backends` "
                     "submodules) are reported; `GenericBackendV2` is not.",
      detection="import of / attribute access to `qiskit.providers.fake_provider.Fake*` other than the generic "
                "V1 fakes of Qiskit 1.x (those are QL035)")
_rule(id="QL013", name="removed-quantum-info-synthesis", title="qiskit.quantum_info.synthesis was removed",
      category="removal", deprecated_in="0.46", removed_in="1.0",
      summary="`qiskit.quantum_info.synthesis` moved to `qiskit.synthesis`.",
      fix="`from qiskit.synthesis import OneQubitEulerDecomposer, TwoQubitBasisDecomposer, XXDecomposer, "
          "two_qubit_cnot_decompose`.",
      autofix="`from qiskit.quantum_info.synthesis import N` -> `from qiskit.synthesis import N` for the four "
              "objects the release notes list as moved",
      sources=(_REL + "1.0", _REL + "0.46"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.quantum_info.synthesis`")
_rule(id="QL014", name="removed-circuit-qasm", title="QuantumCircuit.qasm() was removed", category="removal",
      deprecated_in="0.46", removed_in="1.0",
      summary="`QuantumCircuit.qasm()` no longer exists.",
      fix="`from qiskit import qasm2; text = qasm2.dumps(qc)` (or `qasm2.dump(qc, path)`; OpenQASM 3: "
          "`qiskit.qasm3.dumps(qc)`).",
      sources=(_REL + "0.46", _G10 + "#QuantumCircuit.qasm"),
      precision="exact", precision_note=_TYPED,
      detection="call of `.qasm(...)` on a proven QuantumCircuit")
_rule(id="QL015", name="removed-duplicate-gate-methods", title="Duplicate gate methods were removed",
      category="removal", deprecated_in="0.45", removed_in="1.0",
      summary="`QuantumCircuit.cnot`, `.toffoli`, `.fredkin`, `.mct` and `.i` no longer exist.",
      fix="`cnot` -> `cx`, `toffoli` -> `ccx`, `fredkin` -> `cswap`, `mct` -> `mcx`, `i` -> `id` (same arguments).",
      autofix="renames the method (the removed methods were aliases with the same signature)",
      sources=(_REL + "1.0", _REL + "0.45", _G10 + "#QuantumCircuit-gates"),
      precision="exact",
      precision_note=_TYPED + " When the receiver is not proven (e.g. an un-annotated function parameter), "
                     "`cnot` / `toffoli` / `fredkin` / `mct` are still reported, but only as `info` without "
                     "autofix, and only in a module that imports qiskit and no other circuit framework "
                     "(Braket circuits have `.cnot` and `.i`); `.i` is never reported unproven.",
      detection="call of `.cnot` / `.toffoli` / `.fredkin` / `.mct` / `.i` on a proven QuantumCircuit")
_rule(id="QL016", name="removed-bind-parameters", title="QuantumCircuit.bind_parameters() was removed",
      category="removal", deprecated_in="0.45", removed_in="1.0",
      summary="`QuantumCircuit.bind_parameters` no longer exists.",
      fix="`qc.assign_parameters(values)` (a drop-in replacement with its defaults).",
      autofix="renames the method when it is called with positional arguments only",
      sources=(_REL + "1.0", _REL + "0.45"),
      precision="exact",
      precision_note=_TYPED + " With an unproven receiver it is reported as `info` (see QL015).",
      detection="call of `.bind_parameters(...)` on a proven QuantumCircuit")
_rule(id="QL017", name="removed-u1-u2-u3-methods", title="QuantumCircuit.u1/u2/u3/cu1/cu3/mcu1 were removed",
      category="removal", deprecated_in="0.23", removed_in="0.40",
      summary="The circuit methods `u1`, `u2`, `u3`, `cu1`, `cu3`, `mcu1` no longer exist (deprecated in Qiskit "
              "Terra 0.16 = Qiskit 0.23, removed in Terra 0.23 = Qiskit 0.40).",
      fix="`u1(l, q)` -> `p(l, q)`; `u3(t, p, l, q)` -> `u(t, p, l, q)`; `u2(p, l, q)` -> `u(pi/2, p, l, q)`; "
          "`cu1(l, c, t)` -> `cp(l, c, t)`; `cu3(t, p, l, c, t)` -> `cu(t, p, l, 0, c, t)`; `mcu1` -> `mcp`.",
      autofix="`u1` -> `p`, `u3` -> `u`, `cu1` -> `cp`, `mcu1` -> `mcp` (identical matrices and argument order); "
              "`u2` and `cu3` need new arguments and are not rewritten",
      sources=(_REL + "0.40",),
      precision="exact",
      precision_note=_TYPED + " With an unproven receiver it is reported as `info` (see QL015).",
      detection="call of `.u1` / `.u2` / `.u3` / `.cu1` / `.cu3` / `.mcu1` on a proven QuantumCircuit")
_rule(id="QL018", name="removed-extension-methods", title="Extension circuit methods were removed",
      category="removal", deprecated_in="0.46", removed_in="1.0",
      summary="`QuantumCircuit.squ`, `.diagonal`, `.hamiltonian`, `.isometry` / `.iso`, `.uc`, `.ucrx`, `.ucry`, "
              "`.ucrz` and `.snapshot` no longer exist.",
      fix="Append the gate: `qc.append(DiagonalGate(diag), qubits)`, `HamiltonianGate`, `Isometry`, `UCGate`, "
          "`UCRXGate` / `UCRYGate` / `UCRZGate`, `UnitaryGate` (all in `qiskit.circuit.library`); snapshots: "
          "Aer's `save_statevector()` etc.",
      sources=(_REL + "1.0",),
      precision="exact", precision_note=_TYPED,
      detection="call of one of these methods on a proven QuantumCircuit")
_rule(id="QL019", name="removed-transpiler-passes-1-0", title="Transpiler passes removed in Qiskit 1.0",
      category="removal", deprecated_in="0.45", removed_in="1.0",
      summary="`Unroller`, `NoiseAdaptiveLayout` and `CrosstalkAdaptiveSchedule` no longer exist.",
      fix="`Unroller(basis)` -> `BasisTranslator(SessionEquivalenceLibrary, basis)` (after "
          "`UnrollCustomDefinitions`); `NoiseAdaptiveLayout` -> `VF2Layout` / `VF2PostLayout`.",
      sources=(_REL + "1.0", _REL + "0.46", _G10 + "#transpiler.passes"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to these classes in `qiskit.transpiler.passes`")
_rule(id="QL020", name="removed-aqua", title="Qiskit Aqua is gone", category="removal",
      deprecated_in="0.25", removed_in="0.33",
      summary="`qiskit.aqua` and its application modules (`qiskit.chemistry`, `qiskit.finance`, `qiskit.ml`, "
              "`qiskit.optimization`) were deprecated in Qiskit 0.25 and left the Qiskit package in 0.33.",
      fix="Use `qiskit_algorithms`, `qiskit_nature`, `qiskit_finance`, `qiskit_machine_learning`, "
          "`qiskit_optimization` (separate packages) and `qiskit.quantum_info` for operators.",
      sources=(_REL + "0.25", _REL + "0.33"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.aqua`, `qiskit.chemistry`, `qiskit.finance`, "
                "`qiskit.ml`, `qiskit.optimization`")
_rule(id="QL021", name="removed-ignis", title="Qiskit Ignis is gone", category="removal",
      deprecated_in="0.33", removed_in="0.37",
      summary="`qiskit.ignis` was deprecated in Qiskit 0.33 and left the Qiskit package in 0.37.",
      fix="Use `qiskit_experiments` (pip install qiskit-experiments).",
      sources=(_REL + "0.33", _REL + "0.37"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.ignis`")

_rule(id="QL030", name="removed-c-if", title="c_if() was removed", category="removal",
      deprecated_in="1.3", removed_in="2.0",
      summary="`Instruction.c_if` / `InstructionSet.c_if` no longer exist.",
      fix="Wrap the gate in `with qc.if_test((clbit_or_register, value)):`.",
      sources=(_REL + "2.0", _REL + "1.3", _G20),
      precision="very high",
      precision_note="Any call of a method named `c_if` in a module that imports qiskit; the receiver is not "
                     "typed, because `c_if` is called on the value a gate method returns. No other library in "
                     "the Qiskit ecosystem uses the name.",
      detection="call of `.c_if(...)` in a module that imports qiskit")
_rule(id="QL031", name="removed-instruction-condition", title="Instruction.condition was removed",
      category="removal", deprecated_in="1.3", removed_in="2.0",
      summary="`Instruction.condition` and `Instruction.condition_bits` no longer exist.",
      fix="Conditions are `IfElseOp` instructions now: test `isinstance(inst.operation, IfElseOp)` and read "
          "`inst.operation.condition` only there, or use `inst.operation.name == 'if_else'`.",
      sources=(_REL + "2.0", _REL + "1.3"),
      precision="high",
      precision_note="Reported for `<x>.operation.condition`, and for `.condition_bits` on anything, in a module "
                     "that imports qiskit. `IfElseOp.condition` and `WhileLoopOp.condition` still exist, so "
                     "code that reads `.operation.condition` only after checking for a control-flow operation "
                     "is a false positive; the rule therefore stays silent when the enclosing function or "
                     "module mentions `IfElseOp`, `WhileLoopOp` or `ControlFlowOp`, or compares an operation "
                     "name with `'if_else'` / `'while_loop'`.",
      detection="attribute `.operation.condition` or `.condition_bits` in a module that imports qiskit")
_rule(id="QL032", name="removed-v1-primitives", title="V1 primitives were removed", category="removal",
      deprecated_in="1.2", removed_in="2.0",
      summary="`qiskit.primitives.Sampler`, `Estimator`, `BackendSampler`, `BackendEstimator` and the aliases "
              "`BaseSampler` / `BaseEstimator` no longer exist.",
      fix="`Sampler` -> `StatevectorSampler`, `Estimator` -> `StatevectorEstimator`, `BackendSampler` -> "
          "`BackendSamplerV2`, `BackendEstimator` -> `BackendEstimatorV2`. V2 takes a list of pubs "
          "(`sampler.run([qc])`, `estimator.run([(qc, observable)])`) and returns `result[0].data.<register>"
          ".get_counts()` / `result[0].data.evs`; circuits must contain their measurements.",
      sources=(_REL + "2.0", _REL + "1.2", _G10 + "#migrate-to-v2"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to these names in `qiskit.primitives`")
_rule(id="QL033", name="removed-pulse", title="Qiskit Pulse was removed", category="removal",
      deprecated_in="1.3", removed_in="2.0",
      summary="`qiskit.pulse`, `qiskit.scheduler`, `schedule()` / `sequence()`, circuit calibrations "
              "(`add_calibration`, `.calibrations`) and the pulse transpiler passes no longer exist.",
      fix="There is no replacement in Qiskit; pulse-level work moved to Qiskit Dynamics. Use fractional gates "
          "on IBM backends instead of calibrations.",
      sources=(_REL + "2.0", _REL + "1.3", "https://quantum.cloud.ibm.com/docs/guides/pulse-migration"),
      precision="exact",
      precision_note=_IMPORT_PRECISION + " `add_calibration` / `.calibrations` need a proven QuantumCircuit.",
      detection="import of / attribute access to `qiskit.pulse`, `qiskit.scheduler`, `qiskit.schedule`, "
                "`qiskit.sequence`, `qiskit.compiler.schedule` / `.sequence`, the pulse passes; "
                "`qc.add_calibration(...)` and `qc.calibrations` on a proven QuantumCircuit")
_rule(id="QL034", name="removed-assemble-qobj", title="assemble() and Qobj were removed", category="removal",
      deprecated_in="1.2", removed_in="2.0",
      summary="`qiskit.assemble`, `qiskit.assembler` and `qiskit.qobj` no longer exist.",
      fix="Pass circuits directly: `backend.run(transpile(qc, backend))` or a primitive's `run([...])`.",
      sources=(_REL + "2.0", _REL + "1.2"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit.assemble`, `qiskit.compiler.assemble`, "
                "`qiskit.assembler`, `qiskit.qobj`")
_rule(id="QL035", name="removed-backend-v1", title="The BackendV1 model was removed", category="removal",
      deprecated_in="1.2", removed_in="2.0",
      summary="`BackendV1`, `qiskit.providers.models` (`BackendConfiguration`, `BackendProperties` ...), "
              "`BackendV2Converter`, `convert_to_target` and the V1 fake backends (`Fake5QV1`, `Fake20QV1`, "
              "`Fake7QPulseV1` ...) no longer exist.",
      fix="Use `BackendV2` and its `target` (`backend.target`, `backend.num_qubits`, "
          "`backend.target[gate][qargs].error`); for tests `GenericBackendV2(num_qubits=...)`.",
      sources=(_REL + "2.0", _REL + "1.2", "https://quantum.cloud.ibm.com/docs/guides/qiskit-backendv1-to-v2"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to these names")
_rule(id="QL036", name="removed-transpile-arguments", title="transpile() arguments were removed",
      category="removal", deprecated_in="1.3", removed_in="2.0",
      summary="`backend_properties`, `instruction_durations`, `timing_constraints` and `inst_map` are no longer "
              "accepted by `transpile()` and `generate_preset_pass_manager()`.",
      fix="Pass `backend=` or `target=`; build a target with "
          "`Target.from_configuration(..., instruction_durations=..., timing_constraints=...)`.",
      sources=(_REL + "2.0", _REL + "1.3", _G20),
      precision="exact",
      precision_note="The called function must resolve through imports to `qiskit.transpile` / "
                     "`qiskit.compiler.transpile` / `generate_preset_pass_manager`; the keyword must be written "
                     "literally (`**kwargs` is not followed).",
      detection="these keyword arguments in a call of `transpile` / `generate_preset_pass_manager`")
_rule(id="QL037", name="removed-transpiler-passes-2-0", title="Transpiler passes removed in Qiskit 2.0",
      category="removal", deprecated_in="1.3", removed_in="2.0",
      summary="`StochasticSwap`, `CXCancellation`, `ConvertConditionsToIfOps`, `ASAPSchedule`, `ALAPSchedule`, "
              "`DynamicalDecoupling` and `AlignMeasures` no longer exist.",
      fix="`StochasticSwap` -> `SabreSwap`; `CXCancellation()` -> `InverseCancellation([CXGate()])`; "
          "`ASAPSchedule` / `ALAPSchedule` -> `ASAPScheduleAnalysis` / `ALAPScheduleAnalysis` + `PadDelay`; "
          "`DynamicalDecoupling` -> `PadDynamicalDecoupling`; `AlignMeasures` -> `ConstrainedReschedule`.",
      sources=(_REL + "2.0", _REL + "1.3", _REL + "1.1"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to these classes in `qiskit.transpiler.passes`")
_rule(id="QL038", name="removed-modules-2-0", title="Modules removed in Qiskit 2.0", category="removal",
      deprecated_in="1.3", removed_in="2.0",
      summary="`qiskit.circuit.classicalfunction` (deprecated in 1.4) and `qiskit.result.mitigation` / "
              "`LocalReadoutMitigator` / `CorrelatedReadoutMitigator` (deprecated in 1.3) no longer exist.",
      fix="`classicalfunction` -> `qiskit.circuit.library.PhaseOracleGate` / `BitFlipOracleGate`; readout "
          "mitigation -> the `mthree` package or qiskit-experiments.",
      sources=(_REL + "2.0", _REL + "1.4", _REL + "1.3"),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to these modules and classes")
_rule(id="QL039", name="deprecated-library-circuit-classes", title="Circuit-library circuit classes are deprecated",
      category="deprecation", deprecated_in="2.1", removed_in="3.0",
      summary="The `QuantumCircuit` subclasses of `qiskit.circuit.library` named in the 2.1 release notes "
              "(`QFT`, `TwoLocal`, `EfficientSU2`, `RealAmplitudes`, `ZZFeatureMap`, `QuantumVolume`, "
              "`EvolvedOperatorAnsatz`, `MCXGrayCode`, `MCXRecursive`, `MCXVChain`, `BlueprintCircuit`) are "
              "deprecated and will be removed in Qiskit 3.0.",
      fix="`QFT` -> `QFTGate`; `TwoLocal` -> `n_local()`; `EfficientSU2` -> `efficient_su2()`; `RealAmplitudes` "
          "-> `real_amplitudes()`; `ZZFeatureMap` -> `zz_feature_map()`; `QuantumVolume` -> `quantum_volume()`; "
          "`EvolvedOperatorAnsatz` -> `evolved_operator_ansatz()`.",
      sources=(_REL + "2.1",),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to these classes in `qiskit.circuit.library`")

_rule(id="QL050", name="deprecated-ibm-provider", title="qiskit-ibm-provider is deprecated",
      category="deprecation", package="qiskit-ibm-provider", deprecated_in="0.11",
      summary="The `qiskit_ibm_provider` package (`IBMProvider`) was deprecated in its release 0.11.0 (April "
              "2024) and is no longer supported.",
      fix="`from qiskit_ibm_runtime import QiskitRuntimeService; service = QiskitRuntimeService(); backend = "
          "service.backend(name)`, then the V2 primitives.",
      sources=("https://github.com/Qiskit/qiskit-ibm-provider#readme",),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit_ibm_provider`")
_rule(id="QL051", name="removed-ibm-backend-run", title="backend.run() on IBM backends was removed",
      category="removal", package="qiskit-ibm-runtime", deprecated_in="0.23", removed_in="0.35",
      summary="`IBMBackend.run()` no longer exists: IBM hardware only accepts primitives.",
      fix="`from qiskit_ibm_runtime import SamplerV2; job = SamplerV2(mode=backend).run([isa_circuit])` "
          "(transpile to the backend first).",
      sources=(_RT,),
      precision="exact",
      precision_note="The receiver must be proven to come from `QiskitRuntimeService(...).backend(...)` / "
                     "`.least_busy(...)` (the service and the backend may be held in variables with a single "
                     "consistent assignment). `backend.run` on Aer, fake or third-party backends is not reported.",
      detection="call of `.run(...)` on a backend obtained from a `QiskitRuntimeService`")
_rule(id="QL052", name="retired-cloud-simulator", title="IBM cloud simulators were retired", category="service",
      package="ibm-quantum-platform", severity="error", retired_on="2024-05-15",
      summary="`ibmq_qasm_simulator` (and the other IBM cloud simulators) were retired on 15 May 2024.",
      fix="Simulate locally: `qiskit_aer.AerSimulator()`, `qiskit.primitives.StatevectorSampler()`, or a fake "
          "backend from `qiskit_ibm_runtime.fake_provider` (local testing mode).",
      sources=("https://quantum.cloud.ibm.com/docs/guides/local-simulators",),
      precision="very high",
      precision_note="The exact string literal `'ibmq_qasm_simulator'` where it is used as a backend name: an "
                     "argument of a call, a keyword or default value, or the value of an assignment. A "
                     "comparison (`name != 'ibmq_qasm_simulator'`), a list of names, a docstring, or a longer "
                     "string that mentions it are not reported.",
      detection="string literal `\"ibmq_qasm_simulator\"` as an argument, default or assigned value")
_rule(id="QL053", name="removed-ibm-quantum-channel", title="The ibm_quantum channel was removed",
      category="removal", package="qiskit-ibm-runtime", deprecated_in="0.38", removed_in="0.41",
      summary="`QiskitRuntimeService(channel=\"ibm_quantum\")` no longer works (IBM Quantum Platform Classic was "
              "shut down on 1 July 2025).",
      fix="Use `channel=\"ibm_quantum_platform\"` (the default) with an IBM Cloud API key and instance CRN.",
      sources=(_RT,),
      precision="exact",
      precision_note="The callee must resolve to `QiskitRuntimeService` (or its `save_account`) and `channel` "
                     "must be the literal string.",
      detection="keyword `channel=\"ibm_quantum\"` in `QiskitRuntimeService(...)` / "
                "`QiskitRuntimeService.save_account(...)`")
_rule(id="QL054", name="removed-primitive-session-backend-arguments",
      title="Sampler/Estimator session= and backend= were removed", category="removal",
      package="qiskit-ibm-runtime", deprecated_in="0.24", removed_in="0.30",
      summary="The `session=` and `backend=` arguments of the runtime `Sampler` / `Estimator` were replaced by "
              "`mode=`.",
      fix="`SamplerV2(mode=backend)` / `SamplerV2(mode=session)`; pass a backend object, not its name "
          "(strings stopped being accepted in 0.34).",
      autofix="renames the keyword to `mode` (not when the value is a string literal, `mode=` is also given, or "
              "both `session=` and `backend=` are given)",
      sources=(_RT,),
      precision="exact",
      precision_note="The callee must resolve to `qiskit_ibm_runtime.Sampler` / `SamplerV2` / `Estimator` / "
                     "`EstimatorV2`.",
      detection="keywords `session=` / `backend=` in a call of the runtime primitives")
_rule(id="QL055", name="removed-service-get-backend", title="QiskitRuntimeService.get_backend() was removed",
      category="removal", package="qiskit-ibm-runtime", deprecated_in="0.24", removed_in="0.30",
      summary="`QiskitRuntimeService.get_backend()` was replaced by `backend()`.",
      fix="`service.backend(name)`.",
      autofix="renames the method",
      sources=(_RT,),
      precision="exact",
      precision_note="The receiver must be proven to be a `QiskitRuntimeService`. `get_backend` on Aer, "
                     "BasicProvider or other providers is still valid and is not reported.",
      detection="call of `.get_backend(...)` on a proven `QiskitRuntimeService`")
_rule(id="QL056", name="removed-runtime-v1-primitives", title="Runtime V1 primitives were removed",
      category="removal", package="qiskit-ibm-runtime", removed_in="0.28",
      summary="`qiskit_ibm_runtime.SamplerV1` and `EstimatorV1` no longer exist.",
      fix="`SamplerV2` / `EstimatorV2` with pubs.",
      sources=(_RT,),
      precision="exact", precision_note=_IMPORT_PRECISION,
      detection="import of / attribute access to `qiskit_ibm_runtime.SamplerV1`, `.EstimatorV1`")

_V2_CHAIN = (
    "The object must be proven to come from a V2 primitive: `StatevectorSampler` / `StatevectorEstimator`, "
    "`BackendSamplerV2` / `BackendEstimatorV2`, Aer's and the runtime's `SamplerV2` / `EstimatorV2` (and the "
    "runtime's unversioned `Sampler` / `Estimator`, which are V2 from qiskit-ibm-runtime 0.28), through "
    "`.run(...)` and `.result()`, inline or through variables with one consistent assignment."
)
_rule(id="QL070", name="v1-result-access-on-v2-result", title="V1 result attribute on a V2 primitive result",
      category="semantic", since="1.0", severity="error",
      summary="A V2 `PrimitiveResult` has no `quasi_dists`, `values` or `get_counts()`; these raise "
              "AttributeError (after the job has run).",
      fix="Sampler: `result[0].data.<register name>.get_counts()` (`meas` after `measure_all()`, `c` for "
          "`QuantumCircuit(n, n)`), or `result[0].join_data().get_counts()`. Estimator: `result[0].data.evs` "
          "(and `.stds`).",
      sources=(_G10 + "#migrate-to-v2", _API + "qiskit.primitives.PrimitiveResult",
               _API + "qiskit.primitives.SamplerPubResult"),
      precision="exact", precision_note=_V2_CHAIN,
      detection="`.quasi_dists` / `.get_counts` on a V2 sampler result or pub result; `.values` on a V2 "
                "estimator result or pub result")
_rule(id="QL071", name="v1-run-call-on-v2-primitive", title="V1-style run() call on a V2 primitive",
      category="semantic", since="1.0", severity="error",
      summary="V2 `run()` takes one positional argument, a list of pubs. `run(circuits=...)`, "
              "`run(circuit, observable)` and `sampler.run(circuit)` with a bare circuit raise TypeError / "
              "ValueError.",
      fix="`sampler.run([qc], shots=1024)`, `sampler.run([(qc, parameter_values)])`, "
          "`estimator.run([(qc, observable)])`, `estimator.run([(qc, observable, parameter_values)])`.",
      sources=(_G10 + "#migrate-to-v2", _API + "qiskit.primitives.StatevectorSampler",
               _API + "qiskit.primitives.StatevectorEstimator"),
      precision="exact",
      precision_note=_V2_CHAIN + " A bare circuit argument is reported only when it is a proven QuantumCircuit.",
      detection="on a proven V2 primitive: `run` with the keywords `circuits` / `observables` / "
                "`parameter_values` / `parameters`, with two or more positional arguments, or (sampler and "
                "estimator) with a proven bare QuantumCircuit as the pubs argument")
_rule(id="QL072", name="measure-all-adds-register", title="measure_all() adds a second classical register",
      category="semantic", severity="warning",
      summary="`measure_all()` on a circuit created with classical bits does not use them: it adds a new "
              "register `meas`. Counts keys then read `'11 00'` (new register, a space, the untouched old one) "
              "and V2 results have both `data.meas` and an all-zero `data.c`.",
      fix="Create the circuit without classical bits (`QuantumCircuit(n)`), or call "
          "`qc.measure_all(add_bits=False)`, or measure explicitly: `qc.measure(range(n), range(n))`.",
      sources=(_API + "qiskit.circuit.QuantumCircuit#measure_all",
               "https://quantum.cloud.ibm.com/docs/guides/bit-ordering"),
      precision="very high",
      precision_note="Reported only when the circuit name has exactly one assignment, from a "
                     "`QuantumCircuit(...)` call that certainly creates classical bits (a second positional "
                     "integer literal > 0, or a `ClassicalRegister(...)` argument); `measure_all()` is called "
                     "on it without `add_bits=False`; and nothing else can write the original bits or change "
                     "the registers: no `measure`, `append`, `compose`, `store`, `add_register`, `add_bits`, "
                     "control flow or `c_if` on the name, and the name is not passed to a function defined in "
                     "the module or aliased. What is certain is the extra register; whether it breaks the "
                     "code that reads the results depends on that code, hence a warning.",
      detection="`qc.measure_all()` on a circuit created with classical bits that nothing else uses")
_rule(id="QL073", name="wrong-data-register-name", title="result data accessed under a register that does not exist",
      category="semantic", since="1.0", severity="error",
      summary="`result[i].data.<name>` exists only for the names of the circuit's classical registers: `meas` "
              "after `measure_all()`, `c` for `QuantumCircuit(n, m)`. Any other name raises AttributeError "
              "after the job has run.",
      fix="Use the register name of the circuit that was run (the message lists them), or "
          "`result[i].join_data().get_counts()`, which needs no name.",
      sources=(_API + "qiskit.primitives.SamplerPubResult", _G10 + "#migrate-to-v2"),
      precision="very high",
      precision_note=_V2_CHAIN + " In addition the pub at that index must be written literally in the `run([...])` "
                     "call and must be a circuit whose classical registers are known: one assignment from "
                     "`QuantumCircuit(...)` with literal sizes / named `ClassicalRegister`s, followed through "
                     "`transpile`, `pass_manager.run`, `copy`, `decompose` and `assign_parameters`; no "
                     "`add_register` / `add_bits` / `measure_active` / `remove_final_measurements`, and the "
                     "circuit is not passed to a function defined in the module. Anything else: not reported.",
      detection="`<V2 sampler result>[i].data.<attr>` where `<attr>` is not a classical register of pub `i`")
_rule(id="QL074", name="discarded-circuit-result", title="Result of a non-in-place circuit method is discarded",
      category="semantic", severity="warning",
      summary="`compose`, `tensor`, `assign_parameters`, `inverse`, `decompose`, `reverse_bits`, `reverse_ops`, "
              "`repeat`, `power` and `control` return a new circuit and leave the receiver unchanged. Called as "
              "a statement, they do nothing. (`compose` was in-place in early Qiskit code via `+=` / `extend`, "
              "which no longer exist.)",
      fix="Assign the result (`qc = qc.compose(other)`), or pass `inplace=True` where the method has it "
          "(`compose`, `tensor`, `assign_parameters`).",
      sources=(_API + "qiskit.circuit.QuantumCircuit#compose", _API + "qiskit.circuit.QuantumCircuit#assign_parameters"),
      precision="exact",
      precision_note=_TYPED + " The call must be a whole statement and must not pass `inplace` at all. In a "
                     "notebook the last statement of a cell is exempt (its value is displayed).",
      detection="expression statement `qc.compose(...)` etc. on a proven QuantumCircuit, without `inplace`")
_rule(id="QL075", name="inplace-method-returns-none", title="In-place circuit method used for its return value",
      category="semantic", severity="error",
      summary="`measure_all()`, `measure_active()` and `remove_final_measurements()` work in place by default and "
              "return None, as do `compose`, `tensor` and `assign_parameters` with `inplace=True`. Using the "
              "return value (`qc = qc.measure_all()`, `qc.measure_all().draw()`) gives None.",
      fix="Call the method as a statement and keep using the circuit, or pass `inplace=False` (drop "
          "`inplace=True`) to get a new circuit.",
      sources=(_API + "qiskit.circuit.QuantumCircuit#measure_all",
               _API + "qiskit.circuit.QuantumCircuit#assign_parameters"),
      precision="exact",
      precision_note=_TYPED + " `inplace` must be absent (methods that are in place by default) or the literal "
                     "`True`; a call whose value is not used (a statement of its own) is not reported.",
      detection="value of `qc.measure_all()` / `measure_active()` / `remove_final_measurements()` without "
                "`inplace=False`, or of `compose` / `tensor` / `assign_parameters` with `inplace=True`, on a "
                "proven QuantumCircuit")
_rule(id="QL900", name="unparsed-cell", title="Notebook cell could not be parsed", category="meta",
      severity="warning",
      summary="A code cell is not valid Python (after removing IPython magics) and was skipped. The verdict is "
              "then at best `inconclusive`.",
      fix="Fix the syntax error, or move shell / magic code into its own cell.",
      sources=(), precision="exact", precision_note="Reported by Python's own parser.",
      detection="`ast.parse` of the cell fails")


# --------------------------------------------------------------------------------------------
# Name rules: removed / deprecated modules, classes and functions
# --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class _Name:
    rule: str
    what: str | None = None           # how to call the thing in the message (default: the dotted name)
    hint: str | None = None           # replaces the rule's general fix text
    deprecated_in: str | None = None
    removed_in: str | None = None


_P = "qiskit.transpiler.passes."
_L = "qiskit.circuit.library."
NAMES: dict[str, _Name] = {
    "qiskit.execute": _Name("QL001"),
    "qiskit.execute_function": _Name("QL001"),
    "qiskit.Aer": _Name("QL002"),
    "qiskit.BasicAer": _Name("QL003"),
    "qiskit.providers.basicaer": _Name("QL003"),
    "qiskit.IBMQ": _Name("QL004"),
    "qiskit.providers.ibmq": _Name("QL004"),
    "qiskit.providers.aer": _Name("QL005"),
    "qiskit.opflow": _Name("QL006"),
    "qiskit.algorithms": _Name("QL007"),
    "qiskit.utils.QuantumInstance": _Name("QL008"),
    "qiskit.utils.quantum_instance": _Name("QL008"),
    "qiskit.utils.algorithm_globals": _Name(
        "QL008", deprecated_in="0.45",
        hint="`from qiskit_algorithms.utils import algorithm_globals` (pip install qiskit-algorithms), or "
             "seed numpy directly."),
    "qiskit.extensions": _Name("QL009"),
    "qiskit.tools": _Name("QL010"),
    "qiskit.test": _Name("QL011"),
    "qiskit.quantum_info.synthesis": _Name("QL013"),
    _P + "Unroller": _Name("QL019", hint="`BasisTranslator(SessionEquivalenceLibrary, basis_gates)` after "
                                         "`UnrollCustomDefinitions(SessionEquivalenceLibrary, basis_gates)`."),
    _P + "NoiseAdaptiveLayout": _Name("QL019", deprecated_in="0.46", hint="Use `VF2Layout` / `VF2PostLayout`."),
    _P + "CrosstalkAdaptiveSchedule": _Name("QL019", deprecated_in="0.46", hint="There is no replacement."),
    "qiskit.aqua": _Name("QL020"),
    "qiskit.chemistry": _Name("QL020"),
    "qiskit.finance": _Name("QL020"),
    "qiskit.ml": _Name("QL020"),
    "qiskit.optimization": _Name("QL020"),
    "qiskit.ignis": _Name("QL021"),
    "qiskit.primitives.Sampler": _Name("QL032", hint="`from qiskit.primitives import StatevectorSampler`; "
                                       "`job = StatevectorSampler().run([qc], shots=1024)`; "
                                       "`counts = job.result()[0].data.meas.get_counts()` (the circuit must "
                                       "contain its measurements; `meas` is the register `measure_all()` adds)."),
    "qiskit.primitives.Estimator": _Name("QL032", hint="`from qiskit.primitives import StatevectorEstimator`; "
                                         "`job = StatevectorEstimator().run([(qc, observable)])`; "
                                         "`value = job.result()[0].data.evs`."),
    "qiskit.primitives.BackendSampler": _Name("QL032", hint="`BackendSamplerV2(backend=backend)`; run pubs: "
                                              "`.run([qc])`, read `result[0].data.<register>.get_counts()`."),
    "qiskit.primitives.BackendEstimator": _Name("QL032", hint="`BackendEstimatorV2(backend=backend)`; run pubs: "
                                                "`.run([(qc, observable)])`, read `result[0].data.evs`."),
    "qiskit.primitives.BaseSampler": _Name("QL032", hint="`BaseSamplerV2` (or `BaseSamplerV1`, which still exists)."),
    "qiskit.primitives.BaseEstimator": _Name("QL032",
                                             hint="`BaseEstimatorV2` (or `BaseEstimatorV1`, which still exists)."),
    "qiskit.pulse": _Name("QL033"),
    "qiskit.scheduler": _Name("QL033"),
    "qiskit.schedule": _Name("QL033"),
    "qiskit.sequence": _Name("QL033"),
    "qiskit.compiler.schedule": _Name("QL033"),
    "qiskit.compiler.sequence": _Name("QL033"),
    "qiskit.visualization.pulse_drawer": _Name("QL033"),
    "qiskit.visualization.pulse_v2": _Name("QL033"),
    _P + "PulseGates": _Name("QL033"),
    _P + "ValidatePulseGates": _Name("QL033"),
    _P + "RXCalibrationBuilder": _Name("QL033"),
    _P + "RZXCalibrationBuilder": _Name("QL033"),
    _P + "RZXCalibrationBuilderNoEcho": _Name("QL033"),
    _P + "EchoRZXWeylDecomposition": _Name("QL033"),
    "qiskit.assemble": _Name("QL034"),
    "qiskit.compiler.assemble": _Name("QL034"),
    "qiskit.assembler": _Name("QL034"),
    "qiskit.qobj": _Name("QL034"),
    "qiskit.providers.BackendV1": _Name("QL035"),
    "qiskit.providers.backend.BackendV1": _Name("QL035"),
    "qiskit.providers.models": _Name("QL035"),
    "qiskit.providers.BackendV2Converter": _Name("QL035"),
    "qiskit.providers.convert_to_target": _Name("QL035"),
    "qiskit.providers.backend_compat": _Name("QL035"),
    _P + "StochasticSwap": _Name("QL037", hint="Use `SabreSwap`."),
    _P + "ConvertConditionsToIfOps": _Name("QL037", hint="Build the circuit with `if_test` instead of `c_if`; "
                                                         "there is nothing left to convert."),
    _P + "CXCancellation": _Name("QL037", deprecated_in="1.1", hint="`InverseCancellation([CXGate()])`."),
    _P + "ASAPSchedule": _Name("QL037", deprecated_in="1.1", hint="`ASAPScheduleAnalysis` followed by `PadDelay`."),
    _P + "ALAPSchedule": _Name("QL037", deprecated_in="1.1", hint="`ALAPScheduleAnalysis` followed by `PadDelay`."),
    _P + "DynamicalDecoupling": _Name("QL037", deprecated_in="1.1", hint="`PadDynamicalDecoupling`."),
    _P + "AlignMeasures": _Name("QL037", deprecated_in="1.1", hint="`ConstrainedReschedule`."),
    "qiskit.circuit.classicalfunction": _Name(
        "QL038", deprecated_in="1.4",
        hint="`qiskit.circuit.library.PhaseOracleGate` / `BitFlipOracleGate` for boolean expressions."),
    "qiskit.result.mitigation": _Name("QL038", hint="Use the `mthree` package or qiskit-experiments."),
    "qiskit.result.LocalReadoutMitigator": _Name("QL038", hint="Use the `mthree` package or qiskit-experiments."),
    "qiskit.result.CorrelatedReadoutMitigator": _Name("QL038",
                                                      hint="Use the `mthree` package or qiskit-experiments."),
    _L + "QFT": _Name("QL039", hint="`QFTGate(num_qubits)` (a gate: `qc.append(QFTGate(n), range(n))`), or "
                                   "`qiskit.synthesis.qft.synth_qft_full(n)` for a circuit."),
    _L + "TwoLocal": _Name("QL039", hint="`n_local(num_qubits, rotation_blocks, entanglement_blocks, ...)`."),
    _L + "EfficientSU2": _Name("QL039", hint="`efficient_su2(num_qubits, ...)` (a function returning a circuit)."),
    _L + "RealAmplitudes": _Name("QL039", hint="`real_amplitudes(num_qubits, ...)` (a function returning a circuit)."),
    _L + "ZZFeatureMap": _Name("QL039", hint="`zz_feature_map(feature_dimension, ...)`."),
    _L + "QuantumVolume": _Name("QL039", hint="`quantum_volume(num_qubits, ...)`."),
    _L + "EvolvedOperatorAnsatz": _Name("QL039", hint="`evolved_operator_ansatz(operators, ...)`."),
    _L + "MCXGrayCode": _Name("QL039", hint="`qiskit.synthesis.synth_mcx_gray_code(num_ctrl_qubits)`."),
    _L + "MCXRecursive": _Name("QL039", hint="`qiskit.synthesis.synth_mcx_n_dirty_i15(num_ctrl_qubits)`."),
    _L + "MCXVChain": _Name("QL039", hint="`qiskit.synthesis.synth_mcx_n_clean_m15(num_ctrl_qubits)`."),
    _L + "BlueprintCircuit": _Name("QL039", hint="Build a plain `QuantumCircuit`, or write a function that "
                                               "returns one."),
    "qiskit_ibm_provider": _Name("QL050"),
    "qiskit_ibm_runtime.SamplerV1": _Name("QL056", hint="`SamplerV2(mode=backend).run([isa_circuit])`."),
    "qiskit_ibm_runtime.EstimatorV1": _Name("QL056",
                                            hint="`EstimatorV2(mode=backend).run([(isa_circuit, observable)])`."),
}

#: Generic V1 fake backends that stayed in qiskit.providers.fake_provider through Qiskit 1.x.
_FAKE_V1 = frozenset({
    "Fake5QV1", "Fake20QV1", "Fake7QPulseV1", "Fake27QPulseV1", "Fake127QPulseV1", "Fake1Q",
    "FakeOpenPulse2Q", "FakeOpenPulse3Q",
})
_FAKE_NOT_DEVICES = frozenset({"FakeProvider", "FakeProviderForBackendV2", "FakeProviderFactory", "FakeQasmSimulator",
                               "FakeJob", "FakeQobj", "FakeBackend", "FakeBackendV2"})
_FAKE_PREFIX = "qiskit.providers.fake_provider"

#: Classes of qiskit.extensions that are in qiskit.circuit.library (Qiskit 1.0 release notes).
_EXTENSIONS_MOVED = frozenset({
    "DiagonalGate", "HamiltonianGate", "Initialize", "Isometry", "MCGupDiag", "UCGate", "UCPauliRotGate",
    "UCRXGate", "UCRYGate", "UCRZGate", "UnitaryGate",
})
_SYNTHESIS_MOVED = frozenset({
    "OneQubitEulerDecomposer", "TwoQubitBasisDecomposer", "XXDecomposer", "two_qubit_cnot_decompose",
})


def match_name(full: str) -> tuple[str, _Name] | None:
    """The longest known removed / deprecated dotted prefix of ``full`` (component-wise), with its entry."""
    parts = full.split(".")
    if full == _FAKE_PREFIX or full.startswith(_FAKE_PREFIX + "."):
        if len(parts) > 3:
            name = parts[3]
            prefix = ".".join(parts[:4])
            if name in _FAKE_V1:
                return prefix, _Name("QL035", hint="`GenericBackendV2(num_qubits=...)` from the same module.")
            if name.startswith("Fake") or name in ("backends", "fake_backends", "fake_backend"):
                hint = None
                if name.startswith("Fake") and name not in _FAKE_NOT_DEVICES:
                    v2 = name if name.endswith("V2") else name + "V2"
                    hint = (f"`from qiskit_ibm_runtime.fake_provider import {v2}` (pip install "
                            "qiskit-ibm-runtime), or `GenericBackendV2(num_qubits=...)`.")
                return prefix, _Name("QL012", hint=hint)
        return None
    for n in range(len(parts), 0, -1):
        prefix = ".".join(parts[:n])
        entry = NAMES.get(prefix)
        if entry is not None:
            return prefix, entry
    return None


def moved_to(full: str) -> str | None:
    """New dotted name of ``full`` when the move is a documented drop-in replacement."""
    if full == "qiskit.Aer":
        return "qiskit_aer.Aer"
    if full == "qiskit.providers.aer" or full.startswith("qiskit.providers.aer."):
        return "qiskit_aer" + full[len("qiskit.providers.aer"):]
    if full.startswith("qiskit.tools.visualization."):
        return "qiskit.visualization" + full[len("qiskit.tools.visualization"):]
    if full == "qiskit.tools.parallel_map":
        return "qiskit.utils.parallel_map"
    parts = full.split(".")
    if len(parts) == 3 and parts[:2] == ["qiskit", "extensions"] and parts[2] in _EXTENSIONS_MOVED:
        return "qiskit.circuit.library." + parts[2]
    if len(parts) == 4 and parts[:3] == ["qiskit", "quantum_info", "synthesis"] and parts[3] in _SYNTHESIS_MOVED:
        return "qiskit.synthesis." + parts[3]
    return None


def _alias_text(name: str, asname: str | None) -> str:
    return f"{name} as {asname}" if asname and asname != name else name


def _import_fix(m: Module, src: "Source", stmt: ast.stmt, alias: ast.alias, full: str) -> tuple[list[Edit], str] | None:
    """Rewrite one import statement so that ``alias`` comes from its new location."""
    new = moved_to(full)
    if new is None or not src.statement_is_alone(stmt):
        return None
    indent = " " * stmt.col_offset
    local = alias.asname or alias.name
    if isinstance(stmt, ast.Import):
        if not alias.asname:
            return None  # `import a.b.c` binds `a`; the uses would have to change too
        new_stmt = f"import {new} as {alias.asname}"
        others = [a for a in stmt.names if a is not alias]
        lines = []
        if others:
            lines.append("import " + ", ".join(_alias_text(a.name, a.asname) for a in others))
        lines.append(new_stmt)
    else:
        assert isinstance(stmt, ast.ImportFrom)
        if alias.name == "*":
            return None
        if "." in new:
            mod, _, obj = new.rpartition(".")
            new_stmt = f"from {mod} import {_alias_text(obj, local)}"
        else:
            new_stmt = f"import {new} as {local}" if local != new else f"import {new}"
        others = [a for a in stmt.names if a is not alias]
        lines = []
        if others:
            lines.append(f"from {stmt.module} import " + ", ".join(_alias_text(a.name, a.asname) for a in others))
        lines.append(new_stmt)
    text = ("\n" + indent).join(lines)
    edit = Edit(stmt.lineno, stmt.col_offset, stmt.end_lineno or stmt.lineno, stmt.end_col_offset or 0, text)
    return [edit], f"import `{local}` from `{new.rpartition('.')[0] or new}`"


class Source:
    """The text of the module, for the checks that need it (fix safety, hints)."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.lines = text.split("\n")
        #: ids of statements whose value a notebook displays (the last statement of a cell)
        self.displayed: set[int] = set()

    def line(self, lineno: int) -> str:
        return self.lines[lineno - 1] if 0 < lineno <= len(self.lines) else ""

    def segment(self, node: ast.AST) -> str:
        return ast.get_source_segment(self.text, node) or ""

    def statement_is_alone(self, stmt: ast.stmt) -> bool:
        """Is the statement the only thing on its lines (no `;`, no comment inside or after it)?"""
        first = self.line(stmt.lineno).encode("utf-8")
        last = self.line(stmt.end_lineno or stmt.lineno).encode("utf-8")
        if first[:stmt.col_offset].strip():
            return False
        if last[stmt.end_col_offset or 0:].strip():
            return False
        return "#" not in self.segment(stmt) and "\\" not in self.segment(stmt)


def _check_names(m: Module, src: Source) -> Iterator[Match]:
    reported: dict[str, set[str]] = {}
    guarded_rules: set[str] = set()
    grouped: dict[tuple[int, str], Match] = {}
    pending: list[Match] = []
    for stmt, alias, full, guarded in m.imports:
        hit = match_name(full)
        if hit is None:
            continue
        prefix, entry = hit
        if guarded:
            guarded_rules.add(entry.rule)
            continue
        reported.setdefault(entry.rule, set()).add(prefix)
        fix = _import_fix(m, src, stmt, alias, full) if alias.name != "*" else None
        if fix is None and moved_to(full) is None and full != prefix and isinstance(stmt, ast.ImportFrom):
            # `from removed.module import a, b, c`: one finding for the statement, not one per name
            key = (id(stmt), prefix)
            if key in grouped:
                grouped[key].data["imported_names"].append(alias.name)
                continue
            match = _name_match(entry, prefix, alias, full, None)
            match.data.pop("imported", None)
            match.data["imported_names"] = [alias.name]
            grouped[key] = match
            pending.append(match)
            continue
        pending.append(_name_match(entry, prefix, alias, full, fix))
    yield from pending
    for node in ast.walk(m.tree):
        if isinstance(node, ast.Attribute):
            pass
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if not m.resolved_via_star(node):
                continue
        else:
            continue
        full = m.resolve(node)
        if full is None:
            continue
        hit = match_name(full)
        if hit is None or hit[0] != full:
            continue
        prefix, entry = hit
        if entry.rule in guarded_rules:
            continue
        done = reported.get(entry.rule, set())
        if any(prefix == p or prefix.startswith(p + ".") for p in done):
            continue
        yield _name_match(entry, prefix, node, full, None)


def _name_match(entry: _Name, prefix: str, node: ast.AST, full: str, fix) -> Match:
    what = entry.what or f"`{prefix}`"
    match = Match(entry.rule, node, what, hint=entry.hint, data={"symbol": prefix},
                  deprecated_in=entry.deprecated_in, removed_in=entry.removed_in)
    if full != prefix:
        match.data["imported"] = full
    new = moved_to(full)
    if new is not None:
        match.hint = f"Use `{new}`."
    if fix is not None:
        match.edits, match.fix_description = fix
    return match


# --------------------------------------------------------------------------------------------
# Methods on a proven QuantumCircuit
# --------------------------------------------------------------------------------------------

_RENAMES = {
    "cnot": ("QL015", "cx"), "toffoli": ("QL015", "ccx"), "fredkin": ("QL015", "cswap"), "mct": ("QL015", "mcx"),
    "i": ("QL015", "id"),
    "bind_parameters": ("QL016", "assign_parameters"),
    "u1": ("QL017", "p"), "u3": ("QL017", "u"), "cu1": ("QL017", "cp"), "mcu1": ("QL017", "mcp"),
}
_NO_RENAME = {
    "u2": ("QL017", "`{r}.u(pi/2, phi, lam, qubit)` (u2(phi, lam) = u(pi/2, phi, lam))."),
    "cu3": ("QL017", "`{r}.cu(theta, phi, lam, 0, control, target)` (cu takes a fourth angle, the global "
                     "phase gamma = 0)."),
    "qasm": ("QL014", "`from qiskit import qasm2` and `qasm2.dumps({r})`."),
    "squ": ("QL018", "`{r}.append(UnitaryGate(matrix), [qubit])` (`qiskit.circuit.library.UnitaryGate`)."),
    "diagonal": ("QL018", "`{r}.append(DiagonalGate(diag), qubits)` (`qiskit.circuit.library.DiagonalGate`)."),
    "hamiltonian": ("QL018", "`{r}.append(HamiltonianGate(operator, time), qubits)`."),
    "isometry": ("QL018", "`{r}.append(Isometry(isometry, num_ancillas_zero, num_ancillas_dirty), qubits)`."),
    "iso": ("QL018", "`{r}.append(Isometry(isometry, num_ancillas_zero, num_ancillas_dirty), qubits)`."),
    "uc": ("QL018", "`{r}.append(UCGate(gate_list), [target] + controls)`."),
    "ucrx": ("QL018", "`{r}.append(UCRXGate(angle_list), [target] + controls)`."),
    "ucry": ("QL018", "`{r}.append(UCRYGate(angle_list), [target] + controls)`."),
    "ucrz": ("QL018", "`{r}.append(UCRZGate(angle_list), [target] + controls)`."),
    "snapshot": ("QL018", "Aer save instructions: `{r}.save_statevector()`, `{r}.save_density_matrix()` "
                          "(with `import qiskit_aer`)."),
    "add_calibration": ("QL033", None),
}
#: Reported as `info` on an unproven receiver (names no other common object has).
_DISTINCTIVE = frozenset({"cnot", "toffoli", "fredkin", "mct", "bind_parameters", "u1", "u2", "u3", "cu1", "cu3",
                          "mcu1"})
_OTHER_FRAMEWORKS = ("braket", "cirq", "pyquil", "pytket", "pennylane", "qulacs", "projectq", "tensorcircuit",
                     "strawberryfields", "qutip", "pyqpanda", "mindquantum", "bloqade", "quimb", "stim")


def _attr_span(node: ast.Attribute) -> tuple[int, int, int, int]:
    """Position of the attribute name itself (the end of an Attribute node is the end of its name)."""
    end_line, end_col = node.end_lineno or node.lineno, node.end_col_offset or 0
    return end_line, end_col - len(node.attr.encode("utf-8")), end_line, end_col


def _rename_edit(node: ast.Attribute, new: str) -> Edit:
    line, col, end_line, end_col = _attr_span(node)
    return Edit(line, col, end_line, end_col, new)


def _check_circuit_methods(m: Module, src: Source) -> Iterator[Match]:
    qiskit_only = m.imports_root("qiskit") and not m.imports_root(*_OTHER_FRAMEWORKS)
    for node in ast.walk(m.tree):
        if isinstance(node, ast.Attribute) and node.attr == "calibrations" and m.kind(node.value) == "circuit":
            yield Match("QL033", node, f"`{src.segment(node.value)}.calibrations`", span=_attr_span(node))
            continue
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        func = node.func
        name = func.attr
        if name not in _RENAMES and name not in _NO_RENAME:
            continue
        kind = m.kind(func.value)
        recv = src.segment(func.value) or "qc"
        if "\n" in recv:
            recv = "qc"
        if kind == "circuit":
            if name in _RENAMES:
                rule, new = _RENAMES[name]
                match = Match(rule, func, f"`{recv}.{name}()`", hint=f"Use `{recv}.{new}(...)`.",
                              data={"method": name, "replacement": new}, span=_attr_span(func))
                if not (name == "bind_parameters" and node.keywords):
                    match.edits = [_rename_edit(func, new)]
                    match.fix_description = f"rename `.{name}(` to `.{new}(`"
                yield match
            else:
                rule, hint = _NO_RENAME[name]
                yield Match(rule, func, f"`{recv}.{name}()`", hint=("Use " + hint.format(r=recv)) if hint else None,
                            data={"method": name}, span=_attr_span(func))
        elif kind is None and name in _DISTINCTIVE and qiskit_only and m.resolve(func.value) is None:
            rule = _RENAMES[name][0] if name in _RENAMES else _NO_RENAME[name][0]
            new = _RENAMES[name][1] if name in _RENAMES else None
            hint = f"If `{recv}` is a QuantumCircuit, use `{recv}.{new}(...)`." if new else \
                f"If `{recv}` is a QuantumCircuit: " + (_NO_RENAME[name][1] or "").format(r=recv)
            yield Match(rule, func, f"`{recv}.{name}()` (if `{recv}` is a QuantumCircuit; its type could not be "
                                    f"proven from this file)", hint=hint, severity="info",
                        data={"method": name, "receiver_proven": False}, span=_attr_span(func))


# --------------------------------------------------------------------------------------------
# c_if, Instruction.condition
# --------------------------------------------------------------------------------------------

def _c_if_rewrite(node: ast.Call, m: Module, src: Source) -> str | None:
    """`qc.x(0).c_if(c, 1)` as a statement -> the `with qc.if_test(...)` block, as text for the hint."""
    stmt = m.parents.get(node)
    func = node.func
    assert isinstance(func, ast.Attribute)
    inner = func.value
    if not (isinstance(stmt, ast.Expr) and isinstance(inner, ast.Call) and isinstance(inner.func, ast.Attribute)
            and len(node.args) == 2 and not node.keywords):
        return None
    circuit = src.segment(inner.func.value)
    gate = src.segment(inner)
    bit, value = node.args
    bit_text = src.segment(bit)
    if isinstance(bit, ast.Constant) and isinstance(bit.value, int):
        bit_text = f"{circuit}.clbits[{bit.value}]"
    if not circuit or not gate or "\n" in gate:
        return None
    return f"with {circuit}.if_test(({bit_text}, {src.segment(value)})):\n    {gate}"


_CONTROL_FLOW_MARKERS = ("IfElseOp", "WhileLoopOp", "ControlFlowOp", "if_else", "while_loop", "SwitchCaseOp")


def _check_conditions(m: Module, src: Source) -> Iterator[Match]:
    if not m.imports_root("qiskit"):
        return
    for node in ast.walk(m.tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "c_if":
            rewrite = _c_if_rewrite(node, m, src)
            hint = None
            if rewrite:
                hint = "Rewrite as:\n" + rewrite
            yield Match("QL030", node.func, "`.c_if()`", hint=hint, span=_attr_span(node.func),
                        data={"rewrite": rewrite} if rewrite else {})
        elif isinstance(node, ast.Attribute):
            if node.attr == "condition_bits":
                yield Match("QL031", node, "`.condition_bits`", span=_attr_span(node))
            elif (node.attr == "condition" and isinstance(node.value, ast.Attribute)
                  and node.value.attr == "operation"):
                # IfElseOp.condition still exists: stay silent where the code talks about control flow
                scope_node: ast.AST = node
                while scope_node in m.parents and not isinstance(
                        scope_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                    scope_node = m.parents[scope_node]
                text = src.segment(scope_node) if not isinstance(scope_node, ast.Module) else src.text
                if any(marker in text for marker in _CONTROL_FLOW_MARKERS):
                    continue
                if any(marker in src.text for marker in _CONTROL_FLOW_MARKERS[:3]):
                    continue
                yield Match("QL031", node, "`.operation.condition`", span=_attr_span(node))


# --------------------------------------------------------------------------------------------
# Keyword arguments
# --------------------------------------------------------------------------------------------

_TRANSPILE_KWARGS = {
    "backend_properties": "Pass `backend=` or `target=`; gate errors live in `target[gate][qargs].error`.",
    "instruction_durations": "Pass `target=Target.from_configuration(..., instruction_durations=...)`.",
    "timing_constraints": "Pass `target=Target.from_configuration(..., timing_constraints=...)`.",
    "inst_map": "Pulse calibrations are gone; drop the argument.",
}
_PRESET = frozenset(n for n in PASS_MANAGER_FACTORIES if n.endswith("generate_preset_pass_manager"))
_RUNTIME_PRIMITIVES = frozenset({
    "qiskit_ibm_runtime.Sampler", "qiskit_ibm_runtime.SamplerV2", "qiskit_ibm_runtime.Estimator",
    "qiskit_ibm_runtime.EstimatorV2",
})


def _kw_span(kw: ast.keyword) -> tuple[int, int, int, int]:
    return kw.lineno, kw.col_offset, kw.lineno, kw.col_offset + len((kw.arg or "").encode("utf-8"))


def _check_keywords(m: Module, src: Source) -> Iterator[Match]:
    for node in ast.walk(m.tree):
        if not isinstance(node, ast.Call):
            continue
        name = m.resolve(node.func)
        if name is None:
            continue
        if name in TRANSPILE or name in _PRESET:
            fn = name.rsplit(".", 1)[1]
            for kw in node.keywords:
                if kw.arg in _TRANSPILE_KWARGS:
                    yield Match("QL036", kw, f"the `{kw.arg}` argument of `{fn}()`", hint=_TRANSPILE_KWARGS[kw.arg],
                                span=_kw_span(kw), data={"argument": kw.arg, "function": fn})
        elif name in _RUNTIME_PRIMITIVES:
            # one rename at most: `session=` and `backend=` together would become two `mode=` keywords
            has_mode = (_keyword(node, "mode") is not None
                        or sum(1 for kw in node.keywords if kw.arg in ("session", "backend")) > 1)
            cls = name.rsplit(".", 1)[1]
            for kw in node.keywords:
                if kw.arg not in ("session", "backend"):
                    continue
                is_string = isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str)
                value = src.segment(kw.value)
                hint = f"Use `{cls}(mode={value})`."
                if is_string:
                    hint = (f"Use `{cls}(mode=backend)` with a backend object, e.g. `backend = "
                            f"service.backend({value})`; a backend name is not accepted.")
                match = Match("QL054", kw, f"the `{kw.arg}` argument of `{cls}()`", hint=hint, span=_kw_span(kw),
                              data={"argument": kw.arg, "class": cls})
                if not is_string and not has_mode:
                    line, col, end_line, end_col = _kw_span(kw)
                    match.edits = [Edit(line, col, end_line, end_col, "mode")]
                    match.fix_description = f"rename `{kw.arg}=` to `mode=`"
                yield match
        elif name in RUNTIME_SERVICE or any(name == s + ".save_account" for s in RUNTIME_SERVICE):
            channel = _keyword(node, "channel")
            if isinstance(channel, ast.Constant) and channel.value == "ibm_quantum":
                yield Match("QL053", channel, '`channel="ibm_quantum"`', data={"argument": "channel"})


# --------------------------------------------------------------------------------------------
# IBM runtime: backend.run, service.get_backend, retired simulators
# --------------------------------------------------------------------------------------------

#: (written in two parts so that linting qassert's own source stays clean)
RETIRED_SIMULATORS = frozenset({"ibmq_qasm" + "_simulator"})


def _check_runtime(m: Module, src: Source) -> Iterator[Match]:
    docstrings = set()
    for node in ast.walk(m.tree):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            docstrings.add(id(node.value))
    for node in ast.walk(m.tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in RETIRED_SIMULATORS:
            parent = m.parents.get(node)
            used = (isinstance(parent, ast.Call) and node in parent.args) or isinstance(parent, ast.keyword) or \
                (isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr)) and parent.value is node) or \
                isinstance(parent, ast.arguments)
            if id(node) not in docstrings and used:
                yield Match("QL052", node, f'`"{node.value}"`', data={"backend": node.value})
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            func = node.func
            if func.attr == "run" and m.kind(func.value) == "ibm_backend":
                yield Match("QL051", func, f"`{src.segment(func.value)}.run()` on an IBM backend",
                            span=_attr_span(func))
            elif func.attr == "get_backend" and m.kind(func.value) == "runtime_service":
                recv = src.segment(func.value)
                yield Match("QL055", func, f"`{recv}.get_backend()`", hint=f"Use `{recv}.backend(...)`.",
                            span=_attr_span(func), edits=[_rename_edit(func, "backend")],
                            fix_description="rename `.get_backend(` to `.backend(`")


# --------------------------------------------------------------------------------------------
# V2 primitives: result access and run() calls
# --------------------------------------------------------------------------------------------

_V1_SAMPLER_ATTRS = {"quasi_dists": "`.quasi_dists`", "get_counts": "`.get_counts()`"}


def _check_v2(m: Module, src: Source) -> Iterator[Match]:
    for node in ast.walk(m.tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            kind = m.kind(node.value)
            if kind in ("sampler_result", "sampler_pub_result") and node.attr in _V1_SAMPLER_ATTRS:
                obj = "PrimitiveResult" if kind == "sampler_result" else "SamplerPubResult"
                idx = "[0]" if kind == "sampler_result" else ""
                recv = src.segment(node.value)
                yield Match("QL070", node, f"{_V1_SAMPLER_ATTRS[node.attr]} on a V2 sampler result ({obj})",
                            hint=f"Use `{recv}{idx}.data.<register>.get_counts()` (register `meas` after "
                                 f"`measure_all()`, `c` for `QuantumCircuit(n, n)`), or "
                                 f"`{recv}{idx}.join_data().get_counts()`.",
                            span=_attr_span(node), data={"attribute": node.attr, "object": obj})
            elif kind in ("estimator_result", "estimator_pub_result") and node.attr == "values":
                obj = "PrimitiveResult" if kind == "estimator_result" else "PubResult"
                idx = "[0]" if kind == "estimator_result" else ""
                recv = src.segment(node.value)
                yield Match("QL070", node, f"`.values` on a V2 estimator result ({obj})",
                            hint=f"Use `{recv}{idx}.data.evs` (one array per pub).",
                            span=_attr_span(node), data={"attribute": node.attr, "object": obj})
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "run"):
            continue
        kind = m.kind(node.func.value)
        if kind not in ("sampler_v2", "estimator_v2"):
            continue
        recv = src.segment(node.func.value)
        which = "sampler" if kind == "sampler_v2" else "estimator"
        example = f"`{recv}.run([circuit])`" if which == "sampler" else f"`{recv}.run([(circuit, observable)])`"
        bad = [kw.arg for kw in node.keywords if kw.arg in ("circuits", "observables", "parameter_values",
                                                             "parameters")]
        if bad:
            yield Match("QL071", node.func, f"`{recv}.run()` called with V1 keyword(s) "
                        + ", ".join(f"`{b}=`" for b in bad) + f" on a V2 {which} (TypeError)",
                        hint=f"Pass a list of pubs: {example}.", span=_attr_span(node.func),
                        data={"keywords": bad, "primitive": which})
        elif len(node.args) >= 2 and not any(isinstance(a, ast.Starred) for a in node.args):
            yield Match("QL071", node.func, f"`{recv}.run()` called with {len(node.args)} positional arguments on "
                        f"a V2 {which}, which takes one (TypeError)",
                        hint=f"Pass a list of pubs: {example}.", span=_attr_span(node.func),
                        data={"positional": len(node.args), "primitive": which})
        elif len(node.args) == 1 and m.kind(node.args[0]) == "circuit":
            arg = src.segment(node.args[0])
            fix_text = f"`{recv}.run([{arg}])`" if which == "sampler" else f"`{recv}.run([({arg}, observable)])`"
            yield Match("QL071", node.args[0], f"`{recv}.run({arg})` passes a bare circuit to a V2 {which}, which "
                        "takes a list of pubs (ValueError: the circuit is iterated as if it were the list)",
                        hint=f"Use {fix_text}.", data={"bare_circuit": True, "primitive": which})


# --------------------------------------------------------------------------------------------
# Classical registers of a circuit: measure_all, result data names
# --------------------------------------------------------------------------------------------

_CLASSICAL_REGISTER = frozenset({
    "qiskit.ClassicalRegister", "qiskit.circuit.ClassicalRegister", "qiskit.circuit.classicalregister.ClassicalRegister",
    "qiskit.circuit.classical.ClassicalRegister",
})
_QUANTUM_REGISTER = frozenset({
    "qiskit.QuantumRegister", "qiskit.circuit.QuantumRegister", "qiskit.circuit.quantumregister.QuantumRegister",
    "qiskit.AncillaRegister", "qiskit.circuit.AncillaRegister",
})
#: Methods after which the registers of a circuit are not what its constructor says.
_REGISTER_CHANGING = frozenset({"add_register", "add_bits", "measure_active", "remove_final_measurements"})
#: Methods that can write classical bits or bring some along.
_CLBIT_USING = frozenset({"measure", "append", "compose", "store", "if_test", "if_else", "while_loop", "switch",
                          "for_loop", "box", "_append", "add_var", "add_input"})


@dataclass
class _Registers:
    names: list[str] | None      # classical register names, in order; None = not known
    has_clbits: bool | None
    binding: list[Binding] | None = None
    ctor: ast.Call | None = None


def _register_arg(m: Module, arg: ast.expr) -> tuple[str, str | None] | None:
    """("classical"|"quantum", name or None) when ``arg`` is a register constructor (through one name)."""
    expr, scope = m.origin(arg)
    if not isinstance(expr, ast.Call):
        return None
    name = m.resolve(expr.func, scope)
    if name in _QUANTUM_REGISTER:
        return "quantum", None
    if name in _CLASSICAL_REGISTER:
        label = _keyword(expr, "name")
        if label is None and len(expr.args) >= 2:
            label = expr.args[1]
        if isinstance(label, ast.Constant) and isinstance(label.value, str):
            return "classical", label.value
        return "classical", None
    return None


def _constructor_registers(m: Module, call: ast.Call) -> _Registers:
    """Classical registers a ``QuantumCircuit(...)`` call creates."""
    if any(isinstance(a, ast.Starred) for a in call.args) or any(kw.arg is None for kw in call.keywords):
        return _Registers(None, None)
    args = call.args
    ints = [a for a in args if isinstance(a, ast.Constant) and type(a.value) is int]
    if len(ints) == len(args):
        if len(args) <= 1:
            return _Registers([], False)
        if len(args) == 2:
            return _Registers(["c"], True) if args[1].value > 0 else _Registers([], False)
        return _Registers(None, None)
    names: list[str] = []
    known = True
    has = False
    for a in args:
        reg = _register_arg(m, a)
        if reg is None:
            return _Registers(None, True if has else None)
        if reg[0] == "classical":
            has = True
            if reg[1] is None:
                known = False
            else:
                names.append(reg[1])
    return _Registers(names if known else None, has)


_LIBRARY_ROOTS = frozenset({"qiskit", "qiskit_aer", "qiskit_ibm_runtime", "qiskit_algorithms", "numpy", "matplotlib",
                            "IPython", "copy", "pickle", "json"})


def _escapes(m: Module, use: ast.expr) -> bool:
    """Is this use of a circuit name one through which its registers could change unseen?"""
    parent = m.parents.get(use)
    if isinstance(parent, ast.Attribute):
        return False
    # walk up through containers: [qc], (qc, params)
    node: ast.AST = use
    while isinstance(parent, (ast.List, ast.Tuple, ast.Starred)):
        node, parent = parent, m.parents.get(parent)
    if isinstance(parent, ast.keyword):
        node, parent = parent, m.parents.get(parent)
    if isinstance(parent, ast.Call):
        if node is parent.func:
            return False
        func = parent.func
        name = m.resolve(func)
        if name is not None:
            return name.split(".")[0] not in _LIBRARY_ROOTS   # library functions return new circuits
        if isinstance(func, ast.Name):
            return m.lookup(func.id, m.scope(func)) is not None  # a builtin / notebook global, or local code
        if isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name) and func.value.id in ("self", "cls"):
                return True
            return m.kind(func.value) is None and func.attr not in ("append", "extend", "run", "draw", "add")
        return True
    if isinstance(parent, (ast.Assign, ast.AnnAssign, ast.NamedExpr, ast.Dict, ast.Set)):
        return True
    return False


def _circuit_registers(m: Module, expr: ast.expr, _depth: int = 0) -> _Registers:
    """Classical registers of the circuit a name stands for, or unknown."""
    unknown = _Registers(None, None)
    if _depth > 8 or not isinstance(expr, ast.Name):
        return unknown
    bindings = m.lookup(expr.id, m.scope(expr))
    if not bindings or len(bindings) != 1 or bindings[0].kind != "assign" or bindings[0].value is None:
        return unknown
    b = bindings[0]
    value = b.value
    if not isinstance(value, ast.Call):
        return unknown
    scope = b.scope or m.scope(expr)
    name = m.resolve(value.func, scope)
    derived_from: ast.expr | None = None
    if name in QUANTUM_CIRCUIT:
        regs = _constructor_registers(m, value)
    elif name in TRANSPILE and value.args:
        derived_from = value.args[0]
    elif isinstance(value.func, ast.Attribute):
        recv_kind = m.kind(value.func.value, scope)
        if recv_kind == "pass_manager" and value.func.attr == "run" and value.args:
            derived_from = value.args[0]
        elif recv_kind == "circuit" and value.func.attr in REGISTER_PRESERVING and \
                not is_true(_keyword(value, "inplace")):
            derived_from = value.func.value
        else:
            return unknown
    else:
        return unknown
    if derived_from is not None:
        regs = _circuit_registers(m, derived_from, _depth + 1)
        regs = _Registers(list(regs.names) if regs.names is not None else None, regs.has_clbits)
    regs.binding = bindings
    regs.ctor = value
    names = regs.names
    for use in m.uses(bindings):
        parent = m.parents.get(use)
        if _escapes(m, use):
            names = None
            continue
        if isinstance(parent, ast.Attribute) and parent.value is use:
            call = m.parents.get(parent)
            if not (isinstance(call, ast.Call) and call.func is parent):
                continue
            meth = parent.attr
            if meth in _REGISTER_CHANGING:
                names = None
            elif meth == "measure_all":
                add_bits = _keyword(call, "add_bits")
                if len(call.args) >= 2:
                    add_bits = call.args[1]
                inplace = _keyword(call, "inplace") or (call.args[0] if call.args else None)
                if isinstance(add_bits, ast.Constant) and add_bits.value is False:
                    continue
                if add_bits is not None or inplace is not None:
                    names = None
                elif names is not None and "meas" not in names:
                    names = names + ["meas"]
                regs.has_clbits = True if regs.has_clbits is not None else None
    regs.names = names
    return regs


def _check_measure_all(m: Module, src: Source) -> Iterator[Match]:
    for node in ast.walk(m.tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "measure_all" and isinstance(node.func.value, ast.Name)):
            continue
        if node.args or node.keywords:
            continue
        recv = node.func.value
        bindings = m.lookup(recv.id, m.scope(recv))
        if not bindings or len(bindings) != 1 or bindings[0].kind != "assign":
            continue
        value = bindings[0].value
        if not (isinstance(value, ast.Call) and m.resolve(value.func, bindings[0].scope) in QUANTUM_CIRCUIT):
            continue
        ctor = _constructor_registers(m, value)
        if ctor.has_clbits is not True:
            continue
        clean = True
        for use in m.uses(bindings):
            if _escapes(m, use):
                clean = False
                break
            parent = m.parents.get(use)
            if isinstance(parent, ast.Attribute) and parent.value is use:
                if parent.attr in _CLBIT_USING or parent.attr in _REGISTER_CHANGING or parent.attr in ("clbits", "cregs"):
                    clean = False
                    break
        if not clean or any(isinstance(n, ast.Attribute) and n.attr == "c_if" for n in ast.walk(m.tree)):
            continue
        ctor_text = src.segment(value)
        existing = ", ".join(f"`{n}`" for n in ctor.names) if ctor.names else "the existing one"
        yield Match("QL072", node.func,
                    f"`{recv.id}.measure_all()` adds a new classical register `meas`; the classical bits created "
                    f"by `{ctor_text}` ({existing}) stay unused, so counts keys look like '11 00' and "
                    f"`result[0].data` has an all-zero `{ctor.names[0] if ctor.names else 'c'}` next to `meas`",
                    hint=f"Create the circuit without classical bits, or use `{recv.id}.measure_all(add_bits=False)` "
                         "to measure into the existing bits.",
                    span=_attr_span(node.func),
                    data={"circuit": recv.id, "existing_registers": ctor.names, "added_register": "meas"})


_DATABIN_ATTRS = frozenset({"keys", "values", "items", "shape", "ndim", "size"})


def _check_data_register(m: Module, src: Source) -> Iterator[Match]:
    for node in ast.walk(m.tree):
        if not (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute)
                and node.value.attr == "data" and isinstance(node.ctx, ast.Load)):
            continue
        if node.attr in _DATABIN_ATTRS or node.attr.startswith("_"):
            continue
        pub_result = node.value.value
        if m.kind(pub_result) != "sampler_pub_result":
            continue
        sub, scope = m.origin(pub_result)
        if not (isinstance(sub, ast.Subscript) and isinstance(sub.slice, ast.Constant)
                and type(sub.slice.value) is int and sub.slice.value >= 0):
            continue
        index = sub.slice.value
        res, scope = m.origin(sub.value, scope)
        if not (isinstance(res, ast.Call) and isinstance(res.func, ast.Attribute) and res.func.attr == "result"):
            continue
        job, scope = m.origin(res.func.value, scope)
        if not (isinstance(job, ast.Call) and isinstance(job.func, ast.Attribute) and job.func.attr == "run"
                and len(job.args) == 1):
            continue
        pubs, scope = m.origin(job.args[0], scope)
        if not isinstance(pubs, (ast.List, ast.Tuple)) or index >= len(pubs.elts):
            continue
        if any(isinstance(e, ast.Starred) for e in pubs.elts):
            continue
        pub = pubs.elts[index]
        if isinstance(pub, ast.Tuple) and pub.elts:
            pub = pub.elts[0]
        regs = _circuit_registers(m, pub)
        if not regs.names or node.attr in regs.names:
            continue
        circuit = src.segment(pub)
        names = ", ".join(f"`{n}`" for n in regs.names)
        yield Match("QL073", node,
                    f"`.data.{node.attr}`: circuit `{circuit}` has the classical register(s) {names}, not "
                    f"`{node.attr}` (AttributeError once the job has run)",
                    hint=f"Use `.data.{regs.names[-1]}`" + (" (the register `measure_all()` added)"
                                                            if regs.names[-1] == "meas" else "")
                         + ", or `.join_data()` to read all registers at once.",
                    span=_attr_span(node), data={"attribute": node.attr, "registers": regs.names, "circuit": circuit})


_NEW_CIRCUIT = {"compose": 4, "tensor": 1, "assign_parameters": 1, "inverse": None, "decompose": None,
                "reverse_bits": None, "reverse_ops": None, "repeat": None, "power": None, "control": None}
_HAS_INPLACE = frozenset({"compose", "tensor", "assign_parameters"})
_INPLACE_DEFAULT = frozenset({"measure_all", "measure_active", "remove_final_measurements"})


def _check_inplace(m: Module, src: Source) -> Iterator[Match]:
    for node in ast.walk(m.tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
            continue
        name = node.func.attr
        if name not in _NEW_CIRCUIT and name not in _INPLACE_DEFAULT:
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
            continue
        if m.kind(node.func.value) != "circuit":
            continue
        parent = m.parents.get(node)
        recv = src.segment(node.func.value)
        if "\n" in recv:
            recv = "qc"
        inplace = _keyword(node, "inplace")
        if name in _NEW_CIRCUIT:
            position = _NEW_CIRCUIT[name]
            if position is not None and len(node.args) > position:
                continue  # `inplace` passed positionally: not analysed
            if isinstance(parent, ast.Expr):
                if inplace is not None or id(parent) in src.displayed:
                    continue
                how = (f"Use `{recv} = {recv}.{name}(...)`" + (f", or `{recv}.{name}(..., inplace=True)`."
                                                             if name in _HAS_INPLACE else "."))
                yield Match("QL074", node.func,
                            f"`{recv}.{name}(...)` returns a new circuit and leaves `{recv}` unchanged; the result "
                            "is discarded, so this statement does nothing", hint=how, span=_attr_span(node.func),
                            data={"method": name})
            elif name in _HAS_INPLACE and is_true(inplace) and not isinstance(parent, (ast.Lambda, ast.Await)):
                yield Match("QL075", node.func,
                            f"`{recv}.{name}(..., inplace=True)` modifies `{recv}` and returns None, but its "
                            "value is used", hint=f"Call it as a statement and use `{recv}`, or drop "
                                                  "`inplace=True` to get a new circuit.",
                            span=_attr_span(node.func), data={"method": name})
        else:
            first = inplace if inplace is not None else (node.args[0] if node.args else None)
            if first is not None:
                continue  # inplace given (False, or not a literal): not analysed
            if isinstance(parent, (ast.Expr, ast.Lambda, ast.Await)):
                continue
            yield Match("QL075", node.func,
                        f"`{recv}.{name}()` works in place and returns None, but its value is used",
                        hint=f"Call `{recv}.{name}()` as a statement and keep using `{recv}`, or pass "
                             "`inplace=False` to get a new circuit.",
                        span=_attr_span(node.func), data={"method": name})


CHECKERS: tuple[Callable[[Module, Source], Iterator[Match]], ...] = (
    _check_names, _check_circuit_methods, _check_conditions, _check_keywords, _check_runtime, _check_v2,
    _check_measure_all, _check_data_register, _check_inplace,
)
