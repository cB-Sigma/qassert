"""Static analysis of one Python module for the linter: scopes, import resolution, value kinds.

Everything here works on the ``ast`` of the source. Nothing is imported or executed.

Three questions are answered, all flow-insensitively and conservatively (the answer is None
whenever the source does not settle it):

* :meth:`Module.resolve`: which dotted name does an expression refer to (``qk.QuantumCircuit``
  with ``import qiskit as qk`` is ``qiskit.QuantumCircuit``)?
* :meth:`Module.kind`: is an expression certainly a ``QuantumCircuit``, a V2 sampler, an IBM
  backend ...? A name has a kind only if *every* binding of it in its scope has that kind.
* :meth:`Module.origin`: the expression a name was assigned from, when it has exactly one binding.
"""

from __future__ import annotations

import ast
import builtins
from dataclasses import dataclass, field
from typing import Iterator

_BUILTINS = frozenset(dir(builtins))

#: Exception names whose handler makes an import "guarded" (the code copes with its failure).
_IMPORT_GUARDS = frozenset({"ImportError", "ModuleNotFoundError", "Exception", "BaseException"})
#: Handlers that show a call is expected to fail on some Qiskit version.
_ATTRIBUTE_GUARDS = frozenset({"AttributeError", "TypeError", "ImportError", "ModuleNotFoundError"})


@dataclass
class Binding:
    kind: str  # "import" | "assign" | "param" | "other"
    node: ast.AST
    qualname: str | None = None      # import: the dotted name the local name stands for
    value: ast.expr | None = None    # assign: the assigned expression
    annotation: ast.expr | None = None
    guarded: bool = False            # import inside try/except ImportError
    scope: "Scope | None" = None     # scope in which `value` / `annotation` are evaluated


@dataclass
class Scope:
    node: ast.AST
    kind: str  # "module" | "function" | "class" | "comprehension"
    parent: "Scope | None" = None
    bindings: dict[str, list[Binding]] = field(default_factory=dict)
    global_names: set[str] = field(default_factory=set)
    nonlocal_names: set[str] = field(default_factory=set)

    def bind(self, name: str, binding: Binding) -> None:
        self.bindings.setdefault(name, []).append(binding)


def _handler_names(handler: ast.ExceptHandler) -> set[str]:
    t = handler.type
    if t is None:
        return {"BaseException"}
    items = t.elts if isinstance(t, ast.Tuple) else [t]
    out = set()
    for item in items:
        if isinstance(item, ast.Name):
            out.add(item.id)
        elif isinstance(item, ast.Attribute):
            out.add(item.attr)
    return out


class _Binder(ast.NodeVisitor):
    """Build the scope tree and record every binding."""

    def __init__(self, module: "Module") -> None:
        self.m = module
        self.scope = module.root
        self.guard = 0

    # -- helpers
    def _target_scope(self, name: str) -> Scope:
        s = self.scope
        if s.kind == "comprehension":  # walrus binds in the enclosing function
            while s.kind == "comprehension" and s.parent is not None:
                s = s.parent
        if name in s.global_names:
            return self.m.root
        if name in s.nonlocal_names:
            p = s.parent
            while p is not None and (p.kind != "function" or name not in p.bindings):
                p = p.parent
            return p or self.m.root
        return s

    def _bind(self, name: str, binding: Binding, *, in_comprehension: bool = False) -> None:
        binding.scope = self.scope
        target = self.scope if in_comprehension else self._target_scope(name)
        target.bind(name, binding)

    def _class_scope(self) -> Scope | None:
        """The class whose method we are in (``self.x = ...`` binds there)."""
        s = self.scope
        while s is not None and s.kind != "function":
            s = s.parent
        while s is not None and s.kind == "function":
            s = s.parent
        return s if s is not None and s.kind == "class" else None

    def _bind_target(self, target: ast.expr, value: ast.expr | None, *, simple: bool,
                     annotation: ast.expr | None = None, comp: bool = False) -> None:
        if isinstance(target, ast.Name):
            kind = "assign" if simple else "other"
            self._bind(target.id, Binding(kind, target, value=value if simple else None, annotation=annotation),
                       in_comprehension=comp)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._bind_target(elt, None, simple=False, comp=comp)
        elif isinstance(target, ast.Starred):
            self._bind_target(target.value, None, simple=False, comp=comp)
        elif isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
            cls = self._class_scope()
            if cls is not None:
                b = Binding("assign" if simple else "other", target, value=value if simple else None,
                            annotation=annotation, scope=self.scope)
                cls.bind("self." + target.attr, b)
            self.visit(target.value)
        else:
            self.visit(target)

    def _push(self, node: ast.AST, kind: str) -> Scope:
        scope = Scope(node, kind, parent=self.scope)
        self.m.scopes[node] = scope
        self.scope = scope
        return scope

    def generic_visit(self, node: ast.AST) -> None:
        # Iterative over nodes without a visitor of their own: a sum of a few thousand terms is a
        # BinOp nested that deep, which must not exhaust the interpreter's stack. The order in which
        # nodes are reached does not matter (bindings are collected flow-insensitively).
        stack = [node]
        while stack:
            current = stack.pop()
            self.m.scope_of[current] = self.scope
            for child in ast.iter_child_nodes(current):
                if hasattr(self, "visit_" + type(child).__name__):
                    self.visit(child)
                else:
                    stack.append(child)

    def visit(self, node: ast.AST):
        self.m.scope_of[node] = self.scope
        return super().visit(node)

    # -- scopes
    def _function(self, node) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        args = node.args
        for default in list(args.defaults) + [d for d in args.kw_defaults if d is not None]:
            self.visit(default)
        all_args = list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs)
        for extra in (args.vararg, args.kwarg):
            if extra is not None:
                all_args.append(extra)
        for a in all_args:
            if a.annotation is not None:
                self.visit(a.annotation)
        if node.returns is not None:
            self.visit(node.returns)
        outer = self.scope
        self._bind(node.name, Binding("other", node))
        self._push(node, "function")
        for a in all_args:
            starred = a is args.vararg or a is args.kwarg
            self.scope.bind(a.arg, Binding("other" if starred else "param", a, annotation=a.annotation, scope=outer))
            self.m.scope_of[a] = self.scope
        for stmt in node.body:
            self.visit(stmt)
        self.scope = outer

    visit_FunctionDef = _function
    visit_AsyncFunctionDef = _function

    def visit_Lambda(self, node: ast.Lambda) -> None:
        args = node.args
        for default in list(args.defaults) + [d for d in args.kw_defaults if d is not None]:
            self.visit(default)
        outer = self.scope
        self._push(node, "function")
        for a in list(args.posonlyargs) + list(args.args) + list(args.kwonlyargs) + \
                [x for x in (args.vararg, args.kwarg) if x is not None]:
            self.scope.bind(a.arg, Binding("other", a))
        self.visit(node.body)
        self.scope = outer

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expr in list(node.decorator_list) + list(node.bases) + [k.value for k in node.keywords]:
            self.visit(expr)
        outer = self.scope
        self._bind(node.name, Binding("other", node))
        self._push(node, "class")
        for stmt in node.body:
            self.visit(stmt)
        self.scope = outer

    def _comprehension(self, node) -> None:
        outer = self.scope
        self._push(node, "comprehension")
        for gen in node.generators:
            self.visit(gen.iter)
            self._bind_target(gen.target, None, simple=False, comp=True)
            for cond in gen.ifs:
                self.visit(cond)
        if isinstance(node, ast.DictComp):
            self.visit(node.key)
            self.visit(node.value)
        else:
            self.visit(node.elt)
        self.scope = outer

    visit_ListComp = _comprehension
    visit_SetComp = _comprehension
    visit_GeneratorExp = _comprehension
    visit_DictComp = _comprehension

    # -- bindings
    def visit_Global(self, node: ast.Global) -> None:
        self.scope.global_names.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.scope.nonlocal_names.update(node.names)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.m.scope_of[alias] = self.scope
            if alias.asname:
                self._bind(alias.asname, Binding("import", alias, qualname=alias.name, guarded=self.guard > 0))
            else:
                root = alias.name.split(".")[0]
                self._bind(root, Binding("import", alias, qualname=root, guarded=self.guard > 0))
            self.m.imports.append((node, alias, alias.name, self.guard > 0))

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            self.m.scope_of[alias] = self.scope
            if node.level or not node.module:
                if alias.name != "*":
                    self._bind(alias.asname or alias.name, Binding("other", alias))
                continue
            if alias.name == "*":
                self.m.star_imports.append(node.module)
                self.m.imports.append((node, alias, node.module, self.guard > 0))
                continue
            full = f"{node.module}.{alias.name}"
            self._bind(alias.asname or alias.name, Binding("import", alias, qualname=full, guarded=self.guard > 0))
            self.m.imports.append((node, alias, full, self.guard > 0))

    def visit_Try(self, node) -> None:
        guards = any(_handler_names(h) & _IMPORT_GUARDS for h in node.handlers)
        if node.body and any(_handler_names(h) & _ATTRIBUTE_GUARDS for h in node.handlers):
            # `try: qc.cnot(0, 1)` / `except AttributeError: qc.cx(0, 1)`: the code copes with either API
            last = node.body[-1]
            self.m.guarded_regions.append((node.body[0].lineno, last.end_lineno or last.lineno))
        self.guard += guards
        for stmt in node.body:
            self.visit(stmt)
        for handler in node.handlers:
            self.visit(handler)
        self.guard -= guards
        for stmt in list(node.orelse) + list(node.finalbody):
            self.visit(stmt)

    visit_TryStar = visit_Try

    def visit_If(self, node: ast.If) -> None:
        # `if qiskit.__version__ < "1.0": ...`: both branches are written for some other version
        for n in ast.walk(node.test):
            ident = n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute) else ""
            if "version" in ident.lower():
                self.m.guarded_regions.append((node.lineno, node.end_lineno or node.lineno))
                break
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.type is not None:
            self.visit(node.type)
        if node.name:
            self._bind(node.name, Binding("other", node))
        for stmt in node.body:
            self.visit(stmt)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.visit(node.value)
        for target in node.targets:
            self._bind_target(target, node.value, simple=True)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.annotation)
        if node.value is not None:
            self.visit(node.value)
        if node.value is None and not isinstance(node.target, ast.Name):
            self.visit(node.target)
            return
        self._bind_target(node.target, node.value, simple=True, annotation=node.annotation)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.value)
        self._bind_target(node.target, None, simple=False)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self.visit(node.value)
        self._bind_target(node.target, node.value, simple=True)

    def _for(self, node) -> None:
        self.visit(node.iter)
        self._bind_target(node.target, None, simple=False)
        for stmt in list(node.body) + list(node.orelse):
            self.visit(stmt)

    visit_For = _for
    visit_AsyncFor = _for

    def _with(self, node) -> None:
        for item in node.items:
            self.visit(item.context_expr)
            if item.optional_vars is not None:
                self._bind_target(item.optional_vars, None, simple=False)
        for stmt in node.body:
            self.visit(stmt)

    visit_With = _with
    visit_AsyncWith = _with

    def visit_MatchAs(self, node) -> None:
        if node.name:
            self._bind(node.name, Binding("other", node))
        self.generic_visit(node)

    def visit_MatchStar(self, node) -> None:
        if node.name:
            self._bind(node.name, Binding("other", node))

    def visit_MatchMapping(self, node) -> None:
        if node.rest:
            self._bind(node.rest, Binding("other", node))
        self.generic_visit(node)


# --------------------------------------------------------------------------------------------
# Names the kind inference knows. Every alias path a class can be imported from is listed.
# --------------------------------------------------------------------------------------------

QUANTUM_CIRCUIT = frozenset({
    "qiskit.QuantumCircuit", "qiskit.circuit.QuantumCircuit", "qiskit.circuit.quantumcircuit.QuantumCircuit",
})
#: ``QuantumCircuit`` subclasses of ``qiskit.circuit.library`` (instances have every circuit method).
LIBRARY_CIRCUITS = frozenset({
    "QFT", "TwoLocal", "NLocal", "EfficientSU2", "RealAmplitudes", "ExcitationPreserving", "PauliTwoDesign",
    "ZZFeatureMap", "ZFeatureMap", "PauliFeatureMap", "QAOAAnsatz", "EvolvedOperatorAnsatz", "QuantumVolume",
    "GroverOperator", "PhaseEstimation",
})
TRANSPILE = frozenset({"qiskit.transpile", "qiskit.compiler.transpile", "qiskit.compiler.transpiler.transpile"})
PASS_MANAGER_FACTORIES = frozenset({
    "qiskit.generate_preset_pass_manager", "qiskit.transpiler.generate_preset_pass_manager",
    "qiskit.transpiler.preset_passmanagers.generate_preset_pass_manager",
    "qiskit.transpiler.PassManager", "qiskit.transpiler.StagedPassManager",
    "qiskit.transpiler.passmanager.PassManager", "qiskit.transpiler.passmanager.StagedPassManager",
})
SAMPLER_V2 = frozenset({
    "qiskit.primitives.StatevectorSampler", "qiskit.primitives.BackendSamplerV2",
    "qiskit_aer.primitives.SamplerV2", "qiskit_ibm_runtime.SamplerV2",
})
ESTIMATOR_V2 = frozenset({
    "qiskit.primitives.StatevectorEstimator", "qiskit.primitives.BackendEstimatorV2",
    "qiskit_aer.primitives.EstimatorV2", "qiskit_ibm_runtime.EstimatorV2",
})
#: Unversioned names that are the V2 classes since qiskit-ibm-runtime 0.28 (V1 removed).
RUNTIME_UNVERSIONED_SAMPLER = "qiskit_ibm_runtime.Sampler"
RUNTIME_UNVERSIONED_ESTIMATOR = "qiskit_ibm_runtime.Estimator"
RUNTIME_SERVICE = frozenset({
    "qiskit_ibm_runtime.QiskitRuntimeService", "qiskit_ibm_runtime.qiskit_runtime_service.QiskitRuntimeService",
})
#: Circuit methods that return a new circuit (unless called with ``inplace=True``).
_CIRCUIT_RETURNING = frozenset({
    "copy", "copy_empty_like", "decompose", "inverse", "reverse_bits", "reverse_ops", "repeat", "power",
    "assign_parameters", "compose", "tensor", "remove_final_measurements", "bind_parameters",
})
#: Circuit-returning methods that keep the circuit's classical registers as they are.
REGISTER_PRESERVING = frozenset({"copy", "decompose", "assign_parameters", "bind_parameters"})

_IN_PROGRESS = "<in-progress>"


def _keyword(call: ast.Call, name: str) -> ast.expr | None:
    for kw in call.keywords:
        if kw.arg == name:
            return kw.value
    return None


def is_true(expr: ast.expr | None) -> bool:
    return isinstance(expr, ast.Constant) and expr.value is True


class Module:
    """One parsed module with its scopes and bindings."""

    def __init__(self, tree: ast.Module, *, runtime_unversioned_is_v2: bool = True) -> None:
        self.tree = tree
        self.root = Scope(tree, "module")
        self.scopes: dict[ast.AST, Scope] = {tree: self.root}
        self.scope_of: dict[ast.AST, Scope] = {}
        #: (statement, alias node, full dotted name, guarded)
        self.imports: list[tuple[ast.stmt, ast.alias, str, bool]] = []
        self.star_imports: list[str] = []
        self.parents: dict[ast.AST, ast.AST] = {}
        #: line ranges (inclusive) of code that is explicitly written for several Qiskit versions
        self.guarded_regions: list[tuple[int, int]] = []
        self._loads: list[ast.expr] | None = None
        self._kinds: dict[int, str | None] = {}
        self._busy: set[int] = set()
        self._all_bound: set[str] | None = None
        self.sampler_v2 = set(SAMPLER_V2)
        self.estimator_v2 = set(ESTIMATOR_V2)
        if runtime_unversioned_is_v2:
            self.sampler_v2.add(RUNTIME_UNVERSIONED_SAMPLER)
            self.estimator_v2.add(RUNTIME_UNVERSIONED_ESTIMATOR)
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                self.parents[child] = parent
        _Binder(self).visit(tree)

    # -- scopes and bindings
    def scope(self, node: ast.AST) -> Scope:
        return self.scope_of.get(node, self.root)

    def lookup(self, name: str, scope: Scope) -> list[Binding] | None:
        s: Scope | None = scope
        first = True
        while s is not None:
            if name in s.bindings and (first or s.kind != "class"):
                return s.bindings[name]
            first = False
            s = s.parent
        return None

    def bindings_of(self, expr: ast.expr, scope: Scope | None = None) -> list[Binding] | None:
        """Bindings of a plain name, or of ``self.attr`` inside a class."""
        scope = scope or self.scope(expr)
        if isinstance(expr, ast.Name):
            return self.lookup(expr.id, scope)
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "self":
            s: Scope | None = scope
            while s is not None and s.kind != "class":
                s = s.parent
            if s is not None:
                return s.bindings.get("self." + expr.attr)
        return None

    def _bound_anywhere(self, name: str) -> bool:
        if self._all_bound is None:
            self._all_bound = {n for s in self.scopes.values() for n in s.bindings}
        return name in self._all_bound

    def imports_root(self, *roots: str) -> bool:
        """Does the module import anything from one of these top-level packages?"""
        return any(full.split(".")[0] in roots for _, _, full, _ in self.imports)

    # -- dotted names
    def resolve(self, expr: ast.expr, scope: Scope | None = None) -> str | None:
        """The dotted name ``expr`` refers to through imports, or None."""
        scope = scope or self.scope(expr)
        if isinstance(expr, ast.Name):
            bindings = self.lookup(expr.id, scope)
            if bindings is None:
                if (len(set(self.star_imports)) == 1 and expr.id not in _BUILTINS
                        and not self._bound_anywhere(expr.id)):
                    return f"{self.star_imports[0]}.{expr.id}"
                return None
            names = {b.qualname if b.kind == "import" else None for b in bindings}
            if len(names) == 1:
                return next(iter(names))
            return None
        if isinstance(expr, ast.Attribute):
            base = self.resolve(expr.value, scope)
            return f"{base}.{expr.attr}" if base else None
        return None

    def resolved_via_star(self, expr: ast.expr) -> bool:
        return isinstance(expr, ast.Name) and self.lookup(expr.id, self.scope(expr)) is None

    # -- kinds
    def origin(self, expr: ast.expr, scope: Scope | None = None, _depth: int = 0) -> tuple[ast.expr, Scope]:
        """Follow names that have exactly one plain assignment back to the assigned expression."""
        scope = scope or self.scope(expr)
        if _depth > 20:
            return expr, scope
        if isinstance(expr, ast.Name) or (isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name)
                                           and expr.value.id == "self"):
            bindings = self.bindings_of(expr, scope)
            if bindings and len(bindings) == 1 and bindings[0].kind == "assign" and bindings[0].value is not None:
                b = bindings[0]
                return self.origin(b.value, b.scope or scope, _depth + 1)
        return expr, scope

    def kind(self, expr: ast.expr, scope: Scope | None = None) -> str | None:
        """What ``expr`` certainly is: "circuit", "sampler_v2", "estimator_v2", "sampler_job",
        "estimator_job", "sampler_result", "estimator_result", "sampler_pub_result",
        "estimator_pub_result", "runtime_service", "ibm_backend", "pass_manager", or None."""
        scope = scope or self.scope(expr)
        k = self._kind(expr, scope)
        return None if k == _IN_PROGRESS else k

    def _kind(self, expr: ast.expr, scope: Scope) -> str | None:
        key = id(expr)
        if key in self._kinds:
            return self._kinds[key]
        if key in self._busy:
            return _IN_PROGRESS
        self._busy.add(key)
        try:
            result = self._compute_kind(expr, scope)
        finally:
            self._busy.discard(key)
        if result != _IN_PROGRESS:
            self._kinds[key] = result
        return result

    def _annotation_kind(self, annotation: ast.expr | None, scope: Scope) -> str | None:
        if annotation is None:
            return None
        if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
            try:
                annotation = ast.parse(annotation.value, mode="eval").body
            except SyntaxError:
                return None
            # names in a string annotation resolve in the same scope
        name = self.resolve(annotation, scope)
        return self._class_kind(name)

    def _class_kind(self, name: str | None) -> str | None:
        if name is None:
            return None
        if name in QUANTUM_CIRCUIT:
            return "circuit"
        if name.startswith("qiskit.circuit.library.") and name.rsplit(".", 1)[1] in LIBRARY_CIRCUITS:
            return "circuit"
        if name in self.sampler_v2:
            return "sampler_v2"
        if name in self.estimator_v2:
            return "estimator_v2"
        if name in RUNTIME_SERVICE:
            return "runtime_service"
        if name in PASS_MANAGER_FACTORIES:
            return "pass_manager"
        return None

    def _name_kind(self, expr: ast.expr, scope: Scope) -> str | None:
        bindings = self.bindings_of(expr, scope)
        if not bindings:
            return None
        kinds: set[str | None] = set()
        for b in bindings:
            if b.kind == "assign":
                k = self._annotation_kind(b.annotation, b.scope or scope)
                if k is None and b.value is not None:
                    k = self._kind(b.value, b.scope or scope)
            elif b.kind == "param":
                k = self._annotation_kind(b.annotation, b.scope or scope)
            else:
                k = None
            if k == _IN_PROGRESS:
                continue  # a self-reference (`qc = qc.compose(x)`) neither proves nor disproves
            kinds.add(k)
        if not kinds:
            return _IN_PROGRESS
        if len(kinds) == 1:
            return next(iter(kinds))
        return None

    def _compute_kind(self, expr: ast.expr, scope: Scope) -> str | None:
        if isinstance(expr, ast.Name):
            return self._name_kind(expr, scope)
        if isinstance(expr, ast.Attribute):
            if isinstance(expr.value, ast.Name) and expr.value.id == "self":
                return self._name_kind(expr, scope)
            return None
        if isinstance(expr, ast.Await):
            return self._kind(expr.value, scope)
        if isinstance(expr, ast.NamedExpr):
            return self._kind(expr.value, scope)
        if isinstance(expr, ast.Subscript):
            base = self._kind(expr.value, scope)
            if base == _IN_PROGRESS:
                return base
            if isinstance(expr.slice, ast.Slice):
                return None
            return {"sampler_result": "sampler_pub_result", "estimator_result": "estimator_pub_result"}.get(base or "")
        if not isinstance(expr, ast.Call):
            return None
        func = expr.func
        name = self.resolve(func, scope)
        if name is not None:
            k = self._class_kind(name)
            if k == "runtime_service":
                channel = _keyword(expr, "channel")
                if not (channel is None or (isinstance(channel, ast.Constant) and channel.value != "local")):
                    return None  # local testing mode (or unknown): its backends are fake backends with run()
            if k is not None:
                return k
            if name in TRANSPILE and expr.args:
                inner = self._kind(expr.args[0], scope)
                return inner if inner in ("circuit", _IN_PROGRESS) else None
            return None
        if isinstance(func, ast.Attribute):
            recv = self._kind(func.value, scope)
            if recv == _IN_PROGRESS:
                return recv
            m = func.attr
            if recv == "circuit":
                if m in _CIRCUIT_RETURNING and not is_true(_keyword(expr, "inplace")):
                    if m == "remove_final_measurements" and _keyword(expr, "inplace") is None:
                        return None  # in place by default: returns None
                    return "circuit"
                return None
            if recv == "pass_manager" and m == "run" and expr.args:
                inner = self._kind(expr.args[0], scope)
                return inner if inner in ("circuit", _IN_PROGRESS) else None
            if recv in ("sampler_v2", "estimator_v2") and m == "run":
                return "sampler_job" if recv == "sampler_v2" else "estimator_job"
            if recv in ("sampler_job", "estimator_job") and m == "result":
                return "sampler_result" if recv == "sampler_job" else "estimator_result"
            if recv == "runtime_service" and m in ("backend", "least_busy", "get_backend"):
                return "ibm_backend"
        return None

    # -- uses
    def uses(self, binding_list: list[Binding]) -> Iterator[ast.expr]:
        """Every load of a name (or ``self.attr``) that refers to exactly this list of bindings."""
        if self._loads is None:
            self._loads = [
                n for n in ast.walk(self.tree)
                if (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load))
                or (isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load)
                    and isinstance(n.value, ast.Name) and n.value.id == "self")]
        for node in self._loads:
            if self.bindings_of(node) is binding_list:
                yield node

    def is_guarded(self, line: int) -> bool:
        return any(start <= line <= end for start, end in self.guarded_regions)
