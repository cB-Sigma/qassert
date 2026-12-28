"""`qassert` command line.

Exit codes: 0 pass, 1 fail, 2 inconclusive, 3 error (bad input or internal error),
4 the check reached pass or fail but the proof certificate asked for with
``--certificate`` was not written (the verdict is in the output; a message on
stderr says why). In ``--format json`` mode exactly one JSON document is
printed to stdout.

``qassert lint`` uses the same codes: 0 no finding at or above ``--fail-on``,
1 findings, 2 part of the input could not be parsed (and nothing failed), 3 bad
usage or nothing could be linted. ``--format sarif`` prints one SARIF 2.1.0 log.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable

from qassert.result import CODES, CheckResult, input_error

EXIT_CODES = {"pass": 0, "fail": 1, "inconclusive": 2, "error": 3}
#: ``--certificate PATH`` was given, the verdict is pass or fail, and no certificate was written.
EXIT_NO_CERTIFICATE = 4

CERTIFICATE_HELP = ("write a proof certificate of the verdict to PATH (qucert format, docs/certificates.md), which "
                    "an independent checker can verify without qassert. Without --engine this option selects the "
                    "engine 'exact'; its certificate carries the circuit's program text (version 1.1) unless "
                    "--no-certificate-source is given (version 1.0). When that engine cannot take the circuits "
                    "(angles that are not multiples of pi/2^k, too many qubits) the default engine runs and a "
                    "version 1.1 certificate is built for its verdict where one exists (any angles up to 8 qubits, "
                    "Clifford and CNOT+phase circuits of any width; failing those, for an equivalence up to a "
                    "global phase, a version 1.2 certificate with a rewrite proof, which needs a checker for "
                    "1.2, or for 1.3 when the proof uses the rule pp); when a proof engine (tableau, phasepoly, interval, symbolic, zx) decided the check, "
                    "the certificate is the evidence it decided with. "
                    "--engine interval takes the 16-qubit states and 8-qubit equivalences that are too much "
                    "work for a certificate after the check. If the check reaches pass or fail but no "
                    "certificate can be written, nothing is written to PATH, the reason goes to stderr (and "
                    "details.certificate) and the exit code is 4")
CERTIFICATE_SOURCE_HELP = ("accepted for compatibility; this is the default. With --certificate, a certificate of the "
                           "exact engine carries the circuit's program text (OpenQASM 2, profile qasm2-flat) when "
                           "there is one, so that a checker derives the gate list from the program itself (a "
                           "version 1.1 certificate). When there is none, the version 1.0 certificate is written "
                           "and details.certificate.source_not_linked says why")
NO_CERTIFICATE_SOURCE_HELP = ("with --certificate: do not put the program text into a certificate of the exact "
                              "engine, which keeps it a version 1.0 file for 1.0 checkers. Certificates with a 1.1 "
                              "evidence type always carry the text when there is one")


def _certificate_options(parser) -> None:
    """``--certificate PATH`` and the switch for the program text."""
    parser.add_argument("--certificate", default=None, metavar="PATH", help=CERTIFICATE_HELP)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--certificate-source", dest="certificate_source", action="store_true", default=True,
                        help=CERTIFICATE_SOURCE_HELP)
    source.add_argument("--no-certificate-source", dest="certificate_source", action="store_false",
                        help=NO_CERTIFICATE_SOURCE_HELP)


#: `function` simulates every basis input: with --timeout, circuits above this width run in a worker.
FUNCTION_INLINE_QUBITS = 8

ENGINE_HELP = ("engine that does the work: auto (default: the strongest guarantee that supports the input), "
               "cross-check (two independent engines must agree), or an engine name; `qassert engines` lists "
               "them with their guarantees (proven, formal, exact, bounded, heuristic). Besides the simulators "
               "(statevector, stabilizer, qcec, branch, aer, mps, exact) there are the proof engines, which "
               "decide a check with a proof or not at all and give confidence 'proven': tableau (Clifford "
               "circuits, up to 16384 qubits), phasepoly (x, cx, swap and diagonal gates with any angles, up "
               "to 16384 qubits; equiv only), interval (any gates and angles; state up to 16 qubits, equiv up "
               "to 8), symbolic (exact identities in the angles, equiv up to 7 qubits; with unbound "
               "parameters: the proof for all values), zx (a rewrite proof in the ZX calculus: equiv up to a "
               "global phase, pass only, any gates and angles, up to 16384 qubits; e.g. a Clifford+T circuit "
               "against its optimised version). auto uses them where no other engine decides, and before "
               "QCEC when the proof is cheap; zx only where equiv would otherwise be inconclusive")


def _int_list(text: str) -> list[int]:
    try:
        return [int(x) for x in text.replace(" ", "").split(",") if x != ""]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated qubit indices like 0,1 — got {text!r}")


def _int_list_or_none(text: str) -> list[int]:
    """Like _int_list, but '', 'none' or '[]' give an empty list (compare nothing)."""
    if text.strip().lower() in ("", "none", "[]"):
        return []
    return _int_list(text)


def _nonneg_int(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}")
    if v < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return v


def _positive_float(text: str) -> float:
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number of seconds, got {text!r}") from None
    if not v > 0 or v == float("inf"):
        raise argparse.ArgumentTypeError("must be a positive number of seconds")
    return v


def _engine_name(text: str) -> str:
    """``--engine`` value: 'auto', 'cross-check' or the name of a usable engine (registry is read lazily)."""
    from qassert.engines import registry

    names = registry.names()
    if text in ("auto", "cross-check") or text in names:
        return text
    choices = ", ".join(["auto", "cross-check"] + names)
    failed = [f for f in registry.available(details=True) if f.get("status") == "error" and f.get("name") == text]
    extra = f" (an engine of that name failed to load: {failed[0].get('error')})" if failed else ""
    raise argparse.ArgumentTypeError(f"invalid choice: {text!r}{extra} (choose from {choices})")


def _read_arg(value: str) -> str:
    """'-' means read the circuit/target from stdin."""
    if value == "-":
        return sys.stdin.read()
    return value


def _call(tool: str, fn: Callable[[], CheckResult]) -> CheckResult:
    from qassert.io import QAssertInputError

    try:
        return fn()
    except QAssertInputError as exc:
        from qassert.convert import error_result

        return error_result(tool, exc)  # QA904, or the code of a Cirq / PennyLane conversion error
    except ImportError as exc:
        return CheckResult(tool, "error", f"qassert component unavailable: {exc}", confidence="none")
    except Exception as exc:  # never crash without a JSON document
        return CheckResult(tool, "error", f"internal error: {type(exc).__name__}: {exc}", confidence="none",
                           details={"exception": type(exc).__name__})


def _check(name: str, args, *pos: Any, **kw: Any) -> CheckResult:
    """Run core check ``name`` under the optional ``--timeout`` wall-clock limit."""
    from qassert._deadline import run_check

    return run_check(name, *pos, timeout=args.timeout, timeout_source="the --timeout option", **kw)


def _optional(name: str, flag: str, kwarg: str, value: Any, kw: dict[str, Any]) -> None:
    """Pass ``kwarg`` to the core only when the user set it (older cores lack some options)."""
    from qassert._deadline import supports_kwarg

    if value is None:
        return
    if not supports_kwarg(name, kwarg):
        raise_input(f"{flag} is not supported by this version of qassert's {name} check",
                    hint=f"Upgrade qassert, or drop {flag}.")
    kw[kwarg] = value


BINDINGS_HELP = ("values for the parameters of a parameterised circuit (OpenQASM 3 `input float theta;`, or a "
                 "Qiskit circuit with Parameters), as JSON or a .json file: one object like "
                 "'{\"theta\": 0.5, \"phi\": \"pi/4\"}', or a list of objects for one check per object (fail if "
                 "any fails, pass only if all pass, else inconclusive)")


def _bindings(args, name: str, kw: dict[str, Any]) -> None:
    """``--bindings JSON|FILE``: parameter values, passed to the core as ``bindings=``."""
    raw = getattr(args, "bindings", None)
    if raw is None:
        return
    text = raw
    if not raw.lstrip().startswith(("{", "[")) and os.path.isfile(raw):
        try:
            with open(raw, encoding="utf-8") as handle:
                text = handle.read()
        except OSError as exc:
            raise_input(f"--bindings: cannot read {raw!r}: {exc}")
    try:
        value = json.loads(text)
    except ValueError as exc:
        raise_input(f"--bindings is not valid JSON ({exc})",
                    hint="Example: --bindings '{\"theta\": 0.5, \"phi\": \"pi/4\"}'")
    _optional(name, "--bindings", "bindings", value, kw)


def _certificate_request(args, name: str, sources: dict[str, Any], kw: dict[str, Any]) -> None:
    """``--certificate PATH``: pass the request to the core; the engine defaults to ``exact``."""
    if getattr(args, "certificate", None) is None:
        return
    from qassert._deadline import supports_kwarg
    from qassert.certificate import Request

    if not supports_kwarg(name, "certificate"):
        raise_input(f"--certificate is not supported by this version of qassert's {name} check")
    try:
        kw["certificate"] = Request(path=args.certificate, sources={k: v for k, v in sources.items() if v},
                                    link_source=bool(getattr(args, "certificate_source", True)),
                                    engine_fallback=args.engine is None)
    except (TypeError, ValueError) as exc:
        raise_input(f"--certificate: {exc}")
    if args.engine is None:
        kw["engine"] = "exact"


def _cmd_state(args) -> CheckResult:
    def run():
        from qassert.io import load_circuit_source, load_target_for

        sources: dict[str, Any] = {}
        circ, sources["circuit"] = load_circuit_source(_read_arg(args.circuit))
        target = load_target_for(args.target, circ, qubits=args.qubits, clbits=args.clbits, sources=sources)
        kw: dict[str, Any] = {}
        _certificate_request(args, "assert_state", sources, kw)
        _optional("assert_state", "--no-apply-layout", "apply_layout", False if args.no_apply_layout else None, kw)
        _optional("assert_state", "--clbits", "clbits", args.clbits, kw)
        _optional("assert_state", "--average-outcomes", "per_outcome", False if args.average_outcomes else None, kw)
        _optional("assert_state", "--engine", "engine", args.engine, kw)
        _bindings(args, "assert_state", kw)
        return _check("assert_state", args, circ, target, atol=args.atol,
                      up_to_global_phase=not args.exact_phase, qubits=args.qubits, **kw)
    return _call("assert_state", run)


def _cmd_trace(args) -> CheckResult:
    def run():
        from qassert.io import load_circuit

        kw: dict[str, Any] = {}
        _optional("trace", "--no-apply-layout", "apply_layout", False if args.no_apply_layout else None, kw)
        _optional("trace", "--max-branches", "max_branches", args.max_branches, kw)
        _optional("trace", "--engine", "engine", args.engine, kw)
        _bindings(args, "trace", kw)
        return _check("trace", args, load_circuit(_read_arg(args.circuit)), max_qubits=args.max_qubits,
                      top_k=args.top_k, **kw)
    return _call("trace", run)


def _cmd_equiv(args) -> CheckResult:
    def run():
        from qassert.io import load_circuit_source

        if args.a == "-" and args.b == "-":
            raise_input("only one of A and B can be '-' (stdin)")
        sources: dict[str, Any] = {}
        a, sources["a"] = load_circuit_source(_read_arg(args.a))
        b, sources["b"] = load_circuit_source(_read_arg(args.b))
        kw: dict[str, Any] = {}
        _certificate_request(args, "equiv", sources, kw)
        _optional("equiv", "--compare", "compare", args.compare, kw)
        _optional("equiv", "--input-qubits", "input_qubits", args.input_qubits, kw)
        _optional("equiv", "--output-qubits", "output_qubits", args.output_qubits, kw)
        _optional("equiv", "--output-clbits", "output_clbits", args.output_clbits, kw)
        _optional("equiv", "--engine", "engine", args.engine, kw)
        _bindings(args, "equiv", kw)
        return _check("equiv", args, a, b, up_to_global_phase=not args.exact_phase, method=args.method, **kw)
    return _call("equiv", run)


def _cmd_function(args) -> CheckResult:
    def run():
        from qassert import _function_io as fio
        from qassert.io import load_circuit_source

        if (args.truth_table is None) == (args.expr is None):
            raise_input("give exactly one of --truth-table and --expr")
        sources: dict[str, Any] = {}
        circ, sources["circuit"] = load_circuit_source(_read_arg(args.circuit))
        function = args.expr if args.expr is not None else fio.load_truth_table(args.truth_table)
        kw: dict[str, Any] = {}
        _certificate_request(args, "assert_function", sources, kw)
        for name, value in (
            ("outputs", fio.registers(args.outputs, "--outputs")), ("ancillas", fio.flat(args.ancillas, "--ancillas")),
            ("borrowed", fio.flat(args.borrowed, "--borrowed")), ("garbage", fio.flat(args.garbage, "--garbage")),
            ("bit_order", fio.bit_order(args.bit_order)), ("max_basis_states", args.max_basis_states),
            ("apply_layout", False if args.no_apply_layout else None), ("engine", args.engine),
        ):
            if value is not None:
                kw[name] = value
        # every basis input is simulated, so the time limit is enforced by a worker from 9 qubits on
        return _check("assert_function", args, circ, function, inputs=fio.registers(args.inputs, "--inputs"),
                      kind=args.kind, atol=args.atol, up_to_global_phase=not args.exact_phase, method=args.method,
                      inline_max_qubits=FUNCTION_INLINE_QUBITS, **kw)
    return _call("assert_function", run)


def _cmd_cost(args) -> CheckResult:
    def run():
        from qassert.io import load_circuit

        budget: dict[str, int] = {}
        if args.max_2q is not None:
            budget["two_qubit_gates"] = args.max_2q
        if args.max_depth is not None:
            budget["depth"] = args.max_depth
        if args.max_size is not None:
            budget["size"] = args.max_size
        if args.max_t_count is not None:
            budget["t_count"] = args.max_t_count
        if args.max_t_depth is not None:
            budget["t_depth"] = args.max_t_depth
        kw: dict[str, Any] = {}
        _optional("cost", "--synthesis-epsilon", "synthesis_epsilon", args.synthesis_epsilon, kw)
        _bindings(args, "cost", kw)
        return _check("cost", args, load_circuit(_read_arg(args.circuit)), backend=args.backend,
                      optimization_level=args.opt_level, seed=args.seed, budget=budget or None, **kw)
    return _call("cost", run)


def raise_input(message: str, hint: str | None = None):  # noqa: D103
    from qassert.io import QAssertInputError

    raise QAssertInputError(message, hint)


def _cmd_backends(args) -> CheckResult:
    def run():
        from qassert.core.cost import DEFAULT_BACKEND, available_backends

        names = available_backends()
        return CheckResult("backends", "pass", f"{len(names)} backend names available", confidence="exact",
                           details={"backends": names, "default": DEFAULT_BACKEND})
    return _call("backends", run)


def _cmd_engines(args) -> CheckResult:
    def run():
        from qassert.engines import registry

        entries = registry.available(details=True)
        usable = [e["name"] for e in entries if e.get("status") == "ok"]
        failed = [e for e in entries if e.get("status") != "ok"]
        summary = f"{len(usable)} engines available ({', '.join(usable)})"
        if failed:
            summary += f"; {len(failed)} could not be loaded ({', '.join(str(e.get('name')) for e in failed)})"
        return CheckResult("engines", "pass", summary, confidence="exact",
                           details={"engines": entries, "modes": ["auto", "cross-check"],
                                    "guarantees": ["proven", "formal", "exact", "bounded", "heuristic"]})
    return _call("engines", run)


def _cmd_lint(args) -> CheckResult:
    """``qassert lint``: static analysis only; the linted files are read, never imported or run."""
    def run():
        from qassert import lint

        if args.list_rules:
            table = lint.rules_table()
            return CheckResult("lint_rules", "pass", f"{len(table)} lint rules", confidence="none",
                               details={"rules": table})
        versions: dict[str, str] = {}
        for item in args.package_version or []:
            name, sep, version = item.partition("=")
            if not sep or not name.strip() or not version.strip():
                raise_input(f"--package-version expects NAME=VERSION, got {item!r}",
                            hint="Example: --package-version qiskit-ibm-runtime=0.30")
            versions[name.strip()] = version.strip()
        options = dict(qiskit_version=args.qiskit_version, package_versions=versions, select=args.select,
                       ignore=args.ignore, fail_on=args.fail_on, fix=args.fix)
        if not args.paths:
            raise_input("lint needs at least one file or directory (or '-' for stdin)")
        if "-" in args.paths:
            if len(args.paths) != 1:
                raise_input("'-' (stdin) cannot be combined with other paths")
            return lint.lint_source(sys.stdin.read(), filename=args.stdin_filename or "<stdin>", **options)
        return lint.lint_paths(args.paths, **options)
    return _call("lint", run)


def _cmd_codes(args) -> CheckResult:
    return CheckResult("codes", "pass", f"{len(CODES)} finding codes", confidence="exact",
                       details={"codes": dict(CODES)})


def _fmt(value: Any) -> str:
    if isinstance(value, list) and len(value) == 2 and all(isinstance(v, (int, float)) for v in value):
        re_, im = value
        return f"{re_:+.4f}{im:+.4f}j"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def render_text(result: CheckResult) -> str:
    if result.tool == "lint":
        from qassert.lint import render_text as render_lint

        return render_lint(result)
    d = result.to_dict()
    lines = [str(result)]
    if d["metrics"]:
        lines.append("  metrics: " + ", ".join(f"{k}={_fmt(v)}" for k, v in d["metrics"].items()))
    for f in d["findings"]:
        data = f.get("data") or {}
        for key in ("diffs", "top_diffs", "counterexample", "counterexamples", "inputs_with_other_phase"):
            if key in data:
                lines.append(f"    {f['code']} {key}: {json.dumps(data[key])[:400]}")
    det = d["details"]
    if result.tool == "trace" and isinstance(det.get("steps"), list):
        for step in det["steps"]:
            top = ", ".join(
                f"|{s.get('basis')}> " + (_fmt(s["amplitude"]) if "amplitude" in s else f"p={_fmt(s.get('prob'))}")
                for s in step.get("top_states", [])
            )
            ent = step.get("entangled_pairs") or []
            lines.append(f"  [{step.get('index')}] {step.get('gate')} {step.get('qubits')}  {top}"
                         + (f"  entangled={ent}" if ent else ""))
            if step.get("num_branches", 1) > 1:
                for br in step.get("branches", []):
                    states = ", ".join(
                        f"|{s.get('basis')}> " + (_fmt(s["amplitude"]) if "amplitude" in s
                                                  else f"p={_fmt(s.get('prob'))}")
                        for s in br.get("top_states", [])
                    )
                    lines.append(f"      c={br.get('clbits')} p={_fmt(br.get('probability'))}  {states}")
                if step["num_branches"] > len(step.get("branches", [])):
                    lines.append(f"      ... {step['num_branches']} branches in total")
        if det.get("notes"):
            lines.append(f"  note: {det['notes']}")
    elif result.tool == "cost" and "before" in det:
        lines.append(f"  backend: {det['backend']['name']} ({det['backend']['topology']}, "
                     f"basis {det['backend']['basis_gates']})")
        lines.append(f"  ops before: {det['before']['count_ops']}")
        lines.append(f"  ops after:  {det['after']['count_ops']}")
        t = (det.get("t") or {}).get("before")
        if isinstance(t, dict):
            known = t["unknown_gates"] == 0
            lines.append(
                f"  T (circuit as given): T-count {t['t_count'] if known else '>= ' + str(t['t_count_lower_bound'])}, "
                f"T-depth {t['t_depth'] if known else '>= ' + str(t['t_depth_lower_bound'])}"
                + (f", {t['rotation_count']} rotation(s) not in Clifford+T" if t["rotation_count"] else "")
                + (f", {t['parameterized_rotation_count']} parameterised rotation(s)"
                   if t["parameterized_rotation_count"] else "")
                + (f", {t['unknown_gates']} gate(s) that cannot be expanded" if t["unknown_gates"] else "")
            )
            estimate = t.get("synthesis_estimate")
            if isinstance(estimate, dict):
                lines.append(f"  T estimate (NOT a count): about {estimate['t_count_estimate']} with every rotation "
                             f"approximated to {estimate['epsilon_per_rotation']:g}")
    elif result.tool == "backends":
        lines.extend(f"  {n}" for n in det["backends"])
    elif result.tool == "codes":
        lines.extend(f"  {k}  {v}" for k, v in det["codes"].items())
    elif result.tool == "lint_rules":
        for r in det["rules"]:
            when = ", ".join(x for x in (f"deprecated {r['deprecated_in']}" if r["deprecated_in"] else "",
                                         f"removed {r['removed_in']}" if r["removed_in"] else "") if x)
            lines.append(f"  {r['id']}  {r['name']}  [{r['package']}" + (f": {when}" if when else "") + "]"
                         + ("  (autofix)" if r["autofix"] else ""))
            lines.append(f"      {r['title']}")
    elif result.tool == "engines" and isinstance(det.get("engines"), list):
        for entry in det["engines"]:
            if entry.get("status") != "ok":
                lines.append(f"  {entry.get('name')}  unavailable ({entry.get('source')}): {entry.get('error')}")
                continue
            lines.append(f"  {entry['name']}  {entry.get('implementation')} {entry.get('version')}  "
                         f"[{entry.get('source')}]")
            for cap in entry.get("capabilities", []):
                limit = cap.get("max_qubits")
                low = cap.get("auto_min_qubits")
                auto = ""
                if low:
                    auto = " (not used by auto)" if limit is not None and low > limit else f" (auto from {low})"
                if cap.get("auto_max_cost") is not None:
                    auto += " (auto and cross-check: only while the estimated cost is small)"
                lines.append(f"      {cap['operation']}: {cap['guarantee']}, gate set {cap['gate_set']}, "
                             f"max qubits {'none' if limit is None else limit}" + auto)
    sym = det.get("symbolic") if isinstance(det, dict) else None
    if isinstance(sym, dict):
        lines.append(f"  parameters: {', '.join(sym.get('parameters') or [])}")
        if sym.get("decided_by") == "proof":
            lines.append(f"  proof: {sym.get('grid_points')} exact grid evaluation(s): "
                         + ", ".join(f"{g['parameter']} x{g['points']}" for g in sym.get("grid", [])))
        elif sym.get("counterexample") is not None:
            lines.append(f"  counterexample bindings: {json.dumps(sym['counterexample'])}")
        elif sym.get("not_proven_because"):
            lines.append(f"  not proven: {sym['not_proven_because']}")
    agg = det.get("aggregate") if isinstance(det, dict) else None
    if isinstance(agg, dict) and isinstance(det.get("results"), list):
        for member in det["results"]:
            lines.append(f"  bindings[{member.get('index')}] {json.dumps(member.get('bindings'))}: "
                         f"{member.get('verdict')}: {str(member.get('summary'))[:200]}")
    cert = det.get("certificate") if isinstance(det, dict) else None
    if isinstance(cert, dict):
        if cert.get("path"):
            lines.append(f"  certificate: written to {cert['path']} (sha256 {cert.get('sha256')}, scope "
                         f"'{cert.get('scope')}')")
        elif cert.get("emitted"):
            lines.append(f"  certificate: emitted (sha256 {cert.get('sha256')}, scope '{cert.get('scope')}')"
                         + (f"; {cert['write_error']}" if cert.get("write_error") else ""))
        else:
            lines.append(f"  certificate: none: {cert.get('reason')}")
        missing = cert.get("source_not_linked") if cert.get("emitted") else None
        if isinstance(missing, dict):
            for name, why in missing.items():
                why = str(why).removeprefix("no program text: ")
                lines.append(f"  certificate: no program text for circuit '{name}': {why[:300]}")
    exact = det.get("exact") if isinstance(det, dict) else None
    if isinstance(exact, dict):
        how = {
            "exact_arithmetic": "decided in exact arithmetic",
            "floating_point": "simulated exactly, compared in floating point",
            "disagreement": "exact and floating-point comparisons disagree",
        }.get(str(exact.get("decision")), "not decided")
        lines.append(f"  exact: {how} ({exact.get('ring')})" + (f": {exact['reason']}" if exact.get("reason") else ""))
        angles = exact.get("interpreted_angles") or []
        if angles:
            lines.append(f"  exact: {len(angles)} float angle(s) were read as multiples of pi/2^k:")
            for note in angles[:12]:
                lines.append(f"      [{note.get('circuit')}] {note.get('gate')} on {note.get('qubits')}: "
                             f"{note.get('value_repr')} read as {note.get('interpreted_as')}")
            if len(angles) > 12:
                lines.append(f"      ... {len(angles) - 12} more (all of them are in details.exact.interpreted_angles)")
        scope = exact.get("float_circuit")
        if isinstance(scope, dict) and scope.get("holds") is not None:
            lines.append(
                f"  exact: the verdict is {'also' if scope['holds'] else 'NOT'} proven for the circuit with its "
                f"float angles (shift bound {scope.get('shift_bound')})"
                + (f": {scope['reason']}" if scope.get("reason") else "")
            )
    return "\n".join(lines)


class _UsageError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    """Raise on usage errors so main() can still emit one JSON document (exit 3)."""

    def error(self, message: str):  # type: ignore[override]
        raise _UsageError(f"{self.prog}: {message}")


def build_parser() -> argparse.ArgumentParser:
    from qassert._version import __version__

    p = _Parser(
        prog="qassert",
        description="Deterministic checks for quantum circuits (no AI calls). "
                    "CIRCUIT is OpenQASM 2/3 text, a .qasm/.qasm2/.qasm3 file, a .py file "
                    "(file.py or file.py:NAME; the file is executed), or '-' for stdin. "
                    "Exit codes: 0 pass, 1 fail, 2 inconclusive, 3 error.",
    )
    p.add_argument("--version", action="version", version=f"qassert {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--format", choices=["json", "text"], default=None,
                        help="output format (default: json when stdout is not a terminal, else text)")
    timed = argparse.ArgumentParser(add_help=False)
    timed.add_argument("--timeout", type=_positive_float, default=None, metavar="SECONDS",
                       help="wall-clock limit; when exceeded the check is stopped and the verdict is "
                            "inconclusive (QA903, exit 2). Default: no limit (equiv: QCEC still stops "
                            "after 30 s)")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("state", parents=[common, timed],
                       help="check a circuit's output state against a target")
    s.add_argument("circuit")
    s.add_argument("--target", "-t", required=True,
                   help="named state (zero, one, plus, minus, ghz, w; 2-qubit bell/phi+, phi-, psi+, psi-), "
                        "JSON amplitudes like '[0.7071,0,0,0.7071]' (complex as [re,im] or \"a+bj\"), "
                        "JSON probabilities like '{\"00\":0.5,\"11\":0.5}', "
                        "a .json file, or a circuit source. Qiskit order: qubit 0 is the rightmost bit.")
    s.add_argument("--atol", type=float, default=1e-6)
    s.add_argument("--qubits", type=_int_list, default=None, help="check only these qubits, e.g. 0,1")
    s.add_argument("--exact-phase", action="store_true", help="do not ignore global phase")
    s.add_argument("--no-apply-layout", action="store_true",
                   help="for a transpiled circuit, compare the physical-qubit state as is instead of "
                        "undoing its layout first")
    s.add_argument("--clbits", type=_int_list, default=None,
                   help="compare a JSON probability target with the distribution of these classical bits "
                        "(final measurements included), e.g. 0,1; the first is the rightmost bit of a key")
    s.add_argument("--average-outcomes", action="store_true",
                   help="for a dynamic circuit, only require the state averaged over the measurement "
                        "outcomes to match (default: every outcome must match)")
    s.add_argument("--engine", type=_engine_name, default=None, metavar="ENGINE", help=ENGINE_HELP)
    _certificate_options(s)
    s.add_argument("--bindings", default=None, metavar="JSON", help=BINDINGS_HELP)
    s.set_defaults(func=_cmd_state)

    t = sub.add_parser("trace", parents=[common, timed], help="step-by-step state after each gate")
    t.add_argument("circuit")
    t.add_argument("--top-k", type=_nonneg_int, default=4)
    t.add_argument("--max-qubits", type=_nonneg_int, default=16)
    t.add_argument("--no-apply-layout", action="store_true",
                   help="for a transpiled circuit, report its own (physical) qubits instead of undoing its layout")
    t.add_argument("--max-branches", type=_nonneg_int, default=None,
                   help="dynamic circuits: measurement branches listed per step (default 8)")
    t.add_argument("--engine", type=_engine_name, default=None, metavar="ENGINE", help=ENGINE_HELP)
    t.add_argument("--bindings", default=None, metavar="JSON", help=BINDINGS_HELP)
    t.set_defaults(func=_cmd_trace)

    e = sub.add_parser("equiv", parents=[common, timed],
                       help="check two circuits implement the same unitary (or, for dynamic circuits, the "
                            "same quantum instrument)")
    e.add_argument("a")
    e.add_argument("b")
    e.add_argument("--method", choices=["auto", "operator", "qcec"], default="auto")
    e.add_argument("--compare", choices=["auto", "unitary", "measured"], default=None,
                   help="what must match: the full unitary, or only the measured behaviour of circuits "
                        "that end in measurements (default: the check's own default, auto)")
    e.add_argument("--exact-phase", action="store_true", help="global phase difference counts as failure")
    e.add_argument("--input-qubits", type=_int_list_or_none, default=None,
                   help="instrument comparison: qubits whose input state is arbitrary, e.g. 0 (the others "
                        "start in |0>; 'none' for no inputs). Default: all")
    e.add_argument("--output-qubits", type=_int_list_or_none, default=None,
                   help="instrument comparison: qubits whose output state is compared, the others are traced "
                        "out ('none': classical outcomes only). Default: all")
    e.add_argument("--output-clbits", type=_int_list_or_none, default=None,
                   help="instrument comparison: classical bits whose value is compared ('none': ignore the "
                        "classical bits). Default: all")
    e.add_argument("--engine", type=_engine_name, default=None, metavar="ENGINE", help=ENGINE_HELP)
    _certificate_options(e)
    e.add_argument("--bindings", default=None, metavar="JSON",
                   help=BINDINGS_HELP + ". Without it, circuits with unbound parameters are compared for ALL "
                        "parameter values: pass only with a proof, fail with a concrete binding (QA209), else "
                        "inconclusive (QA210)")
    e.set_defaults(func=_cmd_equiv)

    f = sub.add_parser("function", parents=[common, timed],
                       help="check that a circuit implements a classical function as an oracle (bit-flip, "
                            "compute, in-place or phase oracle)")
    f.add_argument("circuit")
    f.add_argument("--truth-table", default=None, metavar="JSON",
                   help="the function as JSON text or a .json file: an object {x: f(x)} or an array with entry "
                        "x = f(x). Keys and values are binary numerals of the register's width ('011') or decimal "
                        "numbers; null marks a don't-care input")
    f.add_argument("--expr", default=None, metavar="EXPRESSION",
                   help="the function as an expression over the input registers (default name: x), e.g. "
                        "'x == 5', '(a + b) %% 16', 'x[0] ^ x[1]', 'popcount(x) >= 2'")
    f.add_argument("--kind", choices=["xor", "compute", "permutation", "phase"], default="xor",
                   help="xor: |x>|y> -> |x>|y XOR f(x)> for every y (default); compute: |x>|0> -> |x>|f(x)>; "
                        "permutation: |x> -> |f(x)> in place; phase: |x> -> (-1)^f(x)|x>")
    f.add_argument("--inputs", action="append", required=True, metavar="QUBITS",
                   help="input register: qubits like 0-3 or 0,1,5 (first = least significant bit), NAME=0-3, or the "
                        "name of a register of the circuit; repeat for several registers")
    f.add_argument("--outputs", action="append", default=None, metavar="QUBITS",
                   help="output register(s), same forms (kinds xor and compute)")
    f.add_argument("--ancillas", action="append", default=None, metavar="QUBITS",
                   help="qubits that start in |0> and must end in |0> (default: every qubit without a role)")
    f.add_argument("--borrowed", action="append", default=None, metavar="QUBITS",
                   help="qubits that may start in any state and must be returned unchanged")
    f.add_argument("--garbage", action="append", default=None, metavar="QUBITS",
                   help="qubits that start in |0> and are not checked afterwards (phases are then not compared)")
    f.add_argument("--bit-order", default=None, metavar="ORDER",
                   help="little (default: the first listed qubit is the least significant bit), big, or per "
                        "register: a=big,b=little")
    f.add_argument("--atol", type=float, default=1e-8)
    f.add_argument("--exact-phase", action="store_true", help="do not ignore a global phase")
    f.add_argument("--method", choices=["auto", "bitstring", "simulate"], default="auto",
                   help="bitstring: classical reversible / phase gates only, any width; simulate: an engine")
    f.add_argument("--max-basis-states", type=_nonneg_int, default=None, metavar="N",
                   help="check every basis input up to N of them (default 2**24); above, a sample is simulated, "
                        "which can fail but never pass")
    f.add_argument("--no-apply-layout", action="store_true",
                   help="for a transpiled circuit, address its physical qubits instead of undoing its layout")
    f.add_argument("--engine", type=_engine_name, default=None, metavar="ENGINE", help=ENGINE_HELP)
    _certificate_options(f)
    f.set_defaults(func=_cmd_function)

    c = sub.add_parser("cost", parents=[common, timed], help="gate counts and depth before/after transpiling")
    c.add_argument("circuit")
    c.add_argument("--backend", default=None,
                   help="backend name (see `qassert backends`); default generic-heavyhex")
    c.add_argument("--opt-level", type=int, choices=[0, 1, 2, 3], default=2)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--max-2q", type=_nonneg_int, default=None, help="fail if transpiled 2q gate count exceeds N")
    c.add_argument("--max-depth", type=_nonneg_int, default=None, help="fail if transpiled depth exceeds N")
    c.add_argument("--max-size", type=_nonneg_int, default=None, help="fail if transpiled gate count exceeds N")
    c.add_argument("--max-t-count", type=_nonneg_int, default=None,
                   help="fail if the circuit AS GIVEN has more than N T gates (ccx = 7); inconclusive (QA402) "
                        "when it is within N but not a Clifford+T circuit (other rotations, unbound parameters)")
    c.add_argument("--max-t-depth", type=_nonneg_int, default=None,
                   help="fail if the T-depth of the circuit as given exceeds N (same rules as --max-t-count)")
    c.add_argument("--synthesis-epsilon", type=float, default=None, metavar="EPS",
                   help="also report an ESTIMATE of the T-count with every non-Clifford+T rotation approximated "
                        "to accuracy EPS (3*log2(1/EPS) T per rotation); never used for a verdict")
    c.add_argument("--bindings", default=None, metavar="JSON", help=BINDINGS_HELP)
    c.set_defaults(func=_cmd_cost)

    b = sub.add_parser("backends", parents=[common], help="list backend names accepted by `cost`")
    b.set_defaults(func=_cmd_backends)
    g = sub.add_parser("engines", parents=[common],
                       help="list simulation / verification engines with their operations, guarantees and "
                            "availability")
    g.set_defaults(func=_cmd_engines)
    lint = sub.add_parser(
        "lint",
        help="find Qiskit API drift (removed / deprecated APIs, V1-style primitive code) in Python files "
             "and notebooks, statically",
        description="Static analysis of Python source and Jupyter notebooks for Qiskit APIs that were removed "
                    "or changed (docs/lint-rules.md). Files are parsed, never imported or run. Exit codes: 0 no "
                    "finding at or above --fail-on, 1 findings, 2 part of the input could not be parsed, 3 bad "
                    "usage or nothing could be linted.")
    lint.add_argument("paths", nargs="*", metavar="PATH",
                      help=".py / .ipynb files, directories (searched recursively for both), or '-' for stdin")
    lint.add_argument("--format", choices=["json", "text", "sarif"], default=None,
                      help="output format (default: json when stdout is not a terminal, else text); sarif is "
                           "SARIF 2.1.0 for GitHub code scanning")
    lint.add_argument("--qiskit-version", default=None, metavar="VERSION",
                      help="Qiskit version the code must run on (default: the installed qiskit); a rule fires as "
                           "an error from the version that removed the API, as a warning from the one that "
                           "deprecated it")
    lint.add_argument("--package-version", action="append", default=None, metavar="NAME=VERSION",
                      help="target version of another package with version-dependent rules "
                           "(qiskit-ibm-runtime, qiskit-ibm-provider); default: installed, else latest. Repeatable")
    lint.add_argument("--select", default=None, metavar="RULES", help="only these rules (ids or names, comma-separated)")
    lint.add_argument("--ignore", default=None, metavar="RULES", help="skip these rules (ids or names, comma-separated)")
    lint.add_argument("--fail-on", choices=["error", "warning", "info", "never"], default="warning",
                      help="lowest severity that makes the verdict 'fail' (default: warning)")
    lint.add_argument("--fix", action="store_true",
                      help="apply the rewrites that are provably equivalent (docs/lint-rules.md lists them) to the "
                           "files; with '-' the fixed text is in details.fixed_source")
    lint.add_argument("--stdin-filename", default=None, metavar="NAME",
                      help="name to report for stdin; a name ending in .ipynb makes stdin a notebook")
    lint.add_argument("--list-rules", action="store_true", help="list the lint rules and exit")
    lint.set_defaults(func=_cmd_lint)
    k = sub.add_parser("codes", parents=[common], help="list finding codes")
    k.set_defaults(func=_cmd_codes)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    try:
        args = parser.parse_args(raw)
    except _UsageError as exc:
        result = input_error("cli", str(exc), hint="Run `qassert --help` or `qassert SUBCOMMAND --help`.")
        fmt = "json"
        for i, tok in enumerate(raw):
            if tok.startswith("--format="):
                fmt = tok.split("=", 1)[1]
            elif tok == "--format" and i + 1 < len(raw):
                fmt = raw[i + 1]
        if "--format" not in " ".join(raw) and sys.stdout.isatty():
            fmt = "text"
        if fmt == "text":
            sys.stderr.write(parser.format_usage())
        args = None
    code = None
    if args is not None:
        result = args.func(args)
        fmt = args.format or ("text" if sys.stdout.isatty() else "json")
        if getattr(args, "certificate", None) is not None:
            code = _after_certificate(args, result)
    if fmt == "json":
        sys.stdout.write(result.to_json() + "\n")
    elif fmt == "sarif":
        from qassert.lint import to_sarif

        sys.stdout.write(json.dumps(to_sarif(result), indent=2) + "\n")
    else:
        sys.stdout.write(render_text(result) + "\n")
    sys.stdout.flush()
    return EXIT_CODES.get(result.verdict, 3) if code is None else code


def _after_certificate(args, result: CheckResult) -> int | None:
    """After a run with ``--certificate PATH``: the exit code when no certificate was written, else None.

    The certificate is in the file, so it is not repeated in the printed
    result. A pass or fail without a written certificate exits with
    ``EXIT_NO_CERTIFICATE`` and a message on stderr.
    """
    result.certificate = None
    info = result.details.get("certificate") if isinstance(result.details, dict) else None
    if not isinstance(info, dict):
        info = {"emitted": False, "reason": "the check ended before a certificate could be considered"}
        if isinstance(result.details, dict):
            result.details["certificate"] = info
    if info.get("path"):
        return None
    reason = info.get("write_error") or info.get("reason") or "no certificate was produced"
    sys.stderr.write(f"qassert: no certificate written to {args.certificate}: {reason}\n")
    if os.path.isfile(args.certificate):
        # (left as it was, as documented; but it must not be taken for a certificate of this run)
        sys.stderr.write(
            f"qassert: warning: {args.certificate} exists and was left unchanged: it is from an earlier run, "
            "not a certificate of this result\n"
        )
    return EXIT_NO_CERTIFICATE if result.verdict in ("pass", "fail") else None


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
