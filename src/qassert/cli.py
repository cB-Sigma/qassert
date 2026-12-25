"""`qassert` command line.

Exit codes: 0 pass, 1 fail, 2 inconclusive, 3 error (bad input or internal error).
In ``--format json`` mode exactly one JSON document is printed to stdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable

from qassert.result import CODES, CheckResult, input_error

EXIT_CODES = {"pass": 0, "fail": 1, "inconclusive": 2, "error": 3}


def _int_list(text: str) -> list[int]:
    try:
        return [int(x) for x in text.replace(" ", "").split(",") if x != ""]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated qubit indices like 0,1 — got {text!r}")


def _nonneg_int(text: str) -> int:
    try:
        v = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer, got {text!r}")
    if v < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return v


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
        return input_error(tool, exc.message, hint=exc.hint)
    except ImportError as exc:
        return CheckResult(tool, "error", f"qassert component unavailable: {exc}", confidence="none")
    except Exception as exc:  # never crash without a JSON document
        return CheckResult(tool, "error", f"internal error: {type(exc).__name__}: {exc}", confidence="none",
                           details={"exception": type(exc).__name__})


def _cmd_state(args) -> CheckResult:
    def run():
        from qassert.core.states import assert_state
        from qassert.io import load_circuit, load_target

        circ = load_circuit(_read_arg(args.circuit))
        width = len(args.qubits) if args.qubits else circ.num_qubits
        target = load_target(args.target, num_qubits=width)
        return assert_state(circ, target, atol=args.atol, up_to_global_phase=not args.exact_phase,
                            qubits=args.qubits)
    return _call("assert_state", run)


def _cmd_trace(args) -> CheckResult:
    def run():
        from qassert.core.trace import trace
        from qassert.io import load_circuit

        return trace(load_circuit(_read_arg(args.circuit)), max_qubits=args.max_qubits, top_k=args.top_k)
    return _call("trace", run)


def _cmd_equiv(args) -> CheckResult:
    def run():
        from qassert.core.equiv import equiv
        from qassert.io import load_circuit

        if args.a == "-" and args.b == "-":
            raise_input("only one of A and B can be '-' (stdin)")
        a = load_circuit(_read_arg(args.a))
        b = load_circuit(_read_arg(args.b))
        return equiv(a, b, up_to_global_phase=not args.exact_phase, method=args.method, timeout=args.timeout)
    return _call("equiv", run)


def _cmd_cost(args) -> CheckResult:
    def run():
        from qassert.core.cost import cost
        from qassert.io import load_circuit

        budget: dict[str, int] = {}
        if args.max_2q is not None:
            budget["two_qubit_gates"] = args.max_2q
        if args.max_depth is not None:
            budget["depth"] = args.max_depth
        if args.max_size is not None:
            budget["size"] = args.max_size
        return cost(load_circuit(_read_arg(args.circuit)), backend=args.backend,
                    optimization_level=args.opt_level, seed=args.seed, budget=budget or None)
    return _call("cost", run)


def raise_input(message: str, hint: str | None = None):
    from qassert.io import QAssertInputError

    raise QAssertInputError(message, hint)


def _cmd_backends(args) -> CheckResult:
    def run():
        from qassert.core.cost import DEFAULT_BACKEND, available_backends

        names = available_backends()
        return CheckResult("backends", "pass", f"{len(names)} backend names available", confidence="exact",
                           details={"backends": names, "default": DEFAULT_BACKEND})
    return _call("backends", run)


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
    d = result.to_dict()
    lines = [str(result)]
    if d["metrics"]:
        lines.append("  metrics: " + ", ".join(f"{k}={_fmt(v)}" for k, v in d["metrics"].items()))
    for f in d["findings"]:
        data = f.get("data") or {}
        for key in ("diffs", "top_diffs", "counterexample"):
            if key in data:
                lines.append(f"    {f['code']} {key}: {json.dumps(data[key])[:400]}")
    det = d["details"]
    if result.tool == "trace" and isinstance(det.get("steps"), list):
        for step in det["steps"]:
            top = ", ".join(
                f"|{s.get('basis')}> {_fmt(s.get('amplitude'))}" for s in step.get("top_states", [])
            )
            ent = step.get("entangled_pairs") or []
            lines.append(f"  [{step.get('index')}] {step.get('gate')} {step.get('qubits')}  {top}"
                         + (f"  entangled={ent}" if ent else ""))
        if det.get("notes"):
            lines.append(f"  note: {det['notes']}")
    elif result.tool == "cost" and "before" in det:
        lines.append(f"  backend: {det['backend']['name']} ({det['backend']['topology']}, "
                     f"basis {det['backend']['basis_gates']})")
        lines.append(f"  ops before: {det['before']['count_ops']}")
        lines.append(f"  ops after:  {det['after']['count_ops']}")
    elif result.tool == "backends":
        lines.extend(f"  {n}" for n in det["backends"])
    elif result.tool == "codes":
        lines.extend(f"  {k}  {v}" for k, v in det["codes"].items())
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
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("state", parents=[common], help="check a circuit's output state against a target")
    s.add_argument("circuit")
    s.add_argument("--target", "-t", required=True,
                   help="named state (bell, ghz, w, plus, zero), JSON amplitudes like '[0.7071,0,0,0.7071]' "
                        "(complex as [re,im] or \"a+bj\"), JSON probabilities like '{\"00\":0.5,\"11\":0.5}', "
                        "a .json file, or a circuit source. Qiskit order: qubit 0 is the rightmost bit.")
    s.add_argument("--atol", type=float, default=1e-6)
    s.add_argument("--qubits", type=_int_list, default=None, help="check only these qubits, e.g. 0,1")
    s.add_argument("--exact-phase", action="store_true", help="do not ignore global phase")
    s.set_defaults(func=_cmd_state)

    t = sub.add_parser("trace", parents=[common], help="step-by-step state after each gate")
    t.add_argument("circuit")
    t.add_argument("--top-k", type=_nonneg_int, default=4)
    t.add_argument("--max-qubits", type=_nonneg_int, default=16)
    t.set_defaults(func=_cmd_trace)

    e = sub.add_parser("equiv", parents=[common], help="check two circuits implement the same unitary")
    e.add_argument("a")
    e.add_argument("b")
    e.add_argument("--method", choices=["auto", "operator", "qcec"], default="auto")
    e.add_argument("--timeout", type=float, default=30.0)
    e.add_argument("--exact-phase", action="store_true", help="global phase difference counts as failure")
    e.set_defaults(func=_cmd_equiv)

    c = sub.add_parser("cost", parents=[common], help="gate counts and depth before/after transpiling")
    c.add_argument("circuit")
    c.add_argument("--backend", default=None,
                   help="backend name (see `qassert backends`); default generic-heavyhex")
    c.add_argument("--opt-level", type=int, choices=[0, 1, 2, 3], default=2)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--max-2q", type=_nonneg_int, default=None, help="fail if transpiled 2q gate count exceeds N")
    c.add_argument("--max-depth", type=_nonneg_int, default=None, help="fail if transpiled depth exceeds N")
    c.add_argument("--max-size", type=_nonneg_int, default=None, help="fail if transpiled gate count exceeds N")
    c.set_defaults(func=_cmd_cost)

    b = sub.add_parser("backends", parents=[common], help="list backend names accepted by `cost`")
    b.set_defaults(func=_cmd_backends)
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
    if args is not None:
        result = args.func(args)
        fmt = args.format or ("text" if sys.stdout.isatty() else "json")
    if fmt == "json":
        sys.stdout.write(result.to_json() + "\n")
    else:
        sys.stdout.write(render_text(result) + "\n")
    sys.stdout.flush()
    return EXIT_CODES.get(result.verdict, 3)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
