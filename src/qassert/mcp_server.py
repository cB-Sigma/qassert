"""MCP server exposing qassert checks to AI agents over stdio (`qassert-mcp`).

Every tool takes OpenQASM *text* (never file paths, never Python), returns the
CheckResult dict, and never raises: bad input comes back as verdict "error".
"""

from __future__ import annotations

import json
import os
from typing import Annotated, Any, Callable, Union

from pydantic import Field

from qassert._version import __version__
from qassert.result import CODES, CheckResult, input_error

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # pragma: no cover - mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore[no-redef]


BIT_ORDER = (
    "Bit ordering is Qiskit's little-endian convention: qubit 0 is the RIGHTMOST character of a "
    "bitstring and the least significant bit of a statevector index (index = sum(bit_i * 2**i)). "
    "So for 2 qubits the amplitude order is |00>, |01>, |10>, |11> where '01' means qubit 0 = 1."
)

CONFIDENCE = (
    "`confidence` says what backs a pass or fail: 'proven' = exact arithmetic; 'formal' = a decision "
    "procedure (MQT QCEC); 'exact' = exact simulation in floating point; 'bounded' = approximate simulation "
    "(e.g. matrix-product states) with a rigorous error bound that was taken into account (a pass needs "
    "distance + bound <= atol, a fail distance - bound > atol; details.engine.error_bound); 'heuristic' = "
    "no guarantee (never a pass or fail); 'none' = nothing was decided. details.engine names the engine "
    "that ran."
)

VERDICTS = (
    "Verdicts: 'pass' = the property holds (see `confidence` for how it was established); "
    "'fail' = it does not hold, read `findings` for the diagnosis and the "
    "`hint` fields for the likely fix; 'inconclusive' = the checker could not decide (too large, QA902; "
    "timed out, QA903; a loop that does not terminate, QA905): do not treat as pass, shrink the circuit, raise `timeout` or try another "
    "method; 'error' = your input was invalid (finding QA904/QA901): fix the input, not the circuit. "
    + CONFIDENCE
)

INSTRUCTIONS = f"""qassert: deterministic checks for quantum circuits. No AI calls: results come from exact
simulation, formal verification or approximate simulation with a rigorous error bound, and the same
input gives the same output.

Use it to verify quantum code you write before claiming it works:
- assert_state: does this circuit prepare the state I intended?
- check_equivalence: does my rewritten/optimised/transpiled circuit still do the same thing?
- trace_circuit: show the state after every gate, to find where a circuit goes wrong.
- circuit_cost: gate counts and depth after transpiling to a hardware-like target.
- assert_function: does this oracle / adder / comparator compute the classical function I intended, for
  every input, with clean ancillas and without input-dependent phases?
- qassert_info: finding codes, conventions and the available engines.
- qassert_lint: static check of Qiskit Python source (or a notebook) for APIs that were removed or changed
  (execute, qiskit.Aer, qc.cnot, c_if, V1 primitives ...), with the version, the fix and a source for each.
Check tools take an optional `engine`: 'auto' (default), 'cross-check' (two independent engines must
agree) or an engine name listed by qassert_info.

Circuits are passed as OpenQASM 2 or 3 program text. From Qiskit: `qiskit.qasm3.dumps(qc)` or
`qiskit.qasm2.dumps(qc)`. Only "qelib1.inc" (OpenQASM 2) and "stdgates.inc" (OpenQASM 3) may be included.
Every check tool takes an optional `timeout` in seconds (default 60, or QASSERT_MCP_TIMEOUT on the
server); a check that runs longer is stopped and returns 'inconclusive' with finding QA903.
{BIT_ORDER}
{VERDICTS}
"""

QasmText = Annotated[str, Field(description=(
    "Full OpenQASM 2 or 3 program text, e.g. 'OPENQASM 2.0; include \"qelib1.inc\"; qreg q[2]; h q[0]; "
    "cx q[0],q[1];' or 'OPENQASM 3.0; include \"stdgates.inc\"; qubit[2] q; h q[0]; cx q[0], q[1];'. "
    "Gate definitions, measurements, resets and classical control (if/else, while, for) are allowed. "
    "Only qelib1.inc / stdgates.inc can be "
    "included. File paths are not accepted."
))]


def _default_timeout() -> float:
    """Default per-call limit: 60 s, or the QASSERT_MCP_TIMEOUT environment variable."""
    raw = os.environ.get("QASSERT_MCP_TIMEOUT", "").strip()
    try:
        value = float(raw) if raw else DEFAULT_TIMEOUT
    except ValueError:
        return DEFAULT_TIMEOUT
    return value if value > 0 and value != float("inf") else DEFAULT_TIMEOUT


DEFAULT_TIMEOUT = 60.0

Timeout = Annotated[float | None, Field(description=(
    "Wall-clock limit in seconds for this call (default 60, or the server's QASSERT_MCP_TIMEOUT). If the "
    "check takes longer it is stopped and the verdict is 'inconclusive' with finding QA903: not a pass. "
    "Raise it for large circuits (exact checks cost ~2x per extra qubit, about a minute at 22 qubits)."))]

EngineSpec = Annotated[str | None, Field(description=(
    "Engine that does the simulation or verification. Omit (or 'auto') to let qassert choose the strongest "
    "guarantee that supports the input; 'cross-check' runs two independent engines and fails with QA907 if "
    "they disagree; or an engine name from qassert_info's `engines` (e.g. 'statevector', 'stabilizer', 'qcec', "
    "'branch', and when installed on the server 'aer', 'mps', 'exact'; 'exact' simulates Clifford+T circuits with "
    "angles that are multiples of pi/2^k in exact arithmetic and gives confidence 'proven', see details.exact). "
    "The proof engines decide a check with a proof or not at all (confidence 'proven', details.proof; 'auto' "
    "uses them where no other engine decides, and before QCEC when the proof is cheap): 'tableau' (Clifford "
    "circuits up to 16384 qubits: states and equivalence up to a global phase), 'phasepoly' (circuits of x, cx, "
    "swap and diagonal gates with any angles up to 16384 qubits: equivalence), 'interval' (any gates and angles: "
    "states up to 16 qubits, equivalence up to 8), 'symbolic' (exact identities in the angles: equivalence up to "
    "7 qubits, pass only; with unbound parameters the proof for all parameter values), 'zx' (a rewrite proof in "
    "the ZX calculus: equivalence up to a global phase, pass only, any gates and angles, up to 16384 qubits, "
    "e.g. a Clifford+T circuit against its optimised version; 'auto' asks it only where the check would "
    "otherwise be inconclusive; no derivation found is 'inconclusive', never 'fail'). A proof engine that does "
    "not decide gives 'inconclusive' with QA908. "
    "An engine that cannot handle the input gives "
    "verdict 'error' with QA906, an unknown name QA904."))]

CertificateFlag = Annotated[bool | None, Field(description=(
    "true: also return a proof certificate of the verdict, inline as the member `certificate` of the result "
    "(JSON, qucert format): the circuits as exact gate lists, the claim with atol as an exact rational, and "
    "the evidence an independent checker (the `qucert` package: integer arithmetic, JSON and SHA-256 only) needs "
    "to re-verify the verdict without qassert. With `certificate` true and no `engine` the engine 'exact' is "
    "used first (for a verdict of confidence 'proven'); when it cannot take the "
    "circuits, or another engine was asked for, a version 1.1 certificate is built for the verdict where one "
    "exists (any angles up to 8 qubits, Clifford and CNOT+phase circuits of any width), which proves the "
    "verdict by itself. `details.certificate` says {emitted: true, sha256, scope} (plus version, evidence and "
    "source_text for 1.1) or {emitted: false, reason}; scope 'float' means the verdict is proven for "
    "the circuit with its float angles too, 'interpreted' only for the angles read as pi*m/2^k. A 1.0 "
    "certificate binds circuits given as text by the SHA-256 of that text (circuits.<name>.source); a 1.1 "
    "certificate carries the program text itself, from which a checker derives the gate list. A certificate "
    "of the engine 'exact' carries the program text by default (it then has version 1.1; see "
    "`certificate_source`); details.certificate.source_text lists the circuits with a text and "
    "source_not_linked says why the others have none. Omit for no certificate."))]
CertificateSourceFlag = Annotated[bool | None, Field(description=(
    "With `certificate` true: whether a certificate of the engine 'exact' carries the program text of the "
    "circuits (OpenQASM 2, profile qasm2-flat), so that a checker derives the gate lists from the programs. "
    "Omit or true (default): yes, when there is such a program; otherwise the version 1.0 certificate is "
    "returned as before and details.certificate.source_not_linked (and the certificate's context.sources) "
    "says why. false: no text, the certificate stays version 1.0 for 1.0 checkers. Certificates with a 1.1 "
    "evidence type always carry the text when there is one."))]
Bindings = Annotated[Union[dict[str, Any], list[dict[str, Any]], None], Field(description=(
    "Values for the parameters of a parameterised circuit (OpenQASM 3 `input float theta;`). One object "
    "{name: value} runs the check at those values; a list of objects runs one check per object and returns "
    "an aggregate verdict (error if any errors, else fail if any fails, else pass only if all pass, else "
    "inconclusive; details.results has each one). A value is a number or a string like 'pi/4', '-3*pi/8'. "
    "Every parameter must be given; unknown names are an error (QA904)."))]

TargetSpec = Annotated[Union[str, list[Any], dict[str, float]], Field(description=(
    "Target state. One of: (1) a named state: 'bell' (|00>+|11>)/sqrt2, 'ghz', 'w', 'plus' (|+>^n), "
    "'zero', 'one', 'minus', 'phi+', 'phi-', 'psi+', 'psi-', sized to the circuit (or to `qubits`); "
    "(2) a list of 2**n amplitudes in Qiskit order, each a number, an [re, im] pair, or a string like "
    "'0.7071+0j' (values rounded to 4+ decimals like 0.7071 are accepted; the result then carries an info "
    "finding saying the target was renormalised); (3) a dict bitstring->probability like "
    "{'00': 0.5, '11': 0.5} (compares probabilities only, phases ignored); (4) OpenQASM text of a "
    "circuit whose output state is the target. " + BIT_ORDER
))]


def _guard(tool: str, fn: Callable[[], CheckResult]) -> dict[str, Any]:
    try:
        from qassert.io import QAssertInputError
    except Exception as exc:  # pragma: no cover
        return CheckResult(tool, "error", f"qassert unavailable: {exc}", confidence="none").to_dict()
    try:
        result = fn()
    except QAssertInputError as exc:
        result = input_error(tool, exc.message, hint=exc.hint)
    except ImportError as exc:
        result = CheckResult(tool, "error", f"qassert component unavailable: {exc}", confidence="none")
    except Exception as exc:
        result = CheckResult(tool, "error", f"internal error: {type(exc).__name__}: {exc}",
                             confidence="none", details={"exception": type(exc).__name__})
    return result.to_dict()


def _limit(timeout: Any) -> Any:
    return _default_timeout() if timeout is None else timeout


def _run(name: str, timeout: Any, *args: Any, **kwargs: Any) -> CheckResult:
    from qassert._deadline import run_check

    return run_check(name, *args, timeout=_limit(timeout), timeout_source="the tool's `timeout` argument",
                     **kwargs)


def _optional(name: str, kwarg: str, value: Any, kwargs: dict[str, Any]) -> None:
    """Pass ``kwarg`` to the core only when set, so servers with older cores keep working."""
    from qassert._deadline import supports_kwarg
    from qassert.io import QAssertInputError

    if value is None:
        return
    if not supports_kwarg(name, kwarg):
        raise QAssertInputError(f"argument {kwarg!r} is not supported by this qassert server's {name} check",
                                hint=f"Omit {kwarg!r}, or upgrade qassert on the server.")
    kwargs[kwarg] = value


def _circ(text: Any, what: str = "circuit", sources: dict[str, Any] | None = None, key: str | None = None):
    from qassert.io import QAssertInputError, load_circuit_source
    if not isinstance(text, str):
        raise QAssertInputError(f"{what} must be OpenQASM text (a string)")
    circuit, info = load_circuit_source(text, allow_files=False, allow_python=False)
    if sources is not None and key is not None and info is not None:
        sources[key] = info
    return circuit


def _certificate(name: str, flag: Any, engine: Any, sources: dict[str, Any], kwargs: dict[str, Any],
                 link_source: Any = None) -> None:
    """``certificate: true``: ask the core for an inline certificate; the engine defaults to ``exact``."""
    from qassert.io import QAssertInputError

    if link_source is not None and not isinstance(link_source, bool):
        raise QAssertInputError(f"certificate_source must be true or false, got {link_source!r}")
    if flag is None or flag is False:
        return
    if flag is not True:
        raise QAssertInputError(f"certificate must be true or false, got {flag!r}")
    from qassert._deadline import supports_kwarg
    from qassert.certificate import Request

    if not supports_kwarg(name, "certificate"):
        raise QAssertInputError(f"certificates are not supported by this qassert server's {name} check",
                                hint="Omit 'certificate', or upgrade qassert on the server.")
    kwargs["certificate"] = Request(sources=sources, link_source=link_source is not False,
                                    engine_fallback=engine is None)
    if engine is None:
        kwargs["engine"] = "exact"


# ----------------------------------------------------------------- tools

def assert_state(
    circuit: QasmText,
    target: TargetSpec,
    atol: Annotated[float, Field(description="Absolute tolerance on fidelity/probabilities.")] = 1e-6,
    qubits: Annotated[list[int] | None, Field(description=(
        "Optional subset of qubit indices to check; the reduced state of these qubits is compared "
        "(target then has 2**len(qubits) entries). Order of the list defines target qubit order."))] = None,
    up_to_global_phase: Annotated[bool, Field(description=(
        "If true (default) a global phase difference still passes."))] = True,
    apply_layout: Annotated[bool | None, Field(description=(
        "For a transpiled circuit that carries a layout: true undoes the layout so the target is "
        "compared on the original (virtual) qubits; false compares the physical qubits as they are. "
        "OpenQASM text carries no transpiler layout, so for circuits given to this server it has no "
        "effect: their qubits are always the ones written in the text. Omit for the default (true)."))] = None,
    per_outcome: Annotated[bool | None, Field(description=(
        "Dynamic circuits (mid-circuit measurement, reset, if/while) only. true (default): a state target "
        "must hold for every measurement outcome separately (failing outcomes are listed in QA109). false: "
        "only the state averaged over the outcomes must match."))] = None,
    clbits: Annotated[list[int] | None, Field(description=(
        "Compare a bitstring->probability target with the joint distribution of these classical bits at "
        "the end of the circuit (final measurements included, like counts). clbits[0] is the rightmost "
        "character of a key. For a dynamic circuit a dict target without `qubits` already means all "
        "classical bits."))] = None,
    engine: EngineSpec = None,
    timeout: Timeout = None,
    certificate: CertificateFlag = None,
    certificate_source: CertificateSourceFlag = None,
    bindings: Bindings = None,
) -> dict[str, Any]:
    def run():
        from qassert.io import load_target_for
        sources: dict[str, Any] = {}
        circ = _circ(circuit, sources=sources, key="circuit")
        tgt = load_target_for(target, circ, qubits=qubits, clbits=clbits, allow_files=False,
                              allow_python=False, sources=sources)
        kw: dict[str, Any] = {}
        _certificate("assert_state", certificate, engine, sources, kw, certificate_source)
        _optional("assert_state", "apply_layout", apply_layout, kw)
        _optional("assert_state", "per_outcome", per_outcome, kw)
        _optional("assert_state", "clbits", clbits, kw)
        _optional("assert_state", "engine", engine, kw)
        _optional("assert_state", "bindings", bindings, kw)
        return _run("assert_state", timeout, circ, tgt, atol=atol, up_to_global_phase=up_to_global_phase,
                    qubits=qubits, **kw)
    return _guard("assert_state", run)


def trace_circuit(
    circuit: QasmText,
    top_k: Annotated[int, Field(description="How many largest-amplitude basis states to list per step.")] = 4,
    max_qubits: Annotated[int, Field(description="Refuse (inconclusive) above this many qubits.")] = 16,
    apply_layout: Annotated[bool | None, Field(description=(
        "For a transpiled circuit that carries a layout: true (default) reports the original circuit's "
        "qubit numbers; false reports the physical qubits. OpenQASM text carries no transpiler layout, so "
        "for circuits given to this server it has no effect."))] = None,
    max_branches: Annotated[int | None, Field(description=(
        "Dynamic circuits: how many measurement branches to list per step (default 8, most probable "
        "first)."))] = None,
    engine: EngineSpec = None,
    timeout: Timeout = None,
    bindings: Bindings = None,
) -> dict[str, Any]:
    def run():
        kw: dict[str, Any] = {}
        _optional("trace", "bindings", bindings, kw)
        _optional("trace", "apply_layout", apply_layout, kw)
        _optional("trace", "max_branches", max_branches, kw)
        _optional("trace", "engine", engine, kw)
        return _run("trace", timeout, _circ(circuit), max_qubits=max_qubits, top_k=top_k, **kw)
    return _guard("trace", run)


def check_equivalence(
    circuit_a: QasmText,
    circuit_b: QasmText,
    up_to_global_phase: Annotated[bool, Field(description=(
        "If true (default) circuits differing only by a global phase count as equivalent."))] = True,
    method: Annotated[str, Field(description=(
        "'auto' (exact operator comparison for small circuits, formal QCEC check for larger), "
        "'operator' (exact unitary, small circuits only), or 'qcec' (MQT QCEC formal check)."))] = "auto",
    compare: Annotated[str | None, Field(description=(
        "'unitary' (the full unitaries must match), 'measured' (circuits ending in measurements only "
        "need the same measured behaviour), or 'auto'. Omit for the default ('auto')."))] = None,
    input_qubits: Annotated[list[int] | None, Field(description=(
        "Instrument comparison (used for dynamic circuits): the qubits whose input state is arbitrary; all "
        "other qubits start in |0>. Default: all qubits. [] compares the circuits from |0...0> only."))] = None,
    output_qubits: Annotated[list[int] | None, Field(description=(
        "Instrument comparison: the qubits whose output state is compared; the others are traced out. "
        "Default: all. [] compares classical outcomes only."))] = None,
    output_clbits: Annotated[list[int] | None, Field(description=(
        "Instrument comparison: the classical bits whose final value is compared; the others are ignored. "
        "Default: all. [] compares the quantum channel only (e.g. teleportation vs. a swap)."))] = None,
    engine: EngineSpec = None,
    timeout: Annotated[float | None, Field(description=(
        "Wall-clock limit in seconds (default 60, or the server's QASSERT_MCP_TIMEOUT); QCEC gets "
        "slightly less. Past it the verdict is 'inconclusive' (QA903): not a pass."))] = None,
    certificate: CertificateFlag = None,
    certificate_source: CertificateSourceFlag = None,
    bindings: Bindings = None,
) -> dict[str, Any]:
    def run():
        if method not in ("auto", "operator", "qcec"):
            return input_error("equiv", f"unknown method {method!r}", hint="Use 'auto', 'operator' or 'qcec'.")
        if compare is not None and compare not in ("auto", "unitary", "measured"):
            return input_error("equiv", f"unknown compare mode {compare!r}",
                               hint="Use 'auto', 'unitary' or 'measured'.")
        kw: dict[str, Any] = {}
        _optional("equiv", "compare", compare, kw)
        _optional("equiv", "input_qubits", input_qubits, kw)
        _optional("equiv", "output_qubits", output_qubits, kw)
        _optional("equiv", "output_clbits", output_clbits, kw)
        _optional("equiv", "engine", engine, kw)
        _optional("equiv", "bindings", bindings, kw)
        sources: dict[str, Any] = {}
        a = _circ(circuit_a, "circuit_a", sources, "a")
        b = _circ(circuit_b, "circuit_b", sources, "b")
        _certificate("equiv", certificate, engine, sources, kw, certificate_source)
        return _run("equiv", timeout, a, b, up_to_global_phase=up_to_global_phase, method=method, **kw)
    return _guard("equiv", run)


def circuit_cost(
    circuit: QasmText,
    backend: Annotated[str | None, Field(description=(
        "Target name. Built-in: 'generic-heavyhex' (default, 57-qubit heavy-hex), 'generic-line', "
        "'generic-line-N', 'generic-ring-N', 'generic-grid-RxC', 'all-to-all', 'all-to-all-N'; all use "
        "basis cx/rz/sx/x. IBM fake backends like 'FakeSherbrooke' if qiskit-ibm-runtime is installed. "
        "An unknown name returns an error listing the valid ones."))] = None,
    optimization_level: Annotated[int, Field(description="Qiskit transpiler level 0-3.")] = 2,
    seed: Annotated[int, Field(description="Transpiler seed; same seed gives the same result.")] = 0,
    max_two_qubit_gates: Annotated[int | None, Field(description=(
        "Budget: verdict 'fail' (QA401) if the transpiled circuit has more two-qubit gates."))] = None,
    max_depth: Annotated[int | None, Field(description=(
        "Budget: verdict 'fail' (QA401) if the transpiled depth is larger."))] = None,
    timeout: Timeout = None,
    max_t_count: Annotated[int | None, Field(description=(
        "Budget on the T-count of the circuit AS GIVEN (not transpiled; gates expanded through their "
        "definitions, ccx = 7 T; rotations by odd multiples of pi/4 count 1): 'fail' (QA401) if it has more T "
        "gates; 'pass' only if it is a Clifford+T circuit within the budget; 'inconclusive' (QA402) if it is "
        "within the budget but also has rotations by other angles, unbound parameters or gates without a "
        "definition."))] = None,
    max_t_depth: Annotated[int | None, Field(description=(
        "Budget on the T-depth of the circuit as given (largest number of T gates on a path of the circuit; "
        "Clifford gates add no layer). Same rules as max_t_count."))] = None,
    synthesis_epsilon: Annotated[float | None, Field(description=(
        "Also report an ESTIMATE (details.t.before.synthesis_estimate, never a count, never used for the "
        "verdict) of the T-count when every rotation outside Clifford+T is approximated to this accuracy "
        "(3*log2(1/epsilon) T gates per rotation)."))] = None,
    bindings: Bindings = None,
) -> dict[str, Any]:
    def run():
        budget: dict[str, int] = {}
        if max_t_count is not None:
            budget["t_count"] = max_t_count
        if max_t_depth is not None:
            budget["t_depth"] = max_t_depth
        kw: dict[str, Any] = {}
        _optional("cost", "synthesis_epsilon", synthesis_epsilon, kw)
        _optional("cost", "bindings", bindings, kw)
        if max_two_qubit_gates is not None:
            budget["two_qubit_gates"] = max_two_qubit_gates
        if max_depth is not None:
            budget["depth"] = max_depth
        return _run("cost", timeout, _circ(circuit), backend=backend, optimization_level=optimization_level,
                    seed=seed, budget=budget or None, **kw)
    return _guard("cost", run)


def qassert_lint(
    source: Annotated[str, Field(description=(
        "The Python source text to lint (the code itself, not a path), or the JSON text of a Jupyter notebook "
        "(.ipynb): then every code cell is linted and findings carry `cell` (1-based position among all cells) "
        "and the line within the cell. The text is parsed, never executed or imported, and no file is read."))],
    filename: Annotated[str | None, Field(description=(
        "Name to show in the findings' `location.path` (it is not opened). A name ending in '.ipynb' makes "
        "`source` a notebook; otherwise that is detected from the text."))] = None,
    qiskit_version: Annotated[str | None, Field(description=(
        "Qiskit version the code must run on, e.g. '2.1' or '1.4'. Default: the qiskit installed on the server "
        "(see details.target). A rule is an error from the version that removed the API and a warning from the "
        "version that deprecated it; below that it does not fire."))] = None,
    package_versions: Annotated[dict[str, str] | None, Field(description=(
        "Target versions of other packages with version-dependent rules, e.g. {'qiskit-ibm-runtime': '0.30'}. "
        "Default: installed on the server, else latest."))] = None,
    select: Annotated[list[str] | None, Field(description="Only these rules (ids like 'QL015' or names).")] = None,
    ignore: Annotated[list[str] | None, Field(description="Skip these rules (ids or names).")] = None,
    fail_on: Annotated[str, Field(description=(
        "Lowest severity that makes the verdict 'fail': 'warning' (default), 'error', 'info' or 'never'."))] = "warning",
    fix: Annotated[bool, Field(description=(
        "true: also apply the rewrites that are provably equivalent (method renames such as cnot -> cx, "
        "bind_parameters -> assign_parameters, imports that moved unchanged such as qiskit.providers.aer -> "
        "qiskit_aer). The fixed text is returned in details.fixed_source (null if nothing changed) and the "
        "findings are those that remain. Nothing is written anywhere."))] = False,
    sarif: Annotated[bool, Field(description="true: also return the findings as a SARIF 2.1.0 log in details.sarif.")] = False,
) -> dict[str, Any]:
    def run():
        from qassert import lint

        result = lint.lint_source(source, filename=filename, qiskit_version=qiskit_version,
                                  package_versions=package_versions, select=select, ignore=ignore,
                                  fail_on=fail_on, fix=bool(fix))
        if sarif:
            result.details["sarif"] = lint.to_sarif(result)
        return result
    return _guard("lint", run)


def assert_function(
    circuit: QasmText,
    inputs: Annotated[Union[list[int], list[list[int]], dict[str, list[int]]], Field(description=(
        "Qubits that hold the input x. One register: [0, 1, 2] (the FIRST listed qubit is the least significant "
        "bit of x). Several registers: [[0, 1], [2, 3]] (named x0, x1) or {\"a\": [0, 1], \"b\": [2, 3]}; the "
        "function then takes one integer per register."))],
    kind: Annotated[str, Field(description=(
        "'xor' (default): bit-flip oracle |x>|y> -> |x>|y XOR f(x)>, checked for EVERY y, not only y = 0; "
        "'compute': |x>|0> -> |x>|f(x)> (output register starts in |0>); 'permutation': in place, "
        "|x> -> |f(x)> on the input qubits (f must be injective; an adder is {a, b} -> (a, (a + b) % 2**n)); "
        "'phase': |x> -> (-1)^f(x) |x> (f(x) = 1 marks x, e.g. a Grover oracle)."))] = "xor",
    outputs: Annotated[Union[list[int], list[list[int]], dict[str, list[int]], None], Field(description=(
        "Qubits that receive f(x) (kinds 'xor' and 'compute'), same forms as `inputs`. Omit for 'permutation' "
        "and 'phase'."))] = None,
    truth_table: Annotated[Union[dict[str, Any], list[Any], None], Field(description=(
        "The function as a table: an object {x: f(x)} or an array whose entry x is f(x). Keys and string values "
        "are binary numerals of exactly the register's width, most significant bit first ('011' = 3), or decimal "
        "numbers ('3'); with several registers give one value per register separated by commas ('3,5' / [3, 5]). "
        "null = don't-care input. For kind 'phase' the values are 0 / 1. Give exactly one of `truth_table` and "
        "`expression`."))] = None,
    expression: Annotated[str | None, Field(description=(
        "The function as an integer expression over the input register names (default name x; x0, x1, ... for "
        "unnamed registers): + - * // % **, << >> & | ^ ~, comparisons, and / or / not, 'a if c else b', x[i] "
        "(bit i of x), popcount(x), parity(x), min, max, abs; a tuple for several output registers; None for a "
        "don't-care input. Examples: 'x == 5', '(a + b) % 16', 'x[0] ^ x[1]', '(a, (a + b) % 8)'. A value that "
        "does not fit the output register is an error (reduce it with %), never truncated."))] = None,
    ancillas: Annotated[list[int] | None, Field(description=(
        "Qubits that start in |0> and must be returned to |0> (QA503 if not). Default: every qubit without "
        "another role."))] = None,
    borrowed: Annotated[list[int] | None, Field(description=(
        "'Dirty' ancillas: qubits that may start in any state and must be returned unchanged; the oracle is "
        "checked for every value of them."))] = None,
    garbage: Annotated[list[int] | None, Field(description=(
        "Qubits that start in |0> and may end in anything. They stay entangled with the input, so phases are "
        "not compared; such an oracle cannot be used where interference between inputs matters."))] = None,
    bit_order: Annotated[Union[str, dict[str, str], None], Field(description=(
        "'little' (default: the first listed qubit of a register is its least significant bit, as in Qiskit) or "
        "'big', for all registers or per register name, e.g. {\"a\": \"big\"}."))] = None,
    atol: Annotated[float, Field(description=(
        "Tolerance on the operator-norm distance between the circuit and the oracle on the input subspace "
        "(largest error over all superpositions of inputs); at most 0.5."))] = 1e-8,
    up_to_global_phase: Annotated[bool, Field(description=(
        "If true (default) one global phase is ignored (for 'phase' this includes -1, i.e. the oracle of 1 - f; "
        "QA508 info says so). Phases that depend on the input always fail (QA504)."))] = True,
    method: Annotated[str, Field(description=(
        "'auto' (default): circuits of X / CX / CCX / MCX / SWAP and diagonal gates are simulated on "
        "bitstrings at any width, others by an engine; 'bitstring' or 'simulate' force one."))] = "auto",
    max_basis_states: Annotated[int | None, Field(description=(
        "Every basis input is checked up to this many (default 2**24). Above it a fixed sample is simulated: a "
        "counterexample is a definite 'fail', none found is 'inconclusive' (QA509), never 'pass'."))] = None,
    engine: EngineSpec = None,
    timeout: Timeout = None,
    certificate: CertificateFlag = None,
    certificate_source: CertificateSourceFlag = None,
) -> dict[str, Any]:
    def run():
        if (truth_table is None) == (expression is None):
            return input_error("assert_function", "give exactly one of truth_table and expression")
        kw: dict[str, Any] = {}
        for name, value in (("outputs", outputs), ("ancillas", ancillas), ("borrowed", borrowed),
                            ("garbage", garbage), ("bit_order", bit_order), ("max_basis_states", max_basis_states),
                            ("engine", engine)):
            if value is not None:
                kw[name] = value
        sources: dict[str, Any] = {}
        circ = _circ(circuit, "circuit", sources, "circuit")
        _certificate("assert_function", certificate, engine, sources, kw, certificate_source)
        function = expression if expression is not None else truth_table
        # every basis input is simulated: the time limit is enforced by a worker from 9 qubits on
        return _run("assert_function", timeout, circ, function, inputs=inputs, kind=kind, atol=atol,
                    up_to_global_phase=up_to_global_phase, method=method, inline_max_qubits=8, **kw)
    return _guard("assert_function", run)


def _engines() -> list[dict[str, Any]]:
    try:
        from qassert.engines import registry

        return registry.available(details=True)
    except Exception as exc:  # pragma: no cover - never break qassert_info
        return [{"name": None, "status": "error", "error": f"{type(exc).__name__}: {exc}"}]


def qassert_info() -> dict[str, Any]:
    backends: list[str] = []
    try:
        from qassert.core.cost import available_backends

        backends = available_backends()
    except Exception:
        pass
    return {
        "tool": "qassert_info",
        "qassert_version": __version__,
        "deterministic": True,
        "uses_ai": False,
        "bit_ordering": BIT_ORDER,
        "verdicts": {
            "pass": "Property holds. `confidence` says how: 'proven', 'formal' (QCEC proof), 'exact' (exact "
                    "simulation) or 'bounded' (approximate simulation whose error bound was accounted for).",
            "fail": "Property does not hold. Read findings (code, message, hint, data) and fix the circuit.",
            "inconclusive": "Checker could not decide (too large / timeout). Not a pass. Shrink or retry.",
            "error": "Input invalid or unsupported (QA904/QA901). Fix the input.",
        },
        "confidence": {
            "proven": "exact arithmetic, no floating point (engine 'exact'; details.exact lists the float angles "
                      "that were read as multiples of pi/2^k), or a proof by one of the proof engines 'tableau', "
                      "'phasepoly', 'interval', 'symbolic', 'zx' (details.proof names the evidence; the certificate "
                      "is that evidence)",
            "formal": "a decision procedure (MQT QCEC equivalent / not equivalent)",
            "exact": "an exact algorithm in floating point (dense or stabilizer simulation, Qiskit Aer)",
            "bounded": "an approximation with a rigorous error bound (matrix-product states): a pass needs "
                       "distance + error_bound <= atol, a fail distance - error_bound > atol, else inconclusive",
            "heuristic": "no guarantee: never a pass or fail",
            "none": "nothing was decided (inconclusive, error)",
        },
        "engines": _engines(),
        "engine_modes": {
            "auto": "default: the first strategy some engine supports, strongest guarantee first; a proof "
                    "engine where no other engine decides, and before QCEC when the proof is cheap",
            "cross-check": "two independent engines; disagreement is verdict 'error' with QA907",
        },
        "finding_codes": dict(CODES),
        "result_shape": ["tool", "qassert_version", "verdict", "confidence", "summary", "metrics",
                         "findings", "details"],
        "certificates": "assert_state and check_equivalence take `certificate: true` and then return a proof "
                        "certificate (qucert format, version 1.0 or 1.1) as the extra member `certificate`: "
                        "from the engine 'exact' when the verdict has confidence 'proven' (version 1.1 with the "
                        "program text by default, version 1.0 with `certificate_source: false` or when no "
                        "program text exists), from a proof engine the evidence it decided with (version 1.1), "
                        "else version 1.1 where a proof of the verdict exists; "
                        "details.certificate says whether one was emitted and why not, and which circuits "
                        "carry their program text (source_text, source_not_linked). An independent checker (package `qucert`) verifies it without qassert. "
                        "assert_function takes it too: a certificate exists for a proven bit-flip or phase oracle "
                        "without ancillas (equivalence to the reference circuit of the truth table).",
        "complex_numbers": "Serialised as [re, im]. Floats rounded to 10 decimal places.",
        "parameterised_circuits": "Circuits with unbound parameters (OpenQASM 3 `input float theta;`): every "
                                  "check tool takes `bindings` ({name: value} or a list of them). "
                                  "check_equivalence without bindings compares them for ALL parameter values: "
                                  "'pass' only with a proof (confidence 'proven', details.symbolic), 'fail' with a "
                                  "concrete binding (QA209), otherwise 'inconclusive' (QA210): agreement at "
                                  "sampled values is never a pass.",
        "t_count": "circuit_cost reports metrics.t_count / t_depth / rotation_count for the circuit as given "
                   "(details.t has the exact definition and the transpiled circuit's numbers); rotations by "
                   "angles that are not multiples of pi/4 are never counted as T gates.",
        "cost_backends": backends,
        "circuit_formats": ["OpenQASM 2 text (include \"qelib1.inc\")",
                            "OpenQASM 3 text (include \"stdgates.inc\")"],
        "default_timeout_seconds": _default_timeout(),
    }


_DESCRIPTIONS = {
    "assert_state": (
        "Check that an OpenQASM circuit prepares a target quantum state, by exact statevector "
        "simulation (above 24 qubits: stabilizer simulation for Clifford circuits, Qiskit Aer when installed, "
        "or a matrix-product-state engine whose rigorous error bound must leave the verdict unchanged, "
        "confidence 'bounded'). Final measurements and barriers are stripped first (QA103 info). Dynamic circuits "
        "(mid-circuit measurement, reset, if/else, switch, while/for loops) are simulated exactly over "
        "every measurement outcome: a state target must then hold for each outcome (QA109 lists the "
        "outcomes that fail and a one-gate fix when there is one), and a bitstring->probability target is "
        "compared with the distribution of the classical bits (QA110 on mismatch). On 'fail' the findings "
        "diagnose the "
        "bug: QA101 lists the basis states that differ most (expected vs actual); QA102 means the "
        "state is right but qubits are permuted (often endianness: remember qubit 0 is the rightmost "
        "bit); QA104 global phase only; QA105 probabilities right but relative phases wrong (check "
        "S/T/Z/RZ gates or signs); QA106 one single-qubit gate (named in the hint) away from the target. "
        + BIT_ORDER + " " + VERDICTS
    ),
    "trace_circuit": (
        "Step through an OpenQASM circuit gate by gate and return, after each instruction: the top "
        "basis states with amplitudes [re, im] and probabilities, each qubit's P(1), purity and Bloch "
        "vector, and which qubit pairs are entangled (details.steps). Use it to find the first gate "
        "where the state diverges from what you expect. Verdict is 'pass' (informational) unless input "
        "is invalid. Dynamic circuits are followed through every measurement outcome: each step then "
        "lists `branches` (probability, classical bits, state). It stops early (QA301) only at an "
        "unsupported construct; it is 'inconclusive' above max_qubits or the branch limits (QA902) and "
        "for a while loop that has not ended after the iteration bound (QA905). " + BIT_ORDER
    ),
    "check_equivalence": (
        "Check whether two OpenQASM circuits implement the same unitary, e.g. an original and an "
        "optimised or transpiled version. Exact for small circuits, formal (MQT QCEC) for larger ones. "
        "'pass' = equivalent (QA204 info if only up to global phase). 'fail' = not equivalent: QA201 "
        "gives a computational-basis input where outputs differ, QA202 means equivalent after a qubit "
        "permutation (wires swapped / layout not undone), QA203 means one single-qubit gate at the start "
        "or end is missing or extra. Dynamic circuits (mid-circuit measurement, reset, classical control) "
        "are compared as quantum instruments: same outcome probabilities and post-measurement states for "
        "every input (QA207 on mismatch; QA208 if only the classical outcomes differ); use input_qubits / "
        "output_qubits / output_clbits to compare e.g. teleportation with a swap. 'inconclusive' "
        "(QA902/QA903/QA905) = could not be decided: not a pass. Circuits with unbound parameters "
        "(`input float theta;`) are compared for all parameter values unless `bindings` is given: 'pass' is "
        "then a proof (confidence 'proven'), 'fail' names a binding where they differ (QA209), and "
        "'inconclusive' (QA210) means neither. " + VERDICTS
    ),
    "assert_function": (
        "Check that an OpenQASM circuit implements a classical function as an oracle: a bit-flip (XOR) oracle "
        "|x>|y> -> |x>|y XOR f(x)> (checked for every y), |x>|0> -> |x>|f(x)>, an in-place map |x> -> |f(x)> "
        "(adders, increments, permutations) or a phase oracle |x> -> (-1)^f(x)|x> (Grover). Use it for every "
        "oracle, adder, comparator or arithmetic circuit you write. The function is a truth table or an "
        "expression; qubits are given by role (inputs, outputs, ancillas that must return to |0>, borrowed, "
        "garbage). EVERY basis input is simulated: circuits of X / CX / CCX / MCX / SWAP and phase gates on "
        "bitstrings (exact, any width, e.g. 40 qubits), others by an engine (statevector, or 'exact' for "
        "confidence 'proven'). The pass criterion is an operator-norm distance on the whole input subspace, so "
        "the oracle must also be right on superpositions: phases that depend on the input fail. Findings on "
        "'fail', each with concrete counterexamples (input, expected, observed): QA501 wrong output (or a "
        "phase oracle marking the wrong inputs); QA502 input qubits changed; QA503 ancilla / work qubits not "
        "returned to |0> (uncompute them); QA504 input-dependent phase (e.g. a relative-phase Toffoli, a "
        "leftover CZ / S / T); QA505 right for y = 0 but not a XOR for other y; QA506 right with the opposite "
        "bit order or exchanged registers (endianness: the first listed qubit is the least significant bit); "
        "QA507 right up to a constant (inverted output bit, off-by-one); QA508 only a global phase differs "
        "(info on a pass). With more than max_basis_states inputs only a sample is simulated: 'fail' if a "
        "counterexample is found, else 'inconclusive' (QA509). " + BIT_ORDER + " " + VERDICTS
    ),
    "circuit_cost": (
        "Transpile an OpenQASM circuit to a hardware-like target and report qubits, depth, size, "
        "two-qubit gate count and per-gate counts before and after (metrics *_before / *_after, details "
        "before/after/layout). Deterministic for a given seed. Verdict 'pass' unless a budget "
        "(max_two_qubit_gates / max_depth) is exceeded ('fail', QA401) or input is invalid ('error'). Also "
        "reports T-count, T-depth and the number of rotations outside Clifford+T of the circuit as given "
        "(metrics.t_count, t_depth, rotation_count; details.t); max_t_count / max_t_depth are budgets on those "
        "('inconclusive', QA402, when the circuit is within the budget but is not a Clifford+T circuit)."
    ),
    "qassert_info": (
        "Return qassert's conventions: finding codes and their meaning, verdict meanings, bit "
        "ordering, result JSON shape and the backend names circuit_cost accepts. Call it once if unsure "
        "how to read a result."
    ),
}

_DESCRIPTIONS["qassert_lint"] = (
    "Statically check Qiskit Python source (or a Jupyter notebook) for API drift: functions, methods, modules "
    "and arguments that Qiskit 1.0 / 2.0 or qiskit-ibm-runtime removed or deprecated (execute, qiskit.Aer, "
    "BasicAer, IBMQ, qiskit.opflow, qiskit.algorithms, QuantumInstance, qc.cnot / toffoli / bind_parameters / "
    "qasm(), c_if, V1 Sampler / Estimator, qiskit.pulse, assemble, backend.run on IBM hardware, "
    "ibmq_qasm_simulator ...), and for code that still treats V2 primitives like V1 (result.quasi_dists, "
    "run(circuits=...), a bare circuit instead of a list of pubs, result[0].data.<wrong register name>, "
    "measure_all() on a circuit that already has classical bits). Use it on Qiskit code you wrote BEFORE "
    "running it: such code fails at import or, worse, after a hardware job has finished. Each finding has code "
    "(QL001...), severity ('error' = removed at the target version, 'warning' = deprecated or a likely silent "
    "bug, 'info' = receiver type not proven), message, `hint` (the concrete replacement), `location` (path, "
    "1-based line and column; `cell` for notebooks) and `data` (deprecated_in / removed_in, `source` = release "
    "notes URL, `fixable`). Verdicts: 'pass' = no finding at or above `fail_on` (this says nothing else about "
    "the program: `confidence` is always 'none'); 'fail' = findings; 'inconclusive' = some notebook cell could "
    "not be parsed (QL900) and nothing failed; 'error' = the text is not valid Python (QA904) or an option is "
    "invalid. The analysis is conservative: it reports only what it can prove from the text (imports are "
    "resolved through aliases; method rules need a receiver that is certainly a QuantumCircuit), so a pass is "
    "not a guarantee that no removed API is used. Pure static analysis: nothing is executed."
)

TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "assert_state": assert_state,
    "trace_circuit": trace_circuit,
    "check_equivalence": check_equivalence,
    "circuit_cost": circuit_cost,
    "assert_function": assert_function,
    "qassert_info": qassert_info,
}
TOOLS["qassert_lint"] = qassert_lint


def build_server():
    """Create the MCP server with all qassert tools and the qassert://codes resource."""
    try:
        server = _Server("qassert", instructions=INSTRUCTIONS, version=__version__)
    except TypeError:  # pragma: no cover - older SDKs without `version`
        server = _Server("qassert", instructions=INSTRUCTIONS)
    for name, fn in TOOLS.items():
        server.tool(name=name, description=_DESCRIPTIONS[name])(fn)

    @server.resource("qassert://codes", name="finding_codes", mime_type="application/json",
                     description="qassert finding codes and their titles.")
    def _codes() -> str:
        return json.dumps(dict(CODES), indent=2)

    return server


def main() -> None:
    build_server().run("stdio")


if __name__ == "__main__":  # pragma: no cover
    main()
