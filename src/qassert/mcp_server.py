"""MCP server exposing qassert checks to AI agents over stdio (`qassert-mcp`).

Every tool takes OpenQASM *text* (never file paths, never Python), returns the
CheckResult dict, and never raises: bad input comes back as verdict "error".
"""

from __future__ import annotations

import json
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

VERDICTS = (
    "Verdicts: 'pass' = the property holds (confidence 'exact' = exact simulation, 'formal' = "
    "formal verification); 'fail' = it does not hold, read `findings` for the diagnosis and the "
    "`hint` fields for the likely fix; 'inconclusive' = the checker could not decide (too large, "
    "timeout): do not treat as pass, shrink the circuit or try another method; 'error' = your input "
    "was invalid (finding QA904/QA901): fix the input, not the circuit."
)

INSTRUCTIONS = f"""qassert: deterministic checks for quantum circuits. No AI calls: results are exact
simulation or formal verification, and the same input gives the same output.

Use it to verify quantum code you write before claiming it works:
- assert_state: does this circuit prepare the state I intended?
- check_equivalence: does my rewritten/optimised/transpiled circuit still do the same thing?
- trace_circuit: show the state after every gate, to find where a circuit goes wrong.
- circuit_cost: gate counts and depth after transpiling to a hardware-like target.
- qassert_info: finding codes and conventions.

Circuits are passed as OpenQASM 2 or 3 program text. From Qiskit: `qiskit.qasm2.dumps(qc)`.
{BIT_ORDER}
{VERDICTS}
"""

QasmText = Annotated[str, Field(description=(
    "Full OpenQASM program text, e.g. 'OPENQASM 2.0; include \"qelib1.inc\"; qreg q[2]; h q[0]; "
    "cx q[0],q[1];'. OpenQASM 3 ('OPENQASM 3.0; include \"stdgates.inc\"; ...') needs the optional "
    "qiskit_qasm3_import package on the server. File paths are not accepted."
))]

TargetSpec = Annotated[Union[str, list[Any], dict[str, float]], Field(description=(
    "Target state. One of: (1) a named state 'bell' (|00>+|11>)/sqrt2, 'ghz', 'w', 'plus' (|+>^n), "
    "'zero', sized to the circuit (or to `qubits`); (2) a list of 2**n amplitudes in Qiskit order, "
    "each a number, an [re, im] pair, or a string like '0.7071+0j' (rounded values like 0.7071 are "
    "renormalised); (3) a dict bitstring->probability like {'00': 0.5, '11': 0.5} (compares "
    "probabilities only, phases ignored); (4) OpenQASM text of a circuit whose output state is the "
    "target. " + BIT_ORDER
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


def _circ(text: Any, what: str = "circuit"):
    from qassert.io import QAssertInputError, load_circuit

    if not isinstance(text, str):
        raise QAssertInputError(f"{what} must be OpenQASM text (a string)")
    return load_circuit(text, allow_files=False, allow_python=False)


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
) -> dict[str, Any]:
    def run():
        from qassert.core.states import assert_state as _assert_state
        from qassert.io import load_target

        circ = _circ(circuit)
        width = len(qubits) if qubits else circ.num_qubits
        tgt = load_target(target, num_qubits=width, allow_files=False, allow_python=False)
        return _assert_state(circ, tgt, atol=atol, up_to_global_phase=up_to_global_phase, qubits=qubits)
    return _guard("assert_state", run)


def trace_circuit(
    circuit: QasmText,
    top_k: Annotated[int, Field(description="How many largest-amplitude basis states to list per step.")] = 4,
    max_qubits: Annotated[int, Field(description="Refuse (inconclusive) above this many qubits.")] = 16,
) -> dict[str, Any]:
    def run():
        from qassert.core.trace import trace

        return trace(_circ(circuit), max_qubits=max_qubits, top_k=top_k)
    return _guard("trace", run)


def check_equivalence(
    circuit_a: QasmText,
    circuit_b: QasmText,
    up_to_global_phase: Annotated[bool, Field(description=(
        "If true (default) circuits differing only by a global phase count as equivalent."))] = True,
    method: Annotated[str, Field(description=(
        "'auto' (exact operator comparison for small circuits, formal QCEC check for larger), "
        "'operator' (exact unitary, small circuits only), or 'qcec' (MQT QCEC formal check)."))] = "auto",
    timeout: Annotated[float, Field(description="Seconds before giving up (inconclusive).")] = 30.0,
) -> dict[str, Any]:
    def run():
        from qassert.core.equiv import equiv

        if method not in ("auto", "operator", "qcec"):
            return input_error("equiv", f"unknown method {method!r}", hint="Use 'auto', 'operator' or 'qcec'.")
        return equiv(_circ(circuit_a, "circuit_a"), _circ(circuit_b, "circuit_b"),
                     up_to_global_phase=up_to_global_phase, method=method, timeout=timeout)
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
) -> dict[str, Any]:
    def run():
        from qassert.core.cost import cost

        budget: dict[str, int] = {}
        if max_two_qubit_gates is not None:
            budget["two_qubit_gates"] = max_two_qubit_gates
        if max_depth is not None:
            budget["depth"] = max_depth
        return cost(_circ(circuit), backend=backend, optimization_level=optimization_level, seed=seed,
                    budget=budget or None)
    return _guard("cost", run)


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
            "pass": "Property holds. confidence 'exact' (simulation) or 'formal' (QCEC proof).",
            "fail": "Property does not hold. Read findings (code, message, hint, data) and fix the circuit.",
            "inconclusive": "Checker could not decide (too large / timeout). Not a pass. Shrink or retry.",
            "error": "Input invalid or unsupported (QA904/QA901). Fix the input.",
        },
        "finding_codes": dict(CODES),
        "result_shape": ["tool", "qassert_version", "verdict", "confidence", "summary", "metrics",
                         "findings", "details"],
        "complex_numbers": "Serialised as [re, im]. Floats rounded to 10 decimal places.",
        "cost_backends": backends,
    }


_DESCRIPTIONS = {
    "assert_state": (
        "Check that an OpenQASM circuit prepares a target quantum state, by exact statevector "
        "simulation. Final measurements and barriers are stripped first (QA103 info). Mid-circuit "
        "measurement / classical control returns 'error' QA901. On 'fail' the findings diagnose the "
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
        "is invalid; it stops at a mid-circuit measurement (QA301) and is 'inconclusive' (QA902) above "
        "max_qubits. " + BIT_ORDER
    ),
    "check_equivalence": (
        "Check whether two OpenQASM circuits implement the same unitary, e.g. an original and an "
        "optimised or transpiled version. Exact for small circuits, formal (MQT QCEC) for larger ones. "
        "'pass' = equivalent (QA204 info if only up to global phase). 'fail' = not equivalent: QA201 "
        "gives a computational-basis input where outputs differ, QA202 means equivalent after a qubit "
        "permutation (wires swapped / layout not undone), QA203 means one single-qubit gate at the start "
        "or end is missing or extra. 'inconclusive' (QA902/QA903) = could not be decided in time: not a "
        "pass. " + VERDICTS
    ),
    "circuit_cost": (
        "Transpile an OpenQASM circuit to a hardware-like target and report qubits, depth, size, "
        "two-qubit gate count and per-gate counts before and after (metrics *_before / *_after, details "
        "before/after/layout). Deterministic for a given seed. Verdict 'pass' unless a budget "
        "(max_two_qubit_gates / max_depth) is exceeded ('fail', QA401) or input is invalid ('error')."
    ),
    "qassert_info": (
        "Return qassert's conventions: finding codes and their meaning, verdict meanings, bit "
        "ordering, result JSON shape and the backend names circuit_cost accepts. Call it once if unsure "
        "how to read a result."
    ),
}

TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "assert_state": assert_state,
    "trace_circuit": trace_circuit,
    "check_equivalence": check_equivalence,
    "circuit_cost": circuit_cost,
    "qassert_info": qassert_info,
}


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
