"""qucert 1.1 and 1.2 certificates: arbitrary angles, wide Clifford circuits, phase polynomials, the source
text; rewrite proofs.

``docs/certificates.md`` parts II and III are the specification. A 1.0 certificate is
written by the exact engine from the simulation that proved the verdict
(:mod:`qassert.certificate`). A 1.1 certificate is built here, *after* a check
has reached its verdict by whatever engine: the circuits are lowered to the
certificate vocabulary, one of the 1.1 evidence types is tried, and a
certificate is returned only if the procedure a checker will run proves the
same verdict. So a 1.1 certificate proves the verdict whatever the confidence
of the engine that found it.

Order of evidence, first that proves the verdict:

* equivalence: ``phase-polynomial`` (circuits of x, cx, swap and diagonal
  gates, any width, any angles), ``stabilizer-tableau`` (Clifford circuits, any
  width), ``interval`` (any gates and angles, at most 8 qubits), ``symbolic``
  (exact identities with angles that are not multiples of pi, at most 7 qubits);
  last, and as a version 1.2 file, ``zx-rewrite`` (a derivation in the ZX
  calculus, found by :mod:`qassert.core._zxprove`: a pass up to a global phase,
  any gates, any width; a version 1.3 file when the derivation has a step of
  the rule ``pp``);
* state: ``stabilizer-tableau``, then ``interval`` (at most 16 qubits).

Every circuit of such a certificate carries the text of an OpenQASM 2 program
in the profile ``qasm2-flat`` whenever its gate list has one
(:mod:`qassert.core._certsource`), so a checker derives the gate list from the
program itself.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Sequence

from qassert import certificate as _cert
from qassert._version import __version__
from qassert.core import _certprove as _prove
from qassert.core import _certsource as _source

__all__ = ["CLIFFORD", "Declined", "METHODS", "METHODS_1_1", "PHASE_POLYNOMIAL", "Profile", "Proof", "QUCERT_VERSION", "equivalence",
           "estimated_work", "link_sources", "lower", "lowered", "not_linked", "phase_forms", "prove_equivalence",
           "prove_state", "scouted", "state", "to_qiskit", "widen"]

QUCERT_VERSION = "1.1"
#: The version of a certificate with evidence ``zx-rewrite`` (part III), and the feature it declares.
QUCERT_VERSION_ZX = "1.2"
ZX_FEATURE = "zx-rewrite"
#: The version of a certificate whose derivation has a step of the rule ``pp`` (part IV), and its feature.
QUCERT_VERSION_PP = "1.3"
PP_FEATURE = "zx-pp"
MAX_K = 10
PRECISION = 128
WIDE_QUBITS = 16384
LIMIT_INTERVAL_STATE = 16
LIMIT_INTERVAL_UNITARY = 8
LIMIT_SYMBOLIC_QUBITS = 7
LIMIT_SYMBOLS = 8
LIMIT_GRID = 4096
WORK_BUDGET = 2**32
#: qassert's own caps, below the checker's budget: building a certificate stays a matter of seconds.
#: ``monomials``: the monomials a phase-polynomial pass test expands (None: up to the checker's limit).
#: ``zx-rewrite``: the work (section 34) up to which a derivation is searched for.
EMIT_BUDGET: dict[str, Any] = {"interval": 2**28, "stabilizer-tableau": 2**32, "phase-polynomial": 2**32,
                               "monomials": 2**18, "zx-rewrite": 2**23}
EMIT_GRID = 256
EMIT_GRID_FIRST = 32


class Declined(Exception):
    """No 1.1 certificate for this check; the message says why."""


class _TooLarge(Declined):
    """The certificate file would be above the size limit of section 11."""


# --------------------------------------------------------------------------- Qiskit circuit -> gate list

_MAX_DEFINITION_DEPTH = 64


def _lower_operation(operation: Any, qubits: list[int], controls: tuple[tuple[int, int], ...], gates: list[dict[str, Any]],
                     max_k: int, what: str, depth: int) -> None:
    """Append the vocabulary gates of one operation. Gates are recognised by *class*, as the exact engine does
    (``_exactsim._Compiler.add``): a standard gate of the table is written by name, a standard controlled gate as
    its base gate under controls, and everything else is expanded through its definition. A gate that is merely
    *called* ``h`` or ``cx`` (a definition in a program, ``to_gate(label)``) is not the standard gate."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Barrier, ControlFlowOp, ControlledGate, Delay

    from qassert.core import _exactsim, _sim

    name = str(getattr(operation, "name", "?"))
    if isinstance(operation, Barrier):
        return
    if isinstance(operation, (Delay, ControlFlowOp)) or name in ("measure", "reset", "delay"):
        raise Declined(f"{what} contains '{name}', which a 1.1 certificate does not cover")
    if depth > _MAX_DEFINITION_DEPTH:
        raise Declined(f"{what}: gate definitions are nested more than {_MAX_DEFINITION_DEPTH} deep at '{name}'")
    if len(qubits) != int(getattr(operation, "num_qubits", len(qubits))) or len(set(qubits)) != len(qubits):
        raise Declined(f"{what}: operation '{name}' is not applied to distinct qubits of its size")
    if set(qubits).intersection(q for q, _ in controls):
        raise Declined(f"{what}: operation '{name}' acts on its own control")
    native, controlled, cu_class, by_definition = _exactsim._class_tables()
    cls = getattr(operation, "base_class", type(operation))
    params = list(getattr(operation, "params", []) or [])

    def angles(values: Sequence[Any], phase: bool = False) -> list[Any]:
        return [_source.read_angle(float(x), max_k, phase) for x in values]

    def write(gate: str, targets: Sequence[int], inner: tuple[tuple[int, int], ...], read: Sequence[Any] = ()) -> None:
        made: dict[str, Any] = {"g": gate, "q": [int(q) for q in targets]}
        if inner:
            made["c"] = [[int(q), int(v)] for q, v in sorted(inner)]
        if read:
            made["a"] = list(read)
        gates.append(made)

    if cls in native and _sim.is_standard_gate(operation):
        spec = native[cls]
        if spec == "id":
            return
        if spec == "u2":
            write("u", qubits, controls, [[1, 1]] + angles(params))  # u2(phi, lam) = u(pi/2, phi, lam)
        elif spec == "global_phase":
            write("gphase", (), controls, angles(params, True))
        elif spec in _cert.PLAIN_GATES:
            write(spec, qubits, controls)
        else:
            write(_exactsim._SPEC_NAMES.get(spec, spec), qubits, controls, angles(params))
        return
    if (cls in controlled or cls is cu_class) and isinstance(operation, ControlledGate):
        count = int(operation.num_ctrl_qubits)
        base = operation.base_gate
        state = int(operation.ctrl_state)
        if base is not None and count + int(base.num_qubits) == len(qubits) and 0 <= state < 2**count:
            inner = controls + tuple((int(qubits[i]), (state >> i) & 1) for i in range(count))
            rest = list(qubits[count:])
            if cls is cu_class:
                # CUGate(theta, phi, lam, gamma) is controlled e^{i gamma} U(theta, phi, lam)
                if len(params) != 4:
                    raise Declined(f"{what}: a CU gate does not have four parameters")
                write("u", rest, inner, angles(params[:3]))
                write("gphase", (), inner, angles(params[3:], True))
            else:
                _lower_operation(base, rest, inner, gates, max_k, what, depth + 1)
            return
    # a gate of an OpenQASM 2 program (`gate name ... { ... }`) has a matrix as a convenience and is defined by
    # its body; any other gate with a matrix of its own (`__array__`, or a `to_matrix` of its class: that
    # matrix, not the definition, is what `Operator` and the dense engines take) is floating point
    from_program = type(operation).__module__ == "qiskit.qasm2.parse"
    if (_sim.has_own_matrix(operation) and not _sim.is_standard_gate(operation) and cls not in by_definition
            and not from_program):
        raise Declined(f"{what}: gate '{name}' is defined by a floating-point matrix (class "
                       f"{type(operation).__name__}), not by gates")
    try:
        definition = getattr(operation, "definition", None)
    except Exception as exc:  # noqa: BLE001 - no usable definition
        raise Declined(f"{what} contains a gate without a usable definition ({name})") from exc
    if not isinstance(definition, QuantumCircuit):
        raise Declined(f"{what} contains a gate without a definition ({name})")
    if definition.num_qubits != len(qubits) or definition.num_clbits or getattr(definition, "parameters", None):
        raise Declined(f"{what}: the definition of gate '{name}' cannot be expanded")
    position = {q: j for j, q in enumerate(definition.qubits)}
    for sub in definition.data:
        if sub.clbits:
            raise Declined(f"{what}: the definition of '{name}' uses classical bits")
        _lower_operation(sub.operation, [qubits[position[q]] for q in sub.qubits], controls, gates, max_k, what,
                         depth + 1)
    phase = float(definition.global_phase)
    if phase != 0.0:
        write("gphase", (), controls, angles([phase], True))


class _Stopped(Exception):
    """``lower`` was stopped by its ``watch``."""


def lower(circuit: Any, what: str, max_k: int = MAX_K, watch: Any = None) -> tuple[int, list[dict[str, Any]]]:
    """``(num_qubits, gates)`` of a static, unitary ``QuantumCircuit`` in the certificate vocabulary.

    ``watch(gates, start)`` is called with the gate list after every instruction (``gates[start:]`` is new);
    when it returns False the lowering stops and ``_Stopped`` is raised."""
    from qiskit import QuantumCircuit
    from qiskit.circuit import Barrier, Measure

    if not isinstance(circuit, QuantumCircuit):
        raise Declined(f"{what} is not a QuantumCircuit")
    if circuit.parameters:
        raise Declined(f"{what} has unbound parameters")
    if getattr(circuit, "layout", None) is not None:
        raise Declined(f"{what} has a transpiler layout")
    n = circuit.num_qubits
    if n > WIDE_QUBITS:
        raise Declined(f"{what} has {n} qubits; a certificate holds at most {WIDE_QUBITS}")
    index = {qubit: i for i, qubit in enumerate(circuit.qubits)}
    gates: list[dict[str, Any]] = []
    measured: set[int] = set()
    try:
        for instruction in circuit.data:
            op = instruction.operation
            qubits = [index[q] for q in instruction.qubits]
            # by class: a user-defined gate that is merely *called* `barrier` or `measure` is a gate
            if isinstance(op, Barrier):
                continue
            if isinstance(op, Measure):  # final measurements are dropped, as the checks themselves do
                measured.update(qubits)
                continue
            if instruction.clbits or getattr(op, "condition", None):
                raise Declined(f"{what} contains '{op.name}', which a 1.1 certificate does not cover")
            if measured.intersection(qubits):
                raise Declined(f"{what} has a gate after a measurement of its qubit")
            start = len(gates)
            _lower_operation(op, qubits, (), gates, max_k, what, 0)
            if len(gates) > _cert.LIMIT_GATES:
                raise Declined(f"{what} has more than 2^20 gates")
            if watch is not None and len(gates) > start and not watch(gates, start):
                raise _Stopped()
        phase = float(circuit.global_phase)
        if phase != 0.0:
            gates.append({"g": "gphase", "q": [], "a": [_source.read_angle(phase, max_k, True)]})
            if watch is not None and not watch(gates, len(gates) - 1):
                raise _Stopped()
    except _source.OutOfProfile as exc:
        raise Declined(f"{what}: {exc}") from exc
    except (TypeError, ValueError) as exc:
        raise Declined(f"{what} has a gate parameter that is not a number") from exc
    return n, gates


def _angle_float(angle: Any) -> float:
    if isinstance(angle, dict):
        num, den = angle["rad"]
        return float(Fraction(_cert.integer_value(num), _cert.integer_value(den)))
    return math.pi * _cert.integer_value(angle[0]) / 2 ** int(angle[1])


def to_qiskit(num_qubits: int, gates: Sequence[dict[str, Any]]) -> Any:
    """A ``QuantumCircuit`` with the unitary of a gate list (angles as the nearest doubles)."""
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import (
        GlobalPhaseGate, HGate, PhaseGate, RGate, RXGate, RYGate, RZGate, RZZGate, SdgGate, SGate, SwapGate,
        SXdgGate, SXGate, TdgGate, TGate, UGate, XGate, YGate, ZGate, iSwapGate,
    )

    plain = {"x": XGate, "y": YGate, "z": ZGate, "h": HGate, "s": SGate, "sdg": SdgGate, "t": TGate, "tdg": TdgGate,
             "sx": SXGate, "sxdg": SXdgGate, "swap": SwapGate, "iswap": iSwapGate}
    angled = {"p": PhaseGate, "rz": RZGate, "rx": RXGate, "ry": RYGate, "rzz": RZZGate, "r": RGate, "u": UGate,
              "gphase": GlobalPhaseGate}
    circuit = QuantumCircuit(num_qubits)
    for gate in gates:
        name = gate["g"]
        op = plain[name]() if name in plain else angled[name](*[_angle_float(a) for a in gate["a"]])
        controls = gate.get("c", ())
        if controls:
            state = sum(value << i for i, (_, value) in enumerate(controls))
            op = op.control(len(controls), ctrl_state=state)
        circuit.append(op, [q for q, _ in controls] + list(gate["q"]))
    return circuit


# --------------------------------------------------------------------------- work (section 23)


def _words(bits: int) -> int:
    return bits // 64 + 1


def _interval_work(circuit: dict[str, Any], p: int) -> int:
    return (_prove.elementary_count(circuit["gates"]) + 1) * 2 ** circuit["num_qubits"] * 8 * _words(p) ** 2


def _tableau_work(gates: int, n: int) -> int:
    return (16 * gates + 4 * n) * _words(2 * n)


def equivalence_tableau_work(n: int, gates_a: int, gates_b: int) -> int:
    """The work of a tableau proof of an equivalence (section 23)."""
    return _tableau_work(2 * gates_a, n) + _tableau_work(2 * gates_b, n)


def phase_polynomial_work(n: int, terms: int, monomials: int) -> int:
    """The work of a phase-polynomial proof (section 23)."""
    return (terms + monomials + 2 * n) * _words(n)


def symbolic_work(n: int, gates_a: int, gates_b: int, points: int, order: int) -> int:
    """The work of a symbolic proof (section 23): ``points`` exact unitaries of both circuits in the ring of
    ``order``."""
    d = order // 2
    per = ((gates_a + 1) + (gates_b + 1)) * 2**n * d * 4
    return points * 2**n * per


def probabilities_work(denominators: Any) -> tuple[int, int]:
    """``(long_work, common_words)`` of a state claim with target probabilities (section 23): the work of
    the common denominator of the entries and of the numerators over it, and the words of that denominator.
    ``denominators``: those of the target's entries, in the order of the certificate (by outcome)."""
    common = 1
    long_work = count = 0
    for den in denominators:
        long_work += (common.bit_length() + den.bit_length()) // 64 + 1
        common = math.lcm(common, den)
        count += 1
    common_words = _words(common.bit_length())
    return long_work + 2 * count * common_words, common_words


def estimated_work(certificate: dict[str, Any], extra: dict[str, Any] | None = None) -> int:
    """``W`` of section 23 for a certificate with a 1.1 evidence type."""
    claim, evidence, circuits = certificate["claim"], certificate["evidence"], certificate["circuits"]
    kind = evidence["type"]
    if claim["type"] == "state":
        main = circuits[claim["circuit"]]
        target = claim["target"]
        other = circuits[target["circuit"]] if target["kind"] == "circuit" else None
        k = len(claim["qubits"])
        long_work = common_words = 0
        if other is None:  # Pq: the common denominator of the target probabilities and the numerators over it
            long_work, common_words = probabilities_work(_cert.integer_value(den) for _, (_, den) in target["entries"])
        if kind == "interval":
            return _interval_work(main, evidence["precision"]) + (
                _interval_work(other, evidence["precision"]) if other else long_work + 2**k * common_words)
        n = main["num_qubits"]
        gates = len(main["gates"]) + (2 * len(other["gates"]) if other else 0)
        selections = (n - claim["logical_qubits"]) + (k if other else k * len(target["entries"]))
        return _tableau_work(gates, n) + selections * 4 * n * _words(2 * n) + long_work
    a, b = circuits[claim["a"]], circuits[claim["b"]]
    n = a["num_qubits"]
    if kind == "interval":
        work = _interval_work(a, evidence["precision"]) + _interval_work(b, evidence["precision"])
        return work * (1 if "witness" in evidence else 2**n)
    if kind == "stabilizer-tableau":
        return equivalence_tableau_work(n, len(a["gates"]), len(b["gates"]))
    if kind == "phase-polynomial":
        extra = extra or {}
        return phase_polynomial_work(n, extra.get("terms", 0), extra.get("monomials", 0))
    if kind == "symbolic":
        extra = extra or {}
        return symbolic_work(n, len(a["gates"]), len(b["gates"]), extra["points"], extra["order"])
    if kind == "zx-rewrite":
        return int((extra or {})["work"])  # (known from the replay of the derivation, section 34)
    raise Declined(f"no work estimate for evidence '{kind}'")


# --------------------------------------------------------------------------- assembling


def _has_rational(gates: Sequence[dict[str, Any]]) -> bool:
    return any(isinstance(angle, dict) for gate in gates for angle in gate.get("a", ()))


def _circuit(n: int, gates: list[dict[str, Any]], source: dict[str, Any] | None, max_k: int,
             text: bool = True) -> dict[str, Any]:
    """A circuit of a certificate. ``text``: with the program text where the gate list has one."""
    out: dict[str, Any] = {"num_qubits": n, "gates": gates,
                           "sha256": _cert.sha256({"gates": gates, "num_qubits": n})}
    linked = _linked_source(n, gates, source, max_k) if text else None
    if linked is not None:
        out["source"] = linked
    elif source:
        out["source"] = _cert._plain(dict(source))
    return out


def _linked_source(n: int, gates: list[dict[str, Any]], source: dict[str, Any] | None,
                   max_k: int) -> dict[str, Any] | None:
    """The ``source`` member with the program text, when a program in the profile lowers to the gate list:
    the caller's own text if it does, else the program :func:`_certsource.export` writes for the gate list."""
    return _link_attempt(n, gates, source, max_k)[0]


def _link_attempt(n: int, gates: list[dict[str, Any]], source: dict[str, Any] | None,
                  max_k: int) -> tuple[dict[str, Any] | None, str | None]:
    """:func:`_linked_source`, and when it finds no program text, why not."""
    text = getattr(source, "text", None)
    name = source.get("name") if source else None
    if isinstance(text, str):
        try:
            if _source.lower(text, max_k) == (n, gates):
                return _text_source(text, name), None
        except _source.OutOfProfile:
            pass
    try:
        text = _source.export(n, gates)
        if _source.lower(text, max_k) != (n, gates):  # cannot happen; a text that does not lower is never written
            return None, "internal: the program written for the gate list does not lower back to it"
    except _source.OutOfProfile as exc:
        return None, f"the gate list has no program in the profile qasm2-flat ({exc})"
    return _text_source(text, None), None


def _text_source(text: str, name: Any) -> dict[str, Any]:
    data = text.encode("utf-8")
    out: dict[str, Any] = {"format": _source.FORMAT, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data),
                           "text": text}
    if name:
        out["name"] = str(name)
    return out


def _requires(circuits: dict[str, Any]) -> list[str]:
    features = set()
    for circuit in circuits.values():
        if _has_rational(circuit["gates"]):
            features.add("rational-angles")
        if circuit["num_qubits"] > 64:
            features.add("wide")
        if "text" in circuit.get("source", {}):
            features.add("source-text")
    return sorted(features)


def _assemble(circuits: dict[str, Any], claim: dict[str, Any], evidence: dict[str, Any], context: dict[str, Any],
              extra: dict[str, Any] | None = None, max_k: int = MAX_K) -> dict[str, Any]:
    zx = evidence.get("type") == "zx-rewrite"
    pp = zx and any(step[0] == "pp" for step in evidence["steps"])  # the lowest version that has what is used
    certificate: dict[str, Any] = {
        "qucert_version": QUCERT_VERSION_PP if pp else QUCERT_VERSION_ZX if zx else QUCERT_VERSION,
        "requires": sorted(_requires(circuits) + ([ZX_FEATURE] if zx else []) + ([PP_FEATURE] if pp else [])),
        "generator": {"name": "qassert", "version": __version__},
        "angle_rule": {"name": _cert.ANGLE_RULE_NAME, "max_k": max_k},
        "ring_order": _cert.ring_order(*[c["gates"] for c in circuits.values()]),
        "circuits": circuits,
        "claim": claim,
        "evidence": evidence,
        "context": _cert._plain(context),
    }
    certificate["sha256"] = _cert.sha256(certificate)
    for name, circuit in circuits.items():
        if len(circuit["gates"]) > _cert.LIMIT_GATES:
            raise Declined(f"circuit '{name}' has more than 2^20 gates")
    work = estimated_work(certificate, extra)
    if work > WORK_BUDGET:
        raise Declined(f"checking the certificate would take an estimated work of {work}, above the budget of 2^32")
    if _cert._depth(certificate) > _cert.LIMIT_DEPTH:
        raise Declined("the certificate is nested deeper than 32")
    if len(_cert.dumps(certificate).encode("utf-8")) > _cert.LIMIT_FILE_BYTES:
        raise _TooLarge("the certificate file would be larger than 64 MiB")
    return certificate


def _context(tool: str, atol: float, arguments: dict[str, Any], sources: dict[str, Any]) -> dict[str, Any]:
    """Information for people; a checker ignores it. It does not name the engine that reported the verdict:
    the proof does not depend on it, and the same check gives the same certificate with any engine."""
    return {
        "tool": tool,
        "arguments": arguments,
        "atol": _cert._float_record(atol),
        "sources": sources,
        "proof": "found by qassert after the check; the verdict it proves does not depend on the engine that "
                 "reported it",
    }


def _source_notes(circuits: dict[str, Any], given: dict[str, Any], text: bool = True) -> dict[str, Any]:
    notes = {}
    for name, circuit in circuits.items():
        source = circuit.get("source", {})
        if not text:
            notes[name] = "no program text: with it the certificate file would be larger than 64 MiB (section 11)"
        elif "text" not in source:
            notes[name] = "no program text: the gate list has no program in the profile qasm2-flat"
        elif getattr(given.get(name), "text", None) == source["text"]:
            notes[name] = "the program text is the source that was given to qassert, byte for byte"
        else:
            notes[name] = ("the program text was written by qassert from the circuit it analysed (gate "
                           "definitions expanded); it is not the bytes of a file the user wrote")
    return notes


def _scopes(atol: Fraction, delta: Fraction, verdict: str) -> list[tuple[str, Fraction]]:
    """``(scope, tau)`` to try, the stronger claim first (section 9)."""
    shifted = atol - delta if verdict == "pass" else atol + delta
    return [("float", shifted)] if delta == 0 else [("float", shifted), ("interpreted", atol)]


def _budget(kind: str, work: int, budget: dict[str, int] | None = None) -> None:
    limit = (EMIT_BUDGET if budget is None else budget)[kind]
    if work > limit:
        more = ""
        if limit < WORK_BUDGET and work <= WORK_BUDGET:
            name = {"interval": "interval", "stabilizer-tableau": "tableau", "phase-polynomial": "phasepoly"}[kind]
            more = f"; engine='{name}' decides the check with this proof and spends up to {WORK_BUDGET} on it"
        raise _TooMuch(f"'{kind}' evidence would take an estimated work of {work}, above what qassert spends on "
                       f"building a certificate after a check ({limit}){more}")


class _TooMuch(Exception):
    pass


# --------------------------------------------------------------------------- equivalence


def _columns(gates: Sequence[dict[str, Any]], n: int, p: int) -> list[tuple[list[int], list[int]]]:
    return [_prove.simulate(gates, n, p, {x: (2**p, 0)}) for x in range(2**n)]


def _phase_hint(ca: Any, cb: Any, p: int) -> tuple[int, int]:
    """A unit complex number ``c`` (at scale ``2^p``) with ``U_b`` close to ``c U_a``, from ``tr(U_a^dagger U_b)``."""
    real = imag = 0
    for (are, aim), (bre, bim) in zip(ca, cb):
        real += sum(u * v + w * z for u, v, w, z in zip(are, bre, aim, bim))
        imag += sum(u * z - w * v for u, v, w, z in zip(are, bre, aim, bim))
    norm = math.isqrt(real * real + imag * imag)
    if norm == 0:
        return 2**p, 0
    return (real * 2**p) // norm, (imag * 2**p) // norm


def _find_witness(ca: Any, cb: Any, n: int, p: int, strict: bool) -> tuple[int, int, int]:
    """A witness ``(x, y, s)`` of section 8.2 with a small overlap, from the fixed-point unitaries."""
    import numpy as np

    scale = float(2**p)

    def matrix(columns: Any) -> Any:
        return np.array([[complex(re[y] / scale, im[y] / scale) for re, im in columns] for y in range(2**n)])

    v = matrix(ca).conj().T @ matrix(cb)
    diagonal = np.diag(v)
    score = (lambda z: z.real) if strict else abs
    best = (float(np.min(score(diagonal))), int(np.argmin(score(diagonal))), int(np.argmin(score(diagonal))), 0)
    for s in range(4):
        unit = 1j**s
        pair = (diagonal[:, None] + diagonal[None, :] + unit * v + np.conj(unit) * v.T) / 2
        values = score(pair) + np.tril(np.full(pair.shape, 10.0))  # x < y only
        x, y = np.unravel_index(int(np.argmin(values)), values.shape)
        if values[x, y] < best[0] - 1e-9:
            best = (float(values[x, y]), int(x), int(y), s)
    return best[1], best[2], best[3]


def _symbols(gate_lists: Sequence[Sequence[dict[str, Any]]]) -> tuple[list[Fraction], list[list[int]]]:
    """Symbols (their values) and one coefficient vector per angle given in radians: ``angle = 2 sum n_j w_j``.
    Angles whose ratio is a fraction of small integers share a symbol."""
    values = [Fraction(_cert.integer_value(a["rad"][0]), _cert.integer_value(a["rad"][1]))
              for gates in gate_lists for gate in gates for a in gate.get("a", ()) if isinstance(a, dict)]
    classes: list[tuple[Fraction, list[tuple[int, Fraction]]]] = []
    for i, value in enumerate(values):
        if value == 0:
            continue
        for reference, members in classes:
            ratio = value / reference
            if abs(ratio.numerator) <= 64 and ratio.denominator <= 64:
                members.append((i, ratio))
                break
        else:
            classes.append((value, [(i, Fraction(1))]))
    symbols = []
    coefficients = [[0] * len(classes) for _ in values]
    for j, (reference, members) in enumerate(classes):
        common = math.lcm(*[ratio.denominator for _, ratio in members])
        symbols.append(reference / (2 * common))
        for i, ratio in members:
            coefficients[i][j] = int(ratio * common)
    return symbols, coefficients


def _exponent_ranges(gates: Sequence[dict[str, Any]], coefficients: Any, symbols: int) -> list[list[int]]:
    """Per symbol ``[lo, hi]``: the exponents of ``z_j`` in the entries of the unitary (section 19.2)."""
    ranges = [[0, 0] for _ in range(symbols)]
    for gate in gates:
        kinds = _cert.ANGLE_KINDS.get(gate["g"], "")
        for position, angle in enumerate(gate.get("a", ())):
            if not isinstance(angle, dict):
                continue
            vector = next(coefficients)
            for j, c in enumerate(vector):
                if gate["g"] == "r" and position == 1:
                    lo, hi = -2 * abs(c), 2 * abs(c)
                elif kinds[position] == "h":
                    lo, hi = -abs(c), abs(c)
                else:
                    lo, hi = min(0, 2 * c), max(0, 2 * c)
                ranges[j][0] += lo
                ranges[j][1] += hi
    return ranges


def _substituted(gates: Sequence[dict[str, Any]], coefficients: Any, point: Sequence[int],
                 sizes: Sequence[int]) -> list[dict[str, Any]]:
    """The gate list with every angle given in radians replaced by its value at a grid point (section 19.3)."""
    out = []
    for gate in gates:
        if not any(isinstance(angle, dict) for angle in gate.get("a", ())):
            out.append(gate)
            continue
        angles = []
        for angle in gate["a"]:
            if isinstance(angle, dict):
                vector = next(coefficients)
                value = sum(Fraction(4 * c * t, size) for c, t, size in zip(vector, point, sizes))
                k = value.denominator.bit_length() - 1
                angles.append([value.numerator, k])
            else:
                angles.append(angle)
        out.append({**gate, "a": angles})
    return out


def symbolic_plan(ga: Any, gb: Any, n: int, strict: bool, grid: int) -> dict[str, Any]:
    """Symbols, coefficients and grid of a ``symbolic`` proof (sections 19.1 to 19.3); raises ``_TooMuch``
    with the reason when the circuits have none within the limits."""
    if n > LIMIT_SYMBOLIC_QUBITS:
        raise _TooMuch("more than 7 qubits")
    symbols, coefficients = _symbols([ga, gb])
    if not symbols or len(symbols) > LIMIT_SYMBOLS:
        raise _TooMuch("no angle to treat as a symbol" if not symbols else "more than 8 symbols")
    count_a = sum(1 for gate in ga for a in gate.get("a", ()) if isinstance(a, dict))
    ra = _exponent_ranges(ga, iter(coefficients[:count_a]), len(symbols))
    rb = _exponent_ranges(gb, iter(coefficients[count_a:]), len(symbols))
    if strict:
        counts = [max(x[1], y[1]) - min(x[0], y[0]) + 1 for x, y in zip(ra, rb)]
    else:
        counts = [(x[1] - x[0]) + (y[1] - y[0]) + 1 for x, y in zip(ra, rb)]
    sizes = [1 << (k - 1).bit_length() for k in counts]
    points = math.prod(counts)
    if points > grid:
        raise _TooMuch(f"the proof needs {points} exact evaluations, above qassert's cap of {grid}")
    order = max([_cert.ring_order(ga, gb)] + sizes)
    d = order // 2
    if 4**n * d > 2**22 or 4**n * d * d > 2**26:
        raise _TooMuch("the exact evaluations are beyond the limits of a checker (section 23)")
    work = symbolic_work(n, len(ga), len(gb), points, order)
    if work > WORK_BUDGET:
        raise _TooMuch(f"checking the proof would take an estimated work of {work}, above the 2^32 a certificate "
                       "checker accepts (section 23)")
    return {"symbols": symbols, "coefficients": coefficients, "count_a": count_a, "counts": counts, "sizes": sizes,
            "points": points, "order": order, "work": work}


def _exact_engine_is_ours() -> bool:
    from qassert.engines import registry
    from qassert.engines.exact import ExactEngine

    try:
        return type(registry.get("exact")) is ExactEngine
    except Exception:  # noqa: BLE001 - not registered, disabled or failed to load
        return False


def _try_symbolic(ga: Any, gb: Any, n: int, strict: bool, measured: bool,
                  grid: int) -> tuple[dict[str, Any], dict[str, Any]]:
    from itertools import product

    import qassert

    plan = symbolic_plan(ga, gb, n, strict, grid)
    symbols, coefficients, count_a = plan["symbols"], plan["coefficients"], plan["count_a"]
    counts, sizes, points, order = plan["counts"], plan["sizes"], plan["points"], plan["order"]
    if not _exact_engine_is_ours():
        # the grid points are decided by `engine="exact"`: only qassert's own engine of that name is taken
        # at its word (as in _params._prove)
        raise _TooMuch("the engine 'exact', which evaluates the grid points, is not available (it is disabled or "
                       "replaced)")
    for point in product(*[range(k) for k in counts]):
        qa = to_qiskit(n, _substituted(ga, iter(coefficients[:count_a]), point, sizes))
        qb = to_qiskit(n, _substituted(gb, iter(coefficients[count_a:]), point, sizes))
        # a proven pass of the exact engine at this tolerance is exact proportionality (equality when the
        # phase counts): its pass test is U_b = zeta^j U_a entry by entry, and |zeta^j - 1| <= atol forces j = 0
        result = qassert.equiv(qa, qb, engine="exact", atol=1e-300, up_to_global_phase=not strict,
                               compare="measured" if measured else "unitary")
        if result.verdict != "pass" or result.confidence != "proven":
            raise _TooMuch("the circuits are not exactly equivalent for all values of the symbols")
    evidence = {"type": "symbolic", "symbols": [_cert._rational(w) for w in symbols], "coefficients": coefficients}
    return evidence, {"points": points, "order": order}


# --------------------------------------------------------------------------- proofs: finding the evidence
#
# A *proof* is the evidence of one of the 1.1 types together with the verdict it proves. It is found once
# (`prove_equivalence`, `prove_state`) and used twice: as the decision of a proof engine
# (:mod:`qassert.engines.proof`) and as the certificate (`Proof.certificate`). `equivalence` and `state` below
# are the two steps in one call, for a verdict that another engine reported.

#: The evidence types, in the order they are tried.
METHODS_1_1 = ("phase-polynomial", "stabilizer-tableau", "symbolic", "interval")
#: With the evidence type of version 1.2 last: it is used only where no other proves the verdict.
METHODS = METHODS_1_1 + ("zx-rewrite",)


@dataclass
class Proof:
    """What a search for 1.1 evidence found for one claim.

    ``verdict`` is ``"pass"`` or ``"fail"`` when ``evidence`` proves it (at ``scope``), None when no
    evidence that was tried proves either verdict that was asked for (``reasons`` says why, per type).
    """

    kind: str  # "equivalence" | "state"
    verdict: str | None = None
    scope: str | None = None
    evidence: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def method(self) -> str | None:
        return None if self.evidence is None else str(self.evidence["type"])

    def why_not(self) -> str:
        return "; ".join(dict.fromkeys(self.reasons)) or "no evidence type applies"

    def work(self) -> int:
        """``W`` of section 23 for the certificate of this proof (0 when nothing was proved)."""
        if self.verdict is None or self.evidence is None:
            return 0
        d = self.data
        if self.kind == "equivalence":
            circuits = {"a": {"num_qubits": d["n"], "gates": d["ga"]}, "b": {"num_qubits": d["n"], "gates": d["gb"]}}
            return estimated_work({"circuits": circuits, "claim": {"type": "equivalence", "a": "a", "b": "b"},
                                   "evidence": self.evidence}, self.extra)
        n, k = d["n"], len(d["compared"])
        circuits = {"circuit": {"num_qubits": n, "gates": d["gates"]}}
        if d["target_gates"] is None:
            target: dict[str, Any] = {"kind": "probabilities", "entries": [
                [_cert._integer(y), _cert._rational(d["entries"][y])] for y in sorted(d["entries"])]}
        else:
            circuits["target"] = {"num_qubits": k, "gates": d["target_gates"]}
            target = {"kind": "circuit", "circuit": "target"}
        claim = {"type": "state", "circuit": "circuit", "logical_qubits": n, "qubits": d["compared"], "target": target}
        return estimated_work({"circuits": circuits, "claim": claim, "evidence": self.evidence}, self.extra)

    def beyond_limits(self) -> str | None:
        """Why the certificate of this proof would be beyond the limits of the format (the work of section
        23, the file size of section 11), or None when it is within them. Cheap unless the file is large."""
        import json

        if self.verdict is None or self.evidence is None:
            return None
        work = self.work()
        if work > WORK_BUDGET:
            return (f"checking the proof would take an estimated work of {work}, above the 2^32 a certificate "
                    "checker accepts (docs/certificates.md, section 23)")
        d = self.data
        lists = [d["ga"], d["gb"]] if self.kind == "equivalence" else [d["gates"], d["target_gates"] or []]
        compact = sum(len(json.dumps(gates, separators=(",", ":"))) for gates in lists)
        steps = self.evidence.get("steps")
        if steps:  # (a derivation is written one step per line)
            compact += len(json.dumps(steps, separators=(",", ":"))) + 4 * len(steps)
        # (the file holds a gate list indented and, at most, a program text of about its size)
        if 4 * compact + 2**20 <= _cert.LIMIT_FILE_BYTES:
            return None
        try:
            self.certificate()
        except Declined as exc:
            return str(exc)
        return None

    def certificate(self, sources: dict[str, Any] | None = None) -> dict[str, Any]:
        """The certificate of this proof; raises :class:`Declined` when it is beyond the limits of the format.

        With the program text of the circuits (section 22): the caller's own (``sources``) where it lowers
        to the gate list, else the one qassert writes. A file that would be larger than the 64 MiB of
        section 11 is written with qassert's text instead of the caller's, then without the text."""
        if self.verdict is None or self.evidence is None:
            raise Declined("no 1.1 evidence proves the verdict: " + self.why_not())
        attempts: list[tuple[dict[str, Any], bool]] = [({}, True), ({}, False)]
        if sources:
            attempts.insert(0, (sources, True))
        for given, text in attempts[:-1]:
            try:
                return self._certificate(given, text)
            except _TooLarge:
                continue
        return self._certificate(*attempts[-1])

    def _certificate(self, sources: dict[str, Any], text: bool) -> dict[str, Any]:
        d = self.data
        if self.kind == "equivalence":
            n = d["n"]
            circuits = {"a": _circuit(n, d["ga"], sources.get("a"), MAX_K, text),
                        "b": _circuit(n, d["gb"], sources.get("b"), MAX_K, text)}
            claim = {
                "type": "equivalence", "verdict": self.verdict, "scope": self.scope,
                "atol": _cert._rational(d["tolerance"]), "a": "a", "b": "b",
                "compare": "measured" if d["measured"] else "unitary",
                "up_to_global_phase": bool(d["up_to_global_phase"]),
            }
            context = _context("equiv", d["atol"], {"up_to_global_phase": bool(d["up_to_global_phase"]),
                                                   "compare": claim["compare"]},
                               _source_notes(circuits, sources, text))
            return _assemble(circuits, claim, self.evidence, context, self.extra)
        n, k = d["n"], len(d["compared"])
        circuits = {"circuit": _circuit(n, d["gates"], sources.get("circuit"), MAX_K, text)}
        if d["target_gates"] is None:
            entries = d["entries"]
            target_member: dict[str, Any] = {
                "kind": "probabilities",
                "entries": [[_cert._integer(y), _cert._rational(entries[y])] for y in sorted(entries)],
            }
        else:
            circuits["target"] = _circuit(k, d["target_gates"], sources.get("target"), MAX_K, text)
            target_member = {"kind": "circuit", "circuit": "target", "logical_qubits": k}
        claim = {
            "type": "state", "verdict": self.verdict, "scope": self.scope, "atol": _cert._rational(d["tolerance"]),
            "circuit": "circuit", "logical_qubits": n, "qubits": d["compared"],
            "up_to_global_phase": not d["strict"], "target": target_member,
        }
        context = _context("assert_state", d["atol"], {
            "qubits": d["compared"], "up_to_global_phase": bool(d["up_to_global_phase"]),
            "target": d["description"]}, _source_notes(circuits, sources, text))
        return _assemble(circuits, claim, self.evidence, context)


# --------------------------------------------------------------------------- reading the circuits of a claim
#
#: The last few circuits read: a proof engine reads a circuit for its estimate and again to run. The
#: memory lasts for one check: `engines.session.run` empties it before a check starts and when it ends
#: (`forget_lowered`), and nothing is remembered outside a check (`session.checking`), so a circuit object
#: that is changed between two checks, or between two direct calls of an engine, is read again.
_LOWERED: list["_Read"] = []
#: What was worked out for the last pairs of gate lists (`recalled`: the canonical forms of `phase_forms`,
#: the analysis of the engine `phasepoly`), for the same reason and for as long.
_NOTES: list[tuple[Any, Any, Any, Any]] = []
_WHAT = "\x00"

#: The gate sets of the proof methods that take circuits of any width (`scouted`).
CLIFFORD, PHASE_POLYNOMIAL = "clifford", "phase-polynomial"
_PP_DIAGONAL = frozenset({"z", "s", "sdg", "t", "tdg", "p", "rz", "rzz", "gphase"})


class Profile:
    """What the proof methods for wide circuits (tableau, phase polynomial) ask of a gate list, gathered
    while the circuit is read: per gate set, the size of the proof's input or the first gate outside the set.

    ``gates`` is None when the reading stopped at the first gate that is outside every set that was asked
    for (``wanted``): nothing a proof could use lay beyond it.
    """

    def __init__(self, wanted: Sequence[str]) -> None:
        self.wanted = frozenset(wanted)
        self.n = 0
        self.gates: list[dict[str, Any]] | None = None
        self.seen = 0  # gates looked at
        self.angles = 0  # angles among them
        self.primitives = 0  # tableau primitives (Clifford form)
        self.terms = 0  # parity terms (phase-polynomial gate set)
        #: per gate set: why the circuit is outside it (with ``_WHAT`` for the name of the circuit)
        self.outside: dict[str, str] = {}

    def alive(self) -> bool:
        return any(name not in self.outside for name in self.wanted)

    def watch(self, gates: list[dict[str, Any]], start: int) -> bool:
        for gate in gates[start:]:
            self.seen += 1
            self.angles += len(gate.get("a", ()))
            if CLIFFORD not in self.outside:
                try:
                    self.primitives += len(_prove.clifford_ops(gate))
                except _prove.GateSet as exc:
                    self.outside[CLIFFORD] = f"{_WHAT} is not in Clifford form: {exc}"
            if PHASE_POLYNOMIAL not in self.outside:
                self._parity_terms(gate)
        return self.alive()

    def _parity_terms(self, gate: dict[str, Any]) -> None:
        name, controls = gate["g"], len(gate.get("c", ()))
        if (name == "x" and controls <= 1) or (name == "swap" and not controls):
            self.terms += 1
        elif name in _PP_DIAGONAL:
            factors = controls + (0 if name == "gphase" else 1)
            if factors > _prove.MAX_PRODUCT:
                self.outside[PHASE_POLYNOMIAL] = (
                    f"{_WHAT}: a diagonal gate acts on more than {_prove.MAX_PRODUCT} qubits")
            else:
                self.terms += 2**factors + (2**controls if name in ("rz", "rzz") else 0)
        else:
            shown = name if not controls else f"{name} with {controls} control(s)"
            self.outside[PHASE_POLYNOMIAL] = (
                f"{_WHAT} has the gate '{shown}', which is not in the phase-polynomial gate set (x, cx, swap and "
                "diagonal gates)")

    def why_outside(self, gate_set: str, what: str) -> str | None:
        """Why the circuit is outside ``gate_set`` (None: it is inside)."""
        reason = self.outside.get(gate_set)
        return None if reason is None else reason.replace(_WHAT, what)


class _Read:
    """One circuit object as it was read during a check: the full gate list (or why it has none) and/or the
    profile of a reading that may have stopped early."""

    def __init__(self, circuit: Any, key: tuple[Any, ...]) -> None:
        self.circuit = circuit
        self.key = key
        self.full: Any = None  # (n, gates) | Declined | None: not read to the end
        self.profile: Profile | None = None


def forget_lowered() -> None:
    del _LOWERED[:]
    del _NOTES[:]


def _read_entry(circuit: Any) -> _Read:
    """The memory entry of ``circuit`` (a new one that is not kept when nothing may be remembered)."""
    from qassert.engines import session as _checks

    key: tuple[Any, ...]
    try:
        key = (len(circuit.data), circuit.num_qubits, float(circuit.global_phase))
    except Exception:  # noqa: BLE001 - not a circuit, or symbolic: lower() says so
        key = ()
    if not _checks.checking():
        key = ()
    if key:
        for entry in _LOWERED:
            if entry.circuit is circuit and entry.key == key:
                return entry
    entry = _Read(circuit, key)
    if key:
        _LOWERED.append(entry)
        del _LOWERED[:-6]
    return entry


def lowered(circuit: Any, what: str) -> tuple[int, list[dict[str, Any]]]:
    """:func:`lower` with the default ``max_k``, remembered for the last few circuit objects (see
    ``_LOWERED``). The gate list that is returned is shared: it must not be modified."""
    entry = _read_entry(circuit)
    if entry.full is None:
        try:
            entry.full = lower(circuit, _WHAT)
        except Declined as exc:
            entry.full = exc
    if isinstance(entry.full, Declined):
        raise Declined(str(entry.full).replace(_WHAT, what))
    return entry.full


def scouted(circuit: Any, what: str, wanted: Sequence[str]) -> Profile:
    """The :class:`Profile` of ``circuit`` for the gate sets ``wanted`` (``CLIFFORD``, ``PHASE_POLYNOMIAL``).

    The circuit is read as :func:`lowered` reads it, but only as far as a proof could use it: the reading
    stops at the first gate that is outside every set in ``wanted``. So a circuit that no wide proof method
    takes costs a few gates, not a pass over all of them. Raises :class:`Declined` when the circuit has no
    gate list (and the reading got that far)."""
    entry = _read_entry(circuit)
    profile = entry.profile
    if profile is not None and (profile.gates is not None or (
            frozenset(wanted) <= profile.wanted and not profile.alive())):
        return profile
    if entry.full is None:
        profile = Profile(sorted(set(wanted) | (profile.wanted if profile is not None else set())))
        try:
            entry.full = lower(circuit, _WHAT, watch=profile.watch)
        except _Stopped:
            entry.profile = profile
            return profile
        except Declined as exc:
            entry.full = exc
        else:
            profile.n, profile.gates = entry.full
            entry.profile = profile
            return profile
    if isinstance(entry.full, Declined):
        raise Declined(str(entry.full).replace(_WHAT, what))
    profile = Profile((CLIFFORD, PHASE_POLYNOMIAL))
    profile.n, profile.gates = entry.full
    profile.watch(profile.gates, 0)
    entry.profile = profile
    return profile


def recalled(ga: Any, gb: Any, key: Any, compute: Any) -> Any:
    """``compute()`` for the pair of gate lists ``ga``, ``gb`` (the objects, not their contents), remembered
    under ``key`` while a check runs. Gate lists are shared objects only within one check (``lowered``), so
    nothing is recalled for circuits that were read again."""
    from qassert.engines import session as _checks

    for known_a, known_b, known_key, found in _NOTES:
        if known_a is ga and known_b is gb and known_key == key:
            return found
    found = compute()
    if _checks.checking():
        _NOTES.append((ga, gb, key, found))
        del _NOTES[:-6]
    return found


def phase_forms(ga: Any, gb: Any, n: int) -> tuple[Any, Any]:
    """The canonical forms (section 21.2) of two gate lists; raises :class:`_prove.GateSet` for a circuit
    outside the gate set. During a check the forms of the last pairs are remembered (the estimate of the
    engine ``phasepoly`` and its run use the same ones); they must not be modified."""
    def build() -> Any:
        try:
            return _prove.PhasePolynomial(n).apply(ga), _prove.PhasePolynomial(n).apply(gb)
        except _prove.GateSet as exc:
            return exc

    found = recalled(ga, gb, ("phase-forms", n), build)
    if isinstance(found, _prove.GateSet):
        raise found
    return found


def _pp_forms(ga: Any, gb: Any, n: int, memo: dict[str, Any]) -> tuple[Any, Any]:
    """The canonical forms of both circuits, built once per search (:class:`_prove.GateSet` is remembered too)."""
    if "pp" not in memo:
        try:
            memo["pp"] = phase_forms(ga, gb, n)
        except _prove.GateSet as exc:
            memo["pp"] = exc
    if isinstance(memo["pp"], _prove.GateSet):
        raise memo["pp"]
    return memo["pp"]


def _pp_witness_inputs(pa: Any, pb: Any, n: int) -> list[int]:
    """Basis states on which the phases of two circuits with the same linear part are likely to differ from
    the phase at ``|0...0>``. Only a search: every witness is put to the test of section 21.4.

    * the lowest bit of the parities whose coefficients differ;
    * the support of a smallest monomial with an odd coefficient in the expansion of section 21.3: on it the
      dyadic parts of the two phases differ, so this finds a witness whenever they differ at all;
    * a fixed pseudo-random sample.
    """
    import random
    from itertools import combinations

    differing = []
    residue: dict[int, Fraction] = {}
    for mask in set(pa.coef) | set(pb.coef):
        ar, ad = pa.coef.get(mask, (Fraction(0), Fraction(0)))
        br, bd = pb.coef.get(mask, (Fraction(0), Fraction(0)))
        d = (bd - ad) % 2
        if ar != br or d:
            differing.append(mask)
        if d:
            residue[mask] = d
    differing.sort()
    out = [mask & -mask for mask in differing[:64]]
    # the smallest monomial: expand degree by degree, stop at the first degree with a non-zero coefficient
    budget = 2**16
    for size in range(1, 8):
        acc: dict[int, Fraction] = {}
        for mask, d in sorted(residue.items()):
            if size > d.denominator.bit_length():  # |M| <= k_p + 1
                continue
            support = [1 << i for i in range(mask.bit_length()) if (mask >> i) & 1]
            if len(support) < size:
                continue
            budget -= math.comb(len(support), size)
            if budget < 0:
                break
            weight = d * (-2) ** (size - 1)
            for chosen in combinations(support, size):
                key = sum(chosen)
                acc[key] = (acc.get(key, Fraction(0)) + weight) % 2
        if budget < 0:
            break
        odd = sorted(key for key, value in acc.items() if value != 0)
        if odd:
            out += odd[:8]
            break
    rng = random.Random(f"qassert-phase-witness-{n}-{len(differing)}")
    union = 0
    for mask in differing[:4096]:
        union |= mask
    out += [rng.getrandbits(max(n, 1)) & union for _ in range(24)]
    return list(dict.fromkeys(x for x in out if x))


def _eq_phase_polynomial(ga: Any, gb: Any, n: int, strict: bool, measured: bool, verdict: str, tau: Fraction,
                         reasons: list[str], memo: dict[str, Any], budget: dict[str, Any] | None = None,
                         ) -> tuple[dict[str, Any], dict[str, Any]] | None:
    cap = (budget or {}).get("monomials")
    try:
        forms = _pp_forms(ga, gb, n, memo)
        info: dict[str, Any] = {}
        try:
            decided = _prove.equivalence_phase_polynomial(ga, gb, n, measured, strict, verdict, tau, None, info,
                                                          forms, cap, memo)
        except _prove.MonomialCap as exc:
            reasons.append(
                f"phase-polynomial: the comparison of the phase polynomials needs up to {exc.monomials} monomials, "
                f"above the {exc.cap} that qassert expands when the engine is not asked for by name; "
                "engine='phasepoly' runs it")
            return None
        extra = {"terms": info["terms"], "monomials": info.get("monomials", 0)}
        if phase_polynomial_work(n, extra["terms"], extra["monomials"]) > (budget or EMIT_BUDGET)["phase-polynomial"]:
            raise _prove.GateSet("the circuits are too large for qassert to build a phase-polynomial proof")
        if decided:
            return {"type": "phase-polynomial"}, extra
        if verdict == "fail" and info["linear"] and not measured:
            if "pp_inputs" not in memo:
                memo["pp_inputs"] = _pp_witness_inputs(forms[0], forms[1], n)
            inputs = memo["pp_inputs"]
            pairs = [(x, x) for x in [0] + inputs] if strict else [(0, x) for x in inputs]
            for x, y in pairs:
                if _prove.equivalence_phase_polynomial(ga, gb, n, measured, strict, verdict, tau, (x, y), None, forms):
                    witness = {"x": _cert._integer(x), "y": _cert._integer(y)}
                    return {"type": "phase-polynomial", "witness": witness}, extra
        reasons.append("phase-polynomial: the canonical forms do not prove the verdict")
    except _prove.GateSet as exc:
        reasons.append(f"phase-polynomial: {exc}")
    return None


def _eq_tableau(ga: Any, gb: Any, n: int, strict: bool, measured: bool, verdict: str, tau: Fraction,
                reasons: list[str], memo: dict[str, Any], budget: dict[str, int]
                ) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if strict and verdict == "pass":
        reasons.append("stabilizer-tableau: a tableau does not hold the global phase")
        return None
    try:
        if "tableau" not in memo:
            try:
                if equivalence_tableau_work(n, len(ga), len(gb)) > budget["stabilizer-tableau"]:
                    raise _prove.GateSet("the circuits are too large for qassert to build a tableau proof")
                memo["tableau"] = _prove.stabilizer_relation(ga, gb, n, measured)
            except _prove.GateSet as exc:
                memo["tableau"] = exc
        if isinstance(memo["tableau"], _prove.GateSet):
            raise memo["tableau"]
        if _prove.equivalence_stabilizer(ga, gb, n, measured, verdict, tau, memo["tableau"]):
            return {"type": "stabilizer-tableau"}, {}
        reasons.append("stabilizer-tableau: the tableaux do not prove the verdict")
    except _prove.GateSet as exc:
        reasons.append(f"stabilizer-tableau: {exc}")
    return None


def _eq_interval(ga: Any, gb: Any, n: int, strict: bool, measured: bool, verdict: str, tau: Fraction,
                 reasons: list[str], budget: dict[str, int]) -> tuple[dict[str, Any], dict[str, Any]] | None:
    p = PRECISION
    if measured:
        reasons.append("interval: not available for the comparison of measured circuits")
        return None
    if n > LIMIT_INTERVAL_UNITARY:
        reasons.append(f"interval: more than {LIMIT_INTERVAL_UNITARY} qubits")
        return None
    try:
        if max(_prove.epsilon(ga, n, p), _prove.epsilon(gb, n, p)) > Fraction(1, 4):
            raise _TooMuch("the circuits are too long for the precision")
        circuits = {"a": {"num_qubits": n, "gates": ga}, "b": {"num_qubits": n, "gates": gb}}
        unit = _interval_work(circuits["a"], p) + _interval_work(circuits["b"], p)
        if verdict == "pass":
            _budget("interval", unit * 2**n, budget)
            ca, cb = _columns(ga, n, p), _columns(gb, n, p)
            phase = (2**p, 0) if strict else _phase_hint(ca, cb, p)
            if _prove.equivalence_interval(ga, gb, n, phase, tau, p):
                evidence: dict[str, Any] = {"type": "interval", "precision": p}
                if not strict:
                    evidence["phase"] = [_cert._integer(phase[0]), _cert._integer(phase[1])]
                return evidence, {}
        else:
            # the witness is searched for in the fixed-point unitaries, which is the cost of a pass test;
            # checking the certificate then takes two simulations per circuit
            _budget("interval", unit * 2**n, budget)
            ca, cb = _columns(ga, n, p), _columns(gb, n, p)
            x, y, s = _find_witness(ca, cb, n, p, strict)
            if _prove.witness_interval(ga, gb, n, (x, y, s), strict, tau, p):
                return {"type": "interval", "precision": p, "witness": {"x": x, "y": y, "s": s}}, {}
        reasons.append("interval: the bounds do not prove the verdict at this tolerance")
    except (_TooMuch, _prove.GateSet) as exc:
        reasons.append(f"interval: {exc}")
    return None


def _eq_zx(ga: Any, gb: Any, n: int, strict: bool, measured: bool, verdict: str, tau: Fraction,
           reasons: list[str], memo: dict[str, Any], budget: dict[str, Any]
           ) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Evidence ``zx-rewrite`` (part III): a derivation that rewrites the diagram of "a, then the inverse of
    b" to the identity. It proves a pass up to a global phase and nothing else."""
    from qassert.core import _zxprove

    if verdict != "pass":
        reasons.append("zx-rewrite: a rewrite proof proves equivalence only (a pass)")
        return None
    if measured or strict:
        reasons.append("zx-rewrite: a rewrite proof is up to a global phase (not with the phase, not for the "
                       "comparison of measured circuits)")
        return None
    if tau < 0:
        reasons.append("zx-rewrite: the tolerance left after the angles were read is negative")
        return None
    limit = int(budget.get("zx-rewrite", EMIT_BUDGET["zx-rewrite"]))
    if "zx" not in memo or memo["zx"][0] < limit:
        try:
            memo["zx"] = (limit, _zxprove.prove(n, ga, gb, budget=limit))
        except _prove.GateSet as exc:
            memo["zx"] = (WORK_BUDGET, (None, {"reason": str(exc)}))
    steps, info = memo["zx"][1]
    if steps is None:
        more = ""
        if limit < WORK_BUDGET and "work limit" in str(info.get("reason")):
            more = f"; engine='zx' searches up to a work of {WORK_BUDGET}"
        reasons.append(f"zx-rewrite: {info.get('reason')}{more}")
        return None
    return {"type": "zx-rewrite", "steps": steps}, {"work": info["work"], "steps": len(steps),
                                                   "spiders": info["spiders"]}


def _equivalence_evidence(ga: Any, gb: Any, n: int, strict: bool, measured: bool, verdict: str, tau: Fraction,
                          reasons: list[str], methods: Sequence[str] = METHODS, budget: dict[str, int] | None = None,
                          grids: tuple[int, int] = (EMIT_GRID_FIRST, EMIT_GRID), memo: dict[str, Any] | None = None,
                          ) -> tuple[dict[str, Any], dict[str, Any]] | None:
    budget = EMIT_BUDGET if budget is None else budget
    memo = {} if memo is None else memo
    if "phase-polynomial" in methods:
        found = _eq_phase_polynomial(ga, gb, n, strict, measured, verdict, tau, reasons, memo, budget)
        if found is not None:
            return found
    if "stabilizer-tableau" in methods:
        found = _eq_tableau(ga, gb, n, strict, measured, verdict, tau, reasons, memo, budget)
        if found is not None:
            return found
    # ---- an exact identity that a handful of exact evaluations proves: the stronger statement, tried first
    symbolic_reason = None
    if "symbolic" in methods:
        if verdict != "pass":
            symbolic_reason = "symbolic: it proves exact identities only (a pass)"
        elif tau < 0:
            symbolic_reason = "symbolic: the tolerance left after the angles were read is negative"
        elif not (_has_rational(ga) or _has_rational(gb)):
            symbolic_reason = "symbolic: no angle to treat as a symbol"
        else:
            try:
                return _try_symbolic(ga, gb, n, strict, measured, grids[0])
            except _TooMuch as exc:
                symbolic_reason = f"symbolic: {exc}"
    # ---- fixed-point simulation with an error bound
    if "interval" in methods:
        found = _eq_interval(ga, gb, n, strict, measured, verdict, tau, reasons, budget)
        if found is not None:
            return found
    # ---- the same identity with a larger grid, when nothing else proved the verdict
    if symbolic_reason is not None and "evaluations" in symbolic_reason and grids[1] > grids[0]:
        try:
            return _try_symbolic(ga, gb, n, strict, measured, grids[1])
        except _TooMuch as exc:
            symbolic_reason = f"symbolic: {exc}"
    if symbolic_reason is not None:
        reasons.append(symbolic_reason)
    # ---- a derivation in the ZX calculus: exact, any width, and a search that may find nothing
    if "zx-rewrite" in methods:
        found = _eq_zx(ga, gb, n, strict, measured, verdict, tau, reasons, memo, budget)
        if found is not None:
            return found
    return None


def prove_equivalence(a: Any, b: Any, *, atol: float, up_to_global_phase: bool, measured: bool,
                      verdicts: Sequence[str] = ("pass", "fail"), methods: Sequence[str] = METHODS,
                      budget: dict[str, int] | None = None,
                      grids: tuple[int, int] = (EMIT_GRID_FIRST, EMIT_GRID)) -> Proof:
    """Search for 1.1 evidence that proves one of ``verdicts`` for ``equiv(a, b)`` (the first that is proved,
    in the order given). Raises :class:`Declined` when a circuit has no gate list; a :class:`Proof` whose
    ``verdict`` is None when no evidence of ``methods`` proves a verdict. The narrower circuit is padded with
    idle qubits, as the check does."""
    na, ga = lowered(a, "circuit a")
    nb, gb = lowered(b, "circuit b")
    n = max(na, nb)
    strict = not up_to_global_phase and not measured
    tolerance = Fraction(float(atol))
    delta = _cert.shift_bound(ga) + _cert.shift_bound(gb)
    proof = Proof("equivalence", data={
        "n": n, "ga": ga, "gb": gb, "measured": bool(measured), "up_to_global_phase": bool(up_to_global_phase),
        "tolerance": tolerance, "atol": float(atol), "delta": delta})
    memo: dict[str, Any] = {}
    with _prove.remembered_simulations():
        for verdict in verdicts:
            for scope, tau in _scopes(tolerance, delta, verdict):
                found = _equivalence_evidence(ga, gb, n, strict, measured, verdict, tau, proof.reasons, methods,
                                              budget, grids, memo)
                if found is not None:
                    proof.verdict, proof.scope = verdict, scope
                    proof.evidence, proof.extra = found
                    return proof
    return proof


def equivalence(a: Any, b: Any, *, atol: float, up_to_global_phase: bool, measured: bool, verdict: str,
                result: Any = None, sources: dict[str, Any] | None = None,
                methods: Sequence[str] = METHODS) -> dict[str, Any]:
    """A 1.1 certificate (or, with ``zx-rewrite`` among ``methods`` and no 1.1 evidence, a 1.2 one) that proves
    ``verdict`` for ``equiv(a, b)``; raises :class:`Declined` when none is found."""
    proof = prove_equivalence(a, b, atol=atol, up_to_global_phase=up_to_global_phase, measured=measured,
                              verdicts=(verdict,), methods=methods)
    return proof.certificate(sources)


# --------------------------------------------------------------------------- state


def exact_entries(target: dict[Any, Any], k: int) -> dict[int, Fraction]:
    """The non-zero entries ``{outcome: probability}`` of a target distribution on ``k`` qubits as exact
    numbers; raises :class:`Declined` when they are not exact numbers that sum to exactly 1."""
    from qassert.core import _exactcheck

    entries: dict[int, Fraction] = {}
    try:
        for key, value in target.items():
            entries[int(str(key).replace(" ", "").replace("_", ""), 2)] = _exactcheck._exact_number(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise Declined("a target probability has no exact value") from exc
    if not entries or sum(entries.values()) != 1 or any(not 0 <= v <= 1 for v in entries.values()) \
            or max(entries) >= 2**k:
        raise Declined("the target probabilities are not exact numbers that sum to exactly 1")
    return {y: q for y, q in entries.items() if q != 0}


def prove_state(circuit: Any, target: Any, *, atol: float, up_to_global_phase: bool,
                qubits: Sequence[int] | None, verdicts: Sequence[str] = ("pass", "fail"),
                methods: Sequence[str] = METHODS, budget: dict[str, int] | None = None) -> Proof:
    """Search for 1.1 evidence that proves one of ``verdicts`` for ``assert_state(circuit, target)``; see
    :func:`prove_equivalence`."""
    from qiskit import QuantumCircuit

    from qassert.core import states

    n, gates = lowered(circuit, "the circuit")
    compared = list(range(n)) if qubits is None else [int(q) for q in qubits]
    k = len(compared)
    if k < 1 or len(set(compared)) != k or any(not 0 <= q < n for q in compared):
        raise Declined("the compared qubits are not distinct qubits of the circuit")
    target_gates: list[dict[str, Any]] | None = None
    entries: dict[int, Fraction] = {}
    description: str
    if isinstance(target, str):
        name = target.strip().lower()
        try:
            named = states._named_circuit(name, k)
        except Exception as exc:  # noqa: BLE001 - reported by the check itself
            raise Declined(f"the named state '{name}' has no circuit on {k} qubit(s)") from exc
        if named is None:
            raise Declined(f"the named state '{name}' on {k} qubits has no preparing circuit in the certificate")
        _, target_gates = lower(named, "the target")
        description = f"named state '{name}'"
    elif isinstance(target, QuantumCircuit):
        width, target_gates = lowered(target, "the target circuit")
        if width != k:
            raise Declined("the target circuit does not have one qubit per compared qubit")
        description = "target circuit"
    elif isinstance(target, dict):
        entries = exact_entries(target, k)
        description = "probability dict (exact binary rationals)"
    else:
        raise Declined("a 1.1 certificate takes a named state, a target circuit or exact probabilities as target")
    is_probabilities = target_gates is None
    strict = not up_to_global_phase and k == n and not is_probabilities
    tolerance = Fraction(float(atol))
    delta = _cert.shift_bound(gates) + (0 if target_gates is None else 2 * _cert.shift_bound(target_gates))
    data: tuple[str, Any] = ("probabilities", entries) if is_probabilities else ("circuit", target_gates)
    proof = Proof("state", data={
        "n": n, "gates": gates, "compared": compared, "target_gates": target_gates, "entries": entries,
        "strict": strict, "up_to_global_phase": bool(up_to_global_phase), "description": description,
        "tolerance": tolerance, "atol": float(atol), "delta": delta})
    memo: dict[str, Any] = {}
    with _prove.remembered_simulations():
        for verdict in verdicts:
            for scope, tau in _scopes(tolerance, delta, verdict):
                evidence = _state_evidence(gates, n, compared, data, strict, verdict, tau, proof.reasons, methods,
                                           budget, memo)
                if evidence is not None:
                    proof.verdict, proof.scope, proof.evidence = verdict, scope, evidence
                    return proof
    return proof


def state(circuit: Any, target: Any, *, atol: float, up_to_global_phase: bool, qubits: Sequence[int] | None,
          verdict: str, result: Any = None, sources: dict[str, Any] | None = None) -> dict[str, Any]:
    """A 1.1 certificate that proves ``verdict`` for ``assert_state(circuit, target)``; :class:`Declined` if none."""
    proof = prove_state(circuit, target, atol=atol, up_to_global_phase=up_to_global_phase, qubits=qubits,
                        verdicts=(verdict,))
    return proof.certificate(sources)


def state_tableau_work(n: int, gates: int, target: tuple[str, Any], k: int) -> int:
    """The work of a tableau proof of a state claim (section 23)."""
    count = gates + (2 * len(target[1]) if target[0] == "circuit" else 0)
    selections = k if target[0] == "circuit" else k * len(target[1])
    long_work = 0
    if target[0] == "probabilities" and isinstance(target[1], dict):
        long_work = probabilities_work(target[1][y].denominator for y in sorted(target[1]))[0]
    return _tableau_work(count, n) + selections * 4 * n * _words(2 * n) + long_work


def _state_evidence(gates: Any, n: int, compared: list[int], data: tuple[str, Any], strict: bool, verdict: str,
                    tau: Fraction, reasons: list[str], methods: Sequence[str] = METHODS,
                    budget: dict[str, int] | None = None, memo: dict[str, Any] | None = None) -> dict[str, Any] | None:
    budget = EMIT_BUDGET if budget is None else budget
    memo = {} if memo is None else memo
    k = len(compared)
    if "stabilizer-tableau" in methods:
        if not strict:
            try:
                if "tableau" not in memo:
                    try:
                        if data[0] == "circuit":
                            _prove.Tableau(k).apply(data[1])
                        if state_tableau_work(n, len(gates), data, k) > budget["stabilizer-tableau"]:
                            raise _TooMuch("the circuit is too large for qassert to build a tableau proof")
                        memo["tableau"] = _prove.stabilizer_state_values(gates, n, n, compared, data)
                    except (_prove.GateSet, _TooMuch) as exc:
                        memo["tableau"] = exc
                if isinstance(memo["tableau"], Exception):
                    raise memo["tableau"]
                if _prove.state_stabilizer(gates, n, n, compared, data, verdict, tau, memo["tableau"]):
                    return {"type": "stabilizer-tableau"}
                reasons.append("stabilizer-tableau: the tableau does not prove the verdict")
            except (_prove.GateSet, _TooMuch) as exc:
                reasons.append(f"stabilizer-tableau: {exc}")
        else:
            reasons.append("stabilizer-tableau: a tableau does not hold the global phase")
    if "interval" not in methods:
        return None
    p = PRECISION
    if n > LIMIT_INTERVAL_STATE:
        reasons.append(f"interval: more than {LIMIT_INTERVAL_STATE} qubits")
        return None
    try:
        work = _interval_work({"num_qubits": n, "gates": gates}, p)
        if data[0] == "circuit":
            work += _interval_work({"num_qubits": k, "gates": data[1]}, p)
        _budget("interval", work, budget)
        if _prove.epsilon(gates, n, p) > Fraction(1, 4) or (
                data[0] == "circuit" and _prove.epsilon(data[1], k, p) > Fraction(1, 4)):
            raise _TooMuch("the circuit is too long for the precision")
        if _prove.state_interval(gates, n, n, compared, data, strict, verdict, tau, p):
            return {"type": "interval", "precision": p}
        reasons.append("interval: the bounds do not prove the verdict at this tolerance")
    except (_TooMuch, _prove.GateSet) as exc:
        reasons.append(f"interval: {exc}")
    return None


# --------------------------------------------------------------------------- the source text of a 1.0 certificate


def _dropped_wires(certificate: dict[str, Any]) -> tuple[int, list[int]] | None:
    """``(full width, original qubit of every wire)`` when the exact engine left idle qubits out of an
    equivalence certificate (``context.lowering``), else None."""
    lowering = (certificate.get("context") or {}).get("lowering") or {}
    claim = certificate["claim"]
    if claim.get("type") != "equivalence" or not lowering.get("idle_qubits_skipped"):
        return None
    full, wires = lowering.get("num_qubits_compared"), lowering.get("wire_to_original_qubit")
    n = certificate["circuits"][claim["a"]]["num_qubits"]
    if (not isinstance(full, int) or isinstance(full, bool) or not isinstance(wires, list) or len(wires) != n
            or any(not isinstance(q, int) or isinstance(q, bool) for q in wires)
            or any(x >= y for x, y in zip(wires, wires[1:])) or (wires and not 0 <= wires[0] <= wires[-1] < full)
            or full <= n or full > 64):
        return None
    return full, [int(q) for q in wires]


def widen(certificate: dict[str, Any]) -> dict[str, Any] | None:
    """The version 1.0 equivalence ``certificate`` on the full register of the caller's circuits, when the exact
    engine compared them on the wires they touch only (section 24, *idle wires*); None when no wires were
    dropped or the wider certificate is beyond the limits of section 11.

    ``U (x) 1`` on the idle wires is proportional to ``V (x) 1`` with the same factor, row by row with the same
    factors, and a witness on the touched wires (idle wires in ``|0>``) has the same overlap, so the evidence
    carries over: a ``phase`` power unchanged, ``row_phases`` by the row's bits on the touched wires, a witness
    with its bits moved to the original qubits.
    """
    found = _dropped_wires(certificate)
    if found is None:
        return None
    full, wires = found

    def spread(index: int) -> int:
        return sum(((index >> j) & 1) << q for j, q in enumerate(wires))

    def gather(index: int) -> int:
        return sum(((index >> q) & 1) << j for j, q in enumerate(wires))

    circuits = {}
    for name, circuit in certificate["circuits"].items():
        gates = []
        for gate in circuit["gates"]:
            moved = dict(gate)
            moved["q"] = [wires[q] for q in gate["q"]]
            if "c" in gate:
                moved["c"] = sorted([wires[q], value] for q, value in gate["c"])
            gates.append(moved)
        circuits[name] = {"num_qubits": full, "gates": gates,
                          "sha256": _cert.sha256({"gates": gates, "num_qubits": full})}
        if "source" in circuit:
            circuits[name]["source"] = circuit["source"]
    evidence = dict(certificate["evidence"])
    if evidence["type"] == "row_phases":
        if full > _cert.LIMIT_UNITARY_QUBITS:
            return None
        evidence["powers"] = [evidence["powers"][gather(row)] for row in range(2**full)]
    elif evidence["type"] == "witness":
        evidence["x"], evidence["y"] = spread(int(evidence["x"])), spread(int(evidence["y"]))
    elif evidence["type"] != "phase":
        return None
    out = {key: value for key, value in certificate.items() if key != "sha256"}
    out["circuits"] = circuits
    out["evidence"] = evidence
    context = dict(out.get("context") or {})
    lowering = {key: value for key, value in (context.get("lowering") or {}).items()
                if key not in ("idle_qubits_skipped", "wire_to_original_qubit")}
    lowering["idle_qubits_kept"] = full - len(wires)
    context["lowering"] = lowering
    out["context"] = _cert._plain(context)
    out["sha256"] = _cert.sha256(out)
    try:
        _cert.check_limits(out)
    except _cert.NoCertificate:
        return None
    return out


def link_sources(certificate: dict[str, Any], sources: dict[str, Any] | None = None,
                 fallback: Any = None) -> dict[str, Any]:
    """``certificate`` (version 1.0, from the exact engine) with the program text of every circuit that has
    one, as a version 1.1 certificate; unchanged when no circuit has a program in the profile.

    An equivalence certificate from which the exact engine left idle qubits out is first put back on the full
    register (:func:`widen`), so that the caller's program can be its source. If that is beyond the limits,
    ``fallback()`` (a version 1.1 certificate for the circuits as given, or ``Declined``) is used when it
    succeeds; else the narrow certificate is kept and ``context.sources`` says so.
    """
    sources = sources or {}
    narrowed = _dropped_wires(certificate) is not None
    if narrowed:
        wider = widen(certificate)
        if wider is not None:
            certificate, narrowed = wider, False
        elif fallback is not None:
            try:
                return fallback()
            except Declined:
                pass
    max_k = int(certificate["angle_rule"]["max_k"])
    circuits = {}
    linked = False
    missing: dict[str, str] = {}
    for name, circuit in certificate["circuits"].items():
        source, why = _link_attempt(circuit["num_qubits"], circuit["gates"], sources.get(name), max_k)
        circuits[name] = dict(circuit)
        if source is not None:
            circuits[name]["source"] = source
            linked = True
        else:
            missing[name] = f"no program text: {why}"
    if not linked:
        return not_linked(certificate, missing)
    out = {key: value for key, value in certificate.items() if key != "sha256"}
    out["qucert_version"] = QUCERT_VERSION
    out["requires"] = _requires(circuits)
    out["circuits"] = circuits
    context = dict(out.get("context") or {})
    context["sources"] = _source_notes(circuits, sources)
    if narrowed:
        for name, circuit in circuits.items():
            if "text" in circuit.get("source", {}):
                context["sources"][name] = (
                    "the program text was written by qassert from the circuit the exact engine compared: the qubits "
                    "that are idle in both circuits were left out (context.lowering.wire_to_original_qubit), so it "
                    "has fewer qubits than the circuit that was given; it is not the bytes of a file the user wrote")
    out["context"] = _cert._plain(context)
    ordered = {key: out[key] for key in ("qucert_version", "requires", "generator", "angle_rule", "ring_order",
                                         "circuits", "claim", "evidence", "context") if key in out}
    ordered["sha256"] = _cert.sha256(ordered)
    try:
        _cert.check_limits(ordered)
    except _cert.NoCertificate as exc:
        return not_linked(certificate, {
            name: f"no program text: with it the certificate would be beyond the limits of section 11 ({exc})"
            for name in certificate["circuits"]})
    return ordered


def not_linked(certificate: dict[str, Any], reasons: dict[str, str]) -> dict[str, Any]:
    """``certificate`` (version 1.0, unchanged apart from ``context``) with ``context.sources`` saying, for each
    circuit, why it carries no program text. The checker ignores ``context``; ``sha256`` is recomputed."""
    out = {key: value for key, value in certificate.items() if key != "sha256"}
    context = dict(out.get("context") or {})
    context["sources"] = {str(name): str(reason)[:2000] for name, reason in reasons.items()}
    out["context"] = _cert._plain(context)
    out["sha256"] = _cert.sha256(out)
    return out
