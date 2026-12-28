"""A reference checker for certificates with evidence ``zx-rewrite`` (qucert 1.2 and 1.3).

``check(certificate)`` re-decides a certificate from its JSON value alone, by
``docs/certificates.md``: the reading of the file (the rules of section 2 on
numbers and keys, before anything else), the file rules of sections 2 to 5 and 16, the hashes,
``requires``, the source text (section 22), and then part III: the diagram of
"circuit ``a``, then the inverse of circuit ``b``" is built by the translation
of section 31 and the derivation is replayed step by step (sections 32, 33;
in a file of version 1.3 with the rule ``pp`` of part IV, sections 39 to 41).
It returns what a checker returns: ``valid``, ``invalid`` or ``unsupported``,
with the reason code.

It exists for qassert's own tests and for the self-check before a certificate
is handed out. It is **not** the independent checker: it shares the diagram
code (:mod:`qassert.core._zx`) with the prover, so a mistake there would be
made twice. The independent checker is the separate package ``qucert``,
written from the specification.

It replays rewrite proofs and nothing else. A file is taken through every
check that comes before the claim (structure, hashes, circuits, ``requires``,
angles, ring order, source texts), in the order the specification fixes, and
gets the result those checks give; a file that passes them and has evidence of
another type of parts I and II is ``unsupported`` (``evidence_type``) here,
although a full checker decides it.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from qassert import certificate as _cert
from qassert.core import _certsource as _source
from qassert.core import _zx

__all__ = ["Result", "check", "check_bytes"]

_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}\Z")
_HEX64 = re.compile(r"[0-9a-f]{64}\Z")
_HEX16 = re.compile(r"[0-9a-f]{16}\Z")
_INT = re.compile(r"-?[1-9][0-9]*\Z")
_VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\Z")
_TOP = {"qucert_version", "generator", "angle_rule", "ring_order", "circuits", "claim", "evidence", "context",
        "sha256", "requires"}
#: The features of `requires`, by the minor version that has them (16.1, 29.1, 39.1).
_FEATURES = {1: ("rational-angles", "source-text", "wide")}
_FEATURES[2] = _FEATURES[1] + ("zx-rewrite",)
_FEATURES[3] = _FEATURES[2] + ("zx-pp",)
_CLAIM = {"type", "verdict", "scope", "atol", "a", "b", "compare", "up_to_global_phase"}
_SAFE = 2**53


@dataclass
class Result:
    """What a checker returns: ``status`` is ``valid``, ``invalid`` or ``unsupported``; ``reason`` the code."""

    status: str
    reason: str | None = None
    message: str = ""
    report: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.status == "valid"


class _Stop(Exception):
    def __init__(self, status: str, reason: str, message: str) -> None:
        super().__init__(message)
        self.status, self.reason, self.message = status, reason, message


def _bad(message: str, reason: str = "malformed") -> _Stop:
    return _Stop("invalid", reason, message)


def _beyond(reason: str, message: str) -> _Stop:
    return _Stop("unsupported", reason, message)


# --------------------------------------------------------------------------- numbers (section 3)


def _small(value: Any, low: int, high: int, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise _bad(f"{what} is not an integer from {low} to {high}")
    return value


def _integer(value: Any, what: str) -> int:
    if isinstance(value, bool):
        raise _bad(f"{what} is not an Integer")
    if isinstance(value, int):
        if abs(value) >= _SAFE:
            raise _bad(f"{what}: an integer of 2^53 or more is written as a string")
        return value
    if not isinstance(value, str) or len(value) > 5000 or not _INT.match(value):
        raise _bad(f"{what} is not an Integer")
    number = _cert.integer_value(value)
    if abs(number) < _SAFE:
        raise _bad(f"{what}: an integer below 2^53 is not written as a string")
    return number


def _rational(value: Any, what: str) -> Fraction:
    if not isinstance(value, list) or len(value) != 2:
        raise _bad(f"{what} is not a Rational")
    num, den = _integer(value[0], what), _integer(value[1], what)
    if den <= 0:
        raise _bad(f"{what}: the denominator is not positive")
    out = Fraction(num, den)
    if out.denominator != den:
        raise _bad(f"{what} is not in lowest terms")
    return out


def _float(value: Any, what: str) -> Fraction:
    if not isinstance(value, str) or not _HEX16.match(value):
        raise _bad(f"{what} is not a Float64")
    if (int(value, 16) >> 52) & 0x7FF == 0x7FF:
        raise _bad(f"{what} is an infinity or a NaN")
    return _cert.float_value(value)


# --------------------------------------------------------------------------- circuits (sections 4, 5, 16.3)

_TARGETS, _ANGLES = _zx._TARGETS, _zx._ANGLES
#: Evidence types of parts I and II. This checker does not replay them: ``unsupported`` (``evidence_type``).
_OTHER_EVIDENCE = {0: ("recompute", "phase", "row_phases", "witness")}
_OTHER_EVIDENCE[1] = _OTHER_EVIDENCE[0] + ("interval", "symbolic", "stabilizer-tableau", "phase-polynomial")


def _members(obj: Any, what: str, required: tuple[str, ...], optional: tuple[str, ...] = ()) -> None:
    """Sections 2 and 12: an object; a member the document does not define is ``unsupported``
    (``unknown_member``), and only then a missing one ``malformed``."""
    if not isinstance(obj, dict):
        raise _bad(f"{what} is not an object")
    for key in obj:
        if key not in required and key not in optional:
            raise _beyond("unknown_member", f"{what}: unknown member {str(key)[:40]!r}")
    for key in required:
        if key not in obj:
            raise _bad(f"{what}: the member '{key}' is missing")


def _rad(angle: Any, what: str) -> None:
    """An angle in radians (16.3)."""
    _members(angle, what, ("rad",), ("f",))
    r = _rational(angle["rad"], what)
    den = r.denominator
    if abs(r) >= 2**32 or den & (den - 1) or den > 2**1100:
        raise _bad(f"{what}: not a dyadic rational below 2^32 with a denominator of at most 2^1100")
    if "f" in angle and _float(angle["f"], what) != r:
        raise _bad(f"{what}: the float is not the angle")


def _grid(angle: Any, what: str) -> None:
    """The form of an angle ``[m, k]`` or ``[m, k, f]`` (section 4); the angle rule is tested later."""
    if not isinstance(angle, list) or len(angle) not in (2, 3):
        raise _bad(f"{what} is not an angle")
    m = _integer(angle[0], what)
    if abs(m) >= 2**63:
        raise _bad(f"{what}: |m| is not below 2^63")
    k = _small(angle[1], 0, 24, f"{what}: k")
    if k != 0 and m % 2 == 0:
        raise _bad(f"{what} is not in lowest terms")
    if len(angle) == 3:
        _float(angle[2], what)


def _angle_rule(angle: list[Any], max_k: int, gphase: bool, what: str) -> None:
    """Section 5 for an angle ``[m, k, f]`` whose form is already checked."""
    import math
    import struct

    m, k = _cert.integer_value(angle[0]) if isinstance(angle[0], str) else angle[0], angle[1]
    x = _cert.float_value(angle[2])
    if k > max_k:
        raise _bad(f"{what}: k is above max_k", "angle_rule")
    if x == 0:
        if m != 0:
            raise _bad(f"{what}: a zero float read as a non-zero angle", "angle_rule")
        return
    low, high = _cert._pi_bounds()
    size = abs(struct.unpack(">d", bytes.fromhex(angle[2]))[0])
    tol = Fraction(8 * math.ulp(max(size, 2 * math.pi) if gphase else size))
    grid = Fraction(m, 2**k)
    shift = max(abs(x - low * grid), abs(x - high * grid))
    if not (low / 2**max_k >= 2**20 * tol and shift <= tol and (m != 0 or gphase)):
        raise _bad(f"{what} does not satisfy the angle rule", "angle_rule")


def _gate(gate: Any, n: int, part2: bool, what: str) -> None:
    _members(gate, what, ("g", "q"), ("c", "a"))
    name = gate["g"]
    if not isinstance(name, str):
        raise _bad(f"{what} has no name")
    if name not in _TARGETS:
        raise _beyond("unknown_gate", f"{what}: unknown gate {name[:40]!r}")
    q = gate["q"]
    if not isinstance(q, list) or len(q) != _TARGETS[name]:
        raise _bad(f"{what}: wrong number of target qubits")
    used = [_small(x, 0, n - 1, f"{what}: a qubit") for x in q]
    if len(set(used)) != len(used):
        raise _bad(f"{what}: the qubits are not distinct")
    if "c" in gate:
        c = gate["c"]
        if not isinstance(c, list) or not c:
            raise _bad(f"{what}: 'c' is absent when there is no control")
        last = -1
        for entry in c:
            if not isinstance(entry, list) or len(entry) != 2:
                raise _bad(f"{what}: a control is [qubit, value]")
            qubit = _small(entry[0], 0, n - 1, f"{what}: a control qubit")
            _small(entry[1], 0, 1, f"{what}: a control value")
            if qubit <= last or qubit in used:
                raise _bad(f"{what}: the controls are not sorted, distinct and different from the targets")
            last = qubit
    count = _ANGLES.get(name, 0)
    if count == 0:
        if "a" in gate:
            raise _bad(f"{what}: a gate without angles has no 'a'")
        return
    a = gate.get("a")
    if not isinstance(a, list) or len(a) != count:
        raise _bad(f"{what}: wrong number of angles")
    for angle in a:  # the angles in radians first, then the others: an unknown member before a wrong form
        if part2 and isinstance(angle, dict):
            _rad(angle, what)
    for angle in a:
        if not (part2 and isinstance(angle, dict)):
            _grid(angle, what)


def _circuit(name: str, circuit: dict[str, Any], minor: int) -> None:
    """Section 4 for one circuit, whose hash is already verified."""
    what = f"circuit '{name}'"
    part2 = minor >= 1
    _members(circuit, what, ("num_qubits", "gates", "sha256"), ("source",))
    n = _small(circuit["num_qubits"], 0, 16384 if part2 else 64, f"{what}: num_qubits")
    gates = circuit["gates"]
    if not isinstance(gates, list):
        raise _bad(f"{what} has no gate list")
    if len(gates) > _cert.LIMIT_GATES:
        raise _beyond("resource_limit", f"{what} has more than 2^20 gates")
    if "source" in circuit:
        source = circuit["source"]
        _members(source, f"{what}: source", ("format", "sha256", "size"), ("name", "text") if part2 else ("name",))
        if not isinstance(source["sha256"], str) or not _HEX64.match(source["sha256"]):
            raise _bad(f"{what}: the sha256 of the source is not 64 hex digits")
        _small(source["size"], 0, 2**53, f"{what}: the size of the source")
        for key in ("format", "name", "text"):
            if key in source and not isinstance(source[key], str):
                raise _bad(f"{what}: source.{key} is not a string")
        if "text" in source and source["format"] != _source.FORMAT:
            raise _bad(f"{what}: a source text needs the format {_source.FORMAT}")
    for i, gate in enumerate(gates):
        _gate(gate, n, part2, f"{what}, gate {i}")


def _text(name: str, circuit: dict[str, Any], max_k: int) -> None:
    """Section 22 for a circuit with a source text."""
    what = f"circuit '{name}'"
    source = circuit["source"]
    try:
        data = source["text"].encode("utf-8")
    except UnicodeEncodeError:
        raise _bad(f"{what}: the source text is not valid Unicode") from None
    if hashlib.sha256(data).hexdigest() != source["sha256"] or len(data) != source["size"]:
        raise _bad(f"{what}: the hash or size of the source text differs", "source_mismatch")
    try:
        lowered = _source.lower(source["text"], max_k)
    except _source.OutOfProfile as exc:
        raise _bad(f"{what}: {exc}", "source_profile") from exc
    if lowered[0] != circuit["num_qubits"] or _cert.canonical(lowered[1]) != _cert.canonical(circuit["gates"]):
        raise _bad(f"{what} is not the lowering of its source text", "source_mismatch")


# --------------------------------------------------------------------------- the certificate


def _decide(cert: Any, budget: int, report: dict[str, Any]) -> None:
    """The check of a value that was read (:func:`_read`: the number and key rules of section 2 come first,
    with the parse), in the order of sections 10, 16.1, 29.1 and 39.1: version; the names of the top-level members and
    of the features; the top-level structure; the hashes; the angle rule; the circuits; ``requires``; the
    angles read from floats; the ring order; the source texts; and only then the claim and the evidence."""
    if not isinstance(cert, dict):
        raise _bad("a certificate is a JSON object")
    version = cert.get("qucert_version")
    if not isinstance(version, str) or not _VERSION.match(version):
        raise _bad("qucert_version must be a string '<major>.<minor>'")
    major, minor = (int(part) for part in version.split("."))
    if major != 1:
        raise _beyond("version", f"major version {major}")
    # ---- member names and features (16.1, 29.1), before anything else is validated
    required = ("qucert_version", "angle_rule", "ring_order", "circuits", "claim", "evidence", "sha256")
    requires: Any = []
    if minor >= 1:
        for key in cert:
            if key not in _TOP:
                raise _beyond("unknown_member", f"unknown member {str(key)[:40]!r}")
        requires = cert.get("requires")
        known = _FEATURES[min(minor, 3)]
        if isinstance(requires, list):
            for feature in requires:
                if isinstance(feature, str) and feature not in known:
                    raise _beyond("feature", f"unknown feature {feature[:40]!r} in requires")
        _members(cert, "the certificate", required + ("requires",), ("generator", "context"))
        if (not isinstance(requires, list) or not all(isinstance(f, str) for f in requires)
                or any(x >= y for x, y in zip(requires, requires[1:]))):
            raise _bad("requires must be a sorted list of feature names without repeats")
        report["requires"] = list(requires)
    else:  # part I alone: `requires` is not a member it defines
        _members(cert, "the certificate", required, ("generator", "context"))
    # ---- the top-level structure (section 2)
    if "generator" in cert:
        generator = cert["generator"]
        if (not isinstance(generator, dict) or not isinstance(generator.get("name"), str)
                or not isinstance(generator.get("version"), str)):
            raise _bad("generator has string members name and version")
    if "context" in cert and not isinstance(cert["context"], dict):
        raise _bad("context is an object")
    circuits = cert["circuits"]
    if not isinstance(circuits, dict) or not 1 <= len(circuits) <= 2:
        raise _bad("circuits is an object with one or two named circuits")
    for name, circuit in circuits.items():
        if not _NAME.match(name):
            raise _bad("a circuit name is of the form [a-z][a-z0-9_]{0,31}")
        if not isinstance(circuit, dict):
            raise _bad(f"circuit '{name}' is not an object")
    # ---- the hashes (section 2)
    if not isinstance(cert["sha256"], str) or not _HEX64.match(cert["sha256"]):
        raise _bad("sha256 is not 64 hex digits")
    if _cert.sha256({k: v for k, v in cert.items() if k != "sha256"}) != cert["sha256"]:
        raise _bad("the hash of the certificate differs", "hash_mismatch")
    for name, circuit in circuits.items():
        for key in ("sha256", "gates", "num_qubits"):
            if key not in circuit:
                raise _bad(f"circuit '{name}': the member '{key}' is missing")
        if not isinstance(circuit["sha256"], str) or not _HEX64.match(circuit["sha256"]):
            raise _bad(f"circuit '{name}': sha256 is not 64 hex digits")
        if _cert.sha256({"gates": circuit["gates"], "num_qubits": circuit["num_qubits"]}) != circuit["sha256"]:
            raise _bad(f"the hash of circuit '{name}' differs", "hash_mismatch")
    # ---- the angle rule (sections 2 and 5)
    rule = cert["angle_rule"]
    if not isinstance(rule, dict) or not isinstance(rule.get("name"), str):
        raise _bad("angle_rule is an object with a name")
    if rule["name"] != _cert.ANGLE_RULE_NAME:
        raise _beyond("angle_rule_name", f"angle rule {rule['name'][:40]!r}")
    _members(rule, "angle_rule", ("name", "max_k"))
    max_k = _small(rule["max_k"], 0, 24, "max_k")
    # ---- the circuits (sections 4, 16.3, 16.4), then `requires` (16.1, 29.1)
    for name, circuit in circuits.items():
        _circuit(name, circuit, minor)
    evidence = cert["evidence"]
    kind = evidence.get("type") if isinstance(evidence, dict) else None
    if minor >= 1:
        used = set()
        for circuit in circuits.values():
            if any(isinstance(angle, dict) for gate in circuit["gates"] for angle in gate.get("a", ())):
                used.add("rational-angles")
            if "text" in circuit.get("source", ()):
                used.add("source-text")
            if circuit["num_qubits"] > 64:
                used.add("wide")
        if minor >= 2 and isinstance(kind, str) and kind == "zx-rewrite":
            used.add("zx-rewrite")
        if minor >= 3 and _zx.uses_pp(evidence):
            used.add("zx-pp")
        if sorted(used) != requires:
            raise _bad("requires must list exactly the features the file uses")
    # ---- the angles read from floats (section 5), the ring order (section 6), the source texts (section 22)
    for name, circuit in circuits.items():
        for i, gate in enumerate(circuit["gates"]):
            for angle in gate.get("a", ()):
                if isinstance(angle, list) and len(angle) == 3:
                    _angle_rule(angle, max_k, gate["g"] == "gphase", f"circuit '{name}', gate {i}")
    declared = cert["ring_order"]
    if isinstance(declared, bool) or not isinstance(declared, int):
        raise _bad("ring_order is not an integer")
    order = _cert.ring_order(*[c["gates"] for c in circuits.values()])
    if declared != order:
        raise _bad(f"ring_order is not the derived {order}", "ring_order")
    for name, circuit in circuits.items():
        if "text" in circuit.get("source", ()):
            _text(name, circuit, max_k)
    # ---- the claim and the evidence (sections 8.2, 16.2, 29 and 33)
    report["work"] = 0
    claim = cert["claim"]
    if minor < 2 or not isinstance(kind, str) or kind != "zx-rewrite":
        _not_ours(claim, evidence, kind, minor)
    _members(evidence, "evidence", ("type",), ("steps",))
    if not isinstance(claim, dict) or not isinstance(claim.get("type"), str):
        raise _bad("claim is an object with a type")
    if claim["type"] not in ("state", "equivalence"):
        raise _beyond("claim_type", f"claim type {claim['type'][:40]!r}")
    if claim["type"] == "state":
        raise _bad("evidence zx-rewrite does not go with a state claim")
    _members(claim, "claim", tuple(sorted(_CLAIM)))
    if (claim["verdict"] not in ("pass", "fail") or not isinstance(claim["verdict"], str)
            or not isinstance(claim["scope"], str) or claim["scope"] not in ("interpreted", "float")):
        raise _bad("the claim is not an equivalence claim of section 8.2")
    atol = _rational(claim["atol"], "atol")
    if atol < 0:
        raise _bad("atol is negative")
    if (not isinstance(claim["a"], str) or not isinstance(claim["b"], str) or claim["a"] == claim["b"]
            or set(circuits) != {claim["a"], claim["b"]}):
        raise _bad("a and b name the two circuits of the file")
    a, b = circuits[claim["a"]], circuits[claim["b"]]
    n = a["num_qubits"]
    if b["num_qubits"] != n:
        raise _bad("the circuits do not have the same width")
    if (not isinstance(claim["compare"], str) or claim["compare"] not in ("unitary", "measured")
            or (claim["up_to_global_phase"] is not True and claim["up_to_global_phase"] is not False)):
        raise _bad("the claim is not an equivalence claim of section 8.2")
    if claim["verdict"] != "pass" or claim["compare"] != "unitary" or claim["up_to_global_phase"] is not True:
        raise _bad("evidence zx-rewrite proves a pass of compare 'unitary' up to a global phase and nothing else")
    delta = _cert.shift_bound(a["gates"]) + _cert.shift_bound(b["gates"])
    tau = atol if claim["scope"] == "interpreted" else atol - delta
    report.update({"scope": claim["scope"], "delta": delta, "tau": tau, "num_qubits": n})
    # ---- the derivation (section 33)
    try:
        if "steps" not in evidence:
            raise _zx.Malformed("the evidence has no steps")
        rules = _zx.RULES if minor >= 3 else _zx.RULES_1_2  # the rule `pp` is of format 1.3 (section 41)
        _zx.check_steps(evidence["steps"], rules)
        report["steps"] = len(evidence["steps"])
        if tau < 0:
            raise _bad("the tolerance left after the angles were read is negative", "not_proven")
        identity, diagram = _zx.replay(n, a["gates"], b["gates"], evidence["steps"], budget, rules)
    except _zx.Malformed as exc:
        raise _bad(str(exc)) from exc
    except _zx.UnknownRule as exc:
        raise _beyond("rewrite_rule", str(exc)) from exc
    except _zx.GateSet as exc:
        raise _bad(str(exc), "gate_set") from exc
    except _zx.BadStep as exc:
        report.update({"failed_step": exc.index, "work": exc.work})
        raise _bad(f"step {exc.index}: {exc}", "rewrite_step") from exc
    except _zx.Over as exc:
        if exc.index is not None:
            report["failed_step"] = exc.index
        if exc.work is not None:
            report["work"] = exc.work
        raise _beyond("resource_limit", str(exc)) from exc
    report["work"] = diagram.work
    if not identity:
        raise _bad(f"the derivation ends in a diagram with {len(diagram.phase)} spider(s) that is not the identity",
                   "not_proven")


def _not_ours(claim: Any, evidence: Any, kind: Any, minor: int) -> None:
    """The file has no rewrite proof that part III defines for it. An evidence type of part I or II (for the
    minor version of the file) is one this checker does not replay; any other type is unknown to the
    version, and is answered as section 8 answers it: the claim's own form first."""
    if isinstance(kind, str) and kind in _OTHER_EVIDENCE[min(minor, 1)]:
        raise _beyond("evidence_type", "this checker replays rewrite proofs only; the independent checker qucert "
                      "checks every evidence type")
    if not isinstance(claim, dict) or not isinstance(claim.get("type"), str):
        raise _bad("claim is an object with a type")
    if claim["type"] == "state":
        _members(claim, "claim", ("type", "verdict", "scope", "atol", "circuit", "logical_qubits", "qubits",
                                  "up_to_global_phase", "target"))
    elif claim["type"] == "equivalence":
        _members(claim, "claim", tuple(sorted(_CLAIM)))
    else:
        raise _beyond("claim_type", f"claim type {claim['type'][:40]!r}")
    if not isinstance(evidence, dict) or not isinstance(kind, str):
        raise _bad("evidence is an object with a type")
    raise _beyond("evidence_type", f"evidence type {kind[:40]!r} in a file of version 1.{minor}")


def _read(value: Any) -> None:
    """The reading of the file (sections 2 and 10, "parse"; 16.1): the general rules of section 2 on numbers
    and keys hold for the whole JSON value, `context` included, and are decided before the version or any
    member is looked at. A number that is not an integer ``v`` with ``|v| < 2^53`` (for a parsed value: a
    float, or a larger integer) and a key that is not ASCII are ``malformed`` whatever else the file has."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, bool) or item is None or isinstance(item, str):
            continue
        if isinstance(item, int):
            if abs(item) >= _SAFE:
                raise _bad("a JSON number of 2^53 or more (section 2); larger integers are strings")
        elif isinstance(item, float):
            raise _bad("a JSON number that is not an integer without fraction or exponent (section 2)")
        elif isinstance(item, dict):
            for key in item:
                if not isinstance(key, str) or not key.isascii():
                    raise _bad("an object key that is not ASCII (section 2)")
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)


def check(certificate: Any, *, budget: int = _zx.WORK_BUDGET) -> Result:
    """Check a certificate given as a parsed JSON value."""
    report: dict[str, Any] = {}
    try:
        if _cert._depth(certificate) > _cert.LIMIT_DEPTH:
            raise _bad("the certificate is nested deeper than 32")
        _read(certificate)
        _decide(certificate, budget, report)
    except _Stop as stop:
        return Result(stop.status, stop.reason, stop.message, report)
    except RecursionError:
        return Result("invalid", "malformed", "the certificate is nested too deeply", report)
    except MemoryError:  # section 10: an internal error is `unsupported`, never `valid`
        return Result("unsupported", "internal_error", "out of memory", report)
    return Result("valid", None, "the derivation rewrites the diagram of 'a, then the inverse of b' to the "
                  "identity: the circuits are equal up to a global phase", report)


def _no_float(text: str) -> Any:
    raise ValueError(f"a float: {text[:40]}")


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key[:40]!r}")
        out[key] = value
    return out


def check_bytes(data: bytes, *, budget: int = _zx.WORK_BUDGET) -> Result:
    """Check the bytes of a certificate file (section 2: UTF-8 without a byte-order mark, no floats, no
    duplicate keys; section 11: at most 64 MiB)."""
    if len(data) > _cert.LIMIT_FILE_BYTES:
        return Result("unsupported", "resource_limit", "the file is larger than 64 MiB")
    try:
        if data.startswith(b"\xef\xbb\xbf"):
            raise ValueError("a byte-order mark")
        value = json.loads(data.decode("utf-8"), parse_float=_no_float, parse_constant=_no_float,
                           object_pairs_hook=_pairs)
    except (ValueError, RecursionError) as exc:
        return Result("invalid", "malformed", f"not a certificate file: {exc}")
    return check(value, budget=budget)
