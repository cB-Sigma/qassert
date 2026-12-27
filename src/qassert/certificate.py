"""Proof certificates (``qucert`` format, version 1.0) for verdicts of confidence ``proven``.

The format and the procedure of an independent checker are specified in
``docs/certificates.md``; this module writes certificates and nothing else. It
does **not** check them: the point of a certificate is that a separate,
small program (the ``qucert`` checker: integers, JSON and SHA-256 only)
re-derives the verdict without trusting qassert.

What a certificate is made from

* the gate lists the exact engine compiled and simulated
  (``ExactArray.lowering``, written by :mod:`qassert.core._exactsim` next to
  the matrices it applies: native gate names, controls with their values,
  every angle as ``[m, k, float64 bits]``);
* the claim: the criterion that :mod:`qassert.core._exactcheck` decided, with
  ``atol`` as the exact rational the float is;
* the evidence a checker needs besides the claim: nothing for a state check,
  the phase ``zeta_N^j`` for an equivalence, a witness state for a
  non-equivalence.

Use (all front ends end up here)::

    result = qassert.assert_state(qc, "bell", engine="exact", certificate=True)
    result.certificate                      # the certificate (a dict), or None
    result.details["certificate"]           # {"emitted": True, "sha256": ..., "scope": ...}
                                            # or {"emitted": False, "reason": ...}
    qassert.equiv(a, b, engine="exact", certificate="proof.json")   # also written to that file

``certificate=`` accepts ``True``, a path, or a :class:`Request` (path plus
the hashes of the source files the circuits were read from, see
:func:`source_info`). A certificate is only ever emitted for a result whose
confidence is ``proven``; any other result says why there is none.
"""

from __future__ import annotations

import cmath
import hashlib
import json
import math
import os
import secrets
import struct
from dataclasses import dataclass, field
from fractions import Fraction
from math import lcm
from typing import Any, Sequence

from qassert._version import __version__

__all__ = [
    "QUCERT_VERSION",
    "ANGLE_RULE_NAME",
    "NoCertificate",
    "Request",
    "canonical",
    "check_limits",
    "dumps",
    "estimated_work",
    "integer_value",
    "ring_order",
    "sha256",
    "shift_bound",
    "source_info",
    "write",
]

QUCERT_VERSION = "1.0"
ANGLE_RULE_NAME = "ulp8-grid20"

#: Per gate with angles: how each angle enters ("f" full, "h" half), in the order of section 4.
ANGLE_KINDS: dict[str, str] = {
    "p": "f", "rz": "h", "rx": "h", "ry": "h", "rzz": "h", "r": "hf", "u": "hff", "gphase": "f",
}
#: Gates without angles, with their number of targets.
PLAIN_GATES: dict[str, int] = {
    "x": 1, "y": 1, "z": 1, "h": 1, "s": 1, "sdg": 1, "t": 1, "tdg": 1, "sx": 1, "sxdg": 1, "swap": 2, "iswap": 2,
}
_TARGETS = {**PLAIN_GATES, "p": 1, "rz": 1, "rx": 1, "ry": 1, "rzz": 2, "r": 1, "u": 1, "gphase": 0}

_TOP_LEVEL = ("qucert_version", "generator", "angle_rule", "ring_order", "circuits", "claim", "evidence", "context",
              "sha256")
_MAX_QUBITS = 64
_MAX_SAFE = 2**53
_MAX_INTEGER_CHARS = 5000
_MAX_EXPONENT = 2**20
_MAX_K = 24

#: The defaults of section 11: the limits a conformant checker enforces at least. qassert emits no certificate
#: that exceeds one, so every certificate it issues is checkable with a checker's default limits.
LIMIT_FILE_BYTES = 64 * 2**20
LIMIT_DEPTH = 32
LIMIT_GATES = 2**20
LIMIT_STATE_QUBITS = 14
LIMIT_UNITARY_QUBITS = 7
LIMIT_COEFFICIENTS = 2**22
LIMIT_RING_WORK = 2**26
WORK_BUDGET = 2**32

S3_NOTE = (
    "The gate lists are what qassert's exact engine simulated. How they were obtained from the user's circuit "
    "(gate definitions expanded, final measurements stripped, layouts undone, idle qubits dropped, as recorded "
    "here) is not checked by a certificate checker."
)


class NoCertificate(Exception):
    """A ``proven`` result cannot be written as a version-1 certificate; the message says why."""


# --------------------------------------------------------------------------- canonical form and hashes


def canonical(value: Any) -> bytes:
    """The canonical form (RFC 8785) of a certificate value.

    Certificates hold only objects with ASCII keys, arrays, strings, booleans,
    null and integers below ``2**53`` in magnitude; for those the JSON
    Canonicalization Scheme is exactly this.
    """
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256(value: Any) -> str:
    """Lower-case hex SHA-256 of the canonical form of ``value``."""
    return hashlib.sha256(canonical(value)).hexdigest()


def _inline(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "), allow_nan=False)


def _has_object(value: Any) -> bool:
    if isinstance(value, dict):
        return True
    return isinstance(value, list) and any(_has_object(item) for item in value)


def _pretty(value: Any, depth: int) -> str:
    pad, inner = "  " * depth, "  " * (depth + 1)
    if isinstance(value, dict):
        if not value:
            return "{}"
        if "g" in value and "q" in value:  # a gate: one line
            return _inline(value)
        body = [f"{inner}{json.dumps(str(k), ensure_ascii=False)}: "
                f"{_lines(v, depth + 1) if k == 'steps' else _pretty(v, depth + 1)}" for k, v in value.items()]
        return "{\n" + ",\n".join(body) + "\n" + pad + "}"
    if isinstance(value, list) and _has_object(value):
        return "[\n" + ",\n".join(inner + _pretty(item, depth + 1) for item in value) + "\n" + pad + "]"
    return _inline(value)


def _lines(value: Any, depth: int) -> str:
    """The steps of a rewrite proof (a list of lists): one step per line."""
    if not isinstance(value, list) or not value or _has_object(value):
        return _pretty(value, depth)
    pad, inner = "  " * depth, "  " * (depth + 1)
    return "[\n" + ",\n".join(inner + _inline(item) for item in value) + "\n" + pad + "]"


def dumps(certificate: dict[str, Any]) -> str:
    """The text qassert writes to a certificate file: indented, one gate per line, deterministic.

    (A file need not be in canonical form; the hashes are over the canonical
    form of the parsed value.)
    """
    ordered = {key: certificate[key] for key in _TOP_LEVEL if key in certificate}
    ordered.update({key: value for key, value in certificate.items() if key not in ordered})
    return _pretty(ordered, 0) + "\n"


def write(certificate: dict[str, Any], path: Any) -> None:
    """Write ``certificate`` to ``path`` (UTF-8, no byte-order mark).

    The file appears complete or not at all: the text is written to a
    temporary file in the same directory, which then replaces ``path``. A
    failure (a full disk, a check that is stopped at its time limit) leaves
    neither a truncated certificate nor a damaged earlier file behind.
    """
    data = dumps(certificate).encode("utf-8")
    path = os.fspath(path)
    directory, base = os.path.split(path)
    temporary = os.path.join(directory, f".{base}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    # (created like any new file, so the permissions are the ones a plain open() would give)
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o666)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


# --------------------------------------------------------------------------- numbers


_CHUNK = 1000  # decimal digits converted at a time: str() and int() refuse very long numbers


def _decimal(value: int) -> str:
    """``str(value)`` for an integer of any size (Python limits the digits of a direct conversion)."""
    sign, value = ("-" if value < 0 else ""), abs(value)
    parts = []
    while True:
        value, low = divmod(value, 10**_CHUNK)
        if not value:
            parts.append(str(low))
            break
        parts.append(str(low).zfill(_CHUNK))
    return sign + "".join(reversed(parts))


def integer_value(value: Any) -> int:
    """The integer an Integer of the format stands for (a JSON integer or a decimal string of any length)."""
    if isinstance(value, int):
        return value
    text = str(value)
    sign, digits = (-1, text[1:]) if text.startswith("-") else (1, text)
    if not digits.isascii() or not digits.isdigit():
        raise ValueError(f"not a decimal integer: {text[:40]!r}")
    result = 0
    for start in range(0, len(digits), _CHUNK):
        chunk = digits[start : start + _CHUNK]
        result = result * 10 ** len(chunk) + int(chunk)
    return sign * result


def _integer(value: Any) -> Any:
    """An Integer of the format: a JSON integer below ``2**53`` in magnitude, else a decimal string."""
    value = int(value)
    if abs(value) < _MAX_SAFE:
        return value
    # 10**5000 has 16610 bits: anything longer cannot fit, and is not converted at all
    if value.bit_length() > 16610:
        raise NoCertificate(f"a number of the certificate has more than {_MAX_INTEGER_CHARS} digits")
    text = _decimal(value)
    if len(text) > _MAX_INTEGER_CHARS:
        raise NoCertificate(f"a number of the certificate has more than {_MAX_INTEGER_CHARS} digits")
    return text


def _rational(value: Fraction) -> list[Any]:
    return [_integer(value.numerator), _integer(value.denominator)]


def float_value(bits: str) -> Fraction:
    """The rational value of a float given as its 16-hex-digit bit pattern."""
    return Fraction(struct.unpack(">d", bytes.fromhex(bits))[0])


def _pi_bounds() -> tuple[Fraction, Fraction]:
    from qassert.core import _cyclo

    return _cyclo.PI_LOW, _cyclo.PI_HIGH


def angle_shift(angle: Sequence[Any]) -> Fraction:
    """The shift of one angle ``[m, k]`` or ``[m, k, f]`` (section 5): a rational upper bound on
    ``|x - pi*m/2^k|`` for the float ``x`` it was read from; 0 for an angle without a float, and for a
    float that is zero."""
    if isinstance(angle, dict) or len(angle) < 3:  # an angle in radians is the float itself (section 16.3)
        return Fraction(0)
    x = float_value(angle[2])
    if x == 0:
        return Fraction(0)
    low, high = _pi_bounds()
    grid = Fraction(int(angle[0]), 2 ** int(angle[1]))
    return max(abs(x - low * grid), abs(x - high * grid))


def shift_bound(gates: Sequence[dict[str, Any]]) -> Fraction:
    """The shift bound ``delta_circuit`` of a gate list (section 9): the sum of the shifts of its angles.

    The unitary of the circuit with the floats as angles differs from the
    unitary of the circuit as read by at most this in operator norm.
    """
    total = Fraction(0)
    for gate in gates:
        for angle in gate.get("a", ()):
            total += angle_shift(angle)
    return total


def float_angle_count(gates: Sequence[dict[str, Any]]) -> int:
    """How many angles of the gate list carry the float they were read from."""
    return sum(1 for gate in gates for angle in gate.get("a", ())
               if (angle.get("f") if isinstance(angle, dict) else len(angle) == 3))


def ring_order(*gate_lists: Sequence[dict[str, Any]]) -> int:
    """The ring order ``N`` of a certificate with these circuits (section 6): the smallest power of two,
    at least 8, in which every gate entry is a ring element."""
    need = 8
    for gates in gate_lists:
        for gate in gates:
            kinds = ANGLE_KINDS.get(gate["g"], "")
            for kind, angle in zip(kinds, gate.get("a", ())):
                if not isinstance(angle, dict) and integer_value(angle[0]) != 0:
                    need = max(need, 2 ** (int(angle[1]) + (1 if kind == "f" else 2)))
    return need


# --------------------------------------------------------------------------- requests


class SourceInfo(dict):  # type: ignore[type-arg]
    """The ``source`` member of a circuit, with the program text it describes kept beside it (``text``,
    not a member of the dict): a version 1.1 certificate embeds that text when it is in the profile
    ``qasm2-flat`` and lowers to the certified gate list (section 22)."""

    text: str | None = None

    def __reduce__(self) -> Any:  # the request crosses into a worker process with its text
        return (_source_info_from, (dict(self), self.text))


def _source_info_from(members: dict[str, Any], text: str | None) -> SourceInfo:
    info = SourceInfo(members)
    info.text = text
    return info


def source_info(data: Any, format: str, name: str | None = None) -> dict[str, Any]:
    """The ``source`` member of a circuit: format, SHA-256 and size of the source bytes.

    ``data`` is the bytes of the file the circuit was read from, or program
    text (hashed as UTF-8). ``name`` (optional) is information only. For an
    OpenQASM 2 source the result also carries the text itself (the attribute
    ``text`` of a :class:`SourceInfo`), for the source text of a version 1.1
    certificate.
    """
    if isinstance(data, str):
        data = data.encode("utf-8")
    info = SourceInfo({"format": str(format), "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)})
    if name:
        info["name"] = str(name)
    if str(format) == "openqasm2" and len(data) <= 2**22:
        try:
            info.text = data.decode("ascii")
        except UnicodeDecodeError:
            pass
    return info


@dataclass
class Request:
    """What ``certificate=`` asks for.

    ``path``: also write the certificate to this file. ``sources``: optional
    ``{circuit name: source_info(...)}`` for the circuits ``"circuit"`` and
    ``"target"`` (``assert_state``) or ``"a"`` and ``"b"`` (``equiv``), when
    they were read from files or program text; qassert cannot know that about
    a ``QuantumCircuit`` object, so only the caller that loaded it can say.
    """

    path: str | None = None
    sources: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: Put the program text of each circuit into a certificate of the exact engine as well, when there is
    #: one (default). That makes it a version 1.1 certificate (a 1.0 checker answers ``unsupported``). When
    #: no circuit has a program in the profile ``qasm2-flat``, or the text would put the certificate beyond
    #: the limits, the 1.0 certificate is emitted as before and ``context.sources`` (and
    #: ``details.certificate.source_not_linked``) says why. ``False``: never add the text to a certificate
    #: of the exact engine (a 1.0 file). Certificates with a 1.1 evidence type always carry the text when
    #: there is one.
    link_source: bool = True
    #: Try the evidence types of version 1.1 when the exact engine has not produced a certificate.
    version_1_1: bool = True
    #: After those, try a rewrite proof (evidence ``zx-rewrite``, a version 1.2 file, which a checker for
    #: 1.0 or 1.1 answers with ``unsupported``; a version 1.3 file when the derivation needs the rule ``pp``). Only where there would be no certificate otherwise: a
    #: certificate of version 1.0 or 1.1 is never replaced by one of 1.2. Needs ``version_1_1``.
    version_1_2: bool = True
    #: Set by a front end that chose ``engine="exact"`` only because a certificate was asked for: when
    #: that engine cannot take the input, the check is repeated with the default engine.
    engine_fallback: bool = False

    def __post_init__(self) -> None:
        if self.path is not None:
            self.path = os.fspath(self.path)
            # resolved now: the check may run in a worker process
            self._target = os.path.abspath(self.path)
        else:
            self._target = None
        if not isinstance(self.sources, dict):
            raise ValueError("Request.sources must be a dict {circuit name: source_info(...)}")
        self.sources = {str(name): _source_info_from(dict(info), getattr(info, "text", None))
                        for name, info in self.sources.items() if info}


def parse_request(value: Any) -> Request | None:
    """``certificate=`` as a :class:`Request`; None when no certificate is asked for. Raises ValueError."""
    if value is None or value is False:
        return None
    if value is True:
        return Request()
    if isinstance(value, Request):
        return value
    if isinstance(value, (str, os.PathLike)):
        if not os.fspath(value):
            raise ValueError("certificate path is empty")
        return Request(path=os.fspath(value))
    raise ValueError(f"certificate must be True, False, a path or a qassert.certificate.Request, got {value!r}")


def without_fallback(request: Request) -> Request:
    """``request`` for the second run of a check (see :func:`retry_without_exact`)."""
    return Request(path=request.path, sources=request.sources, link_source=request.link_source,
                   version_1_1=request.version_1_1, version_1_2=request.version_1_2, engine_fallback=False)


def retry_without_exact(request: Request | None, engine: Any, result: Any) -> bool:
    """Did a front end choose the exact engine only for the certificate, and that engine cannot take the input?
    Then the check runs again with the default engine, and a version 1.1 certificate is tried for its verdict."""
    if request is None or not request.engine_fallback or not request.version_1_1 or engine != "exact":
        return False
    if result.verdict != "error" or not isinstance(result.details, dict):
        return False
    selection = (result.details.get("engine") or {}).get("selection") or {}
    return any(entry.get("name") == "exact" for entry in selection.get("rejected", ()))


class Collector:
    """Carries a request into a check and the certificates it produced back out.

    A check may run more than once (``engine="cross-check"``) and a result
    object may be replaced before it is returned, so certificates are kept
    with the result object they belong to and matched by identity at the end.
    """

    def __init__(self, request: Request) -> None:
        self.request = request
        self._offers: list[tuple[Any, Any]] = []

    def offer(self, result: Any, certificate: Any) -> None:
        """``certificate``: the dict, or a string saying why this proven result has none."""
        self._offers.append((result, certificate))

    def find(self, result: Any) -> Any:
        for owner, certificate in self._offers:
            if owner is result:
                return certificate
        return None


# --------------------------------------------------------------------------- building blocks


def _plain(value: Any) -> Any:
    """``value`` as certificate data: ASCII keys, integers below 2**53, no floats (context only)."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value if abs(value) < _MAX_SAFE else str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8")
    if isinstance(value, dict):
        return {str(k).encode("ascii", "backslashreplace").decode("ascii"): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        return _plain(value.tolist())
    if hasattr(value, "item"):
        return _plain(value.item())
    return str(value)


def _float_record(value: float) -> dict[str, Any]:
    return {"float64": struct.pack(">d", float(value)).hex(), "repr": repr(float(value))}


def _check_gates(lowering: Any, what: str) -> tuple[int, list[dict[str, Any]], int]:
    """``(num_qubits, gates, max_k)`` of a lowering, structurally checked against the vocabulary."""
    if not isinstance(lowering, dict):
        raise NoCertificate(f"the engine did not provide the gate list it simulated for {what}")
    try:
        n, gates, max_k = int(lowering["num_qubits"]), lowering["gates"], int(lowering["max_k"])
    except (KeyError, TypeError, ValueError) as exc:
        raise NoCertificate(f"the engine's gate list for {what} is incomplete") from exc
    if not 0 <= n <= _MAX_QUBITS:
        raise NoCertificate(f"{what} has {n} wires; a certificate holds at most {_MAX_QUBITS}")
    out = []
    for gate in gates:
        name = gate.get("g")
        if name not in _TARGETS:
            raise NoCertificate(f"gate {name!r} of {what} is not in the certificate vocabulary")
        targets = [int(q) for q in gate.get("q", ())]
        controls = [[int(q), int(v)] for q, v in gate.get("c", ())]
        used = targets + [q for q, _ in controls]
        angles = [list(angle) for angle in gate.get("a", ())]
        if (
            len(targets) != _TARGETS[name]
            or len(set(used)) != len(used)
            or any(not 0 <= q < n for q in used)
            or any(v not in (0, 1) for _, v in controls)
            or controls != sorted(controls)
            or len(angles) != len(ANGLE_KINDS.get(name, ""))
        ):
            raise NoCertificate(f"a '{name}' gate of {what} does not fit the certificate vocabulary")
        entry: dict[str, Any] = {"g": name, "q": targets}
        if controls:
            entry["c"] = controls
        if angles:
            for angle in angles:
                m, k = int(angle[0]), int(angle[1])
                # max_k bounds the angles read from floats (section 5); an angle without a float
                # (the pi/2 of a u2) is exact and only has to fit the format (k <= 24)
                limit = max_k if len(angle) > 2 else _MAX_K
                if not (0 <= k <= limit and (m % 2 == 1 or k == 0) and abs(m) < 2**63):
                    raise NoCertificate(f"an angle of {what} is not pi*m/2^k in lowest terms with k <= {limit}")
                angle[0], angle[1] = _integer(m), k
            entry["a"] = angles
        out.append(entry)
    return n, out, max_k


def _circuit(n: int, gates: list[dict[str, Any]], source: dict[str, Any] | None) -> dict[str, Any]:
    out: dict[str, Any] = {"num_qubits": n, "gates": gates}
    out["sha256"] = sha256({"gates": gates, "num_qubits": n})
    if source:
        out["source"] = _plain(dict(source))
    return out


def _assemble(max_k: int, circuits: dict[str, Any], claim: dict[str, Any], evidence: dict[str, Any],
              context: dict[str, Any]) -> dict[str, Any]:
    certificate: dict[str, Any] = {
        "qucert_version": QUCERT_VERSION,
        "generator": {"name": "qassert", "version": __version__},
        "angle_rule": {"name": ANGLE_RULE_NAME, "max_k": int(max_k)},
        "ring_order": ring_order(*[c["gates"] for c in circuits.values()]),
        "circuits": circuits,
        "claim": claim,
        "evidence": evidence,
        "context": _plain(context),
    }
    certificate["sha256"] = sha256(certificate)
    check_limits(certificate)
    return certificate


# --------------------------------------------------------------------------- limits (section 11)


def _simulation_work(circuit: dict[str, Any], d: int) -> int:
    """``S = (g + 1) * 2^n * d * 4``: the charge of one exact simulation of ``circuit`` (section 11)."""
    return (len(circuit["gates"]) + 1) * 2 ** int(circuit["num_qubits"]) * d * 4


def _simulations(certificate: dict[str, Any]) -> list[tuple[str, str]]:
    """``(circuit name, "state" | "unitary")`` for each kind of simulation a checker runs (section 11)."""
    claim = certificate["claim"]
    if claim["type"] == "state":
        runs = [(claim["circuit"], "state")]
        if claim["target"]["kind"] == "circuit":
            runs.append((claim["target"]["circuit"], "state"))
        return runs
    kind = "state" if certificate["evidence"]["type"] == "witness" else "unitary"
    return [(claim["a"], kind), (claim["b"], kind)]


def estimated_work(certificate: dict[str, Any]) -> int:
    """The total work ``W`` of checking ``certificate``, in ring-coefficient operations (section 11).

    ``S(c) = (g + 1) * 2^n * d * 4`` per simulation of a circuit with ``g`` gates on ``n`` wires, ``d =
    ring_order / 2``; ``W`` is ``S(circuit)`` for a state claim (plus ``S(target)`` for a circuit target,
    plus the long-integer work ``P`` for a probabilities target or ``V`` for a vector target), ``2^n (S(a)
    + S(b))`` for an equivalence
    with evidence ``phase`` or ``row_phases`` and ``S(a) + S(b)`` with a ``witness``.
    """
    d = int(certificate["ring_order"]) // 2
    circuits, claim = certificate["circuits"], certificate["claim"]
    if claim["type"] == "state":
        work = _simulation_work(circuits[claim["circuit"]], d)
        target = claim["target"]
        if target["kind"] == "circuit":
            work += _simulation_work(circuits[target["circuit"]], d)
        elif target["kind"] == "probabilities":
            common = 1
            for _, (_, den) in target["entries"]:
                den = integer_value(den)
                work += (common.bit_length() + den.bit_length()) // 64 + 1
                common = lcm(common, den)
            size = common.bit_length() // 64 + 1
            work += len(target["entries"]) * size + 2 ** len(claim["qubits"]) * d * size
        elif target["kind"] == "vector":
            # V: the long-integer work on the coefficients of the target (0 while they fit 63 bits)
            elements = target.get("amplitudes", {}).get("elements", ())
            largest = max((abs(integer_value(c)) for element in elements for _, c in element), default=0)
            size = largest.bit_length() // 64 + 1
            work += 2 ** int(claim["logical_qubits"]) * d * d * (size * size - 1)
        return work
    a, b = circuits[claim["a"]], circuits[claim["b"]]
    work = _simulation_work(a, d) + _simulation_work(b, d)
    if certificate["evidence"]["type"] != "witness":
        work *= 2 ** int(a["num_qubits"])  # one simulation of each circuit per column of the unitary
    return work


def _depth(value: Any) -> int:
    """Nesting depth, counting containers: the certificate object itself is depth 1."""
    if isinstance(value, dict):
        return 1 + max((_depth(v) for v in value.values()), default=0)
    if isinstance(value, list):
        return 1 + max((_depth(v) for v in value), default=0)
    return 0


def check_limits(certificate: dict[str, Any]) -> None:
    """Raise :class:`NoCertificate` if ``certificate`` exceeds a default limit of section 11.

    The simulation limits use the certificate's ring order and the wire count of each simulated circuit;
    the total work is :func:`estimated_work`, at most ``WORK_BUDGET``; the file size is that of
    :func:`dumps`. (Sign precision is a property of the checker's procedure, not checked here.)
    """
    d = int(certificate["ring_order"]) // 2
    circuits = certificate["circuits"]
    for name, circuit in circuits.items():
        if len(circuit["gates"]) > LIMIT_GATES:
            raise NoCertificate(
                f"circuit '{name}' has {len(circuit['gates'])} gates, above the limit of 2^20 per circuit that a "
                "certificate checker enforces (docs/certificates.md section 11)"
            )
    for name, kind in _simulations(certificate):
        n = int(circuits[name]["num_qubits"])
        cap, entries = (LIMIT_STATE_QUBITS, 2**n) if kind == "state" else (LIMIT_UNITARY_QUBITS, 4**n)
        if n > cap or entries * d > LIMIT_COEFFICIENTS or entries * d * d > LIMIT_RING_WORK:
            raise NoCertificate(
                f"the {kind} simulation of circuit '{name}' ({n} wires, d = {d} at ring order {2 * d}) is beyond "
                f"the limits a certificate checker enforces (n <= {cap}, {'2' if kind == 'state' else '4'}^n d "
                "<= 2^22, ... d^2 <= 2^26; docs/certificates.md section 11)"
            )
    work = estimated_work(certificate)
    if work > WORK_BUDGET:
        raise NoCertificate(
            f"checking the certificate would take an estimated {work} ring-coefficient operations, above the "
            "total-work budget of 2^32 that a certificate checker enforces (docs/certificates.md section 11)"
        )
    if _depth(certificate) > LIMIT_DEPTH:
        raise NoCertificate("the certificate is nested deeper than the limit of 32 a certificate checker enforces")
    size = len(dumps(certificate).encode("utf-8"))
    if size > LIMIT_FILE_BYTES:
        raise NoCertificate(
            f"the certificate file would have {size} bytes, above the limit of 64 MiB a certificate checker enforces"
        )


def _context(tool: str, atol: float, engine: Any, arguments: dict[str, Any], lowering: dict[str, Any],
             result: Any) -> dict[str, Any]:
    context: dict[str, Any] = {
        "tool": tool,
        "arguments": arguments,
        "atol": _float_record(atol),
        "lowering": lowering,
        "not_checked": S3_NOTE,
    }
    if engine is not None:
        context["engine"] = {
            "name": str(getattr(engine, "name", "")),
            "implementation": str(getattr(engine, "implementation", "")),
            "version": str(getattr(engine, "version", "")),
        }
    if result is not None:
        context["summary"] = str(result.summary)
        context["finding_codes"] = [str(f.code) for f in result.findings]
    return context


# --------------------------------------------------------------------------- state certificates


def _ring_array(coefficients: Any, order: int, exponent: int, ring: int) -> dict[str, Any]:
    """An exact array (``coefficients[x, j]`` over ``2**exponent`` at ring order ``order``) as a canonical
    ring array at order ``ring``."""
    rows = [[int(c) for c in row] for row in coefficients]
    if order > ring:
        step = order // ring
        if any(c for row in rows for j, c in enumerate(row) if j % step):
            raise NoCertificate("the exact target vector does not lie in the ring of the certificate's circuits")
        rows = [row[::step] for row in rows]
        step = 1
    else:
        step = ring // order
    exponent = int(exponent)
    while exponent > 0 and all(c % 2 == 0 for row in rows for c in row):
        rows = [[c // 2 for c in row] for row in rows]
        exponent -= 1
    if exponent > _MAX_EXPONENT:
        raise NoCertificate("the exact target vector has a denominator beyond the format's limit")
    elements = [[[j * step, _integer(c)] for j, c in enumerate(row) if c] for row in rows]
    return {"exponent": exponent, "elements": elements}


def state_certificate(
    *,
    state: Any,
    logical_qubits: int,
    qubits: Sequence[int],
    target: Any,
    atol: float,
    up_to_global_phase: bool,
    verdict: str,
    scope: str,
    engine: Any = None,
    details: dict[str, Any] | None = None,
    result: Any = None,
    sources: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The certificate of an ``assert_state`` verdict decided by :func:`qassert.core._exactcheck.decide_state`.

    ``state`` is the ``ExactArray`` of all simulated wires (it carries the
    gate list), ``target`` the :class:`qassert.core._exactcheck.ExactTarget`.
    Raises :class:`NoCertificate` when the result has no version-1 form.
    """
    sources = sources or {}
    details = details or {}
    n, sel = int(logical_qubits), [int(q) for q in qubits]
    wires, gates, max_k = _check_gates(state.lowering, "the circuit")
    if not (1 <= len(sel) <= n <= wires) or len(set(sel)) != len(sel) or any(not 0 <= q < n for q in sel):
        raise NoCertificate("the compared qubits do not fit the format")
    circuits: dict[str, Any] = {"circuit": _circuit(wires, gates, sources.get("circuit"))}
    k = len(sel)
    subset = k < n
    described: dict[str, Any]
    if target.kind == "probabilities":
        entries = []
        for index in sorted(target.probabilities):
            value = Fraction(target.probabilities[index])
            if not (0 <= index < 2**k and 0 <= value <= 1):
                raise NoCertificate("the target probabilities are not probabilities of outcomes of the compared qubits")
            if value:
                entries.append([int(index), _rational(value)])
        if sum((Fraction(target.probabilities[i]) for i in target.probabilities), Fraction(0)) != 1:
            raise NoCertificate("the target probabilities do not sum to exactly 1")
        described = {"kind": "probabilities", "entries": entries}
    elif target.from_circuit:
        t_wires, t_gates, t_max_k = _check_gates(target.state.lowering, "the target circuit")
        if t_max_k != max_k:
            raise NoCertificate("the circuit and the target circuit were read under different max_k")
        if t_wires < k:
            raise NoCertificate("the target circuit has fewer wires than compared qubits")
        circuits["target"] = _circuit(t_wires, t_gates, sources.get("target"))
        described = {"kind": "circuit", "circuit": "target", "logical_qubits": k}
    else:
        described = {"kind": "vector"}  # amplitudes below, once the ring order is known
    if described["kind"] == "vector":
        ring = ring_order(gates)
        x = target.state
        if len(x.coefficients) != 2**k:
            raise NoCertificate("the exact target vector does not have one amplitude per outcome of the compared qubits")
        described["amplitudes"] = _ring_array(x.coefficients, x.order, x.exponent, ring)
    phase = True if (subset or target.kind == "probabilities") else bool(up_to_global_phase)
    claim = {
        "type": "state",
        "verdict": verdict,
        "scope": scope,
        "atol": _rational(Fraction(float(atol))),
        "circuit": "circuit",
        "logical_qubits": n,
        "qubits": sel,
        "up_to_global_phase": phase,
        "target": described,
    }
    lowering = {
        key: details[key] for key in ("measurements_stripped", "layout") if key in details
    }
    lowering["ancilla_wires"] = wires - n
    arguments = {
        "qubits": sel,
        "up_to_global_phase": bool(up_to_global_phase),
        "target": str(getattr(target, "source", "")),
    }
    context = _context("assert_state", atol, engine, arguments, lowering, result)
    return _assemble(max_k, circuits, claim, {"type": "recompute"}, context)


# --------------------------------------------------------------------------- equivalence certificates


def _root_power(a: Any, b: Any, ea: int, eb: int, order: int) -> int | None:
    """``j`` with ``b / 2**eb == zeta_order**j * a / 2**ea`` for ring elements ``a != 0`` and ``b``, or None."""
    import numpy as np

    from qassert.core import _cyclo

    a, b = _cyclo.to_object(a), _cyclo.to_object(b)
    left = b * 2**ea
    base = a * 2**eb
    za = complex(_cyclo.to_complex(a[None, :], order, ea)[0])
    zb = complex(_cyclo.to_complex(b[None, :], order, eb)[0])
    candidates: list[int] = []
    if za != 0 and zb != 0 and cmath.isfinite(za) and cmath.isfinite(zb):
        guess = round(cmath.phase(zb / za) * order / (2 * math.pi))
        candidates = [guess, guess + 1, guess - 1]
    if order <= 2**12:
        candidates += list(range(order))
    for j in candidates:
        if np.array_equal(_cyclo.shift(base, j), left):
            return j % order
    return None


def _to_ring(power: int | None, order: int, ring: int) -> int:
    """A power of ``zeta_order`` as a power of ``zeta_ring`` (the unit is known to lie in the smaller ring)."""
    if power is None:
        raise NoCertificate("the phase between the two unitaries was not found as a power of zeta")
    if ring >= order:
        return power * (ring // order)
    step = order // ring
    if power % step:
        raise NoCertificate("the phase between the two unitaries is not a power of the certificate's zeta_N")
    return power // step


def _lifted(x: Any, order: int) -> Any:
    from qassert.core import _cyclo

    return _cyclo.lift(_cyclo.to_object(x.coefficients), x.order, order)


def _first_nonzero(row: Any) -> int | None:
    import numpy as np

    hits = np.flatnonzero(np.any(row != 0, axis=-1))
    return int(hits[0]) if hits.size else None


def equivalence_certificate(
    *,
    a: Any,
    b: Any,
    atol: float,
    up_to_global_phase: bool,
    measured: bool,
    verdict: str,
    scope: str,
    evidence: dict[str, Any],
    engine: Any = None,
    details: dict[str, Any] | None = None,
    compared_qubits: Sequence[int] | None = None,
    result: Any = None,
    sources: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The certificate of an ``equiv`` verdict decided by :func:`qassert.core._exactcheck.decide_unitary`.

    ``a``, ``b``: the exact unitaries (``ExactArray``, carrying their gate
    lists); ``evidence``: what ``decide_unitary`` recorded about its decision.
    Raises :class:`NoCertificate` when the result has no version-1 form.
    """
    sources = sources or {}
    details = details or {}
    na, gates_a, max_k = _check_gates(a.lowering, "circuit a")
    nb, gates_b, max_k_b = _check_gates(b.lowering, "circuit b")
    if na != nb:
        raise NoCertificate("the two compared circuits do not have the same number of wires")
    if max_k != max_k_b:
        raise NoCertificate("the two circuits were read under different max_k")
    circuits = {"a": _circuit(na, gates_a, sources.get("a")), "b": _circuit(nb, gates_b, sources.get("b"))}
    ring = ring_order(gates_a, gates_b)
    order = max(a.order, b.order)
    dim = 2**na
    proof: dict[str, Any]
    if verdict == "pass" and not measured:
        if not evidence.get("proportional"):
            raise NoCertificate("the exact decision did not rest on proportional unitaries")
        ca, cb = _lifted(a, order), _lifted(b, order)
        flat = ca.reshape(dim * dim, -1)
        pivot = _first_nonzero(flat)
        if pivot is None:
            raise NoCertificate("the exact unitary of circuit a is zero")
        power = _root_power(flat[pivot], cb.reshape(dim * dim, -1)[pivot], a.exponent, b.exponent, order)
        proof = {"type": "phase", "power": _to_ring(power, order, ring)}
    elif verdict == "pass":
        if not (evidence.get("proportional") or evidence.get("rows_proportional")):
            raise NoCertificate("the exact decision did not rest on proportional rows")
        ca, cb = _lifted(a, order), _lifted(b, order)
        powers = []
        for row_a, row_b in zip(ca, cb):
            pivot = _first_nonzero(row_a)
            if pivot is None:
                raise NoCertificate("the exact unitary of circuit a has a zero row")
            powers.append(_to_ring(_root_power(row_a[pivot], row_b[pivot], a.exponent, b.exponent, order), order, ring))
        proof = {"type": "row_phases", "powers": powers}
    elif measured:
        raise NoCertificate("a failed compare='measured' has no certificate form in version 1")
    elif evidence.get("proportional"):
        # proportional unitaries whose phase counts: any basis state is a witness (v = zeta^j)
        proof = {"type": "witness", "x": 0, "y": 0, "s": 0}
    elif "witness" in evidence:
        x, y, s = (int(v) for v in evidence["witness"])
        if x > y:
            x, y, s = y, x, (4 - s) % 4
        if x == y:
            s = 0
        if not (0 <= x <= y < dim and 0 <= s <= 3):
            raise NoCertificate("the witness state does not fit the format")
        proof = {"type": "witness", "x": x, "y": y, "s": s}
    else:
        raise NoCertificate("the exact decision recorded no witness")
    claim = {
        "type": "equivalence",
        "verdict": verdict,
        "scope": scope,
        "atol": _rational(Fraction(float(atol))),
        "a": "a",
        "b": "b",
        "compare": "measured" if measured else "unitary",
        "up_to_global_phase": bool(up_to_global_phase),
    }
    lowering = {
        key: details[key]
        for key in ("num_qubits_compared", "layout_applied", "padding", "idle_qubits_skipped",
                    "measurements_stripped", "measurement_map")
        if key in details
    }
    if compared_qubits is not None:
        lowering["wire_to_original_qubit"] = [int(q) for q in compared_qubits]
    arguments = {"up_to_global_phase": bool(up_to_global_phase), "compare": "measured" if measured else "unitary"}
    context = _context("equiv", atol, engine, arguments, lowering, result)
    return _assemble(max_k, circuits, claim, proof, context)


# --------------------------------------------------------------------------- finishing a check


def _why_not(result: Any) -> str:
    """Why ``result`` (not a proven pass or fail) has no certificate."""
    if result.verdict not in ("pass", "fail"):
        return f"the check did not reach a pass or fail (verdict '{result.verdict}')"
    exact = result.details.get("exact") if isinstance(result.details, dict) else None
    if isinstance(exact, dict) and exact.get("decision") == "floating_point":
        return (
            "the verdict was decided by a floating-point comparison, not in exact arithmetic (confidence "
            f"'{result.confidence}'): {exact.get('reason')}"
        )
    engine = (result.details.get("engine") or {}) if isinstance(result.details, dict) else {}
    name = engine.get("name")
    return (
        f"the result has confidence '{result.confidence}'"
        + (f" (engine '{name}')" if name else "")
        + "; a certificate exists only for confidence 'proven', which the engine 'exact' gives "
        "(engine='exact', --engine exact) when it decides the check in exact arithmetic"
    )


def finish(result: Any, collector: Collector | None, fallback: Any = None) -> Any:
    """Attach the certificate a check produced to its final ``result`` (or the reason there is none).

    Sets ``result.certificate`` and ``result.details["certificate"]``; for an
    emitted certificate also ``details.exact.certificate`` and, when the
    request names a file, writes it.

    ``fallback(verdict, rewrite)`` builds a version 1.1 certificate for a pass
    or fail that the exact engine did not certify (:mod:`qassert.core._cert11`),
    or with ``rewrite`` a version 1.2 one when no 1.1 evidence proves the
    verdict; it raises ``Declined`` with the reason when it finds none.
    """
    if collector is None:
        return result
    request = collector.request
    certificate: Any = None
    reason: str | None = None
    version = QUCERT_VERSION
    if result.verdict not in ("pass", "fail") or result.confidence != "proven":
        reason = _why_not(result)
    else:
        offered = collector.find(result)
        if isinstance(offered, dict):
            claim = offered.get("claim", {})
            if claim.get("verdict") == result.verdict:
                certificate = offered
            else:  # cannot happen: the certificate is built from the decision that gave the verdict
                reason = "internal: the certificate that was prepared states a different verdict"
        elif isinstance(offered, str):
            reason = offered
        else:
            reason = "the proven result was not produced by an exact decision that certificates cover"
    if certificate is not None and certificate.get("qucert_version") != QUCERT_VERSION:
        # the certificate of a proof engine: a version 1.1 file built from the evidence the engine decided
        # with, on the circuits as given, with their program text where there is one
        pass
    elif certificate is not None and request.link_source:
        from qassert.core import _cert11

        try:
            wide = None
            if fallback is not None and request.version_1_1:
                verdict = result.verdict
                # the circuits as given, with a 1.1 evidence type (not 1.2: the narrow certificate is kept
                # in preference to one that needs a newer checker)
                wide = lambda: fallback(verdict, False)  # noqa: E731
            linked = _cert11.link_sources(certificate, request.sources, wide)
        except Exception as exc:  # noqa: BLE001 - the certificate stands without the text
            linked = _cert11.not_linked(certificate, {
                name: f"no program text: internal error while adding it ({type(exc).__name__}: {exc})"
                for name in certificate["circuits"]})
        # never weaker: the linked certificate is the same claim, and states the verdict that was proven
        if isinstance(linked, dict) and linked.get("claim", {}).get("verdict") == result.verdict:
            certificate = linked
    elif certificate is not None:
        from qassert.core import _cert11

        certificate = _cert11.not_linked(certificate, {
            name: "no program text: not asked for (link_source=False, --no-certificate-source)"
            for name in certificate["circuits"]})
    elif certificate is None and fallback is not None and request.version_1_1 and result.verdict in ("pass", "fail"):
        from qassert.core import _cert11

        try:
            certificate = fallback(result.verdict, request.version_1_2)
        except _cert11.Declined as exc:
            reason = f"{reason} No version 1.1 certificate either: {exc}"[:2000]
        except Exception as exc:  # noqa: BLE001 - the verdict stands without a certificate
            reason = f"{reason} Internal error while building a version 1.1 certificate ({type(exc).__name__}: {exc})"[:2000]
    info: dict[str, Any]
    if certificate is None:
        info = {"emitted": False, "reason": reason}
    else:
        result.certificate = certificate
        version = certificate["qucert_version"]
        info = {"emitted": True, "sha256": certificate["sha256"], "scope": certificate["claim"]["scope"]}
        with_text = sorted(
            name for name, circuit in certificate["circuits"].items() if "text" in circuit.get("source", {}))
        notes = (certificate.get("context") or {}).get("sources") or {}
        without = {name: str(notes.get(name, "no program text")) for name in sorted(certificate["circuits"])
                   if name not in with_text}
        if version != QUCERT_VERSION:
            info["version"] = version
            info["evidence"] = certificate["evidence"]["type"]
        info["source_text"] = with_text
        if without:
            info["source_not_linked"] = without
        if version != QUCERT_VERSION and result.confidence != "proven":
            info["note"] = (
                f"the certificate proves the verdict '{result.verdict}' by itself; the engine that reported it "
                f"has confidence '{result.confidence}'"
            )
        summary = {"sha256": certificate["sha256"], "scope": certificate["claim"]["scope"]}
        if request.path is not None:
            try:
                write(certificate, request._target)
            except OSError as exc:
                info["write_error"] = f"could not write {request.path}: {exc.strerror or exc}"
            else:
                info["path"] = request.path
                summary = {"path": request.path, **summary}
        exact = result.details.get("exact")
        if isinstance(exact, dict):
            exact["certificate"] = summary
    result.details["certificate"] = info
    return result
