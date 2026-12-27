"""The engine interface: what a simulation / verification back end declares and implements.

An *engine* is one way of doing the numerical or formal work behind a check:
dense statevector simulation, stabilizer simulation, an equivalence checker,
branch enumeration of a dynamic circuit, ... The checks (``assert_state``,
``equiv``, ``trace``) own the comparison, the tolerance and the diagnoses; they
ask an engine for one *operation* and decide from what it returns. An engine
never produces a verdict.

This module imports nothing heavy: it can be imported without qiskit or numpy.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Mapping, Sequence

# --------------------------------------------------------------------------- guarantees

#: The guarantee scale, strongest first.
#:
#: * ``proven``    - exact arithmetic, no floating point (the ``exact`` engine, see :class:`ExactArray`);
#: * ``formal``    - a decision procedure (e.g. QCEC "equivalent" / "not equivalent");
#: * ``exact``     - an exact algorithm carried out in floating point, within the stated tolerance;
#: * ``bounded``   - an approximation that comes with a rigorous, reported error bound;
#: * ``heuristic`` - no guarantee (e.g. QCEC "probably equivalent").
GUARANTEES: tuple[str, ...] = ("proven", "formal", "exact", "bounded", "heuristic")


def guarantee_rank(guarantee: str) -> int:
    """Position on the scale: 0 is the strongest. Raises ValueError for an unknown guarantee."""
    try:
        return GUARANTEES.index(guarantee)
    except ValueError:
        raise ValueError(f"unknown guarantee {guarantee!r}; expected one of {GUARANTEES}") from None


def weakest(*guarantees: str) -> str:
    """The weakest of the given guarantees."""
    return max(guarantees, key=guarantee_rank)


# --------------------------------------------------------------------------- operations

#: Final statevector of a unitary circuit: ``statevector(prepared, initial=None)``.
STATEVECTOR = "statevector"
#: Statevector after every operation of a unitary circuit: ``trajectory(prepared)``.
TRAJECTORY = "trajectory"
#: Reduced density matrix of some qubits: ``reduced_density(prepared, qubits)``.
REDUCED_DENSITY = "reduced_density"
#: Basis-state probabilities (marginals) of some qubits: ``probabilities(prepared, qubits)``.
PROBABILITIES = "probabilities"
#: Full unitary matrix (operator): ``unitary(prepared)``.
UNITARY = "unitary"
#: A stabilizer state that answers Pauli expectations and probabilities: ``stabilizer_state(prepared)``.
STABILIZER_STATE = "stabilizer_state"
#: Equivalence decision for two unitary circuits: ``equivalence(a, b, atol=, timeout=)``.
EQUIVALENCE = "equivalence"
#: Classical-quantum output state (the instrument) of a dynamic circuit: ``simulate_dynamic(circuit, ...)``.
DYNAMIC = "dynamic"
#: Final state of a unitary circuit as an object that answers queries (overlaps, norms, outcome
#: probabilities) without a dense statevector, for widths no dense simulation reaches:
#: ``query_state(prepared)``. See :class:`QueryState`.
QUERY_STATE = "query_state"

#: Final statevector of a unitary circuit in exact arithmetic: ``exact_state(prepared, initial=None)``
#: returns an :class:`ExactArray` of shape ``(2**n,)``.
EXACT_STATE = "exact_state"
#: Full unitary matrix in exact arithmetic: ``exact_unitary(prepared)`` returns an
#: :class:`ExactArray` of shape ``(2**n, 2**n)`` (rows are outputs).
EXACT_UNITARY = "exact_unitary"

#: A decision of ``assert_state``'s own criterion with a proof: ``prove_state(claim, atol=)`` for a
#: :class:`StateClaim` returns a :class:`ProofOutcome`.
STATE_PROOF = "state_proof"
#: A decision of ``equiv``'s own criterion with a proof: ``prove_equivalence(claim, atol=)`` for an
#: :class:`EquivalenceClaim` returns a :class:`ProofOutcome`.
EQUIVALENCE_PROOF = "equivalence_proof"

#: The operations that decide a check's criterion themselves and hand back the evidence (the
#: ``qucert`` 1.1 proof methods). Their input is the claim: the ``QuantumCircuit`` objects as given
#: and what is asserted about them.
PROOF_OPERATIONS: frozenset[str] = frozenset({STATE_PROOF, EQUIVALENCE_PROOF})

OPERATIONS: tuple[str, ...] = (
    STATEVECTOR,
    TRAJECTORY,
    REDUCED_DENSITY,
    PROBABILITIES,
    UNITARY,
    STABILIZER_STATE,
    EQUIVALENCE,
    DYNAMIC,
    QUERY_STATE,
    EXACT_STATE,
    EXACT_UNITARY,
    STATE_PROOF,
    EQUIVALENCE_PROOF,
)

#: Gate sets an engine can declare. The vocabulary is open (any string is accepted); these are the
#: ones qassert itself uses.
GATE_SETS: tuple[str, ...] = ("any", "clifford", "clifford+t", "clifford+t+pi/2^k", "clifford-form", "cnot+diagonal")

#: Names that select a mode instead of an engine; no engine may use them.
RESERVED_NAMES: tuple[str, ...] = ("auto", "cross-check")

#: Criterion names ``Engine.equivalence`` may report (the vocabulary of MQT QCEC), plus the two
#: ways of not answering. Only ``DECISIVE_CRITERIA`` carry the engine's declared guarantee; every
#: other criterion is ``heuristic`` whatever the engine declares.
EQUIVALENCE_CRITERIA: tuple[str, ...] = (
    "equivalent",
    "equivalent_up_to_global_phase",
    "not_equivalent",
    "equivalent_up_to_phase",
    "probably_equivalent",
    "probably_not_equivalent",
    "no_information",
    "timeout",
    "error",
)
DECISIVE_CRITERIA: frozenset[str] = frozenset({"equivalent", "equivalent_up_to_global_phase", "not_equivalent"})


@dataclass(frozen=True)
class Capability:
    """One operation an engine supports, and what it promises for it.

    ``guarantee`` is the strongest guarantee the engine can give for this
    operation; a single call can only be weaker (see :class:`Bounded` and
    :class:`EquivalenceOutcome`). ``gate_set`` is ``"any"``, ``"clifford"``,
    ``"clifford+t"`` or another documented name. ``max_qubits`` is a hard
    limit on the simulated width (None: no fixed limit; ``estimate`` decides).
    ``auto_min_qubits`` keeps ``engine="auto"`` from considering the engine for
    this operation below that width (it is then neither a candidate nor listed
    as rejected); a forced engine and ``engine="cross-check"`` ignore it. It is
    for engines that are only worth using where another engine stops, so that
    installing them changes nothing below that width.
    ``auto_max_cost`` keeps ``engine="auto"`` and ``engine="cross-check"`` from
    using the engine for this operation when its estimate is above that cost
    (it is then listed as rejected); a forced engine ignores it. It is for
    engines whose run time has no other bound: ``auto`` only spends on them
    what is cheap.
    ``auto_last_resort`` keeps ``engine="auto"`` from considering the engine for
    this operation until every other engine has declined the input or has not
    decided it (it is then neither a candidate nor listed as rejected); the
    check asks for it with ``Session.select(..., last_resort=True)`` when it
    would otherwise report "inconclusive". A forced engine and
    ``engine="cross-check"`` ignore it. It is for a proof method that is a
    search: it can only add a decision where there was none, and costs nothing
    where another engine decides.
    """

    operation: str
    guarantee: str
    gate_set: str = "any"
    max_qubits: int | None = None
    notes: str = ""
    auto_min_qubits: int | None = None
    auto_max_cost: float | None = None
    auto_last_resort: bool = False

    def __post_init__(self) -> None:
        guarantee_rank(self.guarantee)
        if not isinstance(self.operation, str) or not self.operation:
            raise ValueError("capability operation must be a non-empty string")
        low = self.auto_min_qubits
        if low is not None and (isinstance(low, bool) or not isinstance(low, int) or low < 0):
            raise ValueError(f"auto_min_qubits must be an integer >= 0 or None, got {low!r}")
        top = self.auto_max_cost
        if top is not None and (isinstance(top, bool) or not isinstance(top, (int, float)) or math.isnan(top)
                                or top < 0):
            raise ValueError(f"auto_max_cost must be a number >= 0 or None, got {top!r}")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "operation": self.operation,
            "guarantee": self.guarantee,
            "gate_set": self.gate_set,
            "max_qubits": self.max_qubits,
        }
        if self.notes:
            out["notes"] = self.notes
        if self.auto_min_qubits is not None:
            out["auto_min_qubits"] = self.auto_min_qubits
        if self.auto_max_cost is not None:
            out["auto_max_cost"] = self.auto_max_cost
        if self.auto_last_resort:
            out["auto_last_resort"] = True
        return out


@dataclass(frozen=True)
class Bounded:
    """A value computed approximately, with a rigorous bound on its error.

    Engines whose guarantee for an operation is ``bounded`` must return their
    result wrapped in this. ``error_bound`` bounds the distance between
    ``value`` and the exact result in the natural norm of the operation:
    2-norm for a statevector, trace norm for a density matrix, total variation
    for probabilities, operator norm for a unitary. An exact engine returns
    the bare value (bound 0).
    """

    value: Any
    error_bound: float

    def __post_init__(self) -> None:
        bound = self.error_bound
        if isinstance(bound, bool) or not isinstance(bound, (int, float)) or math.isnan(bound) or bound < 0:
            raise ValueError(f"error_bound must be a number >= 0, got {bound!r}")


def unwrap(value: Any) -> tuple[Any, float]:
    """``(value, error_bound)`` of an operation result; the bound is 0.0 for a bare value."""
    if isinstance(value, Bounded):
        return value.value, float(value.error_bound)
    return value, 0.0


@dataclass(frozen=True)
class EquivalenceOutcome:
    """What an equivalence engine reports for one pair of circuits.

    ``criterion`` is one of :data:`EQUIVALENCE_CRITERIA`. ``message`` explains a
    ``"timeout"`` or ``"error"``.
    """

    criterion: str
    message: str | None = None

    @property
    def decisive(self) -> bool:
        return self.criterion in DECISIVE_CRITERIA


@dataclass(frozen=True)
class ExactArray:
    """An array of complex numbers given exactly, as elements of ``Z[1/2][zeta]``.

    ``zeta = exp(2 pi i / order)`` with ``order`` a power of two ``>= 4``.
    Entry ``x`` of the array is::

        2**-exponent * sum_j coefficients[x, j] * zeta**j        (0 <= j < order / 2)

    ``coefficients`` is an integer numpy array (``int64``, or ``object`` dtype
    holding Python integers) whose last axis has length ``order // 2``; the
    leading axes are the shape of the array (``(2**n,)`` for a state,
    ``(2**n, 2**n)`` for a unitary, little-endian like every other result).
    Because ``zeta**0 .. zeta**(order/2 - 1)`` is a basis of ``Q(zeta)`` over
    ``Q``, two arrays with the same order and exponent are equal iff their
    coefficients are: equality needs no tolerance.

    ``interpretations`` lists every float of the circuit that had to be *read*
    as an exact number to get here (for the ``exact`` engine: each rotation
    angle read as ``pi m / 2**k``), one dict per float with at least ``gate``,
    ``qubits``, ``value`` and ``interpreted_as``. They are reported with the
    result, because they are the one step of a ``proven`` verdict that is not
    arithmetic. An engine must not return an ``ExactArray`` for a circuit
    containing a float it cannot read exactly.
    """

    coefficients: Any
    order: int
    exponent: int = 0
    interpretations: tuple[Any, ...] = ()
    #: Optional: the circuit that was simulated, as the gate list of the certificate format
    #: (``{"num_qubits", "gates", "max_k"}``, see docs/certificates.md section 4). Without it a
    #: ``proven`` result has no certificate.
    lowering: Any = None

    def __post_init__(self) -> None:
        order, exponent = self.order, self.exponent
        if isinstance(order, bool) or not isinstance(order, int) or order < 4 or order & (order - 1):
            raise ValueError(f"order must be a power of two >= 4, got {order!r}")
        if isinstance(exponent, bool) or not isinstance(exponent, int) or exponent < 0:
            raise ValueError(f"exponent must be an integer >= 0, got {exponent!r}")

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.coefficients.shape[:-1])

    def to_dense(self) -> Any:
        """The array in floating point (complex numpy array): for display and diagnoses, never for a decision."""
        from qassert.core import _cyclo

        return _cyclo.to_complex(self.coefficients, self.order, self.exponent)


@dataclass(frozen=True, eq=False)
class StateClaim:
    """What ``assert_state`` asserts, as a proof engine receives it (operation ``state_proof``).

    ``circuit`` is the ``QuantumCircuit`` as given: static, unitary, without a
    transpiler layout (final measurements are ignored). ``target`` is a named
    state, a ``QuantumCircuit`` on ``len(qubits)`` qubits, or a
    ``{bitstring: probability}`` dict. ``qubits`` are the compared qubits
    (None: all, in order). The claim is the check's criterion at the ``atol``
    passed to ``prove_state``. ``within_auto_cost``: see :class:`EquivalenceClaim`.
    """

    circuit: Any
    target: Any
    qubits: tuple[int, ...] | None = None
    up_to_global_phase: bool = True
    within_auto_cost: bool = False

    @property
    def num_qubits(self) -> int:
        return int(getattr(self.circuit, "num_qubits", 0) or 0)


@dataclass(frozen=True, eq=False)
class EquivalenceClaim:
    """What ``equiv`` asserts, as a proof engine receives it (operation ``equivalence_proof``).

    ``a`` and ``b`` are the ``QuantumCircuit`` objects as given: static,
    unitary, without a transpiler layout (final measurements are ignored); the
    narrower one is taken to be padded with idle qubits. ``measured``: the
    comparison of measured circuits (``U_b = D U_a`` with ``D`` diagonal), in
    which ``up_to_global_phase`` plays no part.

    ``within_auto_cost`` is True when the check was not asked for this engine
    by name (``engine="auto"`` or ``"cross-check"``): an engine whose run time
    depends on more than its estimate could know should then report "not
    decided" rather than spend more than its ``Capability.auto_max_cost``
    (``phasepoly`` stops the expansion of monomials there). An engine is free
    to ignore it.
    """

    a: Any
    b: Any
    up_to_global_phase: bool = True
    measured: bool = False
    within_auto_cost: bool = False

    @property
    def num_qubits(self) -> int:
        return max(int(getattr(c, "num_qubits", 0) or 0) for c in (self.a, self.b))


@dataclass(frozen=True)
class ProofOutcome:
    """What a proof engine reports for one claim (operations ``state_proof`` / ``equivalence_proof``).

    ``verdict`` is ``"pass"`` or ``"fail"`` only when the engine has *proved*
    that the check's own criterion holds, respectively is violated, at the
    given ``atol``; ``None`` means "not decided" (``reason`` says why), and is
    the only thing an engine may report for a claim its method does not settle.
    ``evidence`` names the proof method (an evidence type of the ``qucert``
    format, ``docs/certificates.md`` part II). ``scope`` is ``"float"`` when
    the proof covers the circuits with their float angles, ``"interpreted"``
    when it covers them with the angles read as multiples of ``pi/2^k`` (the
    reading the ``exact`` engine applies). ``certificate`` (optional) builds
    the certificate from the evidence the decision was made with:
    ``certificate(sources)`` returns the certificate dict or raises an
    exception whose message says why there is none; ``sources`` is
    ``Request.sources`` of :mod:`qassert.certificate`. ``details`` is recorded
    as ``details.proof`` of the result.
    """

    verdict: str | None
    evidence: str
    scope: str | None = None
    reason: str | None = None
    certificate: Callable[[Any], Any] | None = None
    details: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.verdict not in ("pass", "fail", None):
            raise ValueError(f"a proof outcome is 'pass', 'fail' or None (not decided), got {self.verdict!r}")
        if self.verdict is not None and self.scope not in ("float", "interpreted"):
            raise ValueError(f"a decided proof outcome has scope 'float' or 'interpreted', got {self.scope!r}")

    @property
    def decided(self) -> bool:
        return self.verdict is not None


class EngineUnsupported(Exception):
    """Raised by an operation when the engine cannot handle this particular input.

    ``estimate`` should already have returned None for it; this is for what can
    only be found out while running (e.g. a composite instruction that turns
    out not to be unitary). ``detail`` may carry an engine-specific record.
    """

    def __init__(self, reason: str, detail: Any = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.detail = detail


class Engine(ABC):
    """Base class of every engine.

    A subclass sets ``name``, ``version``, ``implementation`` and
    ``capabilities``, implements :meth:`estimate`, and overrides the method of
    every operation it lists in ``capabilities``. See ``docs/engines.md`` for
    the contract in full.

    Attributes:
        name: unique, lower-case identifier (``[a-z0-9][a-z0-9_-]*``); used as ``engine="<name>"``.
        version: version of the code that does the work (reported in ``details.engine``).
        implementation: name of the underlying implementation. Two engines with the
            same ``implementation`` share code and are never paired by ``engine="cross-check"``.
        capabilities: ``{operation: Capability}``.
    """

    name: str = ""
    version: str = ""
    implementation: str = ""
    capabilities: Mapping[str, Capability] = {}

    # ---- declarations

    def supports(self, operation: str) -> bool:
        return operation in self.capabilities

    def guarantee(self, operation: str) -> str | None:
        """Declared guarantee for ``operation`` (None when it is not supported)."""
        cap = self.capabilities.get(operation)
        return None if cap is None else cap.guarantee

    @abstractmethod
    def estimate(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> float | None:
        """Cost of running ``operation`` on ``circuit``, or None when the engine cannot do it.

        ``circuit`` is a :class:`qassert.core._sim.Prepared` (a flat list of
        unitary operations) for every operation except ``"dynamic"``, where it is
        the ``qiskit.QuantumCircuit`` itself, and the proof operations, where it
        is the claim (:class:`StateClaim`, :class:`EquivalenceClaim`). ``num_qubits`` overrides the
        simulated width when the check simulates fewer or more wires than the
        circuit has. The cost unit is "complex amplitude updates" (one gate on a
        20-qubit statevector is about ``2**20``); it only has to be comparable
        between engines. The call must be cheap, deterministic, free of side
        effects, and must never raise for a well-formed circuit.

        None is definite: the engine will not be run. A number is a promise to
        try, not to succeed (see :class:`EngineUnsupported`).
        """

    def explain(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> str | None:
        """Why :meth:`estimate` returns None for this input, in one sentence (None: no specific reason).

        Optional. Used for the rejection reason in ``details.engine.selection``
        and in the QA906 message of a forced engine. Same rules as
        :meth:`estimate`: cheap, deterministic, no side effects.
        """
        return None

    def describe(self) -> dict[str, Any]:
        """JSON-serialisable description (used by ``qassert.engines.available(details=True)``)."""
        return {
            "name": self.name,
            "version": self.version,
            "implementation": self.implementation,
            "capabilities": [self.capabilities[op].to_dict() for op in sorted(self.capabilities)],
        }

    # ---- operations (override the ones listed in ``capabilities``)

    def statevector(self, prepared: Any, initial: Any = None) -> Any:
        """Final statevector (numpy array, little-endian) from |0...0> or from ``initial``."""
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{STATEVECTOR}'")

    def trajectory(self, prepared: Any) -> Iterator[tuple[Any, Any]]:
        """Yield ``(op, statevector)`` after each operation of ``prepared.ops``, in order.

        The global phase of the circuit is not applied (it is not observable in a trace).
        """
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{TRAJECTORY}'")

    def reduced_density(self, prepared: Any, qubits: Sequence[int]) -> Any:
        """Reduced density matrix of ``qubits`` (index bit ``j`` is ``qubits[j]``)."""
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{REDUCED_DENSITY}'")

    def probabilities(self, prepared: Any, qubits: Sequence[int] | None = None) -> Any:
        """Basis-state probabilities of ``qubits`` (all when None) as an array of length ``2**k``."""
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{PROBABILITIES}'")

    def unitary(self, prepared: Any) -> Any:
        """Full unitary matrix (rows are outputs), global phase included."""
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{UNITARY}'")

    def stabilizer_state(self, prepared: Any) -> Any:
        """A ``qiskit.quantum_info.StabilizerState`` (or an object with the same query methods)."""
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{STABILIZER_STATE}'")

    def equivalence(
        self, a: Any, b: Any, *, atol: float, timeout: float, tolerance_factor: float = 1.0
    ) -> EquivalenceOutcome:
        """Decide whether unitary circuits ``a`` and ``b`` (``QuantumCircuit``) are equivalent.

        ``atol`` bounds the operator-norm distance; ``tolerance_factor`` loosens
        it (the check re-runs with a factor > 1 to tell "different" from
        "different by about atol"). Must return within about ``timeout`` seconds
        and must not raise: report ``"timeout"`` / ``"error"`` instead.
        """
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{EQUIVALENCE}'")

    def simulate_dynamic(self, circuit: Any, **options: Any) -> Any:
        """Classical-quantum output of a dynamic circuit as a ``qassert.core._dynamic.Ensemble``.

        ``options`` are those of ``qassert.core._dynamic.simulate``.
        """
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{DYNAMIC}'")

    def query_state(self, prepared: Any) -> Any:
        """Final state from |0...0> as a :class:`QueryState` (wrapped in ``Bounded`` when approximate)."""
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{QUERY_STATE}'")

    def exact_state(self, prepared: Any, initial: Any = None) -> Any:
        """Final statevector as an :class:`ExactArray` of shape ``(2**n,)``, from |0...0> or from
        ``initial`` (an :class:`ExactArray`)."""
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{EXACT_STATE}'")

    def exact_unitary(self, prepared: Any) -> Any:
        """Full unitary as an :class:`ExactArray` of shape ``(2**n, 2**n)`` (rows are outputs), global
        phase included."""
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{EXACT_UNITARY}'")

    def prove_state(self, claim: StateClaim, *, atol: float) -> ProofOutcome:
        """Decide ``assert_state`` for ``claim`` at ``atol`` with a proof.

        Returns a :class:`ProofOutcome`: pass or fail only when proved, else
        not decided. Must not guess.
        """
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{STATE_PROOF}'")

    def prove_equivalence(self, claim: EquivalenceClaim, *, atol: float) -> ProofOutcome:
        """Decide ``equiv`` for ``claim`` at ``atol`` with a proof.

        Returns a :class:`ProofOutcome`: pass or fail only when proved, else
        not decided. Must not guess.
        """
        raise EngineUnsupported(f"engine '{self.name}' does not implement '{EQUIVALENCE_PROOF}'")


class QueryState(ABC):
    """What ``Engine.query_state`` returns: a state on ``num_qubits`` qubits that answers queries.

    The state need not be normalised: an approximate engine may return one
    whose norm is below 1 (truncation removes weight). Its ``error_bound``
    (``Bounded``) bounds the 2-norm distance to the exact, normalised state.
    Every query is computed on this state as it is, in floating point, and the
    global phase is included. ``other`` is always a state from the same
    engine. Qubit 0 is the least-significant bit of an outcome index.
    """

    num_qubits: int

    @abstractmethod
    def norm_squared(self) -> float:
        """<self|self>."""

    @abstractmethod
    def overlap(self, other: "QueryState") -> complex:
        """<self|other>."""

    @abstractmethod
    def difference_norm(self, other: "QueryState", coefficient: complex = 1.0) -> float:
        """``|| self - coefficient * other ||``, computed without cancellation (accurate when it is small)."""

    @abstractmethod
    def probabilities(self, outcomes: Sequence[int], qubits: Sequence[int]) -> list[float]:
        """``<self| P_x |self>`` for each outcome index ``x`` of ``qubits`` (bit ``j`` is ``qubits[j]``),
        the other qubits traced out."""

    @abstractmethod
    def project_zero(self, qubits: Sequence[int], *, drop: bool) -> "QueryState":
        """The state with ``qubits`` projected onto |0> (not renormalised).

        With ``drop=True`` those qubits are removed and the remaining ones keep their
        order (they must then be the highest-numbered qubits); with ``drop=False``
        the result is a state on all ``num_qubits`` qubits.
        """


_METHOD_OF = {
    STATEVECTOR: "statevector",
    TRAJECTORY: "trajectory",
    REDUCED_DENSITY: "reduced_density",
    PROBABILITIES: "probabilities",
    UNITARY: "unitary",
    STABILIZER_STATE: "stabilizer_state",
    EQUIVALENCE: "equivalence",
    DYNAMIC: "simulate_dynamic",
    QUERY_STATE: "query_state",
    EXACT_STATE: "exact_state",
    EXACT_UNITARY: "exact_unitary",
    STATE_PROOF: "prove_state",
    EQUIVALENCE_PROOF: "prove_equivalence",
}


def method_name(operation: str) -> str | None:
    """Name of the ``Engine`` method that implements ``operation`` (None for an unknown operation)."""
    return _METHOD_OF.get(operation)


def validate(engine: Any) -> list[str]:
    """Problems that make ``engine`` unusable (empty list: it conforms to the interface)."""
    import re

    problems: list[str] = []
    name = getattr(engine, "name", None)
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", name or ""):
        problems.append(f"name must match [a-z0-9][a-z0-9_-]*, got {name!r}")
    elif name in RESERVED_NAMES:
        problems.append(f"name {name!r} is reserved")
    for attr in ("version", "implementation"):
        value = getattr(engine, attr, None)
        if not isinstance(value, str) or not value:
            problems.append(f"{attr} must be a non-empty string, got {value!r}")
    caps = getattr(engine, "capabilities", None)
    if not isinstance(caps, Mapping) or not caps:
        problems.append("capabilities must be a non-empty mapping {operation: Capability}")
    else:
        for operation, cap in caps.items():
            if not isinstance(cap, Capability):
                problems.append(f"capabilities[{operation!r}] is not a Capability")
                continue
            if cap.operation != operation:
                problems.append(f"capabilities[{operation!r}] describes operation {cap.operation!r}")
            method = method_name(operation)
            if method is None:
                problems.append(f"unknown operation {operation!r}; expected one of {OPERATIONS}")
            elif not callable(getattr(engine, method, None)):
                problems.append(f"operation {operation!r} is declared but method {method}() is missing")
            elif getattr(type(engine), method, None) is getattr(Engine, method, None):
                problems.append(f"operation {operation!r} is declared but method {method}() is not implemented")
    if not callable(getattr(engine, "estimate", None)):
        problems.append("estimate(circuit, operation, *, num_qubits=None) is missing")
    return problems
