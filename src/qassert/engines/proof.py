"""Proof engines: ``tableau``, ``phasepoly``, ``interval``, ``symbolic`` and ``zx``; guarantee ``proven``.

Each one is a proof method of the ``qucert`` certificate format, versions 1.1
to 1.3 (``docs/certificates.md`` parts II to IV), run as the *decision* of a
check instead of after it. The procedures are those of :mod:`qassert.core._certprove` (integers
and fractions only), the search for the evidence is
:mod:`qassert.core._cert11`:

``tableau``
    Evidence ``stabilizer-tableau`` (section 20): Pauli propagation and
    post-selected ``Z`` measurements. Circuits in *Clifford form*, up to 16384
    qubits. State claims up to a global phase (named state, target circuit,
    exact probabilities; any subset of the qubits); equivalence up to a global
    phase and of measured circuits.

``phasepoly``
    Evidence ``phase-polynomial`` (section 21): the canonical form ``U|x> =
    e^(i Phi(x)) |A x + b>`` of a circuit of ``x``, ``cx``, ``swap`` and
    diagonal gates with any angles, compared exactly (the Moebius criterion of
    section 21.3). Up to 16384 qubits. Equivalence only: with or without the
    global phase, and of measured circuits.

``interval``
    Evidence ``interval`` (section 18): fixed-point simulation with one global,
    proven error bound. Any gates and angles; state claims up to 16 qubits,
    equivalence (not of measured circuits) up to 8.

``symbolic``
    Evidence ``symbolic`` (section 19): an exact identity in the angles,
    proved by exact evaluations on a grid. Equivalence, pass only, up to 7
    qubits and 8 symbols. For circuits with unbound parameters it is the
    all-values proof of :mod:`qassert.core._params`.

``zx``
    Evidence ``zx-rewrite`` (part III, sections 29 to 37, and the rule ``pp``
    of part IV, sections 39 to 45): a derivation in the
    ZX calculus that rewrites the diagram of "circuit ``a``, then the inverse
    of circuit ``b``" to the identity. Any gate of the vocabulary with at most
    6 qubits per controlled gate, any angles, up to 16384 qubits. Equivalence
    up to a global phase, pass only: the derivation is *searched for*
    (:mod:`qassert.core._zxprove`), and a search that finds none says nothing
    about the circuits. ``auto`` therefore keeps this engine for the end
    (``Capability.auto_last_resort``): it runs where the check would otherwise
    be "inconclusive", for a few seconds at most (``ZX_AUTO_WORK``).

An operation of these engines takes a claim (:class:`StateClaim`,
:class:`EquivalenceClaim`: the circuits as given and what is asserted) and
returns a :class:`ProofOutcome`. It reports pass or fail only when the
procedure proves that verdict; anything else is "not decided", and the check
goes on to another engine or reports "inconclusive". The certificate of a
decided claim is built from the evidence the decision was made with.

``auto`` and ``cross-check`` use an engine of this module only when its
estimate is at most ``AUTO_MAX_COST`` (about a second of work); a forced
engine runs up to the work a certificate checker accepts (``2**32``, section
23), so that every decision it makes has a certificate that can be checked:
each engine holds the ``W`` of the certificate it would write against that
limit in its estimate, and a proof whose certificate would be beyond the
limits of the format is reported as "not decided" (``Proof.beyond_limits``).

``tableau`` and ``phasepoly`` read a circuit only as far as one of them could
use it (``_cert11.scouted``): a circuit with a gate outside both gate sets
costs the gates before it. The pass test of ``phasepoly`` may need many
monomials (section 21.3); a claim that did not ask for the engine by name
(``within_auto_cost``) gets as many as fit in ``AUTO_MAX_COST`` and "not
decided" beyond, a forced engine counts them in its estimate.

None of the engines has a time limit. ``qassert.run_check(timeout=)`` runs a
check that forces one of them in a worker process when its estimate is large
(``interval`` and ``symbolic`` always).
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

from qassert._version import __version__
from qassert.core import _cert11
from qassert.core import _certprove as _prove
from qassert.engines.base import (
    EQUIVALENCE_PROOF,
    STATE_PROOF,
    Capability,
    Engine,
    EngineUnsupported,
    EquivalenceClaim,
    ProofOutcome,
    StateClaim,
)

__all__ = ["AUTO_MAX_COST", "IntervalEngine", "PhasePolynomialEngine", "SymbolicEngine", "TableauEngine",
           "ZXEngine", "ZX_AUTO_MAX_COST", "ZX_AUTO_WORK"]

#: Largest estimate at which ``auto`` and ``cross-check`` use a proof engine. Costs are in "complex
#: amplitude updates" of the dense kernel (a few nanoseconds each), so this is about a second.
AUTO_MAX_COST = float(2**28)
#: Largest work (section 23 of the certificate format) a forced engine takes on: the checker's budget.
WORK_BUDGET = _cert11.WORK_BUDGET
_BUDGET: dict[str, Any] = {"interval": WORK_BUDGET, "stabilizer-tableau": WORK_BUDGET,
                           "phase-polynomial": WORK_BUDGET, "monomials": None}
#: Grid points of a ``symbolic`` proof (the checker accepts 4096; each is two exact unitaries).
SYMBOLIC_GRID = _cert11.EMIT_GRID

# Costs, in dense amplitude updates (about 4 ns each), fitted to measured run times of the procedures
# (scripts/bench_proof_engines.py and the calibration in DESIGN.md). They only have to put the estimates on
# the scale of the other engines and to keep `auto` to what takes about a second.
_COST_GATE = 2000.0  # reading one gate of the circuit
_COST_ANGLE = 4000.0  # reading one angle (exact rational arithmetic)
_COST_FIXED_POINT = 1.0  # per unit of the interval work of section 23 (one fixed-point amplitude is 72 units)
_COST_FIXED_POINT_UNITARY = 1.5  # the same for an equivalence (columns, then the test)
_COST_PRIMITIVE = 150.0  # one tableau primitive, plus per 64-bit word of a column:
_COST_PRIMITIVE_WORD = 1.2
_COST_ROWS = 5.0  # per bit of the tableau, to turn its columns into rows for post-selections
_COST_SELECT_ROW = 20.0  # per tableau row visited by a post-selection
_COST_PARITY = 1000.0  # one parity term of a phase polynomial, plus per 64-bit word of its mask:
_COST_PARITY_WORD = 2.0
_COST_MONOMIAL = 2500.0  # one monomial of the residue test of a phase-polynomial pass (section 21.3)
_COST_EXACT_POINT = 5.0e6  # one grid point of a symbolic proof, before its simulation
_COST_ZX_GATE = 12000.0  # translating one gate to a diagram, for the search and again for the replay
_COST_ZX_WORK = 100.0  # one unit of the work of a rewrite proof (section 34), searched and replayed
#: Work (section 34) up to which ``auto`` and ``cross-check`` search for a rewrite proof: two to three
#: seconds. That is more than ``AUTO_MAX_COST``, which the other proof engines keep to: this one runs only
#: where a check would otherwise end "inconclusive" (``Capability.auto_last_resort``), usually after an
#: equivalence checker has spent its time limit, and the widest pairs it then decides need the room.
ZX_AUTO_WORK = 2**23
#: Largest estimate at which ``auto`` and ``cross-check`` use the engine ``zx`` (about four seconds).
ZX_AUTO_MAX_COST = float(2**30)


def _reading(*gate_lists: Any) -> float:
    """Cost of lowering the circuits (done once, for the estimate; the run uses the same gate lists)."""
    gates = sum(len(gates) for gates in gate_lists)
    angles = sum(len(gate["a"]) for gates in gate_lists for gate in gates if "a" in gate)
    return _COST_GATE * gates + _COST_ANGLE * angles


def _reading_profiles(*profiles: Any) -> float:
    """The same from the profiles of circuits that were read to the end."""
    return _COST_GATE * sum(p.seen for p in profiles) + _COST_ANGLE * sum(p.angles for p in profiles)


class _Declined(Exception):
    """The engine cannot take this claim; the message is the reason."""


def _words(bits: int) -> int:
    return bits // 64 + 1


class _ProofEngine(Engine):
    """Common part: estimate / explain from one analysis of the claim, and the outcome of a search."""

    version = __version__
    implementation = "qassert-certprove"
    #: the evidence type of the certificate format this engine decides with
    method = ""
    #: the version of the format that has it
    qucert_version = _cert11.QUCERT_VERSION

    def _capability(self, operation: str, gate_set: str, limit: int, notes: str) -> Capability:
        return Capability(operation, "proven", gate_set, limit, notes=notes, auto_max_cost=AUTO_MAX_COST)

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info["settings"] = {"evidence": self.method, "qucert_version": self.qucert_version,
                            "auto_max_cost": AUTO_MAX_COST, "work_budget": WORK_BUDGET}
        return info

    # ---- declarations

    def _cost(self, claim: Any, operation: str) -> float:
        """Cost of deciding ``claim``; raises :class:`_Declined` (or ``_cert11.Declined``) with the reason."""
        raise NotImplementedError

    def _problem(self, claim: Any, operation: str) -> tuple[float | None, str | None]:
        cap = self.capabilities.get(operation)
        if cap is None:
            return None, f"the engine does not offer '{operation}'"
        expected = StateClaim if operation == STATE_PROOF else EquivalenceClaim
        if not isinstance(claim, expected):
            return None, f"'{operation}' takes a {expected.__name__}"
        if cap.max_qubits is not None and claim.num_qubits > cap.max_qubits:
            return None, f"{claim.num_qubits} qubits is above the engine's limit of {cap.max_qubits} for '{operation}'"
        try:
            return float(self._cost(claim, operation)), None
        except (_Declined, _cert11.Declined, _prove.GateSet) as exc:
            return None, str(exc)

    def estimate(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> float | None:
        return self._problem(circuit, operation)[0]

    def explain(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> str | None:
        return self._problem(circuit, operation)[1]

    # ---- claims

    @staticmethod
    def _state_parts(claim: StateClaim) -> tuple[int, list[dict[str, Any]], int, tuple[str, Any]]:
        """``(n, gates, k, target)`` of a state claim: ``target`` is ``("circuit", gates)`` or
        ``("probabilities", entries)``, the entries as exact numbers by outcome when they are exact (else a
        ``range`` of their number: the engine then does not decide, which is not for the estimate to say)."""
        from qiskit import QuantumCircuit

        from qassert.core import states

        n, gates = _cert11.lowered(claim.circuit, "the circuit")
        k = n if claim.qubits is None else len(claim.qubits)
        target = claim.target
        if isinstance(target, str):
            try:
                named = states._named_circuit(target.strip().lower(), k)
            except Exception as exc:  # noqa: BLE001 - the check reports a bad name itself
                raise _Declined(f"the named state '{target}' has no circuit on {k} qubit(s)") from exc
            if named is None:
                raise _Declined(f"the named state '{target}' on {k} qubits has no preparing circuit")
            return n, gates, k, ("circuit", _cert11.lowered(named, "the target")[1])
        if isinstance(target, QuantumCircuit):
            width, target_gates = _cert11.lowered(target, "the target circuit")
            if width != k:
                raise _Declined("the target circuit does not have one qubit per compared qubit")
            return n, gates, k, ("circuit", target_gates)
        if isinstance(target, dict):
            try:
                return n, gates, k, ("probabilities", _cert11.exact_entries(target, k))
            except _cert11.Declined:
                return n, gates, k, ("probabilities", range(len(target)))
        raise _Declined("a proof takes a named state, a target circuit or exact probabilities as target")

    @staticmethod
    def _pair(claim: EquivalenceClaim) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]]:
        na, ga = _cert11.lowered(claim.a, "circuit a")
        nb, gb = _cert11.lowered(claim.b, "circuit b")
        return max(na, nb), ga, gb

    # ---- operations

    def _outcome(self, proof: _cert11.Proof) -> ProofOutcome:
        if proof.verdict is None:
            return ProofOutcome(None, self.method, reason=proof.why_not())
        beyond = proof.beyond_limits()
        if beyond is not None:
            # (the estimates keep the engines from getting here; a decision is only reported with a proof
            # whose certificate a checker accepts)
            return ProofOutcome(None, self.method, reason=beyond)
        evidence = proof.evidence or {}
        details: dict[str, Any] = {
            "evidence": self.method,
            "scope": proof.scope,
            "format": f"qucert {self.qucert_version}",
            "specification": "docs/certificates.md, section " + {
                "interval": "18", "symbolic": "19", "stabilizer-tableau": "20", "phase-polynomial": "21",
                "zx-rewrite": "33"}[self.method],
            "angle_shift_bound": float(proof.data.get("delta", 0)),
        }
        for member in ("precision", "witness"):
            if member in evidence:
                details[member] = evidence[member]
        if self.method == "symbolic":
            details["symbols"] = len(evidence.get("symbols", ()))
            details["grid_points"] = proof.extra.get("points")
        if self.method == "zx-rewrite":
            if any(step[0] == "pp" for step in evidence["steps"]):  # the rule of format 1.3 (section 40)
                details["format"] = f"qucert {_cert11.QUCERT_VERSION_PP}"
                details["specification"] = "docs/certificates.md, sections 33 and 40"
            details["steps"] = len(evidence["steps"])
            details["work"] = proof.extra.get("work")
            details["spiders"] = proof.extra.get("spiders")
        return ProofOutcome(proof.verdict, self.method, proof.scope, None, proof.certificate, details)

    def _search(self, find: Any) -> ProofOutcome:
        try:
            return self._outcome(find())
        except _cert11.Declined as exc:
            raise EngineUnsupported(str(exc)) from exc

    def prove_state(self, claim: StateClaim, *, atol: float) -> ProofOutcome:
        if STATE_PROOF not in self.capabilities:
            return super().prove_state(claim, atol=atol)
        return self._search(lambda: _cert11.prove_state(
            claim.circuit, claim.target, atol=atol, up_to_global_phase=claim.up_to_global_phase,
            qubits=None if claim.qubits is None else list(claim.qubits), methods=(self.method,), budget=_BUDGET))

    def prove_equivalence(self, claim: EquivalenceClaim, *, atol: float) -> ProofOutcome:
        return self._search(lambda: _cert11.prove_equivalence(
            claim.a, claim.b, atol=atol, up_to_global_phase=claim.up_to_global_phase, measured=claim.measured,
            methods=(self.method,), budget=self._budget(claim), grids=(SYMBOLIC_GRID, SYMBOLIC_GRID)))

    def _budget(self, claim: Any) -> dict[str, Any]:
        return _BUDGET


def _work_limit(work: int, what: str) -> None:
    if work > WORK_BUDGET:
        raise _Declined(f"{what} would take an estimated work of {work}, above the 2^32 a certificate checker "
                        "accepts (docs/certificates.md, section 23)")


class TableauEngine(_ProofEngine):
    """Stabilizer tableaux (evidence ``stabilizer-tableau``): Clifford circuits up to 16384 qubits."""

    method = "stabilizer-tableau"

    def __init__(self, *, name: str = "tableau") -> None:
        self.name = name
        notes = ("proof by stabilizer tableaux (qucert 1.1 evidence 'stabilizer-tableau'); circuits in Clifford "
                 "form; claims up to a global phase; not decided: a pass in which the global phase counts")
        self.capabilities = {
            STATE_PROOF: self._capability(STATE_PROOF, "clifford-form", _cert11.WIDE_QUBITS, notes),
            EQUIVALENCE_PROOF: self._capability(EQUIVALENCE_PROOF, "clifford-form", _cert11.WIDE_QUBITS, notes),
        }

    @staticmethod
    def _clifford(circuit: Any, what: str, wanted: tuple[str, ...]) -> Any:
        """The profile of a circuit in Clifford form, read to the end; ``_Declined`` for any other."""
        profile = _cert11.scouted(circuit, what, wanted)
        reason = profile.why_outside(_cert11.CLIFFORD, what)
        if reason is not None:
            raise _Declined(reason)
        return profile

    def _cost(self, claim: Any, operation: str) -> float:
        if operation == STATE_PROOF:
            from qiskit import QuantumCircuit

            # (only this engine takes the state of a wide circuit: nothing lies beyond the first gate
            # that is not in Clifford form)
            wanted = (_cert11.CLIFFORD,)
            main = self._clifford(claim.circuit, "the circuit", wanted)
            if isinstance(claim.target, QuantumCircuit):
                self._clifford(claim.target, "the target circuit", wanted)
            n, gates, k, target = self._state_parts(claim)
            primitives = main.primitives
            lists = [gates]
            if target[0] == "circuit":
                try:
                    primitives += 2 * sum(len(_prove.clifford_ops(gate)) for gate in target[1])
                except _prove.GateSet as exc:
                    raise _Declined(f"the target circuit is not in Clifford form: {exc}") from exc
                lists.append(target[1])
                selections, entries = k, 0
            else:
                selections, entries = k * max(1, len(target[1])), len(target[1])
            _work_limit(_cert11.state_tableau_work(n, len(gates), target, k), "a tableau proof")
            return (_reading(*lists) + primitives * (_COST_PRIMITIVE + _COST_PRIMITIVE_WORD * _words(2 * n))
                    + _COST_ROWS * (2 * n) ** 2 + _COST_SELECT_ROW * (selections + entries) * 2 * n)
        pa = self._clifford(claim.a, "circuit a", _WIDE_EQUIVALENCE)
        pb = self._clifford(claim.b, "circuit b", _WIDE_EQUIVALENCE)
        n = max(pa.n, pb.n)
        _work_limit(_cert11.equivalence_tableau_work(n, len(pa.gates), len(pb.gates)), "a tableau proof")
        return _reading_profiles(pa, pb) + (pa.primitives + pb.primitives) * (
            _COST_PRIMITIVE + _COST_PRIMITIVE_WORD * _words(2 * n))


#: The gate sets of the engines that take an equivalence of any width: a circuit is read as far as one of
#: them could use it (``_cert11.scouted``).
_WIDE_EQUIVALENCE = (_cert11.CLIFFORD, _cert11.PHASE_POLYNOMIAL)


class PhasePolynomialEngine(_ProofEngine):
    """Phase polynomials (evidence ``phase-polynomial``): ``x``, ``cx``, ``swap`` and diagonal gates with any
    angles, up to 16384 qubits."""

    method = "phase-polynomial"

    def __init__(self, *, name: str = "phasepoly") -> None:
        self.name = name
        notes = ("proof by phase polynomials (qucert 1.1 evidence 'phase-polynomial'); circuits of x, cx, swap "
                 "and diagonal gates (z s t p rz rzz cz cp ccz ..., any angles); a fail needs a witness input, "
                 "which a search may not find")
        self.capabilities = {
            EQUIVALENCE_PROOF: self._capability(EQUIVALENCE_PROOF, "cnot+diagonal", _cert11.WIDE_QUBITS, notes),
        }

    def _analysis(self, claim: Any) -> dict[str, Any]:
        """What deciding ``claim`` takes; ``_Declined`` for circuits outside the gate set.

        ``base``: the cost of the canonical forms. ``cap``: the monomials the pass test may expand (None:
        all of them, for a claim that asks for this engine by name). ``expanded``: the monomials it will
        expand, worked out from the canonical forms when there is no cap (they are kept for the run)."""
        profiles = []
        for circuit, what in ((claim.a, "circuit a"), (claim.b, "circuit b")):
            profiles.append((_cert11.scouted(circuit, what, _WIDE_EQUIVALENCE), what))
        for profile, what in profiles:
            reason = profile.why_outside(_cert11.PHASE_POLYNOMIAL, what)
            if reason is not None:
                raise _Declined(reason)
        (pa, _), (pb, _) = profiles
        n = max(pa.n, pb.n)
        measured, within = bool(claim.measured), bool(getattr(claim, "within_auto_cost", False))
        return _cert11.recalled(pa.gates, pb.gates, ("phasepoly-analysis", measured, within),
                                lambda: self._analyse(pa, pb, n, measured, within))

    @staticmethod
    def _analyse(pa: Any, pb: Any, n: int, measured: bool, within: bool) -> dict[str, Any]:
        base = _reading_profiles(pa, pb) + (pa.terms + pb.terms) * (_COST_PARITY + _COST_PARITY_WORD * _words(n))
        cap = int(max(0.0, AUTO_MAX_COST - base) / _COST_MONOMIAL) if within else None
        found = {"n": n, "base": base, "cap": cap, "terms": pa.terms + pb.terms, "monomials": 0, "expanded": 0}
        if within:
            # for `auto` and `cross-check` the estimate stays what reading the circuits tells: the run stops
            # the expansion at `cap`, so that the whole stays within AUTO_MAX_COST
            return found
        fa, fb = _cert11.phase_forms(pa.gates, pb.gates, n)
        found["terms"] = fa.terms + fb.terms
        if measured or fa.mask != fb.mask or fa.const != fb.const:
            return found  # decided by the linear parts
        rational_equal, residue, monomials = _prove._residue(fa, fb)
        found["monomials"] = monomials
        if not rational_equal or monomials > _prove.MAX_MONOMIALS:
            return found  # the pass test ends before any monomial is expanded
        expanded = 0
        for count in _prove._residue_sizes(residue)[1:]:
            if cap is not None and expanded + count > cap:
                break
            expanded += count
        found["expanded"] = expanded
        return found

    def _cost(self, claim: Any, operation: str) -> float:
        found = self._analysis(claim)
        # (the monomials count for the work of a pass only; a certificate of a fail does not hold them)
        _work_limit(_cert11.phase_polynomial_work(found["n"], found["terms"], found["expanded"]),
                    "a phase-polynomial proof")
        return found["base"] + _COST_MONOMIAL * found["expanded"]

    def _budget(self, claim: Any) -> dict[str, Any]:
        if not getattr(claim, "within_auto_cost", False):
            return _BUDGET
        try:
            cap = self._analysis(claim)["cap"]
        except (_Declined, _cert11.Declined, _prove.GateSet):
            cap = 0
        return dict(_BUDGET, monomials=cap)


class IntervalEngine(_ProofEngine):
    """Fixed-point simulation with a proven error bound (evidence ``interval``): any gates and angles; states
    up to 16 qubits, equivalence up to 8."""

    method = "interval"

    def __init__(self, *, name: str = "interval") -> None:
        self.name = name
        notes = ("proof by fixed-point simulation with a rigorous error bound (qucert 1.1 evidence 'interval', "
                 f"{_cert11.PRECISION} bits); decides only when the measured distance is further from atol than "
                 "the bound; the equivalence pass test bounds the operator distance by the Frobenius norm")
        self.capabilities = {
            STATE_PROOF: self._capability(STATE_PROOF, "any", _cert11.LIMIT_INTERVAL_STATE, notes),
            EQUIVALENCE_PROOF: self._capability(EQUIVALENCE_PROOF, "any", _cert11.LIMIT_INTERVAL_UNITARY, notes),
        }

    @staticmethod
    def _work(n: int, gates: list[dict[str, Any]], what: str) -> int:
        if _prove.epsilon(gates, n, _cert11.PRECISION) > Fraction(1, 4):
            raise _Declined(f"{what} is too long for a fixed-point simulation at {_cert11.PRECISION} bits")
        return _cert11._interval_work({"num_qubits": n, "gates": gates}, _cert11.PRECISION)

    def _cost(self, claim: Any, operation: str) -> float:
        if operation == STATE_PROOF:
            n, gates, k, target = self._state_parts(claim)
            work = self._work(n, gates, "the circuit")
            lists = [gates]
            if target[0] == "circuit":
                work += self._work(k, target[1], "the target circuit")
                lists.append(target[1])
            elif isinstance(target[1], dict):
                long_work, common_words = _cert11.probabilities_work(
                    target[1][y].denominator for y in sorted(target[1]))
                work += long_work + 2**k * common_words
            _work_limit(work, "the fixed-point simulation")
            return _reading(*lists) + _COST_FIXED_POINT * work
        if claim.measured:
            raise _Declined("a fixed-point simulation does not decide the comparison of measured circuits")
        n, ga, gb = self._pair(claim)
        work = (self._work(n, ga, "circuit a") + self._work(n, gb, "circuit b")) * 2**n
        _work_limit(work, "the fixed-point simulation")
        return _reading(ga, gb) + _COST_FIXED_POINT_UNITARY * work


class SymbolicEngine(_ProofEngine):
    """Exact identities in the angles (evidence ``symbolic``): equivalence, pass only, up to 7 qubits."""

    method = "symbolic"
    #: the grid points are evaluated by the exact kernel (engine ``exact``), which this engine is therefore
    #: never cross-checked against
    implementation = "qassert-exact"

    def __init__(self, *, name: str = "symbolic") -> None:
        self.name = name
        notes = ("proof of an exact identity in the angles by exact evaluations on a grid (qucert 1.1 evidence "
                 "'symbolic'); it proves a pass only; with unbound parameters it is the proof for all parameter "
                 "values; needs the engine 'exact'")
        self.capabilities = {
            EQUIVALENCE_PROOF: self._capability(EQUIVALENCE_PROOF, "any", _cert11.LIMIT_SYMBOLIC_QUBITS, notes),
        }

    def _cost(self, claim: Any, operation: str) -> float:
        n, ga, gb = self._pair(claim)
        strict = not claim.up_to_global_phase and not claim.measured
        try:
            plan = _cert11.symbolic_plan(ga, gb, n, strict, SYMBOLIC_GRID)
        except _cert11._TooMuch as exc:
            raise _Declined(f"no proof of an exact identity in the angles: {exc}") from exc
        _work_limit(plan["work"], "the proof of an exact identity")
        d = plan["order"] // 2
        per_point = _COST_EXACT_POINT + (len(ga) + len(gb) + 2 + 2 * d) * 4.0**n * d * 64.0
        return _reading(ga, gb) + plan["points"] * per_point


class ZXEngine(_ProofEngine):
    """Rewrite proofs in the ZX calculus (evidence ``zx-rewrite``, qucert 1.2, and 1.3 for a derivation
    that uses the rule ``pp``): equivalence up to a global phase, pass only, any gates and angles, up to
    16384 qubits."""

    method = "zx-rewrite"
    qucert_version = _cert11.QUCERT_VERSION_ZX
    #: its own diagrams and rules; nothing of the other proof methods
    implementation = "qassert-zx"

    def __init__(self, *, name: str = "zx") -> None:
        self.name = name
        notes = ("proof by a derivation in the ZX calculus (qucert 1.2 evidence 'zx-rewrite'; a file of version 1.3 "
                 "when the derivation needs the rule 'pp'): the diagram of "
                 "'a, then the inverse of b' is rewritten to the identity; any gates (at most 6 qubits per "
                 "controlled gate) and angles; equivalence up to a global phase, pass only; the derivation is "
                 "searched for, and none found says nothing about the circuits; 'auto' uses it only where no "
                 "other engine decides")
        self.capabilities = {
            EQUIVALENCE_PROOF: Capability(EQUIVALENCE_PROOF, "proven", "any", _cert11.WIDE_QUBITS, notes=notes,
                                          auto_max_cost=ZX_AUTO_MAX_COST, auto_last_resort=True),
        }

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info["settings"]["auto_work"] = ZX_AUTO_WORK
        info["settings"]["auto_max_cost"] = ZX_AUTO_MAX_COST
        return info

    def _cost(self, claim: Any, operation: str) -> float:
        from qassert.core import _zx

        if claim.measured:
            raise _Declined("a rewrite proof does not decide the comparison of measured circuits")
        if not claim.up_to_global_phase:
            raise _Declined("a rewrite proof is up to a global phase; it does not decide a claim in which the "
                            "phase counts")
        n, ga, gb = self._pair(claim)
        for gates, what in ((ga, "circuit a"), (gb, "circuit b")):
            for gate in gates:
                if _zx.factors(gate) > _zx.MAX_FACTORS:
                    raise _Declined(f"{what} has a controlled '{gate['g']}' gate on more than {_zx.MAX_FACTORS} "
                                    "qubits, which is outside the gate set of a rewrite proof")
        gates = len(ga) + len(gb)
        limit = ZX_AUTO_WORK if getattr(claim, "within_auto_cost", False) else WORK_BUDGET
        # (what the search will take is not known before it is made; the run stops at `limit`)
        return _reading(ga, gb) + _COST_ZX_GATE * gates + _COST_ZX_WORK * min(limit, 64 * gates + 2 * n)

    def _budget(self, claim: Any) -> dict[str, Any]:
        return dict(_BUDGET, **{"zx-rewrite": ZX_AUTO_WORK if getattr(claim, "within_auto_cost", False)
                                else WORK_BUDGET})
