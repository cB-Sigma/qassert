"""Engine ``exact``: simulation in exact arithmetic; guarantee ``proven``.

Amplitudes are elements of ``Z[1/2][zeta_N]``, ``zeta_N = exp(2 pi i / N)``
with ``N`` a power of two: integers (arbitrary precision) over a power of two.
No floating-point number takes part in the simulation or, in the checks, in
the decision (see :mod:`qassert.core._cyclo`, :mod:`qassert.core._exactsim`
and :mod:`qassert.core._exactcheck`).

Gate set (``clifford+t+pi/2^k``)
    Clifford gates, T, and every phase or rotation whose angle is a multiple
    of ``pi / 2**k`` with ``k <= max_k``: ``p u1 rz rx ry r u u2 u3 rzz``,
    their controlled versions (``cp crz cu ...``, open controls, ``ccx mcx
    mcphase cswap``, ...) and anything whose definition reduces to these
    (``rxx``, ``ecr``, ``QFTGate``, user-defined gates). The ring order is the
    smallest ``N`` that holds every phase of the circuit (``N = 8`` for
    Clifford+T; ``rz(pi/2**k)`` needs ``N = 2**(k+2)``, ``p(pi/2**k)`` needs
    ``N = 2**(k+1)``).

The one interpretation step
    Qiskit stores angles as floats, and no non-zero float *is* a rational
    multiple of pi. An angle is read as ``pi m / 2**k`` only when it lies
    within ``_cyclo.ANGLE_TOLERANCE_ULPS`` (8) units in the last place of it
    and that tolerance is at most ``1 / _cyclo.GRID_TO_TOLERANCE`` (2**-20) of
    the grid spacing ``pi / 2**max_k`` (so not for huge angles); any other
    angle makes the engine decline the circuit (``estimate`` returns
    None; ``explain`` says which angle). Every angle read this way is listed
    in ``ExactArray.interpretations`` and ends up in ``details.exact`` of the
    result. A gate defined by a float matrix (``UnitaryGate``) is declined.

Operations
    ``exact_state`` (up to ``MAX_STATE_QUBITS`` qubits) and ``exact_unitary``
    (up to ``MAX_UNITARY_QUBITS``), both further limited by the ring: with
    ``d = N / 2`` integer coefficients per amplitude, ``entries * d`` must not
    exceed ``MAX_COEFFICIENTS`` and ``entries * d**2`` (the work of an exact
    norm or overlap) must not exceed ``MAX_WORK``.

Selection
    ``engine="auto"`` does not use this engine unless ``QASSERT_EXACT_AUTO=1``
    (or ``ExactEngine(auto=True)``): it is opt-in with ``engine="exact"`` and
    takes part in ``engine="cross-check"``. See DESIGN.md for the reasons.

Settings (constructor arguments, else environment variables, else defaults):
``max_k`` / ``QASSERT_EXACT_MAX_K`` (10), ``auto`` / ``QASSERT_EXACT_AUTO`` (off).
"""

from __future__ import annotations

import os
from typing import Any

from qassert._version import __version__
from qassert.core import _cyclo, _exactsim
from qassert.core._sim import Prepared
from qassert.engines.base import EXACT_STATE, EXACT_UNITARY, Capability, Engine, EngineUnsupported, ExactArray

MAX_K_ENV = "QASSERT_EXACT_MAX_K"
AUTO_ENV = "QASSERT_EXACT_AUTO"

#: Angles are read as multiples of ``pi / 2**k`` for ``k`` up to this (default).
DEFAULT_MAX_K = 10
#: Largest ``max_k`` accepted (the grid must stay far coarser than a float's resolution).
MAX_MAX_K = 24
#: Hard width limits.
MAX_STATE_QUBITS = 14
MAX_UNITARY_QUBITS = 7
#: Largest number of integer coefficients in a result (entries times ``d``).
MAX_COEFFICIENTS = 2**22
#: Largest ``entries * d**2``: the work of an exact norm, overlap or proportionality test.
MAX_WORK = 2**26
#: With ``QASSERT_EXACT_AUTO=1``: widths up to which ``auto`` uses the engine.
AUTO_STATE_QUBITS = 12
AUTO_UNITARY_QUBITS = 6
#: ``Capability.auto_min_qubits`` of an engine `auto` must never consider (no circuit is that wide),
#: so that it is neither a candidate nor listed as rejected at any width.
NEVER_AUTO = 2**31 - 1
#: Cost of one exact coefficient update relative to one complex-float amplitude update.
_SLOWDOWN = 64.0


def _truthy(raw: str) -> bool:
    return raw.strip().lower() in ("1", "true", "yes", "on")


class ExactEngine(Engine):
    """Exact simulation of Clifford+T+``pi/2**k`` circuits; guarantee ``proven``."""

    implementation = "qassert-exact"
    version = __version__

    def __init__(self, *, name: str = "exact", max_k: int | None = None, auto: bool | None = None) -> None:
        self.name = name
        if max_k is not None and (isinstance(max_k, bool) or not isinstance(max_k, int) or not 0 <= max_k <= MAX_MAX_K):
            raise ValueError(f"max_k must be an integer in 0..{MAX_MAX_K}, got {max_k!r}")
        self._max_k = max_k
        self.auto = _truthy(os.environ.get(AUTO_ENV, "")) if auto is None else bool(auto)
        notes = (
            "exact arithmetic in Z[1/2][zeta_N]; float angles are read as pi*m/2^k only at machine precision and "
            "listed in details.exact; "
            + ("used by auto" if self.auto else f"not used by auto (set {AUTO_ENV}=1), use engine='exact' or 'cross-check'")
        )

        def capability(operation: str, limit: int) -> Capability:
            return Capability(
                operation, "proven", "clifford+t+pi/2^k", limit, notes=notes,
                auto_min_qubits=None if self.auto else NEVER_AUTO,
            )

        self.capabilities = {
            EXACT_STATE: capability(EXACT_STATE, MAX_STATE_QUBITS),
            EXACT_UNITARY: capability(EXACT_UNITARY, MAX_UNITARY_QUBITS),
        }
        # the last few compiled circuits: estimate() and the operation compile the same Prepared
        self._compiled: list[tuple[Prepared, tuple[Any, ...], Any]] = []

    # ---- settings

    @property
    def max_k(self) -> int:
        if self._max_k is not None:
            return self._max_k
        raw = os.environ.get(MAX_K_ENV, "").strip()
        try:
            value = int(raw)
        except ValueError:
            return DEFAULT_MAX_K
        return value if 0 <= value <= MAX_MAX_K else DEFAULT_MAX_K

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info["settings"] = {
            "max_k": self.max_k,
            "auto": self.auto,
            "angle_tolerance_ulps": _cyclo.ANGLE_TOLERANCE_ULPS,
            "grid_to_tolerance": _cyclo.GRID_TO_TOLERANCE,
            "max_coefficients": MAX_COEFFICIENTS,
            "max_work": MAX_WORK,
        }
        return info

    # ---- declarations

    def _compile(self, prepared: Prepared) -> Any:
        """The compiled program, or the ``Declined`` that explains why there is none."""
        key = (self.max_k, len(prepared.ops), prepared.num_qubits, prepared.global_phase)
        for known, known_key, outcome in self._compiled:
            if known is prepared and known_key == key:
                return outcome
        try:
            outcome: Any = _exactsim.compile_circuit(prepared, self.max_k)
        except _exactsim.Declined as exc:
            outcome = exc
        self._compiled.append((prepared, key, outcome))
        del self._compiled[:-8]
        return outcome

    def _problem(self, circuit: Any, operation: str, num_qubits: int | None) -> tuple[Any, str | None]:
        """``(program, None)`` when the input can be run, else ``(None, reason)``."""
        cap = self.capabilities.get(operation)
        if cap is None:
            return None, f"the engine does not offer '{operation}'"
        if not isinstance(circuit, Prepared):
            return None, "the input is not a unitary circuit"
        if circuit.unsupported is not None:
            return None, circuit.unsupported.reason
        n = circuit.num_qubits
        if num_qubits is not None and int(num_qubits) != n:
            return None, "the engine simulates exactly the circuit's own qubits"
        if cap.max_qubits is not None and n > cap.max_qubits:
            return None, f"{n} qubits is above the engine's limit of {cap.max_qubits} for '{operation}'"
        program = self._compile(circuit)
        if isinstance(program, _exactsim.Declined):
            return None, str(program)
        d = _cyclo.degree(program.order)
        entries = 4**n if operation == EXACT_UNITARY else 2**n
        if entries * d > MAX_COEFFICIENTS or entries * d * d > MAX_WORK:
            return None, (
                f"the circuit needs the ring of order {program.order} ({d} integers per amplitude), which is too "
                f"large at {n} qubits for '{operation}'"
            )
        return program, None

    def estimate(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> float | None:
        program, reason = self._problem(circuit, operation, num_qubits)
        if reason is not None:
            return None
        n = circuit.num_qubits
        entries = 4.0**n if operation == EXACT_UNITARY else 2.0**n
        d = float(_cyclo.degree(program.order))
        return (len(program.gates) + 1 + d) * entries * d * _SLOWDOWN

    def explain(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> str | None:
        return self._problem(circuit, operation, num_qubits)[1]

    # ---- operations

    def _program(self, prepared: Prepared, operation: str) -> Any:
        program, reason = self._problem(prepared, operation, None)
        if reason is not None:
            raise EngineUnsupported(reason)
        return program

    def _lowering(self, program: Any) -> dict[str, Any]:
        """The compiled circuit as the certificate format's gate list, with the ``max_k`` it was read under."""
        return {"num_qubits": int(program.num_qubits), "gates": program.lowered, "max_k": int(program.max_k)}

    def exact_state(self, prepared: Prepared, initial: Any = None) -> ExactArray:
        program = self._program(prepared, EXACT_STATE)
        start = None
        notes: tuple[Any, ...] = ()
        if initial is not None:
            if not isinstance(initial, ExactArray):
                raise EngineUnsupported("the exact engine needs an exact initial state (an ExactArray)")
            if _cyclo.degree(initial.order) * 2**prepared.num_qubits > MAX_COEFFICIENTS:
                raise EngineUnsupported("the initial state's ring is too large at this width")
            start = (initial.coefficients, initial.order, initial.exponent)
            notes = tuple(initial.interpretations)
        coefficients, order, exponent = _exactsim.run(program, initial=start)
        # (a state continued from another one is not the circuit's state from |0...0>: no gate list)
        lowering = self._lowering(program) if initial is None else None
        return ExactArray(coefficients, order, exponent, notes + tuple(program.interpretations), lowering)

    def exact_unitary(self, prepared: Prepared) -> ExactArray:
        program = self._program(prepared, EXACT_UNITARY)
        coefficients, order, exponent = _exactsim.run(program, columns=True)
        return ExactArray(coefficients, order, exponent, tuple(program.interpretations), self._lowering(program))
