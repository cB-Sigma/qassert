"""Built-in engine ``qcec``: equivalence checking with MQT QCEC (decision diagrams / ZX calculus)."""

from __future__ import annotations

from typing import Any

from qassert.core import _sim
from qassert.core._sim import Prepared
from qassert.engines.base import EQUIVALENCE, Capability, Engine, EquivalenceOutcome

#: Extra seconds granted to the QCEC worker process for start-up.
QCEC_GRACE_SECONDS = 2.0
#: Fixed seed for QCEC's random stimuli (0 would mean "non-deterministic").
QCEC_SEED = 1
#: QCEC's identity test is not meaningful below this tolerance (double rounding).
QCEC_MIN_TOLERANCE = 1e-12


def qcec_options(atol: float, factor: float = 1.0) -> dict[str, Any]:
    """QCEC settings that make its tolerance match ``atol``.

    * ``trace_threshold``: the alternating checker accepts the final diagram as
      the identity when its entries are within this of 1 in phase/magnitude. For
      a small phase error rz(eps) it flags exactly ``eps/2 > trace_threshold``
      (measured), which is ``distance > trace_threshold`` in the operator-norm
      definition of ``equiv``.
    * ``fidelity_threshold``: the simulation checker reports a difference when a
      stimulus has ``1 - F > threshold``. A difference with distance ``<= atol``
      has ``1 - F <= atol**2``, so the threshold is never below that.
    """
    tol = max(atol * factor, QCEC_MIN_TOLERANCE)
    return {
        "trace_threshold": tol,
        "fidelity_threshold": float(min(max(1e-8, tol * tol), 0.5)),
    }


def run_qcec(a: Any, b: Any, timeout: float, **options: Any) -> tuple[str, str | None]:
    """Run QCEC in a killable worker. Returns (EquivalenceCriterion name | 'timeout' | 'error', message).

    QCEC runs its checkers in parallel and stops at the first conclusion. Two of them are
    incomplete: the ZX checker cannot prove a difference and random simulation cannot prove
    equivalence. When both finish before the complete (alternating decision-diagram) checker,
    which happens for small circuits on a busy machine, and the ZX checker did not reduce the
    circuit to the identity, QCEC returns ``no_information`` without waiting for the complete
    checker. That answer depends on thread timing, so it is not taken as final: the check is
    run once more in the remaining time without the ZX checker, where a conclusion can only come
    from a decision-diagram checker. The second answer replaces the first unless it is a timeout
    or an error.
    """
    import time

    try:
        from mqt.qcec import verify_with_hard_timeout
    except ImportError as exc:
        return "error", f"mqt.qcec is not available: {exc}"

    def attempt(seconds: float, **settings: Any) -> tuple[str, str | None]:
        try:
            result = verify_with_hard_timeout(
                a, b, seconds + QCEC_GRACE_SECONDS, timeout=float(seconds), seed=QCEC_SEED, **settings
            )
        except TimeoutError:
            return "timeout", f"QCEC did not finish within {timeout:g} s"
        except Exception as exc:  # noqa: BLE001 - worker failures must not crash the check
            lines = [line for line in str(exc).strip().splitlines() if line.strip()]
            return "error", lines[-1] if lines else type(exc).__name__
        return str(result.get("equivalence", "no_information")), None

    started = time.monotonic()
    outcome = attempt(timeout, **options)
    if outcome[0] == "no_information" and options.get("run_zx_checker", True):
        left = timeout - (time.monotonic() - started)
        if left > 0:
            again = attempt(left, **{**options, "run_zx_checker": False})
            if again[0] not in ("timeout", "error"):
                return again
    return outcome


def _qcec_version() -> str:
    try:
        from importlib import metadata

        return f"mqt.qcec-{metadata.version('mqt.qcec')}"
    except Exception:  # noqa: BLE001
        return "mqt.qcec-unknown"


class QcecEngine(Engine):
    """Equivalence decisions for unitary circuits of any gate set and width.

    "equivalent" / "not equivalent" are formal; QCEC's "probably ..." answers,
    timeouts and errors are heuristic and can never decide a check.
    """

    name = "qcec"
    implementation = "mqt-qcec"
    capabilities = {EQUIVALENCE: Capability(EQUIVALENCE, "formal", "any", None)}

    def __init__(self) -> None:
        self.version = _qcec_version()

    def estimate(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> float | None:
        if operation != EQUIVALENCE or not isinstance(circuit, Prepared) or circuit.unsupported is not None:
            return None
        if _sim.hides_nonunitary(circuit):
            return None
        if _sim.impersonated_gate(circuit) is not None:
            # QCEC's circuit importer identifies gates by name: a user-defined gate called "s" or
            # "cx" would be checked as the standard gate of that name
            return None
        n = circuit.num_qubits if num_qubits is None else int(num_qubits)
        # Decision-diagram sizes are not predictable from the circuit; this is a nominal figure
        # (a fixed start-up cost plus gates x qubits) that only serves to break ties.
        return 1e6 + (len(circuit.ops) + 1) * float(max(n, 1)) * 64.0

    def equivalence(
        self, a: Any, b: Any, *, atol: float, timeout: float, tolerance_factor: float = 1.0
    ) -> EquivalenceOutcome:
        criterion, message = run_qcec(a, b, timeout, **qcec_options(atol, tolerance_factor))
        return EquivalenceOutcome(criterion, message)
