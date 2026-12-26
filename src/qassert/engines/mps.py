"""Engine ``mps``: matrix-product-state simulation with a rigorous error bound.

The simulator is :mod:`qassert.core._mps` (numpy only; the error bound is
derived there): after a circuit, ``||psi - phi||_2 <= sum_t sqrt(delta_t)``, the
sum running over every SVD split, ``delta_t`` being the weight it discarded.

Guarantee ``bounded``
    Every result is ``Bounded(value, error_bound)``. With no truncation at all
    the bound is exactly 0 and the verdict rule decides as for an exact engine;
    otherwise a check passes only when ``distance + error_bound <= atol``. The
    engine is never ``exact``: whether it truncates depends on the circuit.

Operations
    * ``query_state`` (any width): the final MPS as a
      :class:`qassert.engines.base.QueryState`. ``assert_state`` uses it for
      unitary circuits wider than the dense limit that are not Clifford
      circuits (the third strategy, after ``statevector`` and
      ``stabilizer_state``).
    * ``statevector`` (up to 24 qubits): the MPS contracted to a dense vector.
      Never chosen by ``auto`` (the dense engines are exact there); used when
      forced, and by ``engine="cross-check"`` as an independent second
      implementation (``implementation = "qassert-mps"``: it shares only gate
      matrices with the dense kernel, not the simulation).

Settings (constructor arguments, else environment variables, else defaults):
``max_bond`` / ``QASSERT_MPS_MAX_BOND`` (256), ``cutoff`` / ``QASSERT_MPS_CUTOFF``
(1e-24: discarded weight per split that is dropped without ``max_bond`` forcing
it). A run stops early, and the check is inconclusive, once the bound exceeds
1 (no comparison could be decided from it).

Why not quimb or Aer's MPS method: the bound needs, for every truncation, the
weight discarded by an SVD made with the rest of the MPS in canonical form.
quimb's ``CircuitMPS`` reports ``1 - ||phi||^2`` as an error *estimate* and
applies gates on three or more qubits by MPO compression; Aer's
``matrix_product_state`` method keeps its own (Vidal) form internally. Neither
documents per-truncation errors with that property, and recovering them
afterwards from overlaps loses about 1e-8 per gate to cancellation. qassert's
own kernel keeps the canonical form explicitly, so the bound holds by
construction (and is tested against dense simulation).
"""

from __future__ import annotations

import math
import os
from typing import Any, Sequence

from qassert._version import __version__
from qassert.core import _mps, _sim
from qassert.core._sim import Prepared
from qassert.engines.base import (
    QUERY_STATE,
    STATEVECTOR,
    Bounded,
    Capability,
    Engine,
    EngineUnsupported,
    QueryState,
)

MAX_BOND_ENV = "QASSERT_MPS_MAX_BOND"
CUTOFF_ENV = "QASSERT_MPS_CUTOFF"


def _env_number(name: str, cast: Any, default: Any, valid: Any) -> Any:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError:
        return default
    return value if valid(value) else default


class MpsQueryState(QueryState):
    """:class:`QueryState` of an MPS (see :mod:`qassert.core._mps`)."""

    def __init__(self, mps: _mps.MPS, info: dict[str, Any] | None = None) -> None:
        self.mps = mps
        self.num_qubits = mps.num_qubits
        self.info = dict(info or {})

    def _peer(self, other: Any) -> _mps.MPS:
        if not isinstance(other, MpsQueryState):
            raise TypeError("an MPS state can only be compared with another MPS state")
        return other.mps

    def norm_squared(self) -> float:
        return self.mps.norm_squared()

    def overlap(self, other: QueryState) -> complex:
        return self.mps.overlap(self._peer(other))

    def difference_norm(self, other: QueryState, coefficient: complex = 1.0) -> float:
        return self.mps.difference_norm(self._peer(other), coefficient)

    def probabilities(self, outcomes: Sequence[int], qubits: Sequence[int]) -> list[float]:
        return self.mps.probabilities(outcomes, qubits)

    def project_zero(self, qubits: Sequence[int], *, drop: bool) -> "MpsQueryState":
        return MpsQueryState(self.mps.project_zero(qubits, drop=drop), self.info)


class MpsEngine(Engine):
    """Matrix-product-state simulation of unitary circuits; guarantee ``bounded``."""

    implementation = "qassert-mps"
    version = __version__

    def __init__(self, *, name: str = "mps", max_bond: int | None = None, cutoff: float | None = None) -> None:
        self.name = name
        self._max_bond = max_bond
        self._cutoff = cutoff
        dense = _sim.MAX_STATEVECTOR_QUBITS
        self.capabilities = {
            QUERY_STATE: Capability(
                QUERY_STATE, "bounded", "any", None, auto_min_qubits=dense + 1,
                notes="error bound: sum over SVD splits of sqrt(discarded weight); auto uses it from "
                f"{dense + 1} qubits",
            ),
            STATEVECTOR: Capability(
                STATEVECTOR, "bounded", "any", dense, auto_min_qubits=dense + 1,
                notes="never chosen by auto (exact dense engines cover this width)",
            ),
        }

    # ---- settings

    @property
    def max_bond(self) -> int:
        if self._max_bond is not None:
            return int(self._max_bond)
        return _env_number(MAX_BOND_ENV, int, _mps.DEFAULT_MAX_BOND, lambda v: v >= 1)

    @property
    def cutoff(self) -> float:
        if self._cutoff is not None:
            return float(self._cutoff)
        return _env_number(CUTOFF_ENV, float, _mps.DEFAULT_CUTOFF, lambda v: math.isfinite(v) and v >= 0)

    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info["settings"] = {"max_bond": self.max_bond, "cutoff": self.cutoff}
        return info

    # ---- declarations

    def estimate(self, circuit: Any, operation: str, *, num_qubits: int | None = None) -> float | None:
        cap = self.capabilities.get(operation)
        if cap is None or not isinstance(circuit, Prepared) or circuit.unsupported is not None:
            return None
        n = circuit.num_qubits if num_qubits is None else int(num_qubits)
        if cap.max_qubits is not None and n > cap.max_qubits:
            return None
        if _sim.hides_nonunitary(circuit):
            return None
        # nominal: every gate may cost an SVD of a (2 chi) x (2 chi) matrix and swaps along the chain
        chi = float(self.max_bond)
        cost = (len(circuit.ops) + 1) * float(max(n, 1)) * 8.0 * chi * chi
        if operation == STATEVECTOR:
            cost += 2.0**n
        return cost

    # ---- operations

    def _run(self, prepared: Prepared) -> _mps.Run:
        simulator = _mps.Simulator(max_bond=self.max_bond, cutoff=self.cutoff)
        try:
            return simulator.run(prepared)
        except _mps.MpsUnsupported as exc:
            raise EngineUnsupported(str(exc)) from exc

    def statevector(self, prepared: Prepared, initial: Any = None) -> Bounded:
        if initial is not None:
            raise EngineUnsupported("the MPS engine only simulates from |0...0>")
        run = self._run(prepared)
        return Bounded(run.state.to_dense(), run.error_bound)

    def query_state(self, prepared: Prepared) -> Bounded:
        run = self._run(prepared)
        info = run.info()
        info["settings"] = {"max_bond": self.max_bond, "cutoff": self.cutoff}
        return Bounded(MpsQueryState(run.state, info), run.error_bound)
