"""Pluggable simulation and verification engines.

Quick reference::

    import qassert.engines as engines

    engines.available()               # ['statevector', 'stabilizer', 'qcec', 'branch', 'exact', 'mps',
                                      #  'tableau', 'phasepoly', 'interval', 'symbolic', 'zx', ...]
    engines.available(details=True)   # capabilities, sources, and plugins that failed to load
    engines.get("statevector")        # the engine object
    engines.register(MyEngine())      # add an engine for this process

    qassert.assert_state(qc, "ghz", engine="stabilizer")
    qassert.equiv(a, b, engine="cross-check")

Third-party packages add engines through the entry-point group
``qassert.engines``; see ``docs/engines.md``. The interface is in
:mod:`qassert.engines.base`, the verdict rule in :mod:`qassert.engines.verdict`
and the selection algorithm in :mod:`qassert.engines.select`.

Importing this package is cheap (no qiskit, numpy or mqt import); engines are
loaded on first use.
"""

from __future__ import annotations

from qassert.engines import registry
from qassert.engines.base import (
    DYNAMIC,
    EQUIVALENCE,
    EXACT_STATE,
    EXACT_UNITARY,
    EQUIVALENCE_PROOF,
    GUARANTEES,
    OPERATIONS,
    PROBABILITIES,
    PROOF_OPERATIONS,
    QUERY_STATE,
    REDUCED_DENSITY,
    STABILIZER_STATE,
    STATE_PROOF,
    STATEVECTOR,
    TRAJECTORY,
    UNITARY,
    Bounded,
    Capability,
    Engine,
    EngineUnsupported,
    EquivalenceClaim,
    EquivalenceOutcome,
    ExactArray,
    ProofOutcome,
    QueryState,
    StateClaim,
    guarantee_rank,
    unwrap,
    validate,
)
from qassert.engines.registry import ENTRY_POINT_GROUP, EngineNotFound, available, get, names, refresh, register, unregister
from qassert.engines.verdict import Decision, confidence_for, decide

__all__ = [
    "registry",
    "Engine",
    "Capability",
    "Bounded",
    "EquivalenceOutcome",
    "QueryState",
    "ExactArray",
    "ProofOutcome",
    "StateClaim",
    "EquivalenceClaim",
    "EngineUnsupported",
    "EngineNotFound",
    "GUARANTEES",
    "OPERATIONS",
    "STATEVECTOR",
    "TRAJECTORY",
    "REDUCED_DENSITY",
    "PROBABILITIES",
    "UNITARY",
    "STABILIZER_STATE",
    "EQUIVALENCE",
    "DYNAMIC",
    "QUERY_STATE",
    "EXACT_STATE",
    "EXACT_UNITARY",
    "STATE_PROOF",
    "EQUIVALENCE_PROOF",
    "PROOF_OPERATIONS",
    "ENTRY_POINT_GROUP",
    "guarantee_rank",
    "unwrap",
    "validate",
    "register",
    "unregister",
    "get",
    "available",
    "names",
    "refresh",
    "decide",
    "Decision",
    "confidence_for",
]
