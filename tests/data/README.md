# Test data

- `sarif-schema-2.1.0.json`: the SARIF 2.1.0 JSON Schema (Errata 01, OASIS Standard), unmodified, from
  <https://docs.oasis-open.org/sarif/sarif/v2.1.0/errata01/os/schemas/sarif-schema-2.1.0.json>.
  Copyright (c) OASIS Open 2023. Used by `tests/test_lint.py` to validate `qassert lint --format sarif`
  offline.
- `aer_clifford_25q.qpy`: a 25-qubit Clifford circuit (QPY version 13) that Qiskit Aer 0.18.4 with gate fusion
  simulated wrongly (`assert_state(a, a.copy())` failed with fidelity 0 under qassert 0.3.0). Used by
  `tests/test_aer_correctness.py`.
- `zx/`: pairs of circuits that are exactly equal up to a global phase (a Clifford+T circuit and what PyZX or
  Qiskit made of it), for `tests/test_zx.py`; see `zx/README.md`.
