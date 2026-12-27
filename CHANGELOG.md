# Changelog

All notable changes to qassert are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Rewrite proofs: the proof engine `zx` and version 1.2 of the certificate
  format (`docs/certificates.md` part III, evidence `zx-rewrite`).
  `equiv(a, b, engine="zx")` proves an equivalence up to a global phase by a
  derivation in the ZX calculus: the diagram of "`a`, then the inverse of `b`"
  is rewritten step by step (identity removal with fusion, local
  complementation, pivoting, phase-gadget rules) until it is bare wires. It
  takes any gates and angles (a controlled gate on at most 6 qubits) up to
  16384 qubits, so it decides what `tableau` and `phasepoly` do not: a
  Clifford+T circuit against its optimised version, Toffoli gates against
  their decomposition, rotations by arbitrary angles moved through a circuit.
  The result is `pass` with confidence `proven`, or `inconclusive` (QA908)
  when no derivation is found; never `fail`. The proof is exact: circuits
  that are equal only approximately (floats that do not add up, an optimiser
  that re-synthesises rotations to `1e-12`) have none.
- `auto` asks `zx` only where `equiv` would otherwise end `inconclusive`
  (QCEC did not finish or gave no information, or no engine took the
  circuits), for a few seconds at most. A check that another engine decides is
  unchanged in result and in time. In a cross-check `zx` is an independent
  proof engine (`tableau` and `zx` on a wide Clifford circuit).
- `Capability.auto_last_resort` and `Session.select(..., last_resort=True)`
  for engines that `auto` should use only when nothing else decides.
- Certificates of version 1.2: a decision of `zx` has a certificate with its
  derivation, which a checker replays from the gate lists (it builds the
  diagram itself). After a check by another engine a derivation is tried
  last, only where there would be no certificate otherwise; a certificate of
  version 1.0 or 1.1 is never replaced by one of 1.2.
  `Request(version_1_2=False)` leaves it out. A checker for 1.0 or 1.1
  answers `unsupported` for a 1.2 file.
- `qassert.core._zxcheck`: a reference checker for 1.2 certificates
  (`check(certificate)`, `check_bytes(data)`), used by the tests and the
  examples. It is not the independent checker.
- `schemas/qucert-v1.2.schema.json`, `docs/examples/v1.2/` (hand-written,
  emitted and rejected examples, `generate.py`), `scripts/bench_zx.py`.

### Changed

- `docs/certificates.md` section 26 (the plan for rewrite proofs) is replaced
  by a pointer to part III. Parts I and II are otherwise unchanged; files of
  versions 1.0 and 1.1 are checked as before.
- When a certificate is asked for and neither the exact engine nor a 1.1
  evidence type gives one, a pass of `equiv` up to a global phase can now
  have a version 1.2 certificate where it had none.

## [0.4.0] - 2026-12-27

### Added

- Four proof engines, the proof methods of the qucert 1.1 certificate format run
  as the decision of a check. Each answers `pass` or `fail` only when its method
  proves it (confidence `proven`) and otherwise does not decide:
  - `tableau`: stabilizer tableaux. `assert_state` and `equiv` of Clifford
    circuits up to a global phase, and `equiv` of measured circuits; up to
    16384 qubits. With `up_to_global_phase=False` it proves a fail but never a
    pass.
  - `phasepoly`: phase polynomials. `equiv` of circuits of `x`, `cx`, `swap`
    and diagonal gates (`rz`, `p`, `t`, `cz`, `cp`, `ccz`, ...) with any angles,
    with or without the global phase; up to 16384 qubits.
  - `interval`: fixed-point simulation with a proven error bound, any gates and
    angles; up to 16 qubits for `assert_state` and 8 for `equiv`.
  - `symbolic`: an exact identity in the angles (`equiv`, pass only), and with
    unbound parameters the proof for all parameter values; up to 7 qubits and
    8 symbols.
- Forced proof engines: `--engine tableau|phasepoly|interval|symbolic` (and
  `engine=` in Python, MCP and the pytest helpers). A circuit outside the
  engine's gate set or limits is `error` (QA906); a claim the method does not
  settle is `inconclusive` (QA908). Every decision has a certificate that
  `qucert` can check: an engine takes on no proof whose check would be above
  the checker's work limit (`2^32`) or file limit (64 MiB).
- `details.proof` names the evidence of a proof; with `certificate=` the
  certificate is that evidence, so nothing is searched for twice.
- State-proof dense tripwire: up to 24 qubits a state proof is compared with a
  dense simulation where that is cheap (`details.dense_check`), as an
  equivalence proof is with simulated inputs. A proof that the simulation
  contradicts is an engine fault (`error`, QA906), never a verdict.
- `StateClaim.within_auto_cost` and `EquivalenceClaim.within_auto_cost` (default
  False, True under `auto` and `cross-check`): an engine whose run time depends
  on more than its estimate can stop without a decision within
  `Capability.auto_max_cost`. `phasepoly` uses it to cap the monomials of its
  pass test under `auto`.
- The `qucert` extra (`qassert[qucert]`, pinned to `qucert==0.1.0`), the
  independent checker of proof certificates. The tests check every certificate
  they build with it when it is installed; CI has an `engines` job that
  requires it (`QASSERT_REQUIRE_QUCERT=1`).

### Changed

- `auto` tries a proof before QCEC for `equiv` above 10 qubits when one
  applies cheaply (Clifford circuits to `tableau`, circuits of CNOTs and
  diagonal gates to `phasepoly`). Those results now name `tableau` or
  `phasepoly` with confidence `proven` instead of `qcec` with `formal`; the
  verdicts were the same in every case tested. When the proof does not decide,
  QCEC runs as before and `details.engine.selection.undecided` records the
  attempt. A check that would end `inconclusive` also gets a second chance
  from a proof engine (for example marginal probabilities of many qubits of a
  wide Clifford circuit).
- Cross-check pairing: proof engines join the pool after the engines that
  compute the compared object, so where there was a single engine the partner
  is now a proof engine (`stabilizer` + `tableau` for a wide Clifford state,
  `qcec` + `tableau`/`phasepoly` for a wide equivalence). When `auto` decided
  with a proof engine, that engine leads the pair: at 11 and 12 qubits the pair
  is now `tableau` (or `phasepoly`) + `qcec` instead of `qcec` + `statevector`.
  Pairs in which no proof engine decides are unchanged.
- Time limits: a forced `interval` or `symbolic` check, and any forced proof
  engine whose estimate is above `2^24`, always runs in the worker process when
  a timeout is set (`--timeout`, the MCP tools, the pytest helpers,
  `run_check(timeout=)`), so the limit stops it (QA903).
- Proof lowering declines a gate with a matrix of its own (for example
  `PauliEvolutionGate`, whose matrix is the exact exponential while its
  definition is a product formula) instead of reading its definition, and reads
  `Barrier` and `Measure` by class.
- CI: the macOS tests run in their own workflow (`macos.yml`: weekly, on demand
  and on release tags) instead of the main CI matrix, where jobs queued for
  the organisation's few macOS runners were cancelled.

### Documentation

- `equiv(timeout=)` is documented as QCEC's budget only; a proof engine asked
  for by name runs until it is done unless a wall-clock limit is set.
- Measured with `scripts/bench_proof_engines.py` (seed 20261227, QCEC timeout
  30 s, 4 cores, every certificate `valid` under `qucert`), 0.3.0 against 0.4.0:
  - 40 dense random Clifford equivalences, 50 to 1000 qubits: 13 decided
    before, 40 after (all `proven`); 886 s before, 1.5 s after.
  - 40 CNOT + `rz`/`p`/`cp` equivalences with arbitrary angles, 65 to 1000
    qubits: 4 decided before, 40 after; 1169 s before, 3.3 s after.
  - 6 marginal probabilities of 30 qubits of 60- to 1000-qubit Clifford
    circuits: 0 decided before, 6 after; 0.2 s before, 0.4 s after.
  - 12 checks with arbitrary angles and a certificate asked for (16-qubit
    states, 8-qubit equivalences, `engine="interval"`): 12 decided before
    without a certificate, 12 after each with one; 1.4 s before, 20.9 s after.

## [0.3.1] - 2026-12-27

### Fixed

- **Correctness: wrong `aer` results labelled `exact`.** qiskit-aer 0.17/0.18
  applies a one-qubit matrix that is exactly diag(i, 1) or diag(−i, 1) with its
  entries swapped, and gate fusion (on by default from 15 qubits, 8 for
  unitaries) builds such matrices from ordinary gates such as `x; sdg; x`. So
  in qassert 0.1.1–0.3.0 the `aer` engine could return wrong results labelled
  `exact`: with `engine="aer"` and in cross-checks from 15 qubits (8 for
  `equiv`), and under `auto` for `assert_state`/`assert_function` at 25–28
  qubits. 0.3.1 disables fusion, never hands Aer those matrices, and checks
  wide Clifford circuits with the stabilizer engine first. **Users of
  `qassert[aer]` should re-run checks on circuits with 15+ qubits.**

## [0.3.0] - 2026-12-27

### Added

- qucert 1.1 certificates: arbitrary angles, circuits wider than 14 qubits, and
  the source program text (linked certificates).

### Changed

- The certificate format and its checker are renamed to qucert.
- Certificates of the `exact` engine carry the program text by default.
- CI tests macOS on one Python version.

## [0.2.0] - 2026-12-26

### Added

- `exact` engine: exact arithmetic for Clifford+T circuits, guarantee `proven`.
- Proof certificates for proven verdicts (qcert 1.0 format, specified in
  `docs/certificates.md`).
- `assert_function`: check a circuit against a classical function (oracles).
- `qassert lint`: static detection of Qiskit API drift, with autofix.
- Cirq and PennyLane circuits as input (`cirq`, `pennylane` extras).
- T-count / T-depth in `cost`, and checks of parameterised circuits.

### Fixed

- Wrong `for_loop` body after `id()` reuse in the dynamic simulator.
- Review fixes: instructions recognised by name, T-count cache.

## [0.1.1] - 2026-12-26

### Added

- Dynamic circuits: mid-circuit measurement, reset and classical control.
- Pluggable engine system, with Aer (`aer` extra) and MPS engine adapters, a
  wide-circuit strategy and engine options in every front end.

### Fixed

- Wrong verdicts found in an adversarial review of the engines.

## [0.1.0] - 2026-12-26

### Added

- First release: deterministic state, trace, equivalence and cost checks, with
  a CLI, an MCP server and a pytest plugin.
- Requires Python 3.11.5+ and mqt.qcec 3.12+.

[Unreleased]: https://github.com/cB-Sigma/qassert/compare/v0.4.0...HEAD
[0.4.0]: https://github.com/cB-Sigma/qassert/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/cB-Sigma/qassert/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/cB-Sigma/qassert/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/cB-Sigma/qassert/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/cB-Sigma/qassert/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/cB-Sigma/qassert/releases/tag/v0.1.0
