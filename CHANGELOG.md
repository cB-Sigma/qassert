# Changelog

All notable changes to qassert are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-12-28

### Added

- Version 1.3 of the certificate format (`docs/certificates.md` part IV): one
  more rewrite rule for evidence `zx-rewrite`, `pp` (*phase-polynomial
  rewriting*). A step gives the leaves of any number of phase gadgets new
  phases `pi*m/2^k`, when the phase polynomial of those gadgets is the same
  function of the bits of their spiders modulo `2 pi` with the new phases.
  The checker decides that exactly, with the monomial coefficients of section
  21.3 (every coefficient an even integer); the map of the diagram is kept
  with the factor 1. The seven rules of 1.2 add two phases only when they are
  on the same set of spiders, and have no derivation for a "spider nest": a
  gate with a phase product of four or more wires against itself.
- The engine `zx` and the certificates after another engine use the rule
  where the seven rules stop. `equiv(c3x, c3x, engine="zx")`, a `z` with
  three controls against the same with another target, the diffusion step of
  Grover's search with its `c4x` on another qubit: `proven` now,
  `inconclusive` before. Every gate of the vocabulary with every number of
  controls the engine takes (up to five) is proven against itself: 271 of
  271 cases, 235 before; the other 36 were `x`, `y`, `z` and `h` with three
  or more controls and `swap` and `iswap` with two or more
  (`python scripts/bench_zx.py --vocabulary`). On the generated circuits of
  the comparison below, the family of gates with many controls (against
  themselves rearranged, conjugated and decomposed) went from 163 proofs to
  205.
- A derivation with a `pp` step is a version 1.3 file with the feature
  `zx-pp` in `requires`; a checker for 1.2 (`qucert` 0.2.0) answers
  `unsupported` for it, never `valid` or `invalid`. `qucert` reads version
  1.3 from 0.3.0 on.
  `details.proof.format` says `qucert 1.3` for such a proof.
  `qassert.core._zxcheck` checks 1.2 and 1.3 files, and
  `schemas/qucert-v1.3.schema.json` describes their structure.
- Examples: `docs/examples/v1.3/` (one certificate replayed on paper in
  section 44 of the specification, three emitted ones, fourteen files that
  must be rejected).
- `CITATION.cff`: how to cite qassert (releases are archived with a DOI
  from this one on). A test keeps its version equal to the package's.

### Changed

- Nothing for a claim that had a rewrite proof: the search with the seven
  rules runs first and unchanged, its derivation is the same, and its
  certificate stays a 1.2 file, byte for byte what 0.5.0 wrote (but for the
  version of the generator in it and the hash over that). `auto` asks `zx`
  where it did before, with the same work limit of `2^23`.
- Limits of format 1.3: a `pp` step sums over at most `2^22` sets, counted
  before any is formed, and its work (`1 +` the degrees of its hubs `+` the
  number of sets) counts toward the budget of `2^32`.
- The `qucert` extra pins `qucert==0.3.0`, the first release of the
  independent checker that reads format 1.3. CI installs that commit of
  qucert and fails unless qucert itself proved the examples of
  `docs/examples/v1.3` and decided the certificates with a `pp` step that
  the tests build (`QASSERT_REQUIRE_QUCERT_1_3`).

### Clarified (format 1.3, `docs/certificates.md` section 46)

Found by a review of the rule and its proof, and by comparing the
independent checker `qucert` with the reference checker on generated,
mutated and hostile certificates of versions 1.2 and 1.3. No flaw of
soundness was found: neither checker accepted a certificate it should not
have, and the rule accepts no step that changes the map of a diagram.

- The number rule is part of reading the file. A JSON number that is not an
  integer below `2^53` in magnitude (`9007199254740992`, `1.0`), anywhere in
  a file, makes it `invalid` (`malformed`) before the version, an unknown
  member, an unknown feature or an unknown rule is looked at, and no work is
  reported for it (sections 16.1 and 41). `qucert` has always read it so;
  `qassert.core._zxcheck` met such a number later, in the form of the
  derivation, and answered `unsupported` when the file also had one of
  those. It now reads the numbers and the keys of the whole value first, for
  a file and for a value in memory. No file that qassert writes is affected.
- One predicate for "a step": a list. In `qassert.core._zx` the test for
  the feature `zx-pp` took lists only, while the form of the derivation and
  the replay took tuples as well, so a certificate held in memory whose `pp`
  step was a tuple was replayed without the feature. Such a value is
  `malformed` now, as it is for `qucert`. Nothing that was read from a file
  is affected: JSON has no tuples.
- Section 40.2 says why the condition "no two hubs are joined" is needed
  (two spiders that are each other's hub pass the polynomial test with
  nothing to test, and re-phasing both from 0 to `pi/4` changes the number
  they are from `sqrt(2)` to `1.707 + 0.293i`) and that "no two entries have
  the same hub" follows from the polynomial test for a step that changes a
  phase, and is kept.
- Section 42: the entries of a step that passes its first condition are at
  most half as many as the diagram has spiders; the memory of the polynomial
  test at the limit on its terms is given as measured (0.25 to 0.45 GB,
  transient); the largest step met on generated circuits has 3320 terms in
  299 entries, a 1260th of the limit.
- New example `docs/examples/v1.3/invalid/number-and-unknown-rule.json`.

### Not proven

The rule closes the identities between phase gadgets on the same spiders.
What the engine `zx` still leaves `inconclusive` (and another engine or the
exact engine may decide):

- a gate with four or more controls against Qiskit's recursive
  decomposition of it, and in general two groups of gadgets that cancel
  only through a part of the circuit that is neither diagonal nor Clifford
  (`docs/engines.md`, `docs/certificates.md` section 45);
- as before, what a rewrite proof does not state at all: an equivalence
  that holds only within `atol` and not exactly, a pass that counts the
  global phase, measured circuits, and that two circuits differ.

## [0.5.0] - 2026-12-27

### Added

- Rewrite proofs: the proof engine `zx` and version 1.2 of the certificate
  format (`docs/certificates.md` part III, evidence `zx-rewrite`).
  `equiv(a, b, engine="zx")` (`--engine zx`) proves an equivalence up to a
  global phase by a derivation in the ZX calculus: the diagram of "`a`, then
  the inverse of `b`" is rewritten step by step (identity removal with fusion,
  local complementation, pivoting, phase-gadget rules; seven rules) until it
  is bare wires. It takes any gates and angles (a controlled gate on at most
  6 qubits) up to 16384 qubits, so it decides what `tableau` and `phasepoly`
  do not: a Clifford+T circuit against its optimised version, Toffoli gates
  against their decomposition, rotations by arbitrary angles moved through a
  circuit. The result is `pass` with confidence `proven`, or `inconclusive`
  (QA908) when no derivation is found; never `fail`. The proof is exact:
  circuits that are equal only approximately (floats that do not add up, an
  optimiser that re-synthesises rotations to `1e-12`) have none.
- `auto` asks `zx` as a last resort: only where `equiv` would otherwise end
  `inconclusive` (QCEC did not finish or gave no information, or no engine
  took the circuits), and then for a work of at most `2^23`, which is two to
  three seconds. A check that another engine decides is unchanged in result
  and in time. In a cross-check `zx` is an independent proof engine (`tableau`
  and `zx` on a wide Clifford circuit).
- `Capability.auto_last_resort` and `Session.select(..., last_resort=True)`
  for engines that `auto` should use only when nothing else decides.
- Certificates of version 1.2: a decision of `zx` has a certificate with its
  derivation, which a checker replays from the gate lists (it builds the
  diagram itself). After a check by another engine a derivation is tried
  last, only where there would be no certificate otherwise; a certificate of
  version 1.0 or 1.1 is never replaced by one of 1.2.
  `Request(version_1_2=False)` leaves it out. A checker for 1.0 or 1.1
  answers `unsupported` for a 1.2 file; `qucert` reads 1.2 from 0.2.0 on.
- The limits of a rewrite proof (section 34 of the format): at most `2^22`
  steps, a work of at most `2^32`, a phase product of at most 6 wires, and a
  diagram of at most `2^22` spiders and `2^22` edges at any time. The last
  two bound the memory of a check, which the work does not (local
  complementation on a spider with `k` neighbours makes up to `k^2 / 2`
  edges): a step that would leave a larger diagram is refused before it is
  applied, by the search as by a checker, so the engine hands out no
  derivation that a checker would refuse. The largest diagram of the
  benchmark below has 167601 edges and 8953 spiders. The search leaves up to
  about `n^2` edges on `n` qubits for dense circuits, so those meet the limit
  on edges at about 2000 qubits.
- `qassert.core._zxcheck`: a reference checker for 1.2 certificates
  (`check(certificate)`, `check_bytes(data)`), used by the tests and the
  examples. It is not the independent checker, and it replays rewrite proofs
  only: a file with evidence of another type is `unsupported`
  (`evidence_type`) once the checks before the claim have passed.
- `schemas/qucert-v1.2.schema.json`, `docs/examples/v1.2/` (hand-written,
  emitted and rejected examples, `generate.py`), `scripts/bench_zx.py`.
- Benchmark (`scripts/bench_zx.py`, 56 pairs of circuits of 12 to 400 qubits
  that are equal up to a phase and that `tableau` and `phasepoly` decline:
  Clifford+T against rewritten, Qiskit-optimised and PyZX-optimised versions,
  Toffoli circuits against their decomposition, rotation layers): all 11
  pairs that 0.4.0 left `inconclusive` at QCEC's time limit are proven by
  `auto` now, and `engine="zx"` proves all 56 of 56, each with a certificate
  that the reference checker and `qucert` accept. The 45 pairs that 0.4.0
  decided have the same verdict from the same engine.

### Changed

- `docs/certificates.md` section 26 (the plan for rewrite proofs) is replaced
  by a pointer to part III. Parts I and II are otherwise unchanged; files of
  versions 1.0 and 1.1 are checked as before.
- When a certificate is asked for and neither the exact engine nor a 1.1
  evidence type gives one, a pass of `equiv` up to a global phase can now
  have a version 1.2 certificate where it had none.
- The `qucert` extra pins `qucert==0.2.0`, the first release of the
  independent checker that reads format 1.2.

### Clarified (format 1.2, `docs/certificates.md` section 38)

Found by the independent checker `qucert` implementing part III from its
text, and by comparing the two checkers on generated and hostile
certificates. Neither accepted a certificate it should not have.

- The two limits on the size of a diagram (above), and when they are tested:
  after the work of a step is charged, on the size the step would leave,
  before it is applied.
- The gate set is decided for the whole gate list before the translation
  starts: a gate on more than 6 qubits is `invalid` (`gate_set`) also when
  the translation would meet a limit before it came to that gate.
- The order of the checks after the first three of section 16.1 is required
  for 1.2 files: top level, hashes, angle rule, circuits and then
  `requires`, angles read from floats, ring order, source texts, claim and
  evidence. So an unknown member of `evidence` together with a wrong hash is
  `hash_mismatch`; a 1.1 file with evidence `zx-rewrite`, more than 64 qubits
  and no `wide` is `malformed`; `requires` with `zx-rewrite` and evidence of
  another type is `malformed`.
- `id` next to one boundary vertex: the new edge has the type `s XOR t` in
  every case. `gf` on two spiders of phase 0 that are each other's hub is an
  instance of the rule.
- A checker should report the work charged also when the result is not
  `valid`, and the index of the step at which a replay stopped, for a step
  that does not apply and for a limit alike. The reference checker does, and
  it answers a failure to allocate with `unsupported`.
- Not everything that is true has a derivation, and one family is now named
  that has none under the seven rules, whatever the search: a gate that is
  its own inverse against itself, for `x`, `y`, `z`, `h` with three or more
  controls and `swap`, `iswap` with two or more (a "spider nest" of phases
  that are not multiples of `pi/2` on different sets of wires is left; the
  rules only ever add such phases on the same set). The engine answers
  `inconclusive` for these.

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

[Unreleased]: https://github.com/cB-Sigma/qassert/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/cB-Sigma/qassert/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/cB-Sigma/qassert/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/cB-Sigma/qassert/compare/v0.3.1...v0.4.0
[0.3.1]: https://github.com/cB-Sigma/qassert/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/cB-Sigma/qassert/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/cB-Sigma/qassert/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/cB-Sigma/qassert/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/cB-Sigma/qassert/releases/tag/v0.1.0
