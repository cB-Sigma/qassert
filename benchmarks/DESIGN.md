# Does qassert make coding agents write correct quantum code more often?

Experimental protocol and pre-registered analysis. Version 1.0, written before any agent run.

This document fixes what will be run and how it will be analysed. Anything decided after seeing
results must be reported as a deviation (section 11).

## 1. Claim under test

> Coding agents produce correct quantum code more often when they can call qassert.

qassert is a deterministic checker (exact simulation and formal equivalence checking, no LLM
calls) that agents reach through an MCP server. The claim is about agents, so the experiment runs
real agent CLIs end to end. It does not test qassert's own correctness: that is the job of
`tests/` in the repository root.

Background that shaped the design:

- In the Qiskit QuantumKatas benchmark (arXiv 2605.27210), 43.0% of 17,460 errors were
  `AssertionError`s, i.e. code that ran and produced the wrong state. That is the failure class
  qassert targets.
- QuanBench+ (arXiv 2604.08570) reports best Qiskit scores rising from 59.5% to 83.3% with
  feedback-based repair. That feedback came from the benchmark's own tests. Here the agent never
  sees the tests, so any gain has to come from checks the agent chooses to run.
- An audit of quantum code benchmarks (arXiv 2610.28678) found unexecuted tests, reference code
  leaking into candidate execution, checks on quantities the prompt never specified, and top-two
  rankings that were not significant after correction. Its recommendations (validated
  evaluators, isolated execution, reported uncertainty) are requirements here. Section 12 maps
  each one to where this harness meets it.

## 2. Hypotheses

**Primary (H1).** The pass rate on hidden tests is higher in arm B (agent + qassert) than in arm
A (agent with stock tools). Null hypothesis: no difference. Two-sided test.

**Secondary** (one Holm-adjusted family, section 9):

| | Outcome | Comparison |
|---|---|---|
| S1 | pass rate on the tasks tagged `qassert_relevant` | B vs A |
| S2 | false-confidence rate: the agent ends with `FINAL_CLAIM: correct` and fails the hidden tests | B vs A |
| S3 | cost per run (USD, as reported by the agent CLI) | B vs A |
| S4 | total tokens per run | B vs A |
| S5 | agent turns per run | B vs A |
| S6 | wall time per run | B vs A |
| S7 | pass rate with a matched instruction to verify | C vs A' |
| S8 | false-confidence rate with a matched instruction to verify | C vs A' |

**Negative control (N1).** On tasks tagged `qassert_relevant: false` the design predicts no
difference between B and A. A clear effect there would point to a confound.

## 3. Arms

| Arm | Name in code | Tools | Extra sentence in the prompt |
|---|---|---|---|
| A | `stock` | shell, file tools, Python with Qiskit and numpy | none |
| B | `qassert` | A + qassert MCP server | none |
| A' | `stock_nudge` | as A | "Before you finish, verify your solution: simulate it and compare the result with what the task asks for." |
| C | `qassert_nudge` | as B | "Before you finish, verify your solution with the qassert tools (...) and compare the result with what the task asks for." |

Design choices:

- **The baseline is strong on purpose.** Arm A can run Python, so it can simulate circuits with
  `qiskit.quantum_info` and check its own work. The question is whether qassert adds something
  over what a capable agent already does, not whether verification beats no verification.
- **B gets no instruction to use qassert.** The task text is byte-identical in A and B
  (`benchmarks/tests/test_pipeline.py` checks this). The only difference is the attached MCP server, whose
  tool descriptions the agent sees. This is how a user would meet the tool.
- **C is compared with A', not with A.** Telling an agent to verify may help by itself. A' carries
  a matched instruction without the tool, so C − A' isolates the tool from the nudge.
- **The tool reaches the agent only through MCP.** qassert is not importable in the agent's
  Python and its CLI is not on the agent's PATH, in any arm. The MCP server runs from a separate
  environment. Preflight tests this (section 6).

The primary experiment needs arms A and B only. A' and C are run if budget allows; their
outcomes are secondary either way.

## 4. Tasks

### 4.1 Original task set (primary)

45 tasks written for this experiment, in `tasks/*.yaml`. Each has a prompt, a function
signature, a difficulty tag, one or more trap tags and a `qassert_relevant` flag. All tags were
fixed before any agent run and are covered by the task-set hash.

| Category | Tasks | Examples |
|---|---|---|
| state preparation | 10 | Bell variants, GHZ, GHZ with phase, W (3 and n qubits), Dicke, amplitudes given in q0-first kets |
| oracles and Grover | 5 | phase oracle, bit-flip oracle, diffuser, full Grover, Bernstein-Vazirani around a given oracle |
| QFT and phase estimation | 3 | QFT as the DFT matrix, QPE of a phase gate, Fourier basis state |
| arithmetic | 5 | increment, full adder, in-place adder, add constant, majority with a clean ancilla |
| rewriting that must preserve the unitary | 4 | CX to CZ, peephole cancellation, Toffoli in Clifford+T, CX direction |
| transpilation | 3 | route to a line with no leftover permutation, basis translation, logical unitary of a transpiled circuit |
| conventions | 10 | textbook matrix order, `ctrl_state`, controlled gate with a global phase, exact phase gate, Y-basis change, Hadamard test, counts marginals |
| Qiskit 2.x API migration | 5 | V2 primitives, removed gate methods, `bind_parameters`, `qc.qasm()` |

Trap tags (a task can have two): endianness 16, phase 15, control direction 8, operator order 8,
API 2.x 5, angle convention 4, ancilla cleanup 3, layout 3, none 2. Difficulty: 12 easy, 26
medium, 7 hard.

Seven tasks are tagged `qassert_relevant: false`. They ask for things qassert cannot check
(sampled counts, expectation values, classical post-processing, a matrix rather than a circuit,
code whose failure is an `ImportError`). They are the negative controls for N1. They stay in the
primary analysis: H1 is about the whole set, and dropping them after the fact would be a forking
path.

Rules every task follows:

1. **The prompt is the whole specification.** Every hidden test checks a requirement stated in
   the prompt, and each test's docstring names it. `validate_tasks.py` rejects a test without
   one. Nothing unstated is graded (the defect that moved one model from 0% to 94% in the audit).
2. **Conventions are stated, never assumed.** Each prompt says which bit order its formulas use
   and whether a global phase is ignored. Traps come from the prompt using a convention that
   differs from Qiskit's (clearly stated), never from ambiguity.
3. **Parametrised where possible.** 31 tasks take arguments and are tested on several inputs, so
   a memorised answer for one size does not pass.

### 4.2 Public sets (not vendored)

| Set | Licence (checked 2026-12-25) | Status here |
|---|---|---|
| Qiskit HumanEval | Apache-2.0 | fetch script only |
| Qiskit QuantumKatas | CC-BY-NC-SA-4.0 (the Microsoft katas it adapts are MIT) | fetch script only; the licence forbids copying it into this Apache-2.0 repository |
| QuanBench+ | MIT (LICENSE file in the dataset repository) | fetch script only |

`fetch_public.py` downloads them into the git-ignored `external/` and records the commit. They
are not part of the primary experiment for three reasons: they are public and may be in
training data; Qiskit HumanEval's standard variant is saturated; and their evaluators have not
passed the validation in section 5.3. Converting them to this harness's task format is not done
yet. If it is done later, results on them are a separate, labelled analysis.

## 5. Hidden graders

### 5.1 Independence from qassert

A grader never imports qassert. If it did, a bug shared by the tool and the grader would count
as a pass in the arm that used the tool. Three layers enforce this:

- `validate_tasks.py` rejects a grader or validation solution that imports qassert.
- The grading sandbox blocks the import at run time (`graderlib/conftest.py`), also for the
  candidate's `solution.py`.
- Graders run with pytest plugin autoloading off, so qassert's pytest plugin is never loaded even
  where qassert is installed.

### 5.2 References

Expected states and unitaries are written in numpy from the mathematical definition (explicit
amplitude vectors, permutation matrices of the classical function, the DFT matrix). The
candidate's circuit is read out with `qiskit.quantum_info.Statevector` / `Operator`. For tasks
whose input is a circuit, the grader builds the input from a gate list and computes the expected
unitary from the same list with `qgrade.np_unitary`, a small simulator that does not call
Qiskit. `benchmarks/tests/test_qgrade.py` checks that simulator against Qiskit gate by gate, so the two
implementations validate each other.

Comparisons are exact linear algebra with an absolute tolerance of 1e-6 on fidelity and 1e-5 on
matrix entries. Nothing is sampled, with one exception: `api_sampler_counts` must call a sampler,
and accepts a window ±8.9 standard deviations wide (false-failure probability below 1e-17).

### 5.3 Grader validation

`python benchmarks/validate_tasks.py` must pass before any experiment. For every task:

- the reference solution passes every test;
- every **alternative correct solution** passes too. These are 34 solutions across 32 tasks that
  solve the task a different way (library gate instead of hand-built, `initialize` where allowed,
  transpiler output plus a manual fix, a different primitive). They guard against a grader that
  accepts only the reference's approach;
- every **wrong solution** fails at least one test, by a test failure and not a harness error.
  There are 120, at least two per task, each with a `# BUG:` line: endianness flips, missing or
  negated phases, swapped control and target, half-angle slips, missing uncomputation, a leftover
  layout permutation, removed APIs, and correct answers that break a stated constraint;
- a stub that raises `NotImplementedError` fails;
- with `--repeat N`, repeated grading gives identical per-test outcomes.

It writes `validation_report.json` with the task-set SHA-256 (prompts + graders + grader
library). Every result row carries that hash; `analyze.py` warns if rows with different hashes
are pooled.

## 6. Isolation

| Threat | Control |
|---|---|
| Agent reads hidden tests or references | Each run gets an empty workspace in a new temp directory outside the repository, containing `TASK.md` and a stub `solution.py` only. With `--isolation docker` the container mounts only that workspace; the images contain no benchmark files. |
| Agent uses the network | Docker mode: containers sit on an internal network whose only exit is a proxy that allows the model API host. Web tools are not offered (`--tools Bash,Read,Write,Edit,Glob,Grep`). |
| Arms differ in more than the MCP server | Same image layers, same Python environment, same prompt, same flags. `--strict-mcp-config` with an explicit config per arm; `--bare` so no user settings, CLAUDE.md, memory, hooks or plugins load. |
| Candidate code interferes with grading | The grader runs after the agent has exited, in a new process and directory, with a scrubbed environment (no API keys), no network (`unshare -n`) and a timeout. Only `solution.py` is copied out of the workspace. |
| Runs influence each other | No session persistence; a fresh config directory per run. |

**Isolation is tested, not assumed.** `run.py --preflight` runs probes inside the agent sandbox
of every arm: qassert must not be importable or on PATH, `example.com` must be unreachable, the
benchmark's `tasks/` directory must not exist, the agent's and grader's Qiskit versions must
match, and the qassert MCP server must start and list its five tools. Each probe prints a marker,
so a probe that failed to run cannot be read as a pass. A paid run refuses to start if a critical
check fails, unless `--allow-unisolated` is given; the manifest records that, and the report
prints a warning.

Host mode (`--isolation none`) cannot hide the repository or block the network, and preflight
says so. It is for development and pilots. **The confirmatory run must use Docker mode with a
passing preflight.** The Docker files were written without a Docker daemon available, so
preflight is their acceptance test.

A transcript scan flags runs whose tool calls mention hidden material, paths outside the
workspace, network commands, or qassert in an arm without it. Flags do not change scores. They
are counted in the report, need a manual look, and feed a sensitivity analysis.

## 7. Contamination

- The 45 tasks are new (December 2026) and unpublished until this repository is. For a model
  with an earlier training cutoff they cannot have been seen.
- Every task file, grader and validation solution carries a canary string (`qbench.CANARY`) so
  that later training-data filters can exclude them, and so that a model reproducing it can be
  detected.
- Once the repository is public, later models may have seen prompts and reference solutions.
  A report must state each model's training cutoff next to the task-set publication date.
  Results for models trained after publication are not comparable with earlier ones.
- Contamination raises both arms' pass rates. The paired difference is less exposed than the
  absolute rates, but a ceiling in arm A leaves no room for an effect, so it still matters.

## 8. Sample size

**Design.** Paired by task and repetition: each task runs in every arm, R times. Run order is
block-randomised (`run.plan_units`): blocks of (repetition, task) are shuffled and the arms are
shuffled within a block, so the arms of a task run adjacent in time and neither arm tends to go
first. The seed is recorded.

**Unit of inference.** The task. Repetitions of one task share its difficulty, so runs are not
independent and are never counted as such.

**Closed form (optimistic bound).** Independent pairs McNemar's test needs for 80% power at
two-sided α = 0.05 (`power.py`, Connor's approximation):

| Effect (points) | 20% discordant pairs | 30% | 40% |
|---|---|---|---|
| 5 | 626 | 940 | 1253 |
| 10 | 155 | 233 | 312 |
| 15 | 67 | 102 | 137 |
| 20 | 37 | 56 | 76 |

So 45 tasks run once (45 pairs) can only detect an effect of about 20 points.

**Simulation of the actual design and test** (`python benchmarks/power.py`; 4000 simulated
experiments per cell; tasks differ in difficulty with SD 1.5 on the logit scale; task-level
sign-flip test; 45 tasks):

Tool helps on every task:

| Control pass rate | Effect (points) | 1 rep | 3 reps | 5 reps | 10 reps |
|---|---|---|---|---|---|
| 50% | 10 | 13% | 42% | 64% | 93% |
| 50% | 15 | 30% | 78% | 95% | 100% |
| 50% | 20 | 52% | 96% | 100% | 100% |
| 65% | 10 | 14% | 47% | 71% | 95% |
| 65% | 15 | 33% | 84% | 98% | 100% |
| 80% | 10 | 20% | 64% | 88% | 99% |
| 80% | 15 | 53% | 97% | 100% | 100% |

Tool helps on 40% of the tasks only (same average effect, concentrated):

| Control pass rate | Effect (points) | 1 rep | 3 reps | 5 reps | 10 reps |
|---|---|---|---|---|---|
| 50% | 10 | 14% | 38% | 57% | 80% |
| 50% | 15 | 29% | 67% | 83% | 95% |
| 65% | 10 | 13% | 41% | 59% | 81% |
| 80% | 5 | 5% | 16% | 26% | 44% |

The simulated false-positive rate is 2–5% in every cell.

**Decision.** The confirmatory run uses **45 tasks × 5 repetitions per arm** (450 agent runs for
A and B; 900 with A' and C). That gives at least 83% power for a 15-point effect under both
models, and 57–88% for 10 points. An effect of 5 points is not detectable with this task set at
any affordable number of repetitions; a null result will be reported as "an effect larger than
the upper end of the interval is unlikely", not as "no effect". If a 10-point effect must be
detected with 80% power, R = 10 must be chosen **before** the run. Looking at results and then
adding repetitions is not allowed (section 11).

Caveat: the power model assumes the tool's effect, where present, is a constant logit shift, and
repetitions of a task are independent given the task. Real effects may be lumpier. The pilot in
section 10 gives the first real estimate of between-task variance.

## 9. Analysis (pre-registered)

Implemented in `analyze.py` and `qbench/stats.py`; unit-tested against scipy and hand-computed
cases in `benchmarks/tests/test_stats.py`.

**Outcome.** A run passes if every hidden test passes.

**Intention to treat.** A run that times out, exhausts its budget, writes no solution or writes
one that does not import counts as a failure. Every run in arm B counts for arm B whether or not
the agent called qassert.

**Infrastructure errors** are failures of the harness or the API, not of the agent: the CLI
could not start, no result record was produced, the grader itself crashed, or (arm B, C) the
qassert MCP server did not connect, in which case the treatment was not delivered. Such a unit is
retried up to twice. If it still fails, its whole (task, repetition) block is dropped from paired
comparisons, in both arms, and the report counts the drops by arm and reason.

**Estimand.** The mean over tasks of (task pass fraction in B − task pass fraction in A).

**Primary test.** Two-sided paired randomisation (sign-flip) test on the per-task differences,
α = 0.05. Exact enumeration for up to 20 tasks with a non-zero difference, otherwise 100,000
Monte Carlo sign patterns with a fixed seed.

**Interval.** 95% percentile interval from a two-stage cluster bootstrap (resample tasks, then
repetitions within task, keeping pairs), 10,000 resamples, fixed seed.

The test and the interval answer slightly different questions and can disagree near the
threshold. The sign-flip test asks whether these 45 tasks show any difference between arms. The
bootstrap interval also carries the uncertainty of drawing 45 tasks from a wider population, so
it is usually wider (in a mock run: p = 0.021 with an interval of [-0.4, +22.7] points). The
decision rule uses the test. A report must show both and must say so when the interval includes
zero.

**McNemar.** The exact McNemar test on (task, repetition) pairs is reported with the discordant
counts. With one repetition per task it is a valid test of H1. With more, pairs within a task
are dependent and it is shown for reference only.

**Decision rule.** H1 is supported if the primary test gives p < 0.05 and the difference is
positive. p < 0.05 with a negative difference is reported as evidence that qassert hurt.
Otherwise the result is inconclusive and the interval states what effect sizes remain plausible.

**Secondary outcomes** S1–S8 use the same test and interval on their own per-run metric. Their
p-values are Holm-adjusted as one family; both raw and adjusted values are shown. The
false-confidence outcome is the unconditional rate (claimed correct and failed, out of all runs)
because it keeps the pairing; the conditional rate (failed, given claimed correct) is tabulated
per arm with a Wilson interval and a note that its denominators differ between arms.

**Exploratory.** Breakdowns by trap, category and difficulty, pass rate by whether qassert was
called (observational: agents choose when to call it), and the per-task table. Intervals only,
no claims.

**Sensitivity analyses** shown next to the primary estimate: excluding blocks with an integrity
flag; first repetition only; runs that ended with a claim line only.

**One model per analysis.** Each model is analysed separately. If several models are run, the
primary p-values are Holm-adjusted across models, and no ranking of models is claimed without a
paired test between them.

## 10. Procedure

1. `validate_tasks.py --repeat 3` passes; record the task-set hash.
2. Build the environments; `run.py --preflight` passes in Docker mode.
3. **Pilot:** 8 tasks × 2 arms × 1 repetition. Purpose: check that transcripts parse, the MCP
   server connects, costs match the estimate and no integrity flags fire. Pilot outcomes are not
   analysed for H1 and pilot rows are not pooled into the confirmatory run.
4. Fix model id, CLI version, Qiskit version, R, timeout and budget. Commit them with this
   document. Tag the commit.
5. Confirmatory run with a fixed seed. No changes to tasks, graders, prompts or harness while it
   runs. `--resume` after an interruption is allowed (it re-runs only missing units).
6. `analyze.py` once. Publish `results.jsonl`, the manifest, the report and the transcripts.

## 11. Deviations

Any of the following must be listed in the report with its reason: a task, grader or prompt
changed after the first confirmatory run (the hash changes; old rows are not pooled); runs added
after looking at results; an analysis not described in section 9; `--allow-unisolated`; excluded
runs beyond the infrastructure rule.

If a grader bug is found after the run, the fix is made, `validate_tasks.py` gains a solution
that would have caught it, the affected task is re-graded from the saved `solution.py` files in
**all** arms, and both the original and corrected results are reported.

## 12. Threats to validity

**Internal**

- *Tool descriptions as a hint.* Arm B's context contains qassert's tool descriptions, which
  explain Qiskit's bit order. A gain could come from reading that text, not from calling the
  tool. The report shows how often the tool was called and the negative-control result; an
  effect on tasks where the tool was never called would support this alternative. A
  description-only arm would separate the two and is not in this design.
- *Nudge wording.* C and A' are matched in what they ask for, not word for word.
- *Agent non-determinism and service drift.* Handled by repetitions and block-randomised order.
- *Grader errors.* Reduced by section 5.3, not eliminated. A wrong solution nobody thought of
  may pass, and a correct solution of an unforeseen shape may fail. Both affect both arms.
- *Self-reported claims.* `FINAL_CLAIM` measures what the agent says, under one fixed wording.

**External**

- *45 tasks from one author.* The task population is "short, precisely specified Qiskit
  functions with convention traps". Results say nothing about large programs, noisy simulation,
  hardware runs, or other frameworks. The author also knew what qassert checks; tasks may favour
  it. The `qassert_relevant` flag and the trap tags make that inspectable.
- *One agent harness.* Only the Claude Code adapter is implemented and verified against the CLI's
  flags. Its transcript parser was tested on synthetic transcripts in the CLI's documented
  format, not on a live run: the pilot is the first live test. The Codex adapter is a stub.
- *Model and version specific.* Results hold for the model, CLI version and qassert version in
  the manifest.

**Statistical**

- *Power.* Section 8. A 5-point effect cannot be detected.
- *Multiplicity.* One primary test. Secondary family Holm-adjusted. Breakdowns exploratory.
- *Ceiling.* If arm A passes above about 90%, there is little room for an effect and the task
  set is too easy for that model. This will be reported as such.

**Conflict of interest.** The experiment is designed and run by the tool's author. Mitigations:
this protocol is committed before the run, the analysis is scripted, and all raw data is
published.

### How the audit's recommendations are met

| Recommendation (arXiv 2610.28678) | Where |
|---|---|
| Validate evaluators before use | 5.3: references, 34 alternative solutions, 120 wrong solutions, stub, determinism check |
| Do not check unspecified quantities | 4.1 rule 1; test docstrings name the prompt requirement |
| Keep references out of candidate execution | 5.2 numpy references inside the grader process only; 6 grading sandbox |
| Make sure tests actually execute | a run passes only if the report lists at least one test and all passed; a stub must fail |
| Isolate candidate code | 6 |
| Report uncertainty, not only scores | 9 |
| Correct for multiple comparisons | 9 |
| Release harness and per-sample results | 10 step 6 |
