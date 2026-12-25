# qassert evaluation harness

This directory tests one claim: **coding agents produce correct quantum code more often when they
can call qassert.** It holds the protocol, a validated task set, a runner, and the analysis.

No experiment with a real agent has been run yet. The only results so far come from the `mock`
adapter, a scripted fake agent that exists to test the pipeline. They say nothing about qassert.

| File | What it is |
|---|---|
| `DESIGN.md` | The protocol and the pre-registered analysis. Read it before running anything. |
| `tasks/*.yaml` | 45 tasks: what the agent sees (prompt, signature) plus tags. |
| `tasks/graders/` | Hidden pytest graders. numpy and `qiskit.quantum_info` only; never qassert. |
| `tasks/_validation/` | Per task: `reference.py`, `alt_*.py` (other correct solutions), `wrong_*.py` (plausible bugs). |
| `graderlib/` | `qgrade.py` (grader helpers and a Qiskit-free reference simulator) and the sandbox `conftest.py`. |
| `validate_tasks.py` | Checks every grader: references and alternatives pass, wrong solutions fail. |
| `run.py` | Runs task × arm × repetition and writes `results.jsonl`. |
| `analyze.py` | Paired analysis and markdown report. |
| `power.py` | Power analysis behind the sample-size decision. |
| `fetch_public.py` | Downloads public benchmarks (not vendored; licence notes inside). |
| `setup_envs.sh`, `docker/` | The agent and qassert environments, host mode and Docker mode. |
| `tests/` | Tests of the harness itself (98 tests). |

## Check the harness (free, about 2 minutes)

```bash
pip install -r benchmarks/requirements-harness.txt
python benchmarks/validate_tasks.py --repeat 2          # 45 tasks, 34 alternative and 120 wrong solutions
python -m pytest benchmarks/tests -q                    # grader library, statistics, pipeline
python benchmarks/run.py --adapter mock --reps 3 --arms stock,qassert,stock_nudge,qassert_nudge \
    --jobs 4 --out /tmp/qbench-mock
python benchmarks/analyze.py /tmp/qbench-mock           # report.md is stamped SYNTHETIC DATA
```

## Run the real experiment

Real runs call a paid model API. Nothing below has been run by the harness author.

**1. Build the sandbox (Docker mode, required for the confirmatory run).**

```bash
cp benchmarks/docker/.dockerignore.example .dockerignore
benchmarks/docker/setup.sh 2.6.3            # Qiskit version; builds two images and starts the egress proxy
```

The Docker files were written without a Docker daemon to test them on. Treat the next step as
their acceptance test and expect to fix small things.

**2. Preflight.** It probes the sandbox of each arm and must end with `preflight PASSED`.

```bash
export ANTHROPIC_API_KEY=...        # your own key; never commit it
python benchmarks/run.py --adapter claude --isolation docker --preflight
```

The runner passes `--bare` to Claude Code, which reads credentials from `ANTHROPIC_API_KEY` only.
If you log in another way, export a key for the run, or pass `--claude-no-bare` (then your user
settings, CLAUDE.md and memory can leak into runs; do not do this for the confirmatory run).

**3. Look at the plan.** Prints the exact command per arm, an example prompt and a cost estimate.

```bash
python benchmarks/run.py --adapter claude --isolation docker --model <model-id> --reps 5 --dry-run
```

**4. Pilot** (16 runs, a few dollars at most). Then open two transcripts under
`results/pilot/runs/*/transcript.jsonl` and check that token counts, cost, the claim line and
qassert tool calls were parsed: the transcript parser has only been tested on synthetic input.

```bash
python benchmarks/run.py --adapter claude --isolation docker --model <model-id> \
    --tasks 'sp_w3' --tasks 'qft_*' --tasks 'tp_*' --tasks 'api_sampler_counts' \
    --reps 1 --out benchmarks/results/pilot
python benchmarks/analyze.py benchmarks/results/pilot
```

**5. Confirmatory run.** Commit and tag the repository first (DESIGN.md section 10).

```bash
python benchmarks/run.py --adapter claude --isolation docker --model <model-id> \
    --arms stock,qassert --reps 5 --jobs 4 --out benchmarks/results/main
python benchmarks/analyze.py benchmarks/results/main
```

Add `--arms stock,qassert,stock_nudge,qassert_nudge` for the secondary comparison. `--resume`
continues an interrupted run. Each run is capped by `--timeout` (900 s) and `--max-budget-usd` ($2).

**Host mode** (`--isolation none`, after `benchmarks/setup_envs.sh 2.6.3`) is for development.
The agent can then read this repository and use the network, preflight fails, and the runner
refuses to start unless you pass `--allow-unisolated`. The report carries a warning.

## Cost

Estimate, not a measurement. Assumptions per agent run: about 10 turns; a 20k-token system and
tool prefix read from cache each turn (200k cache-read tokens); 25k tokens written to cache; 5k
uncached input; 6k output including thinking. Arms with qassert are assumed to cost 30% more
(extra tool descriptions and calls). List prices per million tokens are from Anthropic's price
table as cached on 2026-12-10; cache writes are assumed to cost 1.25× the input price. Check
current prices before budgeting.

| Model | Input / output / cache read ($ per 1M) | Per run | 450 runs (A, B × 5 reps) | 900 runs (4 arms × 5 reps) |
|---|---|---|---|---|
| Claude Haiku 5.5 | 0.10 / 0.50 / n.a. | about $0.01 | about $5 | about $10 |
| Claude Sonnet 5.6 | 2 / 10 / 0.10 | about $0.15 | about $80 | about $160 |
| Claude Opus 5.6 | 4 / 20 / 0.20 | about $0.31 | about $160 | about $320 |
| Claude Fable 5.2 | 8 / 40 / 0.20 | about $0.57 | about $300 | about $590 |

The totals include the 30% uplift on half the runs. Real agent runs vary a lot: plan for up to
three times these numbers. The hard ceiling is runs × `--max-budget-usd` ($900 for 450 runs at
the default). The pilot gives the first measured cost per run; `analyze.py` reports it per arm.

## Reading the report

- **Section 2 is the result.** The difference in pass rate (qassert − stock), its 95% interval,
  and the sign-flip p-value over tasks. The pre-registered rule: the claim is supported if
  p < 0.05 and the difference is positive.
- **A non-significant result is not "no effect".** Read the interval. With 45 tasks and 5
  repetitions the design detects 15 points reliably, 10 points more often than not, and cannot
  detect 5 (DESIGN.md section 8).
- **Section 3** holds the secondary outcomes with Holm-adjusted p-values, including false
  confidence (the agent claimed success and failed) and what qassert costs in tokens and time.
- **Section 5 is exploratory.** Per-trap and per-category cells have 2 to 16 tasks. Do not quote
  a cell as a finding.
- **Section 6 should show nothing.** A clear effect on tasks qassert cannot help with means
  something other than qassert's checks is driving the difference.
- **Section 7** shows whether agents called qassert at all. If they rarely did, a null result
  says "agents did not pick the tool up", which is a different finding from "the tool did not help".
- **Section 8** lists every failure reason, infrastructure error and integrity flag. Flags need a
  manual look at the transcript before the result is published.

## Licences of public benchmarks

Checked on 2026-12-25. None is copied into this repository.

| Set | Licence | Source of the check |
|---|---|---|
| Qiskit HumanEval | Apache-2.0 | repository page |
| Qiskit QuantumKatas (arXiv 2605.27210) | CC-BY-NC-SA-4.0 | the paper's Data Availability statement |
| Microsoft QuantumKatas (Q#, archived) | MIT | repository page |
| QuanBench+ (arXiv 2604.08570) | MIT | LICENSE file in the Hugging Face dataset repository |

## Adding a task

Add `tasks/<id>.yaml`, `tasks/graders/test_<id>.py` and `tasks/_validation/<id>/` with a
reference, at least two wrong solutions and, where the task can be solved in clearly different
ways, an `alt_*.py`. Every test needs a docstring naming the prompt sentence it checks. Run
`validate_tasks.py`. Adding or changing a task changes the task-set hash, so results from before
and after must not be pooled.
