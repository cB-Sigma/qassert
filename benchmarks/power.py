#!/usr/bin/env python3
"""Power analysis for the pre-registered primary test (see DESIGN.md, section 8).

    python benchmarks/power.py                    # the table quoted in DESIGN.md
    python benchmarks/power.py --tasks 45 --reps 1 3 5 --effects 0.1 0.15 --base 0.6

Two views are printed:

1. Closed form: independent pairs McNemar's test needs (Connor 1987). This is the
   optimistic bound, valid only if every (task, repetition) pair were independent.
2. Simulation of the actual design and the actual test: tasks differ in
   difficulty, repetitions of a task are correlated through the task, and the
   test is the task-level sign-flip test. See qbench.stats.simulate_power for the model.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qbench.stats import mcnemar_pairs_needed, simulate_power  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", type=int, default=45)
    ap.add_argument("--reps", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--effects", type=float, nargs="+", default=[0.0, 0.05, 0.10, 0.15, 0.20])
    ap.add_argument("--base", type=float, nargs="+", default=[0.50, 0.65, 0.80], help="control-arm pass rates")
    ap.add_argument("--task-sd", type=float, default=1.5, help="SD of task difficulty on the logit scale")
    ap.add_argument("--responders", type=float, nargs="+", default=[1.0, 0.4],
                    help="fraction of tasks on which the tool can help at all")
    ap.add_argument("--n-sim", type=int, default=4000)
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    print("## Closed form: independent pairs needed by McNemar's exact test (alpha 0.05 two-sided, power 0.80)\n")
    print("| effect (points) | discordant pairs 20% | 30% | 40% |")
    print("|---|---|---|---|")
    for eff in [e for e in args.effects if e > 0]:
        cells = [f"{mcnemar_pairs_needed(pd, eff):.0f}" if eff <= pd else "n/a" for pd in (0.2, 0.3, 0.4)]
        print(f"| {100 * eff:.0f} | " + " | ".join(cells) + " |")

    print(f"\n## Simulated power of the primary test: {args.tasks} tasks, task-level sign-flip test, alpha 0.05\n")
    print(f"Task difficulty SD {args.task_sd} logits; {args.n_sim} simulated experiments per cell "
          f"(Monte Carlo SE at most {100 * 0.5 / args.n_sim ** 0.5:.1f} points).\n")
    for resp in args.responders:
        print(f"### Tool can help on {100 * resp:.0f}% of the tasks\n")
        head = "| control pass rate | effect (points) | " + " | ".join(f"{r} rep{'s' if r > 1 else ''}" for r in args.reps) + " |"
        print(head)
        print("|" + "---|" * (2 + len(args.reps)))
        for base in args.base:
            for eff in args.effects:
                cells = []
                for reps in args.reps:
                    try:
                        res = simulate_power(n_tasks=args.tasks, reps=reps, base_rate=base, effect=eff,
                                             task_sd=args.task_sd, responder_fraction=resp, n_sim=args.n_sim,
                                             n_perm=args.n_perm, seed=args.seed)
                        cells.append(f"{100 * res['power']:.0f}%")
                    except ValueError:
                        cells.append("n/a")
                print(f"| {100 * base:.0f}% | {100 * eff:.0f} | " + " | ".join(cells) + " |")
        print()
    print("Rows with effect 0 show the false-positive rate of the test (should be about 5%).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
