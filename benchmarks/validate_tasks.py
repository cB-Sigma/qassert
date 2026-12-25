#!/usr/bin/env python3
"""Validate every task and its hidden grader. Run before any experiment and in CI.

    python benchmarks/validate_tasks.py            # all tasks
    python benchmarks/validate_tasks.py -k 'sp_*'  # a subset
    python benchmarks/validate_tasks.py --repeat 3 # also check graders are deterministic

For each task it checks, and fails the run (exit 1) if any check does not hold:

  static   schema and tags are valid; the prompt names the entry point and
           the signature; grader, prompt and validation files carry the canary;
           the grader does not import qassert; every test has a docstring that
           names the prompt requirement it checks; there are >= 2 wrong solutions,
           each with a `# BUG:` line.
  dynamic  the reference solution passes every test;
           every alternative correct solution (alt_*.py: a different, valid way
           to solve the task) passes too, so the grader is not tied to one approach;
           every wrong solution fails at least one test (and the failure is a
           test failure, not a harness error or a timeout);
           a stub that raises NotImplementedError fails;
           with --repeat N the reference gives the same per-test outcomes N times.

It also writes benchmarks/validation_report.json (task-set hash, per-task matrix).
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qbench import CANARY  # noqa: E402
from qbench.grading import grade  # noqa: E402
from qbench.tasks import (BENCH_DIR, CATEGORIES, DIFFICULTIES, GRADERLIB_DIR, TRAPS, Task,  # noqa: E402
                          load_tasks, taskset_hash)

IMPORT_QASSERT = re.compile(r"^\s*(import|from)\s+qassert\b", re.M)
MIN_WRONG = 2


def static_checks(task: Task) -> list[str]:
    errs: list[str] = []
    if task.category not in CATEGORIES:
        errs.append(f"unknown category {task.category!r}")
    if task.difficulty not in DIFFICULTIES:
        errs.append(f"unknown difficulty {task.difficulty!r}")
    if not task.traps or set(task.traps) - TRAPS:
        errs.append(f"bad traps {task.traps!r}")
    if "none" in task.traps and len(task.traps) > 1:
        errs.append("trap 'none' cannot be combined with other traps")
    if not re.match(rf"def {re.escape(task.entry_point)}\(", task.signature):
        errs.append("signature does not start with `def <entry_point>(`")
    if task.entry_point not in task.prompt:
        errs.append("prompt does not mention the entry point")
    if "qassert" in task.prompt.lower():
        errs.append("prompt mentions qassert (prompts must be identical across arms)")
    if not task.grader_path.is_file():
        return errs + ["grader file missing"]
    src = task.grader_path.read_text()
    for path, text in [(task.yaml_path, task.yaml_path.read_text()), (task.grader_path, src)]:
        if CANARY not in text:
            errs.append(f"{path.name}: canary string missing")
    if IMPORT_QASSERT.search(src):
        errs.append("grader imports qassert")
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return errs + [f"grader does not parse: {exc}"]
    tests = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]
    if not tests:
        errs.append("grader has no tests")
    for t in tests:
        if not ast.get_docstring(t):
            errs.append(f"{t.name}: no docstring naming the prompt requirement")
    if not task.reference_path.is_file():
        errs.append("reference.py missing")
    wrongs = task.wrong_paths
    if len(wrongs) < MIN_WRONG:
        errs.append(f"only {len(wrongs)} wrong solutions (need >= {MIN_WRONG})")
    for w in [task.reference_path, *wrongs, *task.alt_paths]:
        if not w.is_file():
            continue
        text = w.read_text()
        try:
            ast.parse(text)
        except SyntaxError as exc:
            errs.append(f"{w.name}: does not parse ({exc.msg}, line {exc.lineno}); "
                        "validation solutions must fail on behaviour, not on syntax")
        if CANARY not in text:
            errs.append(f"{w.name}: canary string missing")
        if w.name.startswith("wrong_") and "# BUG:" not in text:
            errs.append(f"{w.name}: no `# BUG:` line")
        if IMPORT_QASSERT.search(text):
            errs.append(f"{w.name}: imports qassert")
    return errs


def outcomes(result: dict) -> dict:
    return {t["name"]: t["outcome"] for t in result["tests"]}


def validate(task: Task, repeat: int, timeout: int) -> dict:
    rec: dict = {"task": task.id, "errors": static_checks(task), "reference": None, "alt": {}, "wrong": {}, "stub": None}
    if not task.grader_path.is_file() or not task.reference_path.is_file():
        return rec
    ref = grade(task, task.reference_path, timeout=timeout)
    rec["reference"] = {"status": ref["status"], "n_tests": ref["n_tests"], "duration_s": ref["duration_s"]}
    if not ref["passed"]:
        rec["errors"].append(f"reference does not pass ({ref['status']}): {ref['detail'][-600:]}")
    for i in range(repeat - 1):
        again = grade(task, task.reference_path, timeout=timeout)
        if outcomes(again) != outcomes(ref) or again["passed"] != ref["passed"]:
            rec["errors"].append(f"grader is not deterministic (repeat {i + 2} differs)")
    for alt in task.alt_paths:
        res = grade(task, alt, timeout=timeout)
        rec["alt"][alt.stem] = res["status"]
        if not res["passed"]:
            rec["errors"].append(f"{alt.name} is a correct solution but FAILS the grader "
                                 f"(grader too strict): {res['detail'][-600:]}")
    for w in task.wrong_paths:
        res = grade(task, w, timeout=timeout)
        failing = [t["name"] for t in res["tests"] if t["outcome"] != "passed"]
        rec["wrong"][w.stem] = {"status": res["status"], "failing_tests": failing}
        if res["passed"]:
            rec["errors"].append(f"{w.name} PASSES the grader (grader too weak)")
        elif res["status"] != "failed" or not failing:
            rec["errors"].append(f"{w.name}: expected a test failure, got status {res['status']}")
    with tempfile.TemporaryDirectory() as td:
        stub = Path(td) / "solution.py"
        stub.write_text(f"{task.signature}:\n    raise NotImplementedError\n")
        res = grade(task, stub, timeout=timeout)
        rec["stub"] = res["status"]
        if res["passed"] or res["status"] != "failed":
            rec["errors"].append(f"unimplemented stub: expected 'failed', got {res['status']}")
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", "--select", action="append", help="task id or glob (repeatable)")
    ap.add_argument("--repeat", type=int, default=1, help="run each reference N times (determinism check)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--report", type=Path, default=BENCH_DIR / "validation_report.json")
    args = ap.parse_args(argv)

    tasks = load_tasks(select=args.select)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        records = list(pool.map(lambda t: validate(t, args.repeat, args.timeout), tasks))

    bad = 0
    for task, rec in zip(tasks, records):
        ok = not rec["errors"]
        bad += not ok
        n_tests = rec["reference"]["n_tests"] if rec["reference"] else 0
        print(f"{'ok  ' if ok else 'FAIL'} {task.id:32s} {task.difficulty:6s} tests={n_tests:<2d} "
              f"alt={len(rec['alt'])} wrong={len(rec['wrong'])} traps={','.join(task.traps)}")
        for e in rec["errors"]:
            print(f"       - {e}")

    summary = {
        "canary": CANARY,
        "taskset_sha256": taskset_hash(tasks) if not args.select else None,
        "n_tasks": len(tasks), "n_invalid": bad,
        "n_wrong_solutions": sum(len(r["wrong"]) for r in records),
        "n_alt_solutions": sum(len(r["alt"]) for r in records),
        "by_category": {c: sum(t.category == c for t in tasks) for c in sorted(CATEGORIES)},
        "by_difficulty": {d: sum(t.difficulty == d for t in tasks) for d in sorted(DIFFICULTIES)},
        "by_trap": {tr: sum(tr in t.traps for t in tasks) for tr in sorted(TRAPS)},
        "qassert_relevant": sum(t.qassert_relevant for t in tasks),
        "graderlib": sorted(p.name for p in GRADERLIB_DIR.glob("*.py")),
        "tasks": records,
    }
    if not args.select:
        args.report.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n{len(tasks)} tasks, {summary['n_alt_solutions']} alternative correct solutions, "
          f"{summary['n_wrong_solutions']} wrong solutions, {bad} invalid"
          + ("" if args.select else f"; task-set sha256 {summary['taskset_sha256'][:16]}"))
    print("by category:", summary["by_category"])
    print("by trap:    ", summary["by_trap"])
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
