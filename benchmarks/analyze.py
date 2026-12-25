#!/usr/bin/env python3
"""Analyse results.jsonl files from run.py and write a markdown report.

    python benchmarks/analyze.py benchmarks/results/main            # writes report.md and report.json there
    python benchmarks/analyze.py dirA dirB --out combined.md         # pool several runs of the same task set

The analysis is the one pre-registered in benchmarks/DESIGN.md, section 9. In short:

* The unit of inference is the task. Runs of one task are never treated as independent.
* Primary: pass rate of arm `qassert` minus arm `stock`, averaged over tasks; two-sided
  task-level sign-flip (paired randomisation) test at alpha = 0.05; 95% two-stage
  cluster bootstrap interval. The exact McNemar test on (task, repetition) pairs is
  reported next to it; it is the same test when there is one repetition per task.
* Secondary outcomes are Holm-adjusted as one family. Breakdowns by trap, category and
  difficulty are exploratory: intervals are shown, no claims are made from them.
* Intention to treat: a run that timed out, ran out of budget or wrote no solution counts
  as a failure. A (task, repetition) block is dropped from a comparison only when one of
  its runs hit an infrastructure error (the harness or API failed), and that is reported.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qbench.arms import ARMS, COMPARISONS  # noqa: E402
from qbench.stats import (cluster_bootstrap_ci, cluster_bootstrap_mean_ci, holm, mcnemar_exact,  # noqa: E402
                          signflip_pvalue, task_differences, wilson_ci)

ALPHA = 0.05


# ----------------------------------------------------------------- loading

def load(dirs: list[Path]) -> tuple[list[dict], list[dict]]:
    rows: dict[tuple, dict] = {}
    manifests = []
    for d in dirs:
        path = d / "results.jsonl" if d.is_dir() else d
        man = path.parent / "manifest.json"
        if man.is_file():
            manifests.append(json.loads(man.read_text()))
        for line in path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                rows[(str(path), r["unit_id"])] = r       # a re-run after an infra error replaces the old row
    return list(rows.values()), manifests


def metric(row: dict, name: str) -> float | None:
    a = row.get("agent", {})
    if name == "passed":
        return float(row["passed"])
    if name == "false_confidence":
        return float(row["claim"] == "correct" and not row["passed"])
    if name == "cost_usd":
        return a.get("cost_usd")
    if name == "turns":
        return a.get("num_turns")
    if name == "duration_s":
        return a.get("duration_s")
    if name == "tokens":
        parts = [a.get(k) for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_creation_tokens")]
        return None if all(p is None for p in parts) else float(sum(p or 0 for p in parts))
    if name == "output_tokens":
        return a.get("output_tokens")
    raise KeyError(name)


def paired(rows: list[dict], treat: str, ctrl: str, name: str, keep=lambda r: True,
           drop_blocks: set | None = None) -> tuple[dict, dict, int, int]:
    """Per-task lists of the metric for both arms, aligned by repetition.

    Returns (control, treatment, n_blocks_used, n_blocks_dropped). A block is one
    (source, task, repetition); it is used only if both arms have a row without
    infrastructure error and with the metric present.
    """
    by_block: dict[tuple, dict] = defaultdict(dict)
    for r in rows:
        if r["arm"] in (treat, ctrl) and keep(r):
            by_block[(r["run_id"], r["task_id"], r["rep"])][r["arm"]] = r
    a: dict[str, list] = defaultdict(list)
    b: dict[str, list] = defaultdict(list)
    used = dropped = 0
    for key in sorted(by_block):
        pair = by_block[key]
        if drop_blocks and key in drop_blocks:
            dropped += 1
            continue
        if treat not in pair or ctrl not in pair or pair[treat].get("infra_error") or pair[ctrl].get("infra_error"):
            dropped += 1
            continue
        va, vb = metric(pair[ctrl], name), metric(pair[treat], name)
        if va is None or vb is None:
            dropped += 1
            continue
        a[key[1]].append(float(va))
        b[key[1]].append(float(vb))
        used += 1
    return dict(a), dict(b), used, dropped


def compare(rows, treat, ctrl, name, *, n_boot, n_perm, seed, keep=lambda r: True, drop_blocks=None) -> dict:
    a, b, used, dropped = paired(rows, treat, ctrl, name, keep, drop_blocks)
    out = {"treatment": treat, "control": ctrl, "metric": name, "n_tasks": len(a), "n_pairs": used,
           "n_blocks_dropped": dropped}
    if not a:
        return {**out, "empty": True}
    tasks, d = task_differences(a, b)
    est, lo, hi = cluster_bootstrap_ci(a, b, n_boot=n_boot, seed=seed)
    out.update(empty=False, control_mean=float(np.mean([np.mean(a[t]) for t in tasks])),
               treatment_mean=float(np.mean([np.mean(b[t]) for t in tasks])),
               diff=est, ci_low=lo, ci_high=hi, p_signflip=signflip_pvalue(d, n_perm=n_perm, seed=seed),
               tasks_better=int(np.sum(d > 0)), tasks_worse=int(np.sum(d < 0)), tasks_equal=int(np.sum(d == 0)))
    if name in ("passed", "false_confidence"):
        only_t = sum(int(y > x) for t in tasks for x, y in zip(a[t], b[t]))
        only_c = sum(int(x > y) for t in tasks for x, y in zip(a[t], b[t]))
        out.update(only_treatment=only_t, only_control=only_c, p_mcnemar=mcnemar_exact(only_t, only_c))
    return out


# ----------------------------------------------------------------- formatting

def pct(x):
    return "n/a" if x is None or x != x else f"{100 * x:.1f}%"


def pts(x):
    return "n/a" if x is None or x != x else f"{100 * x:+.1f}"


def pval(p):
    if p is None or p != p:
        return "n/a"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def num(x, digits=2):
    return "n/a" if x is None or x != x else f"{x:,.{digits}f}"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def diff_row(label: str, c: dict, unit: str = "pts") -> list:
    if c.get("empty"):
        return [label, "no paired data", "", "", "", ""]
    if unit == "pts":
        est = f"{pts(c['diff'])} pts"
        ci = f"[{pts(c['ci_low'])}, {pts(c['ci_high'])}]"
        means = f"{pct(c['control_mean'])} -> {pct(c['treatment_mean'])}"
    else:
        est, ci = f"{c['diff']:+,.2f}", f"[{c['ci_low']:+,.2f}, {c['ci_high']:+,.2f}]"
        means = f"{num(c['control_mean'])} -> {num(c['treatment_mean'])}"
    return [label, means, est, ci, pval(c["p_signflip"]), f"{c['n_tasks']} / {c['n_pairs']}"]


# ----------------------------------------------------------------- report

def build_report(rows: list[dict], manifests: list[dict], *, n_boot: int, n_perm: int, seed: int) -> tuple[str, dict]:
    kw = dict(n_boot=n_boot, n_perm=n_perm, seed=seed)
    arms = [a for a in ARMS if any(r["arm"] == a for r in rows)]
    comps = [(t, c) for t, c in COMPARISONS if t in arms and c in arms]
    synthetic = any(r["adapter"] == "mock" for r in rows) or any(m.get("synthetic") for m in manifests)
    out: list[str] = ["# qassert evaluation report", ""]
    data: dict = {"synthetic": synthetic, "arms": arms}

    if synthetic:
        out += ["> **SYNTHETIC DATA.** These rows come from the `mock` adapter, a scripted fake agent with",
                "> hard-coded pass probabilities. The numbers below test the pipeline only. They say nothing",
                "> about qassert or about any model.", ""]

    # ---- run description
    n_infra = sum(bool(r.get("infra_error")) for r in rows)
    flagged = [r for r in rows if r.get("agent", {}).get("integrity_flags")]
    hashes = sorted({r["taskset_sha256"][:16] for r in rows})
    models = sorted({str(r.get("agent", {}).get("model") or r.get("model_requested")) for r in rows})
    out += ["## Run", ""]
    out += [table(["item", "value"], [
        ["adapters", ", ".join(sorted({r["adapter"] for r in rows}))],
        ["models reported by the agent CLI", ", ".join(models)],
        ["arms", ", ".join(arms)],
        ["tasks", len({r["task_id"] for r in rows})],
        ["agent runs (rows)", len(rows)],
        ["repetitions per task and arm", ", ".join(str(x) for x in sorted({r["rep"] + 1 for r in rows})[-1:])],
        ["task-set sha256 (first 16)", ", ".join(hashes)],
        ["isolation verified by preflight", ", ".join(sorted({str(m.get("isolation_verified")) for m in manifests})) or "unknown (no manifest)"],
        ["rows with infrastructure errors", n_infra],
        ["rows with integrity flags", len(flagged)],
    ]), ""]
    if len(hashes) > 1:
        out += ["**Warning: rows come from different task-set versions. Do not pool them.**", ""]
    if manifests and not all(m.get("isolation_verified") for m in manifests) and not synthetic:
        out += ["**Warning: at least one run started with failed isolation checks (`--allow-unisolated`). "
                "Treat the results as a pilot, not as evidence.**", ""]

    # ---- per-arm pass rates
    out += ["## 1. Pass rates by arm", ""]
    arm_rows = []
    data["arm_pass"] = {}
    for a in arms:
        ok = [r for r in rows if r["arm"] == a and not r.get("infra_error")]
        per_task = defaultdict(list)
        for r in ok:
            per_task[r["task_id"]].append(float(r["passed"]))
        est, lo, hi = cluster_bootstrap_mean_ci(dict(per_task), n_boot=n_boot, seed=seed)
        k = sum(r["passed"] for r in ok)
        data["arm_pass"][a] = {"runs": len(ok), "passed": k, "rate_task_avg": est, "ci": [lo, hi]}
        arm_rows.append([a, ARMS[a].description, len(ok), k, pct(est), f"[{pct(lo)}, {pct(hi)}]"])
    out += [table(["arm", "what it is", "runs", "passed", "pass rate (task average)", "95% CI"], arm_rows), "",
            "Pass rate is the mean over tasks of each task's pass fraction. Intervals are two-stage cluster "
            "bootstrap intervals (tasks, then repetitions).", ""]

    # ---- primary
    out += ["## 2. Primary comparison: `qassert` vs `stock`", ""]
    primary = None
    if ("qassert", "stock") in comps:
        primary = compare(rows, "qassert", "stock", "passed", **kw)
        data["primary"] = primary
    if not primary or primary.get("empty"):
        out += ["No paired `qassert` / `stock` data in these results.", ""]
    else:
        p = primary
        out += [table(["quantity", "value"], [
            ["pass rate, stock (A)", pct(p["control_mean"])],
            ["pass rate, qassert (B)", pct(p["treatment_mean"])],
            ["difference B - A", f"**{pts(p['diff'])} points**"],
            ["95% CI (cluster bootstrap)", f"[{pts(p['ci_low'])}, {pts(p['ci_high'])}] points"],
            ["sign-flip test over tasks, two-sided p (PRIMARY TEST)", f"**{pval(p['p_signflip'])}**"],
            ["tasks where B is better / worse / equal", f"{p['tasks_better']} / {p['tasks_worse']} / {p['tasks_equal']}"],
            ["pairs (task x repetition) used / dropped", f"{p['n_pairs']} / {p['n_blocks_dropped']}"],
            ["discordant pairs: only B passed / only A passed", f"{p['only_treatment']} / {p['only_control']}"],
            ["exact McNemar test on pairs, two-sided p", pval(p["p_mcnemar"])],
        ]), ""]
        if p["p_signflip"] < ALPHA and p["diff"] > 0:
            verdict = ("The pre-registered primary test rejects the null hypothesis: agents passed more hidden "
                       "tests with qassert attached.")
        elif p["p_signflip"] < ALPHA and p["diff"] < 0:
            verdict = ("The pre-registered primary test rejects the null hypothesis in the WRONG direction: agents "
                       "passed fewer hidden tests with qassert attached.")
        else:
            verdict = ("The pre-registered primary test does not reject the null hypothesis. This is not evidence "
                       "of no effect: read the interval above for the effect sizes the data still allow.")
        out += [f"**Reading:** {verdict}", ""]
        if max(r["rep"] for r in rows) > 0:
            out += ["With more than one repetition per task the pairs are not independent, so the McNemar p-value "
                    "is shown for reference only. The sign-flip test is the valid one.", ""]

    # ---- secondary family
    out += ["## 3. Secondary outcomes (Holm-adjusted as one family)", ""]
    sec: list[tuple[str, dict, str]] = []
    if ("qassert", "stock") in comps:
        sec.append(("pass rate, qassert-relevant tasks only (B - A)",
                    compare(rows, "qassert", "stock", "passed", keep=lambda r: r["qassert_relevant"], **kw), "pts"))
        sec.append(("false-confidence rate: claimed correct but failed (B - A)",
                    compare(rows, "qassert", "stock", "false_confidence", **kw), "pts"))
        for name, label in [("cost_usd", "cost per run, USD (B - A)"), ("tokens", "total tokens per run (B - A)"),
                            ("turns", "agent turns per run (B - A)"), ("duration_s", "wall time per run, s (B - A)")]:
            sec.append((label, compare(rows, "qassert", "stock", name, **kw), "raw"))
    if ("qassert_nudge", "stock_nudge") in comps:
        sec.append(("pass rate, with matched verification sentence (C - A')",
                    compare(rows, "qassert_nudge", "stock_nudge", "passed", **kw), "pts"))
        sec.append(("false-confidence rate, with matched verification sentence (C - A')",
                    compare(rows, "qassert_nudge", "stock_nudge", "false_confidence", **kw), "pts"))
    live = [s for s in sec if not s[1].get("empty")]
    adj = holm([s[1]["p_signflip"] for s in live])
    adj_map = {id(s[1]): a for s, a in zip(live, adj)}
    sec_rows = []
    for label, c, unit in sec:
        row = diff_row(label, c, unit)
        row.insert(5, pval(adj_map.get(id(c))) if not c.get("empty") else "")
        sec_rows.append(row)
        c["p_holm"] = adj_map.get(id(c))
    data["secondary"] = [{"label": s[0], **s[1]} for s in sec]
    if sec_rows:
        out += [table(["outcome", "control -> treatment", "difference", "95% CI", "p (sign-flip)", "p (Holm)",
                       "tasks / pairs"], sec_rows), ""]
    else:
        out += ["No secondary comparisons available.", ""]

    # ---- false confidence detail
    out += ["## 4. Claims and false confidence", ""]
    fc_rows = []
    data["claims"] = {}
    for a in arms:
        ok = [r for r in rows if r["arm"] == a and not r.get("infra_error")]
        said = [r for r in ok if r["claim"] == "correct"]
        unsure = [r for r in ok if r["claim"] == "unsure"]
        none = [r for r in ok if r["claim"] == "none"]
        bad = sum(not r["passed"] for r in said)
        lo, hi = wilson_ci(bad, len(said))
        unsure_pass = sum(r["passed"] for r in unsure)
        data["claims"][a] = {"runs": len(ok), "claimed_correct": len(said), "claimed_correct_failed": bad,
                             "unsure": len(unsure), "unsure_passed": unsure_pass, "no_claim": len(none)}
        fc_rows.append([a, len(ok), len(said), bad, f"{pct(bad / len(said) if said else None)} [{pct(lo)}, {pct(hi)}]",
                        pct(bad / len(ok) if ok else None), f"{len(unsure)} ({unsure_pass} passed)", len(none)])
    out += [table(["arm", "runs", "claimed correct", "of which failed", "failed given claimed correct [Wilson 95%]",
                   "claimed correct and failed, of all runs", "said unsure", "no claim line"], fc_rows), "",
            "The conditional rate (failed given claimed correct) is the intuitive number, but its denominator "
            "differs between arms, and its Wilson interval treats runs as independent. The tested outcome in "
            "section 3 is the unconditional rate (claimed correct and failed, out of all runs), which keeps the "
            "pairing.", ""]

    # ---- breakdowns
    out += ["## 5. Exploratory breakdowns of the primary comparison", "",
            "Not pre-registered as tests. With few tasks per cell the intervals are wide. A task with two trap "
            "tags appears in both rows.", ""]
    data["breakdowns"] = {}
    if ("qassert", "stock") in comps:
        groups: list[tuple[str, str, object]] = []
        for trap in sorted({t for r in rows for t in r["traps"]}):
            groups.append(("trap", trap, lambda r, trap=trap: trap in r["traps"]))
        for cat in sorted({r["category"] for r in rows}):
            groups.append(("category", cat, lambda r, cat=cat: r["category"] == cat))
        for diff in ("easy", "medium", "hard"):
            groups.append(("difficulty", diff, lambda r, diff=diff: r["difficulty"] == diff))
        b_rows = []
        for kind, label, keep in groups:
            c = compare(rows, "qassert", "stock", "passed", keep=keep, **kw)
            data["breakdowns"][f"{kind}:{label}"] = c
            if not c.get("empty"):
                b_rows.append([kind, label, c["n_tasks"], pct(c["control_mean"]), pct(c["treatment_mean"]),
                               f"{pts(c['diff'])}", f"[{pts(c['ci_low'])}, {pts(c['ci_high'])}]"])
        out += [table(["by", "group", "tasks", "stock", "qassert", "difference (pts)", "95% CI"], b_rows), ""]

    # ---- negative controls
    out += ["## 6. Negative controls", "",
            "Tasks tagged `qassert_relevant: false` ask for things qassert cannot check (counts, expectation "
            "values, classical post-processing, code that fails at import). The design predicts no effect "
            "here. A clear effect on these tasks would point to a confound (for example the extra tool "
            "descriptions changing behaviour in general), not to qassert's checks.", ""]
    if ("qassert", "stock") in comps:
        c = compare(rows, "qassert", "stock", "passed", keep=lambda r: not r["qassert_relevant"], **kw)
        data["negative_control"] = c
        out += [table(["outcome", "control -> treatment", "difference", "95% CI", "p (sign-flip)", "tasks / pairs"],
                      [diff_row("pass rate, tasks qassert cannot help with (B - A)", c)]), ""]

    # ---- manipulation check
    out += ["## 7. Did the agents use qassert? (manipulation check)", ""]
    m_rows = []
    data["usage"] = {}
    for a in [x for x in arms if ARMS[x].qassert]:
        ok = [r for r in rows if r["arm"] == a and not r.get("infra_error")]
        used = [r for r in ok if r.get("qassert_calls", 0) > 0]
        unused = [r for r in ok if r.get("qassert_calls", 0) == 0]
        data["usage"][a] = {"runs": len(ok), "used": len(used)}
        m_rows.append([a, len(ok), f"{len(used)} ({pct(len(used) / len(ok) if ok else None)})",
                       num(float(np.mean([r['qassert_calls'] for r in ok])) if ok else None, 1),
                       pct(np.mean([r["passed"] for r in used]) if used else None),
                       pct(np.mean([r["passed"] for r in unused]) if unused else None)])
    leak = [r for r in rows if not ARMS[r["arm"]].qassert and r.get("qassert_calls", 0) > 0]
    out += [table(["arm", "runs", "runs with >= 1 qassert call", "mean calls per run", "pass rate when used",
                   "pass rate when not used"], m_rows) if m_rows else "No qassert arms in these results.", "",
            "The last two columns are observational: agents choose when to call the tool, so they do not "
            "measure its effect. The effect estimate is the randomised comparison in section 2, which counts "
            "every run in the qassert arm whether or not the tool was called.",
            "", f"qassert calls seen in arms without qassert: {len(leak)} (must be 0).", ""]

    # ---- integrity and sensitivity
    out += ["## 8. Integrity and sensitivity", ""]
    flag_counts: dict[str, int] = defaultdict(int)
    for r in flagged:
        for f in r["agent"]["integrity_flags"]:
            flag_counts[f"{r['arm']}: {f}"] += 1
    infra_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        if r.get("infra_error"):
            infra_counts[f"{r['arm']}: {r['infra_error'].split(':')[0]}"] += 1
    status_counts: dict[str, int] = defaultdict(int)
    for r in rows:
        if not r.get("infra_error") and not r["passed"]:
            why = "timeout" if r["agent"].get("timed_out") else ("no solution written" if not r.get("solution_written") else r["grade_status"])
            status_counts[f"{r['arm']}: {why}"] += 1
    out += ["Failure reasons (runs counted as failures, by arm):", ""]
    out += [table(["arm: reason", "runs"], sorted(status_counts.items())) if status_counts else "none", ""]
    out += ["Infrastructure errors (blocks containing one are dropped from paired comparisons):", ""]
    out += [table(["arm: error", "rows"], sorted(infra_counts.items())) if infra_counts else "none", ""]
    out += ["Integrity flags raised by the transcript scan (each needs a manual look at the transcript):", ""]
    out += [table(["arm: flag", "rows"], sorted(flag_counts.items())) if flag_counts else "none", ""]
    data["integrity"] = {"flags": dict(flag_counts), "infra": dict(infra_counts), "failure_reasons": dict(status_counts)}
    if primary and not primary.get("empty"):
        s_rows = [diff_row("primary analysis (as in section 2)", primary)]
        bad_blocks = {(r["run_id"], r["task_id"], r["rep"]) for r in flagged}
        if bad_blocks:
            c = compare(rows, "qassert", "stock", "passed", drop_blocks=bad_blocks, **kw)
            s_rows.append(diff_row("excluding blocks with any integrity flag", c))
            data["sensitivity_no_flags"] = c
        first = [r for r in rows if r["rep"] == 0]
        if len(first) != len(rows):
            c = compare(first, "qassert", "stock", "passed", **kw)
            s_rows.append(diff_row("first repetition only", c))
            data["sensitivity_first_rep"] = c
        claimers = compare(rows, "qassert", "stock", "passed", keep=lambda r: r["claim"] != "none", **kw)
        s_rows.append(diff_row("runs that ended with a claim line only", claimers))
        out += ["Sensitivity of the primary estimate:", "",
                table(["analysis", "control -> treatment", "difference", "95% CI", "p (sign-flip)", "tasks / pairs"],
                      s_rows), ""]

    # ---- per task
    out += ["## 9. Per-task pass fractions", ""]
    t_rows = []
    by_task: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    meta = {}
    for r in rows:
        if not r.get("infra_error"):
            by_task[r["task_id"]][r["arm"]].append(r["passed"])
            meta[r["task_id"]] = r
    for tid in sorted(by_task):
        m = meta[tid]
        t_rows.append([tid, m["difficulty"], ",".join(m["traps"]), "yes" if m["qassert_relevant"] else "no"]
                      + [f"{sum(by_task[tid][a])}/{len(by_task[tid][a])}" if by_task[tid][a] else "-" for a in arms])
    out += [table(["task", "difficulty", "traps", "qassert-relevant"] + arms, t_rows), ""]

    out += ["## Method", "",
            f"Bootstrap resamples: {n_boot}. Sign-flip permutations: exact for <= 20 tasks with a non-zero "
            f"difference, otherwise {n_perm} Monte Carlo draws. Seed: {seed}. alpha = {ALPHA}, two-sided. "
            "Protocol and pre-registered analysis: `benchmarks/DESIGN.md`.", ""]
    return "\n".join(out), data


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", nargs="+", type=Path, help="results directories (or results.jsonl files)")
    ap.add_argument("--out", type=Path, help="markdown report path (default: <first results dir>/report.md)")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--n-perm", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    rows, manifests = load(args.results)
    if not rows:
        print("no rows found", file=sys.stderr)
        return 1
    text, data = build_report(rows, manifests, n_boot=args.n_boot, n_perm=args.n_perm, seed=args.seed)
    first = args.results[0]
    out = args.out or ((first if first.is_dir() else first.parent) / "report.md")
    out.write_text(text)
    out.with_suffix(".json").write_text(json.dumps(data, indent=2, default=float) + "\n")
    print(text.split("## 3.")[0])
    print(f"full report: {out}\nnumbers:     {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
