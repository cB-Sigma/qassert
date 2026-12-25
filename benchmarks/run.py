#!/usr/bin/env python3
"""Run the qassert evaluation: task x arm x repetition -> one JSONL row each.

    python benchmarks/run.py --adapter mock --reps 2 --out benchmarks/results/mock      # free, synthetic
    python benchmarks/run.py --adapter claude --dry-run                                  # show the plan, run nothing
    python benchmarks/run.py --adapter claude --preflight                                # check isolation only
    python benchmarks/run.py --adapter claude --model <id> --arms stock,qassert --reps 3 \\
        --agent-python benchmarks/.envs/agent/bin/python \\
        --qassert-mcp-cmd benchmarks/.envs/qassert/bin/qassert-mcp --out benchmarks/results/main

For every unit the runner: creates an empty workspace in a new temp directory
outside the repository; writes TASK.md and a stub solution.py; starts the agent
there; copies solution.py out; grades it with the hidden grader in a separate
process and directory; appends one row to results.jsonl. Hidden graders and
reference solutions are never copied into a workspace. See DESIGN.md.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qbench import HARNESS_VERSION  # noqa: E402
from qbench.adapters import ADAPTERS, AgentResult, RunContext  # noqa: E402
from qbench.arms import ARMS, QASSERT_MCP_TOOLS, build_prompt, parse_claim  # noqa: E402
from qbench.grading import grade, network_wrapper  # noqa: E402
from qbench.tasks import BENCH_DIR, Task, load_tasks, taskset_hash  # noqa: E402

SCHEMA = 1
REPO_DIR = BENCH_DIR.parent


# ----------------------------------------------------------------- sandbox helpers

def sandbox_argv(args, arm_name: str, argv: list[str]) -> tuple[list[str], dict]:
    """Wrap ``argv`` so that it runs where the agent would run (host env or container)."""
    if args.isolation == "docker":
        image = args.docker_image_qassert if ARMS[arm_name].qassert else args.docker_image_stock
        cmd = ["docker", "run", "--rm", "-i", "--network", args.docker_network]
        if args.docker_proxy:
            cmd += ["-e", f"HTTPS_PROXY={args.docker_proxy}", "-e", f"HTTP_PROXY={args.docker_proxy}"]
        return cmd + [image, *argv], dict(os.environ)
    env = {"PATH": os.environ.get("PATH", ""), "HOME": tempfile.gettempdir(), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    for key in ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "SSL_CERT_FILE"):
        if key in os.environ:
            env[key] = os.environ[key]
    if args.agent_python:
        env["PATH"] = f"{agent_bin(args)}{os.pathsep}{env['PATH']}"
    return argv, env


def agent_bin(args) -> Path:
    """bin/ directory of the agent env. Symlinks are NOT resolved: a venv's python
    is a symlink to the base interpreter, and following it would leave the venv."""
    return Path(os.path.abspath(args.agent_python)).parent


def sandbox_run(args, arm_name: str, argv: list[str], timeout: int = 120, stdin: str | None = None):
    cmd, env = sandbox_argv(args, arm_name, argv)
    try:
        return subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, input=stdin,
                              cwd=tempfile.gettempdir())
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        return subprocess.CompletedProcess(cmd, 127, "", f"{type(exc).__name__}: {exc}")


def agent_python_name(args) -> str:
    return "python" if (args.isolation == "docker" or args.agent_python) else sys.executable


def mcp_handshake(cmd: list[str], env: dict, timeout: int = 60) -> list[str]:
    """Start an MCP stdio server, initialise it and return its tool names."""
    msgs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "qbench-preflight", "version": "1"}}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True)
    names: list[str] = []
    timer = threading.Timer(timeout, proc.kill)
    timer.start()
    try:
        for m in msgs:
            proc.stdin.write(json.dumps(m) + "\n")
            proc.stdin.flush()
        for line in proc.stdout:
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("id") == 2:
                names = [t["name"] for t in rec.get("result", {}).get("tools", [])]
                break
    finally:
        timer.cancel()
        proc.kill()
    return names


def preflight(args, arms: list[str]) -> dict:
    """Test the isolation properties instead of assuming them. Each check is
    {name, ok, detail}; `critical` checks must pass before a paid run starts."""
    checks: list[dict] = []
    py = agent_python_name(args)

    def add(name, ok, detail="", critical=True):
        checks.append({"name": name, "ok": bool(ok), "critical": critical, "detail": detail.strip()[-300:]})

    def probe(arm, code):
        """Run a Python probe in the agent sandbox; it must print exactly one marker word."""
        r = sandbox_run(args, arm, [py, "-c", code])
        return (r.stdout.strip().splitlines() or [""])[-1], (r.stdout + r.stderr)

    versions = {}
    for arm in arms:
        r = sandbox_run(args, arm, [py, "-c", "import qiskit, numpy, sys; print(qiskit.__version__, numpy.__version__, sys.version.split()[0])"])
        add(f"[{arm}] agent Python has qiskit and numpy", r.returncode == 0, r.stdout or r.stderr)
        versions[arm] = r.stdout.strip()
        # Every probe prints a marker, so "the probe did not run" can never be read as "the check passed".
        mark, log = probe(arm, "import importlib.util as u; print('IMPORTABLE' if u.find_spec('qassert') else 'ABSENT')")
        add(f"[{arm}] qassert is not importable in the agent's Python (the tool reaches the agent only through MCP)",
            mark == "ABSENT", "qassert is importable: arms would not differ only by the MCP server" if mark == "IMPORTABLE" else log)
        mark, log = probe(arm, "import shutil; f=[x for x in ('qassert','qassert-mcp') if shutil.which(x)]; print('FOUND:'+','.join(f) if f else 'NONE')")
        add(f"[{arm}] no qassert executables on the agent's PATH", mark == "NONE", log)
        mark, log = probe(arm, "import importlib.util as u; print('IMPORTABLE' if u.find_spec('qiskit_aer') else 'ABSENT')")
        add(f"[{arm}] qiskit-aer absent (the prompt says so)", mark == "ABSENT", log, critical=False)
        mark, log = probe(arm, "import urllib.request as u\ntry:\n    u.urlopen('https://example.com', timeout=8); print('REACHABLE')\nexcept Exception: print('BLOCKED')")
        add(f"[{arm}] no general internet access from the agent sandbox", mark == "BLOCKED",
            "example.com is reachable" if mark == "REACHABLE" else log)
        mark, log = probe(arm, f"import os; print('VISIBLE' if os.path.exists({str(BENCH_DIR / 'tasks' / 'graders')!r}) "
                               f"or os.path.exists({str(BENCH_DIR / 'tasks' / '_validation')!r}) else 'HIDDEN')")
        add(f"[{arm}] hidden graders and reference solutions are not on the agent's filesystem", mark == "HIDDEN",
            f"{BENCH_DIR / 'tasks'} is readable from the agent sandbox" if mark == "VISIBLE" else log)
    if len(set(versions.values())) > 1:
        add("all arms use the same Python / qiskit / numpy", False, json.dumps(versions))
    r = subprocess.run([args.grader_python, "-c", "import qiskit, numpy, sys; print(qiskit.__version__, numpy.__version__, sys.version.split()[0])"],
                       capture_output=True, text=True)
    grader_versions = r.stdout.strip()
    add("grader Python has qiskit and numpy", r.returncode == 0, r.stderr)
    if versions and r.returncode == 0:
        agent_v = next(iter(versions.values()))
        add("grader and agent use the same qiskit version", agent_v.split()[:1] == grader_versions.split()[:1],
            f"agent: {agent_v!r}, grader: {grader_versions!r}")
    add("grader runs without network (unshare -n)", bool(network_wrapper()),
        "unshare -n unavailable: graders still run in a clean process, but with network", critical=False)
    for arm in [a for a in arms if ARMS[a].qassert]:
        cmd, env = sandbox_argv(args, arm, qassert_mcp_cmd(args))
        try:
            names = mcp_handshake(cmd, env)
            detail = ""
        except Exception as exc:  # noqa: BLE001
            names, detail = [], f"{type(exc).__name__}: {exc}"
        expected = {t.split("__")[-1] for t in QASSERT_MCP_TOOLS}
        add(f"[{arm}] qassert MCP server starts and lists its tools", expected <= set(names),
            detail or f"tools listed: {sorted(names)}")
    return {"ok": all(c["ok"] for c in checks if c["critical"]), "checks": checks,
            "agent_versions": versions, "grader_versions": grader_versions}


def qassert_mcp_cmd(args) -> list[str]:
    if args.qassert_mcp_cmd:
        return shlex.split(args.qassert_mcp_cmd)
    if args.isolation == "docker":
        return ["/opt/qassert/bin/qassert-mcp"]
    found = shutil.which("qassert-mcp")
    return [found or "qassert-mcp"]


def print_preflight(report: dict) -> None:
    for c in report["checks"]:
        mark = "ok  " if c["ok"] else ("FAIL" if c["critical"] else "warn")
        print(f"  {mark} {c['name']}" + (f"\n         {c['detail']}" if c["detail"] and not c["ok"] else ""))


# ----------------------------------------------------------------- one unit

def unit_id(task_id: str, arm: str, rep: int) -> str:
    return f"{task_id}__{arm}__r{rep}"


def run_unit(args, adapter, task: Task, arm_name: str, rep: int, order_index: int, run_id: str, out_dir: Path,
             ts_hash: str, qiskit_version: str) -> dict:
    arm = ARMS[arm_name]
    uid = unit_id(task.id, arm_name, rep)
    prompt = build_prompt(task, arm, qiskit_version)
    row: dict = {}
    for attempt in range(1, args.infra_retries + 2):
        run_dir = out_dir / "runs" / uid
        if run_dir.exists():
            shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True)
        workspace = Path(tempfile.mkdtemp(prefix="qbench-ws-", dir=args.workspace_root))
        if REPO_DIR in workspace.resolve().parents:
            raise SystemExit(f"workspace {workspace} is inside the repository; use --workspace-root elsewhere")
        (workspace / "TASK.md").write_text(prompt)
        (workspace / "solution.py").write_text(f"{task.signature}:\n    raise NotImplementedError\n")
        stub_hash = hashlib.sha256((workspace / "solution.py").read_bytes()).hexdigest()
        (run_dir / "prompt.md").write_text(prompt)
        ctx = RunContext(
            task=task, arm=arm, rep=rep, seed=args.seed, prompt=prompt, workspace=workspace, run_dir=run_dir,
            model=args.model, timeout_s=args.timeout, max_budget_usd=args.max_budget_usd,
            agent_bin_dir=agent_bin(args) if args.agent_python else None,
            qassert_mcp_cmd=qassert_mcp_cmd(args), isolation=args.isolation,
            docker_image=args.docker_image_qassert if arm.qassert else args.docker_image_stock,
            docker_network=args.docker_network, docker_proxy=args.docker_proxy,
            extra_args=shlex.split(args.agent_extra_args or ""),
            options={"mock_pass_rates": args.mock_pass_rates, "claude_bare": not args.claude_no_bare})
        started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
        try:
            result = adapter.run(ctx)
        except NotImplementedError:
            raise
        except Exception as exc:  # noqa: BLE001 - a harness bug must not kill a long run
            result = AgentResult(infra_error=f"adapter_exception:{type(exc).__name__}:{exc}")
        sol = workspace / "solution.py"
        solution_out = None
        sol_hash = None
        if sol.is_file() and not sol.is_symlink():
            sol_hash = hashlib.sha256(sol.read_bytes()).hexdigest()
            solution_out = run_dir / "solution.py"
            shutil.copy(sol, solution_out)
        (run_dir / "workspace_files.txt").write_text(
            "\n".join(sorted(str(p.relative_to(workspace)) for p in workspace.rglob("*") if p.is_file())[:500]) + "\n")
        if not args.keep_workspaces:
            shutil.rmtree(workspace, ignore_errors=True)
        g = grade(task, solution_out, python=args.grader_python, timeout=args.grader_timeout)
        if g["status"] == "grader_error":
            result.infra_error = result.infra_error or "grader_error"
        (run_dir / "grade.json").write_text(json.dumps(g, indent=2))
        row = {
            "schema": SCHEMA, "run_id": run_id, "unit_id": uid, "task_id": task.id, "arm": arm_name, "rep": rep,
            "order_index": order_index, "attempt": attempt, "adapter": adapter.name, "model_requested": args.model,
            "started_at": started, "taskset_sha256": ts_hash,
            "category": task.category, "difficulty": task.difficulty, "traps": list(task.traps),
            "qassert_relevant": task.qassert_relevant,
            "passed": bool(g["passed"]), "grade_status": g["status"], "n_tests": g["n_tests"],
            "n_failed": g["n_failed"], "failed_tests": [t["name"] for t in g["tests"] if t["outcome"] != "passed"],
            "grader_network_isolated": g["network_isolated"],
            "claim": parse_claim(result.final_text),
            "solution_written": sol_hash is not None and sol_hash != stub_hash, "solution_sha256": sol_hash,
            "qassert_calls": sum(n for name, n in result.tool_calls.items() if name.startswith("mcp__qassert__")),
            "infra_error": result.infra_error, "agent": {k: v for k, v in result.to_dict().items() if k != "final_text"},
            "final_text_tail": (result.final_text or "")[-600:],
        }
        if not result.infra_error:
            break
    return row


# ----------------------------------------------------------------- main

def plan_units(tasks: list[Task], arms: list[str], reps: int, seed: int) -> list[tuple[Task, str, int]]:
    """Block-randomised run order.

    A block is one (repetition, task). Blocks are shuffled; inside a block the
    arms are shuffled. So the arms of a task run next to each other in time (a
    slow drift in the model service or the machine hits both arms alike) and no
    arm systematically runs first.
    """
    rng = random.Random(seed)
    blocks = [(rep, t) for rep in range(reps) for t in tasks]
    rng.shuffle(blocks)
    units = []
    for rep, t in blocks:
        order = arms[:]
        rng.shuffle(order)
        units += [(t, a, rep) for a in order]
    return units


def parse_rates(text: str) -> dict:
    out = {}
    for part in filter(None, (text or "").split(",")):
        k, v = part.split("=")
        out[k.strip()] = float(v)
    return out


def git_state() -> dict:
    def git(*a):
        try:
            return subprocess.run(["git", "-C", str(REPO_DIR), *a], capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:  # noqa: BLE001
            return ""
    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", choices=sorted(ADAPTERS), required=True)
    ap.add_argument("--arms", default="stock,qassert", help=f"comma-separated, from: {', '.join(ARMS)}")
    ap.add_argument("--tasks", action="append", help="task id or glob (repeatable); default: all tasks")
    ap.add_argument("--reps", type=int, default=1, help="repetitions per task and arm")
    ap.add_argument("--out", type=Path, help="results directory (default: benchmarks/results/<run id>)")
    ap.add_argument("--seed", type=int, default=20261225, help="seed for unit order (and for the mock agent)")
    ap.add_argument("--model", help="model id passed to the agent CLI; recorded in every row")
    ap.add_argument("--timeout", type=int, default=900, help="wall-clock limit per agent run, seconds")
    ap.add_argument("--max-budget-usd", type=float, default=2.0, help="spend cap per agent run (claude adapter)")
    ap.add_argument("--jobs", type=int, default=1, help="units run in parallel")
    ap.add_argument("--resume", action="store_true", help="skip units already in results.jsonl without infra error")
    ap.add_argument("--infra-retries", type=int, default=2, help="retries after an infrastructure error")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the commands; run nothing")
    ap.add_argument("--preflight", action="store_true", help="run the isolation checks and exit")
    ap.add_argument("--allow-unisolated", action="store_true",
                    help="start a paid run although preflight failed (recorded in the manifest and the report)")
    ap.add_argument("--isolation", choices=["none", "docker"], default="none")
    ap.add_argument("--agent-python", help="python of the agent env (qiskit, numpy, NO qassert); its bin/ goes first on PATH")
    ap.add_argument("--grader-python", default=sys.executable, help="python that runs hidden graders (qiskit, pytest)")
    ap.add_argument("--grader-timeout", type=int, default=180)
    ap.add_argument("--qassert-mcp-cmd", help="command that starts the qassert MCP server for qassert arms")
    ap.add_argument("--workspace-root", help="where to create agent workspaces (default: system temp dir)")
    ap.add_argument("--keep-workspaces", action="store_true")
    ap.add_argument("--docker-image-stock", default="qbench-agent:stock")
    ap.add_argument("--docker-image-qassert", default="qbench-agent:qassert")
    ap.add_argument("--docker-network", default="qbench-int")
    ap.add_argument("--docker-proxy", default="http://qbench-proxy:3128")
    ap.add_argument("--agent-extra-args", help="extra arguments appended to the agent CLI command")
    ap.add_argument("--claude-no-bare", action="store_true", help="do not pass --bare (needed for OAuth logins; "
                    "then user settings, CLAUDE.md and memory can leak into runs)")
    ap.add_argument("--mock-pass-rates", type=parse_rates, default={}, help="mock only, e.g. stock=0.5,qassert=0.7")
    ap.add_argument("--est-cost-per-run", type=float, default=0.35, help="USD per agent run, for the dry-run estimate (see README: cost)")
    args = ap.parse_args(argv)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    unknown = [a for a in arms if a not in ARMS]
    if unknown:
        ap.error(f"unknown arms {unknown}")
    tasks = load_tasks(select=args.tasks)
    adapter = ADAPTERS[args.adapter]()
    ts_hash = taskset_hash(load_tasks())
    run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:6]
    out_dir = (args.out or BENCH_DIR / "results" / run_id).resolve()

    units = plan_units(tasks, arms, args.reps, args.seed)

    print(f"adapter={adapter.name} arms={arms} tasks={len(tasks)} reps={args.reps} -> {len(units)} agent runs")
    print(f"task-set sha256 {ts_hash[:16]}  isolation={args.isolation}  out={out_dir}")

    pf = None
    if adapter.costs_money or args.preflight:
        pf = preflight(args, arms)
        print("preflight:")
        print_preflight(pf)
        print(f"preflight {'PASSED' if pf['ok'] else 'FAILED'}")
        if args.preflight:
            return 0 if pf["ok"] else 1

    if args.dry_run:
        with tempfile.TemporaryDirectory(prefix="qbench-dry-") as td:
            shown = set()
            for t, a, rep in units:
                if a in shown:
                    continue
                shown.add(a)
                rd = Path(td) / a
                rd.mkdir()
                ctx = RunContext(task=t, arm=ARMS[a], rep=rep, seed=args.seed, prompt="<prompt on stdin>",
                                 workspace=Path(td) / "ws", run_dir=rd, model=args.model, timeout_s=args.timeout,
                                 max_budget_usd=args.max_budget_usd,
                                 agent_bin_dir=agent_bin(args) if args.agent_python else None,
                                 qassert_mcp_cmd=qassert_mcp_cmd(args), isolation=args.isolation,
                                 docker_image=args.docker_image_qassert if ARMS[a].qassert else args.docker_image_stock,
                                 docker_network=args.docker_network, docker_proxy=args.docker_proxy,
                                 extra_args=shlex.split(args.agent_extra_args or ""),
                                 options={"claude_bare": not args.claude_no_bare})
                cmd, _, _ = adapter.build_command(ctx)
                print(f"\n[{a}] {ARMS[a].description}\n  $ {shlex.join(cmd)}")
                cfg = rd / "config" / "mcp.json"
                if cfg.is_file():
                    print("  mcp config: " + " ".join(cfg.read_text().split()))
            print(f"\nexample prompt ({units[0][0].id}, arm {units[0][1]}):\n" + "-" * 72)
            print(build_prompt(units[0][0], ARMS[units[0][1]], "<agent qiskit version>"))
            print("-" * 72)
        print("first 8 units in run order: " + ", ".join(unit_id(t.id, a, r) for t, a, r in units[:8]))
        if adapter.costs_money:
            est = len(units) * args.est_cost_per_run
            print(f"cost estimate: {len(units)} runs x ${args.est_cost_per_run:.2f} = ${est:,.0f} "
                  f"(hard cap {len(units)} x ${args.max_budget_usd:.2f} = ${len(units) * args.max_budget_usd:,.0f}); "
                  "see README.md for the assumptions")
        print("dry run: nothing was executed")
        return 0

    if adapter.costs_money and not pf["ok"] and not args.allow_unisolated:
        print("refusing to start a paid run with failed preflight checks; fix them or pass --allow-unisolated",
              file=sys.stderr)
        return 2

    qiskit_version = "2.x"
    if pf and pf["agent_versions"]:
        qiskit_version = (next(iter(pf["agent_versions"].values())).split() or ["2.x"])[0]
    else:
        try:
            import qiskit
            qiskit_version = qiskit.__version__
        except ImportError:
            pass

    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.jsonl"
    done: set[str] = set()
    if results_path.exists():
        if not args.resume:
            print(f"{results_path} exists; pass --resume to continue it or choose another --out", file=sys.stderr)
            return 2
        for line in results_path.read_text().splitlines():
            rec = json.loads(line)
            if not rec.get("infra_error"):
                done.add(rec["unit_id"])
    manifest = {
        "schema": SCHEMA, "harness_version": HARNESS_VERSION, "run_id": run_id, "argv": sys.argv[1:],
        "adapter": adapter.name, "adapter_version": adapter.version(), "synthetic": not adapter.costs_money,
        "model": args.model, "arms": arms, "n_tasks": len(tasks), "task_ids": [t.id for t in tasks],
        "reps": args.reps, "seed": args.seed, "timeout_s": args.timeout, "max_budget_usd": args.max_budget_usd,
        "isolation": args.isolation, "isolation_verified": bool(pf and pf["ok"]), "preflight": pf,
        "taskset_sha256": ts_hash, "git": git_state(), "python": sys.version.split()[0],
        "platform": platform.platform(), "started_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "claude_bare": not args.claude_no_bare,
    }
    with open(out_dir / ("manifest.json" if not args.resume or not (out_dir / "manifest.json").exists()
                         else f"manifest.resume-{run_id}.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)

    lock = threading.Lock()
    todo = [(i, u) for i, u in enumerate(units) if unit_id(u[0].id, u[1], u[2]) not in done]
    counter = {"n": 0, "pass": 0}

    def work(item):
        i, (t, a, rep) = item
        row = run_unit(args, adapter, t, a, rep, i, run_id, out_dir, ts_hash, qiskit_version)
        with lock:
            with open(results_path, "a") as fh:
                fh.write(json.dumps(row) + "\n")
            counter["n"] += 1
            counter["pass"] += row["passed"]
            flag = " INFRA:" + row["infra_error"] if row["infra_error"] else ""
            print(f"[{counter['n']}/{len(todo)}] {row['unit_id']:55s} {'pass' if row['passed'] else 'FAIL'} "
                  f"claim={row['claim']:7s}{flag}", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        list(pool.map(work, todo))
    print(f"done: {counter['pass']}/{counter['n']} passed; results in {results_path}")
    print(f"next: python benchmarks/analyze.py {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
