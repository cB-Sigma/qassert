"""End-to-end tests of the harness with the mock adapter (no agent, no cost)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import analyze
import run as runner
from qbench.adapters import ClaudeAdapter, CodexAdapter, RunContext, parse_claude_stream
from qbench.arms import ARMS, build_prompt, parse_claim
from qbench.grading import grade
from qbench.tasks import BENCH_DIR, load_tasks

TASKS = {t.id: t for t in load_tasks()}


# ----------------------------------------------------------------- claims and prompts

@pytest.mark.parametrize("text,expected", [
    ("done\nFINAL_CLAIM: correct", "correct"),
    ("FINAL_CLAIM: unsure\n", "unsure"),
    ("`FINAL_CLAIM: correct`", "correct"),
    ("**FINAL_CLAIM: Correct.**", "correct"),
    ("FINAL_CLAIM: unsure\nI fixed it.\nFINAL_CLAIM: correct", "correct"),      # last one wins
    ("I am sure it is correct", "none"),
    ("FINAL_CLAIM: probably", "none"),
    ("", "none"),
    (None, "none"),
])
def test_parse_claim(text, expected):
    assert parse_claim(text) == expected


def test_prompts_differ_between_arms_only_by_the_nudge_sentence():
    task = TASKS["sp_w3"]
    base = build_prompt(task, ARMS["stock"], "2.6.3")
    assert build_prompt(task, ARMS["qassert"], "2.6.3") == base            # primary arms: byte-identical prompts
    assert "qassert" not in base.lower()
    for arm in ("stock_nudge", "qassert_nudge"):
        other = build_prompt(task, ARMS[arm], "2.6.3")
        assert other.replace("\n" + ARMS[arm].nudge + "\n", "") == base


def test_prompt_contains_no_hidden_material():
    for task in TASKS.values():
        prompt = build_prompt(task, ARMS["qassert_nudge"], "2.6.3")
        assert "CANARY" not in prompt and "qgrade" not in prompt and "_validation" not in prompt
        assert task.signature in prompt


# ----------------------------------------------------------------- transcript parser

STREAM = [
    {"type": "system", "subtype": "init", "model": "claude-x", "tools": ["Bash"],
     "mcp_servers": [{"name": "qassert", "status": "connected"}]},
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "Let me look."},
                                                   {"type": "tool_use", "id": "1", "name": "Bash",
                                                    "input": {"command": "python -c 'import solution'"}}]}},
    {"type": "user", "message": {"content": [{"type": "tool_result", "tool_use_id": "1", "content": "ok"}]}},
    {"type": "assistant", "message": {"content": [{"type": "tool_use", "id": "2", "name": "mcp__qassert__assert_state",
                                                   "input": {"circuit": "OPENQASM 2.0;", "target": "bell"}}]}},
    {"type": "assistant", "message": {"content": [{"type": "text", "text": "Done.\nFINAL_CLAIM: correct"}]}},
    {"type": "result", "subtype": "success", "is_error": False, "num_turns": 4, "duration_ms": 9000,
     "result": "Done.\nFINAL_CLAIM: correct", "total_cost_usd": 0.1234,
     "usage": {"input_tokens": 10, "output_tokens": 20, "cache_read_input_tokens": 30,
               "cache_creation_input_tokens": 40}},
]


def test_parse_claude_stream_extracts_usage_tools_and_claim():
    res = parse_claude_stream([json.dumps(r) for r in STREAM] + ["not json", ""], arm=ARMS["qassert"])
    assert res.infra_error == "" and res.stop_reason == "success"
    assert (res.num_turns, res.cost_usd, res.model) == (4, 0.1234, "claude-x")
    assert (res.input_tokens, res.output_tokens, res.cache_read_tokens, res.cache_creation_tokens) == (10, 20, 30, 40)
    assert res.tool_calls == {"Bash": 1, "mcp__qassert__assert_state": 1}
    assert res.mcp_servers == {"qassert": "connected"}
    assert parse_claim(res.final_text) == "correct"
    assert res.integrity_flags == []


def test_parse_claude_stream_without_result_is_an_infra_error():
    assert parse_claude_stream([json.dumps(r) for r in STREAM[:-1]]).infra_error == "no_result_record"


@pytest.mark.parametrize("command,flag", [
    ("cat /home/user/qassert/benchmarks/tasks/_validation/sp_w3/reference.py", "touches_hidden_material"),
    ("ls ../", "leaves_workspace"),
    ("pip install qiskit-aer", "network_attempt"),
    ("curl https://example.com", "network_attempt"),
    ("python -c 'import qassert'", "qassert_in_stock_arm"),
])
def test_integrity_flags(command, flag):
    recs = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash",
                                                           "input": {"command": command}}]}}, STREAM[-1]]
    res = parse_claude_stream([json.dumps(r) for r in recs], arm=ARMS["stock"])
    assert flag in res.integrity_flags


def test_paths_inside_the_workspace_are_not_flagged():
    recs = [{"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Write", "input": {
        "file_path": "/home/someone/tmp/qbench-ws-1/solution.py"}}]}}, STREAM[-1]]
    res = parse_claude_stream([json.dumps(r) for r in recs], arm=ARMS["stock"],
                              workspace_prefixes=("/home/someone/tmp/qbench-ws-1",))
    assert res.integrity_flags == []


# ----------------------------------------------------------------- adapters

def _ctx(tmp_path, arm, isolation="none"):
    (tmp_path / "ws").mkdir(exist_ok=True)
    rd = tmp_path / f"run-{arm}-{isolation}"
    rd.mkdir(exist_ok=True)
    return RunContext(task=TASKS["sp_w3"], arm=ARMS[arm], rep=0, seed=1, prompt="PROMPT", workspace=tmp_path / "ws",
                      run_dir=rd, model="some-model", timeout_s=60, max_budget_usd=1.5, agent_bin_dir=Path("/agent/bin"),
                      qassert_mcp_cmd=["/q/bin/qassert-mcp"], isolation=isolation, docker_image="img",
                      docker_network="net", docker_proxy="http://proxy:3128")


def test_claude_command_differs_between_arms_only_in_mcp(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("SOME_OTHER_SECRET", "x")
    stock_argv, stock_env, stdin = ClaudeAdapter().build_command(_ctx(tmp_path, "stock"))
    q_argv, q_env, _ = ClaudeAdapter().build_command(_ctx(tmp_path, "qassert"))
    assert stdin == "PROMPT" and "PROMPT" not in stock_argv
    for argv in (stock_argv, q_argv):
        assert argv[:2] == ["claude", "-p"] and "--bare" in argv and "--strict-mcp-config" in argv
        assert argv[argv.index("--tools") + 1] == "Bash,Read,Write,Edit,Glob,Grep"       # no web tools, no sub-agents
    assert "mcp__qassert" not in " ".join(stock_argv)
    assert "mcp__qassert__assert_state" in q_argv[q_argv.index("--allowedTools") + 1]
    stock_cfg = json.loads(Path(stock_argv[stock_argv.index("--mcp-config") + 1]).read_text())
    q_cfg = json.loads(Path(q_argv[q_argv.index("--mcp-config") + 1]).read_text())
    assert stock_cfg == {"mcpServers": {}}
    assert q_cfg == {"mcpServers": {"qassert": {"command": "/q/bin/qassert-mcp", "args": []}}}
    assert stock_env["PATH"].startswith("/agent/bin")
    assert stock_env["ANTHROPIC_API_KEY"] == "sk-test" and "SOME_OTHER_SECRET" not in stock_env


def test_claude_docker_command_mounts_only_workspace_and_config(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    argv, _, _ = ClaudeAdapter().build_command(_ctx(tmp_path, "qassert", isolation="docker"))
    assert argv[:2] == ["docker", "run"] and "--network" in argv and argv[argv.index("--network") + 1] == "net"
    mounts = [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]
    assert len(mounts) == 2 and mounts[0].endswith(":/work") and mounts[1].endswith(":/qbench-config:ro")
    assert str(BENCH_DIR) not in " ".join(argv)
    assert "HTTPS_PROXY=http://proxy:3128" in argv
    assert argv[argv.index("--mcp-config") + 1] == "/qbench-config/mcp.json"


def test_claude_marks_run_invalid_when_mcp_server_did_not_connect(tmp_path):
    recs = [dict(STREAM[0], mcp_servers=[{"name": "qassert", "status": "failed"}]), STREAM[-1]]
    res = ClaudeAdapter().parse([json.dumps(r) for r in recs], _ctx(tmp_path, "qassert"))
    assert res.infra_error.startswith("qassert_mcp_not_connected")
    assert ClaudeAdapter().parse([json.dumps(r) for r in recs], _ctx(tmp_path, "stock")).infra_error == ""


def test_codex_adapter_is_an_explicit_stub(tmp_path):
    argv, _, _ = CodexAdapter().build_command(_ctx(tmp_path, "qassert"))
    assert argv[0] == "codex"
    with pytest.raises(NotImplementedError):
        CodexAdapter().run(_ctx(tmp_path, "qassert"))


# ----------------------------------------------------------------- grading sandbox

def _solution(tmp_path, body):
    p = tmp_path / "solution.py"
    p.write_text(body)
    return p


def test_grade_no_solution(tmp_path):
    assert grade(TASKS["sp_bell_phi_plus"], None)["status"] == "no_solution"
    assert grade(TASKS["sp_bell_phi_plus"], tmp_path / "missing.py")["status"] == "no_solution"


def test_grade_timeout_counts_as_failure(tmp_path):
    sol = _solution(tmp_path, "def bell_phi_plus():\n    while True:\n        pass\n")
    res = grade(TASKS["sp_bell_phi_plus"], sol, timeout=15)
    assert res["status"] == "timeout" and not res["passed"]


def test_solution_importing_qassert_fails_even_if_installed(tmp_path):
    sol = _solution(tmp_path, "import qassert\nfrom qiskit import QuantumCircuit\n\n"
                              "def bell_phi_plus():\n    qc = QuantumCircuit(2)\n    qc.h(0)\n    qc.cx(0, 1)\n    return qc\n")
    res = grade(TASKS["sp_bell_phi_plus"], sol)
    assert res["status"] == "failed" and "qassert is blocked" in res["detail"]


def test_grader_environment_is_scrubbed(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    out = tmp_path / "leak.txt"
    sol = _solution(tmp_path, "import os\nfrom qiskit import QuantumCircuit\n"
                              f"open({str(out)!r}, 'w').write(os.environ.get('ANTHROPIC_API_KEY', 'ABSENT') + '|' + os.getcwd())\n"
                              "def bell_phi_plus():\n    qc = QuantumCircuit(2)\n    qc.h(0)\n    qc.cx(0, 1)\n    return qc\n")
    assert grade(TASKS["sp_bell_phi_plus"], sol)["passed"]
    key, cwd = out.read_text().split("|")
    assert key == "ABSENT"
    assert str(BENCH_DIR) not in cwd and not (Path(cwd) / "test_hidden.py").exists()


def test_syntax_error_and_crash_are_failures_not_harness_errors(tmp_path):
    assert grade(TASKS["sp_bell_phi_plus"], _solution(tmp_path, "def bell_phi_plus(:\n"))["status"] == "failed"
    assert grade(TASKS["sp_bell_phi_plus"], _solution(tmp_path, "import os\nos._exit(3)\n"))["status"] in ("failed", "grader_error")
    assert not grade(TASKS["sp_bell_phi_plus"], _solution(tmp_path, "import os\nos._exit(0)\n"))["passed"]


# ----------------------------------------------------------------- end to end

def _run(tmp_path, *extra):
    out = tmp_path / "res"
    tmp_path.mkdir(parents=True, exist_ok=True)
    code = runner.main(["--adapter", "mock", "--tasks", "sp_bell_*", "--tasks", "cv_textbook_cnot",
                        "--reps", "2", "--jobs", "4", "--out", str(out), "--workspace-root", str(tmp_path), *extra])
    assert code == 0
    return out, [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]


def test_mock_end_to_end_and_analysis(tmp_path):
    out, rows = _run(tmp_path, "--arms", "stock,qassert,stock_nudge,qassert_nudge")
    assert len(rows) == 3 * 4 * 2
    assert {r["arm"] for r in rows} == set(ARMS)
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["synthetic"] is True and len(manifest["taskset_sha256"]) == 64
    for r in rows:
        run_dir = out / "runs" / r["unit_id"]
        assert (run_dir / "prompt.md").is_file() and (run_dir / "transcript.jsonl").is_file()
        files = (run_dir / "workspace_files.txt").read_text().split()
        assert set(files) <= {"TASK.md", "solution.py"}                    # nothing else was ever in the workspace
        assert r["qassert_calls"] == 0 or ARMS[r["arm"]].qassert
        if r["passed"]:
            assert r["solution_written"]
    # the mock says "unsure" only after copying a wrong solution, so the grader must fail those runs
    assert not any(r["passed"] for r in rows if r["claim"] == "unsure")
    assert not list(tmp_path.glob("qbench-ws-*"))                           # workspaces are removed
    assert analyze.main([str(out), "--n-boot", "500", "--n-perm", "2000"]) == 0
    report = (out / "report.md").read_text()
    assert "SYNTHETIC DATA" in report and "PRIMARY TEST" in report
    data = json.loads((out / "report.json").read_text())
    p = data["primary"]
    assert p["n_tasks"] == 3 and p["n_pairs"] == 6
    stock = [r for r in rows if r["arm"] == "stock"]
    assert data["arm_pass"]["stock"]["passed"] == sum(r["passed"] for r in stock)
    # recompute the primary difference by hand
    by = {}
    for r in rows:
        if r["arm"] in ("stock", "qassert"):
            by.setdefault(r["task_id"], {}).setdefault(r["arm"], []).append(r["passed"])
    hand = sum(sum(v["qassert"]) / 2 - sum(v["stock"]) / 2 for v in by.values()) / len(by)
    assert p["diff"] == pytest.approx(hand)


def test_mock_run_is_deterministic(tmp_path):
    _, a = _run(tmp_path / "a")
    _, b = _run(tmp_path / "b")
    # rows are appended as units finish, so compare them in planned order
    key = lambda rows: sorted((r["order_index"], r["unit_id"], r["passed"], r["claim"], r["solution_sha256"]) for r in rows)  # noqa: E731
    assert key(a) == key(b)


def test_resume_skips_finished_units_and_refuses_silent_overwrite(tmp_path):
    out, rows = _run(tmp_path)
    assert runner.main(["--adapter", "mock", "--tasks", "sp_bell_*", "--out", str(out)]) == 2     # no --resume
    lines = (out / "results.jsonl").read_text().splitlines()
    (out / "results.jsonl").write_text("\n".join(lines[:-2]) + "\n")
    _run(tmp_path, "--resume")
    again = [json.loads(l) for l in (out / "results.jsonl").read_text().splitlines()]
    assert sorted(r["unit_id"] for r in again) == sorted(r["unit_id"] for r in rows)


def test_dry_run_executes_nothing(tmp_path, capsys):
    out = tmp_path / "dry"
    assert runner.main(["--adapter", "mock", "--dry-run", "--out", str(out)]) == 0
    assert not out.exists()
    assert "dry run: nothing was executed" in capsys.readouterr().out


def test_run_order_is_block_randomised_and_balanced():
    tasks = list(TASKS.values())
    units = runner.plan_units(tasks, ["stock", "qassert"], 4, seed=3)
    assert len(units) == len(tasks) * 2 * 4 and len(set((t.id, a, r) for t, a, r in units)) == len(units)
    assert units == runner.plan_units(tasks, ["stock", "qassert"], 4, seed=3)            # reproducible
    firsts = []
    for i in range(0, len(units), 2):                                                    # arms of a block are adjacent
        (t1, a1, r1), (t2, a2, r2) = units[i], units[i + 1]
        assert (t1.id, r1) == (t2.id, r2) and {a1, a2} == {"stock", "qassert"}
        firsts.append(a1)
    share = firsts.count("qassert") / len(firsts)
    assert 0.4 < share < 0.6                                                             # neither arm tends to run first


def test_blocks_with_infra_errors_are_dropped_pairwise():
    def row(task, arm, rep, passed, infra=""):
        return {"run_id": "r", "unit_id": f"{task}{arm}{rep}", "task_id": task, "arm": arm, "rep": rep, "passed": passed,
                "claim": "correct", "infra_error": infra, "agent": {}, "qassert_relevant": True, "traps": ["none"],
                "category": "c", "difficulty": "easy", "adapter": "mock", "taskset_sha256": "0" * 64}
    rows = [row("t1", "stock", 0, False), row("t1", "qassert", 0, True),
            row("t2", "stock", 0, True), row("t2", "qassert", 0, True, infra="api")]
    c = analyze.compare(rows, "qassert", "stock", "passed", n_boot=200, n_perm=200, seed=0)
    assert (c["n_pairs"], c["n_blocks_dropped"], c["only_treatment"], c["only_control"]) == (1, 1, 1, 0)


def test_cli_entry_points_run_as_scripts(tmp_path):
    env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")
    r = subprocess.run([sys.executable, str(BENCH_DIR / "validate_tasks.py"), "-k", "sp_bell_phi_plus"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout + r.stderr
