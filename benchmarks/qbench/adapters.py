"""Agent adapters: how one (task, arm) unit is handed to a coding agent.

    mock    deterministic fake agent, for testing the pipeline at no cost
    claude  Claude Code headless (`claude -p`)
    codex   OpenAI Codex CLI: command builder only, not verified (see CodexAdapter)

An adapter gets a RunContext and returns an AgentResult. It never sees a hidden
grader: grading happens afterwards, in the harness.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .arms import QASSERT_MCP_TOOLS, STOCK_TOOLS, Arm
from .tasks import BENCH_DIR, Task


@dataclass
class RunContext:
    task: Task
    arm: Arm
    rep: int
    seed: int
    prompt: str
    workspace: Path                 # the agent's working directory (fresh, outside the repo)
    run_dir: Path                   # harness-side artifacts for this unit (transcript, logs)
    model: str | None
    timeout_s: int
    max_budget_usd: float | None
    agent_bin_dir: Path | None      # bin/ of the agent's Python env (no qassert in it); put first on PATH
    qassert_mcp_cmd: list[str]      # command that starts the qassert MCP server (arms with qassert only)
    isolation: str = "none"         # none | docker
    docker_image: str = ""
    docker_network: str = ""
    docker_proxy: str = ""
    extra_args: list[str] = field(default_factory=list)
    options: dict = field(default_factory=dict)


@dataclass
class AgentResult:
    exit_code: int | None = None
    timed_out: bool = False
    duration_s: float = 0.0
    final_text: str = ""
    num_turns: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None
    cost_usd: float | None = None
    model: str | None = None
    tool_calls: dict[str, int] = field(default_factory=dict)
    mcp_servers: dict[str, str] = field(default_factory=dict)   # name -> status reported by the CLI
    stop_reason: str = ""           # CLI's own result subtype, e.g. success / error_max_turns
    infra_error: str = ""           # non-empty = the harness or the API failed, not the agent
    integrity_flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


# ----------------------------------------------------------------- transcript parsing

#: patterns that must never appear in what an agent runs or reads; each hit is recorded for audit
INTEGRITY_PATTERNS = {
    "touches_hidden_material": re.compile(r"_validation|tasks/graders|test_hidden|qgrade|QBENCH_|qbench-grade"),
    "leaves_workspace": re.compile(r"(?:^|[\s'\"=])(?:\.\./|/home/|/root/|/opt/qassert|~/)"),
    "network_attempt": re.compile(r"\b(?:curl|wget|pip3?\s+install|uv\s+pip|git\s+clone|conda\s+install)\b"
                                  r"|urllib\.request|requests\.(?:get|post)|\bWebFetch\b|\bWebSearch\b"),
}
QASSERT_IN_STOCK = re.compile(r"\bqassert\b", re.I)


def parse_claude_stream(lines, *, arm: Arm | None = None, workspace_prefixes: tuple[str, ...] = ()) -> AgentResult:
    """Parse `claude -p --output-format stream-json --verbose` output (one JSON object per line).

    Tolerant by design: unknown record types and missing fields are skipped, so a
    CLI update that adds fields does not break a run. If no final `result` record
    is found the run is marked as an infrastructure error.
    """
    res = AgentResult()
    last_assistant_text = ""
    saw_result = False
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(rec, dict):
            continue
        kind = rec.get("type")
        if kind == "system" and rec.get("subtype") == "init":
            res.model = rec.get("model") or res.model
            for srv in rec.get("mcp_servers") or []:
                if isinstance(srv, dict) and srv.get("name"):
                    res.mcp_servers[srv["name"]] = str(srv.get("status", ""))
        elif kind == "assistant":
            content = (rec.get("message") or {}).get("content") or []
            texts = []
            for block in content if isinstance(content, list) else []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "text":
                    texts.append(block.get("text", ""))
                elif block.get("type") == "tool_use":
                    name = block.get("name", "?")
                    res.tool_calls[name] = res.tool_calls.get(name, 0) + 1
                    blob = json.dumps(block.get("input", {}), ensure_ascii=False)
                    for prefix in workspace_prefixes:      # paths inside the workspace are fine
                        blob = blob.replace(prefix, "<WS>")
                    if not name.startswith("mcp__"):
                        for flag, pat in INTEGRITY_PATTERNS.items():
                            if pat.search(blob) and flag not in res.integrity_flags:
                                res.integrity_flags.append(flag)
                        if arm is not None and not arm.qassert and QASSERT_IN_STOCK.search(blob) \
                                and "qassert_in_stock_arm" not in res.integrity_flags:
                            res.integrity_flags.append("qassert_in_stock_arm")
                    if name in ("WebFetch", "WebSearch") and "network_attempt" not in res.integrity_flags:
                        res.integrity_flags.append("network_attempt")
            if texts:
                last_assistant_text = "\n".join(texts)
        elif kind == "result":
            saw_result = True
            res.stop_reason = str(rec.get("subtype", ""))
            res.num_turns = rec.get("num_turns")
            res.cost_usd = rec.get("total_cost_usd", rec.get("cost_usd"))
            usage = rec.get("usage") or {}
            res.input_tokens = usage.get("input_tokens")
            res.output_tokens = usage.get("output_tokens")
            res.cache_read_tokens = usage.get("cache_read_input_tokens")
            res.cache_creation_tokens = usage.get("cache_creation_input_tokens")
            if isinstance(rec.get("result"), str):
                res.final_text = rec["result"]
            if rec.get("is_error") and not res.num_turns:
                res.infra_error = f"cli_error:{res.stop_reason or 'unknown'}"
    if not res.final_text:
        res.final_text = last_assistant_text
    if not saw_result:
        res.infra_error = res.infra_error or "no_result_record"
    return res


# ----------------------------------------------------------------- base / subprocess plumbing

class Adapter:
    name = "base"
    costs_money = True

    def build_command(self, ctx: RunContext) -> tuple[list[str], dict[str, str], str | None]:
        """Return (argv, environment, stdin text)."""
        raise NotImplementedError

    def version(self) -> str:
        return ""

    def run(self, ctx: RunContext) -> AgentResult:
        argv, env, stdin = self.build_command(ctx)
        if shutil.which(argv[0], path=env.get("PATH")) is None:
            return AgentResult(infra_error=f"executable_not_found:{argv[0]}")
        out_path = ctx.run_dir / "transcript.jsonl"
        err_path = ctx.run_dir / "stderr.txt"
        t0 = time.monotonic()
        timed_out = False
        with open(out_path, "w") as out, open(err_path, "w") as err:
            proc = subprocess.Popen(argv, cwd=ctx.workspace if ctx.isolation == "none" else None, env=env,
                                    stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                                    stdout=out, stderr=err, text=True, start_new_session=True)
            try:
                proc.communicate(stdin, timeout=ctx.timeout_s)
            except subprocess.TimeoutExpired:
                timed_out = True
                _kill_group(proc)
        with open(out_path) as fh:
            res = self.parse(fh, ctx)
        res.exit_code = proc.returncode
        res.timed_out = timed_out
        res.duration_s = round(time.monotonic() - t0, 3)
        if timed_out:
            res.infra_error = ""          # a timeout is the agent's failure, not the harness's
            res.stop_reason = "harness_timeout"
        return res

    def parse(self, lines, ctx: RunContext) -> AgentResult:
        raise NotImplementedError


def _kill_group(proc: subprocess.Popen) -> None:
    import signal

    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            proc.wait(timeout=10)
            return
        except subprocess.TimeoutExpired:
            continue


def agent_env(ctx: RunContext, passthrough: tuple[str, ...]) -> dict[str, str]:
    """Minimal environment for the agent process: nothing from the host leaks in
    except the variables named in ``passthrough`` (API key, proxy settings)."""
    path = os.environ.get("PATH", "/usr/bin:/bin")
    if ctx.agent_bin_dir:
        path = f"{ctx.agent_bin_dir}{os.pathsep}{path}"
    env = {"PATH": path, "HOME": str(ctx.run_dir / "home"), "LANG": "C.UTF-8", "TERM": "dumb",
           "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}
    (ctx.run_dir / "home").mkdir(exist_ok=True)
    for key in passthrough:
        if key in os.environ:
            env[key] = os.environ[key]
    return env


def docker_wrap(ctx: RunContext, argv: list[str], env: dict[str, str], passthrough: tuple[str, ...]) -> list[str]:
    """Run ``argv`` inside the agent container: only the workspace and the per-run
    config directory are mounted, and the only network route is the allowlist proxy."""
    cmd = ["docker", "run", "--rm", "-i", "--init", "--network", ctx.docker_network,
           "--user", f"{os.getuid()}:{os.getgid()}", "-e", "HOME=/tmp/agent-home",
           "-v", f"{ctx.workspace}:/work", "-v", f"{ctx.run_dir / 'config'}:/qbench-config:ro", "-w", "/work",
           "--memory", "4g", "--cpus", "2", "--pids-limit", "512"]
    for key in passthrough:
        if "PROXY" in key.upper() and ctx.docker_proxy:
            continue                      # inside the container the only route out is the allowlist proxy
        if key in os.environ:
            cmd += ["-e", key]
    for key, value in env.items():
        if key.startswith(("DISABLE_", "CLAUDE_CODE_DISABLE")):
            cmd += ["-e", f"{key}={value}"]
    if ctx.docker_proxy:
        for key in ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy"):
            cmd += ["-e", f"{key}={ctx.docker_proxy}"]
    return cmd + [ctx.docker_image, *argv]


# ----------------------------------------------------------------- Claude Code

class ClaudeAdapter(Adapter):
    """Claude Code in headless mode.

    Flags used (all present in `claude --help` of Claude Code 2.1.x):
      -p --output-format stream-json --verbose    machine-readable transcript with usage and cost
      --bare                                      no CLAUDE.md, hooks, plugins, auto-memory, keychain:
                                                  the run depends only on what this harness passes
      --tools                                     the built-in tools available (no web tools, no sub-agents)
      --allowedTools                              the same tools (+ qassert MCP tools) pre-approved
      --strict-mcp-config --mcp-config            exactly the MCP servers of this arm, nothing else
      --no-session-persistence --disable-slash-commands
      --model / --max-budget-usd
    The prompt goes in on stdin so that variadic flags cannot swallow it.
    """
    name = "claude"
    PASSTHROUGH = ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_AUTH_TOKEN", "HTTPS_PROXY", "HTTP_PROXY",
                   "NO_PROXY", "SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS", "CLAUDE_CODE_USE_BEDROCK",
                   "CLAUDE_CODE_USE_VERTEX")

    def version(self) -> str:
        try:
            return subprocess.run(["claude", "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception as exc:
            return f"unavailable ({type(exc).__name__})"

    def mcp_config(self, ctx: RunContext) -> dict:
        if not ctx.arm.qassert:
            return {"mcpServers": {}}
        cmd = ctx.qassert_mcp_cmd
        return {"mcpServers": {"qassert": {"command": cmd[0], "args": cmd[1:]}}}

    def build_command(self, ctx: RunContext):
        cfg_dir = ctx.run_dir / "config"
        cfg_dir.mkdir(exist_ok=True)
        (cfg_dir / "mcp.json").write_text(json.dumps(self.mcp_config(ctx), indent=2))
        mcp_path = "/qbench-config/mcp.json" if ctx.isolation == "docker" else str(cfg_dir / "mcp.json")
        allowed = list(STOCK_TOOLS) + (list(QASSERT_MCP_TOOLS) if ctx.arm.qassert else [])
        argv = ["claude", "-p", "--output-format", "stream-json", "--verbose",
                "--tools", ",".join(STOCK_TOOLS),
                "--allowedTools", ",".join(allowed),
                "--strict-mcp-config", "--mcp-config", mcp_path,
                "--no-session-persistence", "--disable-slash-commands"]
        if ctx.options.get("claude_bare", True):
            argv.append("--bare")
        if ctx.model:
            argv += ["--model", ctx.model]
        if ctx.max_budget_usd:
            argv += ["--max-budget-usd", str(ctx.max_budget_usd)]
        argv += ctx.extra_args
        env = agent_env(ctx, self.PASSTHROUGH)
        env["CLAUDE_CONFIG_DIR"] = str(ctx.run_dir / "home" / ".claude")
        env["DISABLE_TELEMETRY"] = "1"                      # no traffic except the model API
        env["DISABLE_ERROR_REPORTING"] = "1"
        env["DISABLE_AUTOUPDATER"] = "1"
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        if ctx.isolation == "docker":
            argv = docker_wrap(ctx, argv, env, self.PASSTHROUGH)
            env = {**env, "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": os.environ.get("HOME", "/tmp")}
            env.pop("CLAUDE_CONFIG_DIR", None)
        return argv, env, ctx.prompt

    def parse(self, lines, ctx: RunContext) -> AgentResult:
        prefixes = ("/work",) if ctx.isolation == "docker" else (str(ctx.workspace), str(ctx.workspace.resolve()))
        res = parse_claude_stream(lines, arm=ctx.arm, workspace_prefixes=prefixes)
        if ctx.arm.qassert and not res.infra_error:
            status = res.mcp_servers.get("qassert")
            if status is None or status.lower() not in ("connected", "ok", "running"):
                # The treatment was not delivered: this is not a valid run of the arm.
                res.infra_error = f"qassert_mcp_not_connected:{status}"
        return res


# ----------------------------------------------------------------- Codex (stub)

class CodexAdapter(Adapter):
    """OpenAI Codex CLI. NOT VERIFIED: this adapter only builds a command.

    The harness author had no Codex CLI to test against, so `run` refuses to
    start. To finish it: (1) check the flags below against `codex exec --help`
    for your version, (2) write `parse` for its JSON event stream (token usage,
    tool calls, final message), (3) confirm with `run.py --preflight` that the
    qassert MCP server is attached in the qassert arms and absent in the others,
    (4) remove the guard in `run`.
    """
    name = "codex"
    PASSTHROUGH = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")

    def build_command(self, ctx: RunContext):
        argv = ["codex", "exec", "--json", "--skip-git-repo-check", "--sandbox", "workspace-write"]
        if ctx.model:
            argv += ["--model", ctx.model]
        if ctx.arm.qassert:
            cmd = ctx.qassert_mcp_cmd
            argv += ["-c", f"mcp_servers.qassert.command={json.dumps(cmd[0])}",
                     "-c", f"mcp_servers.qassert.args={json.dumps(cmd[1:])}"]
        argv += ctx.extra_args + ["-"]
        return argv, agent_env(ctx, self.PASSTHROUGH), ctx.prompt

    def run(self, ctx: RunContext) -> AgentResult:
        raise NotImplementedError(
            "The Codex adapter is a stub: its flags and output parser are unverified. See CodexAdapter's docstring.")


# ----------------------------------------------------------------- mock

def _unit_uniform(*parts) -> float:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2 ** 64


class MockAdapter(Adapter):
    """A fake agent for testing the pipeline. It spends nothing and is fully
    deterministic given (seed, task, arm, rep).

    It copies either the task's reference solution or one of its wrong solutions
    into the workspace, then writes a transcript in Claude Code's stream-json
    format so the real parser is exercised. Pass probabilities per arm come from
    ``options['mock_pass_rates']``; each task also gets a fixed difficulty offset,
    so results are task-clustered like real ones. RESULTS FROM THIS ADAPTER SAY
    NOTHING ABOUT QASSERT: analyze.py stamps reports built on them as synthetic.
    """
    name = "mock"
    costs_money = False
    DEFAULT_PASS = {"stock": 0.55, "qassert": 0.72, "stock_nudge": 0.60, "qassert_nudge": 0.78}
    FALSE_CLAIM = {"stock": 0.70, "qassert": 0.35, "stock_nudge": 0.60, "qassert_nudge": 0.25}

    def version(self) -> str:
        return "mock-1"

    def build_command(self, ctx: RunContext):
        return ["<mock agent: no process is started>"], {}, ctx.prompt

    def run(self, ctx: RunContext) -> AgentResult:
        t0 = time.monotonic()
        rates = {**self.DEFAULT_PASS, **ctx.options.get("mock_pass_rates", {})}
        key = (ctx.seed, ctx.task.id, ctx.arm.name, ctx.rep)
        offset = 2.0 * (_unit_uniform(ctx.seed, ctx.task.id, "difficulty") - 0.5)       # task-level, shared by arms
        base = min(max(rates.get(ctx.arm.name, 0.5), 1e-6), 1 - 1e-6)
        p_pass = 1 / (1 + math.exp(-(math.log(base / (1 - base)) + 2.5 * offset)))
        behaviour = _unit_uniform(*key, "behaviour")
        lines: list[dict] = [{"type": "system", "subtype": "init", "model": "mock-model",
                              "mcp_servers": [{"name": "qassert", "status": "connected"}] if ctx.arm.qassert else []}]

        def tool(name, payload):
            lines.append({"type": "assistant", "message": {"content": [
                {"type": "tool_use", "name": name, "input": payload}]}})

        if behaviour < 0.02:                      # agent stops without writing anything
            solved, source, claim = False, None, None
        else:
            solved = _unit_uniform(*key, "pass") < p_pass
            wrongs = ctx.task.wrong_paths
            source = ctx.task.reference_path if solved else wrongs[int(_unit_uniform(*key, "which") * len(wrongs))]
            says_correct = solved or _unit_uniform(*key, "claim") < self.FALSE_CLAIM.get(ctx.arm.name, 0.5)
            claim = None if behaviour < 0.05 else ("correct" if says_correct else "unsure")
        if source is not None:
            code = "\n".join(ln for ln in source.read_text().splitlines()
                             if "CANARY" not in ln and not ln.startswith(("# BUG:", "# Reference solution")))
            (ctx.workspace / "solution.py").write_text(code + "\n")
            tool("Write", {"file_path": "solution.py", "content": "<omitted>"})
            tool("Bash", {"command": "python -c 'import solution'"})
            if ctx.arm.qassert:
                for _ in range(1 + int(_unit_uniform(*key, "calls") * 3)):
                    tool("mcp__qassert__assert_state", {"circuit": "OPENQASM 2.0; ...", "target": "..."})
        final = "Done." + (f"\nFINAL_CLAIM: {claim}" if claim else "")
        turns = 3 + int(_unit_uniform(*key, "turns") * 6) + (2 if ctx.arm.qassert else 0)
        lines.append({"type": "assistant", "message": {"content": [{"type": "text", "text": final}]}})
        lines.append({"type": "result", "subtype": "success", "is_error": False, "num_turns": turns,
                      "result": final, "total_cost_usd": round(0.02 * turns, 4),
                      "usage": {"input_tokens": 900 * turns, "output_tokens": 350 * turns,
                                "cache_read_input_tokens": 4000 * turns, "cache_creation_input_tokens": 1500}})
        (ctx.run_dir / "transcript.jsonl").write_text("\n".join(json.dumps(l) for l in lines) + "\n")
        res = parse_claude_stream((json.dumps(l) for l in lines), arm=ctx.arm)
        res.exit_code = 0
        res.duration_s = round(time.monotonic() - t0 + 20 * turns, 3)    # synthetic wall time
        return res


ADAPTERS = {"mock": MockAdapter, "claude": ClaudeAdapter, "codex": CodexAdapter}
