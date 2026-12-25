"""Run a hidden grader against one solution file, outside any agent sandbox.

The grader runs in a new process, in a new temporary directory, with a scrubbed
environment (no API keys), pytest plugin autoloading off, qassert imports
blocked, and (on Linux, when permitted) no network. The agent's workspace is
never used as the working directory: only ``solution.py`` is copied out of it.
"""
from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from .tasks import GRADERLIB_DIR, Task

DEFAULT_TIMEOUT = 180


@functools.lru_cache(maxsize=None)
def network_wrapper() -> tuple[str, ...]:
    """``unshare -n`` if this host lets us drop the network for a child process."""
    exe = shutil.which("unshare")
    if exe and sys.platform.startswith("linux"):
        try:
            if subprocess.run([exe, "-n", "true"], capture_output=True, timeout=10).returncode == 0:
                return (exe, "-n")
        except Exception:
            pass
    return ()


def grade(task: Task, solution: Path | None, *, python: str = sys.executable,
          timeout: int = DEFAULT_TIMEOUT, keep_dir: Path | None = None) -> dict:
    """Grade ``solution`` (a file path, or None when the agent produced nothing).

    Returns a dict with ``passed`` (bool), ``status`` (passed | failed |
    no_solution | timeout | grader_error), per-test outcomes and timing.
    ``grader_error`` means the harness itself broke (no test report); such rows
    are infrastructure failures, never counted as an agent pass.
    """
    base = {"passed": False, "tests": [], "n_tests": 0, "n_failed": 0, "duration_s": 0.0,
            "network_isolated": bool(network_wrapper()), "detail": ""}
    if solution is None or not Path(solution).is_file():
        return {**base, "status": "no_solution", "detail": "no solution.py was produced"}

    tmp = Path(tempfile.mkdtemp(prefix="qbench-grade-"))
    try:
        (tmp / "grader").mkdir()
        (tmp / "candidate").mkdir()
        (tmp / "cwd").mkdir()
        shutil.copy(task.grader_path, tmp / "grader" / "test_hidden.py")
        for lib in GRADERLIB_DIR.glob("*.py"):
            shutil.copy(lib, tmp / "grader" / lib.name)
        cand = tmp / "candidate" / "solution.py"
        shutil.copy(solution, cand)
        report = tmp / "report.xml"
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp / "cwd"),
            "TMPDIR": str(tmp / "cwd"),
            "LANG": "C.UTF-8",
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "QBENCH_SOLUTION": str(cand),
            "OMP_NUM_THREADS": "1",
            "RAYON_NUM_THREADS": "1",
        }
        cmd = [*network_wrapper(), python, "-I", "-m", "pytest", str(tmp / "grader" / "test_hidden.py"),
               "-q", "--tb=short", "-p", "no:cacheprovider", f"--junitxml={report}",
               f"--rootdir={tmp / 'grader'}"]
        t0 = time.monotonic()
        try:
            proc = subprocess.run(cmd, cwd=tmp / "cwd", env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return {**base, "status": "timeout", "duration_s": round(time.monotonic() - t0, 3),
                    "detail": f"grader exceeded {timeout}s"}
        dur = round(time.monotonic() - t0, 3)
        tail = (proc.stdout + "\n" + proc.stderr)[-4000:]
        if not report.is_file():
            return {**base, "status": "grader_error", "duration_s": dur, "detail": tail}
        tests = []
        for case in ET.parse(report).getroot().iter("testcase"):
            outcome, msg = "passed", ""
            for child in case:
                if child.tag in ("failure", "error", "skipped"):
                    outcome = {"failure": "failed", "error": "error", "skipped": "skipped"}[child.tag]
                    msg = (child.get("message") or "")[:500]
                    break
            tests.append({"name": case.get("name"), "outcome": outcome, "message": msg})
        n_bad = sum(t["outcome"] != "passed" for t in tests)
        if not tests:
            # collection failed, or the candidate crashed the interpreter
            status, passed = ("failed" if proc.returncode in (1, 2) else "grader_error"), False
        else:
            passed = proc.returncode == 0 and n_bad == 0
            status = "passed" if passed else "failed"
        return {**base, "passed": passed, "status": status, "tests": tests, "n_tests": len(tests),
                "n_failed": n_bad, "duration_s": dur, "detail": "" if passed else tail}
    finally:
        if keep_dir is not None:
            shutil.copytree(tmp, keep_dir, dirs_exist_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)
