"""Task loading. A task is three things kept apart on disk:

    tasks/<id>.yaml                  what the agent sees (prompt, signature) + metadata
    tasks/graders/test_<id>.py       hidden pytest grader (never copied to a workspace)
    tasks/_validation/<id>/*.py      reference.py, alt_*.py (other correct solutions), wrong_*.py
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import yaml

BENCH_DIR = Path(__file__).resolve().parent.parent
TASKS_DIR = BENCH_DIR / "tasks"
GRADERLIB_DIR = BENCH_DIR / "graderlib"

CATEGORIES = {
    "state_preparation", "oracles_grover", "qft_qpe", "arithmetic", "rewriting",
    "transpilation", "conventions", "api_migration",
}
DIFFICULTIES = {"easy", "medium", "hard"}
TRAPS = {
    "none", "endianness", "phase", "control_direction", "api_2x", "angle_convention",
    "operator_order", "ancilla_cleanup", "layout",
}
REQUIRED = ("id", "title", "category", "difficulty", "traps", "qassert_relevant",
            "entry_point", "signature", "prompt")


@dataclass(frozen=True)
class Task:
    id: str
    title: str
    category: str
    difficulty: str
    traps: tuple[str, ...]
    qassert_relevant: bool
    entry_point: str
    signature: str
    prompt: str
    yaml_path: Path
    grader_path: Path
    validation_dir: Path
    extra: dict = field(default_factory=dict)

    @property
    def reference_path(self) -> Path:
        return self.validation_dir / "reference.py"

    @property
    def wrong_paths(self) -> list[Path]:
        return sorted(self.validation_dir.glob("wrong_*.py"))

    @property
    def alt_paths(self) -> list[Path]:
        """Alternative correct solutions (a different approach from the reference)."""
        return sorted(self.validation_dir.glob("alt_*.py"))


def load_task(yaml_path: Path) -> Task:
    data = yaml.safe_load(yaml_path.read_text())
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        raise ValueError(f"{yaml_path.name}: missing fields {missing}")
    tid = data["id"]
    if tid != yaml_path.stem:
        raise ValueError(f"{yaml_path.name}: id {tid!r} does not match the file name")
    return Task(
        id=tid, title=data["title"], category=data["category"], difficulty=data["difficulty"],
        traps=tuple(data["traps"]), qassert_relevant=bool(data["qassert_relevant"]),
        entry_point=data["entry_point"], signature=data["signature"], prompt=data["prompt"],
        yaml_path=yaml_path, grader_path=yaml_path.parent / "graders" / f"test_{tid}.py",
        validation_dir=yaml_path.parent / "_validation" / tid,
        extra={k: v for k, v in data.items() if k not in REQUIRED},
    )


def load_tasks(tasks_dir: Path = TASKS_DIR, select: list[str] | None = None) -> list[Task]:
    """All tasks sorted by id. ``select`` holds ids or fnmatch patterns."""
    import fnmatch

    tasks = [load_task(p) for p in sorted(tasks_dir.glob("*.yaml"))]
    if select:
        chosen = [t for t in tasks if any(fnmatch.fnmatch(t.id, pat) for pat in select)]
        unknown = [pat for pat in select if not any(fnmatch.fnmatch(t.id, pat) for t in tasks)]
        if unknown:
            raise ValueError(f"no task matches {unknown}")
        return chosen
    return tasks


def taskset_hash(tasks: list[Task]) -> str:
    """SHA-256 over prompts, graders and the grader library: pins what was run."""
    h = hashlib.sha256()
    files = [p for t in tasks for p in (t.yaml_path, t.grader_path)]
    files += sorted(GRADERLIB_DIR.glob("*.py"))
    for p in files:
        h.update(p.name.encode())
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()
