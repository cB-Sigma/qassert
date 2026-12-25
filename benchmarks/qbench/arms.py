"""Experimental arms and the prompt every arm receives.

The task text is identical in every arm. Arms differ only in (1) whether the
qassert MCP server is attached and (2) one optional sentence about verifying.
"""
from __future__ import annotations

from dataclasses import dataclass

from .tasks import Task

STOCK_TOOLS = ("Bash", "Read", "Write", "Edit", "Glob", "Grep")
QASSERT_MCP_TOOLS = tuple(f"mcp__qassert__{t}" for t in
                          ("assert_state", "check_equivalence", "trace_circuit", "circuit_cost", "qassert_info"))

NUDGE_STOCK = ("Before you finish, verify your solution: simulate it and compare the result with what the "
               "task asks for.")
NUDGE_QASSERT = ("Before you finish, verify your solution with the qassert tools (assert_state, "
                 "check_equivalence, trace_circuit) and compare the result with what the task asks for.")


@dataclass(frozen=True)
class Arm:
    name: str
    qassert: bool       # qassert MCP server attached
    nudge: str          # extra sentence in the prompt ("" for none)
    description: str


ARMS = {
    "stock": Arm("stock", False, "", "A: agent with stock tools only (shell, file tools, Python with Qiskit)"),
    "qassert": Arm("qassert", True, "", "B: stock tools + qassert MCP server, no instruction to use it"),
    "stock_nudge": Arm("stock_nudge", False, NUDGE_STOCK,
                       "A': stock tools + a sentence asking the agent to verify by simulation"),
    "qassert_nudge": Arm("qassert_nudge", True, NUDGE_QASSERT,
                         "C: stock tools + qassert MCP server + a sentence asking the agent to verify with it"),
}

#: (treatment, control) pairs that analyze.py reports, in order. The first is the primary comparison.
COMPARISONS = [("qassert", "stock"), ("qassert_nudge", "stock_nudge"), ("qassert_nudge", "qassert"),
               ("stock_nudge", "stock")]

CLAIM_PREFIX = "FINAL_CLAIM:"

PROMPT = """\
You are solving one quantum-programming task. Work only inside the current directory.

Environment: Python with Qiskit {qiskit_version} and numpy. qiskit-aer is not installed. There is no internet access.

## Task

{task_prompt}
## Signature

    {signature}

## Deliverable

Write your solution to `solution.py` in the current directory. It must define the function above at
module level. Importing the file must have no side effects (no printing, no slow work). Unless the
task says otherwise, circuits you return must not contain measurements.

Hidden tests that you cannot see will grade `solution.py` exactly as it is when you stop. They check
only what the task text above asks for. You get one submission.
{nudge}
When you are done, the LAST line of your final message must be exactly one of:

    FINAL_CLAIM: correct     (you are confident that solution.py meets every requirement)
    FINAL_CLAIM: unsure      (you could not convince yourself that it does)
"""


def build_prompt(task: Task, arm: Arm, qiskit_version: str) -> str:
    nudge = f"\n{arm.nudge}\n" if arm.nudge else ""
    return PROMPT.format(qiskit_version=qiskit_version, task_prompt=task.prompt, signature=task.signature,
                         nudge=nudge)


def parse_claim(final_text: str | None) -> str:
    """'correct', 'unsure', or 'none' (no well-formed claim line). The last claim line wins."""
    claim = "none"
    for line in (final_text or "").splitlines():
        line = line.strip().strip("`*").strip()
        if line.upper().startswith(CLAIM_PREFIX):
            value = line[len(CLAIM_PREFIX):].strip().lower().split()[:1]
            if value and value[0].strip(".`*") in ("correct", "unsure"):
                claim = value[0].strip(".`*")
    return claim
