#!/usr/bin/env bash
# Build the two Python environments the experiment needs (host mode, --isolation none):
#   benchmarks/.envs/agent    qiskit + numpy + pytest, NO qassert   -> --agent-python
#   benchmarks/.envs/qassert  qassert[mcp] built from this checkout -> --qassert-mcp-cmd
# Usage: benchmarks/setup_envs.sh [qiskit-version]     e.g. benchmarks/setup_envs.sh 2.6.3
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(dirname "$here")"
py="${PYTHON:-python3}"
qiskit_pin="${1:-}"

"$py" -m venv "$here/.envs/agent"
if [ -n "$qiskit_pin" ]; then
  "$here/.envs/agent/bin/pip" install -q "qiskit==$qiskit_pin" "numpy>=1.26" "pytest>=8"
else
  "$here/.envs/agent/bin/pip" install -q -r "$here/requirements-agent.txt"
fi

"$py" -m venv "$here/.envs/qassert"
# A normal (non-editable) install: the tool under test is frozen for the whole experiment.
"$here/.envs/qassert/bin/pip" install -q "$repo[mcp]"

echo "agent env:   $("$here/.envs/agent/bin/python" -c 'import qiskit, numpy; print("qiskit", qiskit.__version__, "numpy", numpy.__version__)')"
echo "qassert env: $("$here/.envs/qassert/bin/python" -c 'import qassert; print("qassert", qassert.__version__)')"
if "$here/.envs/agent/bin/python" -c 'import qassert' 2>/dev/null; then
  echo "ERROR: qassert is importable in the agent env" >&2; exit 1
fi
echo "ok. Use: --agent-python $here/.envs/agent/bin/python --qassert-mcp-cmd $here/.envs/qassert/bin/qassert-mcp"
