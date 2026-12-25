# Agent sandbox images for the qassert evaluation. Build context = repository root.
#
#   docker build -f benchmarks/docker/Dockerfile --target stock   -t qbench-agent:stock .
#   docker build -f benchmarks/docker/Dockerfile --target qassert -t qbench-agent:qassert .
#
# `stock` has the agent CLI and a Python env with Qiskit. It contains no qassert at all.
# `qassert` is `stock` plus a SEPARATE Python env that holds qassert and its MCP server.
# The agent's own Python (/opt/agent) can import qassert in neither image.
# Neither image contains the benchmark tasks, graders or reference solutions.
#
# NOTE: these files were written but not built in the authoring environment (no Docker
# daemon there). `run.py --preflight --isolation docker` is the acceptance test.
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim AS stock
ARG QISKIT_VERSION=2.6.3
ARG CLAUDE_CODE_VERSION=latest
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl git nodejs npm \
 && rm -rf /var/lib/apt/lists/*
RUN npm install -g "@anthropic-ai/claude-code@${CLAUDE_CODE_VERSION}"
RUN python -m venv /opt/agent \
 && /opt/agent/bin/pip install --no-cache-dir "qiskit==${QISKIT_VERSION}" "numpy>=1.26" "pytest>=8"
ENV PATH=/opt/agent/bin:$PATH \
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN mkdir -p /work /tmp/agent-home && chmod 1777 /work /tmp/agent-home
WORKDIR /work

FROM stock AS qassert
COPY pyproject.toml README.md LICENSE /src/qassert/
COPY src /src/qassert/src
RUN python -m venv /opt/qassert \
 && /opt/qassert/bin/pip install --no-cache-dir "/src/qassert[mcp]" \
 && rm -rf /src/qassert
# /opt/qassert/bin is deliberately NOT on PATH: the agent reaches qassert through MCP only.
