#!/usr/bin/env bash
# Build the agent images and start the egress proxy. Run from anywhere.
#   benchmarks/docker/setup.sh [qiskit-version] [claude-code-version]
# Afterwards:
#   python benchmarks/run.py --adapter claude --isolation docker --preflight
#
# Layout: agent containers join the INTERNAL network qbench-int (no route to the
# internet). The only other member is qbench-proxy (squid), which is also on the
# default bridge and forwards requests to the hosts allowed in squid.conf.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
qiskit="${1:-2.6.3}"
claude="${2:-latest}"

docker build -f "$here/Dockerfile" --target stock \
  --build-arg "QISKIT_VERSION=$qiskit" --build-arg "CLAUDE_CODE_VERSION=$claude" -t qbench-agent:stock "$repo"
docker build -f "$here/Dockerfile" --target qassert \
  --build-arg "QISKIT_VERSION=$qiskit" --build-arg "CLAUDE_CODE_VERSION=$claude" -t qbench-agent:qassert "$repo"

docker network inspect qbench-int >/dev/null 2>&1 || docker network create --internal qbench-int
docker rm -f qbench-proxy >/dev/null 2>&1 || true
docker run -d --name qbench-proxy --network qbench-int \
  -v "$here/squid.conf:/etc/squid/squid.conf:ro" ubuntu/squid:latest
docker network connect bridge qbench-proxy

echo "images: qbench-agent:stock, qbench-agent:qassert; network: qbench-int; proxy: http://qbench-proxy:3128"
echo "record these in your report:"
docker run --rm qbench-agent:stock sh -c 'claude --version; python -c "import qiskit; print(\"qiskit\", qiskit.__version__)"'
