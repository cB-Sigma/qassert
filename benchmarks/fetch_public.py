#!/usr/bin/env python3
"""Fetch public quantum-code benchmarks into benchmarks/external/ (git-ignored).

Nothing from these sets is vendored in this repository. Licence status as checked
on 2026-12-25 (re-check before use; the script prints each LICENSE file it finds):

  qiskit-humaneval     Apache-2.0 (repository sidebar and README). 151 tasks.
                       Could legally be vendored, but is not: it has been public since
                       2024 (contamination), its standard variant is saturated (98.7%
                       pass@1 in arXiv 2610.28678), and its evaluator is not validated here.
  qiskit-quantumkatas  CC-BY-NC-SA-4.0 (Data Availability statement of arXiv 2605.27210).
                       Non-commercial and share-alike: must NOT be copied into this
                       Apache-2.0 repository. 350 tasks. The Microsoft QuantumKatas it
                       adapts are MIT (repository archived 2024-08-21).
  quanbench-plus       MIT: the Hugging Face dataset repository ships an MIT LICENSE file
                       (checked by fetching it). The licence of the authors' separate GitHub
                       code repository was not checked. 42 tasks x 3 frameworks.
                       arXiv 2610.28678 reports evaluator defects in the QuanBench family.

These sets are for a SECONDARY, clearly labelled analysis only. Before any of them is
used with run.py, each task needs what validate_tasks.py enforces for the original
set: a grader that is independent of qassert, a reference that passes, and wrong
solutions that fail. This script only downloads and records provenance.

    python benchmarks/fetch_public.py --list
    python benchmarks/fetch_public.py qiskit-humaneval quanbench-plus
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import sys
from pathlib import Path

EXTERNAL = Path(__file__).resolve().parent / "external"

SOURCES = {
    "qiskit-humaneval": {
        "url": "https://github.com/qiskit-community/qiskit-human-eval",
        "licence": "Apache-2.0", "licence_verified": "repository page, 2026-12-25", "may_vendor": True,
    },
    "qiskit-quantumkatas": {
        "url": "https://huggingface.co/datasets/Qiskit/Qiskit-QuantumKatas",
        "licence": "CC-BY-NC-SA-4.0", "licence_verified": "arXiv 2605.27210 Data Availability, 2026-12-25",
        "may_vendor": False,
    },
    "quanbench-plus": {
        "url": "https://huggingface.co/datasets/Jawadkotaich/quanbench-plus",
        "licence": "MIT (dataset); authors' code repository not checked",
        "licence_verified": "LICENSE file in the dataset repository, 2026-12-25", "may_vendor": False,
    },
}


def fetch(name: str) -> int:
    src = SOURCES[name]
    dest = EXTERNAL / name
    if dest.exists():
        print(f"{name}: already at {dest} (delete it to re-fetch)")
        return 0
    EXTERNAL.mkdir(exist_ok=True)
    r = subprocess.run(["git", "clone", "--depth", "1", src["url"], str(dest)])
    if r.returncode != 0:
        print(f"{name}: clone failed", file=sys.stderr)
        return 1
    commit = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    licences = [p for p in dest.iterdir() if p.name.upper().startswith(("LICENSE", "LICENCE", "COPYING"))]
    (dest / "QBENCH_SOURCE.json").write_text(json.dumps(
        {**src, "commit": commit, "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
         "licence_files": [p.name for p in licences]}, indent=2) + "\n")
    print(f"{name}: {src['url']} @ {commit[:12]}\n  expected licence: {src['licence']}")
    for p in licences:
        print(f"  {p.name}: {' '.join(p.read_text(errors='replace').split()[:14])} ...")
    if not licences:
        print("  no LICENSE file in the checkout: read the dataset card / README before using this set")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", choices=[*SOURCES, []], help="sets to fetch")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list or not args.names:
        for name, src in SOURCES.items():
            print(f"{name:22s} {src['licence']:55s} {src['url']}")
        return 0
    return max(fetch(n) for n in args.names)


if __name__ == "__main__":
    raise SystemExit(main())
