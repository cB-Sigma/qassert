"""Before/after benchmark of the engine ``zx`` (rewrite proofs, qucert 1.2).

Runs the same seeded pairs of circuits with whatever qassert is importable and writes one JSON line per
case and mode, so the script can be run once with qassert 0.4.0 ("before": no engine ``zx``) and once with a
version that has it:

    python scripts/bench_zx.py --out before.jsonl                 # in an environment with 0.4.0
    python scripts/bench_zx.py --out after.jsonl                  # auto, then engine="zx" with a certificate
    python scripts/bench_zx.py --compare before.jsonl after.jsonl

(With ``QASSERT_DISABLE_ENGINES=zx`` a version that has the engine behaves as 0.4.0 does; that is how the
"before" of the family ``pyzx`` was measured, in the environment that has PyZX.)

Every pair is equal up to a global phase, exactly and by construction, except the family ``qiskit`` (the
output of an optimiser, which is what one wants checked, and which is not always exactly equal: Qiskit
re-synthesises some single-qubit runs approximately):

* rearranged   a random Clifford+T circuit against itself rewritten by exact identities (inverse pairs
               inserted, cz = h cx h, cx turned around with four h, s = t t, gates on other qubits moved);
* qiskit       against ``transpile(..., optimization_level=3)`` to h s sdg t tdg cx x z;
* pyzx         against PyZX ``full_reduce`` + ``extract_circuit`` (when pyzx is installed);
* toffoli      circuits with ccx, cswap, ch, crz, cp against their decomposition (``decompose()``);
* rotations    layers of rzz and rx with angles that are not multiples of pi, against the same with
               rzz = cx rz cx and rx = h rz h, the commuting rzz in another order.

None of them is a Clifford circuit or a CNOT+phase circuit: ``tableau`` and ``phasepoly`` decline all.

Modes: ``auto``; ``zx``: ``equiv(engine="zx", certificate=True)``, the certificate then checked by the
reference checker; ``prove``: the engine's ``prove_equivalence`` alone (up to 24 qubits ``equiv`` also
simulates probe inputs next to a proof, which takes longer than the proof).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time


def clifford_t(rng, n, gates, t=0.2):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n)
    for _ in range(gates):
        r = rng.random()
        q = rng.randrange(n)
        if r < t:
            (qc.t if rng.random() < 0.5 else qc.tdg)(q)
        elif r < t + 0.2:
            qc.h(q)
        elif r < t + 0.3:
            qc.s(q)
        else:
            p = rng.randrange(n - 1)
            p += p >= q
            (qc.cx if rng.random() < 0.7 else qc.cz)(q, p)
    return qc


def rearranged(rng, qc, rounds):
    from qiskit import QuantumCircuit

    n = qc.num_qubits
    ops = [(inst.operation.name, [qc.find_bit(q).index for q in inst.qubits]) for inst in qc.data]
    for _ in range(rounds):
        i = rng.randrange(len(ops) + 1)
        kind = rng.randrange(6)
        if kind == 0:
            q = [rng.randrange(n)]
            first, second = rng.choice([("h", "h"), ("s", "sdg"), ("t", "tdg"), ("x", "x"), ("tdg", "t")])
            ops[i:i] = [(first, q), (second, q)]
        elif kind == 1:
            q = rng.sample(range(n), 2)
            name = rng.choice(["cx", "cz"])
            ops[i:i] = [(name, q), (name, q)]
        elif i < len(ops):
            name, q = ops[i]
            if kind == 2 and name == "cz":
                ops[i:i + 1] = [("h", [q[1]]), ("cx", q), ("h", [q[1]])]
            elif kind == 2 and name == "cx":
                ops[i:i + 1] = [("h", [q[0]]), ("h", [q[1]]), ("cx", [q[1], q[0]]), ("h", [q[0]]), ("h", [q[1]])]
            elif kind == 3 and name in ("s", "z", "t"):
                ops[i:i + 1] = {"s": [("t", q), ("t", q)], "z": [("s", q), ("s", q)],
                                "t": [("s", q), ("tdg", q)]}[name]
            elif i + 1 < len(ops) and not set(q) & set(ops[i + 1][1]):
                ops[i], ops[i + 1] = ops[i + 1], ops[i]
    out = QuantumCircuit(n)
    for name, q in ops:
        getattr(out, name)(*q)
    return out


def toffoli_circuit(rng, n, gates):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n)
    for _ in range(gates):
        q = rng.sample(range(n), 3)
        kind = rng.randrange(7)
        if kind == 0:
            qc.ccx(*q)
        elif kind == 1:
            qc.cswap(*q)
        elif kind == 2:
            qc.ch(q[0], q[1])
        elif kind == 3:
            qc.crz(rng.choice([0.3, -1.1, 2.5]), q[0], q[1])
        elif kind == 4:
            qc.cp(rng.choice([0.3, -1.1, 2.5]), q[0], q[1])
        elif kind == 5:
            qc.h(q[0])
        else:
            qc.t(q[1])
    return qc


def rotation_layers(rng, n, layers):
    from qiskit import QuantumCircuit

    a, b = QuantumCircuit(n), QuantumCircuit(n)
    for _ in range(layers):
        angles = [rng.uniform(-3, 3) for _ in range(2 * n)]
        for q in range(n):
            a.rzz(angles[q], q, (q + 1) % n)
        for q in range(n):
            a.rx(angles[n + q], q)
        for q in reversed(range(n)):
            b.cx(q, (q + 1) % n)
            b.rz(angles[q], (q + 1) % n)
            b.cx(q, (q + 1) % n)
        for q in range(n):
            b.h(q)
            b.rz(angles[n + q], q)
            b.h(q)
    return a, b


BASIS = ["h", "s", "sdg", "t", "tdg", "cx", "x", "z"]


def cases(seed, sizes, per_size):
    from qiskit import qasm2, transpile

    try:
        import pyzx
    except ImportError:
        pyzx = None
    for n in sizes:
        for k in range(per_size):
            rng = random.Random(f"{seed}-{n}-{k}")
            a = clifford_t(rng, n, 10 * n)
            yield f"rearranged-{n}-{k}", "rearranged", n, a, rearranged(rng, a, 20 * n)
            yield f"qiskit-{n}-{k}", "qiskit", n, a, transpile(a, basis_gates=BASIS, optimization_level=3,
                                                               seed_transpiler=k)
            if pyzx is not None and n <= 100:
                random.seed(f"{seed}-{n}-{k}")
                c = pyzx.generate.CNOT_HAD_PHASE_circuit(qubits=n, depth=8 * n, clifford=False)
                g = c.to_graph()
                pyzx.full_reduce(g)
                yield (f"pyzx-{n}-{k}", "pyzx", n, qasm2.loads(c.to_basic_gates().to_qasm()),
                       qasm2.loads(pyzx.extract_circuit(g.copy()).to_basic_gates().to_qasm()))
            t = toffoli_circuit(rng, n, 2 * n)
            yield f"toffoli-{n}-{k}", "toffoli", n, t, t.decompose()
            ra, rb = rotation_layers(rng, n, 2)
            yield f"rotations-{n}-{k}", "rotations", n, ra, rb


def run(args) -> None:
    import qassert
    from qassert.engines import registry

    has_zx = "zx" in registry.names()
    modes = ["auto"] + (["zx", "prove"] if has_zx else [])
    if args.modes:
        modes = [mode for mode in modes if mode in args.modes]
    with open(args.out, "w", encoding="utf-8") as out:
        for name, family, n, a, b in cases(args.seed, args.sizes, args.per_size):
            if args.families and family not in args.families:
                continue
            for mode in modes:
                if mode == "prove":
                    # the engine alone: lowering, search and replay, without the probe simulations that
                    # `equiv` adds up to 24 qubits and without writing the certificate
                    from qassert.engines.base import EquivalenceClaim

                    started = time.perf_counter()
                    outcome = registry.get("zx").prove_equivalence(EquivalenceClaim(a, b), atol=1e-8)
                    seconds = time.perf_counter() - started
                    row = {"case": name, "family": family, "qubits": n, "mode": mode,
                           "verdict": outcome.verdict or "inconclusive", "seconds": round(seconds, 3)}
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(json.dumps(row), file=sys.stderr)
                    continue
                kwargs = {"timeout": args.timeout} if mode == "auto" else {"engine": "zx", "certificate": True}
                started = time.perf_counter()
                result = qassert.equiv(a, b, **kwargs)
                seconds = time.perf_counter() - started
                row = {"case": name, "family": family, "qubits": n, "gates": [len(a.data), len(b.data)],
                       "mode": mode, "qassert": qassert.__version__, "verdict": result.verdict,
                       "confidence": result.confidence, "engine": result.details.get("engine", {}).get("name"),
                       "seconds": round(seconds, 3)}
                if mode == "zx" and result.verdict == "pass":
                    from qassert.core import _zxcheck

                    started = time.perf_counter()
                    checked = _zxcheck.check(result.certificate)
                    row.update(steps=result.details["proof"]["steps"], work=result.details["proof"]["work"],
                               certificate=checked.status, check_seconds=round(time.perf_counter() - started, 3),
                               bytes=len(qassert.certificate.dumps(result.certificate)))
                out.write(json.dumps(row) + "\n")
                out.flush()
                print(json.dumps(row), file=sys.stderr)


def compare(before_path, after_path) -> None:
    def load(path):
        with open(path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    before = {row["case"]: row for row in load(before_path) if row["mode"] == "auto"}
    after = load(after_path)
    auto = {row["case"]: row for row in after if row["mode"] == "auto"}
    forced = {row["case"]: row for row in after if row["mode"] == "zx"}
    alone = {row["case"]: row for row in after if row["mode"] == "prove"}
    families = sorted({row["family"] for row in before.values()})
    print("| family | cases | decided by 0.4.0 | inconclusive in 0.4.0 | of those: proven by auto now | of those: "
          "proven by engine=zx | all cases: proven by engine=zx | time 0.4.0 | time auto now | time engine=zx | "
          "of it: the proof alone |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for family in families + ["all"]:
        names = [c for c, row in before.items() if family in ("all", row["family"])]
        open_cases = [c for c in names if before[c]["verdict"] == "inconclusive"]
        row = [len(names), len(names) - len(open_cases), len(open_cases),
               sum(1 for c in open_cases if auto[c]["verdict"] == "pass" and auto[c]["confidence"] == "proven"),
               sum(1 for c in open_cases if forced[c]["verdict"] == "pass"),
               sum(1 for c in names if forced[c]["verdict"] == "pass"),
               sum(before[c]["seconds"] for c in names), sum(auto[c]["seconds"] for c in names),
               sum(forced[c]["seconds"] for c in names),
               sum(alone[c]["seconds"] for c in names if c in alone)]
        print(f"| {family} | " + " | ".join(str(v) if isinstance(v, int) else f"{v:.1f} s" for v in row) + " |")
    changed = [c for c in before if before[c]["verdict"] != "inconclusive"
               and (auto[c]["verdict"], auto[c]["engine"]) != (before[c]["verdict"], before[c]["engine"])]
    print(f"\ncases that 0.4.0 decided and whose verdict or engine differs now: {changed}")
    wrong = [c for c, row in forced.items() if row["verdict"] == "pass" and row.get("certificate") != "valid"]
    print(f"certificates not valid: {wrong}")
    decided_before = [c for c in before if before[c]["verdict"] != "inconclusive"]
    if decided_before:
        b = sum(before[c]["seconds"] for c in decided_before)
        a = sum(auto[c]["seconds"] for c in decided_before)
        print(f"time of the {len(decided_before)} cases 0.4.0 decided: {b:.1f} s before, {a:.1f} s now")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--sizes", type=int, nargs="+", default=[12, 20, 50, 100, 200, 400])
    parser.add_argument("--per-size", type=int, default=2)
    parser.add_argument("--families", nargs="+", help="only these families (default: all)")
    parser.add_argument("--modes", nargs="+", choices=["auto", "zx", "prove"], help="only these modes")
    parser.add_argument("--timeout", type=float, default=20.0, help="QCEC's time limit in the mode auto")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.out:
        run(args)
    else:
        parser.error("give --out or --compare")


if __name__ == "__main__":
    main()
