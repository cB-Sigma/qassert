"""Before/after benchmark of the proof engines (tableau, phasepoly, interval, symbolic).

Runs the same seeded cases with whatever qassert is importable and writes one JSON line per case, so the
script can be run once with qassert 0.3.0 ("before": no proof engines, `auto` only) and once with a version
that has them:

    python scripts/bench_proof_engines.py --out before.jsonl          # in an environment with 0.3.0
    python scripts/bench_proof_engines.py --out after.jsonl --qucert /path/to/qcert/src
    python scripts/bench_proof_engines.py --compare before.jsonl after.jsonl

Cases (the gaps found when the 1.1 certificates were cross-checked):

* clifford   wide Clifford equivalence, dense random circuits of h s sdg x y z sx cx cz cy swap;
* cnot-rz    wide CNOT + rz/p/cp circuits with arbitrary angles, equivalence up to a global phase;
* marginal   outcome probabilities of many qubits of a wide Clifford circuit;
* interval   16-qubit states and 8-qubit equivalences with arbitrary angles, a certificate asked for
             (with proof engines: `engine="interval"`).

With --qucert every certificate is checked by the independent checker.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time


def clifford(rng, n, gates):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n)
    names = ["h", "s", "sdg", "x", "y", "z", "sx", "cx", "cz", "cy", "swap", "h", "cx"]
    for _ in range(gates):
        a, b = rng.sample(range(n), 2)
        name = rng.choice(names)
        if name in ("cx", "cz", "cy", "swap"):
            getattr(qc, name)(a, b)
        else:
            getattr(qc, name)(a)
    return qc


def cnot_rz(rng, n, gates):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n)
    for _ in range(gates):
        a, b = rng.sample(range(n), 2)
        name = rng.choice(["cx", "cx", "rz", "rz", "x", "swap", "cp", "p"])
        angle = rng.choice([0.3, 1e-3, 1.234567, -0.77, 2.5, math.pi / 3])
        if name in ("cx", "swap"):
            getattr(qc, name)(a, b)
        elif name == "cp":
            qc.cp(angle, a, b)
        elif name == "x":
            qc.x(a)
        else:
            getattr(qc, name)(angle, a)
    return qc


def generic(rng, n, gates):
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n)
    for _ in range(gates):
        a, b = rng.sample(range(n), 2)
        name = rng.choice(["h", "t", "rz", "rx", "ry", "cx", "cp", "sx"])
        if name in ("h", "t", "sx"):
            getattr(qc, name)(a)
        elif name == "cx":
            qc.cx(a, b)
        elif name == "cp":
            qc.cp(rng.uniform(-3, 3), a, b)
        else:
            getattr(qc, name)(rng.uniform(-3, 3), a)
    return qc


def cases(seed, quick):
    """Yield ``(group, label, expected verdict, tool, args, kwargs, proof engine for the forced run)``."""
    rng = random.Random(seed)
    widths = (50, 200) if quick else (50, 100, 200, 500, 1000)
    for n in widths:
        for rep in range(1 if quick else 2):
            a = clifford(rng, n, 3 * n)
            b = a.copy()
            w = rng.randrange(n)
            b.h(w); b.s(w); b.s(w); b.h(w); b.x(w)  # noqa: E702 - an identity
            c = a.copy()
            c.z(rng.randrange(n))
            d = clifford(rng, n, 3 * n)
            yield "clifford", f"N={n} #{rep} identity inserted", "pass", "equiv", (a, b), {}, None
            yield "clifford", f"N={n} #{rep} one z appended", "fail", "equiv", (a, c), {}, None
            yield "clifford", f"N={n} #{rep} another random circuit", "fail", "equiv", (a, d), {}, None
            yield "clifford", f"N={n} #{rep} measured, s appended", "pass", "equiv", (a, _with(a, "s", w)), \
                {"compare": "measured"}, None
    widths = (65, 200) if quick else (65, 100, 200, 300, 1000)
    for n in widths:
        for rep in range(1 if quick else 2):
            a = cnot_rz(rng, n, 3 * n)
            w = rng.randrange(n)
            b = a.copy()
            b.rz(0.3, w); b.rz(-0.3, w)  # noqa: E702
            c = a.copy()
            c.global_phase += 0.7
            d = a.copy()
            d.rz(1e-3, w)
            e = a.copy()
            e.cp(0.25, w, (w + 1) % n)
            yield "cnot-rz", f"N={n} #{rep} rz then its inverse", "pass", "equiv", (a, b), {}, None
            yield "cnot-rz", f"N={n} #{rep} global phase 0.7", "pass", "equiv", (a, c), {}, None
            yield "cnot-rz", f"N={n} #{rep} rz(1e-3) appended", "fail", "equiv", (a, d), {}, None
            yield "cnot-rz", f"N={n} #{rep} cp(0.25) appended", "fail", "equiv", (a, e), {}, None
    for n in ((60,) if quick else (60, 200, 1000)):
        a = clifford(rng, n, 3 * n)
        k = 30
        qubits = rng.sample(range(n), k)
        yield "marginal", f"N={n}, 30 qubits all zero", "fail", "assert_state", (a, {"0" * k: 1.0}), \
            {"qubits": qubits}, None
        z = _zero_on(n, qubits)
        yield "marginal", f"N={n}, 30 untouched qubits", "pass", "assert_state", (z, {"0" * k: 1.0}), \
            {"qubits": qubits}, None
    for rep in range(1 if quick else 3):
        a = generic(rng, 16, 60)
        b = a.copy()
        b.rz(0.2, 0)
        yield "interval", f"state n=16 #{rep} same circuit", "pass", "assert_state", (a, a.copy()), \
            {"certificate": True}, "interval"
        yield "interval", f"state n=16 #{rep} rz(0.2) appended", "fail", "assert_state", (a, b), \
            {"certificate": True}, "interval"
        a = generic(rng, 8, 40)
        b = a.copy()
        b.rz(1e-3, 0)
        yield "interval", f"equiv n=8 #{rep} same circuit", "pass", "equiv", (a, a.copy()), \
            {"certificate": True}, "interval"
        yield "interval", f"equiv n=8 #{rep} rz(1e-3) appended", "fail", "equiv", (a, b), \
            {"certificate": True}, "interval"


def _with(circuit, gate, qubit):
    out = circuit.copy()
    getattr(out, gate)(qubit)
    return out


def _zero_on(n, qubits):
    """A Clifford circuit that leaves ``qubits`` in |0> and entangles the others."""
    from qiskit import QuantumCircuit

    qc = QuantumCircuit(n)
    rest = [q for q in range(n) if q not in set(qubits)]
    for q in rest:
        qc.h(q)
    for x, y in zip(rest, rest[1:]):
        qc.cx(x, y)
    for q in qubits:  # touched, and back
        qc.x(q)
        qc.s(q)
        qc.sdg(q)
        qc.x(q)
    return qc


def run(args):
    import qassert
    import qassert.engines

    has_proof = "tableau" in qassert.engines.available()
    check = None
    if args.qucert:
        sys.path.insert(0, args.qucert)
        import qucert

        check = qucert.check
    with open(args.out, "w") as out:
        for group, label, expected, tool, call_args, kwargs, forced in cases(args.seed, args.quick):
            kw = dict(kwargs)
            if tool == "equiv":
                kw.setdefault("timeout", args.timeout)
            if forced and has_proof:
                kw["engine"] = forced
            started = time.perf_counter()
            result = getattr(qassert, tool)(*call_args, **kw)
            seconds = time.perf_counter() - started
            engine = (result.details.get("engine") or {})
            row = {
                "group": group, "label": label, "expected": expected, "verdict": result.verdict,
                "confidence": result.confidence, "engine": engine.get("name"), "seconds": round(seconds, 3),
                "certificate_asked": bool(kwargs.get("certificate")),
                "certificate": None,
            }
            certificate = getattr(result, "certificate", None)
            if certificate:
                row["certificate"] = certificate["evidence"]["type"]
                if check is not None:
                    row["qucert"] = check(certificate).status
            elif has_proof and check is not None and result.verdict in ("pass", "fail") and not kwargs.get("certificate"):
                # every proof-engine decision has a certificate: build and check it too (not timed)
                again = getattr(qassert, tool)(*call_args, **{**kw, "certificate": True})
                if again.certificate:
                    row["certificate_unasked"] = again.certificate["evidence"]["type"]
                    row["qucert"] = check(again.certificate).status
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{group:9s} {label:38s} {result.verdict:12s} {result.confidence:9s} "
                  f"{str(row['engine']):11s} {seconds:7.2f}s {row.get('qucert', '')}", flush=True)


def compare(before_path, after_path):
    def load(path):
        with open(path) as handle:
            return [json.loads(line) for line in handle]

    before, after = load(before_path), load(after_path)
    assert [(r["group"], r["label"]) for r in before] == [(r["group"], r["label"]) for r in after], "different cases"
    print("| group | cases | decided before | decided after | proven before | proven after | wrong | "
          "certificates before | certificates after (qucert valid) | seconds before | seconds after |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for group in dict.fromkeys(r["group"] for r in before):
        b = [r for r in before if r["group"] == group]
        a = [r for r in after if r["group"] == group]

        def decided(rows):
            return sum(r["verdict"] in ("pass", "fail") for r in rows)

        def proven(rows):
            return sum(r["verdict"] in ("pass", "fail") and r["confidence"] == "proven" for r in rows)

        wrong = sum(r["verdict"] in ("pass", "fail") and r["verdict"] != r["expected"] for r in a + b)
        certs_b = sum(bool(r.get("certificate")) for r in b)
        certs_a = sum(bool(r.get("certificate") or r.get("certificate_unasked")) for r in a)
        valid = sum(r.get("qucert") == "valid" for r in a)
        print(f"| {group} | {len(b)} | {decided(b)} | {decided(a)} | {proven(b)} | {proven(a)} | {wrong} | "
              f"{certs_b} | {certs_a} ({valid}) | {sum(r['seconds'] for r in b):.1f} | "
              f"{sum(r['seconds'] for r in a):.1f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", help="write one JSON line per case to this file")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="print the before/after table")
    parser.add_argument("--seed", type=int, default=20261227)
    parser.add_argument("--timeout", type=float, default=30.0, help="QCEC timeout of equiv (seconds)")
    parser.add_argument("--quick", action="store_true", help="a few small cases")
    parser.add_argument("--qucert", help="path of the qucert sources: check every certificate")
    args = parser.parse_args()
    if args.compare:
        compare(*args.compare)
    elif args.out:
        run(args)
    else:
        parser.error("give --out or --compare")


if __name__ == "__main__":
    main()
