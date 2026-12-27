"""Regenerate the version 1.2 examples (evidence ``zx-rewrite``, docs/certificates.md part III).

    python docs/examples/v1.2/generate.py [OUTPUT_DIR]

Three kinds of files:

* ``*.json``: certificates *written by hand*. Their gate lists and their
  derivations are the literals below; section 36 of the specification replays
  each on paper. This script only puts them into the file format (the hashes,
  ``requires``, ``ring_order``).
* ``invalid/*.json`` and ``unsupported/*.json``: files a checker must not
  accept, each with the reason in its ``context.description`` (the last two
  words are the status and the reason code).
* ``emitted/*.json``: what qassert writes for the OpenQASM files in
  ``emitted/sources/`` with ``engine="zx"``.

``tests/test_zx.py`` runs this and requires byte-identical files, so after a
change to the emitter or to the search run it again and commit the result.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "emitted" / "sources"

ATOL = [3022314549036573, "302231454903657293676544"]  # 1e-8, the double
THETA = {"rad": [5404319552844595, "18014398509481984"], "f": "3fd3333333333333"}  # 0.3, the double
MINUS_THETA = {"rad": [-5404319552844595, "18014398509481984"], "f": "bfd3333333333333"}


def g(name: str, *qubits: int, c: list[list[int]] | None = None, a: list[Any] | None = None) -> dict[str, Any]:
    gate: dict[str, Any] = {"g": name, "q": list(qubits)}
    if c:
        gate["c"] = c
    if a:
        gate["a"] = a
    return gate


def cx(control: int, target: int) -> dict[str, Any]:
    return g("x", target, c=[[control, 1]])


def certificate(n: int, a: list[dict[str, Any]], b: list[dict[str, Any]], steps: list[Any], description: str,
                **changes: Any) -> dict[str, Any]:
    """A certificate for "``a`` equals ``b`` up to a global phase" with the derivation ``steps``.

    ``changes``: members to replace, for the files that must be rejected: ``claim`` (members of the
    claim), ``version``, ``requires``."""
    from qassert import certificate as fmt

    circuits = {name: {"num_qubits": n, "gates": gates, "sha256": fmt.sha256({"gates": gates, "num_qubits": n})}
                for name, gates in (("a", a), ("b", b))}
    features = {"zx-rewrite"}
    if any(isinstance(angle, dict) for gates in (a, b) for gate in gates for angle in gate.get("a", ())):
        features.add("rational-angles")
    claim = {"type": "equivalence", "verdict": "pass", "scope": "float", "atol": ATOL, "a": "a", "b": "b",
             "compare": "unitary", "up_to_global_phase": True}
    claim.update(changes.get("claim", {}))
    out: dict[str, Any] = {
        "qucert_version": changes.get("version", "1.2"),
        "requires": changes.get("requires", sorted(features)),
        "generator": {"name": "hand-written example", "version": "1"},
        "angle_rule": {"name": "ulp8-grid20", "max_k": 10},
        "ring_order": fmt.ring_order(a, b),
        "circuits": circuits,
        "claim": claim,
        "evidence": {"type": "zx-rewrite", "steps": steps},
        "context": {"description": description},
    }
    out["sha256"] = fmt.sha256(out)
    return out


# --------------------------------------------------------------------------- written by hand (section 36)

HTH = [g("h", 0), g("t", 0), g("h", 0)]
RX = [g("rx", 0, a=[[1, 2]])]
HSH = [g("h", 0), g("s", 0), g("h", 0)]
SDG_H_SDG = [g("sdg", 0), g("h", 0), g("sdg", 0)]
THREE_CX = [cx(0, 1), cx(1, 0), cx(0, 1)]
SWAP = [g("swap", 0, 1)]
RZZ = [g("rzz", 0, 1, a=[THETA])]
CX_RZ_CX = [cx(0, 1), g("rz", 1, a=[THETA]), cx(0, 1)]

LC_STEPS = [["lc", 3], ["id", 2], ["id", 4]]
SWAP_STEPS = [["pivot", 6, 7], ["id", 4], ["id", 5], ["id", 8], ["id", 9]]
GADGET_STEPS = [["unfuse", 9, [], 1], ["pivot", 8, 9], ["id", 10], ["gf", 7, 12], ["copy", 7], ["id", 4], ["id", 5]]


def hand_written() -> dict[str, dict[str, Any]]:
    return {
        "hth-rx-pass": certificate(
            1, HTH, RX, [["id", 2]],
            "h t h equals rx(pi/4) up to a global phase. The diagram of 'h t h rx(-pi/4)' is one spider with "
            "phase pi/4 - pi/4 = 0 between two Hadamard edges; removing it leaves a plain wire."),
        "hsh-sdg-h-sdg-pass": certificate(
            1, HSH, SDG_H_SDG, LC_STEPS,
            "h s h equals sdg h sdg up to a global phase. The diagram of 'h s h s h s' is a chain of three "
            "spiders with phase pi/2; local complementation on the middle one makes the other two phase 0 and "
            "joins them, and both are then removed as identities."),
        "cx-cx-cx-swap-pass": certificate(
            2, THREE_CX, SWAP, SWAP_STEPS,
            "cx(0,1) cx(1,0) cx(0,1) equals swap(0,1). Six spiders with phase 0; one pivot on the two middle "
            "spiders removes the square of Hadamard edges, and the four that are left are identities."),
        "rzz-cx-rz-cx-pass": certificate(
            2, RZZ, CX_RZ_CX, GADGET_STEPS,
            "rzz(0.3) equals cx rz(0.3) cx up to a global phase, for the double 0.3 (an angle in radians). The "
            "phase -0.3 of spider 9 is moved to a gadget (unfuse), the pivot puts that gadget on the two wire "
            "spiders, where it meets the gadget of rzz with phase 0.3: they fuse to phase 0, which is copied "
            "away."),
    }


# --------------------------------------------------------------------------- must be rejected

T_H_T_H_T = [g("t", 0), g("h", 0), g("t", 0), g("h", 0), g("t", 0)]
S_H_S_H_S = [g("s", 0), g("h", 0), g("s", 0), g("h", 0), g("s", 0)]
SIX_CONTROLS = [g("x", 6, c=[[q, 1] for q in range(6)])]


def rejected() -> dict[str, dict[str, Any]]:
    """``{directory/name: certificate}``; the description ends with the status and the reason code."""
    return {
        "invalid/missing-step": certificate(
            1, HSH, SDG_H_SDG, LC_STEPS[:-1],
            "hsh-sdg-h-sdg-pass.json without its last step: spider 4 is left between the input and the output, so "
            "the final diagram is not the identity diagram. The circuits are equivalent; the derivation is "
            "incomplete: invalid not_proven"),
        "invalid/lc-on-wrong-phase": certificate(
            1, T_H_T_H_T, [], [["lc", 3]],
            "t h t h t against the empty circuit: three spiders with phase pi/4. Spider 3 is interior, but lc "
            "needs the phase pi/2 or 3pi/2: invalid rewrite_step"),
        "invalid/lc-on-boundary-spider": certificate(
            1, S_H_S_H_S, [g("h", 0)], [["lc", 2], ["id", 3], ["id", 4]],
            "s h s h s equals h up to a global phase, and [[\"lc\", 3], [\"id\", 2], [\"id\", 4]] proves it. This "
            "derivation starts with lc on spider 2, which has the phase pi/2 but is joined to the input: lc "
            "needs an interior spider. A true claim with a wrong derivation: invalid rewrite_step"),
        "invalid/pivot-not-adjacent": certificate(
            2, THREE_CX, SWAP, [["pivot", 6, 8]] + SWAP_STEPS[1:],
            "cx-cx-cx-swap-pass.json with the pivot on spiders 6 and 8, which are interior and have phase 0 but "
            "are not joined by an edge: invalid rewrite_step"),
        "invalid/vertex-reused": certificate(
            1, HSH, SDG_H_SDG, [["lc", 3], ["id", 2], ["id", 2]],
            "hsh-sdg-h-sdg-pass.json with its last step naming spider 2 again, which the second step removed: a "
            "number that is not a vertex of the diagram: invalid rewrite_step"),
        "invalid/t-vs-tdg": certificate(
            1, [g("t", 0)], [g("tdg", 0)], [["id", 2]],
            "t against tdg, which differ. The diagram of 't t' is one spider with phase pi/2; id needs phase 0: "
            "invalid rewrite_step"),
        "invalid/zero-scalar": certificate(
            1, [g("x", 0)], [], [["unfuse", 2, [0, 1], 0], ["id", 4]],
            "x against the empty circuit, which differ. The diagram is one spider with phase pi between two "
            "Hadamard edges. The unfuse moves both boundary edges to the new spider 4 (phase 0) and leaves "
            "spider 2 with its phase pi hanging on the hub 3: a part that would be the number 1 + e^(i pi) = 0 "
            "if it could be cut off. The second step treats spider 4 as an identity, as if that part were not "
            "there; it is, and spider 4 has degree 3: invalid rewrite_step"),
        "invalid/fail-claim": certificate(
            1, [g("t", 0)], [g("tdg", 0)], [], "A fail claim: a rewrite proof proves a pass only, and a derivation "
            "that does not reach the identity proves nothing: invalid malformed", claim={"verdict": "fail"}),
        "invalid/strict-claim": certificate(
            1, HTH, RX, [["id", 2]], "hth-rx-pass.json with up_to_global_phase false: a derivation does not hold "
            "the global phase: invalid malformed", claim={"up_to_global_phase": False}),
        "invalid/unfuse-unsorted": certificate(
            1, [g("x", 0)], [], [["unfuse", 2, [1, 0], 0]],
            "An unfuse whose list of neighbours is not in ascending order: invalid malformed"),
        "invalid/missing-feature": certificate(
            1, HTH, RX, [["id", 2]], "hth-rx-pass.json with an empty requires: the list must be exactly the "
            "features the file uses, and evidence zx-rewrite is one: invalid malformed", requires=[]),
        "invalid/six-controls": certificate(
            7, SIX_CONTROLS, SIX_CONTROLS, [],
            "An x with six controls: its translation needs a phase product of seven wires, above the limit of "
            "six: invalid gate_set"),
        "unsupported/unknown-rule": certificate(
            1, HTH, RX, [["supp", 2, 3]],
            "hth-rx-pass.json with a step of a rule that version 1.2 does not have: unsupported rewrite_rule"),
        "unsupported/version-1.1": certificate(
            1, HTH, RX, [["id", 2]], "hth-rx-pass.json as a 1.1 file: there the feature zx-rewrite is unknown: "
            "unsupported feature", version="1.1"),
    }


# --------------------------------------------------------------------------- emitted by qassert


def emitted_cases() -> list[tuple[str, tuple[str, str]]]:
    return [
        ("toffoli-clifford-t-equiv-pass", ("toffoli", "toffoli_clifford_t")),
        ("layers12-cx-rz-equiv-pass", ("layers12", "layers12_cx_rz")),
        ("clifford-t5-pyzx-equiv-pass", ("clifford_t5", "clifford_t5_pyzx")),
        ("clifford-t70-optimised-equiv-pass", ("clifford_t70", "clifford_t70_optimised")),
    ]


def generate(out: Path) -> list[Path]:
    import qassert
    from qassert import certificate as fmt
    from qassert.certificate import Request
    from qassert.io import load_circuit_source

    written = []
    for name, cert in {**hand_written(), **rejected()}.items():
        path = out / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(fmt.dumps(cert), encoding="utf-8")
        written.append(path)
    (out / "emitted").mkdir(parents=True, exist_ok=True)
    for name, files in emitted_cases():
        loaded = [load_circuit_source(str(SOURCES / f"{stem}.qasm")) for stem in files]
        path = out / "emitted" / f"{name}.json"
        request = Request(path=path, sources={"a": loaded[0][1], "b": loaded[1][1]})
        result = qassert.equiv(loaded[0][0], loaded[1][0], engine="zx", certificate=request)
        info = result.details["certificate"]
        if not info.get("path") or result.certificate["evidence"]["type"] != "zx-rewrite":
            raise SystemExit(f"{name}: no rewrite proof ({result.summary}; {info})")
        written.append(path)
    return written


if __name__ == "__main__":
    for item in generate(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE):
        print(item)
