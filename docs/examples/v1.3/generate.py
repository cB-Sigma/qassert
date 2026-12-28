"""Regenerate the version 1.3 examples (the rule ``pp``, docs/certificates.md part IV).

    python docs/examples/v1.3/generate.py [OUTPUT_DIR]

Three kinds of files, as in ``docs/examples/v1.2``:

* ``*.json``: a certificate *written by hand*. Its gate list and its
  derivation are the literals below; section 44 of the specification replays
  it on paper. This script only puts it into the file format (the hashes,
  ``requires``, ``ring_order``).
* ``invalid/*.json`` and ``unsupported/*.json``: files a checker must not
  accept, each with the reason in its ``context.description`` (the last two
  words are the status and the reason code).
* ``emitted/*.json``: what qassert writes for the OpenQASM files in
  ``emitted/sources/`` with ``engine="zx"``. None of these claims has a
  derivation in version 1.2.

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


def g(name: str, *qubits: int, c: list[list[int]] | None = None, a: list[Any] | None = None) -> dict[str, Any]:
    gate: dict[str, Any] = {"g": name, "q": list(qubits)}
    if c:
        gate["c"] = c
    if a:
        gate["a"] = a
    return gate


def certificate(n: int, a: list[dict[str, Any]], b: list[dict[str, Any]], steps: list[Any], description: str,
                **changes: Any) -> dict[str, Any]:
    """A certificate for "``a`` equals ``b`` up to a global phase" with the derivation ``steps``.

    ``changes``: members to replace, for the files that must be rejected: ``version``, ``requires``."""
    from qassert import certificate as fmt

    circuits = {name: {"num_qubits": n, "gates": gates, "sha256": fmt.sha256({"gates": gates, "num_qubits": n})}
                for name, gates in (("a", a), ("b", b))}
    features = {"zx-rewrite"}
    if any(isinstance(step, list) and step and step[0] == "pp" for step in steps):
        features.add("zx-pp")
    out: dict[str, Any] = {
        "qucert_version": changes.get("version", "1.3"),
        "requires": changes.get("requires", sorted(features)),
        "generator": {"name": "hand-written example", "version": "1"},
        "angle_rule": {"name": "ulp8-grid20", "max_k": 10},
        "ring_order": fmt.ring_order(a, b),
        "circuits": circuits,
        "claim": {"type": "equivalence", "verdict": "pass", "scope": "float", "atol": ATOL, "a": "a", "b": "b",
                  "compare": "unitary", "up_to_global_phase": True},
        "evidence": {"type": "zx-rewrite", "steps": steps},
        "context": {"description": description},
    }
    out["sha256"] = fmt.sha256(out)
    return out


# --------------------------------------------------------------------------- written by hand (section 44)

CCP_2PI = [g("p", 2, c=[[0, 1], [1, 1]], a=[[2, 0]])]
UNFUSE = [["unfuse", 6, [], 1], ["unfuse", 7, [], 1], ["unfuse", 10, [], 1]]
ENTRIES = [[9, 0, 0], [12, 0, 0], [14, 0, 0], [16, 0, 0], [18, 0, 0], [20, 0, 0], [22, 0, 0]]
REST = [["copy", leaf] for leaf in (9, 12, 14, 16, 18, 20, 22)] + [["id", 6], ["id", 7], ["id", 10]]
CCP_STEPS = UNFUSE + [["pp", ENTRIES]] + REST

HTH = [g("h", 0), g("t", 0), g("h", 0)]
RX = [g("rx", 0, a=[[1, 2]])]
CP_PI = [g("p", 1, c=[[0, 1]], a=[[1, 0]])]
S = [g("s", 0)]
PAIR = [["unfuse", 2, [], 1], ["unfuse", 3, [], 0], ["unfuse", 5, [], 1], ["pivot", 5, 7], ["pivot", 4, 3]]


def hand_written() -> dict[str, dict[str, Any]]:
    return {
        "ccp-2pi-identity-pass": certificate(
            3, CCP_2PI, [], CCP_STEPS,
            "A phase 2 pi under two controls is the identity. The gate is seven phase terms: pi/2 on each wire "
            "spider, 3pi/2 on the gadget of each pair, pi/2 on the gadget of all three. Together they are the "
            "polynomial 2 pi s6 s7 s10. The three wire phases are moved to gadgets (unfuse), one pp step sets "
            "all seven leaves to 0, copy removes the gadgets and id the wire spiders."),
    }


# --------------------------------------------------------------------------- must be rejected


def _entries(index: int, entry: list[int]) -> list[Any]:
    return UNFUSE + [["pp", ENTRIES[:index] + [entry] + ENTRIES[index + 1:]]] + REST


def rejected() -> dict[str, dict[str, Any]]:
    """``{directory/name: certificate}``; the description ends with the status and the reason code."""
    return {
        "invalid/pp-not-constant": certificate(
            3, CCP_2PI, [], _entries(4, [18, 1, 1]),
            "ccp-2pi-identity-pass.json with the new phase pi/2 for leaf 18, which is the phase it has: the "
            "difference of that entry is 0, the coefficient of spider 6 is 3/2 + 3/2 + 1/2 = 7/2, not an even "
            "integer. The phase polynomial would change: invalid rewrite_step"),
        "invalid/pp-cz-vs-identity": certificate(
            2, CP_PI, [], [["unfuse", 4, [], 1], ["unfuse", 5, [], 1], ["pp", [[7, 0, 0], [9, 0, 0], [11, 0, 0]]]],
            "A phase pi under one control (a cz) against the empty circuit, which differ. The step sets the "
            "leaf of the gadget on both wires (3pi/2) and the two wire phases (pi/2 each) to 0. The coefficients "
            "of the single spiders are 3/2 + 1/2 = 2, but the coefficient of the pair is -2 * 3/2 = -3: the "
            "polynomial is pi s4 s5, not 0: invalid rewrite_step"),
        "invalid/pp-t-vs-identity": certificate(
            1, [g("t", 0)], [], [["unfuse", 2, [], 1], ["pp", [[4, 0, 0]]], ["copy", 4], ["id", 2]],
            "t against the empty circuit, which differ. The phase pi/4 of the wire's spider is moved to a gadget "
            "on that spider, and the pp step sets it to 0: the coefficient of spider 2 is 1/4: invalid "
            "rewrite_step"),
        "invalid/pp-not-a-leaf": certificate(
            3, CCP_2PI, [], [["pp", [[6, 0, 0]]]],
            "An entry that names the wire spider 6, which has five neighbours: pp takes leaves of phase gadgets "
            "(the phase of a wire spider is first moved to a gadget by unfuse): invalid rewrite_step"),
        "invalid/pp-two-hubs-joined": certificate(
            1, S, S, PAIR + [["pp", [[6, 1, 1], [8, 3, 1]]], ["pp", [[6, 0, 0], [8, 0, 0]]], ["gf", 6, 8], ["id", 2]],
            "s against s. Five steps leave the spiders 6 and 8, of phase 0, joined to each other and to nothing "
            "else: each is the leaf and the hub of the other, and the pair is the number sqrt(2). The pp steps "
            "name both. With the phases pi/2 and 3pi/2 that the first one asks for, the pair would be the number "
            "1 + i - i - 1 = 0 and the map of the diagram zero; the second would make it sqrt(2) again. Two hubs "
            "that are joined are not two gadgets: invalid rewrite_step"),
        "invalid/pp-unsorted": certificate(
            3, CCP_2PI, [], UNFUSE + [["pp", [ENTRIES[1], ENTRIES[0]] + ENTRIES[2:]]] + REST,
            "ccp-2pi-identity-pass.json with the first two entries of the pp step exchanged: the entries are in "
            "strictly ascending order of the leaf: invalid malformed"),
        "invalid/pp-not-lowest-terms": certificate(
            3, CCP_2PI, [], _entries(0, [9, 2, 1]),
            "An entry [9, 2, 1]: the new phase pi * 2/2 is written [9, 1, 0]: invalid malformed"),
        "invalid/pp-phase-out-of-range": certificate(
            3, CCP_2PI, [], _entries(0, [9, 2, 0]),
            "An entry [9, 2, 0]: the new phase is below 2 pi, and 2 pi is written [9, 0, 0]: invalid malformed"),
        "invalid/pp-missing-feature": certificate(
            3, CCP_2PI, [], CCP_STEPS,
            "ccp-2pi-identity-pass.json with requires that lists zx-rewrite alone: a file with a pp step uses the "
            "feature zx-pp, and requires must be exactly the features the file uses: invalid malformed",
            requires=["zx-rewrite"]),
        "invalid/pp-feature-without-step": certificate(
            1, HTH, RX, [["id", 2]],
            "h t h against rx(pi/4) with the derivation [[\"id\", 2]] of version 1.2 and zx-pp in requires: the "
            "file has no pp step and does not use the feature: invalid malformed",
            requires=["zx-pp", "zx-rewrite"]),
        "invalid/number-and-unknown-rule": certificate(
            3, CCP_2PI, [], UNFUSE + [["pp", ENTRIES[:-1] + [[2**53, 0, 0]]]] + REST + [["supp", 2, 3]],
            "ccp-2pi-identity-pass.json with the vertex number 9007199254740992 (2^53) in the last entry of the pp "
            "step, and a last step of a rule that version 1.3 does not have. Every JSON number of a file is an "
            "integer below 2^53 in magnitude (section 2), and that is decided when the file is read, before the "
            "version, the members, the features and the rule names (16.1, 46). So the unknown rule is not "
            "reached, and no work is reported: invalid malformed"),
        "unsupported/pp-in-version-1.2": certificate(
            3, CCP_2PI, [], CCP_STEPS,
            "ccp-2pi-identity-pass.json as a 1.2 file, with requires as 1.2 wants it (zx-rewrite alone). Version "
            "1.2 does not have the rule pp, whatever the checker: unsupported rewrite_rule",
            version="1.2", requires=["zx-rewrite"]),
        "unsupported/pp-feature-in-version-1.2": certificate(
            3, CCP_2PI, [], CCP_STEPS,
            "ccp-2pi-identity-pass.json with qucert_version 1.2 and nothing else changed: in a 1.2 file the "
            "feature zx-pp is unknown: unsupported feature", version="1.2"),
        "unsupported/unknown-rule": certificate(
            1, HTH, RX, [["supp", 2, 3]],
            "A step of a rule that version 1.3 does not have: unsupported rewrite_rule"),
    }


# --------------------------------------------------------------------------- emitted by qassert


def emitted_cases() -> list[tuple[str, tuple[str, str]]]:
    return [
        ("c3x-c3x-equiv-pass", ("c3x", "c3x")),
        ("c3z-other-target-equiv-pass", ("c3z_target3", "c3z_target0")),
        ("grover5-diffusion-equiv-pass", ("grover5_diffusion", "grover5_diffusion_other_target")),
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
        if result.certificate["qucert_version"] != "1.3":
            raise SystemExit(f"{name}: the derivation does not use the rule pp")
        written.append(path)
    return written


if __name__ == "__main__":
    for item in generate(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE):
        print(item)
