"""Regenerate the version 1.1 certificates in this directory from the circuits in ``sources/``.

    python docs/examples/v1.1/emitted/generate.py [OUTPUT_DIR]

These are certificates as qassert emits them for checks that the exact engine
does not certify: angles that are not multiples of pi/2^k, and circuits wider
than 14 qubits. ``tests/test_certificates_v11.py`` runs this and requires
byte-identical files, so after a change to the emitter run it again and commit
the result.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources"


def cases() -> list[tuple[str, str, tuple[str, ...], dict, str]]:
    """``(file name, check, source files, keyword arguments, expected evidence)``."""
    return [
        ("rotations-interval-equiv-pass", "equiv", ("rotations", "rotations_merged"), {}, "interval"),
        ("rotations-interval-equiv-fail", "equiv", ("rotations", "rotations_wrong"), {}, "interval"),
        ("hrzh-rx-symbolic-equiv-pass", "equiv", ("hrzh", "rx"), {"up_to_global_phase": False}, "symbolic"),
        ("parity-phase-polynomial-equiv-pass", "equiv", ("parity_t", "parity_s"), {},
         "phase-polynomial"),
        ("swap-phase-polynomial-equiv-pass", "equiv", ("swap_cx", "swap"), {}, "phase-polynomial"),
        ("swap-phase-polynomial-equiv-fail", "equiv", ("no_swap", "swap"), {}, "phase-polynomial"),
        ("cz-stabilizer-equiv-pass", "equiv", ("cz", "hcxh"), {}, "stabilizer-tableau"),
        ("cz-stabilizer-equiv-fail", "equiv", ("cz", "hcxh_s"), {}, "stabilizer-tableau"),
        ("ghz70-stabilizer-state-pass", "state", ("ghz70",), {"target": "ghz"}, "stabilizer-tableau"),
        ("ghz70-stabilizer-subset-fail", "state", ("ghz70",), {"target": "zero", "qubits": [0, 69]},
         "stabilizer-tableau"),
        ("rx-interval-state-pass", "state", ("rx",), {"target": {"0": 8009 / 8192, "1": 183 / 8192}, "atol": 1e-4},
         "interval"),
        ("bell-linked-exact-state-pass", "state", ("bell",), {"target": "bell", "engine": "exact", "link": True},
         "recompute"),
        # the exact engine compares the two wires the circuits touch; with the text, all five are kept
        ("idle-linked-exact-equiv-pass", "equiv", ("idle_tt", "idle_s"), {"engine": "exact", "link": True}, "phase"),
        # `cu` with a zero fourth parameter still lowers to u and gphase under the control (section 22.3)
        ("cu-linked-exact-equiv-pass", "equiv", ("cu", "ch"), {"engine": "exact", "link": True}, "phase"),
    ]


def generate(out: Path) -> list[Path]:
    import qassert
    from qassert.certificate import Request
    from qassert.io import load_circuit_source

    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, check, files, kwargs, evidence in cases():
        loaded = [load_circuit_source(str(SOURCES / f"{stem}.qasm")) for stem in files]
        kwargs = dict(kwargs)
        link = bool(kwargs.pop("link", False))
        path = out / f"{name}.json"
        if check == "state":
            request = Request(path=path, sources={"circuit": loaded[0][1]}, link_source=link)
            result = qassert.assert_state(loaded[0][0], kwargs.pop("target"), certificate=request, **kwargs)
        else:
            request = Request(path=path, sources={"a": loaded[0][1], "b": loaded[1][1]}, link_source=link)
            result = qassert.equiv(loaded[0][0], loaded[1][0], certificate=request, **kwargs)
        info = result.details["certificate"]
        if not info.get("path"):
            raise SystemExit(f"{name}: no certificate ({info})")
        if result.certificate["evidence"]["type"] != evidence:
            raise SystemExit(f"{name}: evidence {result.certificate['evidence']['type']}, expected {evidence}")
        written.append(path)
    return written


if __name__ == "__main__":
    for item in generate(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE):
        print(item)
