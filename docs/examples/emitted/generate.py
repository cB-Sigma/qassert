"""Regenerate the certificates in this directory from the circuits in ``sources/``.

    python docs/examples/emitted/generate.py [OUTPUT_DIR]

These are certificates as qassert emits them, for the claims of the
hand-written examples one level up and for the two forms those do not show (an
exact vector target read from floats, row phases for ``compare="measured"``).
``tests/test_certificates.py`` runs this and requires byte-identical files, so
after a change to the emitter (or to the version in ``generator``) run it
again and commit the result.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "sources"


def cases() -> list[tuple[str, str, tuple[str, ...], dict]]:
    """``(file name, check, source files, keyword arguments)``; a ``target`` is given in the keywords."""
    return [
        ("bell-state-pass", "state", ("bell",), {"target": "bell"}),
        ("bell-probabilities-pass", "state", ("bell",), {"target": {"00": 0.5, "11": 0.5}}),
        ("plus-vector-pass", "state", ("plus2",), {"target": [0.5, 0.5, 0.5, 0.5]}),
        ("ghz-subset-fail", "state", ("ghz",), {"target": "zero", "qubits": [0]}),
        ("t8-identity-equiv-pass", "equiv", ("t8", "empty"), {"up_to_global_phase": False}),
        ("h-vs-x-equiv-fail", "equiv", ("h", "x"), {}),
        ("rz-vs-t-float-pass", "equiv", ("rz", "t"), {}),
        ("measured-row-phases-pass", "equiv", ("bell_measured", "bell_measured_phases"), {"compare": "measured"}),
    ]


def generate(out: Path) -> list[Path]:
    import qassert
    from qassert.certificate import Request
    from qassert.io import load_circuit_source

    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, check, files, kwargs in cases():
        loaded = [load_circuit_source(str(SOURCES / f"{stem}.qasm")) for stem in files]
        kwargs = dict(kwargs)
        path = out / f"{name}.json"
        if check == "state":
            request = Request(path=path, sources={"circuit": loaded[0][1]})
            result = qassert.assert_state(loaded[0][0], kwargs.pop("target"), engine="exact", certificate=request,
                                          **kwargs)
        else:
            request = Request(path=path, sources={"a": loaded[0][1], "b": loaded[1][1]})
            result = qassert.equiv(loaded[0][0], loaded[1][0], engine="exact", certificate=request, **kwargs)
        info = result.details["certificate"]
        if not info.get("path"):
            raise SystemExit(f"{name}: no certificate ({info})")
        written.append(path)
    return written


if __name__ == "__main__":
    for item in generate(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE):
        print(item)
