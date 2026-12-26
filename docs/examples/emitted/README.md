# Certificates as qassert emits them

The files one level up are the hand-written examples of the specification
([`docs/certificates.md`](../../certificates.md), section 14). The files here
are what qassert writes for the same claims, from the circuits in
[`sources/`](sources/):

    python docs/examples/emitted/generate.py            # rewrites this directory
    qassert state docs/examples/emitted/sources/bell.qasm -t bell --certificate out.json

`tests/test_certificates.py` regenerates them and requires the same bytes, and
compares each with its hand-written counterpart.

| file | check |
|---|---|
| `bell-state-pass.json` | `state sources/bell.qasm -t bell` |
| `bell-probabilities-pass.json` | `state sources/bell.qasm -t '{"00": 0.5, "11": 0.5}'` |
| `plus-vector-pass.json` | `state sources/plus2.qasm -t '[0.5, 0.5, 0.5, 0.5]'` |
| `ghz-subset-fail.json` | `state sources/ghz.qasm -t zero --qubits 0` |
| `t8-identity-equiv-pass.json` | `equiv sources/t8.qasm sources/empty.qasm --exact-phase` |
| `h-vs-x-equiv-fail.json` | `equiv sources/h.qasm sources/x.qasm` |
| `rz-vs-t-float-pass.json` | `equiv sources/rz.qasm sources/t.qasm` |
| `measured-row-phases-pass.json` | `equiv sources/bell_measured.qasm sources/bell_measured_phases.qasm --compare measured` |

How they differ from the hand-written ones (circuits, circuit hashes, ring
order, `atol`, verdict and evidence are identical):

- `generator` and `context` (information only), and a `source` member per
  circuit with the SHA-256 of the file in `sources/`.
- `scope` is `float` in all of them. The hand-written `bell-*`, `ghz-*` and
  `h-vs-x-*` say `interpreted`, which is also valid: `float` claims more (the
  circuit with its float angles too), and with no angle read from a float it
  costs nothing, so qassert always claims it then.
- `bell-state-pass.json`: by hand, the target is the vector
  `(|00> + |11>)/sqrt(2)` written out in the ring. qassert accepts that state
  exactly only as the named state `bell` or as a circuit (the floats
  `0.7071...` are not exact), and then names the preparing circuit as a
  `circuit` target instead of writing a vector.
- `plus-vector-pass.json` and `measured-row-phases-pass.json` have no
  hand-written counterpart: they show a `vector` target read from exact floats
  and the `row_phases` evidence.

The top-level `sha256` therefore differs from the hand-written files; the
per-circuit `sha256` values are the same.
