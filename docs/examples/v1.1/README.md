# qucert 1.1 examples

Certificates for [part II of the specification](../../certificates.md#part-ii-version-11).

- `*.json`: written by hand; section 25 of the specification says how each
  one is verified on paper. Every one is `valid`.
- `invalid/*.json`: each must be rejected, with the reason in its
  `context.description` (`not_proven`, `symbol_relation`, `source_mismatch`,
  `gate_set`).
- `emitted/*.json`: what qassert writes for the OpenQASM files in
  `emitted/sources/`; `python docs/examples/v1.1/emitted/generate.py`
  regenerates them byte for byte. Every circuit in them carries its program
  text: the bytes of the source file where a file was given, a program written
  by qassert for a named target state. `bell-linked-exact-state-pass.json`,
  `idle-linked-exact-equiv-pass.json` and `cu-linked-exact-equiv-pass.json` are
  certificates of the exact engine (1.0 evidence) with the program text, which
  qassert adds by default (since 0.3.0) and which makes them 1.1 files.

A 1.0 checker answers `unsupported` (`unknown_member`: `requires`) for every
file here. All files fit `schemas/qucert-v1.1.schema.json`.

| emitted file | evidence | what it shows |
|---|---|---|
| `rotations-interval-equiv-pass` | `interval` | `rx(0.3) rx(0.4)` merged into `rx(0.7)`: equal within `1e-8`, not exactly |
| `rotations-interval-equiv-fail` | `interval` | one angle off by `0.001`; witness state |
| `hrzh-rx-symbolic-equiv-pass` | `symbolic` | `h rz(0.3) h = rx(0.3)` exactly, phase included |
| `parity-phase-polynomial-equiv-pass` | `phase-polynomial` | 80 qubits, `t rz(0.25) t` on a parity of all of them against `s rz(0.25)` |
| `swap-phase-polynomial-equiv-pass`, `-fail` | `phase-polynomial` | three `cx` are a `swap` on 66 qubits; two are not |
| `cz-stabilizer-equiv-pass`, `-fail` | `stabilizer-tableau` | `cz = h cx h` on 66 qubits; with an extra `s` it is not |
| `ghz70-stabilizer-state-pass` | `stabilizer-tableau` | a 70-qubit GHZ circuit with final measurements against the named state |
| `ghz70-stabilizer-subset-fail` | `stabilizer-tableau` | qubits 0 and 69 of it are not `|00>` |
| `rx-interval-state-pass` | `interval` | outcome probabilities of `rx(0.3)|0>` within `1e-4` of `8009/8192`, `183/8192` |
| `bell-linked-exact-state-pass` | `recompute` | a 1.0 proof with the program text |
| `idle-linked-exact-equiv-pass` | `phase` | `t t = s` on qubit 3 of 5, then `cx`: the exact engine compares the two touched wires, the certificate with the text keeps all five |
| `cu-linked-exact-equiv-pass` | `phase` | `cu(pi/2, 0, pi, 0)` is `ch`; the gate list has the controlled `gphase` of zero that the statement `cu` lowers to |
