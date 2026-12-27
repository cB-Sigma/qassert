# qucert 1.2 examples

Certificates for [part III of the specification](../../certificates.md#part-iii-version-12):
evidence `zx-rewrite`, an equivalence up to a global phase proven by a
derivation in the ZX calculus that the checker replays.

- `*.json`: written by hand (the gate lists and the derivations are literals
  in `generate.py`); section 36 of the specification replays each one on
  paper, vertex by vertex. Every one is `valid`.
- `invalid/*.json`: each must be rejected as `invalid`; `unsupported/*.json`:
  each must be answered with `unsupported`. The last two words of
  `context.description` are the status and the reason code.
- `emitted/*.json`: what qassert writes for the OpenQASM files in
  `emitted/sources/` with `engine="zx"`. Every circuit in them carries its
  program text, the bytes of the source file.

`python docs/examples/v1.2/generate.py` regenerates all of them byte for byte
(`tests/test_zx.py` requires that). All valid files fit
`schemas/qucert-v1.2.schema.json`. A 1.0 checker answers `unsupported`
(`unknown_member`: `requires`) for every file here. A 1.1 checker answers
`unsupported` (`feature`: `zx-rewrite`) for every file but
`invalid/missing-feature.json`, whose `requires` names no feature it could
refuse: for that one it answers `unsupported` (`evidence_type`).

| file | claim | rules used | steps | work `W` |
|---|---|---|---|---|
| `hth-rx-pass` | `h t h` equals `rx(pi/4)` | `id` | 1 | 9 |
| `hsh-sdg-h-sdg-pass` | `h s h` equals `sdg h sdg` | `lc`, `id` | 3 | 14 |
| `cx-cx-cx-swap-pass` | three `cx` equal a `swap` | `pivot`, `id` | 5 | 29 |
| `rzz-cx-rz-cx-pass` | `rzz(0.3)` equals `cx rz(0.3) cx` (an angle in radians) | `unfuse`, `pivot`, `id`, `gf`, `copy` | 7 | 41 |
| `emitted/toffoli-clifford-t-equiv-pass` | `ccx` equals its decomposition into `h`, `t`, `tdg`, `cx` | `unfuse`, `pivot`, `id`, `gf`, `copy` | 21 | 168 |
| `emitted/layers12-cx-rz-equiv-pass` | two layers of `rzz` and `rx` on 12 qubits (angles in radians) equal the same with `rzz = cx rz cx`, `rx = h rz h` | `unfuse`, `pivot`, `id`, `gf`, `copy` | 131 | 2417 |
| `emitted/clifford-t5-pyzx-equiv-pass` | a Clifford+T circuit on 5 qubits equals what PyZX's `basic_optimization` made of it | `lc`, `pivot`, `id`, `unfuse`, `neg`, `gf` | 74 | 2012 |
| `emitted/clifford-t70-optimised-equiv-pass` | a Clifford+T circuit on 70 qubits equals what Qiskit's transpiler (level 3) made of it (`wide`) | `lc`, `pivot`, `id` | 196 | 3449 |

| rejected file | why | result |
|---|---|---|
| `invalid/missing-step` | the last step is missing: a spider is left | `invalid` (`not_proven`) |
| `invalid/lc-on-wrong-phase` | `lc` on a spider of phase `pi/4` | `invalid` (`rewrite_step`) |
| `invalid/lc-on-boundary-spider` | `lc` on a spider that is joined to an input (the claim is true; the derivation is not one) | `invalid` (`rewrite_step`) |
| `invalid/pivot-not-adjacent` | `pivot` on two spiders without an edge between them | `invalid` (`rewrite_step`) |
| `invalid/vertex-reused` | a step names a vertex that an earlier step removed | `invalid` (`rewrite_step`) |
| `invalid/t-vs-tdg` | `id` on a spider of phase `pi/2`; the circuits differ | `invalid` (`rewrite_step`) |
| `invalid/zero-scalar` | `x` against nothing: the spider of phase `pi` is split off the wire and the wire's spider removed as if the rest, which would be the number 0, were not there | `invalid` (`rewrite_step`) |
| `invalid/fail-claim` | a fail claim | `invalid` (`malformed`) |
| `invalid/strict-claim` | `up_to_global_phase: false` | `invalid` (`malformed`) |
| `invalid/unfuse-unsorted` | an `unfuse` whose list is not ascending | `invalid` (`malformed`) |
| `invalid/missing-feature` | `requires` without `zx-rewrite` | `invalid` (`malformed`) |
| `invalid/six-controls` | an `x` with six controls | `invalid` (`gate_set`) |
| `unsupported/unknown-rule` | a step of a rule that 1.2 does not have | `unsupported` (`rewrite_rule`) |
| `unsupported/version-1.1` | the first example as a 1.1 file | `unsupported` (`feature`) |
