# qucert 1.3 examples

Certificates for [part IV of the specification](../../certificates.md#part-iv-version-13):
evidence `zx-rewrite` with a step of the rule `pp` (phase-polynomial
rewriting), which gives the leaves of phase gadgets new phases when their
phase polynomial stays the same function of the bits of their spiders.

- `*.json`: written by hand (the gate list and the derivation are literals in
  `generate.py`); section 44 of the specification replays it on paper, vertex
  by vertex, with the table of the coefficients of the `pp` step. It is
  `valid`.
- `invalid/*.json`: each must be rejected as `invalid`; `unsupported/*.json`:
  each must be answered with `unsupported`. The last two words of
  `context.description` are the status and the reason code.
- `emitted/*.json`: what qassert writes for the OpenQASM files in
  `emitted/sources/` with `engine="zx"`. Every circuit in them carries its
  program text, the bytes of the source file. None of these claims has a
  derivation in version 1.2.

`python docs/examples/v1.3/generate.py` regenerates all of them byte for byte
(`tests/test_zx13.py` requires that). All valid files fit
`schemas/qucert-v1.3.schema.json`. A checker for 1.2 answers `unsupported`
for every file here but `invalid/number-and-unknown-rule` (which every
checker of every version answers with `invalid`, `malformed`: it does not
pass the reading of the file), and neither `valid` nor `invalid` for any
of the others:
`unsupported` (`feature`: `zx-pp`) for every file that lists `zx-pp` in
`requires`, and `unsupported` (`rewrite_rule`) for the three that do not
(`invalid/pp-missing-feature`, `unsupported/pp-in-version-1.2`,
`unsupported/unknown-rule`). A 1.1 checker answers `unsupported`
(`feature`) and a 1.0 checker `unsupported` (`unknown_member`) for all of
those.

| file | claim | rules used | steps | `pp` steps: entries, terms `T` | work `W` |
|---|---|---|---|---|---|
| `ccp-2pi-identity-pass` | a phase `2 pi` under two controls is the identity | `unfuse`, `pp`, `copy`, `id` | 14 | 7, 18 | 96 |
| `emitted/c3x-c3x-equiv-pass` | `c3x` equals `c3x`: the spider nest on four wires | `gf`, `unfuse`, `pp`, `copy`, `id` | 35 | 15, 64 | 427 |
| `emitted/c3z-other-target-equiv-pass` | `h c3x h` with the target on qubit 3 equals the same with the target on qubit 0 | `gf`, `unfuse`, `pp`, `copy`, `id` | 35 | 15, 64 | 431 |
| `emitted/grover5-diffusion-equiv-pass` | the diffusion step of Grover's search on 5 qubits, its `c4x` on qubit 4, equals the same with the `c4x` on qubit 0 and the gates in another order | `gf`, `unfuse`, `pp`, `copy`, `id` | 78 | 31, 210 | 1349 |

| rejected file | why | result |
|---|---|---|
| `invalid/pp-not-constant` | the hand-written example with the new phase `pi/2` for one leaf: the coefficient of spider 6 is `7/2` | `invalid` (`rewrite_step`) |
| `invalid/pp-cz-vs-identity` | a `cz` against nothing: the coefficient of the pair of spiders is `-3` | `invalid` (`rewrite_step`) |
| `invalid/pp-t-vs-identity` | `t` against nothing: its phase, moved to a gadget, is set to 0; the coefficient is `1/4` | `invalid` (`rewrite_step`) |
| `invalid/pp-not-a-leaf` | an entry names a wire spider | `invalid` (`rewrite_step`) |
| `invalid/pp-two-hubs-joined` | two spiders that are each other's leaf and hub, both named: the step would make the pair the number 0. Without the clause of (A) on joined hubs the step would pass: the polynomial test asks nothing of it (section 40.2) | `invalid` (`rewrite_step`) |
| `invalid/pp-unsorted` | the entries are not in ascending order | `invalid` (`malformed`) |
| `invalid/pp-not-lowest-terms` | an entry `[9, 2, 1]` | `invalid` (`malformed`) |
| `invalid/pp-phase-out-of-range` | an entry `[9, 2, 0]` | `invalid` (`malformed`) |
| `invalid/pp-missing-feature` | a `pp` step, and `requires` without `zx-pp` | `invalid` (`malformed`) |
| `invalid/pp-feature-without-step` | `zx-pp` in `requires`, and no `pp` step | `invalid` (`malformed`) |
| `invalid/number-and-unknown-rule` | the vertex number `2^53` in an entry, and a step of an unknown rule: a number that is not a JSON number of section 2 is refused when the file is read, before the rule names (sections 16.1, 46) | `invalid` (`malformed`) |
| `unsupported/pp-in-version-1.2` | the hand-written example as a 1.2 file | `unsupported` (`rewrite_rule`) |
| `unsupported/pp-feature-in-version-1.2` | the same with `zx-pp` in `requires` | `unsupported` (`feature`) |
| `unsupported/unknown-rule` | a step of a rule that 1.3 does not have | `unsupported` (`rewrite_rule`) |
