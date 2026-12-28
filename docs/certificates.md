# Proof certificates (`qucert` format, versions 1.0 to 1.3)

A *certificate* is a JSON file that lets a small program re-verify a verdict
that qassert reported, without running or trusting qassert, Qiskit or numpy. This document is the format and the verification
procedure. It is meant to be precise enough to write a checker from, and
independent checkers written from it must accept exactly the same
certificates.

- qassert writes certificates (`--certificate PATH`, `certificate=`; sections
  13, 24 and 35 say what it emits).
- [`qucert`](https://github.com/cB-Sigma/qucert), a separate package, checks
  them (`pip install qucert`, `qucert check proof.json`): pure Python,
  standard library only. Everything it needs is integer arithmetic, JSON and
  SHA-256.
- Small hand-checked examples are in [`docs/examples/`](examples/) (1.0),
  [`docs/examples/v1.1/`](examples/v1.1/),
  [`docs/examples/v1.2/`](examples/v1.2/) and
  [`docs/examples/v1.3/`](examples/v1.3/), JSON Schemas for the structure in
  [`schemas/qucert-v1.schema.json`](../schemas/qucert-v1.schema.json) (1.0),
  [`schemas/qucert-v1.1.schema.json`](../schemas/qucert-v1.1.schema.json)
  (1.0 and 1.1),
  [`schemas/qucert-v1.2.schema.json`](../schemas/qucert-v1.2.schema.json)
  (1.0 to 1.2) and
  [`schemas/qucert-v1.3.schema.json`](../schemas/qucert-v1.3.schema.json)
  (1.0 to 1.3). Where a schema and this text differ, this text is right.

**Versions.** Part I (sections 1 to 15) is version 1.0: Clifford+T circuits
with angles `pi*m/2^k`, re-simulated exactly, up to 14 qubits. Part II
(sections 16 to 28) is version 1.1, which only adds: angles of any value,
Clifford circuits and CNOT+phase circuits of any width, and the text of the
source program, from which a checker derives the gate list itself. A 1.0
certificate is a valid 1.1 input and means what it meant; a 1.0 checker
answers `unsupported`, never `valid` or `invalid`, for a file that uses
anything of part II (16.1). Part III (sections 29 to 38) is version 1.2,
which adds one evidence type: `zx-rewrite`, an exact equivalence up to a
global phase proven by a sequence of rewrite steps of the ZX calculus that
the checker replays, for circuits of any gates and any width. Files of
versions 1.0 and 1.1 are valid 1.2 inputs and mean what they meant; a 1.0 or
1.1 checker answers `unsupported` for a file that uses part III (29.1). Part
IV (sections 39 to 46) is version 1.3, which adds one rewrite rule to that
evidence type: `pp`, which gives the phase gadgets of a diagram other phases
with the same phase polynomial, and with it the proofs that need an identity
between gadgets on different sets (a gate with three or more controls
against itself is the smallest). Files of versions 1.0 to 1.2 are valid 1.3
inputs and mean what they meant; a checker for an older version answers
`unsupported` for a file that uses part IV (39.1).

The words MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119.

Contents: 1 what is certified · 2 file format · 3 numbers · 4 circuits ·
5 angles read from floats · 6 the ring · 7 exact inequalities · 8 claims and
their verification · 9 the float circuit · 10 checker results · 11 limits and
hostile input · 12 versions and extensions · 13 emitting from qassert ·
14 examples · 15 rationale. Part II: 16 the 1.1 file · 17 results ·
18 `interval` · 19 `symbolic` · 20 `stabilizer-tableau` ·
21 `phase-polynomial` · 22 the source text · 23 limits and work ·
24 emitting 1.1 · 25 examples · 26 rewrite proofs (now part III) ·
27 rationale · 28 clarifications within 1.1. Part III: 29 the 1.2 file ·
30 diagrams · 31 the translation · 32 the rules · 33 evidence `zx-rewrite` ·
34 limits and work · 35 emitting 1.2 · 36 examples · 37 rationale ·
38 clarifications within 1.2. Part IV: 39 the 1.3 file · 40 the rule `pp` ·
41 the check · 42 limits and work · 43 emitting 1.3 · 44 examples ·
45 rationale · 46 clarifications within 1.3.

# Part I: version 1.0

## 1. What is certified

A certificate contains one or two *interpreted circuits* (gate lists over a
fixed, closed vocabulary, every angle an exact `pi*m/2^k`) and one *claim*
about them, for example "the state this circuit prepares from |0...0> is
within trace distance `atol` of this vector". A checker answers `valid` only
if the claim is a mathematical truth about the circuits **in the file**.

Three statements are involved. They are kept apart on purpose.

| | statement | who establishes it |
|---|---|---|
| S1 | The claim holds for the interpreted circuits `E` in the certificate. | The checker, by exact arithmetic. This is the proof. |
| S2 | Each angle of `E` that came from a float is that float read under the stated rule, and the *float circuit* `F` (same gates, the floats as angles) differs from `E` by at most `delta` in operator norm. With `scope: "float"`, the claim holds for `F` too. | The checker, with rational arithmetic and bounds on pi (sections 5 and 9). |
| S3 | `F` is the user's circuit: gate definitions expanded, final measurements stripped, transpiler layout undone, idle qubits dropped as qassert describes. | **Not checked by a 1.0 checker.** The certificate binds itself to the source by SHA-256 (`source`), so the lowering can be audited or redone independently, but `valid` says nothing about it. (Version 1.1: a circuit can carry its program text, and the checker does the lowering itself, section 22.) |

So `valid` means: *the gate lists in this file satisfy (or violate) the
criterion at this tolerance*; with scope `float`, also when the angles are the
floats rather than the exact values. It does not mean that Qiskit's definition
of some library gate is what the certificate's gate list says, or that a
layout was undone correctly. Whoever relies on a certificate for a source file
either trusts qassert's lowering (a few hundred lines that do no arithmetic) or
compares the gate list with the source. The gate list is deliberately plain
enough to read.

What a checker trusts: its own code, its language's integer arithmetic, JSON
parser and SHA-256. It MUST NOT trust any number in the certificate. Supplied
evidence (a phase, a witness state) only tells the checker *what to compute*;
a wrong hint makes the certificate invalid, never a wrong `valid`.

## 2. File format

A certificate is one JSON object (RFC 8259), UTF-8, no byte-order mark.

```json
{
  "qucert_version": "1.0",
  "generator": {"name": "qassert", "version": "0.6.0"},
  "angle_rule": {"name": "ulp8-grid20", "max_k": 10},
  "ring_order": 8,
  "circuits": {"circuit": {"num_qubits": 2, "gates": [], "sha256": "..."}},
  "claim": {"type": "state", "...": "..."},
  "evidence": {"type": "recompute"},
  "context": {},
  "sha256": "..."
}
```

| member | required | meaning |
|---|---|---|
| `qucert_version` | yes | `"1.<minor>"`. This document is `1.0`. |
| `generator` | no | `{"name", "version"}`, strings. Information only. |
| `angle_rule` | yes | `{"name": "ulp8-grid20", "max_k": K}`, `0 <= K <= 24`: the rule under which floats were read (section 5). |
| `ring_order` | yes | The ring order `N` (section 6). It MUST equal the value the checker derives from the circuits. |
| `circuits` | yes | Object with one or two members; the keys are names (`[a-z][a-z0-9_]{0,31}`) that the claim refers to. Every circuit MUST be referred to by the claim, each at most once. |
| `claim` | yes | What is asserted (section 8). |
| `evidence` | yes | What the checker needs besides the claim (section 8). |
| `context` | no | Any JSON object. Ignored by the checker (apart from the rules of this section and of section 11). qassert puts the original call there: check name, arguments, layout, measurement map, the float `atol`, finding codes. |
| `sha256` | yes | Lower-case hex SHA-256 of the canonical form of the certificate without this member. |

General rules, for the whole file including `context`:

- An object MUST NOT contain the same key twice.
- Every number MUST be an integer written without fraction or exponent, and
  `-(2^53) < v < 2^53`. Larger integers are strings (section 3). No floats,
  no `NaN`: a float value is written as its bit pattern (section 5).
- Object keys are ASCII.
- A member this document does not define (outside `context` and `generator`)
  makes the certificate `unsupported` (section 12).

**Canonical form** of a JSON value: RFC 8785 (JCS). Under the rules above
that is: no whitespace, object members sorted by key (byte order), integers in
plain decimal, strings with the minimal JSON escapes (`\"`, `\\`, `\b`, `\f`,
`\n`, `\r`, `\t`, `\u00xx` lower-case for other control characters, everything
else literal UTF-8). In Python:
`json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")`.
A certificate file itself need not be in canonical form (the examples are
indented); hashes are always taken over the canonical form of the parsed
value.

**Hashes.** `sha256` (top level) covers everything, including `context`. Each
circuit has its own `sha256` over the canonical form of
`{"gates": ..., "num_qubits": ...}` (not `source`): it identifies the
interpreted circuit independently of the claim, so two certificates about the
same circuit can be matched. The checker MUST recompute both and reject a
mismatch. The hashes detect damage and bind results to files; they are not
signatures and prove nothing about who wrote the certificate.

## 3. Numbers

- **Integer**: a JSON integer `v` with `|v| < 2^53`, or, for `|v| >= 2^53`
  only, a string matching `-?[1-9][0-9]*`. Exactly one form is allowed for a
  given value, so the canonical form is unique. Strings are at most 5000
  characters. Members described as "small integer" (qubit indices, `k`,
  exponents, counts) are always JSON integers.
- **Rational**: `[num, den]`, two Integers, `den > 0`, `gcd(|num|, den) = 1`
  (`0` is `[0, 1]`).
- **`atol`** is a Rational `>= 0`. qassert's `atol` is a double, and a double
  is a binary rational: `1e-6` is
  `[4722366482869645, "4722366482869645213696"]`. The claim is about that
  number exactly.
- **Float64**: 16 lower-case hex digits, the IEEE 754 binary64 bit pattern,
  most significant first (`struct.pack(">d", x).hex()`). `pi/4` as computed by
  `math.pi / 4` is `"3fe921fb54442d18"`. Its value is the rational
  `(-1)^s * f * 2^(e - 1075)` with `f` the 52 fraction bits plus `2^52` for a
  biased exponent `e >= 1`, and `(-1)^s * f * 2^(-1074)` for `e = 0`.
  `e = 2047` (infinity, NaN) is malformed.

## 4. Circuits

```json
{
  "num_qubits": 3,
  "gates": [
    {"g": "h", "q": [0]},
    {"g": "x", "q": [1], "c": [[0, 1]]},
    {"g": "rz", "q": [2], "a": [[1, 2, "3fe921fb54442d18"]]},
    {"g": "gphase", "q": [], "a": [[1, 3]]}
  ],
  "sha256": "...",
  "source": {"format": "openqasm2", "sha256": "...", "size": 211}
}
```

| member | meaning |
|---|---|
| `num_qubits` | Number of wires `n`, `0 <= n <= 64`. |
| `gates` | The gates in the order they are applied. |
| `sha256` | See section 2. |
| `source` | Optional. `format` (a string such as `openqasm2`, `openqasm3`, `qpy`; information), `sha256` of the source bytes, `size` in bytes, optional `name`. A checker that is given the source file verifies hash and size (`invalid`, `source_mismatch`, if they differ) and reports whether it did. |

**Conventions (Qiskit's).** A basis state is an integer `x`, `0 <= x < 2^n`;
bit `q` of `x` (value `2^q`) is the value of qubit `q`. Vectors are indexed by
`x`. A circuit starts in `|0...0>` (`x = 0`) unless a claim says otherwise.
A gate's matrix `M` acts on its target qubits `q = [q_0, q_1, ...]`: row and
column index bit `j` belongs to `q_j`.

**A gate** is an object:

| member | meaning |
|---|---|
| `g` | Name, from the table below. An unknown name is `unsupported`. |
| `q` | Target qubits: distinct, `0 <= q < n`, as many as the table says. |
| `c` | Optional controls, `[[qubit, value], ...]`, `value` 0 or 1, sorted by qubit, distinct from each other and from `q`. The member MUST be absent when there is no control. |
| `a` | Angles, as many as the table says, in its order. The member MUST be absent for a gate without angles. |

*Controls.* The gate acts as `M` on the targets for the basis states in which
every control qubit has its `value`, and as the identity on all others.
`value` 0 is an "open" control. There is no separate `cx`, `ccx`, `cz`,
`cswap`, `mcphase`: they are `x`, `z`, `swap`, `p` with controls. One
mechanism covers every controlled gate, including the controlled global phases
that expanding a definition under a control produces.

*Angles.* An angle is `[m, k]` or `[m, k, f]`: the exact angle
`theta = pi * m / 2^k`, with `m` an Integer of at most 64 bits, `k` a small
integer, `0 <= k <= 24`, in lowest terms (`m` odd, or `k = 0`). The optional
`f` is the Float64 the angle was read from (section 5). Angles are **not**
reduced modulo `2 pi`: `rz(2 pi) = -1`.

**Vocabulary** (`qucert-gates-1`). `i` is the imaginary unit; `c = cos(theta/2)`,
`s = sin(theta/2)`; rows are written top to bottom, `diag` is a diagonal
matrix.

| `g` | targets | angles | matrix |
|---|---|---|---|
| `x` | 1 | | `[[0, 1], [1, 0]]` |
| `y` | 1 | | `[[0, -i], [i, 0]]` |
| `z` | 1 | | `diag(1, -1)` |
| `h` | 1 | | `[[1, 1], [1, -1]] / sqrt(2)` |
| `s` | 1 | | `diag(1, i)` |
| `sdg` | 1 | | `diag(1, -i)` |
| `t` | 1 | | `diag(1, e^(i pi/4))` |
| `tdg` | 1 | | `diag(1, e^(-i pi/4))` |
| `sx` | 1 | | `[[1+i, 1-i], [1-i, 1+i]] / 2` |
| `sxdg` | 1 | | `[[1-i, 1+i], [1+i, 1-i]] / 2` |
| `swap` | 2 | | exchanges `|01>` and `|10>` |
| `iswap` | 2 | | `|01> -> i|10>`, `|10> -> i|01>`, `|00>` and `|11>` unchanged |
| `p` | 1 | `lambda` (full) | `diag(1, e^(i lambda))` |
| `rz` | 1 | `theta` (half) | `diag(e^(-i theta/2), e^(i theta/2))` |
| `rx` | 1 | `theta` (half) | `[[c, -i s], [-i s, c]]` |
| `ry` | 1 | `theta` (half) | `[[c, -s], [s, c]]` |
| `rzz` | 2 | `theta` (half) | `diag(e^(-i theta/2), e^(i theta/2), e^(i theta/2), e^(-i theta/2))` |
| `r` | 1 | `theta` (half), `phi` (full) | `[[c, -i e^(-i phi) s], [-i e^(i phi) s, c]]` |
| `u` | 1 | `theta` (half), `phi` (full), `lambda` (full) | `[[c, -e^(i lambda) s], [e^(i phi) s, e^(i (phi + lambda)) c]]` |
| `gphase` | 0 | `gamma` (full) | the 1x1 matrix `[e^(i gamma)]` |

`gphase` has `q = []` and multiplies by `e^(i gamma)` every amplitude whose
basis state satisfies the controls (all of them when there are none). The
global phase of a circuit is a final `gphase` gate; there is no separate
member for it. All two-qubit matrices in the table are symmetric under
exchanging their qubits.

"Full" and "half" say how the angle enters, which fixes the roots of unity
needed (section 6). A checker implements exactly this table and needs no gate
definitions: the generator emits everything else already expanded.

## 5. Angles read from floats

Qiskit stores angles as doubles, and no non-zero double is a rational
multiple of pi. qassert reads a double `x` as `pi*m/2^k` under one rule,
`ulp8-grid20`, and declines the circuit otherwise. The certificate records
the double next to the angle it was read as, and the checker re-verifies the
reading. An angle without `f` was not read from a float (the `pi/4` of a `t`
that had to be written as `p`, the `pi/2` of a `u2`); it is exact in `E` and
in `F`.

Constants. `PI_LO = P / 10^150` and `PI_HI = (P + 1) / 10^150` with

```
P = 3141592653589793238462643383279502884197169399375105820974944592307816406286
    208998628034825342117067982148086513282306647093844609550582231725359408128
```

(151 digits: pi truncated to 150 decimals), so `PI_LO < pi < PI_HI`.
`ulp(y)` for a double `y` with biased exponent `e` is `2^(e - 1075)` for
`1 <= e <= 2046` and `2^(-1074)` for `e = 0` (Python's `math.ulp`).

For an angle `[m, k, f]` with `X` the rational value of `f` and
`K = angle_rule.max_k`, the checker MUST verify, in rational arithmetic:

1. `k <= K`.
2. If `X = 0` (either sign of zero): `m = 0`. Nothing else is checked, and the
   angle's shift (below) is 0.
3. Otherwise, with `tol = 8 * ulp(|X|)` for a gate other than `gphase`, and
   `tol = 8 * ulp(max(|X|, 2 pi))` for `gphase`, where `2 pi` is the double
   `401921fb54442d18` (so `tol >= 2^-47`, about `7.1e-15`):
   - `PI_LO / 2^K >= 2^20 * tol` (the tolerance is negligible against the
     grid spacing; this excludes huge angles, `|x| >= 2^21` at `K = 10`);
   - `shift <= tol`, where
     `shift = max(|X - PI_LO * m / 2^k|, |X - PI_HI * m / 2^k|)`;
   - `m != 0`, unless the gate is `gphase`. A non-zero rotation or phase angle
     is never read as 0; a global phase within `tol` of 0 is (Qiskit keeps
     global phases modulo `2 pi` in floating point and leaves residues like
     `4e-16`).

A failure is `invalid` with reason `angle_rule`. `shift` is a rational upper
bound on `|x - pi*m/2^k|`; the sum of the shifts of a circuit is its *shift
bound* `delta` (section 9), which the checker reports. Under these conditions
`m / 2^k` is the unique nearest grid point, so the reading is not a choice.

The rule is a *reading convention*: it says the certificate's exact angles
are what a person who typed `pi/4` meant. The `max_k` in the file is the one
the generator used, the checker reports it, and nothing rigorous depends on
it: the rigorous link from `E` to the float circuit is `delta` alone.

## 6. The ring

All amplitudes are in `R_N = Z[1/2][zeta_N]`, `zeta_N = e^(2 pi i / N)`, `N`
a power of two, `N >= 8`. With `d = N/2`: `zeta^d = -1`, and
`1, zeta, ..., zeta^(d-1)` is a basis of `Q(zeta_N)` over `Q`. An element is
`2^-e * sum_{j<d} c_j zeta^j` with integers `c_j`; for a fixed `e` the vector
`c` is unique, so equality is equality of integer vectors.

- multiplication by `zeta^j` is a negacyclic shift of `c` (`zeta^d = -1`);
- products are polynomial products modulo `zeta^d + 1`;
- conjugation: `conj(zeta^j) = -zeta^(d-j)` for `0 < j < d`;
- an element is real iff `c_j = -c_(d-j)` for `0 < j < d` (so `c_(d/2) = 0`);
  its value is then `(c_0 + sum_{0<j<d} c_j cos(2 pi j / N)) / 2^e`.

**Gate entries.** For `theta = pi * m / 2^k`:

- full: `e^(i theta) = zeta_N^(m N / 2^(k+1))`;
- half: `e^(+-i theta/2) = zeta_N^(+-a)` with `a = m N / 2^(k+2)`,
  `cos(theta/2) = (zeta^a + zeta^-a) / 2`,
  `sin(theta/2) = (zeta^(a - N/4) + zeta^(N/4 - a)) / 2`;
- `i = zeta^(N/4)`, `1/sqrt(2) = (zeta^(N/8) - zeta^(3N/8)) / 2`.

**Ring order.** `N` is the smallest power of two such that every exponent
above is an integer: `N = max(8, 2^(k+1) for every full angle with m != 0,
2^(k+2) for every half angle with m != 0)`, over all circuits of the
certificate. `ring_order` MUST equal it (`invalid`, `ring_order`, otherwise).
One fixed `N` per certificate makes ring elements written in the file
(targets, the phase evidence) unambiguous.

**Encodings.**

- *Ring element* (integer coefficients): the list of its non-zero terms
  `[[j, c_j], ...]`, `0 <= j < d` strictly increasing, `c_j` a non-zero
  Integer. Zero is `[]`, one is `[[0, 1]]`, `i` is `[[N/4, 1]]`.
- *Ring array*: `{"exponent": e, "elements": [element, ...]}`: entry `x` is
  `2^-e` times `elements[x]`. Canonical: `0 <= e <= 2^20`, and if `e > 0` at
  least one coefficient is odd.

`(|00> + |11>)/sqrt(2)` in `R_8` is
`{"exponent": 1, "elements": [[[1, 1], [3, -1]], [], [], [[1, 1], [3, -1]]]}`.

**Simulation.** Applying the gates of section 4 to an integer array (with a
running exponent) is exact. How a checker stores states is its business; the
result is a well-defined element of `R_N^(2^n)`.

**Fact used below.** An element `x` of `R_N` of modulus 1 is a power of
`zeta_N`. Proof: `conj(x)` is in `R_N` and `x conj(x) = 1`, so `x` is a unit
of `Z[1/2][zeta]`, hence `x = u (1 - zeta)^r` with `u` a unit of `Z[zeta]` and
`r` an integer, because 2 is totally ramified in `Q(zeta_N)`: `1 - zeta`
generates the only prime above 2. That prime is its own complex conjugate
(`1 - zeta^-1 = -zeta^-1 (1 - zeta)`), so `x conj(x) = 1` makes
`(1 - zeta)^(2r)` a unit of `Z[zeta]`, which forces `r = 0`: `x` is an
algebraic integer. Every conjugate `s(x)` of `x` has modulus 1 as well,
because the Galois group of `Q(zeta_N)` is abelian, so every automorphism `s`
commutes with complex conjugation: `s(x) conj(s(x)) = s(x conj(x)) = 1`. By
Kronecker's theorem an algebraic integer all of whose conjugates have modulus
1 is a root of unity, and the roots of unity of `Q(zeta_N)` are the powers of
`zeta_N`. (Both special properties are needed: `(3 + 4i)/5` has modulus 1 and
is no root of unity, but its denominator is 5, which splits in `Q(i)` into two
primes exchanged by conjugation; with denominators that are powers of 2 this
cannot happen.) So if two unitaries with entries in `R_N` are proportional,
`U_b = c U_a`, the factor is `zeta_N^j` for one `j` in `0..N-1`: `c` has
modulus 1 and lies in `R_N` (it is `sum_x U_b[y, x] conj(U_a[y, x])` for any
row `y`). The same holds row by row for `U_b = D U_a` with `D` diagonal. The
pass tests of section 8.2 are therefore complete as well as sound: whenever
the two unitaries are exactly proportional, some `j` passes.

## 7. Exact inequalities

Every decision in section 8 is one of:

- equality of ring elements (integer comparison), or
- the sign of a real element of `Q(zeta_N)`: an integer coefficient vector
  `c` (real in the sense of section 6) over a positive integer denominator.
  Rationals such as `atol^2` are brought over a common denominator first; only
  the sign of `v = c_0 + sum_{0<j<d} c_j cos(2 pi j / N)` is needed.

**Sign of `v`.** If all `c_j` are 0, the sign is 0. If only `c_0` is non-zero,
it is the sign of `c_0`. Otherwise `v != 0` (the basis is a basis), and the
sign is found by enclosing `v` in an interval that excludes 0. Any method that
returns the true sign is conformant. The reference method:

1. For a precision `p` (start at 128 bits), compute integers
   `lo_j <= 2^p cos(2 pi j / N) <= hi_j` by bisection from `cos 0 = 1`,
   `cos(pi/2) = 0`, `cos(pi) = -1`:
   `cos((a+b)/2) = (cos a + cos b) / (2 cos((b-a)/2))`, with
   `cos(pi/2^(l+1)) = sqrt((1 + cos(pi/2^l)) / 2)` from integer square roots,
   every operation rounded outwards.
2. `low = sum of c_j * (lo_j if c_j > 0 else hi_j)`, `high` likewise with the
   roles exchanged (plus `c_0 * 2^p` in both).
3. `low > 0`: positive. `high < 0`: negative. Otherwise double `p` and repeat.

*Termination.* For `v != 0` with `B = sum |c_j|`: the product of the `d`
conjugates of `v` is a non-zero integer and each is at most `B` in modulus, so
`|v| >= B^-(d-1)`. Cosine enclosures of width `w` give an interval of width at
most `B w`, which decides the sign once `B w < B^-(d-1)`: about
`d * log2(B)` bits always suffice. A checker MUST give up at some precision
cap (at least `2^17` bits) with `unsupported` (`resource_limit`), never with a
guess.

**Square roots.** The only irrational quantity outside the ring is the norm
`sqrt(T)` of a target given unnormalised (`T = ||t||^2`, e.g. 3 for a W state
with integer amplitudes). `L * sqrt(T) <= S` with `L`, `T > 0`, `S` real
elements is decided by signs: if `L <= 0`: true when `S >= 0`, else
`L^2 T >= S^2`; if `L > 0`: false when `S <= 0`, else `L^2 T <= S^2`.
Everything else is compared in squared form, as section 8 writes it.

## 8. Claims and their verification

Common members of `claim`:

| member | meaning |
|---|---|
| `type` | `"state"` or `"equivalence"`. Anything else: `unsupported`. |
| `verdict` | `"pass"` (the criterion holds) or `"fail"` (it is violated). |
| `scope` | `"interpreted"`: the claim is about the circuits as written, `E`. `"float"`: about `E` and about the float circuits `F` (section 9). |
| `atol` | Rational `>= 0`. |

The checker computes a threshold `tau` from `atol`:

- scope `interpreted`: `tau = atol`;
- scope `float`: `tau = atol - delta` for a pass claim, `tau = atol + delta`
  for a fail claim, `delta` as defined in section 9 (a non-negative rational).

Each claim below has a *pass test* and a *fail test* at `tau`. A pass claim is
`valid` iff the pass test holds; a fail claim is `valid` iff the fail test
holds. **Every pass test is false when `tau < 0`.** Some criteria leave a gap
where neither test holds (they bound a distance they do not compute); a
certificate that falls into the gap is `invalid` (`not_proven`), and qassert
does not issue one there.

### 8.1 `state`

"The circuit prepares the target on the compared qubits, within `atol`."

```json
{
  "type": "state", "verdict": "pass", "scope": "interpreted",
  "atol": [4722366482869645, "4722366482869645213696"],
  "circuit": "circuit",
  "logical_qubits": 2,
  "qubits": [0, 1],
  "up_to_global_phase": true,
  "target": {"kind": "vector", "amplitudes": {"exponent": 1, "elements": ["..."]}}
}
```

| member | meaning |
|---|---|
| `circuit` | Name of the circuit, `n_w` wires. |
| `logical_qubits` | `n`, `0 <= n <= n_w`. Wires `0..n-1` are the logical qubits; wires `n..n_w-1` are ancillas that must end in `|0>`. |
| `qubits` | The compared qubits: `k >= 1` distinct logical qubits. Bit `j` of a target index is qubit `qubits[j]`. `k = n` compares the whole register (in the order given), `k < n` a reduced state. |
| `up_to_global_phase` | Boolean. MUST be `true` for a `probabilities` target and for `k < n`, where a phase means nothing. |
| `target` | One of the three kinds below. |

Targets:

- `{"kind": "vector", "amplitudes": <ring array of length 2^k>}`: the vector
  `t`, not necessarily normalised, not zero. The target state is
  `t / ||t||`.
- `{"kind": "circuit", "circuit": <name>, "logical_qubits": k}`: `t` is the
  state the named circuit prepares from `|0...0>`, restricted to indices
  below `2^k`. The circuit has at least `k` wires; every amplitude with an
  index `>= 2^k` (a target ancilla not in `|0>`) MUST be exactly zero, else
  neither test holds.
- `{"kind": "probabilities", "entries": [[x, <Rational>], ...]}`: outcome
  probabilities `q_x`, `x` strictly increasing, `0 <= x < 2^k`,
  `0 <= q_x <= 1`, summing to exactly 1; outcomes not listed have `q_x = 0`.

Evidence: `{"type": "recompute"}`. There is nothing to supply: the checker
simulates the circuit (and a target circuit) itself.

Verification. Let `psi` be the exact final state of the circuit from
`|0...0>`, and

- `leak2 = sum of |psi_x|^2 over x >= 2^n` (an ancilla is not 0),
- `a` = the part of `psi` with all ancillas 0 (`x < 2^n`), unnormalised,
  `W = ||a||^2`,
- `a[y, r]` = the amplitude of `a` whose compared qubits spell `y` (bit `j`
  of `y` on qubit `qubits[j]`) and whose other logical qubits spell `r`,
- `T = ||t||^2`, `<t|a> = sum_y conj(t_y) a[y]` (for `k = n`).

The criterion is `leak <= atol` **and** `D <= atol`, with `D` by case:

| case | distance `D` | pass test at `tau` | fail test at `tau` |
|---|---|---|---|
| vector or circuit target, `k = n`, phase ignored | `sqrt(W - |<t|a>|^2 / T)`: the distance from `a` to the line through `t`; the trace distance when `W = 1` | `(W - tau^2) T <= |<t|a>|^2` | the negation |
| vector or circuit target, `k = n`, `up_to_global_phase: false` | `||a - t/sqrt(T)||` | `(W + 1 - tau^2) sqrt(T) <= 2 Re<t|a>` (section 7) | the negation |
| `probabilities` | total variation `1/2 sum_y |p_y - q_y|`, `p_y = sum_r |a[y, r]|^2` | `sum_y |p_y - q_y| <= 2 tau` (each sign decided exactly, then the sum) | the negation |
| vector or circuit target, `k < n` | trace distance between the reduced state `rho` of `a` and the target; bounded through `F = <t|rho|t> / T`: `1 - F <= D <= sqrt(1 - F)` | `W = 1` exactly and `(1 - tau^2) T <= Fs` | `W = 1` exactly and `Fs < (1 - tau) T` |

with `Fs = F T = sum_r |sum_y conj(t_y) a[y, r]|^2`.

- pass test of the claim: `tau >= 0`, `leak2 <= tau^2`, and the pass test of
  the case;
- fail test of the claim: `leak2 > tau^2`, or the fail test of the case.

Cost: one exact state simulation of `n_w` wires (and one of the target
circuit), then `O(2^n d^2)` integer operations for norms and overlaps.

### 8.2 `equivalence`

"Circuits `a` and `b` implement the same unitary, within `atol`."

```json
{
  "type": "equivalence", "verdict": "pass", "scope": "interpreted",
  "atol": [3022314549036573, "302231454903657293676544"],
  "a": "a", "b": "b",
  "compare": "unitary",
  "up_to_global_phase": true
}
```

`a` and `b` name two different circuits of the same width `n`, with unitaries
`U_a`, `U_b`. Distances:

| `compare` | `up_to_global_phase` | distance |
|---|---|---|
| `unitary` | `true` | `min over real t of ||U_b - e^(it) U_a||` (operator norm) |
| `unitary` | `false` | `||U_b - U_a||` |
| `measured` | either | `min over diagonal unitaries D of ||U_b - D U_a||`: the circuits give the same outcome distribution on every input iff this is 0 |

**Pass**, `compare: "unitary"`. Evidence `{"type": "phase", "power": j}`,
`0 <= j < N`. Pass test: `tau >= 0`, and `U_b = zeta_N^j U_a` entry by entry
(the checker computes both unitaries; by the fact in section 6 no other
factor is possible), and, when `up_to_global_phase` is `false`, also
`|zeta^j - 1| <= tau`, decided as `2 - zeta^j - zeta^-j <= tau^2`. The
distance is then exactly 0, or `|zeta^j - 1|`.

**Pass**, `compare: "measured"`. Evidence
`{"type": "row_phases", "powers": [j_0, ..., j_(2^n - 1)]}`. Pass test:
`tau >= 0` and row `y` of `U_b` equals `zeta^(j_y)` times row `y` of `U_a`
for every output `y`. (`U_b = D U_a` with `D = diag(zeta^(j_y))`; again no
other diagonal is possible.)

Cost of a pass: `2 * 2^n` exact state simulations (one per column and
circuit; column by column needs only `O(2^n d)` memory). There is no shortcut:
equality of two unitaries is a statement about all `2^n` inputs, and a
checker that verified it on fewer would be trusting something. `j` saves the
checker a search, nothing more.

**Fail**, `compare: "unitary"`. Evidence
`{"type": "witness", "x": x, "y": y, "s": s}` with `0 <= x <= y < 2^n`,
`0 <= s <= 3`, and `s = 0` when `x = y`. The witness is the unit vector
`w = |x>` if `x = y`, else `w = (|x> + i^s |y>) / sqrt(2)`. The checker
computes `v = <U_a w | U_b w>` exactly by running both circuits on `w`
(start from the unnormalised `|x> + i^s |y>`, `i^s = zeta^(sN/4)`, and halve
the overlap). For every unit vector `w`,

- `min_t ||U_b - e^(it) U_a|| >= sqrt(2 - 2 |v|)`, and
- `||U_b - U_a|| >= sqrt(2 - 2 Re v)`.

Fail test, `up_to_global_phase: true`: `tau^2 < 2` and
`|v|^2 < (1 - tau^2/2)^2`. Fail test, `up_to_global_phase: false`:
`2 - 2 Re v > tau^2`. (When `U_b = zeta^j U_a` and the phase counts, any
basis state is a witness: `v = zeta^j`.)

Cost of a fail: two exact state simulations, `2^n` instead of `4^n`
amplitudes. This is where a witness pays: at 7 qubits the checker does 1/64
of the work the generator did.

**Fail**, `compare: "measured"`: no v1 form (qassert does not prove it either:
the distance needs a best-fit diagonal). A certificate that claims it is
malformed.

### 8.3 What has no certificate

A certificate exists only where qassert's exact decision procedure reached the
verdict. Not covered by v1: results of confidence `exact` (rounded float
targets, undecided criteria), a measurement-map mismatch (QA205: no state or
unitary is involved), `trace`, `cost`, dynamic circuits, and every other
engine.

## 9. The float circuit

**The question.** `proven` holds for `E`, the circuit with its angles read as
`pi*m/2^k`. The circuit the user wrote has the doubles. Its unitary differs
from `E`'s by a few units in the last place per angle, so a verdict could in
principle differ when `atol` is that close to the true distance. v1 settles
this as follows: the difference is bounded rigorously, the checker computes
the bound, and a certificate may claim the verdict for the float circuit as
well.

**Definitions.** For a circuit of the certificate, `F` is the same gate list
with every angle that has an `f` replaced by the real number `f` denotes
(angles without `f` unchanged). `U_F` is its unitary in exact real
arithmetic: the mathematical object a perfect simulator of the float circuit
would compute, not the output of any floating-point program. The circuit's
shift bound is

`delta_circuit = sum over all angles with f of shift` (section 5).

**Bound.** `||U_F - U_E|| <= delta_circuit` in operator norm. Per gate, with
`D` the angle differences: `p`, `gphase`: `|e^(iD) - 1| <= |D|`; `rz`, `rx`,
`ry`, `rzz`: `<= |D|/2`; `r = rz(phi) rx(theta) rz(-phi)`:
`<= |D_theta|/2 + |D_phi|`; `u = p(phi) ry(theta) p(lambda)`:
`<= |D_theta|/2 + |D_phi| + |D_lambda|`. Controls do not increase the norm of
a difference, and the differences add along a product of unitaries. (The
bound counts every angle with weight 1; that wastes a factor 2 on rotations
and keeps the rule to one line.)

**`delta` of a claim.**

- `state`: `delta = delta_circuit + 2 * delta_target`, `delta_target` the
  shift bound of a target circuit (0 for other targets);
- `equivalence`: `delta = delta_a + delta_b`.

**Why `tau = atol -+ delta` is right.** Every distance of section 8 moves by
at most `delta` when `E` is replaced by `F`:

- `leak`, `D` (phase ignored), `D` (with the phase): norms of the image of
  the state under a contraction, hence 1-Lipschitz in the state; the state
  moves by at most `delta_circuit`;
- total variation and the trace distance of a reduced state: at most the
  trace distance of the (sub-normalised) pure states, which is at most
  `||a_F - a_E||`;
- in the target: the normalised target moves by at most `2 delta_target`
  (projecting on the logical part and normalising), and each distance is
  1-Lipschitz in the normalised target;
- the three operator distances: by the triangle inequality, at most
  `delta_a + delta_b`.

So a pass test at `atol - delta` proves `distance_F <= atol`, and a fail test
at `atol + delta` proves `distance_F > atol`. With scope `float` the
certificate therefore proves the claim for `E` and for `F`.

**What this does and does not close.** It closes the gap between `E` and the
float circuit as a mathematical object. For an ordinary circuit `delta` is
about `1e-16` per angle against `atol >= 1e-8`, so scope `float` is the normal
case; it fails only when `atol` is within `delta` of the true distance, e.g.
`atol = 0` with any angle read from a float, and then the certificate has
scope `interpreted` and says so. It does not say what a floating-point
*engine* returns for `F`: that adds the engine's own rounding error, which no
certificate covers. And it does not touch S3 (the lowering).

A circuit with no `f` at all (Clifford+T written with named gates) has
`delta = 0`: `E = F`, and scope `float` costs nothing.

## 10. Checker results

A checker returns exactly one of:

| status | meaning | exit code |
|---|---|---|
| `valid` | The certificate is well formed and its claim is proven (S1; S2 as far as section 5 and the scope go). | 0 |
| `invalid` | The certificate is malformed, inconsistent, or its claim is not proven by the rules of this document. | 1 |
| `unsupported` | The checker cannot decide: a newer version or extension, or a resource limit. Says nothing about the claim. | 2 |

(Exit code 3: the checker could not run, e.g. the file cannot be read.)

Requirements:

- **Soundness.** `valid` MUST be returned only when every check in this
  document was carried out and held. A checker MUST NOT skip a check because
  a certificate "looks like qassert's".
- **Agreement.** Two conformant checkers MUST NOT return `valid` and `invalid`
  for the same certificate. One may return `unsupported` where the other
  decides (different limits).
- An internal error (an exception, an assertion) is `unsupported`, or a crash
  with exit code 3; never `valid`.

`invalid` reasons (a code and free text):

| code | when |
|---|---|
| `malformed` | Not JSON, duplicate key, a float, wrong type or range, a rule of sections 2-4, 6, 8 violated, a non-canonical number, angle or ring array. |
| `hash_mismatch` | A recomputed `sha256` differs. |
| `source_mismatch` | A source file was given and its hash or size differs. |
| `angle_rule` | An angle with `f` does not satisfy section 5. |
| `ring_order` | `ring_order` is not the derived `N`. |
| `not_proven` | Everything is well formed, and the test for the claimed verdict does not hold (including wrong evidence). |

`unsupported` reasons: `version`, `unknown_member`, `unknown_gate`,
`claim_type`, `evidence_type`, `target_kind`, `angle_rule_name`,
`resource_limit`.

Recommended order: parse; version; structure; hashes; circuits and angles;
ring order; claim. When a certificate is both malformed and beyond the
checker, either status is acceptable; the codes are for people.

A checker SHOULD print a report (JSON) with: status and reason; the claim
restated in words; `scope`; `ring_order`; `delta` and `tau`; `max_k` and the
number of angles read from floats; each circuit's `sha256`; whether a source
file was compared; and a reminder that the lowering from the source is not
part of what was checked.

## 11. Limits and hostile input

A certificate is untrusted input. A checker MUST bound its work before doing
it and MUST enforce at least these (the values are defaults; exceeding one is
`unsupported`, `resource_limit`, unless noted):

| what | default |
|---|---|
| file size | 64 MiB |
| JSON nesting depth | 32 (`malformed` beyond) |
| Integer string length | 5000 characters (`malformed` beyond) |
| gates per circuit | `2^20` |
| `num_qubits` | 64 (`malformed` beyond) |
| state simulation | `n <= 14`, `2^n d <= 2^22` and `2^n d^2 <= 2^26` |
| unitary (equivalence pass) | `n <= 7`, `4^n d <= 2^22` and `4^n d^2 <= 2^26` |
| sign precision | `2^17` bits |
| total work | `W <= 2^32` ring-coefficient operations, `W` as below |

In the two simulation rows `n` is the number of wires (`num_qubits`) of the
circuit simulated, ancillas included, not a claim's `logical_qubits`, and
`d = N/2` with `N` the certificate's `ring_order` (not the possibly smaller
ring an engine worked in, section 13). The state row applies to every state
simulation: the circuit of a `state` claim and its target circuit (each with
its own `n`), and both circuits of an equivalence with evidence `witness`. The
unitary row applies to the circuits of an equivalence with evidence `phase` or
`row_phases`. The width bounds (`n <= 14`, `n <= 7`) are limits in their own
right, in addition to the coefficient bounds.

The simulation limits are qassert's own: the hard width caps of its exact
engine (`MAX_STATE_QUBITS = 14`, `MAX_UNITARY_QUBITS = 7`, on the wires of the
circuit it simulates) and its ring limits (`MAX_COEFFICIENTS = 2^22` on
`entries * d`, `MAX_WORK = 2^26` on `entries * d^2`). Before emitting, qassert
checks the certificate it built against every row of this table except sign
precision (which is a property of a checker's sign procedure, section 7):
file size (of the file it writes), nesting depth, Integer length, gates per
circuit, `num_qubits`, both simulation rows with the certificate's `N`, and
`W`. It emits no certificate that exceeds one (section 13). So the defaults of
a checker are exactly the limits under which qassert issues.
A conformant checker MUST be able to check everything within the defaults, so
every certificate qassert can issue is checkable. A checker MAY offer options
to raise limits; it MUST NOT have one that skips a check.

**Total work.** `W` is the number of ring-coefficient operations the
simulations of a check are charged, a function of the certificate alone. One
exact simulation of a circuit with `g` gates on `n` wires is charged

    S(circuit) = (g + 1) * 2^n * d * 4

(every gate, and the final reduction, touches `2^n` amplitudes of `d`
coefficients). By claim:

| claim, evidence or target | `W` |
|---|---|
| `state`, target `vector` | `S(circuit) + V` |
| `state`, target `circuit` | `S(circuit) + S(target circuit)` |
| `state`, target `probabilities` | `S(circuit) + P` |
| `equivalence`, `phase` or `row_phases` | `2^n * (S(a) + S(b))`: two state simulations per column of the unitary, `n` the width of `a` and `b` |
| `equivalence`, `witness` | `S(a) + S(b)` |

`P` is the long-integer work on a `probabilities` target: its denominators
can be large, and nothing but the budget bounds the size of their common
denominator. With the entries
`q_1, ..., q_m` in the order listed, `b_i` the denominator of `q_i` (lowest
terms), `D_0 = 1`, `D_i = lcm(D_{i-1}, b_i)`, `D = D_m`, `bits(z)` the bit
length of an integer `z >= 1` (`bits(1) = 1`) and
`L(z) = floor(bits(z) / 64) + 1`:

    P = sum over i = 1..m of (floor((bits(D_{i-1}) + bits(b_i)) / 64) + 1)
        + m * L(D)
        + 2^k * d * L(D)

(the common denominator, the numerators over it, and one comparison per
outcome of the `k` compared qubits). `P` counts toward the budget like any
other work, and qassert's certificates respect the budget with it included.

`V` is the long-integer work on a `vector` target. Its coefficients are
Integers of up to 5000 digits, and the norm of the target and its overlap with
the state multiply `d^2` pairs of coefficients per amplitude; without a charge
a file of a few megabytes would cost hours under a `W` of a few hundred. With
`c` the largest absolute value of a coefficient of the target's elements,
`n` the claim's `logical_qubits` and `L` as above:

    V = 2^n * d^2 * (L(c)^2 - 1)

(a product of two `L`-word integers is charged `L^2`; the single-word part of
the work is in `S` and in the simulation limits). `V = 0` when every
coefficient is below `2^63` in absolute value, as for the `w` state and for
float amplitudes such as `0.5`; then `W = S(circuit)`. qassert computes `V`
like every other term before it emits.

A checker MUST NOT refuse a certificate for work when `W` is within its
budget, and MUST NOT return `valid` for a certificate whose `W` exceeds it:
that is `unsupported`, `resource_limit`, unless the check has found the
certificate `invalid` first. A checker may charge the terms of `W` as it goes,
each `S` before its simulation, `P` and `V` before the long-integer work they
stand for (a check that ends early has done less). The
default budget is `2^32`; qassert does not emit a certificate with
`W > 2^32`.

Further points:

- Sizes are checked before allocation: `2^n` is never computed for an
  unvalidated `n`; the ring order follows from `k <= 24` but is still subject
  to the simulation limits.
- Coefficients grow by up to about one bit per non-Clifford gate; arbitrary
  precision is required. `W` counts coefficient operations, not their length,
  so the budget bounds the time of a check only up to that length: after `g`
  gates a coefficient has at most about `g/64` machine words (`2^14` at the
  gate limit), and a circuit built to grow them (`h t h t ...`) costs
  correspondingly more per unit of `W` than an ordinary one. The check still
  terminates within `W * (1 + g/64)` word operations; a checker that needs a
  bound on wall-clock time sets one outside the check.
- Strings in `context` and `generator` are data. A checker never evaluates,
  imports, opens or fetches anything named in a certificate. `source` is
  compared only with a file the user passes explicitly.
- Standard-library JSON parsers accept `NaN`, floats and duplicate keys by
  default; a checker has to switch that off (Python: `parse_float`,
  `parse_constant`, `object_pairs_hook`).

## 12. Versions and extensions

- `qucert_version` is `"<major>.<minor>"`. A checker for major 1 processes any
  `1.x` file. A different major is `unsupported` (`version`).
- Minor versions only *add*: gate names, claim types, evidence types, target
  kinds, angle rules, optional members. They never change the meaning of
  anything defined here. A checker that meets something it does not know
  returns `unsupported` with the matching reason; it MUST NOT ignore it,
  because any unknown member may change what is claimed. `context` and
  `generator` are the only places for free-form data.
- The extension points are therefore: `claim.type`, `evidence.type`,
  `target.kind`, gate names, `angle_rule.name`.

The split between `claim` (what is asserted, in engine-independent terms) and
`evidence` (how a checker can convince itself) is what lets other proof
methods in without touching v1. Version 1.1 (part II) uses these extension
points for the first, part of the second and the last item of the list that
1.0 reserved for later minor versions:

- evidence `stabilizer-tableau` for `state` and `equivalence` claims about
  Clifford circuits: the checker runs a tableau simulation, polynomial in the
  width, so claims far beyond 14 qubits become checkable;
- evidence `zx-rewrite` / `gate-rewrite` for `equivalence`: a sequence of
  rule applications, each checked locally;
- evidence `decision-diagram` (a QCEC-style proof object);
- claim types for `measured` failures, for dynamic circuits (quantum
  instruments), and for bounded-error engines;
- a checkable link for S3: `source.format` profiles (a flat OpenQASM 2 subset)
  that a checker can parse and lower itself.

## 13. Emitting from qassert (informative)

qassert writes certificates with `--certificate PATH` (CLI), `certificate=`
(`assert_state`, `equiv`: `True`, a path, or a `qassert.certificate.Request`)
and `certificate: true` (MCP, returned inline). This section says what it
emits, and how it resolves the points where sections 1-12 leave a generator a
choice. Nothing here binds a checker.

- **When.** (Version 1.0; section 24 says when a 1.1 certificate is written
  instead.) Only when the final result has confidence `proven` and
  `details.exact.decision == "exact_arithmetic"`. The result then has
  `result.certificate` (the JSON value), `details.certificate = {"emitted":
  true, "sha256", "scope"}` and `details.exact.certificate = {"sha256",
  "scope"}`, each with `"path"` when the certificate was also written to a
  file (and, since qassert 0.3.0, `"source_text"` and, when some circuit has
  no program text, `"source_not_linked"`; section 24). Any other result has no
  certificate and
  `details.certificate = {"emitted": false, "reason": "..."}`. The CLI exits
  with code 4 when `--certificate` was given, the verdict is pass or fail and
  no file was written.
- **Limits.** The exact engine runs a state simulation on at most 14 wires
  and a unitary on at most 7, within `MAX_COEFFICIENTS` and `MAX_WORK` at the
  order of its own ring. The certificate's `N` can be larger (see *Ring
  order*), a target circuit or a column-by-column check adds work, and a long
  gate list can exceed the total-work budget, so `qassert.certificate` checks
  the finished certificate against the defaults of section 11 (`W <= 2^32`
  computed by the formula there, `certificate.estimated_work`). A proven
  result whose certificate would exceed one gets none:
  `details.certificate = {"emitted": false, "reason": "..."}` naming the
  limit, and exit code 4 from the CLI as above.
- **Lowering.** `_exactsim.compile_circuit` records, next to every matrix it
  builds, the gate in this vocabulary: the native name, the controls with
  their values and the `(m, k, float)` of each angle (`Program.lowered`). The
  certificate holds that list, so it is the circuit that was simulated.
  Mapping: `id` and barriers are dropped; `u1 -> p`; `u3 -> u`;
  `u2(phi, lambda) -> u` with first angle `[1, 1]` and no `f`; `CUGate` ->
  controlled `u` followed by `gphase(gamma)` under the same controls; the
  global phase of a definition -> `gphase` under the enclosing controls; the
  circuit's global phase -> a final `gphase`. Controls are sorted by qubit.
- **Angles and zeros.** Every angle that was a parameter of the Qiskit circuit
  carries its `f`, also one whose float is exactly zero (`[0, 0,
  "0000000000000000"]`; its shift is 0). A *global phase* of the circuit or of
  a definition whose float is exactly zero is not written at all. One whose
  float is not zero but was read as 0 is written as
  `gphase [0, 0, f]`: no matrix is applied for it, but `delta` has to count it.
  The `gamma` of a `CUGate` is a parameter and is always written, also when
  it is zero: the controlled `gphase` is part of what the OpenQASM 2
  statement `cu` lowers to (22.3, 28).
  The `gamma` of a `CUGate` and the angle of a `GlobalPhaseGate` instruction
  are written as `gphase` although qassert read them under the stricter
  tolerance of a gate angle (`8 ulp` of the angle itself, never read as 0); a
  checker applies the `gphase` tolerance of section 5, which every such angle
  meets.
- **`assert_state`.** Wires: the logical qubits first, then the simulated
  ancillas (the order `decide_state` uses); `qubits` is the list of compared
  qubits. Named targets and target circuits become a `circuit` target, the
  circuit named `target` (the `w` state on more than two qubits a `vector`
  with integer amplitudes); an exact float statevector becomes a `vector`
  (its entries are dyadic Gaussian rationals: coefficients at `j = 0` and
  `j = N/4`); an exact probability dict becomes `probabilities`, outcomes of
  probability 0 left out. A subset or a probability target with
  `up_to_global_phase=False` is emitted with `true`.
- **`equiv`.** The two circuits are emitted after the common frame was built
  (measurements stripped, layouts undone, padding, idle qubits dropped); what
  was done goes into `context.lowering`, including which original qubit each
  wire is. `phase.power` is read off the first non-zero entry of `U_a`;
  `row_phases.powers` off the first non-zero entry of each row; the witness is
  the `(x, y, s)` of `_exactcheck._witness`, normalised to `x <= y`
  (`(y, x, s)` becomes `(x, y, (4 - s) % 4)`). A strict fail of proportional
  unitaries uses the witness `x = y = 0`. A strict fail of unitaries that are
  not proportional uses the witness of the phase-free bound: qassert proves
  `|v| < 1 - atol^2/2`, which implies the fail test `2 - 2 Re v > tau^2` of
  section 8.2.
- **Ring order.** The exact engine works in the smallest ring that holds the
  *entries* of its gate matrices, which can be smaller than the `N` of section
  6 (`u(0, pi/8, -pi/8)` has entries in `R_8`, and `N = 16`). Powers of `zeta`
  in the evidence and positions in a `vector` target are always those of the
  certificate's `ring_order`, converted from the engine's ring.
- **Scope.** qassert computes `delta` as in section 9 and decides its exact
  criterion at `atol - delta` (pass) or `atol + delta` (fail) as well. If that
  holds the certificate has scope `float`, else `interpreted`. The result
  reports it for every `proven` verdict, with or without a certificate:
  `details.exact.float_circuit = {"shift_bound": "3.062e-17",
  "angles_from_floats": 1, "decided_at": "atol - shift_bound", "holds": true}`
  (`shift_bound` is a decimal upper bound of `delta`, written as text because
  result JSON rounds floats to 10 places; a `reason` is added when `holds` is
  false). The verdict and the confidence `proven` keep their meaning (they
  are about the circuit as read); the field says whether the same verdict is
  proven for the float circuit. With no angle read from a float `delta = 0`
  and the scope is `float`.
- **Source.** `circuits.<name>.source` is written by the callers that read the
  circuit themselves: the CLI (the bytes of the file; for program text on the
  command line or stdin, the text in UTF-8; `name` is the file's base name;
  `format` is `openqasm2`, `openqasm3` or `python`) and the MCP server (the
  program text). For a file with includes, and for a Python file, the hash
  covers that one file. A `QuantumCircuit` passed to the Python API has no
  source unless the caller supplies one (`Request(sources=...)`).
- **Context.** `tool`, `arguments` (compared qubits, `up_to_global_phase` and
  `compare` as given, a description of the target), `atol` as `{"float64":
  bit pattern, "repr": text}`, `lowering` (layout, stripped measurements,
  measurement maps, padding, dropped idle qubits, ancilla wires), `engine`,
  the result's `summary` and `finding_codes`, and a reminder that S3 is not
  checked. Floats appear only as text or bit patterns.
- **File.** UTF-8, indented, one gate per line, a final newline; the same
  input gives the same bytes. It is not the canonical form (section 2 does not
  require that); the hashes are over the canonical form. The file is written
  to a temporary name in the same directory and then moved into place, so
  `PATH` holds a complete certificate or is untouched. When no certificate is
  written, a file that already exists at `PATH` is left as it was; the CLI
  says so on stderr, since it is not a certificate of that run.
- **Self-check.** qassert does not run a checker on what it writes and call
  that verification; the point is the independent one. Its tests validate the
  structure (schema, hashes, canonical numbers, ring order) only.

## 14. Examples

[`docs/examples/`](examples/) (indented for reading; hashes are over the
canonical form). Each was verified by hand as below and with a throwaway
checker written from this document. They are written by hand, not by qassert;
[`docs/examples/emitted/`](examples/emitted/) has the certificates qassert
itself emits for the same claims, with the source circuits and a script that
regenerates them (its README lists the differences, none of them normative).

| file | claim | by hand |
|---|---|---|
| `bell-state-pass.json` | `h(0); cx(0,1)` prepares `(|00> + |11>)/sqrt(2)` | `psi = t`, `W = T = 1`, `<t|a> = 1`: `(1 - tau^2) * 1 <= 1`. |
| `bell-probabilities-pass.json` | same circuit, outcomes `{00: 1/2, 11: 1/2}` | `p = q`, total variation `0 <= 2 tau`. |
| `t8-identity-equiv-pass.json` | `t^8` equals the empty circuit, phase included, scope `float` | `diag(1, zeta_8^8) = I`, `j = 0`, `|zeta^0 - 1| = 0`; no `f`, so `delta = 0`. |
| `h-vs-x-equiv-fail.json` | `h` and `x` differ | witness `|0>`: `v = <0|H X|0> = 1/sqrt(2)`, `|v|^2 = 1/2 < (1 - tau^2/2)^2`. |
| `rz-vs-t-float-pass.json` | `rz(0.7853981633974483)` equals `t` up to a phase, scope `float` | The double is within 8 ulp (`8.9e-16`) of `pi/4`; `shift = 3.1e-17`. `N = 16`; `rz(pi/4) = diag(zeta^-1, zeta)`, `t = diag(1, zeta^2) = zeta * rz(pi/4)`: `j = 1`. `tau = atol - delta > 0`. |
| `ghz-subset-fail.json` | qubit 0 of a GHZ state is not `|0>` | `rho = I/2`, `F = 1/2`, `Fs = 1/2 < (1 - tau) * 1`. |
| `invalid/bell-wrong-target.json` | pass claimed against `(|00> - |11>)/sqrt(2)` | `<t|a> = 0`: `(1 - tau^2) <= 0` is false. `invalid`, `not_proven`. |
| `invalid/angle-not-on-grid.json` | a double 72 ulp from `pi/4` read as `pi/4` | `invalid`, `angle_rule`. |
| `invalid/tampered-circuit.json` | a gate removed, hashes not updated | `invalid`, `hash_mismatch`. |

## 15. Rationale

**Why the checker simulates instead of checking a supplied final state.** A
final state in the file would be a number the checker has to trust or
recompute; there is no short proof that a circuit prepares a given state.
Recomputing costs what qassert's own exact simulation cost, within limits that
keep it to seconds, and it is the whole point: a second, independent
implementation of the arithmetic. Evidence is used only where it makes the
check cheaper *and* is itself checked: the phase `j`, the row phases, and the
witness state, which turns a `4^n` computation into two `2^n` ones.

**Why a closed gate vocabulary with generic controls.** The checker needs no
gate definitions, no decomposition rules and no name-based special cases: 20
small matrices and one rule for controls. Everything Qiskit-specific
(definitions, `ctrl_state` bit order, `CUGate`'s fourth parameter) stays in
the generator, where it is visible as a plain gate list.

**Why angles carry the float.** The reading of a float as `pi*m/2^k` is the
one interpretation step of the exact engine. Recording the bit pattern makes
it reproducible with integers (no `math.pi`, no `ulp` call) and gives `delta`
for free.

**Why `atol` is a rational.** A decision "distance <= atol" needs an exact
`atol`. The double the user passed is one; the certificate states it as a
fraction so that no parser's float handling takes part.

**Why one ring order per certificate, minimal.** Evidence and targets refer
to powers of `zeta_N`; a single `N`, determined by the circuits, leaves no
choice and no hidden parameter.

**Why hashes but no signatures.** A certificate needs no authority: anyone
can check it. Hashes are there to tie a result, a certificate and a source
file together and to catch truncation.

---

# Part II: version 1.1

Sections 16 to 28 are version 1.1. They add to sections 1 to 15 and change
nothing in them: a file with `"qucert_version": "1.0"` is checked exactly as
before, by part I alone, and a 1.1 checker returns for it what a 1.0 checker
returns (16.1). Section 28 lists the clarifications made to this part since
it was first written.

Version 1.0 had three weaknesses. A checker re-simulated every circuit in an
exact ring, so nothing wider than 14 qubits (7 for an equivalence) had a
certificate. Every angle had to be `pi*m/2^k`, so a circuit with `rz(0.3)` had
none. And the certificate was tied to the user's source only by a hash (S3 of
section 1). Version 1.1 adds:

| | what | section |
|---|---|---|
| angles | any double as the exact rational it is (`{"rad": ...}`) | 16.3 |
| evidence `interval` | fixed-point simulation with a proven error bound: any gate, any angle, state claims up to 16 wires and equivalence up to 8 | 18 |
| evidence `symbolic` | an equivalence that holds exactly, proven as an identity in the angles | 19 |
| evidence `stabilizer-tableau` | Clifford circuits up to 16384 wires | 20 |
| evidence `phase-polynomial` | circuits of `x`, `cx`, `swap` and diagonal gates, any angles, up to 16384 wires | 21 |
| source text | the program the circuit came from, lowered by the checker itself | 22 |

Contents of part II: 16 the 1.1 file · 17 results and three-valued tests ·
18 `interval` · 19 `symbolic` · 20 `stabilizer-tableau` ·
21 `phase-polynomial` · 22 the source text · 23 limits and work · 24 emitting
from qassert · 25 examples · 26 rewrite proofs (now part III) · 27 rationale ·
28 clarifications.

## 16. The 1.1 file

### 16.1 Version and `requires`

A file that uses anything of part II has `"qucert_version": "1.1"` and one
more top-level member:

| member | required | meaning |
|---|---|---|
| `requires` | in a 1.1 file; MUST NOT appear in a 1.0 file | The features of part II that the *circuits* of the file use: a list of strings, sorted (byte order), without repeats, from the table below. |

| feature | the file has |
|---|---|
| `rational-angles` | an angle of the form `{"rad": ...}` (16.3) |
| `source-text` | a circuit whose `source` has a `text` (22) |
| `wide` | a circuit with `num_qubits > 64` (16.4) |

`requires` MUST be exactly the set of these features that the file uses
(`malformed` otherwise); it may be empty. A name that is not in the table is
`unsupported` (`feature`): it belongs to a later version.

A generator SHOULD write version 1.0 whenever a file uses nothing of part II.

**Which part applies.** The minor version decides, and nothing else:

- A file with `"qucert_version": "1.0"` is checked by part I alone. What
  part II adds is, to part I, what any unknown extension is: the member
  `requires` is `unsupported` (`unknown_member`), a 1.1 evidence type is
  `unsupported` (`evidence_type`); an angle object and a `num_qubits` above
  64 are `malformed` (sections 4 and 11), as they always were. None of these
  can be `valid`.
- A file with minor version 1 or higher is checked by parts I and II.
  `requires` is required in it (`malformed` without it), also when the list
  is empty. A minor version above 1 is processed by the rules of 1.1
  (section 12); what such a file has that 1.1 does not define is answered
  member by member, as `unsupported`.

**Order of checks.** A checker MUST decide the following, in this order,
before it validates anything else:

1. `qucert_version`: `malformed` if it is not a string of the form
   `<major>.<minor>` (decimal digits, no leading zeros), `unsupported`
   (`version`) if the major version is not 1;
2. the names of the top-level members: one that this document does not
   define is `unsupported` (`unknown_member`);
3. in a file with minor version 1 or higher, if `requires` is a list: a
   string in it that is not in the table above is `unsupported` (`feature`),
   also when the list is malformed in some other way (unsorted, a repeat, an
   element that is not a string);
4. then the rest: a missing member and a `requires` that is not a sorted
   list of distinct feature names are `malformed`, and so on as in section 10.

That is what lets a minor version add syntax: a 1.0 checker
meets the member `requires`, which section 2 does not define, and answers
`unsupported` (`unknown_member`) before it reads an angle or a qubit number
that it would call malformed. (Section 10 recommends this order already; from
1.1 on it is required.)

**Reading the file comes before the order.** The four steps are an order of
checks on a JSON value, and there is a value only once the file has been
read: the "parse" that section 10 puts first. Reading is where the general
rules of section 2 are decided, which hold "for the whole file including
`context`": the text is UTF-8 without a byte-order mark and is JSON; no
object has the same key twice; object keys are ASCII; the nesting is at most
32 deep (11); and *every number is an integer written without fraction or
exponent, with `|v| < 2^53`*. A file that breaks one of these is `invalid`
(`malformed`), and a checker MUST decide that before step 1: such a file is
`malformed` whatever its `qucert_version`, its member names, its `requires`
and its rule names are. So `9007199254740992` or `1.0` anywhere in a file,
also where an Integer, a small integer or a vertex number is expected and
also inside `context`, is never `unsupported` (`version`, `unknown_member`,
`feature`, `rewrite_rule`), and the file is not looked into further. The
rules of reading are the same in every version of this document, and a
later minor version cannot change them (section 12 lists what a minor
version adds: names and members, not the form of a number). An Integer
*string* of the wrong form (section 3: `"12"`, a string for a value below
`2^53`) is not a matter of reading: it is a string, and it is `malformed`
where the member it is in is validated, in the order above and in that of
29.1. (This paragraph was added with the clarifications of section 46.)

**Unknown members.** The rule of section 2 holds for every object of part II
as well: a member this document does not define, in an angle object, in
`evidence`, in a witness or in a `source`, is `unsupported`
(`unknown_member`), not `malformed`.

### 16.2 Evidence types

| `evidence.type` | claims | angles | gates | wires |
|---|---|---|---|---|
| `recompute`, `phase`, `row_phases`, `witness` (1.0) | as in section 8 | `[m, k]`, `[m, k, f]` only | all | 64 (limits of section 11) |
| `interval` | `state` (targets `circuit`, `probabilities`); `equivalence` with `compare: "unitary"` | all | all | 64 (limits of section 23) |
| `symbolic` | `equivalence`, verdict `pass` | all | all | 64 (limits of section 23) |
| `stabilizer-tableau` | `state` (targets `circuit`, `probabilities`); `equivalence` | `[m, k]`, `[m, k, f]` with `k <= 1`; any angle for a `gphase` without controls | Clifford form (20.2) | 16384 |
| `phase-polynomial` | `equivalence` | all | `x`, `cx`, `swap`, diagonal (21.1) | 16384 |

In a 1.1 file, a 1.0 evidence type together with an angle in radians or a
wide circuit is `malformed`; so is a combination of claim and evidence that
this table does not have (for example a `stabilizer-tableau` equivalence with
`up_to_global_phase: false` and `compare: "unitary"`, 20.6). A 1.1 evidence
type in a 1.0 file is `unsupported` (`evidence_type`): that file is checked
by part I (16.1). A gate outside the gate set of the evidence type is
`invalid` (`gate_set`).

The claims are those of section 8, with the same members, the same distances
and the same pass and fail tests. Only how a checker convinces itself is new.
Two rules of section 8 are made stricter for 1.1 evidence: a target circuit
has exactly one wire per compared qubit (`logical_qubits = k = num_qubits` of
the target; `malformed` otherwise), and a `vector` target is not available
(`malformed`). In a `probabilities` target each outcome `x` is an Integer of
section 3 (a string when it is `2^53` or more), `0 <= x < 2^k`.

### 16.3 Angles in radians

Besides `[m, k]` and `[m, k, f]` (section 4), an angle may be

```json
{"rad": [5404319552844595, "18014398509481984"], "f": "3fd3333333333333"}
```

| member | meaning |
|---|---|
| `rad` | A Rational `r` of section 3 with `|r| < 2^32` whose denominator is a power of two, at most `2^1100` (`malformed` otherwise): the exact angle is `r` radians (not a multiple of pi). |
| `f` | Optional: the Float64 the angle was read from. Its value MUST equal `r` exactly (`malformed` otherwise). |

A member other than these two is `unsupported` (`unknown_member`, 16.1). The
comparison of `f` with `r` is one of values: for `r = 0` both zeros
(`0000000000000000` and `8000000000000000`) are accepted. A double is a
rational number with a power of
two of at most `2^1074` as denominator, so every angle a program can hold has
this form, exactly, and so has half of it. (Other denominators are excluded
because they buy nothing and would make the exact sums of section 21 as
large as the file: with them the common denominator of a sum of angles grows
with every gate, and a few megabytes of angles would cost hours under a work
`W` of a few thousand.) Its shift (section 5) is 0: the
float circuit `F` of section 9 has the same angle as `E`. Sections 5 and 9
apply unchanged to the angles of the form `[m, k, f]` in the same file;
`delta` is the sum of *their* shifts. The ring order (section 6) is derived
from the angles `[m, k]` and `[m, k, f]` alone, and `ring_order` is still
required and still has to equal it.

Below, an angle is written as the pair `(r, d)`, standing for the real number
`r + pi*d` with `r` rational and `d` a dyadic rational: `(r, 0)` for
`{"rad": r}`, `(0, m/2^k)` for `[m, k]`. Sums and halves of angles are taken
componentwise and exactly; nothing is reduced modulo `2 pi` unless a section
says so.

**Reading a double** (used by section 22, and by a generator that wants the
reading to be reproducible). The double `x` with value `X`, under the
certificate's `max_k = K`, is read as:

1. `[0, 0, f]` if `X = 0` (either sign of zero);
2. else, with `tol` as in section 5 (the `gphase` variant for a global
   phase): if `PI_LO / 2^K >= 2^20 * tol`, let
   `M = floor(X * 2^K / PI_LO + 1/2)` and `m / 2^k` be `M / 2^K` in lowest
   terms (`[0, 0]` for `M = 0`). If `shift <= tol`, and `m != 0` or the angle
   is a global phase: `[m, k, f]`;
3. else `{"rad": X, "f": f}` (and the double is outside the format if
   `|X| >= 2^32`).

A file whose angles are read otherwise is not malformed: `[m, k, f]` is valid
whenever section 5 holds for it, and `{"rad": X, "f": f}` is valid for any
double. The rule matters only where two parties must arrive at the same gate
list.

### 16.4 Wide circuits

With `wide` in `requires`, `num_qubits` may be up to 16384, and qubit indices
up to 16383. A wide circuit is allowed only with evidence
`stabilizer-tableau` or `phase-polynomial` (`malformed` otherwise).

## 17. Results and three-valued tests

Section 10 applies. New reasons:

| status | code | when |
|---|---|---|
| `invalid` | `gate_set` | A gate is outside the gate set of the evidence type. |
| `invalid` | `symbol_relation` | An angle is not the stated combination of the symbols (19.1). |
| `invalid` | `source_profile` | A source text is outside the profile (22). |
| `invalid` | `source_mismatch` | Also: a circuit is not the lowering of its source text (22). |
| `unsupported` | `feature` | An unknown name in `requires`. |
| `unsupported` | `undecided` | An approximate test neither proved nor refuted the claim (below). |

**Approximate tests.** Sections 18 and 21 compare real numbers that a checker
knows only to within a bound. Such a comparison has three outcomes, and so
has the certificate:

- the test for the claimed verdict is *proven*: `valid`;
- the test is *refuted* (its negation is proven): `invalid` (`not_proven`);
- neither: `unsupported` (`undecided`). The certificate says nothing.

This keeps the agreement requirement of section 10 without making checkers
bit-identical: `valid` is returned only for a true statement and `invalid`
(`not_proven`) only for a false one, so two sound checkers never contradict
each other, however they round. To make sure that every conformant checker
*accepts* what a generator issues, each section states a bound that a checker
MUST meet, and a generator issues only what holds with a margin of that
bound to spare (24).

## 18. Evidence `interval`

"Simulate in fixed point, know how far off you can be, and decide only if
the answer is further from the threshold than that."

```json
{"type": "interval", "precision": 128}
{"type": "interval", "precision": 128, "phase": ["340282366920938463463374607431768211456", 0]}
{"type": "interval", "precision": 128, "witness": {"x": 0, "y": 1, "s": 0}}
```

| member | meaning |
|---|---|
| `precision` | `p`, a small integer, `64 <= p <= 384`: numbers are integers in units of `2^-p`. Below 64 (or not an integer) it is `malformed`; above 384 it is a limit (`unsupported`, `resource_limit`, section 23). |
| `phase` | Equivalence, verdict `pass`, `up_to_global_phase: true` only (required there, forbidden elsewhere): `[re, im]`, two Integers; the complex number `c~ = (re + i im) / 2^p`. |
| `witness` | Equivalence, verdict `fail` only (required there): `x`, `y`, `s` as in section 8.2. |

### 18.1 Fixed-point numbers

A real number `v` is represented by an integer `V`, standing for `V / 2^p`;
a complex number by two integers. An exact gate entry `0`, `1`, `-1`, `i`,
`-i`, `(1 +- i)/2` is represented exactly. `1/sqrt(2)` is represented by
`H = floor(sqrt(2^(2p-1)))`, and `e^(+-i pi/4)` by `H +- i H`.

### 18.2 Cosine and sine

`TRIG(r, d, p)` returns integers `(C, S)` with

    |C - 2^p cos(a)| <= 1   and   |S - 2^p sin(a)| <= 1,   a = r + pi*d.

Any method with this guarantee is conformant. The reference method, in exact
rational arithmetic (`PI_LO`, `PI_HI` of section 5):

1. `j = floor(2 d + 1/2)` if `r = 0`, else
   `j = floor(2 r / PI_LO + 2 d + 1/2)`. Let `f = d - j/2`, so that
   `a = j pi/2 + rho` with `rho = r + pi f`.
2. `lo = r + f * PI_LO` if `f >= 0`, else `lo = r + f * PI_HI`
   (so `lo <= rho <= lo + |f| * 10^-150`).
3. `q = p + 32`, `R = floor(lo * 2^q)`, `x = R / 2^q`. Then `|x| <= 1`.
4. `T` = the smallest integer `>= 1` with `(2T)! >= 2^(q+2)`.
   `c = sum_{i<T} (-1)^i x^(2i) / (2i)!`,
   `s = sum_{i<T} (-1)^i x^(2i+1) / (2i+1)!`, exactly.
5. `C0 = floor(2^p c + 1/2)`, `S0 = floor(2^p s + 1/2)`.
6. `(C, S)` is `(C0, S0)`, `(-S0, C0)`, `(-C0, -S0)`, `(S0, -C0)` for
   `j mod 4 = 0, 1, 2, 3`.

*Why it is within 1.* `j` is the integer nearest to `2a/pi` up to the
relative error `10^-150` of `PI_LO`, so `|rho| <= pi/4 + 2^-400 < 1` and
`|f| <= |r|/pi + 1/2`. `|rho - x| <= |f| 10^-150 + 2^-q`; this is below
`2^(1-q)` whenever `|r| < 2^64`, which covers the angles of 16.3
(`|r| < 2^32`) and the sums of angles that section 21.4 forms; cosine and
sine are 1-Lipschitz. The Taylor remainder is
at most `|x|^(2T) / (2T)! <= 2^-(q+2)`. Rounding adds at most `1/2` unit of
`2^-p`. Together: at most `(1/2 + 2^-30) 2^-p`.

### 18.3 Simulation and its error bound

Every gate of the vocabulary is one *elementary gate*, except

- `u(theta, phi, lambda)`: `p(lambda)`, then `ry(theta)`, then `p(phi)`;
- `r(theta, phi)`: `rz(-phi)`, then `rx(theta)`, then `rz(phi)`,

each under the controls of the gate (these are exact identities:
`u = p(phi) ry(theta) p(lambda)`, `r = rz(phi) rx(theta) rz(-phi)` as
operators). `G_e(circuit)` is the number of elementary gates: 3 for each `u`
and `r`, 1 for every other gate.

The fixed-point matrix of an elementary gate has the entries of the table in
section 4, built from 18.1 and from `(C, S) = TRIG(...)` of the angle that
enters: `theta/2` for `rz`, `rx`, `ry`, `rzz`; `lambda` for `p`; `gamma` for
`gphase`. (`p`: `diag(1, C + iS)`; `rz`: `diag(C - iS, C + iS)`; `rx`:
`[[C, -iS], [-iS, C]]`; `ry`: `[[C, -S], [S, C]]`; `rzz`:
`diag(C - iS, C + iS, C + iS, C - iS)`; `gphase`: `[C + iS]`.) So the real
and the imaginary part of every entry are within 1 unit of the true entry.

Applying it: for every group of amplitudes that the gate mixes (controls
satisfied), the new amplitude is `sum_j M_ij v_j`, an integer in units of
`2^-2p`, brought back to units of `2^-p` by rounding its real and imaginary
part each to an integer, with an error of at most 1 (`floor(. / 2^p)` in the
reference procedure).

**Bound.** Start from a vector `v_0` with integer entries and
`||v_0|| <= sqrt(2)`. After the gates of a circuit on `n` wires the
fixed-point vector `v` and the true vector `psi = U v_0` satisfy

    ||psi - v|| <= eps(circuit) = G_e * (2^ceil((n+1)/2) + 12) / 2^p

provided `eps(circuit) <= 1/4`; a certificate that needs a simulation of a
circuit with `eps > 1/4` is `malformed` (the precision is too low for it).

*Proof.* One elementary gate with true matrix `M` and fixed-point matrix `M~`
turns an error `E` into at most `E + ||M - M~|| ||v|| + rounding`: the true
gate is unitary and does not enlarge `E`. `M - M~` has at most 16 entries of
modulus at most `sqrt(2)` units, so its operator norm (controls do not
increase it) is at most `sqrt(32) < 5.66` units; `||v|| <= sqrt(2) + 1/4`;
and rounding moves each of `2^n` amplitudes by at most `sqrt(2)` units, a
vector of norm at most `2^((n+1)/2)` units. `5.66 * 1.67 < 12`.

Any procedure that yields a vector within `eps(circuit)` of the true one is
conformant; the reference procedure is the one just described.

### 18.4 State claims

Requirements (`malformed` otherwise): the target is `probabilities` or a
`circuit` with exactly `k` wires; if `k < n` then `n = num_qubits`, for
either kind of target (no
ancillas: the bounds of section 8.1 for a reduced state need a normalised
state, and only a state without post-selection is known to be one; the rule
is applied to `probabilities` as well, so that one condition covers every
claim about fewer qubits than the circuit has).

Let `v` be the fixed-point state of the circuit from `|0...0>` (the integer
`2^p` at index 0) and `t~` that of the target circuit; let `e_c`, `e_t` be
their bounds `eps` (`e_t = 0` without a target circuit) and

    e = 2 e_c + 4 e_t.

The quantities `W`, `leak2`, `a`, `T`, `<t|a>`, `p_y`, `Fs` of section 8.1
are computed *from `v` and `t~`* in exact rational arithmetic (they are sums
of products of integers over powers of `2^p`). With `tau` as in section 8
(`atol`, or `atol -+ delta` for scope `float`):

- **proven pass**: `tau - e >= 0`, `leak2 <= (tau - e)^2`, and the pass test
  of the case at `theta = tau - e`;
- **proven fail**: `tau + e < 0`, or `leak2 > (tau + e)^2`, or the fail test
  of the case at `theta = tau + e`;

| case | pass test at `theta` | fail test at `theta` |
|---|---|---|
| circuit target, `k = n`, phase ignored | `(W - theta^2) T <= |<t|a>|^2` | the negation |
| circuit target, `k = n`, `up_to_global_phase: false` | `(W + 1 - theta^2) sqrt(T) <= 2 Re<t|a>` (section 7) | the negation |
| `probabilities` | `sum_y |p_y - q_y| <= 2 theta` | the negation |
| circuit target, `k < n` | `(W - theta^2) T <= Fs` | `Fs < (1 - theta - e) T` |

A pass claim is `valid` if pass is proven, `invalid` (`not_proven`) if fail
is proven, else `unsupported` (`undecided`); a fail claim the other way
round.

*Soundness.* Write `h = e_c + 2 e_t`. The true state is within `e_c` of `v`
and the true normalised target within `2 e_t` of `t~ / ||t~||` (section 9,
*in the target*). `leak`, the distance `D` of the first two cases and the
quantity `g = sqrt(W - Fs/T)` (the distance from the state to the subspace
`t (x) anything`) are 1-Lipschitz in the state and, for a state of norm at
most 1, in the normalised target, so each true value is within `h <= e` of
the value computed from `v` and `t~`. The total variation moves by at most
`e_c (1 + e_c/2) <= e`. For `k < n` the true state has norm 1, so
`D <= sqrt(1 - F) = g` proves a pass, and `D >= 1 - F` with
`F <= (sqrt(Fs/T) + h)^2 <= Fs/T + 2e` proves a fail.

### 18.5 Equivalence claims

`compare` MUST be `"unitary"`. `U~_a`, `U~_b` are the fixed-point unitaries:
column `x` is the simulation from the integer `2^p` at index `x`.
`e_a`, `e_b` are the bounds `eps` of the two circuits.

**Pass.** `c~` is `phase`, or 1 when the phase counts. Let
`kappa = | |c~|^2 - 1 |` (exact), `Q = sum_{x,y} |U~_b[y,x] - c~ U~_a[y,x]|^2`
(exact) and `e = 2^ceil(n/2) * (2 e_a + e_b)`. If `kappa > 1`: `invalid`
(`not_proven`). Otherwise (`phase` is used as given whatever its modulus,
also `[0, 0]`: `kappa` accounts for it)

- **proven**: `tau - e - kappa >= 0` and `Q <= (tau - e - kappa)^2`;
- **refuted**: `tau + e - kappa < 0`, or `Q > (tau + e - kappa)^2`.

What is proven is `||U_b - c~ U_a||_F + kappa <= tau` (Frobenius norm), which
implies the claim: the operator norm is at most the Frobenius norm, and
`c = c~/|c~|` has modulus 1 with `|c - c~| <= kappa`. The true Frobenius
distance is within `e` of `sqrt(Q)` because each column is within `e_b`
(resp. `|c~| e_a <= 2 e_a`) of its fixed-point value and there are `2^n`
columns. The test bounds the distance from above by the Frobenius norm, so it
can be refuted for a pair of circuits whose operator distance is below
`tau`; a generator then has no certificate of this type.

**Fail.** With the witness vector `w` of section 8.2 (start from the integers
`2^p` at `x` and `i^s 2^p` at `y`, unnormalised, norm `sqrt(2)`; a single
`2^p` when `x = y`), `v~ = <A~|B~> / (2 * 4^p)` (without the 2 when `x = y`)
from the two fixed-point states, and `e = 2 (e_a + e_b)`:

- `up_to_global_phase: true`. **proven**: `1 - tau^2/2 - e > 0` and
  `|v~|^2 < (1 - tau^2/2 - e)^2`. **refuted**: `1 - tau^2/2 + e <= 0`, or
  `|v~|^2 >= (1 - tau^2/2 + e)^2`.
- `up_to_global_phase: false`. **proven**: `2 - 2 (Re v~ + e) > tau^2`.
  **refuted**: `2 - 2 (Re v~ - e) <= tau^2`.

This is the fail test of section 8.2 for the true `v`, which is within `e` of
`v~`.

**What a checker MUST decide.** A checker MUST prove (and so return `valid`
for) every certificate whose claimed test holds for the *true* states with
the thresholds moved by a further `e`: pass tests at `tau - 2e`, fail tests
at `tau + 2e`, and for the equivalence pass `sqrt(Q_true) <= tau - 2e - kappa`.
Every procedure within the bounds of 18.3 does.

## 19. Evidence `symbolic`

For an equivalence, verdict `pass`, that holds *exactly*: the two circuits
are proportional (equal, with `up_to_global_phase: false`; row-wise
proportional, with `compare: "measured"`) not only for the angles they have
but as an identity in those angles. It is the only 1.1 evidence that proves
an exact identity between circuits with angles that are not multiples of pi
and gates outside section 21.

```json
{"type": "symbolic",
 "symbols": [[5404319552844595, "36028797018963968"]],
 "coefficients": [[1], [1]]}
```

| member | meaning |
|---|---|
| `symbols` | `w_1, ..., w_s`, Rationals, `1 <= s <= 8`: the values of the symbols `phi_1, ..., phi_s`, in radians. An empty list is `malformed`; more than 8 symbols is a limit (`unsupported`, `resource_limit`, section 23). A symbol is any Rational of section 3: the power-of-two rule of 16.3 is for `rad` only. |
| `coefficients` | One list of `s` small integers (`|c| <= 2^20`) per angle of the form `{"rad": ...}`, in this order: the angles of circuit `a` (the claim's `a`) in gate order and, within a gate, in the order of `a`; then those of circuit `b`. |

### 19.1 The relation

For every angle `{"rad": r}` with coefficient list `(c_1, ..., c_s)` the
checker MUST verify, exactly,

    r = 2 * (c_1 w_1 + ... + c_s w_s)

(`invalid`, `symbol_relation`, otherwise). So half the angle is an integer
combination of the symbols. Angles `[m, k]`, `[m, k, f]` are constants.

### 19.2 Degrees

Replace every angle `{"rad": r}` by the expression
`2 (c_1 phi_1 + ... + c_s phi_s)` in real variables `phi_j`, and write
`z_j = e^(i phi_j)`. Every entry of every gate matrix is then a Laurent
polynomial in the `z_j` with coefficients in `Q(zeta_N)`, and so is every
entry of the two unitaries. The exponents of `z_j` in the entries of a gate
lie in an interval `[lo, hi]`:

| the angle enters | `[lo, hi]` for coefficient `c` of `phi_j` |
|---|---|
| half (`rz`, `rx`, `ry`, `rzz`, the `theta` of `r` and `u`) | `[-|c|, |c|]` |
| full (`p`, `gphase`, the `phi` and `lambda` of `u`) | `[min(0, 2c), max(0, 2c)]` |
| the `phi` of `r` | `[-2|c|, 2|c|]` |

(angles of one gate add their intervals; a gate without such an angle has
`[0, 0]`; controls change nothing). The exponents of `z_j` in the entries of
a circuit's unitary lie in the sum of the intervals of its gates,
`[lo_j(a), hi_j(a)]` and `[lo_j(b), hi_j(b)]`. The number of grid points for
symbol `j` is

- `K_j = max(hi_j(a), hi_j(b)) - min(lo_j(a), lo_j(b)) + 1` with
  `up_to_global_phase: false` (and `compare: "unitary"`);
- `K_j = (hi_j(a) - lo_j(a)) + (hi_j(b) - lo_j(b)) + 1` otherwise.

`N_j` is the smallest power of two `>= K_j`.

### 19.3 The grid

For every `(t_1, ..., t_s)` with `0 <= t_j < K_j` (there are `prod K_j`
points) the checker forms the two circuits with `phi_j = 2 pi t_j / N_j`,
that is with every angle `{"rad": r}` replaced by the exact angle

    pi * sum_j 4 c_j t_j / N_j

and decides *in exact arithmetic*, in the ring of order
`N* = max(ring_order, N_1, ..., N_s)` (sections 6 and 8.2):

| claim | at every grid point |
|---|---|
| `unitary`, `up_to_global_phase: true` | `U_b = c U_a` for some scalar `c` (any non-zero entry of `U_a` gives the only candidate) |
| `unitary`, `up_to_global_phase: false` | `U_b = U_a` |
| `measured` | every row of `U_b` is a scalar times the same row of `U_a` |

Pass test: `tau >= 0` and the relation holds at every grid point. Otherwise
`invalid` (`not_proven`). Nothing here is approximate.

### 19.4 Why this proves the claim

*Equality.* Every entry of `U_a - U_b` is a Laurent polynomial whose
exponents in `z_j` lie in an interval of length `K_j - 1`. A polynomial of
degree less than `K` in one variable that vanishes at `K` distinct points is
zero; by induction on the number of variables a Laurent polynomial with
these exponent ranges that vanishes on the product of `K_j` distinct values
of each `z_j` is zero. The grid has `z_j = e^(2 pi i t_j / N_j)`, distinct
for `t_j < K_j <= N_j`. So `U_a = U_b` for all real `phi`, in particular for
`phi_j = w_j`, where by 19.1 the circuits are the ones in the certificate.

*Proportionality.* The same argument for the 2x2 minors
`U_a[i,j] U_b[k,l] - U_a[k,l] U_b[i,j]`, whose exponents lie in an interval
of length `(hi(a) - lo(a)) + (hi(b) - lo(b))`: they vanish on the grid
because the matrices are proportional there, hence identically, hence at
`phi = w`; two unitaries all of whose minors of this kind vanish are
proportional, by a factor of modulus 1. For `measured`, the minors within
each row.

So the pass test proves that the distance of section 8.2 is exactly 0 for
the circuits of the certificate, and scope `float` follows as in section 9
with the `delta` of the angles `[m, k, f]`.

No statement about the numbers `w_j` is needed for soundness: the identity
holds for all values, so it holds for these. (Completeness is another
matter: an equivalence that holds only because of an arithmetic relation
between the angle values that the coefficients do not express is not an
identity, and has no `symbolic` evidence; `interval` covers it at any
positive tolerance.)

## 20. Evidence `stabilizer-tableau`

```json
{"type": "stabilizer-tableau"}
```

No other member. The checker propagates Pauli operators through the
circuits; the cost is polynomial in the width.

### 20.1 Paulis and tableaux

A *Pauli* on `n` qubits is `(x, z, s)`: two bit vectors of length `n` and
`s` in `{0, 1, 2, 3}`, standing for the operator

    i^s * prod_q X_q^(x_q) Z_q^(z_q)

(on each qubit `X` to the left of `Z`). The product of two Paulis is

    (x, z, s) (x', z', s') = (x + x', z + z', s + s' + 2 (z . x') mod 4)

with sums of bit vectors modulo 2 and `z . x'` the number of positions where
both have a 1. Three primitive operations act on a Pauli `P` by conjugation
`P -> G P G^dagger`:

| primitive | effect on `(x, z, s)` |
|---|---|
| `H(q)` | `s += 2 x_q z_q`; exchange `x_q` and `z_q` |
| `S(q)` | `s += x_q`; `z_q += x_q` |
| `CX(c, t)` | `x_t += x_c`; `z_c += z_t` |

(`s` modulo 4, bits modulo 2; `H`, `S`, `CX` are the Hadamard gate,
`diag(1, i)` and the controlled NOT).

The *tableau* of a circuit with unitary `U` is the list of the `2n` Paulis
`U X_q U^dagger` and `U Z_q U^dagger`, `q = 0..n-1`. It starts as
`X_q = (e_q, 0, 0)`, `Z_q = (0, e_q, 0)` and every primitive is applied to
all `2n` Paulis. Two tableaux are equal when all `2n` triples are.

### 20.2 Clifford form

A gate is in *Clifford form* if it is in the table below; the table gives
primitives, in the order they are applied, whose product is the gate up to a
global phase. `S^j` is `S` applied `j mod 4` times. For an angle `[m, k]` or
`[m, k, f]` with `k <= 1`, `j(angle) = m * 2^(1-k) mod 4` (the angle is
`j pi/2` modulo `2 pi`). A gate of the table that needs a `j` and has an
angle with `k >= 2` or of the form `{"rad": ...}` is not in Clifford form.
The one gate of the table that needs no `j` is `gphase` without controls: it
is in Clifford form with any angle of the format (`[m, k]` and `[m, k, f]`
with any `k`, and `{"rad": ...}`), and contributes no primitive.

| gate | primitives |
|---|---|
| `h` | `H(q)` |
| `s`, `sdg` | `S(q)`; `S^3(q)` |
| `z` | `S^2(q)` |
| `x` | `H(q) S^2(q) H(q)` |
| `y` | `S^2(q) H(q) S^2(q) H(q)` |
| `sx`, `sxdg` | `H(q) S(q) H(q)`; `H(q) S^3(q) H(q)` |
| `swap` | `CX(q0, q1) CX(q1, q0) CX(q0, q1)` |
| `iswap` | `swap`, then `S(q0) S(q1)`, then `H(q1) CX(q0, q1) H(q1)` |
| `p(l)`, `rz(l)` | `S^j(q)`, `j = j(l)` |
| `rx(t)` | `H(q) S^j(q) H(q)`, `j = j(t)` |
| `ry(t)` | `S^3(q)`, then `rx(t)`, then `S(q)` |
| `rzz(t)` | `CX(q0, q1) S^j(q1) CX(q0, q1)`, `j = j(t)` |
| `r(t, f)` | `S^(-j(f))(q)`, then `rx(t)`, then `S^(j(f))(q)` |
| `u(t, f, l)` | `S^(j(l))(q)`, then `ry(t)`, then `S^(j(f))(q)` |
| `gphase(g)` without controls, any angle `g` | nothing |
| `x` with one control `c` | `CX(c, q)` |
| `z` with one control `c` | `H(q) CX(c, q) H(q)` |
| `y` with one control `c` | `S^3(q) CX(c, q) S(q)` |

A control with value 0 puts `H(c) S^2(c) H(c)` (an `x` on the control)
before and after. Every other gate (`t`, `tdg`, any other controlled gate,
a controlled `gphase` with any angle) is outside the gate set, also when it
happens to be a Clifford operation: `invalid` (`gate_set`). The table is
deliberately syntactic; a generator rewrites what it wants covered.

*Why any angle for a global phase.* A tableau determines a unitary only up to
a phase, and every claim this evidence type can prove is blind to one: a
state claim has `up_to_global_phase: true` (20.5), an equivalence is up to a
global phase or `measured`, or a fail that holds for either value (20.6); a
pass claim in which the phase counts is `malformed` with this evidence. So an uncontrolled
`gphase` changes no test, whatever its angle, and a circuit that has one
(a `QuantumCircuit` with a `global_phase`, say) keeps its certificate. With
a control it is a relative phase, `diag(1, e^(ig))` on the control, which
the table does not have: a generator writes `p`, `s` or `z` instead. Angles
of an uncontrolled `gphase` still count for `delta` (section 9) and for the
ring order (section 6) like any other angle.

### 20.3 Stabilizer states and post-selection

The state `U|0...0>` is determined up to a phase by its *stabilizer group*
`S`, generated by the `n` Paulis `g_q = U Z_q U^dagger` of the tableau.
Measuring `Z_q` on it:

- if no element of `S` is `+Z_q` or `-Z_q`: both outcomes have probability
  1/2. After outcome `b` the state is stabilized by the elements of `S` that
  commute with `Z_q`, together with `(-1)^b Z_q`;
- if `(-1)^b' Z_q` is in `S`: the outcome is `b'` with probability 1 and the
  state does not change.

`SELECT(q, b)` is "measure `Z_q` and keep outcome `b`": it returns the
probability (`1`, `1/2` or `0`) and leaves the post-measurement state (the
state is not used after a 0). Reference procedure (Aaronson and Gottesman),
with `d_q = U X_q U^dagger` the other half of the tableau:

- if some `g_p` has `x_q = 1`: for every other Pauli of the tableau (`g` or
  `d`) with `x_q = 1`, replace it by `g_p` times it; then set `d_p = g_p` and
  `g_p = (0, e_q, 2b)`. Return 1/2. (Which `p` is taken does not change the
  state.)
- else: the product of the `g_i` over all `i` with `(d_i)_{x_q} = 1`, taken
  in increasing `i`, is `(0, e_q, s)` with `s` 0 or 2. Return 1 if `s = 2b`,
  else 0.

### 20.4 Inverse of a gate

The inverse of a gate is the following gates, under the same controls:
`x`, `y`, `z`, `h`, `swap`: the gate itself; `s`/`sdg`, `t`/`tdg`,
`sx`/`sxdg`: the other of the pair; `iswap(q0, q1)`: `iswap(q0, q1)`,
`z(q0)`, `z(q1)`; `p`, `rz`, `rx`, `ry`, `rzz`, `gphase`: the angle negated;
`r(t, f)`: `r(-t, f)`; `u(t, f, l)`: `u(-t, -l, -f)`. The inverse of a
circuit is the inverses of its gates in reverse order. (A negated angle is
`[-m, k]`, or `{"rad": -r}` for the only angle in radians that Clifford form
allows, that of an uncontrolled `gphase`, whose inverse contributes nothing
either; a negated angle takes no part in `delta`.)

### 20.5 State claims

Requirements: `up_to_global_phase: true` (a tableau does not hold the global
phase; a claim with `false` is `malformed`); target `probabilities`, or
`circuit` with exactly `k` wires; both circuits in Clifford form.

1. Compute the tableau of the circuit on its `n_w` wires. For a target
   circuit, continue with the gates of the *inverse* of the target circuit,
   its wire `j` mapped to wire `qubits[j]`.
2. `W = prod` of `SELECT(q, 0)` over the ancilla wires `q = n .. n_w - 1`
   (stop at 0); `leak2 = 1 - W`.
3. Target circuit: `G = W * prod_j SELECT(qubits[j], 0)`. This is
   `|<t|a>|^2` when `k = n`, and `Fs = <t|rho|t>` when `k < n` and `W = 1`;
   `T = 1`.
4. `probabilities`: for every listed outcome `y`, starting again from the
   state after step 2, `p_y = W * prod_j SELECT(qubits[j], bit j of y)`. Then
   `sum_y |p_y - q_y| = sum over the listed y of |p_y - q_y| + (W - sum of the listed p_y)`.

Everything is a rational number, and the tests are those of section 8.1
with these values: `(W - tau^2) <= G` and its negation for `k = n`;
`W = 1 and 1 - tau^2 <= G`, resp. `W = 1 and G < 1 - tau`, for `k < n`;
`sum_y |p_y - q_y| <= 2 tau` and its negation; with `tau >= 0` and
`leak2 <= tau^2` for a pass, `leak2 > tau^2` as an alternative for a fail.
A test that does not hold is `invalid` (`not_proven`).

*Why.* Selecting the ancillas projects on `a`. `U_t^dagger` maps `|t>` to
`|0...0>`, so the probability of all zeros on the compared qubits after it is
`<t|rho|t>` for the reduced state `rho` there. A gate on the compared qubits
commutes with a measurement of the ancillas, which is why step 1 may apply
the inverse target before step 2. Outcomes that are not listed have
`q_y = 0`, and the `p_y` sum to `W`.

### 20.6 Equivalence claims

Both circuits in Clifford form, same width `n`.

| claim | test |
|---|---|
| `unitary`, `up_to_global_phase: true`, pass | `tau >= 0` and the two tableaux are equal |
| `unitary`, `up_to_global_phase: false`, pass | not available (`malformed`) |
| `unitary`, fail (either value of `up_to_global_phase`) | the two tableaux differ, `tau^2 < 2` and `(2 - tau^2)^2 > 2` |
| `measured`, pass | `tau >= 0`, and in the tableau of the circuit "inverse of `a`, then `b`" every `U Z_q U^dagger` is `(0, e_q, 0)` |

*Why.* Equal tableaux: `U_a^dagger U_b` commutes with every `X_q` and
`Z_q`, hence is a scalar, and the distance is exactly 0. *Different
tableaux:* then `V = U_b^dagger U_a` maps some `P` (an `X_q` or `Z_q`) to
`P' = V P V^dagger != P`. There is a unit vector `w` with
`|<w|V|w>|^2 <= 1/2`: if `P' = -P`, any `w` with `P w = w` (then `V w` is in
the `-1` eigenspace of `P`); if `P'` commutes with `P` and is not `+-P`, a
`w` with `P w = w`, `P' w = -w` (then `V w` has `P' = +1`); if they
anticommute, any `w` with `P w = w`, because the projectors
`(1 + P)/2`, `(1 + P')/2` satisfy
`(1+P)(1+P')(1+P)/8 = (1+P)/4`, so the overlap of the two `+1` eigenspaces is
at most `1/sqrt(2)`. By the bound of section 8.2 both distances are at least
`sqrt(2 - 2|v|) >= sqrt(2 - sqrt(2))` (about 0.765, attained by `s` against
the identity), and the test says `tau < sqrt(2 - sqrt(2))` without a square
root. *Measured:* `U_b U_a^dagger` commutes with every `Z_q`, hence is
diagonal.

## 21. Evidence `phase-polynomial`

```json
{"type": "phase-polynomial"}
{"type": "phase-polynomial", "witness": {"x": 0, "y": 1}}
```

For an `equivalence` of two circuits built from `x`, `cx`, `swap` and
diagonal gates. Such a circuit maps every basis state to a basis state with a
phase, `U|x> = e^(i Phi(x)) |A x + b>`, and the checker computes `A`, `b` and
`Phi` exactly, for angles of any kind.

| member | meaning |
|---|---|
| `witness` | Only for a fail claim about circuits with the same `A`, `b`: two Integers, basis states `0 <= x <= y < 2^n` (bit `q` is the input value of qubit `q`); `x = y` exactly when `up_to_global_phase` is `false`. |

### 21.1 Gate set and canonical form

The checker keeps, for every wire `q`, an *affine function* of the input
bits: a bit mask `m_q` and a bit `b_q`, the value of the wire being
`(m_q . x) + b_q mod 2`. Initially `m_q = e_q`, `b_q = 0`. It also keeps a
constant `gamma` and a coefficient `theta_p` for every non-zero mask `p` (a
*parity* `p(x) = p . x mod 2`), all angles `(r, d)` of 16.3, initially 0:

    Phi(x) = gamma + sum_p theta_p * p(x).

Gates (anything else is `invalid`, `gate_set`):

| gate | effect |
|---|---|
| `x` on `t`, no control | `b_t += 1` |
| `x` on `t`, one control `c` with value `v` | `m_t += m_c`, `b_t += b_c + 1 - v` |
| `swap`, no control | exchange the two wires' `(m, b)` |
| `z`, `s`, `sdg`, `t`, `tdg`, `p(l)` on `q`, any controls | add `alpha * L_1 ... L_j * B` with `alpha = pi`, `pi/2`, `-pi/2`, `pi/4`, `-pi/4`, `l` |
| `rz(th)` on `q`, `rzz(th)` on `q0, q1`, any controls | add `-th/2 * L_1 ... L_j` and `th * L_1 ... L_j * B` |
| `gphase(g)`, any controls | add `g * L_1 ... L_j` |

Here `B` is the affine function of the target wire (for `rzz` the sum of the
two wires' functions: mask `m_q0 + m_q1`, bit `b_q0 + b_q1`), and `L_i` is
the function of control `i` for a control value 1, and that function plus 1
for a control value 0. A product of more than 6 functions (controls plus
target) is outside the gate set.

*Adding `alpha * F_1 ... F_m`* (a product of `m >= 1` affine functions, as
integers 0 or 1): for every non-empty subset `S` of `{1..m}` add

    (-1)^(|S|+1) * alpha / 2^(m-1) * F_S,    F_S = sum of F_i, i in S, mod 2

and *adding `beta * F`* for an affine function `F = (mask, bit)` means: if
`bit = 0`, `theta_mask += beta`; if `bit = 1`, `gamma += beta` and
`theta_mask -= beta` (because `F = 1 - mask.x`); a term with `mask = 0` only
changes `gamma` (by `beta * bit`). For `m = 0`: `gamma += alpha`. This uses
`F_1 ... F_m = 2^(1-m) sum_S (-1)^(|S|+1) F_S` for bits. All arithmetic on
angles is exact, in pairs `(r, d)`; halving is exact.

### 21.2 Equal linear parts

The circuits have the same *linear part* when `(m_q, b_q)` agree for every
wire. If they do not, some basis state `x` is mapped to two different basis
states, so `<U_a x|U_b x> = 0` and both distances of section 8.2 are at
least `sqrt(2)`; the measured distance too.

### 21.3 Equal phases

With `Delta_p = theta_p(b) - theta_p(a) = (r_p, d_p)` for every mask `p`:

1. every `r_p` MUST be 0;
2. the *residue* is the set of `p` with `d_p` not an even integer (it is
   defined from the `d_p` alone, whether or not step 1 holds), with
   `d_p` reduced modulo 2 to `m_p / 2^(k_p)` in lowest terms. For every
   non-empty set `M` of input qubits, let

       c_M = sum over residue p with M inside the support of p and |M| <= k_p + 1
             of d_p * (-2)^(|M| - 1).

   Every `c_M` MUST be an even integer. (Only sets `M` inside the support of
   some residue `p` with `|M| <= k_p + 1` can be non-zero; a checker
   enumerates those.)

If both hold, `Phi_b(x) - Phi_a(x) = gamma_b - gamma_a` modulo `2 pi` for
every `x`, so `U_b = e^(i (gamma_b - gamma_a)) U_a`.

*Why this is exactly right.* `Phi_b - Phi_a - (gamma_b - gamma_a)` is
`R(x) + pi D(x)` with `R(x) = sum_p r_p p(x)` rational and
`D(x) = sum_p d_p p(x)` dyadic. It is a multiple of `2 pi` for every `x` iff
`R(x) = 0` and `D(x)` is an even integer for every `x`, because pi is
irrational. The functions `p(x) = (1 - (-1)^(p.x))/2` and the constant are
linearly independent, so `R = 0` iff every `r_p = 0`. For `D`, expand
`p(x) = sum over non-empty M inside supp p of (-2)^(|M|-1) x^M` (monomials
`x^M = prod of the bits in M`): `D(x) = sum_M c_M x^M` with the full sums
`c_M`, and an integer-valued function on bit strings is even everywhere iff
all its monomial coefficients are even integers (Moebius inversion). Terms
with `|M| >= k_p + 2` and terms of non-residue `p` contribute even integers
and are left out. Equal coefficients for every parity (the common case: the
residue is empty) need no expansion at all; the expansion is what recognises
identities such as `z(0) z(1) = cx(0,1) z(1) cx(0,1)`.

### 21.4 Tests

Comparisons with a cosine are made by `COS(r, d) ? bound` for a rational
`bound`: if `r = 0` and `2d` is an integer, `cos` is exactly 1, 0, -1 or 0
for `2d mod 4 = 0, 1, 2, 3`; otherwise `cos(r + pi d)` is irrational, and the
checker compares `(C -+ 1)/2^p` from `TRIG(r, d, p)` (18.2) with the bound
for `p = 64, 128, 256, 384` until one decides; if none does:
`unsupported` (`undecided`). A checker MUST decide whenever
`|cos(r + pi d) - bound| > 2^-380`. The angles compared here are sums over
the gates of both circuits, so their rational part can exceed the `2^32` of
16.3; within the limits of section 23 it stays below `2^60` (a gate adds
less than `3 * 2^32` in absolute value to `Phi(x)`), and `TRIG` holds as
stated for `|r| < 2^64`. A checker is never asked for `TRIG` outside that
range; one that finds itself there has an internal error (section 10), not a
verdict.

| claim | evidence | test |
|---|---|---|
| `measured`, pass | no witness | `tau >= 0` and equal linear parts (21.3 is not applied) |
| `unitary`, pass, `up_to_global_phase: true` | no witness | `tau >= 0`, equal linear parts, equal phases (21.3) |
| `unitary`, pass, `up_to_global_phase: false` | no witness | the same, and `cos(g) >= 1 - tau^2/2` for `g = gamma_b - gamma_a` (that is `|e^(ig) - 1| <= tau`) |
| `unitary`, fail | no witness | `tau < 0`, or: different linear parts and `tau^2 < 2` |
| `unitary`, fail, `up_to_global_phase: false` | witness `x = y` | equal linear parts and `cos(D(x)) < 1 - tau^2/2`, `D(x) = Phi_b(x) - Phi_a(x)` |
| `unitary`, fail, `up_to_global_phase: true` | witness `x < y` | equal linear parts, `tau^2 < 2` and `cos(D(y) - D(x)) < 2 (1 - tau^2/2)^2 - 1` |

`Phi(x)` is evaluated exactly from the canonical form. A witness on a pass
claim, or a witness that violates the conditions on `x` and `y`, is
`malformed`. A test that does not hold is `invalid` (`not_proven`).

*Why.* With equal linear parts `U_a^dagger U_b` is the diagonal matrix of the
`e^(i D(x))`. Its distance from the identity is `max_x |e^(i D(x)) - 1|`, and
`|e^(ig) - 1|^2 = 2 - 2 cos g`. Its distance from the multiples of the
identity is at least `sqrt(2 - 2|v|)` for `v = (e^(i D(x)) + e^(i D(y)))/2`,
the overlap of section 8.2 for the witness `(|x> + |y>)/sqrt(2)`, and
`|v|^2 = (1 + cos(D(y) - D(x)))/2`.

## 22. The source text (closing S3 for one source format)

In 1.0 the gate list of a certificate is tied to the user's circuit by a
hash only, and `valid` says nothing about how one became the other (S3 of
section 1). In 1.1 a circuit can carry the *text* of a program, and the
checker derives the gate list from that text by the rules of this section.

```json
"source": {
  "format": "qasm2-flat",
  "sha256": "...", "size": 71,
  "text": "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[2];\nh q[0];\ncx q[0],q[1];\n"
}
```

| member | meaning |
|---|---|
| `text` | Optional (feature `source-text`). The complete program, a JSON string. With it, `format` MUST be `"qasm2-flat"` (`malformed` otherwise), and `sha256` and `size` are those of the UTF-8 bytes of `text`. Without a `text`, `"format": "qasm2-flat"` is a name like any other and nothing is lowered. |

A checker MUST, for every circuit with a `text`:

1. verify `sha256` and `size` (`invalid`, `source_mismatch`);
2. lower the text by 22.1 to 22.3 with the certificate's `max_k`
   (`invalid`, `source_profile`, if the text is outside the profile);
3. verify that the result is exactly the circuit: the same `num_qubits`, and
   a gate list whose canonical form (section 2) is that of `gates`
   (`invalid`, `source_mismatch`, otherwise).

Then the statement that `valid` makes is about the program: *the circuit
this text denotes, under the rules of this section, satisfies the claim.*
The wires of the certificate are the qubits of the program in the order of
22.1, and the claim's `qubits`, `logical_qubits` and witnesses refer to them.
The report of a checker says for which circuits the text was checked. If a
source file is passed as well (section 4), its bytes must be those of `text`.

What remains outside is stated in 22.4.

### 22.1 Programs

The profile is a subset of OpenQASM 2.0, defined on characters and tokens so
that every checker reads a text the same way. Anything this section does not
allow is outside the profile.

**Characters.** The text consists of the characters U+0020 to U+007E, tab
(U+0009), line feed (U+000A) and carriage return (U+000D); any other
character is outside the profile. *White space* is space, tab, line feed and
carriage return. A comment runs from `//` up to, not including, the next line
feed (or to the end of the text) and is removed first.

**Tokens.** What remains is a sequence of tokens, taken greedily from left to
right (each token is the longest one that matches at its position); white
space may stand between any two tokens, is required nowhere except where two
tokens would otherwise read as one, and is not allowed inside a token:

| token | form |
|---|---|
| word | `[A-Za-z][A-Za-z0-9_]*` |
| number | `NUMBER` of 22.2, at most 64 characters |
| string | `"qelib1.inc"`, exactly these characters |
| punctuation | `[` `]` `(` `)` `,` `;` `->` `+` `-` `*` `/` |

A character at which none of these starts (`_`, `"` before anything else
than `qelib1.inc"`, `{`, `=`, ...) puts the text outside the profile.
Greedy means that the tokens are decided by the characters alone, before any
grammar:

- `OPENQASM2.0;` is the word `OPENQASM2` and the number `.0`, not the header:
  outside the profile. The header needs white space (or a comment) between
  `OPENQASM` and `2.0`. Likewise `qregq[1];` is the word `qregq`.
- `rx(pi)q[0];`, `include"qelib1.inc";` and `measure q->c;` need no white
  space: no token can absorb the next character.
- a run of digits, `.` and exponent that forms a number is one token however
  long it is; if it has more than 64 characters it is not a token of the
  profile and the text is outside (it is not split into shorter numbers).
- `1e` and `1e+` are the number `1` followed by the word `e` (and `+`):
  the exponent part belongs to a number only when it is complete.

An *integer* is a number token of the form `0` or `[1-9][0-9]{0,8}` (no sign,
no leading zero, at most 9 digits; `1.0`, `1e0` and `01` are not integers).
A *statement* is the (non-empty) run of
tokens before a `;`; the last token of the text is a `;`. In order:

1. `OPENQASM 2.0` (required, first: exactly two tokens, the word `OPENQASM`
   and the number token `2.0`; `2`, `2.00` and `2.0e0` are other tokens and
   outside the profile);
2. optionally `include "qelib1.inc"` (second; the file is not read: the
   gates are those of 22.3, with or without this statement);
3. any number of the following, in any order except as noted.

| statement | meaning |
|---|---|
| `qreg NAME [ SIZE ]` | declares `SIZE >= 1` qubits; they are numbered consecutively in the order of the declarations, starting at 0. Every `qreg` comes before the first `barrier`, `measure` or gate statement (`id` included). At most 16384 qubits in all, at least 1. |
| `creg NAME [ SIZE ]` | declares classical bits (`SIZE >= 1`); otherwise ignored. |
| `barrier ARGS` | ignored. Its operands must be one or more qubit operands; nothing else is asked of them: they may repeat, overlap, be whole registers of different sizes and name measured qubits. |
| `measure QARG -> CARG` | one qubit operand and one classical operand: both a single bit, or both whole registers of equal size. The qubits become *measured*; nothing else happens. A qubit may be measured more than once, and classical bits are not tracked (two measurements may write the same bit). |
| `GATE ARGS` or `GATE ( EXPRS ) ARGS` | a gate of 22.3. A gate with parameters in the table of 22.3 has the second form, with exactly that many expressions of 22.2 separated by commas; a gate without parameters has the first form, without parentheses (`h() q[0]` and `h(1) q[0]` are outside the profile, and so is `GATE ( )` for every gate). |

The first word of a statement decides which row applies; `SIZE` and `INDEX`
are integers. `NAME` is a word that starts with a lower-case letter and is
not reserved, declared once (`qreg` and `creg` share one name space). The
*reserved words* are

- the keywords and functions of OpenQASM 2.0: `OPENQASM`, `include`, `qreg`,
  `creg`, `gate`, `opaque`, `barrier`, `measure`, `reset`, `if`, `U`, `CX`,
  `pi`, `sin`, `cos`, `tan`, `exp`, `ln`, `sqrt`;
- every statement name of the table in 22.3 (`id`, `x`, ..., `cu`);
- the remaining gate names of `qelib1.inc`: `u0`, `rxx`, `rccx`, `rc3x`,
  `c3sqrtx`.

A declaration of a reserved word (`qreg pi[1];`, `creg x[2];`,
`qreg gate[3];`) is outside the profile, so a word in an operand position is
never also a keyword or a gate, and no reader has to choose. Names are case
sensitive (`qreg cX[1];` is allowed). An operand is `NAME` (the
whole register) or `NAME [ INDEX ]` with `INDEX < SIZE`; `ARGS` is one or
more operands separated by commas; a qubit operand names a `qreg`, a
classical operand a `creg`. A gate whose operands include whole registers is
applied once for each index `i = 0, 1, ..., SIZE - 1`, in this order, with
every whole register replaced by its `i`-th qubit; all whole registers in
one statement have the same size. The operands of one application are
distinct qubits. (These two rules are for gates; a `barrier` is not
applied.) A gate (`id` included) on a measured qubit is outside the
profile (measurements are final). Everything else (an empty statement, `gate`
and `opaque` definitions, `reset`, `if`, other includes, a second
`OPENQASM` or `include` statement) is outside the profile.

**Bounded work.** A program of a few bytes can stand for many gates
(`cx a, b;` on two registers of 8192 qubits). A checker compares the result
with the circuit's `gates`, so it MUST stop as soon as the lowering has more
gates than `gates` has (`invalid`, `source_mismatch`); a text is never a
reason to do more work than the gate list it has to equal.

### 22.2 Parameter expressions

Grammar, on the tokens of 22.1 (`pi` is the word `pi`):

    expr := term (('+' | '-') term)*
    term := atom (('*' | '/') atom)*
    atom := ('-' | '+')* (NUMBER | 'pi' | '(' expr ')')
    NUMBER := (DIGITS ['.' [DIGITS]] | '.' DIGITS) [('e' | 'E') ['+' | '-'] DIGITS]

Parentheses are nested at most 32 deep (outside the profile beyond). The
parentheses counted are those of `atom`; the pair around the parameter list
of a gate is not one of them: `rx((((1)))) q[0]` has depth 3, and 32 pairs
around the `1` are allowed where 33 are not.

Evaluation is in IEEE 754 binary64 with round-to-nearest-even: a `NUMBER` is
the double nearest to its decimal value (correctly rounded, as
`strtod`/Python `float` do), `pi` is the double `400921fb54442d18`, `+ - * /`
are the binary64 operations applied left to right as the grammar groups
them, and each `-` in front of an atom flips the sign of its value (so the
signs apply to the atom alone: `-pi/2` is `(-pi)/2`). A `NUMBER` whose
nearest double is not finite (an overflow such as `1e999`), a division whose
divisor is zero (either sign), and an operation whose result is not finite
are outside the profile, also when a later operation would give a finite
value (`1/1e999`). Functions and `^` are outside the profile.

The resulting double is read as an angle by 16.3 (with the `gphase`
tolerance only for the fourth parameter of `cu`). A double that 16.3 puts
outside the format (rule 3 with `|X| >= 2^32`) puts the text outside the
profile (`source_profile`).

### 22.3 Gates

Operands are controls first, then targets, in the order written. Controls
have value 1 and are written to `c` sorted by qubit.

| statement | parameters | operands | gate(s) of the vocabulary |
|---|---|---|---|
| `id` | | t | none |
| `x` `y` `z` `h` `s` `sdg` `t` `tdg` `sx` `sxdg` | | t | the same name |
| `swap` | | t, t | `swap` |
| `cx`, `CX`; `cy`; `cz`; `ch`; `csx` | | c, t | `x`; `y`; `z`; `h`; `sx` with one control |
| `ccx`; `c3x`; `c4x` | | 2, 3, 4 controls, t | `x` |
| `cswap` | | c, t, t | `swap` with one control |
| `p`, `u1` | l | t | `p(l)` |
| `rz`; `rx`; `ry` | th | t | `rz(th)`; `rx(th)`; `ry(th)` |
| `rzz` | th | t, t | `rzz(th)` |
| `u3`, `u`, `U` | th, f, l | t | `u(th, f, l)` |
| `u2` | f, l | t | `u([1, 1], f, l)`: the first angle is exactly `pi/2`, without `f` |
| `cp`, `cu1`; `crz`; `crx`; `cry` | 1 | c, t | `p`; `rz`; `rx`; `ry` with one control |
| `cu3` | th, f, l | c, t | `u(th, f, l)` with one control |
| `cu` | th, f, l, g | c, t | `u(th, f, l)` with one control, then `gphase(g)` with the same control: always two gates, also when `g` is zero (then `gphase([0, 0, f])`) |

A statement produces exactly the gates of its row, for every value of its
parameters: nothing is merged, simplified or left out because an angle is
zero (`rz(0) q[0]` is the gate `rz([0, 0, f])`; only `id` produces none). A
generator that wants a program text to be the source of a gate list (S3a)
has to write the gate list this table gives, gate for gate.

The matrices are those of section 4, not those of any `qelib1.inc`: for
example `rz(th)` here is `diag(e^(-i th/2), e^(i th/2))` and `u1(l)` is
`diag(1, e^(i l))`. (These are the gates Qiskit loads for these names.)

### 22.4 What the source text does and does not establish

| | statement | who establishes it |
|---|---|---|
| S3a | The gate list is the circuit the embedded text denotes under 22.1 to 22.3. | The checker. |
| S3b | The embedded text is the program the user means. | The user: by reading it, by comparing its hash with their own file (the checker does this when the file is passed), or by loading it in a tool of their choice. |
| S3c | Another tool reads that text as the same circuit. | Not the checker. The profile is small so that this can be audited once: no definitions, no includes that matter, one table of gates, one arithmetic. |

So for a program that is in the profile, written by the user, the chain is
closed: file bytes (hash) = text; text -> gate list (checker); gate list ->
claim (checker). For any other source (a `QuantumCircuit` object, OpenQASM 3,
a Python file, a program with gate definitions or measurements in the
middle) a generator can *export* the circuit it analysed to a program in the
profile and embed that; the certificate then proves the claim about the
exported program, and whether that program is the user's circuit is S3b for
the user to settle, with a plain text to settle it on. `context` says which
of the two a text is (24). A gate list without a program in the profile (an
`iswap`, an `r`, a global phase, a control with value 0, more than 4
controls, an angle without `f`) has no text, and S3 for it is as in 1.0.

## 23. Limits and work (1.1)

The limits of section 11 on file size, nesting depth, Integer strings and
gates per circuit apply. `num_qubits` is at most 64 without `wide` and 16384
with it. The simulation rows of section 11 apply to the 1.0 evidence types;
for 1.1 evidence (exceeding one is `unsupported`, `resource_limit`):

| evidence | limits |
|---|---|
| `interval` | `p <= 384`; a state simulation has `n <= 16` wires, a unitary `n <= 8` |
| `symbolic` | `n <= 7`; at most 8 symbols; at most 4096 grid points; `4^n d <= 2^22` and `4^n d^2 <= 2^26` with `d = N*/2` |
| `stabilizer-tableau`, `phase-polynomial` | `n <= 16384` |
| all | total work `W <= 2^32`, as below |

With `L(b) = floor(b/64) + 1`, `g(c)` the number of gates of a circuit `c`
and `n` its number of wires:

| evidence, claim | `W` |
|---|---|
| `interval`, state | `I(circuit)` (`+ I(target circuit)`), or `I(circuit) + Pq + 2^k * L(bits(D))` with `probabilities` |
| `interval`, equivalence pass | `2^n * (I(a) + I(b))` |
| `interval`, equivalence fail | `I(a) + I(b)` |
| `symbolic` | `(prod K_j) * 2^n * (S*(a) + S*(b))` |
| `stabilizer-tableau`, state | `B(g(circuit) + 2 g(target circuit), n_w) + sel * 4 n_w L(2 n_w)` (`+ Pq` with `probabilities`) |
| `stabilizer-tableau`, equivalence | `B(2 g(a), n) + B(2 g(b), n)` |
| `phase-polynomial` | `(terms(a) + terms(b) + monomials + 2n) * L(n)` |

- `I(c) = (G_e(c) + 1) * 2^n * 8 * L(p)^2`;
- `S*(c) = (g(c) + 1) * 2^n * (N*/2) * 4` (the `S` of section 11 at ring
  order `N*`);
- `B(g, n) = (16 g + 4 n) * L(2n)`; `sel` is the number of `SELECT`
  operations: `(n_w - n) + k` with a target circuit,
  `(n_w - n) + k * (number of entries)` with `probabilities`;
- `Pq`: the long-integer work on a `probabilities` target, whose
  denominators nothing else bounds (as `P` in section 11). With the entries
  `q_1, ..., q_m` in the order listed, `b_i` the denominator of `q_i`,
  `D_0 = 1`, `D_i = lcm(D_(i-1), b_i)`, `D = D_m` and `bits` as in section 11:
  `Pq = sum over i = 1..m of (floor((bits(D_(i-1)) + bits(b_i)) / 64) + 1) + 2 m L(bits(D))`;
- `terms(c)`: 1 for every `x` and `swap`; for a diagonal gate, the number of
  terms 21.1 adds: `2^m - 1` for each product of `m >= 1` functions, 1 for
  `m = 0` (so `rz` with `j` controls counts `(2^j - 1 or 1) + 2^(j+1) - 1`);
- `monomials`: for a pass claim with `compare: "unitary"` and equal linear
  parts, the number of pairs `(p, M)` that 21.3 enumerates,
  `sum over residue p of sum_{i=1..min(w_p, k_p+1)} binomial(w_p, i)` with
  `w_p` the weight of `p`; 0 otherwise (a fail claim, a `measured` claim,
  different linear parts). It does not depend on `tau` or on whether every
  `r_p` is 0: the residue is defined from the `d_p` alone (21.3).

As in section 11, a checker MUST NOT refuse a certificate for work when `W`
is within its budget and MUST NOT return `valid` when it is not. `W` is a
function of the certificate, not of how far a checker gets: the `sel` of a
`stabilizer-tableau` state claim counts every `SELECT` of 20.5, also those a
checker skips after one has returned probability 0. `terms` and
`monomials` are known only after the canonical forms are built; a checker
charges them as they arise, and building the canonical forms costs
`terms * L(n)` at most. Likewise `Pq` is known only as the entries of a
`probabilities` target are read.

## 24. Emitting 1.1 certificates from qassert (informative)

- **When.** A 1.0 certificate comes from the exact engine, as in section 13.
  When a certificate is asked for and the check ends with pass or fail but
  without one (another engine ran, the angles are not on the grid, the
  circuit is too wide), qassert tries the 1.1 evidence types on the circuits
  *as given* and attaches a certificate if one of them proves the same
  verdict. The verdict and confidence of the result are not changed;
  `details.certificate` has `"version": "1.1"`, the evidence type, the names
  of the circuits with a source text and a note that the certificate proves
  the verdict by itself. With `--certificate` and no `--engine`, the CLI (and
  the MCP server) run the exact engine first and, if it cannot take the
  circuits, the default engine.
- **What is covered.** `equiv` of two static circuits of equal width without
  measurements, layouts or qubit maps; `assert_state` of such a circuit
  against a named state, a target circuit or exact probabilities. A gate is
  recognised by its class, as the exact engine does (section 13): a Qiskit
  standard gate of the vocabulary is written as that gate, a standard
  controlled gate as its base gate with controls (any control state), and
  every other gate is expanded through its definition, down to such gates. A
  gate that only has the *name* of a standard gate (a `gate h a { ... }` of
  the user's program, a `to_gate()` labelled `s`) is expanded like any other
  definition, and a gate given by a floating-point matrix has no certificate.
- **Angles.** Every float is read by 16.3 with `max_k = 10`.
- **Order of evidence.** Equivalence: `phase-polynomial`, then
  `stabilizer-tableau`, then `symbolic` if it needs at most 32 exact
  evaluations, then `interval` (`p = 128`), then `symbolic` up to 256
  evaluations. State: `stabilizer-tableau`, then `interval`. Scope `float` is
  tried first, then `interpreted`.
- **Margins.** qassert decides with its own implementation of sections 18 to
  21 (`qassert.core._certprove`) and issues an `interval` certificate only
  when that proves the test. Its fixed-point procedure is the reference
  procedure, so its vector is within `eps` of the true one and a certificate
  it issues is one every conformant checker can prove whenever the test
  holds with the further margin `e` of 18.5; borderline cases, where a
  checker with different rounding answers `undecided`, lie within about
  `G_e * 2^(n/2 - 120)` of the tolerance.
- **Symbols.** Angles in radians whose ratio is a fraction with numerator and
  denominator at most 64 share a symbol; no other relation is looked for.
- **Witnesses.** `interval`: the best of the basis states and the pairs
  `(|x> + i^s |y>)/sqrt(2)` by a floating-point search, then verified.
  `phase-polynomial`: `x = 0` and the lowest bit of up to 128 parities.
- **Budgets.** qassert builds an `interval` certificate only if the work of
  section 23 is below `2^28` and a `symbolic` one only up to 256 exact
  evaluations, so that it takes seconds; these are its own caps, not limits
  of the format. The other two are built up to the checker's budget of
  `2^32`, which a state claim about a Clifford circuit reaches at about 3000
  qubits (an equivalence of Clifford or CNOT+phase circuits does not reach it
  below the width limit for circuits of ordinary length). After a check by
  another engine, the pass test of section 21.3 expands at most `2^18`
  monomials (again qassert's own cap; `engine="phasepoly"` goes to the
  `2^22` of the format). The proof engines (`engine="tableau"`,
  `"phasepoly"`, `"interval"`, `"symbolic"`) take on a proof only if `W` is
  within `2^32`, the `symbolic` grid included, so that every decision they
  make has a certificate a checker accepts.
- **File size.** A certificate that would be larger than 64 MiB with its
  program text (section 11) is written with the text qassert writes in place
  of a larger text of the caller, then without a text; `context.sources` says
  which.
- **Source text.** For every circuit: the caller's own program text if it is
  in the profile and lowers to the gate list (the CLI and the MCP server
  pass the text of an OpenQASM 2 input), else the program
  `qassert.core._certsource.export` writes for the gate list (angles as the
  shortest decimal that parses back to the same double), else none.
  `context.sources` says which. A 1.0 certificate of the exact engine gets
  the text as well, by default since qassert 0.3.0, which makes it a 1.1
  file that a 1.0 checker does not accept; `Request(link_source=False)`,
  `--no-certificate-source` (MCP `certificate_source: false`) keeps it a 1.0
  file (`--certificate-source`, the opt-in before 0.3.0, is accepted and does
  nothing). When no circuit has a program in the profile, or the text would
  put the certificate beyond the limits of section 11, the 1.0 certificate
  is emitted unchanged apart from `context.sources`, which says for each
  circuit why it has no text; `details.certificate.source_text` and
  `source_not_linked` say the same in the result. The linked certificate has
  the claim and evidence of the 1.0 one, so it proves the same verdict.
- **Gate lists follow 22.3.** So that a caller's text can be the source,
  qassert writes the gate list that 22.3 gives for the gates it recognises:
  in particular a `CUGate` is `u` with one control followed by the
  controlled `gphase`, also when its fourth parameter is zero.
- **Idle wires.** The exact engine compares two circuits on the wires that
  at least one of them touches (section 13), so its certificate can have
  fewer wires than the caller's program, and no program with the caller's
  `qreg` lowers to it. When a source text is asked for, qassert therefore
  puts the idle wires back: the gate lists are renumbered to the full
  register, and the evidence is carried over (a `phase` power is unchanged;
  `row_phases` are repeated for the rows that differ only in idle bits; a
  witness keeps its bits on the original qubits, with 0 on the idle ones).
  This is done when the wider certificate stays within the limits of
  section 11; otherwise the 1.1 evidence types are tried on the circuits as
  given, and if none proves the verdict the narrow certificate is kept and
  `context.sources` says that its text is not the caller's and why.

## 25. Examples (1.1)

[`docs/examples/v1.1/`](examples/v1.1/), written by hand and verified with a
throwaway checker written from part II (not qassert's code);
[`docs/examples/v1.1/emitted/`](examples/v1.1/emitted/) has certificates
qassert emits. Each reasoning below can be redone on paper.

| file | claim | by hand |
|---|---|---|
| `ghz100-probabilities-pass.json` | `h(0)`, `cx(i, i+1)` on 100 qubits gives outcomes `0...0` and `1...1` with probability 1/2 each (`stabilizer-tableau`, `wide`) | Stabilizers `X...X` and `Z_i Z_(i+1)`. Selecting `Z_0 = +1` is random (1/2) and leaves `Z_0`; every further `Z_i` is then determined: `p_0 = 1/2`, likewise `p_(2^100-1)`; the sum of `|p - q|` is 0. |
| `cz-hcxh-wide-equiv-pass.json` | `cz(0, 99)` equals `h(99) cx(0, 99) h(99)` on 100 qubits | Both map `X_0 -> X_0 Z_99`, `X_99 -> Z_0 X_99`, `Z -> Z`: equal tableaux. |
| `s-vs-identity-equiv-fail.json` | `s` is not the identity up to a phase, `atol = 1e-8` | `S X S^dagger = Y != X`; `tau^2 < 2` and `(2 - tau^2)^2 > 2`. |
| `rzz-cx-rz-cx-equiv-pass.json` | `cx rz(0.3) cx = rzz(0.3)`, phase included, on qubits 0 and 199 of 200 (`phase-polynomial`, angles in radians) | Both: linear part the identity, `gamma = -0.15`, `theta_(x0+x199) = 0.3`. |
| `zz-residue-equiv-pass.json` | `z(0) z(1) = cx(0,1) z(1) cx(0,1)` | `Delta = pi (x0+x1) - pi x0 - pi x1`: residue with `d = 1, 1, 1`; `c_{0} = 1 - 1 = 0`, `c_{1} = 0`, `c_{0,1} = -2`: all even. |
| `t-vs-s-equiv-fail.json` | `t` and `s` differ up to a phase | witness `x = 0`, `y = 1`: `D(1) - D(0) = pi/4`, `cos(pi/4) = 0.707 < 2 (1 - tau^2/2)^2 - 1`. |
| `rz-sum-interval-equiv-pass.json` | `rz(0.3) rz(0.4)` equals `rz(0.7)` within `1e-8` (the doubles do not add up exactly: no exact proof exists) | Diagonal: the angles differ by `5.6e-17`, so `sqrt(Q)` is about `4e-17`, `e` about `4e-37`. |
| `rz-vs-rz-interval-equiv-fail.json` | `rz(0.3)` and `rz(0.31)` differ | witness `(|0> + |1>)/sqrt(2)`: `v = cos(0.005)`, `|v|^2 = 0.999975 < (1 - tau^2/2 - e)^2`. |
| `hrzh-rx-symbolic-equiv-pass.json` | `h rz(0.3) h = rx(0.3)` exactly (`atol = 0`, `up_to_global_phase: false`), for the double `0.3` | One symbol `w = 0.15` (half the double), both coefficients 1. The phase counts, so `K = 1 - (-1) + 1 = 3`, `N_1 = 4`: `h rz(pi t) h = rx(pi t)` for `t = 0, 1, 2`, each an identity between matrices with entries in `R_8`. |
| `rx-state-interval-pass.json` | `rx(0.3)` on `|0>` equals the state of `h rz(0.3) h`, up to a phase | Both are `cos(0.15)|0> - i sin(0.15)|1>`: `h rz(th) h|0> = h (e^(-i th/2)|0> + e^(i th/2)|1>)/sqrt(2)`. Phase counted (`up_to_global_phase: false`). |
| `bell-source-text-pass.json` | the program `u2(0, pi) q[0]; cx q[0], q[1]; measure q -> c;` (text embedded) gives outcomes `00` and `11` with probability 1/2 each (`stabilizer-tableau`) | The text lowers to `u([1, 1], [0, 0, f], [1, 0, f])` and `x` on 1 controlled by 0 (22.3; the doubles `0` and `pi` are read by 16.3; the measurement is dropped). `u(pi/2, 0, pi)` is in Clifford form: `S^2`, `ry(pi/2)`, nothing. |
| `invalid/cz-vs-cx-stabilizer-pass.json` | pass claimed for `cz` against `cx` | tableaux differ: `not_proven`. |
| `invalid/symbol-relation.json` | the symbolic example with coefficient 2 | `2 * 2 * 0.15 != 0.3`: `symbol_relation`. |
| `invalid/rz-interval-false-pass.json` | pass claimed for `rz(0.3)` against `rz(0.31)` | `sqrt(Q) = 0.007 > tau + e`: refuted, `not_proven`. |
| `invalid/source-text-mismatch.json` | the Bell example with a gate list that has an extra `z` | `source_mismatch`. |
| `invalid/t-in-clifford.json` | a `t` gate with `stabilizer-tableau` evidence | `gate_set`. |

A 1.0 checker returns `unsupported` for every file in this directory.

## 26. Rewrite proofs (now part III)

What 1.1 does not cover is an exact equivalence of wide circuits that are
neither Clifford nor of the form of section 21: a Clifford+T circuit on 50
qubits against its optimised version. This section used to hold the plan for
a certificate that carries a *derivation*, a sequence of rewrite steps that a
checker verifies one by one, reserved as evidence `zx-rewrite`. It is
specified in part III (sections 29 to 37), as version 1.2, and is not part of
1.1: a 1.1 checker answers `unsupported` for it (29.1).

Still reserved, and in no version: `decision-diagram` evidence, claims for
measured failures and for dynamic circuits, and source profiles for programs
with gate definitions and for OpenQASM 3.

## 27. Rationale (1.1)

**Why three statuses for approximate tests.** With enclosures, "the test did
not come out" is not "the claim is false". Making `invalid` mean "refuted"
and giving the rest its own `unsupported` reason keeps two checkers with
different rounding from ever contradicting each other, without prescribing
their arithmetic bit by bit.

**Why one global error bound instead of interval arithmetic per amplitude.**
Intervals around each amplitude grow by a constant factor per rotation (the
wrapping effect), so their width is exponential in the depth. A unitary does
not enlarge the Euclidean error of the whole vector, so one number, growing
linearly with the gate count, is both tighter and simpler; and the tests of
section 8 are Lipschitz in exactly that norm, as section 9 already used.

**Why angles in radians are rationals, not floats.** The format has no
floats (section 2); a double is a rational, and writing it as one makes the
certificate's circuit *the* float circuit, with `delta = 0`.

**Why `symbolic` needs no independence statement.** Proving the identity for
all values of the symbols is stronger than needed and needs no number
theory; that the values are what the certificate says is one rational
equation per angle. (pi enters only in section 21.3, as "irrational".)

**Why the tableau and phase-polynomial checkers recompute everything.** Both
canonical forms are cheap to compute and have no short independent proof, so
the evidence is empty and the checker's work is the proof, as for
`recompute` in 1.0.

**Why a `requires` list.** New syntax inside existing members (an angle
object, a qubit number above 63) would be `malformed` to a 1.0 checker, and
`invalid` for a file that a 1.1 checker finds `valid` would break agreement.
A new top-level member is something 1.0 already answers with `unsupported`.

**Why the source text is OpenQASM 2 without definitions.** It is the largest
subset that needs no semantics beyond a table: no scoping, no parameter
substitution, no classical control. Everything else can be exported to it,
and the exported text is something a person can read and another tool can
load.

## 28. Clarifications within 1.1

The points below were open to more than one reading when part II was first
written; an independent checker (qucert) found them by implementing the
text. Each is now settled in the section named, in favour of the reading
that is sound and rejects rather than guesses. They are clarifications: the
version stays 1.1, no certificate that a conformant generator issued under
the earlier text changes its status, and the examples of section 25 are
unchanged.

| point | settled as | section |
|---|---|---|
| a 1.1 evidence type or `requires` in a 1.0 file | the file is checked by part I alone: `unsupported` (`evidence_type`, `unknown_member`), not `malformed` | 16.1, 16.2 |
| minor version 1 or higher | `requires` is required, also when empty; a minor above 1 is processed by the rules of 1.1 | 16.1 |
| order of the first checks | version, unknown top-level member, unknown feature (also in an otherwise malformed list), then the rest | 16.1 |
| an unknown member of an angle object, of `evidence`, of a witness, of a `source` | `unsupported` (`unknown_member`) | 16.1, 16.3 |
| `{"rad": 0, "f": negative zero}` | accepted: the values are equal | 16.3 |
| `precision` out of range | below 64 `malformed`, above 384 `unsupported` (`resource_limit`) | 18 |
| `interval`, state claim with `k < n` | no ancillas, for a `probabilities` target as for a circuit target | 18.4 |
| `interval`, equivalence pass, modulus of `phase` | used as given; `kappa` accounts for it | 18.5 |
| number and form of symbols | none `malformed`, more than 8 `unsupported` (`resource_limit`); any Rational | 19 |
| `gphase` in `stabilizer-tableau` evidence | without controls: no primitive, with any angle (`k >= 2` and `{"rad": ...}` included); with controls: outside the gate set, with any angle | 16.2, 20.2, 20.4 |
| `phase-polynomial`: when `monomials` counts | pass claims with `compare: "unitary"` and equal linear parts, whatever `tau` and the `r_p`; not `measured` claims | 21.3, 21.4, 23 |
| `TRIG` for `|r| >= 2^64` | cannot arise within the limits; an internal error, not a verdict | 21.4 |
| work `W` of a tableau state claim, and `Pq` | a function of the certificate: skipped `SELECT`s count; charged as the entries are read | 23 |
| source `format` | a `text` needs `qasm2-flat` (`malformed` otherwise); the name without a text is only a name | 22 |
| tokens | greedy, decided before the grammar: `OPENQASM2.0` is not the header; a number of more than 64 characters is outside the profile | 22.1 |
| register names | not a reserved word: OpenQASM 2.0 keywords and functions, the statement names of 22.3, the other gate names of `qelib1.inc` | 22.1 |
| `barrier` operands | one or more qubit operands; repeats, different register sizes and measured qubits are allowed | 22.1 |
| repeated measurement | allowed; classical bits are not tracked | 22.1 |
| parentheses of a gate without parameters | none: `h() q[0]` is outside the profile | 22.1 |
| nesting depth of parentheses | counts the parentheses of `atom`, not the pair of the parameter list | 22.2 |
| a parameter of magnitude `2^32` or more that is not read as `[m, k, f]` | the text is outside the profile (`source_profile`) | 22.2 |
| `cu` with a zero fourth parameter, zero angles in general | every statement produces exactly the gates of its row; `cu` always its `gphase` | 22.3 |

Readings of part I that conformant checkers share, recorded here because
part I itself is not edited: the nesting depth of section 11 counts
containers, the certificate object being depth 1; the 5000 characters of an
Integer string include a minus sign; the `m` of an angle satisfies
`|m| < 2^63`; `generator`, when present, has string members `name` and
`version` and may have others; a `circuit` target's `logical_qubits` equals
the number of compared qubits; when a target circuit leaves a target ancilla
outside `|0>`, neither verdict is proven; evidence of a known type that is
not the form the claim takes is `malformed`; and a source file passed for a
circuit without a `source` member is `source_mismatch`.

Two changes on the generator's side accompany these (section 24): qassert's
gate list for a `CUGate` always has the controlled `gphase`, and a
certificate of the exact engine that is given a source text keeps the idle
wires of the caller's register.

# Part III: version 1.2

Sections 29 to 38 are version 1.2. They add to parts I and II and change
nothing in them: a file with `"qucert_version": "1.0"` or `"1.1"` is checked
exactly as before, and a 1.2 checker returns for it what a 1.0 or 1.1 checker
returns (29.1).

What 1.1 does not cover is an exact equivalence of circuits that are wider
than 8 qubits and neither Clifford circuits nor of the form of section 21: a
Clifford+T circuit on 50 qubits against its optimised version, a circuit with
Toffoli gates against its decomposition. Version 1.2 adds one evidence type
for that:

| | what | section |
|---|---|---|
| evidence `zx-rewrite` | an `equivalence`, verdict `pass`, up to a global phase: a *derivation*, a sequence of rewrite steps of the ZX calculus that the checker replays one by one. Any gate of the vocabulary (at most 6 qubits per controlled gate), any angles, up to 16384 wires | 30 to 34 |

The certificate holds no diagram. The checker builds the ZX diagram of
"circuit `a`, then the inverse of circuit `b`" itself, by a fixed translation
(section 31), applies the steps (section 32), each of which it tests before it
applies it, and accepts when what is left is `n` bare wires (section 33).
Every step is an equation between linear maps up to a factor that is never
zero, so the circuit "`a`, then the inverse of `b`" is a multiple of the
identity. Nothing but integers and rationals is involved, and there are no
approximate tests.

A derivation is *found* by a search (section 35). The format says nothing
about the search: a derivation that does not exist, or that a generator does
not find, is no certificate, and no statement about the circuits.

Contents of part III: 29 the 1.2 file · 30 diagrams · 31 the translation ·
32 the rules · 33 evidence `zx-rewrite` · 34 limits and work · 35 emitting
from qassert · 36 examples · 37 rationale · 38 clarifications within 1.2.

## 29. The 1.2 file

### 29.1 Version and `requires`

A file that uses anything of part III has `"qucert_version": "1.2"`, and its
`requires` (16.1) has one more feature:

| feature | the file has |
|---|---|
| `zx-rewrite` | evidence of type `zx-rewrite` (33) |

The rules of 16.1 hold with this table added to the table of 16.1: in a file
with minor version 2 or higher, `requires` MUST be exactly the set of the
features of both tables that the file uses (`malformed` otherwise), sorted
by byte order (`rational-angles`, `source-text`, `wide`, `zx-rewrite`). A
generator SHOULD write the lowest version that has everything the file uses:
1.2 only for a file with evidence `zx-rewrite`. That is a rule for
generators. A checker checks a file with minor version 2 and evidence of
part I or II as it checks one with minor version 1.

**Which part applies.** As in 16.1, the minor version decides, and nothing
else:

- minor version 0: part I alone; minor version 1: parts I and II. For such a
  file a 1.2 checker returns what 16.1 says. In particular, in a file with
  minor version 1 the name `zx-rewrite` in `requires` is a name that is not
  in the table of 16.1: `unsupported` (`feature`); and evidence of type
  `zx-rewrite` (which then cannot have its feature) is `unsupported`
  (`evidence_type`) when the file passes the checks that come before the
  evidence (below). Neither can be `valid`.
- minor version 2 or higher: parts I, II and III. A minor version above 2 is
  processed by the rules of 1.2; what such a file has that 1.2 does not
  define is answered member by member, as `unsupported`.

The order of checks of 16.1 is unchanged; in step 3 the names a 1.2 checker
knows are the four above when the minor version is 2 or higher, and the three
of 16.1 when it is 1.

**The rest of the order.** Step 4 of 16.1 is "the rest, as in section 10",
and section 10 recommends an order without requiring it. For a file with
minor version 2 or higher the order is required, so that two checkers give a
file that is wrong in two places the same result. After steps 1 to 3 of 16.1:

- (a) *the top level*: every required member is there; `requires` is a
  sorted list of distinct strings; `generator` and `context` have their form;
  `circuits` is an object with one or two members, each with a circuit name
  and an object as its value;
- (b) *the hashes*: the top-level `sha256`, then that of each circuit;
- (c) *the angle rule*: `angle_rule`, its name and `max_k`;
- (d) *the circuits*: everything section 4 and 16.3 say of each circuit, its
  `source` member and its gates, with `num_qubits` up to 16384; and then
  `requires`: it is exactly the set of the features the file uses, `wide`
  and `zx-rewrite` among them;
- (e) *the angles read from floats* (section 5);
- (f) *the ring order* (section 6);
- (g) *the source texts* (section 22);
- (h) *the claim and the evidence* (section 33 for evidence `zx-rewrite`).

A file gets the result of the first of these that fails, the reading of the
file (16.1: JSON, keys, numbers) having come before steps 1 to 3. In particular the
"structure" that section 10 puts before the hashes is that of the top level:
`claim` and `evidence` are objects that nothing looks into before (h), so a
file with a member of `evidence` that this document does not define *and* a
wrong hash is `invalid` (`hash_mismatch`), not `unsupported`
(`unknown_member`). And `requires` is settled in (d), before any evidence is
read: a file with evidence `zx-rewrite` and without the feature, or with the
feature and evidence of another type, is `malformed` there.

A 1.2 checker uses the same order for a file of minor version 0 or 1, for
which it stays a recommendation (a 1.0 or 1.1 checker may answer a file that
is wrong in two places with the other of the two results, as section 10
allows). So for a file with minor version 1, a circuit of more than 64 wires,
no `wide` in `requires` and evidence `zx-rewrite`, a 1.2 checker answers
`invalid` (`malformed`), by (d); with `wide` listed it answers `unsupported`
(`evidence_type`), by (h): the rule of 16.4 on wide circuits is about the
evidence types of 16.2, and this is none of them in a 1.1 file.

*Why a feature and not only an evidence type.* A 1.1 checker that meets the
evidence type `zx-rewrite` answers `unsupported` (`evidence_type`) when it
gets that far. It may not get that far: 16.4 makes a wide circuit with any
evidence but two `malformed`, and a wide circuit is what this evidence type
is for. With the feature in `requires`, a 1.1 checker answers `unsupported`
(`feature`) in step 3 of 16.1, before it looks at a circuit.

### 29.2 The evidence type

The table of 16.2 has one more row:

| `evidence.type` | claims | angles | gates | wires |
|---|---|---|---|---|
| `zx-rewrite` | `equivalence` with `verdict: "pass"`, `compare: "unitary"` and `up_to_global_phase: true` | all | all, a controlled gate on at most 6 qubits (31.3) | 16384 (limits of section 34) |

Any other claim with this evidence is `malformed`: a `state` claim, a fail
claim, `compare: "measured"`, `up_to_global_phase: false`. A circuit with
`num_qubits > 64` (feature `wide`, 16.4) is allowed with evidence
`zx-rewrite`, in addition to the two evidence types 16.4 names. The claim is
that of section 8.2, with the same members and the same distance; the stricter
rule of 16.2 has nothing to apply to (there is no target circuit).

Sections 5, 6 and 9 apply as they do for 1.1 evidence: an angle `[m, k, f]`
is verified by section 5 and contributes its shift to `delta`; an angle
`{"rad": r}` has shift 0; `ring_order` is required and equals the value
derived from the angles `[m, k]` and `[m, k, f]`, although nothing in part
III uses a ring.

## 30. Diagrams

### 30.1 Vertices and edges

A *diagram* on `n` wires consists of:

- **Vertices**, each with a number (a non-negative integer). The numbers
  `0 .. 2n-1` are the *boundary vertices*: `q` is the *input* of wire `q`
  and `n + q` is its *output*, for `q = 0 .. n-1`. They are always there.
  Every other vertex is a *spider*; its number is at least `2n`. (All
  spiders are Z spiders; there are no X spiders and no H-boxes.)
- A **phase** for every spider (30.2).
- **Edges**. An edge joins two different vertices and has a *type*, `plain`
  or `Hadamard`. Below a type is also written as a bit, 0 for plain and 1 for
  Hadamard, so that types can be added modulo 2 (`XOR`).
- The **counter** `next`: the number the next new vertex gets. It starts at
  `2n`. A new vertex takes the number `next`, and `next` is increased by 1.
  A number is never used again, also not after its vertex is removed.

Every diagram satisfies:

- (G1) there is at most one edge between two vertices;
- (G2) an edge between two spiders is a Hadamard edge;
- (G3) every boundary vertex has exactly one edge (to a spider, or to
  another boundary vertex).

The translation (31) produces such a diagram and every rule (32) keeps the
three properties, so a checker never has to test them. A spider may have any
number of edges, also none.

For a vertex `v`: `N(v)` is the set of its *neighbours* (the vertices it has
an edge to) and `deg(v) = |N(v)|` its *degree*. A spider is *interior* when
all its neighbours are spiders. A *leaf* is a spider of degree 1 whose
neighbour is a spider (the edge between them is then a Hadamard edge); that
neighbour is its *hub*.

`TOGGLE(a, b)`, for two different spiders: if there is an edge between `a`
and `b`, remove it; otherwise add a Hadamard edge between them.

### 30.2 Phases

A *phase* is a pair `(r, d)` of rational numbers with `0 <= d < 2`. It stands
for the angle `r + pi*d`, taken modulo `2 pi`. In every phase that occurs,
`r` and `d` are dyadic rationals (their denominators are powers of two).

- Sum: `(r, d) + (r', d') = (r + r', (d + d') mod 2)`.
- Negation: `-(r, d) = (-r, (-d) mod 2)`, that is `(-r, 0)` for `d = 0` and
  `(-r, 2 - d)` otherwise.
- `0` is `(0, 0)` and `pi` is `(0, 1)`; `pi/2` is `(0, 1/2)` and `3 pi/2`
  (which is `-pi/2`) is `(0, 3/2)`.

`r` is never reduced; `d` is reduced modulo 2 after every operation. The
tests of section 32 are tests on the pair:

| "the phase is ..." | means |
|---|---|
| `0` | `r = 0` and `d = 0` |
| `pi` | `r = 0` and `d = 1` |
| `0` or `pi` | `r = 0` and `d` is `0` or `1` |
| `pi/2` or `3 pi/2` | `r = 0` and `d` is `1/2` or `3/2` |

These tests are exact: `r + pi*d` is a multiple of `2 pi` exactly when
`r = 0` and `d` is an even integer, because pi is irrational and `r`, `d` are
rational. So a spider whose phase is `(0.25, 7/4)`, say, never passes a test
of this table, however close `0.25 + 7 pi/4` is to a multiple of `pi/2`.

An *angle value* is the pair `(r, d)` of 16.3 for an angle of a gate,
**not reduced**: `(r, 0)` for `{"rad": r}` (with or without `f`), and
`(0, m / 2^k)` for `[m, k]` and `[m, k, f]`. Section 31 multiplies angle
values by fractions such as `-1/2`, componentwise and exactly, before they
become phases: `rz` by `2 pi` under a control contributes `-pi` to the
control, which reducing `2 pi` to 0 first would lose. An angle value `(r, d)`
*as a phase* is `(r, d mod 2)`.

### 30.3 The map of a diagram

A diagram `D` on `n` wires denotes a linear map `[D]` on `n` qubits. Give
every spider `v` a bit `s_v`, the input of wire `q` the bit `x_q` and the
output of wire `q` the bit `y_q`, and write `b_v` for the bit of vertex `v`.
Then the matrix entry of `[D]` from the basis state `x` to the basis state
`y` (in the convention of section 4: bit `q` of `x` is `x_q`) is

    [D](y, x) = sum over all s of  prod_spiders e^(i phase(v) s_v)  *  prod_edges w(e)

    w(e) = (-1)^(b_u b_v) / sqrt(2)    for a Hadamard edge between u and v
    w(e) = 1 if b_u = b_v, else 0      for a plain edge between u and v

(the sum is over the bits of the spiders; an empty product is 1). This is the
usual meaning of a ZX diagram: a spider with phase `alpha` and `k` edges is
`|0..0> + e^(i alpha) |1..1>` on `k` legs, a Hadamard edge is the matrix
`[[1, 1], [1, -1]] / sqrt(2)`, a plain edge is a wire.

Two diagrams are *equal up to a factor* when `[D] = c [D']` for a complex
number `c != 0`. A checker never computes `[D]` or a factor; the definition
is what the rules of section 32 are sound for.

### 30.4 The identity diagram

A diagram on `n` wires is the *identity diagram* when it has no spider and,
for every `q`, a plain edge between the input `q` and the output `n + q`. Its
map is the identity matrix. (By (G3) it then has no other edge. For `n = 0`
it is the diagram without vertices.)

## 31. The translation

The translation turns a gate list on `n` wires into a diagram. It is a fixed
procedure: it reads the gates in order, expands each gate into *primitives*
by the table of 31.3, and each primitive changes the diagram. Two checkers
arrive at the same diagram, with the same vertex numbers.

### 31.1 State and primitives

The state of the translation is the diagram under construction, and for
every wire `q`:

- `end[q]`: the vertex the wire has reached, initially the input `q`;
- `had[q]`: a bit, 1 when a Hadamard gate is pending on the wire,
  initially 0.

The diagram starts with the `2n` boundary vertices, no spider, no edge, and
`next = 2n`.

`SPIDER(q)` returns the spider that diagonal operations on wire `q` act on,
and makes one if the wire has none at this point:

    SPIDER(q):
        if end[q] is a spider and had[q] = 0:
            return end[q]
        v = a new vertex (number next; next = next + 1), with phase 0
        add an edge between end[q] and v, of type had[q]
        end[q] = v;  had[q] = 0
        return v

(The new edge is plain only when `end[q]` is a boundary vertex: if `end[q]`
is a spider, `had[q]` is 1 here.)

The primitives, with `alpha` an angle value (30.2):

| primitive | effect |
|---|---|
| `H(q)` | `had[q] = 1 - had[q]` |
| `Z(alpha, q)` | `v = SPIDER(q)`; `phase(v) = phase(v) + alpha` (`alpha` as a phase) |
| `CZ(p, q)` | `u = SPIDER(p)`; then `v = SPIDER(q)`; then `TOGGLE(u, v)` |
| `SWAP(p, q)` | exchange `end[p]` with `end[q]`, and `had[p]` with `had[q]` |
| `GADGET(beta, T)` | below |

`GADGET(beta, T)`, for an angle value `beta` and a set `T` of one or more
wires:

    GADGET(beta, T):
        if T has one wire q:
            Z(beta, q)
        else:
            for q in T, in ascending order:  w_q = SPIDER(q)
            h = a new vertex, with phase 0
            g = a new vertex, with phase beta (as a phase)
            add a Hadamard edge between h and g
            for q in T:  add a Hadamard edge between h and w_q

(`h` is made after all `w_q` and before `g`, so its number is smaller than
that of `g` by one.) The pair `h`, `g` is a *phase gadget*: `g` is a leaf and
`h` its hub.

Two abbreviations: `CX(c, t)` is `H(t)`, `CZ(c, t)`, `H(t)`; and
`PHASE(alpha; Q)` is the *phase product* of 31.2.

When all gates are translated, the diagram is completed:

    for q = 0 .. n-1:  add an edge between end[q] and the output n + q, of type had[q]

(If `end[q]` is still an input `p`, this is an edge between two boundary
vertices: wire `q` is then input `p` with or without a Hadamard gate, and
nothing else.)

### 31.2 Phase products

`PHASE(alpha; Q)`, for an angle value `alpha` and a set `Q` of `m >= 1`
wires, is the diagonal operation that multiplies by `e^(i alpha)` the basis
states in which every wire of `Q` is 1. With `Q = {q_1 < q_2 < ... < q_m}`:

    PHASE(alpha; Q):
        if m > 6:  the gate is outside the gate set  (invalid, gate_set)
        for j = 1, 2, ..., 2^m - 1, in this order:
            T = the set of the q_i for which bit i-1 of j is 1
            beta = alpha / 2^(m-1) if |T| is odd,  -alpha / 2^(m-1) if |T| is even
            GADGET(beta, T)

(`j = 1` is `T = {q_1}`, `j = 2` is `{q_2}`, `j = 3` is `{q_1, q_2}`, and so
on.) The division is that of an angle value: both components, exactly. This
is the expansion of section 21.1 of a product of bits into parities: the
product of the bits of `Q` is `2^(1-m)` times the sum over the non-empty
subsets `T` of `(-1)^(|T|+1)` times the parity of `T`.

### 31.3 Gates

A gate of the gate list (section 4) with controls `c = [[c_1, v_1], ...]` is
translated as follows. Let `K` be the set of its control qubits and `t`,
`q0`, `q1` its targets (`q = [t]` or `q = [q0, q1]`).

1. For every control with value 0, in ascending order of the qubit:
   `H(c_i)`, `Z(pi, c_i)`, `H(c_i)` (an `x` on the control). Here and below
   the angle value of `pi` is `(0, 1)`, of `pi/2` `(0, 1/2)`, and so on.
2. The row of the table below for the gate, with `K`.
3. Step 1 again, in the same order.

A row is a list of operations in the order they are applied. An operation is
a primitive, a phase product, or *another gate* "with controls `K'`": that
gate's row is then applied in its place, with `K'` as its set of controls
(all of value 1; steps 1 and 3 are not repeated). "The same controls" means
`K`. Angles are angle values; `-theta`, `theta/2` are taken componentwise.

| gate | without controls (`K` empty) | with controls |
|---|---|---|
| `z`, `s`, `sdg`, `t`, `tdg`, `p(l)` | `Z(alpha, t)` | `z` with exactly one control `c`: `CZ(c, t)`. Every other case: `PHASE(alpha; K + {t})` |
| `rz(theta)` | `Z(theta, t)` | `PHASE(theta; K + {t})`, then `PHASE(-theta/2; K)` |
| `rzz(theta)` | `GADGET(theta, {q0, q1})` | `CX(q0, q1)`, `PHASE(theta; K + {q1})`, `CX(q0, q1)`, `PHASE(-theta/2; K)` |
| `gphase(gamma)` | nothing | `PHASE(gamma; K)` |
| `h` | `H(t)` | `ry(-pi/4)` on `t` without controls, `z` on `t` with the same controls, `ry(pi/4)` on `t` without controls |
| `x` | `H(t)`, `z` on `t` with the same controls, `H(t)` | the same |
| `sx` | `H(t)`, `s` on `t` with the same controls, `H(t)` | the same |
| `sxdg` | `H(t)`, `sdg` on `t` with the same controls, `H(t)` | the same |
| `rx(theta)` | `H(t)`, `rz(theta)` on `t` with the same controls, `H(t)` | the same |
| `y` | `Z(-pi/2, t)`, `x` on `t` with the same controls, `Z(pi/2, t)` | the same |
| `ry(theta)` | `Z(-pi/2, t)`, `rx(theta)` on `t` with the same controls, `Z(pi/2, t)` | the same |
| `r(theta, phi)` | `Z(-phi, t)`, `rx(theta)` on `t` with the same controls, `Z(phi, t)` | the same |
| `u(theta, phi, lambda)` | `p(lambda)`, `ry(theta)`, `p(phi)` on `t`, each with the same controls | the same |
| `swap` | `SWAP(q0, q1)` | `CX(q1, q0)`, `x` on `q1` with controls `K + {q0}`, `CX(q1, q0)` |
| `iswap` | `swap` on `q0, q1`, `s` on `q0`, `s` on `q1`, each with the same controls; then `z` on `q1` with controls `K + {q0}` | the same |

with `alpha = pi`, `pi/2`, `-pi/2`, `pi/4`, `-pi/4`, `l` for `z`, `s`,
`sdg`, `t`, `tdg`, `p(l)`. `K + {t}` is the set `K` with `t` added; a
`PHASE` sorts its set itself (31.2), so the target has no special place in
it. The case "`z` with exactly one control" is meant wherever a row is
applied, also for a `z` that another row leads to: the `z` of an `x` with
one control, the last `z` of an `iswap` without controls, the `x` of a
`swap` with one control in `K + {q0}`. Each is a `CZ`, not a `PHASE` of two
wires (the vertex numbers depend on it).

Written out, for reference (these follow from the table; `K` empty):
`x` is `H Z(pi) H`; `y` is `Z(-pi/2) H Z(pi) H Z(pi/2)`; `sx` is
`H Z(pi/2) H`; `rx(theta)` is `H Z(theta) H`; `ry(theta)` is
`Z(-pi/2) H Z(theta) H Z(pi/2)`; `u(theta, phi, lambda)` is `Z(lambda)`,
`Z(-pi/2)`, `H`, `Z(theta)`, `H`, `Z(pi/2)`, `Z(phi)`; `iswap` is
`SWAP(q0, q1)`, `Z(pi/2, q0)`, `Z(pi/2, q1)`, `CZ(q0, q1)`; `x` with one
control `c` is `H(t)`, `CZ(c, t)`, `H(t)`. And with controls: `x` with
controls `c1, c2` (a Toffoli gate) is `H(t)`, `PHASE(pi; {c1, c2, t})`,
`H(t)`, that is seven `GADGET`s between two `H`: `pi/4` on each of the three
wires (three `Z`), `-pi/4` on each of the three pairs, `pi/4` on the triple.

The largest set of a phase product that a gate leads to has `|K| + 1` wires,
except `|K| + 2` for `swap` and `iswap` and `|K|` for `gphase`. A gate for
which that is more than 6 is outside the gate set: `invalid` (`gate_set`).
Every gate without controls, and every gate with at most 4 controls, is in
the gate set.

*Why the rows are right.* Up to a factor of modulus 1 for the rows without
controls, and exactly for the rows with controls (where a factor would be a
relative phase): `X = H Z H`; `SX = H S H`; `Y = S X S^-1`;
`rx(theta) = H rz(theta) H`; `ry(theta) = S rx(theta) S^-1`;
`r(theta, phi) = P(phi) rx(theta) P(-phi)`;
`u(theta, phi, lambda) = P(phi) ry(theta) P(lambda)`;
`H = ry(pi/4) Z ry(-pi/4)`; `rz(theta) = e^(-i theta/2) P(theta)`, so under
controls it is the controlled `P(theta)` and the phase `-theta/2` on the
controls; `rzz(theta)` is `e^(-i theta/2)` times the phase `theta` on the
parity of its two qubits, and `CX(q0, q1)` puts that parity on `q1`; a
controlled `swap` is `CX(q1, q0)`, a Toffoli gate on `q1`, `CX(q1, q0)`;
`iswap` is `swap`, `S` on both qubits and `CZ` (section 20.2). Conjugating a
gate by gates that are not controlled gives the controlled gate when the
inner gate is controlled, which is why only the innermost gate of a row
carries the controls.

### 31.4 What the translation produces

*Claim.* For a gate list `C` on `n` wires with unitary `U_C`, the diagram
`D(C)` of this section satisfies `[D(C)] = c U_C` with `c != 0`.

*Why.* By the remark of 31.3 the primitives of the gates, in order, multiply
to `U_C` up to a factor of modulus 1, where `H(q)` is the Hadamard gate,
`Z(alpha, q)` is `diag(1, e^(i alpha))` on `q`, `CZ` the controlled `Z`,
`SWAP` the exchange of two wires and `GADGET(beta, T)` the diagonal gate
that multiplies by `e^(i beta)` the basis states with an odd number of ones
on `T`. In the diagram, the gates on a wire between two Hadamard gates are
all diagonal, and a product of diagonal gates on a wire is one spider with a
leg for each of them (spider fusion): `Z` adds to its phase;
`CZ = sqrt(2) *` (a Hadamard edge between the spiders of its two wires), and
two of them between the same spiders cancel, which `TOGGLE` does (the
factor is 1/2); `GADGET(beta, T)` is, up to the factor
`2^((1 - |T|)/2)`, the hub with its leaf: summing the bits `s_h`, `s_g` of
30.3 gives `2^((1 - |T|)/2) e^(i beta p)` with `p` the parity of the bits of
the `w_q`. A Hadamard gate ends the spider of its wire; two of them in a row
cancel, which the bit `had[q]` does. All factors are non-zero.

## 32. The rules

A *step* names a rule and the vertices it acts on. Each rule has a
*condition*, which the checker tests on the diagram as it is before the
step, and an *effect*. A step whose condition does not hold is `invalid`
(`rewrite_step`); this includes a step that names a number that is not a
vertex of the diagram at that point, or a boundary vertex where the rule
asks for a spider. "Remove a spider" removes the spider and all its edges.

There are seven rules. For each, `[D] = c [D']` holds for the diagram `D`
before the step and `D'` after it, with the factor `c` given, which is never
zero (32.8). The *work* of a step is what section 34 charges for it;
degrees and sets in it are those of the diagram before the step.

### 32.1 `id`: removing an identity

    ["id", v]

*Condition:* `v` is a spider, its phase is 0 and `deg(v) = 2`.

*Effect:* let `a` and `b` be the two neighbours of `v`, and `s`, `t` the
types of the edges from `v` to `a` and to `b`. Remove `v`. Then:

- both `a` and `b` are spiders (then `s = t = 1`): let `a` be the one with
  the smaller number. `FUSE(a, b)`.
- exactly one of them is a boundary vertex, say `a`: add an edge between `a`
  and `b` of type `s XOR t`. (Here `s` is the type of the edge from `v` to
  the boundary vertex and `t = 1`, the edge from `v` to the spider `b` being
  a Hadamard edge by (G2); so the new edge is a Hadamard edge when the
  boundary edge of `v` was plain, and plain when it was a Hadamard edge.)
- both are boundary vertices: add an edge between `a` and `b` of type
  `s XOR t`.

`FUSE(a, b)`, for two different spiders, merges `b` into `a`:

    FUSE(a, b):
        phase(a) = phase(a) + phase(b)
        if there is an edge between a and b:  remove it;  phase(a) = phase(a) + pi
        for every other edge of b, to a vertex w, of type k:
            remove it
            if w is a boundary vertex:  add an edge between a and w of type k
            else:  TOGGLE(a, w)
        remove b

(A boundary vertex `w` has no edge to `a` before, by (G3). The number `a`
stays, the number `b` is gone.)

*Work:* `1 + deg(a) + deg(b)` when both neighbours are spiders, else 1.

*Factor:* `c = 1` with a boundary neighbour. With two spiders,
`c = 2^(-p - e/2)`, where `p` is the number of common neighbours of `a` and
`b` other than `v`, and `e` is 1 if `a` and `b` are joined by an edge, else 0.

### 32.2 `lc`: local complementation

    ["lc", u]

*Condition:* `u` is an interior spider whose phase is `pi/2` or `3 pi/2`.

*Effect:* for every unordered pair `{a, b}` of different neighbours of `u`:
`TOGGLE(a, b)`. For every neighbour `a` of `u`:
`phase(a) = phase(a) - phase(u)`. Remove `u`.

*Work:* `1 + k + k (k - 1) / 2` with `k = deg(u)`.

*Factor:* `c = e^(i e pi/4) * 2^((k-1)(k-2)/4 - m)`, with `e = 1` for the
phase `pi/2` and `e = -1` for `3 pi/2`, and `m` the number of pairs of
neighbours of `u` that were joined by an edge before the step.

### 32.3 `pivot`

    ["pivot", u, v]

*Condition:* `u` and `v` are interior spiders joined by an edge, and the
phase of each is 0 or `pi`.

*Effect:* let `A = N(u) - N(v) - {v}`, `B = N(v) - N(u) - {u}` and
`C = N(u) & N(v)` (the neighbours of `u` only, of `v` only, of both), as
they are before the step.
`TOGGLE(x, y)` for every `x` in `A` and `y` in `B`, every `x` in `A` and `y`
in `C`, and every `x` in `B` and `y` in `C`. Then, with the phases `pu` of
`u` and `pv` of `v`: `phase(x) = phase(x) + pv` for `x` in `A`;
`phase(x) = phase(x) + pu` for `x` in `B`;
`phase(x) = phase(x) + pu + pv + pi` for `x` in `C`. Remove `u` and `v`.

*Work:* `1 + deg(u) + deg(v) + |A| |B| + |A| |C| + |B| |C|`.

*Factor:* `c = z * 2^((|A||B| + |A||C| + |B||C| - |A| - |B| - 2|C| + 1)/2 - m)`,
with `z = -1` if both phases are `pi` and `z = 1` otherwise, and `m` the
number of the toggled pairs that were joined by an edge before the step.

### 32.4 `unfuse`: splitting a spider

    ["unfuse", v, [s_1, ..., s_j], f]

`s_1 < s_2 < ... < s_j` are vertex numbers, `j >= 0`, and `f` is 0 or 1 (a
step of another form is `malformed`, 33).

*Condition:* `v` is a spider and every `s_i` is a neighbour of `v` (a spider
or a boundary vertex).

*Effect:* make two new vertices, first `x`, then `w` (so `w = x + 1`). `x`
has phase 0. If `f = 1`: `w` gets the phase of `v`, and the phase of `v`
becomes 0. If `f = 0`: `w` has phase 0 and `v` keeps its phase. For every
`s_i`: remove the edge between `v` and `s_i` and add an edge between `w` and
`s_i` of the same type. Add a Hadamard edge between `v` and `x` and one
between `x` and `w`.

*Work:* `1 + j`.

*Factor:* `c = 1`. (This is `id` on `x` read backwards.)

With `j = 0` and `f = 1` the phase of `v` moves to a new leaf `w` with hub
`x`: a phase gadget on the single spider `v`.

### 32.5 `gf`: fusing two phase gadgets

    ["gf", g1, g2]

*Condition:* `g1` and `g2` are leaves, `g1 != g2`; their hubs `h1`, `h2` are
different, interior, and both have phase 0; and
`N(h1) - {g1} = N(h2) - {g2}`.

*Effect:* `phase(g1) = phase(g1) + phase(g2)`. Remove `g2` and `h2`.

*Work:* `1 + deg(h1) + deg(h2)`.

*Factor:* `c = 2^((1 - k)/2)` with `k = deg(h1) - 1`.

The condition allows `h1 = g2` and `h2 = g1`: two spiders of phase 0 that
are joined to each other and to nothing else, each the leaf and the hub of
the other. Both sets `N(h1) - {g1}` and `N(h2) - {g2}` are then empty, and
the step removes both spiders (`g2` and `h2` are the two of them). This is an
instance of the rule like any other, with `k = 0`: `c = sqrt(2)`.

### 32.6 `neg`: a hub with phase pi

    ["neg", g]

*Condition:* `g` is a leaf and the phase of its hub `h` is `pi`.

*Effect:* `phase(h) = 0`; `phase(g) = -phase(g)`.

*Work:* 1.

*Factor:* `c = e^(i alpha)` with `alpha` the phase of `g` before the step.

### 32.7 `copy`: a leaf with phase 0 or pi

    ["copy", g]

*Condition:* `g` is a leaf whose phase is 0 or `pi`, and its hub `h` is
interior.

*Effect:* for every neighbour `w` of `h` other than `g`:
`phase(w) = phase(w) + phase(g)`. Remove `g` and `h`.

*Work:* `1 + deg(h)`.

*Factor:* `c = 2^((1 - k)/2) * e^(i a beta)`, with `k = deg(h) - 1`, `beta`
the phase of `h`, and `a = 0` for the phase 0 of `g`, `a = 1` for `pi`.

### 32.8 Why the rules are sound

Each rule is an equation `[D] = c [D']` between the maps of 30.3, for every
diagram that satisfies its condition, with the `c` stated above. The
equations are standard in the ZX calculus; the derivations below are from
the sum of 30.3 directly, so that nothing has to be taken from the
literature but the names. In each, the bits of the removed spiders are
summed out; all other factors of the sum are untouched. A Hadamard edge is
the factor `(-1)^(s s') / sqrt(2)`, so *multiplying by `(-1)^(s_a s_b)`* is
`TOGGLE(a, b)` up to a factor: `sqrt(2)` when an edge is added, `1/sqrt(2)`
when one is removed. Multiplying by `e^(i gamma s_a)` adds `gamma` to the
phase of `a`.

- **`id`.** The sum over `s_v` of the two edge factors of `v` is the product
  of the two edge matrices: `H H = 1`, `H 1 = H`, so two Hadamard edges make
  a plain edge and a Hadamard and a plain edge a Hadamard edge (`s XOR t`).
  A plain edge between two spiders `a`, `b` forces `s_a = s_b`: one spider
  with the sum of the phases and all the edges of both (spider fusion). Two
  Hadamard edges from it to the same spider `w` give
  `((-1)^(s s_w))^2 / 2 = 1/2`: they cancel (the Hopf law). A Hadamard edge
  from it to itself gives `(-1)^(s s) / sqrt(2) = (-1)^s / sqrt(2)`: the
  phase `pi`.
- **`lc`.** With `sigma` the sum of the bits of the neighbours and `e = +-1`:
  `sum over s_u of e^(i e pi/2 s_u) (-1)^(s_u sigma) = 1 + e i (-1)^sigma =
  sqrt(2) e^(i e pi/4) (-e i)^(sigma^2)`, because `sigma^2` is 0 modulo 4 for
  an even `sigma` and 1 modulo 4 for an odd one. And
  `sigma^2 = sum_a s_a + 2 sum_{a<b} s_a s_b` (as `s_a^2 = s_a`), so
  `(-e i)^(sigma^2) = prod_a e^(-i e pi/2 s_a) prod_{a<b} (-1)^(s_a s_b)`:
  the phase of `u` subtracted from every neighbour and every pair toggled.
- **`pivot`.** With `pu = a pi`, `pv = b pi`, and `sigma_u`, `sigma_v` the
  sums of the bits of `N(u) - {v}` and `N(v) - {u}`: the sum over `s_u`,
  `s_v` of `(-1)^(s_u (a + sigma_u) + s_v (b + sigma_v) + s_u s_v)` is
  `2 (-1)^((a + sigma_u)(b + sigma_v))`
  `= 2 (-1)^(ab) (-1)^(b sigma_u) (-1)^(a sigma_v) (-1)^(sigma_u sigma_v)`.
  The second factor adds `pv` to every neighbour of `u`, the third `pu` to
  every neighbour of `v`. In `sigma_u sigma_v`, a pair of different vertices
  of `C` occurs twice and cancels, a vertex `x` of `C` with itself gives
  `s_x` (the phase `pi`), and what is left are the pairs between `A` and
  `B`, `A` and `C`, `B` and `C`.
- **`unfuse`.** The sum over `s_x` of the two Hadamard edges of `x` forces
  `s_v = s_w`, as in `id`; `v` and `w` have no common neighbour and no edge
  between them, so nothing cancels and the merged spider is the old `v`.
- **`gf`.** A gadget with leaf phase `beta` on the set `T` of spiders
  contributes, after summing `s_h` and `s_g`, `2^((1 - |T|)/2) e^(i beta p)`
  with `p` the parity of the bits of `T` (31.4). Two on the same set
  multiply to one with the sum of the phases, times `2^((1 - |T|)/2)`.
- **`neg`.** Summing `s_g` leaves, as a function of `s_h`,
  `f_alpha(s_h) = (1 + e^(i alpha) (-1)^(s_h)) / sqrt(2)`, and
  `(-1)^(s_h) f_alpha(s_h) = e^(i alpha) f_(-alpha)(s_h)`.
- **`copy`.** For `alpha = a pi`, `f_alpha(s_h)` is `sqrt(2)` for `s_h = a`
  and 0 otherwise: the hub is fixed to `a`, its phase gives `e^(i a beta)`,
  and each of its other edges becomes `(-1)^(a s_w) / sqrt(2)`: the phase
  `a pi` on `w`.

Every `c` is a power of `sqrt(2)` times a number of modulus 1: none is zero.
That holds for every instance, also the degenerate ones: `lc` on a spider
without neighbours (`c = sqrt(2) e^(+-i pi/4)`, the value `1 +- i` of that
spider), `pivot` on two spiders with no other neighbours (`c = sqrt(2)` or
`-sqrt(2)`), `gf` and `copy` on gadgets whose hub has no other neighbour
(`k = 0`), and among them the `gf` of 32.5 on two spiders of phase 0 that are
each other's hub: the value of that pair is
`(1 + 1 + 1 - 1) / sqrt(2) = sqrt(2)`, which is the `c` of the rule. No rule
removes a part of a diagram whose value could be zero: a
spider without neighbours and with phase `pi`, whose value is
`1 + e^(i pi) = 0`, satisfies the condition of no rule, and a diagram that
contains one is never the identity diagram.

*Sources.* Spider fusion, the identity rule, the Hopf law and the copy rules
are the rules of the ZX calculus of Coecke and Duncan, "Interacting quantum
observables: categorical algebra and diagrammatics" (New J. Phys. 13, 2011);
J. van de Wetering, "ZX-calculus for the working quantum computer scientist"
(arXiv:2012.13966) collects them with their factors. Graph-like diagrams
(30.1), local complementation and pivoting as simplifications are from R.
Duncan, A. Kissinger, S. Perdrix and J. van de Wetering, "Graph-theoretic
Simplification of Quantum Circuits with the ZX-calculus" (Quantum 4, 279,
2020; section 5, Lemmas 5.2 and 5.3); the underlying statement about graph
states is M. Van den Nest, J. Dehaene and B. De Moor, "Graphical description
of the action of local Clifford transformations on graph states" (Phys. Rev.
A 69, 2004). Phase gadgets, their fusion and the pivot that produces one are
from A. Kissinger and J. van de Wetering, "Reducing the number of
non-Clifford gates in quantum circuits" (Phys. Rev. A 102, 2020). The rules
here are those of that literature restricted to graph-like diagrams, with
the removal of parallel edges and self-loops made part of `FUSE` instead of
being rules of their own.

## 33. Evidence `zx-rewrite`

```json
{"type": "zx-rewrite", "steps": [["lc", 3], ["id", 2], ["id", 4]]}
```

| member | meaning |
|---|---|
| `steps` | The derivation: a list of steps, in the order they are applied. It may be empty. |

Another member is `unsupported` (`unknown_member`, 16.1); this is decided
when the check below starts, before its point 1. A step is a JSON
array whose first element is the name of a rule, a string; the other
elements are its arguments:

| rule | step | section |
|---|---|---|
| `id` | `["id", v]` | 32.1 |
| `lc` | `["lc", u]` | 32.2 |
| `pivot` | `["pivot", u, v]` | 32.3 |
| `unfuse` | `["unfuse", v, [s_1, ..., s_j], f]` | 32.4 |
| `gf` | `["gf", g1, g2]` | 32.5 |
| `neg` | `["neg", g]` | 32.6 |
| `copy` | `["copy", g]` | 32.7 |

A vertex number is a JSON integer `v` with `0 <= v < 2^53` (a "small
integer" of section 3: never a string, never `true` or `false`). In
`unfuse`, the list is a JSON array of vertex numbers in strictly ascending
order (it may be empty), and `f` is the JSON integer 0 or 1.

**The check.** After everything that sections 2 to 6, 16 and 22 require of
the file (structure, hashes, `requires`, the angles and `delta`, the ring
order, a source text; in the order (a) to (g) of 29.1), and after the
members of `evidence` are known to be `type` and `steps` and no other, for
the circuits `a` and `b` of the claim, of width `n`:

1. *The claim.* It is a claim of section 8.2 in every respect (its type, its
   members, `atol`, the two circuits it names and their equal width), and it
   is an `equivalence` claim with `verdict: "pass"`, `compare: "unitary"`
   and `up_to_global_phase: true` (`malformed` otherwise, 29.2).
2. *The form of the derivation*, in this order:
   - `steps` is present and is a JSON array (`malformed` otherwise);
   - it has at most `2^22` steps (`unsupported`, `resource_limit`,
     otherwise);
   - every step is a non-empty JSON array whose first element is a string
     (`malformed` otherwise);
   - the first element of every step is one of the seven names above. A
     name that is not is a rule of a later version: `unsupported`
     (`rewrite_rule`);
   - every step has the number of arguments and the argument forms of the
     table (`malformed` otherwise).

   All of this is decided for all steps before any step is applied, and
   each of the five conditions for all steps before the next one: a step
   that is not a non-empty array with a string first is `malformed` wherever
   it stands; then an unknown rule anywhere is `unsupported`
   (`rewrite_rule`), also when an earlier step has arguments of the wrong
   form; then the arguments.
3. *The tolerance.* `tau >= 0`, with `tau` as in section 8 (`atol`, or
   `atol - delta` for scope `float`). Otherwise the pass test is false:
   `invalid` (`not_proven`).
4. *The circuit.* Let `C` be the gate list: the gates of `a` in order,
   followed by the inverse of `b`, which is, for the gates of `b` from the
   last to the first, the gates that section 20.4 gives as the inverse of
   each (in the order 20.4 lists them: for `iswap(q0, q1)` these are
   `iswap(q0, q1)`, `z(q0)`, `z(q1)`, with the controls of the gate). An
   angle is negated as an angle value: `(r, d)` becomes `(-r, -d)`.
5. *The diagram.* First the gate set: a gate of `C` outside the gate set
   (31.3) is `invalid` (`gate_set`). That is decided for the whole of `C`,
   from the name and the number of controls of each gate, before the
   translation starts and before anything is charged; so a gate list with
   such a gate is `gate_set` also when its translation would meet a limit of
   section 34 before it came to that gate. Then `D_0 = D(C)`, the
   translation of `C` on `n` wires (section 31).
6. *The replay.* For each step in order: test its condition on the current
   diagram (`invalid`, `rewrite_step`, if it does not hold); charge its work
   (section 34); test the size of the diagram that the step would leave
   (section 34); apply its effect.
7. *The end.* The final diagram is the identity diagram (30.4). Otherwise:
   `invalid` (`not_proven`).

If all of this holds, the certificate is `valid`.

**What `valid` means.** `[D_0] = c U_C` with `c != 0` (31.4), and
`U_C = U_b^-1 U_a`. Every step keeps the map up to a non-zero factor
(32.8), and the map of the identity diagram is the identity. So
`U_b^-1 U_a = c' * 1` with `c' != 0`, and since the left side is unitary,
`|c'| = 1`: `U_a = e^(it) U_b` for a real `t`. The distance of section 8.2
for `up_to_global_phase: true` is exactly 0, which is at most `tau`. With
scope `float` the float circuits are within `delta <= atol` of the circuits
as read (section 9).

**The global phase is not tracked.** A checker does not compute the factors
of 32, and a `gphase` without controls contributes nothing to the diagram:
this evidence proves equality up to a phase and nothing about the phase.
That is why the claim must have `up_to_global_phase: true`. It is also why
it matters that no factor can be zero: a rule that held "up to a factor"
with a factor that vanishes for some instances would let a diagram whose map
is zero be rewritten to anything. Here every diagram of a derivation has a
non-zero map: `[D_0]` is a non-zero multiple of a unitary, and every `c` of
32 is non-zero.

**What `invalid` means here.** A derivation with a step that does not
apply, or one that does not end in the identity diagram, is a broken proof:
the certificate is `invalid` (`rewrite_step`, `not_proven`), as a 1.0
certificate with a wrong `phase` hint is. It is *not* a statement that the
circuits differ. No certificate with this evidence can show that two
circuits are not equivalent: a fail claim is `malformed`, and for circuits
that differ there is simply no valid certificate. (The three statuses of
section 17 are those of an approximate test, which this is not: a replay has
one outcome, and two checkers agree on it step by step.)

**Results.** Section 10 applies. New reasons:

| status | code | when |
|---|---|---|
| `invalid` | `rewrite_step` | A step names something that is not a vertex of the kind its rule asks for, or its condition does not hold (32). |
| `invalid` | `gate_set` | Also: a gate whose translation needs a phase product of more than 6 wires (31.3). |
| `invalid` | `not_proven` | Also: `tau < 0`, or the derivation does not end in the identity diagram. |
| `unsupported` | `rewrite_rule` | A step names a rule that is not in the table of this section. |
| `unsupported` | `resource_limit` | Also: a limit of section 34. |

A checker SHOULD report the number of steps, and the work that was charged:
`W` for a `valid` certificate, and for any other result the work charged up
to the point where the check ended (with the charge that went over the
budget, when it ended there). It SHOULD report the index of the step (from 0)
at which a replay stopped, for `invalid` (`rewrite_step`) and for
`unsupported` (`resource_limit`) alike.

**The source text.** Section 22 applies unchanged: a circuit may carry its
program text, the checker lowers it and compares the gate lists, and the
translation of this part starts from those gate lists. So with a text the
chain is: program text, gate list (22), diagram (31), derivation (32).

## 34. Limits and work (1.2)

The limits of section 11 on file size, nesting depth, Integer strings and
gates per circuit apply, and `num_qubits` is at most 64 without `wide` and
16384 with it (section 23). For evidence `zx-rewrite` (exceeding one is
`unsupported`, `resource_limit`):

| what | limit |
|---|---|
| steps | `2^22` |
| spiders of a diagram | `2^22` at any time, as below (*The size of a diagram*) |
| edges of a diagram | `2^22`, tested as below |
| a phase product | 6 wires (beyond: `invalid`, `gate_set`, 31.3) |
| total work | `W <= 2^32`, as below |

The work is counted in edge and phase operations:

    W = 2n + (the work of the translation) + (the work of the steps)

- *Translation.* Every primitive that is carried out is charged: 1 for each
  `H`, `Z`, `CZ` and `SWAP`; `|T| + 2` for a `GADGET(beta, T)` with two or
  more wires, and 1 for one with a single wire (it is a `Z`). `CX` is its
  three primitives; a `PHASE` is its `GADGET`s. `SPIDER` is not charged
  separately, and neither is the completion of the diagram: the `2n` of the
  formula stands for it, and is charged once, when the translation starts
  (after the gate set is decided, 33).
- *Steps.* The work stated with each rule in section 32, computed on the
  diagram before the step.

`W` is a function of the certificate alone: the translation and the replay
are deterministic. It is known only as the replay proceeds, so a checker
charges as it goes: each primitive when it is carried out and each step
after its condition has been tested and before its effect is applied. When
the sum exceeds the budget the check ends with `unsupported`
(`resource_limit`), unless it has found the certificate `invalid` before
that point. As in section 11, a checker MUST NOT refuse a certificate for
work when `W` is within its budget and MUST NOT return `valid` when it is
not; the default budget is `2^32`.

**The size of a diagram.** The work does not bound the memory of a check
closely enough. An `lc` on a spider with `k` neighbours of which no two are
joined makes `k (k - 1) / 2` edges, and those `k` neighbours cost `k` gates:
within `W <= 2^32`, a file of a few megabytes could ask for a diagram of
`2^31` edges. So the size of the diagram is limited by itself, in two
numbers that are functions of the certificate alone: `V`, the number of
spiders of the diagram, and `E`, the number of its edges (the edges of the
boundary vertices included).

- *Spiders.* A vertex is made only by `SPIDER` and `GADGET` of the
  translation and by `unfuse`. A vertex is not made when the diagram has
  `2^22` spiders at that point: the check ends with `unsupported`
  (`resource_limit`). The translation removes nothing, so for it this is a
  limit on the vertices it makes; `unfuse`, which makes two, is refused when
  `V + 2 > 2^22`, with `V` taken before the step.
- *Edges, in the translation.* `E > 2^22` after a primitive is carried out,
  or after the diagram is completed, ends the check with `unsupported`
  (`resource_limit`).
- *Edges, in the replay.* For a step, let `E'` be the number of edges the
  diagram has after the step. A step with `E' > 2^22` is not applied: the
  check ends with `unsupported` (`resource_limit`). Only three rules can
  make `E'` larger than `E`:

  | rule | `E'` |
  |---|---|
  | `lc` | `E - k + k (k - 1) / 2 - 2 m`, with `k` and `m` as in 32.2 |
  | `pivot` | `E - deg(u) - deg(v) + 1 + |A| |B| + |A| |C| + |B| |C| - 2 m`, with `m` as in 32.3 |
  | `unfuse` | `E + 2` |

  (`m` is the number of the pairs the step toggles that are joined before
  it: each of them is an edge fewer instead of an edge more.) `id`, `gf`,
  `neg` and `copy` never add to the number of edges and need no test.

The tests of a step come in this order: its condition (`invalid`,
`rewrite_step`); its work; its size (`V + 2` and `E'`); its effect. `E'` is
computed on the diagram before the step, without changing it: `m` is found
by going through the edges of the vertices concerned (at most `2E` lookups)
or pair by pair (no more than the work already charged for the step), and
it need not be found at all when `E'` is within the limit with `m = 0`. So a step that is refused allocates nothing, and two checkers
refuse the same step. While a step is being applied a checker may hold more
edges than before and after it, at most `E + E'`.

As for the work: a checker MUST NOT refuse a certificate for the size of a
diagram when none of these tests fails with the limits above, and MUST NOT
return `valid` when one does; it MAY offer options that raise the limits
(section 11).

How far the limits are from what derivations need: the largest diagram of
the examples of section 36 has 659 edges and 296 spiders; the largest of the
56 proofs of qassert's benchmark of rewrite proofs (`scripts/bench_zx.py`,
circuits of 12 to 400 qubits) has 167601 edges and, in another proof, 8953
spiders, a 25th and a 468th of the limits. The limit on edges is the nearer
one because the search of section 35 leaves diagrams that are dense between
the wires: up to about `n^2` edges on `n` wires for the circuits of that
benchmark, which meets `2^22` at about 2000 wires (with a work near `10^8`,
far below the budget). A diagram that stays sparse has about as many edges
as spiders and meets both limits together.

What the limits bound:

- *Time.* The condition of a step can be tested in time proportional to the
  degrees of the vertices it names, and its effect carried out in time
  proportional to its work, with a set of neighbours per vertex. (`gf`
  compares two sets of neighbours: `deg(h1) + deg(h2)`. `pivot` splits two
  sets of neighbours into `A`, `B`, `C`: `deg(u) + deg(v)`.)
- *Memory.* A diagram never has more than `2^22` spiders, and no more than
  `2^22` edges except inside a step (above). A checker stores a diagram as
  it finds practical; nothing requires a matrix of `V^2` bits.
- *Numbers.* A phase `(r, d)` has dyadic components. `d` is reduced modulo
  2 and has a denominator of at most `2^29` (an angle `[m, k]` has
  `k <= 24`, and a phase product divides by at most `2^5`). `r` is a sum of
  angle values in radians and their multiples; within the limits above
  `|r| < 2^62`, and its denominator is at most `2^1105`. So a phase is at
  most about 20 machine words, and `W` counts phase operations, not their
  length, as section 11 does for coefficients.
- *Vertex numbers.* A new vertex is made only by the translation and by
  `unfuse`, so every vertex number is below `2n + 2^22 + 2 * 2^22 < 2^25`
  within the limits. A step may name any integer below `2^53`; one that is
  not a vertex is `invalid` (`rewrite_step`).

**The file.** The derivation is part of the file and counts toward its 64
MiB (section 11). A step takes about 10 to 25 bytes, so a file of that size
holds a few million steps: the file limit is reached at about the limit on
steps. A generator that would exceed it with the program texts of the
circuits leaves the texts out, as for the other evidence types (24).

## 35. Emitting 1.2 certificates from qassert (informative)

- **The engine.** `engine="zx"` (`--engine zx`) decides `equiv` with a
  derivation, or not at all; its result has confidence `proven` and the
  certificate is the derivation it found. It takes two static circuits
  without measurements in the middle, layouts or qubit maps, as the other
  proof engines do (24), and only the claim up to a global phase: with
  `up_to_global_phase=False` or for measured circuits it declines.
- **The search.** `qassert.core._zxprove` simplifies the diagram of section
  33 with the rules of section 32, in the order of PyZX's `full_reduce`
  (without PyZX): `id`, `lc` and `pivot` on interior spiders as long as one
  applies; `unfuse` with `j = 0`, `f = 1` followed by `pivot`, which turns
  the phase of an interior spider that is not a multiple of `pi/2` into a
  phase gadget; `unfuse` of a boundary edge followed by `pivot` and `id`,
  which moves a boundary spider's neighbour to the boundary; `neg`, `gf`
  and `copy` on gadgets. It stops when the diagram is the identity or no
  step applies. It is a heuristic: graph-like simplification does not reach
  the identity for every pair of equivalent circuits, and then there is no
  certificate. One family for which there is none under any search with
  these seven rules is in section 37 (*Why this is not complete*): a gate
  that is its own inverse against itself, when the gate is `x`, `y`, `z` or
  `h` with three or more controls or `swap` or `iswap` with two or more.
  Version 1.3 has a rule for it, and qassert then goes on with that rule and
  writes a 1.3 file (part IV, section 43).
- **Self-check.** Every step is applied through the same code that tests
  its condition, and the finished derivation is replayed from the gate lists
  by the procedure of section 33 (points 2 and 4 to 7) before it is handed
  out. `qassert.core._zxcheck` checks a 1.2 file as a whole (a reference
  implementation of this part for qassert's tests and examples; it shares
  the diagram code with the search and is not an independent checker). It
  replays rewrite proofs and nothing else: it takes every file through the
  checks (a) to (g) of 29.1 and returns what they give, and for a file that
  passes them with evidence of another type of parts I and II it returns
  `unsupported` (`evidence_type`), where a full checker such as qucert
  decides. And
  `tests/zxspec.py` is a second implementation of sections 30 to 34 written
  from this text, which the tests compare with the first on every diagram,
  step and work count.
- **Exactness.** The derivation is exact, so it exists only for circuits
  that are exactly equal up to a phase as read: `rz(0.3) rz(0.4)` against
  `rz(0.7)` has none (the doubles do not add up), and neither has the output
  of an optimiser that re-synthesises rotations in floating point and leaves
  angles that are not within 8 ulp of a multiple of `pi/2^10`. Those are for
  evidence `interval`, up to 8 qubits.
- **When.** `auto` asks the engine `zx` only when the check would otherwise
  end "inconclusive" (no other engine took the circuits, or the one that did
  gave no verdict), and then for a work of at most `2^23`, which is two to
  three seconds. A certificate after a check by another engine (24): the 1.1
  evidence types are tried first, then a derivation with the same cap; a
  certificate of version 1.0 or 1.1 is never replaced by one of 1.2, and
  `Request(version_1_2=False)` leaves 1.2 out. Asked for by name, the engine
  searches up to the checker's budget of `2^32`.
- **Limits.** qassert issues a certificate only within every limit of
  section 34 and of section 11; a derivation whose certificate would be
  beyond them is reported as "not decided". The search applies every step
  through the code that charges the work and tests the size of the diagram
  (34), so it stops where a checker would refuse, and the replay before a
  derivation is handed out runs under the same limits.

## 36. Examples (1.2)

[`docs/examples/v1.2/`](examples/v1.2/): certificates written by hand and
replayed on paper below, certificates that qassert emits
([`emitted/`](examples/v1.2/emitted/)), and files that must be rejected
([`invalid/`](examples/v1.2/invalid/)). Vertex numbers: with `n = 1` the
input is 0, the output is 1 and the first spider is 2; with `n = 2` the
inputs are 0 and 1, the outputs 2 and 3, and the first spider is 4.

**`hth-rx-pass.json`: `h t h` equals `rx(pi/4)`.** `C` is `h`, `t`, `h`,
then the inverse of `rx(pi/4)`, which is `rx(-pi/4)`. Primitives: `H`;
`Z(pi/4)`; `H`; and for `rx(-pi/4)`: `H`, `Z(-pi/4)`, `H`.

| primitive | diagram |
|---|---|
| `H(0)` | `had[0] = 1` |
| `Z(pi/4, 0)` | `SPIDER(0)` makes spider 2 with a Hadamard edge to the input 0; `end[0] = 2`, `had[0] = 0`; `phase(2) = pi/4` |
| `H(0)`, `H(0)` | `had[0] = 1`, then `had[0] = 0` |
| `Z(-pi/4, 0)` | `SPIDER(0)` is spider 2 (`had[0] = 0`); `phase(2) = pi/4 + 7 pi/4 = 0` |
| `H(0)` | `had[0] = 1` |
| end | a Hadamard edge between spider 2 and the output 1 |

`D_0`: input 0, Hadamard edge, spider 2 with phase 0, Hadamard edge, output
1. `W` so far: `2 + 6 = 8`. The derivation is `[["id", 2]]`: spider 2 has
phase 0 and degree 2, both neighbours are boundary vertices, and the new
edge between 0 and 1 has type `1 XOR 1 = 0`: plain. That is the identity
diagram. `W = 9`.

**`hsh-sdg-h-sdg-pass.json`: `h s h` equals `sdg h sdg` up to a phase.**
`C` is `h`, `s`, `h`, then `s`, `h`, `s` (the inverses of `sdg`, `h`, `sdg`
in reverse order). `D_0`: input 0, Hadamard edge, spider 2 (`pi/2`),
Hadamard edge, spider 3 (`pi/2`), Hadamard edge, spider 4 (`pi/2`), plain
edge, output 1. (`W = 2 + 6`.) The derivation:

| step | condition | effect | work |
|---|---|---|---|
| `["lc", 3]` | phase `pi/2`; its neighbours 2 and 4 are spiders | `TOGGLE(2, 4)` adds a Hadamard edge; `phase(2) = phase(4) = pi/2 - pi/2 = 0`; 3 is removed | `1 + 2 + 1` |
| `["id", 2]` | phase 0; neighbours: input 0 (Hadamard) and spider 4 (Hadamard) | 2 is removed; an edge between 0 and 4 of type `1 XOR 1`: plain | 1 |
| `["id", 4]` | phase 0; neighbours: input 0 (plain) and output 1 (plain) | 4 is removed; a plain edge between 0 and 1 | 1 |

`W = 14`.

**`cx-cx-cx-swap-pass.json`: three `cx` equal a `swap`.** `n = 2`. `C` is
`cx(0,1)`, `cx(1,0)`, `cx(0,1)`, `swap(0,1)` (written with the control
first; the inverse of `swap` is `swap`).

| primitives | diagram |
|---|---|
| `H(1)`, `CZ(0, 1)`, `H(1)` | `SPIDER(0)`: spider 4, plain edge to the input 0. `SPIDER(1)`: spider 5, Hadamard edge to the input 1. A Hadamard edge 4-5. Then `had[1] = 1` |
| `H(0)`, `CZ(1, 0)`, `H(0)` | `SPIDER(1)`: spider 6, Hadamard edge 5-6. `SPIDER(0)`: spider 7, Hadamard edge 4-7. A Hadamard edge 6-7. Then `had[0] = 1` |
| `H(1)`, `CZ(0, 1)`, `H(1)` | `SPIDER(0)`: spider 8, Hadamard edge 7-8. `SPIDER(1)`: spider 9, Hadamard edge 6-9. A Hadamard edge 8-9. Then `had[1] = 1` |
| `SWAP(0, 1)` | `end[0] = 9`, `had[0] = 1`; `end[1] = 8`, `had[1] = 0` |
| end | a Hadamard edge between 9 and the output 2; a plain edge between 8 and the output 3 |

All phases are 0, and `W = 4 + 9 + 1 = 14` so far. The edges between spiders
are 4-5, 4-7, 5-6, 6-7, 6-9, 7-8, 8-9.

| step | condition | effect | work |
|---|---|---|---|
| `["pivot", 6, 7]` | 6 and 7 are joined, interior, phase 0 | `A = {5, 9}` (neighbours of 6 only), `B = {4, 8}`, `C` empty. `TOGGLE`: 5-4 removed, 5-8 added, 9-4 added, 9-8 removed. No phase changes. 6 and 7 removed | `1 + 3 + 3 + 4` |
| `["id", 4]` | neighbours: input 0 (plain), spider 9 (Hadamard) | a Hadamard edge between the input 0 and 9 | 1 |
| `["id", 5]` | neighbours: input 1 (Hadamard), spider 8 (Hadamard) | a plain edge between the input 1 and 8 | 1 |
| `["id", 8]` | neighbours: input 1 (plain), output 3 (plain) | a plain edge between 1 and 3 | 1 |
| `["id", 9]` | neighbours: input 0 (Hadamard), output 2 (Hadamard) | a plain edge between 0 and 2 | 1 |

The identity diagram; `W = 29`.

**`rzz-cx-rz-cx-pass.json`: `rzz(0.3)` equals `cx rz(0.3) cx` up to a
phase**, for the double `0.3`, the angle value `(th, 0)` with
`th = 5404319552844595 / 2^54`. `C` is `rzz(th)` on wires 0, 1, then
`cx(0,1)`, `rz(-th)` on wire 1, `cx(0,1)`.

| primitives | diagram |
|---|---|
| `GADGET(th, {0, 1})` | spiders 4 and 5 with plain edges to the inputs 0 and 1; hub 6 (phase 0), leaf 7 (phase `(th, 0)`); Hadamard edges 6-7, 6-4, 6-5 |
| `H(1)`, `CZ(0, 1)`, `H(1)` | `SPIDER(0)` is 4. `SPIDER(1)`: spider 8, Hadamard edge 5-8. A Hadamard edge 4-8. `had[1] = 1` |
| `Z(-th, 1)` | spider 9, Hadamard edge 8-9, phase `(-th, 0)` |
| `H(1)`, `CZ(0, 1)`, `H(1)` | `had[1] = 1`; `SPIDER(0)` is 4; `SPIDER(1)`: spider 10, Hadamard edge 9-10. A Hadamard edge 4-10. `had[1] = 1` |
| end | a plain edge between 4 and the output 2; a Hadamard edge between 10 and the output 3 |

`W = 4 + 4 + 3 + 1 + 3 = 15` so far.

| step | condition | effect | work |
|---|---|---|---|
| `["unfuse", 9, [], 1]` | 9 is a spider | new vertices 11 (phase 0) and 12 (phase `(-th, 0)`); `phase(9) = 0`; Hadamard edges 9-11, 11-12 | 1 |
| `["pivot", 8, 9]` | joined, interior, phase 0 | `A = {4, 5}` (neighbours of 8 only), `B = {10, 11}`, `C` empty. `TOGGLE`: 4-10 removed, 4-11 added, 5-10 added, 5-11 added. 8 and 9 removed | `1 + 3 + 3 + 4` |
| `["id", 10]` | phase 0; neighbours: output 3 (Hadamard), spider 5 (Hadamard) | a plain edge between 5 and the output 3 | 1 |
| `["gf", 7, 12]` | leaves; hubs 6 and 11, interior, phase 0; `N(6) - {7} = N(11) - {12} = {4, 5}` | `phase(7) = (th, 0) + (-th, 0) = 0`; 12 and 11 removed | `1 + 3 + 3` |
| `["copy", 7]` | a leaf with phase 0; its hub 6 is interior | nothing is added (phase 0); 7 and 6 removed | `1 + 3` |
| `["id", 4]`, `["id", 5]` | phase 0, two plain boundary edges each | plain edges 0-2 and 1-3 | 1 each |

`W = 41`. The phases `(th, 0)` and `(-th, 0)` cancel as rationals; with
`rz(0.3000001)` in `b` the leaf 7 would keep a phase that is neither 0 nor
`pi`, no rule would remove it, and there would be no derivation.

**The emitted examples** ([`emitted/`](examples/v1.2/emitted/), from the
OpenQASM files in `emitted/sources/`, each with its program text):

| file | what it shows |
|---|---|
| `toffoli-clifford-t-equiv-pass.json` | `ccx` against its decomposition into `h`, `t`, `tdg` and `cx`: the seven gadgets of 31.3 against seven `t` gates (21 steps) |
| `layers12-cx-rz-equiv-pass.json` | two layers of `rzz` and `rx` on 12 qubits, angles in radians, against the same with `rzz = cx rz cx` and `rx = h rz h` (131 steps) |
| `clifford-t5-pyzx-equiv-pass.json` | a Clifford+T circuit on 5 qubits against what PyZX's `basic_optimization` made of it (74 steps, with `lc` and `neg`) |
| `clifford-t70-optimised-equiv-pass.json` | a Clifford+T circuit on 70 qubits against the output of Qiskit's transpiler at level 3 (196 steps, `W = 3449`; `wide`) |

Together the four use every rule of section 32.

**Files that must be rejected**, each with its reason at the end of
`context.description`:

| file | what is wrong | result |
|---|---|---|
| `invalid/missing-step.json` | the second example without its last step: spider 4 is left | `invalid` (`not_proven`) |
| `invalid/lc-on-wrong-phase.json` | `["lc", 3]` on an interior spider with phase `pi/4` | `invalid` (`rewrite_step`) |
| `invalid/lc-on-boundary-spider.json` | `["lc", 2]` on a spider with phase `pi/2` that is joined to the input. The claim (`s h s h s` equals `h`) is true and has a derivation; this is not one | `invalid` (`rewrite_step`) |
| `invalid/pivot-not-adjacent.json` | the third example with `["pivot", 6, 8]`: no edge between 6 and 8 | `invalid` (`rewrite_step`) |
| `invalid/vertex-reused.json` | the second example with `["id", 2]` twice: the second names a vertex that is gone | `invalid` (`rewrite_step`) |
| `invalid/t-vs-tdg.json` | `t` against `tdg` with `[["id", 2]]`: the phase is `pi/2`, not 0 | `invalid` (`rewrite_step`) |
| `invalid/zero-scalar.json` | `x` against the empty circuit. `["unfuse", 2, [0, 1], 0]` leaves the spider with phase `pi` hanging beside the wire, a part whose value would be `1 + e^(i pi) = 0` if it could be cut off; `["id", 4]` then treats the wire's spider as an identity. It has degree 3 | `invalid` (`rewrite_step`) |
| `invalid/fail-claim.json` | a fail claim | `invalid` (`malformed`) |
| `invalid/strict-claim.json` | `up_to_global_phase: false` | `invalid` (`malformed`) |
| `invalid/unfuse-unsorted.json` | an `unfuse` with the list `[1, 0]` | `invalid` (`malformed`) |
| `invalid/missing-feature.json` | `requires` without `zx-rewrite` | `invalid` (`malformed`) |
| `invalid/six-controls.json` | an `x` with six controls: a phase product of seven wires | `invalid` (`gate_set`) |
| `unsupported/unknown-rule.json` | a step `["supp", 2, 3]` | `unsupported` (`rewrite_rule`) |
| `unsupported/version-1.1.json` | the first example with `"qucert_version": "1.1"` | `unsupported` (`feature`) |

A 1.0 checker returns `unsupported` (`unknown_member`, for `requires`) for
every file of this directory. A 1.1 checker returns `unsupported`
(`feature`, for `zx-rewrite` in `requires`) for every file but one:
`invalid/missing-feature.json` has no feature it could refuse, and gets
`unsupported` (`evidence_type`) from it.

## 37. Rationale (1.2)

**Why up to a global phase only.** Tracking the factor exactly is possible:
every `c` of section 32 is a power of `sqrt(2)` times `e^(i (r + pi d))`,
and the translation would have to keep the phase of every gate. It would
double what a checker has to get right (a second quantity through every
rule and every row of the gate table, with half-angles) to prove a
statement that sections 20 and 21 already cannot make for most circuits
either, and that the user rarely asks for. The cost of leaving it out is
one obligation, which is met: no factor may vanish (33, *The global phase is
not tracked*).

**Why graph-like diagrams and seven rules.** A general ZX diagram has two
kinds of spiders, parallel edges and self-loops, and a derivation in it
needs a dozen rules (colour change, bialgebra, the copy rules in both
colours) with as many matching conventions. In graph-like form there is one
kind of spider and a simple graph, the translation produces that form
directly, and what the general rules achieve is done by two graph
operations, `lc` and `pivot`. Colour change, the bialgebra and Hopf laws and
Hadamard cancellation are not missing: they are what makes the translation
and `FUSE` correct, used once in the argument of 31.4 and 32.8 instead of
being steps. `unfuse` is the one rule that makes a diagram larger; it is
what lets `lc` and `pivot` be stated for interior spiders only and still be
used at the boundary and on spiders with any phase.

**Why the checker builds the diagram.** A diagram in the certificate would
have to be proven to be the circuit's, which is the translation again. The
translation fuses as it goes (a spider per run of diagonal gates on a wire),
so the diagram is the size of the circuit's non-diagonal structure and a
derivation does not begin with one fusion step per gate.

**Why one circuit and not two diagrams.** The alternative, rewriting the
diagrams of `a` and of `b` to a common form and comparing them under a
vertex map, needs a graph comparison at the end and two derivations.
"`a`, then the inverse of `b`" is one gate list by a table that part II
already has (20.4), one translation, and a final test that reads `n` edges.

**Why vertex numbers are fixed by a counter.** A step has to name vertices,
and the checker must find the same ones. The numbers follow from the gate
list (31) and from the steps (`unfuse` makes the next two), never from a
choice a checker could make differently; and a number is not used again, so
a step that names a removed vertex fails instead of meaning another vertex.
`FUSE` keeps the smaller number for the same reason: no choice.

**Why a broken derivation is `invalid` and not `unsupported`.** `unsupported`
says that this checker cannot decide; another might. A derivation that does
not replay will not replay for any checker. What must not be read into
`invalid` is a verdict on the circuits (33).

**Why this is not complete.** There are equivalent circuits for which the
search of section 35 finds no derivation, and the rule set is not claimed to
be complete for diagrams with arbitrary phases. The format does not depend
on it: more rules can be added by a minor version (a checker answers
`unsupported`, `rewrite_rule`, for one it does not know), and a better
search needs no change at all.

One family is known to have no derivation, whatever the search. Call a phase
*proper* when it is not a multiple of `pi/2`. No condition of section 32
holds for a spider because of a proper phase, and what the rules do to one is
little: add a multiple of `pi/2` to it, negate it (`neg`), move it
(`unfuse`), add it to another phase (`FUSE`, `gf`), or remove its spider
when that is the hub of a leaf of phase 0 or `pi` (`copy`). Every rule is an
equation for all values of the phases its condition does not test. So a
derivation remains one when the proper phases of `D_0` are changed, as long
as every sum of them that the derivation forms and then tests keeps its
value; and where it adds two of them, or removes one, the map of `D_0`
depends on those two only through their sum, or not at all on the one. For a
diagonal circuit that is a statement about its phases: the map is
`e^(i f(x))` with `f(x)` the sum of the phases of the gadgets (and of the
spiders of the wires) whose set has odd parity in `x`, and two gadgets on
different sets never enter through their sum alone. Hence proper phases are
only ever added *on the same set*, and a set whose phases do not add up to a
multiple of `pi/2` keeps a proper phase to the end.

The identities that need more are the *spider-nest identities*:
`PHASE(2 pi; Q)` is the identity for every `Q`, and for `m = |Q| >= 4` its
`2^m - 1` gadgets carry the proper phases `+-pi/2^(m-2)` on `2^m - 1`
different sets. That is what is left of a gate against itself (the gate list
"`g`, then the inverse of `g`") when section 20.4 writes the inverse with
`g` itself, so that the phases of the two add instead of cancelling, and `g`
has a phase product of four or more wires: `x`, `y`, `z` or `h` with three
or more controls, `swap` or `iswap` with two or more. No generator can do
better with the seven rules of 1.2. With three wires the phases
are `+-pi/2` and `lc` removes them; a gate against its inverse with opposite
angles (`rz`, `p`, `t`, ... under any number of controls) cancels pair by
pair. The rule for spider nests is the rule `pp` of version 1.3 (part IV,
section 40): it states that the phases of gadgets on different sets may
change together when their phase polynomial stays the same function, which
is the statement that this argument shows the seven rules cannot make.

## 38. Clarifications within 1.2

The points below were found after part III was written, by the independent
checker (qucert) implementing the text and by comparing it with qassert's
reference checker on generated and on hostile certificates. Each is settled
in the section named. Neither implementation accepted a certificate it
should not have, and none of these points changes that; the version stays
1.2, and no certificate that a conformant generator issued under the earlier
text changes its status, with one exception that no generator has reached:
the two limits on the size of a diagram refuse derivations that the earlier
text admitted (the first row). The examples of section 36 are unchanged.

| point | settled as | section |
|---|---|---|
| memory within the work budget | the work bounds time, not memory: an `lc` or a `pivot` can make `k^2 / 2` edges for `k` gates. New limits on the diagram itself: at most `2^22` spiders at any time (the translation's and those of `unfuse` together) and at most `2^22` edges, the edges tested on the number a step would leave, after its work is charged and before it is applied | 33, 34 |
| which edge type `id` gives next to one boundary vertex | `s XOR t` in both boundary cases, `s` being the type of the edge to the boundary vertex | 32.1 |
| `gf` on two spiders that are each other's hub | allowed: an instance of the rule with `k = 0`, `c = sqrt(2)` | 32.5, 32.8 |
| when the gate set is decided | for the whole gate list "`a`, then the inverse of `b`", after the tolerance (point 3) and before the translation and any charge: `gate_set` wins over a limit that the translation would meet first | 33 |
| the order after the first checks of 16.1 | required for minor version 2 or higher: top level, hashes, angle rule, circuits and then `requires`, angles read from floats, ring order, source texts, claim and evidence | 29.1 |
| an unknown member of `evidence` and a wrong hash | `invalid` (`hash_mismatch`): the hashes come before anything looks into `evidence` | 29.1, 33 |
| a 1.1 file with evidence `zx-rewrite`, a circuit of more than 64 wires and no `wide` | `invalid` (`malformed`), by the circuits; with `wide` listed, `unsupported` (`evidence_type`) | 29.1 |
| `requires` with `zx-rewrite` and evidence of another type, or the reverse | `invalid` (`malformed`): `requires` is exactly the set of features used, decided with the circuits | 29.1 |
| what a checker reports | SHOULD: the work charged also when the result is not `valid`, and the index of the step at which a replay stopped, for `rewrite_step` and for `resource_limit` | 33 |
| what a 1.1 checker answers for the examples | `unsupported` (`feature`), except for `invalid/missing-feature.json`: `unsupported` (`evidence_type`) | 36 |
| "in this order" in point 2 of the check | each condition is decided for all steps before the next: malformed step forms, then unknown rules, then arguments | 33 |
| a file with minor version 2 and no evidence `zx-rewrite` | checked as its content says; "the lowest version" is a rule for generators | 29.1 |
| a `z` with exactly one control inside another row | `CZ`, wherever it is reached | 31.3 |
| the work `2n` | charged once, when the translation starts; the completion of the diagram is not charged | 34 |
| completeness | a family without a derivation under the seven rules is named: spider-nest identities, as left by a self-inverse gate with a phase product of four or more wires against itself | 35, 37 |

One reading that conformant checkers share is recorded here as well: a
reference implementation need not decide every evidence type. qassert's
(`qassert.core._zxcheck`, 35) replays rewrite proofs only and answers
`unsupported` (`evidence_type`) for a file whose evidence is of another type
of parts I and II; that is a limit of that program, as `unsupported` always
is, and not a reading of the format.

Three changes on the generator's side accompany these (section 35):
qassert's search and its replay test the two size limits, so that no
derivation is handed out that a checker would refuse; its reference checker
follows the order of 29.1 and decides the gate set before the translation;
and it answers a failure to allocate with `unsupported`, as section 10 asks
for any internal error.

# Part IV: version 1.3

Sections 39 to 46 are version 1.3. They add to parts I to III and change
nothing in them: a file with `"qucert_version": "1.0"`, `"1.1"` or `"1.2"` is
checked exactly as before, and a 1.3 checker returns for it what a checker of
its version returns (39.1).

What 1.2 does not cover is an equivalence that holds only because a *phase
polynomial* is trivial. A diagram has phase gadgets with the phases `beta_i`
on the sets `P_i` of spiders (31.1); together they are the factor
`e^(i f(s))` with `f(s) = sum_i beta_i * (the parity of the bits of P_i)`.
The seven rules of section 32 add two phases only when they sit on the same
set (`gf`). But `f` can be 0 modulo `2 pi` for every `s`, or be the `f` of
fewer gadgets, without any two sets being equal: a `z` with three controls
applied twice leaves 15 phases `+-pi/4`, on 11 gadgets and on the four
spiders of the wires, which together are the identity, and no rule of
section 32 removes one of them (37).
Version 1.3 adds one rule for that:

| | what | section |
|---|---|---|
| rule `pp` of evidence `zx-rewrite` | *phase-polynomial rewriting*: one step gives the leaves of any number of phase gadgets new phases, when the phase polynomial of those gadgets is, with the new phases, the same function of the bits of their spiders modulo `2 pi`. The test is the exact one of section 21.3 | 40 |

Nothing else is new: the diagrams (30), the translation (31), the seven
rules (32) and the check (33) are those of part III, with the additions of
sections 40 to 42. The rule keeps the map of the diagram exactly (its factor
is 1), and its condition is decided with dyadic rationals alone.

Contents of part IV: 39 the 1.3 file · 40 the rule `pp` · 41 the check ·
42 limits and work · 43 emitting from qassert · 44 examples · 45 rationale ·
46 clarifications within 1.3.

## 39. The 1.3 file

### 39.1 Version and `requires`

A file that uses anything of part IV has `"qucert_version": "1.3"`, and its
`requires` (16.1, 29.1) has one more feature:

| feature | the file has |
|---|---|
| `zx-pp` | a step of the rule `pp` (40) in its derivation: precisely, `evidence` is a JSON object whose `type` is the string `zx-rewrite` and whose `steps` is a JSON array, and some element of that array is a non-empty JSON array whose first element is the string `pp` |

The definition is in terms of the JSON value so that it can be decided where
29.1 decides `requires`, in (d), before anything else of the evidence is
looked at: it does not ask whether the derivation is well formed, whether
the claim fits, or how many steps there are. A file with evidence
`zx-rewrite` and a `pp` step has both features, `zx-pp` and `zx-rewrite`.

The rules of 16.1 and 29.1 hold with this table added to theirs: in a file
with minor version 3 or higher, `requires` MUST be exactly the set of the
features of the three tables that the file uses (`malformed` otherwise),
sorted by byte order: `rational-angles`, `source-text`, `wide`, `zx-pp`,
`zx-rewrite` (`zx-pp` comes before `zx-rewrite`). A generator SHOULD write
the lowest version that has everything the file uses: 1.3 only for a file
whose derivation has a `pp` step; a derivation with the seven rules of
section 32 alone is a 1.2 file. That is a rule for generators.

**Which part applies.** As in 16.1 and 29.1, the minor version decides, and
nothing else:

- minor version 0, 1 or 2: parts I to III as 29.1 says, and nothing of part
  IV. For such a file a 1.3 checker returns what 29.1 says. In particular,
  in a file with minor version 1 or 2 the name `zx-pp` in `requires` is not
  a name of the tables of that version: `unsupported` (`feature`), in step 3
  of 16.1. And in a file with minor version 2, a step whose rule name is
  `pp` is a step of a rule that 1.2 does not have: `unsupported`
  (`rewrite_rule`), in point 2 of the check of section 33, also for a 1.3
  checker; such a file does not *use* the feature `zx-pp` (which its version
  does not have), so its `requires` is tested without it in (d). Neither
  file can be `valid`.
- minor version 3 or higher: parts I to IV. A minor version above 3 is
  processed by the rules of 1.3; what such a file has that 1.3 does not
  define is answered member by member, as `unsupported`.

The order of checks of 16.1 and 29.1 is unchanged, with the five feature
names above in step 3 when the minor version is 3 or higher, and (d)
deciding `requires` with `zx-pp` among the features.

**What an older checker answers.** A 1.2 checker processes a 1.3 file by the
rules of 1.2 (29.1): it meets `zx-pp` in `requires`, which is not one of its
four names, and answers `unsupported` (`feature`) before it reads a circuit.
A 1.1 checker answers the same for `zx-pp` or `zx-rewrite`, a 1.0 checker
`unsupported` (`unknown_member`, for `requires`). None of them can answer
`valid` or `invalid` to a file that has a `pp` step and is otherwise well
formed. (That is what the feature is for. Without it a 1.2 checker would
still answer `unsupported`, with `rewrite_rule`, but only in point 2 of the
check of section 33, after the hashes, the circuits and the source texts,
any of which it may answer first.)

### 39.2 What stays

Evidence `zx-rewrite` is the evidence type of 29.2, for the same claims
(`equivalence`, `pass`, `unitary`, up to a global phase), the same gates and
widths. Its only member besides `type` is `steps` (33). Sections 30 and 31
are unchanged, so the diagram `D_0` of a claim, its vertex numbers and the
work of the translation are the same in a 1.2 and in a 1.3 file. The seven
rules of section 32 are unchanged. A derivation without a `pp` step is
replayed in a 1.3 file exactly as in a 1.2 file, step by step and work unit
by work unit.

## 40. The rule `pp`: phase-polynomial rewriting

### 40.1 The step

    ["pp", [[g_1, m_1, k_1], [g_2, m_2, k_2], ..., [g_j, m_j, k_j]]]

The rule has one argument, a JSON array of `j >= 0` *entries*. An entry is a
JSON array of exactly three elements:

- `g_i`, a vertex number (33: a JSON integer with `0 <= g_i < 2^53`);
- `m_i` and `k_i`, JSON integers (never strings, never `true` or `false`)
  with `0 <= k_i <= 29` and `0 <= m_i < 2^(k_i + 1)`, and `m_i` odd unless
  `k_i = 0`. They name the *new phase* `pi * m_i / 2^(k_i)` of `g_i`, in
  lowest terms and below `2 pi`: `[g, 0, 0]` is the phase 0, `[g, 1, 0]` is
  `pi`, `[g, 1, 1]` is `pi/2`, `[g, 3, 1]` is `3 pi/2`, `[g, 7, 2]` is
  `7 pi/4`. (`[g, 2, 1]`, `[g, 4, 2]` and `[g, 2, 0]` are not entries: the
  first two are not in lowest terms, the third is not below `2 pi`.)

The entries are in strictly ascending order of `g_i`: `g_1 < g_2 < ... <
g_j`. So no vertex is named twice. A step of another form is `malformed`
(41). The list may be empty; the step then does nothing and costs the work
1.

### 40.2 The condition

The condition has two parts. They are tested at different points of a step
(40.4), so they are named.

**(A) The gadgets.** For every entry `i`:

- `g_i` is a leaf (30.1: a spider of degree 1 whose neighbour is a spider);
  let `h_i` be its hub (that neighbour);
- `h_i` is interior (all its neighbours are spiders) and its phase is 0;

and for every two different entries `i` and `i'`:

- `h_i != h_i'` (two leaves on one hub are not two gadgets), and
- there is no edge between `h_i` and `h_i'`.

The last clause is necessary: (B) does not imply it, and without it the rule
would be unsound. Two spiders joined to each other and to nothing else are
each other's leaf and hub (32.5), with an empty `P` for either, so that (B)
asks nothing of a step that names both. With the phases `alpha` and `beta`
the pair is the number `(1 + e^(i alpha) + e^(i beta) - e^(i (alpha + beta))) / sqrt(2)`:
`sqrt(2)` for the phases 0 and 0, and `1.707... + 0.292... i` when both are
re-phased to `pi/4`, a factor that is not 1 (and with `pi/2` and `3 pi/2`
the pair is 0; 40.5 and `invalid/pp-two-hubs-joined.json`). The same holds
wherever two named hubs are joined: the bits of the two hubs are then not
summed independently, which is what 40.5 uses. The clause before it,
`h_i != h_i'`, is implied by (B) for every step that changes a phase: two
named leaves `g`, `g'` on one hub would each be in the `P` of the other, the
set `{g'}` is inside no other `P` (a leaf has one neighbour), so its
coefficient would be `delta` of the entry of `g` alone, which is an even
integer only when it is 0, and likewise for `g`. It is kept all the same:
it makes the `2j` vertices of a step different (40.5), and a step that names
two leaves of one hub is refused in (A), before anything is counted or
charged, instead of being a step that may only do nothing.

Let `P_i = N(h_i) - {g_i}`, the set of the other neighbours of the hub, and
`w_i = |P_i| = deg(h_i) - 1`. `P_i` may be empty, and it may be a single
spider. By (A), no `P_i` contains a `g_i'` or an `h_i'` of the step (40.5).
Nothing is asked of the spiders in the `P_i`: they may be interior or joined
to boundary vertices, have any phase, be joined to each other, be leaves or
hubs of gadgets that the step does not name, and occur in any number of the
`P_i`. Two entries may have the same set `P_i = P_i'`. Nothing is asked of
the phase of `g_i` either.

**(B) The polynomial.** Let `(r_i, d_i)` be the phase of `g_i` before the
step (30.2, so `0 <= d_i < 2`), and `d'_i = m_i / 2^(k_i)`. The *difference*
of entry `i` is

    delta_i = (d_i - d'_i) mod 2,        0 <= delta_i < 2,

a dyadic rational. When `delta_i != 0`, write it in lowest terms as
`delta_i = a_i / 2^(e_i)` with `e_i >= 0` (`a_i` is odd; for `e_i = 0`,
`delta_i = 1`). For every non-empty set `M` of spiders let

    c_M = sum over the entries i with  delta_i != 0,  M inside P_i  and  |M| <= e_i + 1
          of  delta_i * (-2)^(|M| - 1).

(B) is: **every `c_M` is an even integer.** Only finitely many `c_M` have a
term at all, namely those of the sets that the sum of 40.4 counts; a checker
forms exactly those. A set `M` gets terms from every entry whose `P_i`
contains it, so the `c_M` are sums over entries and cannot be tested entry
by entry. (All terms of one `c_M` have the same sign, that of
`(-2)^(|M| - 1)`, so the sign does not affect the test; it is kept because
`c_M` is then the coefficient of 21.3.)

The radian parts `r_i` play no role, and the step does not change them.

### 40.3 The effect

For every entry: `phase(g_i) = (r_i, d'_i)`, with `r_i` the first component
of the phase of `g_i` before the step. Nothing else changes: no vertex and
no edge is made or removed, `next` stays, and no other phase changes. (An
entry with `delta_i = 0` leaves its leaf as it is.)

*Factor:* `c = 1`. The map of the diagram is the same before and after the
step, not only up to a factor (40.5).

The step removes nothing. A leaf that it gives the phase 0 or `pi` is then
removed with its hub by `copy` (32.7), one of phase `pi/2` or `3 pi/2` by
`lc` on the leaf and then on the hub (32.2); the phase of a spider `v` that
is not a leaf takes part in a `pp` step after `["unfuse", v, [], 1]` (32.4)
has moved it to a leaf `w` with the hub `x` and `P = {v}`, and `["id", x]`
(32.1) moves the new phase back.

### 40.4 Work, and the order of the tests

The number of *terms* of a step is the number of pairs (entry, set) that
(B) sums over:

    T = sum over the entries i with delta_i != 0
        of  sum_{s = 1 .. min(w_i, e_i + 1)} binomial(w_i, s)

(an entry with `delta_i = 0` or with `w_i = 0` has no terms). The *work* of
the step is

    1 + sum_i deg(h_i) + T,

all on the diagram before the step.

The tests of a `pp` step come in this order, which differs from that of the
other rules (34) in that a part of the condition comes after the work:

1. condition (A): `invalid` (`rewrite_step`) if it does not hold;
2. the `delta_i`, `e_i` and `T`. If `T > 2^22` the step is not applied:
   `unsupported` (`resource_limit`), and nothing is charged for the step;
3. the work is charged (`unsupported`, `resource_limit`, when the total
   exceeds the budget);
4. condition (B): `invalid` (`rewrite_step`) if some `c_M` is not an even
   integer;
5. the effect.

So a step whose polynomial is not kept *and* whose terms or work are over a
limit is `unsupported` (`resource_limit`): a checker does not enumerate the
sets of a step before it has charged for them. `T` is computed from the
`w_i` and `e_i` alone, without forming a set; the sum can be stopped as soon
as it exceeds `2^22` (the binomials are then of no further interest), which
takes at most 30 multiplications and divisions per entry. No test on the
size of the diagram is needed: the step makes no vertex and no edge.

### 40.5 Why the rule is sound

*Claim.* If (A) and (B) hold, `[D] = [D']` for the diagram `D` before the
step and `D'` after it.

*The value of a gadget.* Take one entry, with leaf `g`, hub `h`, phase
`beta = r + pi d` of `g`, and `P = N(h) - {g}`. In the sum of 30.3 the bit
`s_g` occurs in the factor `e^(i beta s_g)` of `g` and in the edge between
`g` and `h` and nowhere else, because `g` has degree 1. The bit `s_h` occurs
in that edge and in the edges from `h` to the spiders of `P` and nowhere
else: `h` has phase 0, and all its edges are Hadamard edges to spiders
((A) and (G2)). Summing the two bits, with `p` the parity of the bits of the
spiders of `P` (0 for an empty `P`):

    sum over s_h, s_g of  e^(i beta s_g) * (-1)^(s_g s_h) / sqrt(2) * prod_{v in P} (-1)^(s_h s_v) / sqrt(2)
      = 2^(-(|P| + 1)/2) * sum over s_h of (1 + e^(i beta) (-1)^(s_h)) (-1)^(s_h p)
      = 2^(-(|P| + 1)/2) * ((1 + e^(i beta)) + (1 - e^(i beta)) (-1)^p)
      = 2^((1 - |P|)/2) * e^(i beta p).

(This is the value of 31.4 and 32.8.)

*Several gadgets.* By (A) the `2j` vertices `g_1, h_1, ..., g_j, h_j` are
different: the hubs are different from each other by (A); a leaf has one
neighbour, its hub, so two entries with the same leaf would have the same
hub; and if a leaf `g_i` were a hub `h_i'`, then `h_i'` would have the
single neighbour `h_i`, which makes `g_i' = h_i` and joins the two hubs
`h_i` and `h_i' = g_i` by an edge, against (A). Likewise no `P_i` contains
one of these vertices: not a hub, because no two hubs are joined; not a leaf
`g_i'`, whose only neighbour is `h_i'`. So the bits of the `2j` vertices can
be summed gadget by gadget, each sum being the one above with all other bits
held fixed, and the whole sum of 30.3 is

    [D](y, x) = sum over the other bits of  (the factors of the rest of the diagram)
                * prod_i 2^((1 - |P_i|)/2) * e^(i sum_i beta_i p_i(s))

where `p_i(s)` is the parity of the bits of `P_i` and "the rest" does not
involve the `g_i`, `h_i` or their edges. The step changes `beta_i = r_i +
pi d_i` to `r_i + pi d'_i` and nothing else, so `[D]` and `[D']` are the same
sum except for the last factor, and the quotient of the two last factors is

    e^(i pi sum_i (d_i - d'_i) p_i(s)) = e^(i pi F(s)),    F(s) = sum_i delta_i p_i(s)

(`d_i - d'_i` and `delta_i` differ by an even integer and `p_i(s)` is an
integer). It remains to show that `F(s)` is an even integer for every
assignment `s` of bits to the spiders.

*The polynomial.* For bits, the parity of a set `P` is
`(1 - prod_{v in P} (1 - 2 s_v)) / 2`, and expanding the product,

    p(s) = sum over the non-empty M inside P of (-2)^(|M| - 1) * s^M,     s^M = prod_{v in M} s_v

(the identity that section 21.3 uses). Hence
`F(s) = sum_M C_M s^M` with `C_M = sum over the i with M inside P_i of
delta_i (-2)^(|M| - 1)`. The terms that `c_M` leaves out of `C_M` are those
with `|M| >= e_i + 2`, and each of them is `+-a_i * 2^(|M| - 1 - e_i)`
with an exponent of at least 1: an even integer. So `C_M - c_M` is an even
integer, and by (B) every `C_M` is an even integer. `s^M` is 0 or 1, so
`F(s)` is an even integer for every `s`, and `e^(i pi F(s)) = 1`. ∎

The claim does not need the converse of (B), but generators do:

*Exactness.* If some `c_M` is not an even integer, there is an assignment
`s` with `F(s)` not an even integer. Take such an `M` with the fewest
elements, and `s` with `s_v = 1` exactly for `v` in `M`: then
`F(s) = sum over the non-empty M' inside M of C_M'`, in which every term but
`C_M` is an even integer. (This is the Moebius inversion of 21.3.) So (B)
holds exactly when the two phase polynomials are the same function of the
bits of the spiders modulo `2 pi`: the rule refuses no re-phasing that keeps
that function, and admits none that changes it. It may still refuse a step
that keeps the *map* (the bits of the spiders are summed over, and need not
all matter); such a step is not an instance of this rule.

*Nothing can be zero.* The factor is 1, and the step removes nothing. In
particular it cannot be used to cut a part of a diagram off: a diagram
whose map is not zero before a `pp` step has the same map after it, and the
remark of 33 (*The global phase is not tracked*) holds with eight rules as
with seven. The two cases that look degenerate are instances like any
other: a gadget with an empty `P` (a leaf and a hub joined to nothing else)
has the value `sqrt(2)` whatever the phase of the leaf, `T = 0` for it, and
the step may give its leaf any phase; and two spiders that are each other's
leaf and hub (32.5) can be named by one entry (either of them as the leaf,
if the other has phase 0) but not by two, because the two hubs would be
joined. With both named, new phases `pi/2` and `3 pi/2` would make the pair
the number `1 + i - i - 1 = 0`; (A) is what excludes it.

*The properties of 30.1.* (G1) to (G3) are about vertices and edges, which
the step does not touch. The new phases are phases in the sense of 30.2
(dyadic, `0 <= d < 2`), with a denominator of at most `2^29`.

*Sources.* That a phase polynomial over parities is trivial exactly when
its coefficients in the monomial basis are even, and that this is a
statement about Reed-Muller codes, is from M. Amy and M. Mosca, "T-count
optimization and Reed-Muller codes" (IEEE Trans. Inf. Theory 65, 2019). The
identities themselves are known in the ZX calculus as *spider-nest
identities*: N. de Beaudrap, X. Bian and Q. Wang, "Techniques to reduce
pi/4-parity-phase circuits, motivated by the ZX calculus" (EPTCS 318, 2020)
and "Fast and effective techniques for T-count reduction via spider nest
identities" (TQC 2020); phase gadgets are those of Kissinger and van de
Wetering (32.8). The rule here states all of these identities at once, by
their criterion instead of by a list, and for phases of any dyadic
denominator.

## 41. The check (1.3)

For a file with minor version 3 or higher, section 33 holds with these
changes. For a file with minor version 2 nothing changes (39.1).

**The table of rules** has an eighth row:

| rule | step | section |
|---|---|---|
| `pp` | `["pp", [[g_1, m_1, k_1], ..., [g_j, m_j, k_j]]]` | 40 |

**Point 2 (the form of the derivation).** "One of the seven names" becomes
"one of the eight names": `id`, `lc`, `pivot`, `unfuse`, `gf`, `neg`,
`copy`, `pp`. The order of point 2 is unchanged: every step is a non-empty
array with a string first (`malformed`); then an unknown name anywhere is
`unsupported` (`rewrite_rule`); then the arguments of every step
(`malformed`). The arguments of a `pp` step are of the right form when the
step has exactly two elements, the second is a JSON array, every element of
that array is an entry (40.1: an array of exactly three integers within
their ranges, `m_i / 2^(k_i)` in lowest terms), and the `g_i` are strictly
ascending. All of that is `malformed` when it fails, also a number out of
its range (`k_i = 30`, `m_i = 2^(k_i + 1)`, an even `m_i` with `k_i > 0`)
and a string where a number is asked for (`"9007199254740992"` for a `g_i`):
none of it is `rewrite_step`, and none of it is found during the replay.

A `g_i`, `m_i` or `k_i`, or the argument of any other rule, that is not a
JSON number of section 2 at all (`9007199254740992` or more in magnitude,
or a number written with a fraction or an exponent, such as `1.0`) is not
met in point 2. It makes the file `malformed` when the file is read (16.1),
before the version, the members, `requires` and the rule names are looked
at: a file with such a number *and* an unknown rule, an unknown member, an
unknown feature or another major version is `invalid` (`malformed`), not
`unsupported`, and no work is reported for it (46).

**Point 6 (the replay).** For a `pp` step the order is that of 40.4:
condition (A), the limit on `T`, the work, condition (B), the effect. For
the other seven rules it is the order of 33 and 34.

**Results.** No new status or code. For a `pp` step:

| status | code | when |
|---|---|---|
| `invalid` | `malformed` | the step or an entry is not of the form of 40.1 (in point 2); a number of the file is not a JSON number of section 2 (when the file is read, 16.1) |
| `invalid` | `rewrite_step` | (A) does not hold (a `g_i` is not a vertex, not a spider or not a leaf; a hub with a boundary neighbour or a phase other than 0; a hub of two entries; two hubs joined), or (B) does not hold |
| `unsupported` | `resource_limit` | `T > 2^22`, or the work goes over the budget |
| `unsupported` | `rewrite_rule` | the file has minor version 2 (39.1) |

The reports of 33 (the number of steps, the work, the index of the step at
which a replay stopped) are as there. When a `pp` step is refused for
`T > 2^22` the work reported is the work before the step; when it goes over
the budget, the work with its charge; when (B) fails, the work with its
charge as well (the charge was made, 40.4).

**What `valid` means** is what it means in 33: every step keeps the map up
to a factor that is not zero (32.8, and 1 for `pp`), so `U_a = e^(it) U_b`.

**Points of detail.** These are the places where two implementations of
this section could differ; each is settled as stated.

| point | settled as |
|---|---|
| which `d_i` enters `delta_i` | the second component of the phase of `g_i` as the diagram holds it before the step, already reduced to `0 <= d_i < 2`; `delta_i` is reduced modulo 2 again, to `0 <= delta_i < 2` |
| `e_i` | from `delta_i` in lowest terms, not from `k_i` and not from the denominator of `d_i`: for `d_i = 7/4` and the new phase `[g, 3, 2]`, `delta_i = 1` and `e_i = 0` |
| `delta_i = 1` | has terms: `e_i = 0`, so the sets of one spider, each with the term 1 |
| sets larger than `e_i + 1` | are not formed for entry `i`, and not counted in `T`, although another entry with a larger `e` may form the same set |
| the same set from several entries | one `c_M`, the sum of their terms; `T` counts it once per entry |
| equal `P_i` for two entries | allowed; `gf` is not needed first |
| a spider of some `P_i` that is a leaf or a hub of a gadget *not* named in the step | allowed; it is a spider like any other. A leaf of *another* hub can be in no `P_i` (its only neighbour is its own hub), and a second leaf on a named hub `h_i` is in `P_i` |
| a hub with two leaves | one of the two leaves can be named; the other is then in `P_i`. Both cannot (the same hub) |
| the hub's phase | must be `(0, 0)` exactly; a hub with phase `pi` is first made 0 by `neg` |
| an entry that names a boundary vertex or a number that is no vertex | `invalid` (`rewrite_step`), by (A), as for every rule (32) |
| the order of (A) among entries | not observable: any failure of (A) is the same result, and nothing is charged before all of (A) holds |
| the empty list | a step that does nothing; work 1 |
| `requires` | `zx-pp` exactly when a step named `pp` is in the list (39.1), whatever else the step is: a `pp` step with malformed arguments, in a file that lists `zx-pp`, is `malformed` in point 2 of the check, not in (d) |
| the radian part | never changes; a leaf with the phase `(0.3, 1/4)` can be given `(0.3, 0)`, and never `(0, 0)` |

## 42. Limits and work (1.3)

The limits of section 34 apply, with one more for a file of minor version 3
or higher (exceeding it is `unsupported`, `resource_limit`):

| what | limit |
|---|---|
| terms of one `pp` step | `T <= 2^22` (40.4) |

and `W` of section 34 has the work of the `pp` steps among "the work of the
steps": `1 + sum_i deg(h_i) + T` each. The budget is the same, `W <= 2^32`,
with the same two MUSTs: a checker MUST NOT refuse a certificate for work or
for the terms of a step when `W` and every `T` are within these limits, and
MUST NOT return `valid` when one is not. `W` and every `T` are functions of
the certificate alone.

*Why a limit on `T` besides the work.* For the same reason as the limits on
the size of a diagram (34): the work bounds time, not memory. A checker
holds one number per set `M` while it tests (B), up to `T` of them, and a
set is up to 30 vertex numbers. With `T <= 2^22` that is a bounded amount,
though not a small one: for a step at the limit, the two implementations
that exist (qucert and qassert's reference checker, both in Python) hold
between 0.25 and 0.45 GB for the sums while they test (B), and nothing of
it after the step.
And `T` is not bounded by anything else: a hub with `w`
neighbours and a difference with `e = 29` has `binomial(w, 30)` sets of the
largest size alone, which for `w = 100` is above `10^25`. The limit is
tested on a number that is computed without forming a set (40.4), so a step
that is refused allocates nothing.

What the limits bound, for a `pp` step:

- *Time.* (A) is tested in time proportional to the number of entries plus
  the degrees of the hubs (a set of the hubs, and for each hub a pass over
  its neighbours); that is at most the `1 + sum_i deg(h_i)` that the step
  is charged when (A) holds, and a step for which (A) fails ends the check.
  (B) takes `T` additions of small numbers.
- *Memory.* At most `T <= 2^22` sums at a time, none after the step: a
  transient of some hundreds of megabytes at the limit (above; 0.25 to 0.45
  GB measured, depending on how many of the sets are different and how
  large they are), and negligible for the steps that derivations have. (A
  checker that takes the sets by their smallest spider holds the sums of one
  spider's sets at a time, which is usually far fewer; nothing requires
  it.)
- *Numbers.* A term `delta_i (-2)^(|M| - 1)` has a denominator of at most
  `2^29` and an absolute value below `2^30`; a `c_M` is a sum of at most
  `2^22` of them. The new phases have a denominator of at most `2^29`, so
  the bound of section 34 on the `d` of a phase (a denominator of at most
  `2^29`) holds in 1.3 as well: `k_i <= 29` is what keeps it.
- *The file.* An entry takes about 10 to 25 bytes. The number of entries of
  a step is limited by the file size only; the entries of a step that passes
  (A) are at most half as many as the diagram has spiders, `2^21`: every
  entry has a leaf and a hub of its own (the `2j` vertices are different,
  40.5).

How far the limit is from what derivations need: the step that removes a
spider nest on `m` wires (one gadget on every non-empty set of the wires,
differences with `e = m - 2`) has `T = 3^m - 2^m - 1`: every pair of a set
and a non-empty subset of it, except the set of all `m` wires as a subset
of itself. That is 64, 210 and 664 for `m = 4, 5, 6`, the largest nests the
gate set makes. The largest `T` of the examples of section 44 is 210, and
the largest that qassert's search has produced in its tests and benchmarks
is 2618 (135 entries, for an `iswap` with four controls against itself);
the comparison of the two checkers on generated circuits (46) met one of
`T = 3320` with 299 entries (a generated circuit followed by its inverse,
against the empty circuit), about a 1260th of the limit. A
step near the limit would be one on gadgets with phases that are multiples
of `pi/4` on some three hundred common spiders (`w^3 / 6` sets for each).

## 43. Emitting 1.3 certificates from qassert (informative)

- **When.** The engine `zx` and the certificate after another engine (35)
  search with the seven rules first, exactly as before, and a derivation
  found that way is a 1.2 file, byte for byte what it was. Only when that
  search stops at a diagram that is not the identity does the search go on
  with the rule `pp`; a derivation that then has a `pp` step is a 1.3 file
  with the features `zx-pp` and `zx-rewrite`. There is no certificate of
  version 1.3 where one of version 1.2 exists.
- **The search.** Where no rule of section 32 applies, `qassert.core._zxprove`
  takes the gadgets that (A) admits, in groups that share no spider, and
  for each group solves for new phases with the same polynomial: a linear
  system modulo `2^(K+1)` (with `2^K` the largest denominator of the group)
  that has one equation for every set `M` of 40.2, one unknown for every
  gadget and one for the phase of every spider of the group. It is solved
  by elimination, the unknowns in an order of preference, so that the
  phase of a gadget is 0 whenever the others can carry the polynomial:
  spiders first, then gadgets on small sets, and last the gadgets on a
  spider that the polynomial does not depend on. The result is applied when
  it leaves fewer gadgets with a phase other than 0, or as many and fewer
  with a phase that is not a multiple of `pi/2`. The phase of a spider is
  changed as 40.3 describes (`unfuse`, the `pp` step, `id`). Then the seven
  rules go on: `copy` removes the gadgets that got the phase 0, `lc` those
  with `pi/2`. This is repeated, at most 64 times.
- **What it closes.** A gate against itself, for every gate of the
  vocabulary with every number of controls that the gate set has (section
  37 named `x`, `y`, `z` and `h` with three or more controls and `swap` and
  `iswap` with two or more as having no derivation in 1.2): each now has a
  derivation, with one `pp` step for a spider nest and a few for a
  controlled `iswap`, where the search has to go on between them. More
  generally a group of gadgets is rewritten whenever its
  phase polynomial is that of fewer gadgets *on the same sets*; the search
  does not make gadgets on new sets.
- **What it does not close.** The search is still a heuristic (35). In
  particular the polynomial of a `pp` step is over the bits of the spiders
  as independent variables. Where two groups of gadgets cancel only through
  the Hadamard edges between their spiders (a diagonal gate carried through
  a non-diagonal, non-Clifford part of the circuit and back, as in a gate
  with four or more controls against Qiskit's decomposition of it, which
  for `c4x` is built with relative-phase Toffoli gates), the search leaves
  spiders with phases `+-pi/4` next to each other on a wire, and neither
  the seven rules nor `pp` apply. There is then no certificate.
- **Cost.** Nothing changes for a claim that the seven rules prove. For one
  that they do not, the search with `pp` goes on from the diagram where the
  first search stopped, within the same work limit (35: `2^23` for `auto`
  and for a certificate after another engine, `2^32` for the engine by
  name), and it solves a system only when the system has at most `2^22`
  coefficients.
- **Self-check, limits.** As in 35: every `pp` step is applied through the
  code that tests (A) and (B) and charges the work, and the derivation is
  replayed from the gate lists before it is handed out.
  `qassert.core._zxcheck` checks 1.2 and 1.3 files; `tests/zxspec.py`
  implements sections 40 to 42 from this text as it does 30 to 34.

## 44. Examples (1.3)

[`docs/examples/v1.3/`](examples/v1.3/): one certificate written by hand
and replayed below, certificates that qassert emits
([`emitted/`](examples/v1.3/emitted/)), and files that must be rejected
([`invalid/`](examples/v1.3/invalid/),
[`unsupported/`](examples/v1.3/unsupported/)).

**`ccp-2pi-identity-pass.json`: a phase `2 pi` under two controls is the
identity.** `n = 3`; circuit `a` is one gate, `p` on qubit 2 with the angle
`[2, 0]` (`2 pi`, the angle value `(0, 2)`) and the controls 0 and 1;
circuit `b` is empty. The inputs are 0, 1, 2, the outputs 3, 4, 5, and the
first spider is 6. The gate is `PHASE((0, 2); {0, 1, 2})` (31.3): seven
`GADGET`s with `beta = +-(0, 2) / 4`, that is `(0, 1/2)` on the sets of odd
size and `(0, -1/2)`, as a phase `(0, 3/2)`, on the pairs.

| `j` | `T` | diagram |
|---|---|---|
| 1 | `{0}` | `Z`: spider 6 with a plain edge to the input 0; phase `pi/2` |
| 2 | `{1}` | spider 7, plain edge to the input 1; phase `pi/2` |
| 3 | `{0, 1}` | hub 8, leaf 9 with phase `3 pi/2`; Hadamard edges 8-9, 8-6, 8-7 |
| 4 | `{2}` | spider 10, plain edge to the input 2; phase `pi/2` |
| 5 | `{0, 2}` | hub 11, leaf 12 (`3 pi/2`); edges 11-12, 11-6, 11-10 |
| 6 | `{1, 2}` | hub 13, leaf 14 (`3 pi/2`); edges 13-14, 13-7, 13-10 |
| 7 | `{0, 1, 2}` | hub 15, leaf 16 (`pi/2`); edges 15-16, 15-6, 15-7, 15-10 |
| end | | plain edges 6-3, 7-4, 10-5 |

`W = 6 + 3 * 1 + 3 * 4 + 5 = 26` so far. The phase polynomial is
`pi/2 (s_6 + s_7 + s_10) - pi/2 (the three parities of two) + pi/2 (the
parity of all three)`, which is `2 pi s_6 s_7 s_10`. The derivation:

| step | condition | effect | work |
|---|---|---|---|
| `["unfuse", 6, [], 1]` | 6 is a spider | new vertices 17 (phase 0) and 18 (phase `pi/2`); `phase(6) = 0`; Hadamard edges 6-17, 17-18 | 1 |
| `["unfuse", 7, [], 1]` | | new 19, 20 (`pi/2`); `phase(7) = 0`; edges 7-19, 19-20 | 1 |
| `["unfuse", 10, [], 1]` | | new 21, 22 (`pi/2`); `phase(10) = 0`; edges 10-21, 21-22 | 1 |
| `["pp", [[9,0,0], [12,0,0], [14,0,0], [16,0,0], [18,0,0], [20,0,0], [22,0,0]]]` | below | all seven leaves get the phase 0 | 38 |
| `["copy", 9]`, `["copy", 12]`, `["copy", 14]` | a leaf of phase 0; its hub is interior | the leaf and its hub are removed; nothing is added | `1 + 3` each |
| `["copy", 16]` | | 16 and 15 removed | `1 + 4` |
| `["copy", 18]`, `["copy", 20]`, `["copy", 22]` | | the leaf and its hub (17, 19, 21) removed | `1 + 2` each |
| `["id", 6]`, `["id", 7]`, `["id", 10]` | phase 0, two plain boundary edges | plain edges 0-3, 1-4, 2-5 | 1 each |

The `pp` step. (A): the leaves 9, 12, 14, 16, 18, 20, 22 have the hubs 8,
11, 13, 15, 17, 19, 21, which have phase 0, only spiders as neighbours, are
all different, and no two of them are joined. The sets and differences:

| entry | hub, `deg` | `P` | `d` | `d'` | `delta` | `e` | sets formed | terms |
|---|---|---|---|---|---|---|---|---|
| `[9, 0, 0]` | 8, 3 | `{6, 7}` | 3/2 | 0 | 3/2 | 1 | `{6}`, `{7}`, `{6,7}` | 3 |
| `[12, 0, 0]` | 11, 3 | `{6, 10}` | 3/2 | 0 | 3/2 | 1 | `{6}`, `{10}`, `{6,10}` | 3 |
| `[14, 0, 0]` | 13, 3 | `{7, 10}` | 3/2 | 0 | 3/2 | 1 | `{7}`, `{10}`, `{7,10}` | 3 |
| `[16, 0, 0]` | 15, 4 | `{6, 7, 10}` | 1/2 | 0 | 1/2 | 1 | the three of one spider, the three pairs; not `{6,7,10}` (`3 > e + 1`) | 6 |
| `[18, 0, 0]` | 17, 2 | `{6}` | 1/2 | 0 | 1/2 | 1 | `{6}` | 1 |
| `[20, 0, 0]` | 19, 2 | `{7}` | 1/2 | 0 | 1/2 | 1 | `{7}` | 1 |
| `[22, 0, 0]` | 21, 2 | `{10}` | 1/2 | 0 | 1/2 | 1 | `{10}` | 1 |

`T = 18`, and the work is `1 + (3 + 3 + 3 + 4 + 2 + 2 + 2) + 18 = 38`. (B):

    c_{6}    = 3/2 + 3/2 + 1/2 + 1/2 = 4          (entries 9, 12, 16, 18)
    c_{7}    = 3/2 + 3/2 + 1/2 + 1/2 = 4          (entries 9, 14, 16, 20)
    c_{10}   = 3/2 + 3/2 + 1/2 + 1/2 = 4          (entries 12, 14, 16, 22)
    c_{6,7}  = (-2) * 3/2 + (-2) * 1/2 = -4       (entries 9, 16)
    c_{6,10} = -4,   c_{7,10} = -4                (entries 12, 16; 14, 16)

All are even integers. (The set `{6, 7, 10}` is not formed: its only term
would be `4 * 1/2 = 2`, which is even whatever the rest.) `W = 26 + 3 + 38 +
3 * 4 + 5 + 3 * 3 + 3 = 96`, and the final diagram is the identity diagram.

This claim has a derivation in 1.2 as well (the phases are multiples of
`pi/2`, and `lc` removes them); it is here because it fits on a page. With
`[18, 1, 1]` in place of `[18, 0, 0]` the step would leave the phase `pi/2`
on leaf 18: then `delta = 0` for that entry, `c_{6} = 7/2`, and the step is
`invalid` (`rewrite_step`); that is `invalid/pp-not-constant.json`.

**The emitted examples** ([`emitted/`](examples/v1.3/emitted/), from the
OpenQASM files in `emitted/sources/`, each with its program text). None of
them has a derivation with the seven rules of 1.2:

| file | what it shows |
|---|---|
| `c3x-c3x-equiv-pass.json` | `c3x` (an `x` with three controls) against itself: the smallest spider nest, 15 terms with the phases `+-pi/4` on the four wires. The 11 pairs of gadgets are fused (`gf`), the phases of the four wire spiders are unfused, and one `pp` step sets all 15 to 0 (`T = 64`; 35 steps, `W = 427`) |
| `c3z-other-target-equiv-pass.json` | a `z` with three controls written as `h c3x h` with the target on qubit 3, against the same with the target on qubit 0 (35 steps, `W = 431`) |
| `grover5-diffusion-equiv-pass.json` | the diffusion step of Grover's search on 5 qubits with its `c4x` on one target, against the same with another target and the `x` and `h` gates in another order: a nest on five wires, 31 terms with the phases `+-pi/8` (`T = 210`; 78 steps, `W = 1349`) |

**Files that must be rejected**, each with its reason at the end of
`context.description`:

| file | what is wrong | result |
|---|---|---|
| `invalid/pp-not-constant.json` | the hand-written example with the new phase `pi/2` for leaf 18: `c_{6} = 7/2` | `invalid` (`rewrite_step`) |
| `invalid/pp-cz-vs-identity.json` | a `p(pi)` under one control (a `cz`) against the empty circuit, which differ: both wire phases (`pi/2`) and the leaf of the gadget (`3 pi/2`) are set to 0. `c_{4} = c_{5} = 2`, but `c_{4,5} = -3` | `invalid` (`rewrite_step`) |
| `invalid/pp-t-vs-identity.json` | `t` against the empty circuit, which differ: the phase `pi/4` of the wire's spider is unfused to a gadget on that spider and set to 0. `c_{2} = 1/4` | `invalid` (`rewrite_step`) |
| `invalid/pp-not-a-leaf.json` | an entry names the wire spider 6 of the hand-written example, which has degree 5 | `invalid` (`rewrite_step`) |
| `invalid/pp-two-hubs-joined.json` | two spiders that are each other's leaf and hub, both named: with the new phases `pi/2` and `3 pi/2` the pair would be the number 0 (40.5). It is the counterexample of 40.2 for the clause on joined hubs: (B) asks nothing of this step | `invalid` (`rewrite_step`) |
| `invalid/pp-unsorted.json` | the entries are not in ascending order of the leaf | `invalid` (`malformed`) |
| `invalid/pp-not-lowest-terms.json` | an entry `[9, 2, 1]` | `invalid` (`malformed`) |
| `invalid/pp-phase-out-of-range.json` | an entry `[9, 2, 0]` (`2 pi`) | `invalid` (`malformed`) |
| `invalid/pp-missing-feature.json` | a `pp` step and `requires` without `zx-pp` | `invalid` (`malformed`) |
| `invalid/pp-feature-without-step.json` | `zx-pp` in `requires` and no `pp` step | `invalid` (`malformed`) |
| `invalid/number-and-unknown-rule.json` | the hand-written example with the vertex number `9007199254740992` (`2^53`) in its last entry *and* a step of a rule `supp` that 1.3 does not have: the number is not a JSON number of section 2, and that is decided when the file is read (16.1, 46) | `invalid` (`malformed`), not `unsupported` (`rewrite_rule`) |
| `unsupported/pp-in-version-1.2.json` | the hand-written example as a 1.2 file, `requires` without `zx-pp` | `unsupported` (`rewrite_rule`) |
| `unsupported/pp-feature-in-version-1.2.json` | the hand-written example with `"qucert_version": "1.2"` and nothing else changed | `unsupported` (`feature`) |
| `unsupported/unknown-rule.json` | a step `["supp", 2, 3]` in a 1.3 file | `unsupported` (`rewrite_rule`) |

A 1.2 checker returns `unsupported` for every file of this directory but
one, and neither `valid` nor `invalid` for any of those: `unsupported`
(`feature`, for `zx-pp`) for every file that lists `zx-pp`, and
`unsupported` (`rewrite_rule`) for the three that do not
(`invalid/pp-missing-feature.json`, `unsupported/pp-in-version-1.2.json`
and `unsupported/unknown-rule.json`). A 1.1 checker returns `unsupported`
(`feature`) for all of them, a 1.0 checker `unsupported`
(`unknown_member`). The one is `invalid/number-and-unknown-rule.json`, which
a checker of every version answers with `invalid` (`malformed`): it does not
pass the reading of the file, which no version changes (16.1).

## 45. Rationale (1.3)

**Why a rule and not a better search.** Section 37 shows that no derivation
with the seven rules exists for a spider nest: a rule of section 32 adds two
phases that are not multiples of `pi/2` only when they are on the same set.
The missing statements are true, exact, and cheap to check; what was missing
was a rule that states them.

**Why re-phasing and not removal.** The first form one thinks of is "remove
a set of gadgets whose phase polynomial is 0". Re-phasing is that rule and
more for the same test: the checker computes the same `c_M`, from the
differences instead of from the phases. Removal is the case of new phases 0
followed by `copy`. What re-phasing adds is every case where the gadgets are
not the identity but are more than they need to be: a nest that leaves a
`cz` behind (new phases `pi/2`, which `lc` then turns into the edge), or
gadgets that a pivot has carried onto sums of spiders, where a controlled
`s` on `u + v`, one on `v` and a controlled `z` on both are together a
controlled `s` on `u` alone. That last case is what a controlled `iswap`
against itself needs. A rule that only removes would also have a factor that
depends on the instance (`2^((1 - |P_i|)/2)` per gadget) and would have to
say which hubs go; this one removes nothing, makes nothing, and has the
factor 1.

**Why the new phases are in the step.** The checker could not derive them:
there are many re-phasings with the same polynomial, and choosing one is the
search. With the new phases given, the test is a sum per set.

**Why only the part in `pi` changes.** A phase is `r + pi d` (30.2), and
`r` and `pi d` cannot cancel each other (pi is irrational). A re-phasing
that changed radian parts would need its own condition (the sums of the
`r_i` per *set*, since parities of different sets are linearly independent
functions), and `gf` already does what that condition allows: add the
phases of gadgets on the same set.

**Why hubs of phase 0, interior, not joined.** These are the conditions
under which a gadget is a function of the bits of `P` and the gadgets of a
step are independent factors (40.5). A hub with phase `pi` is a gadget with
the opposite phase and a factor, which `neg` states; a hub with a boundary
neighbour is not a function of spider bits; two joined hubs are not two
factors. Allowing them would add cases to the rule without adding
derivations.

**Why not the phases of wire spiders directly.** A spider `v` with phase
`alpha` is the factor `e^(i alpha s_v)`, a term of the polynomial on the set
`{v}`, and the rule could have had entries for spiders as well as for
leaves. `unfuse` and `id` already turn one into the other (40.3) at a cost
of two steps, and an entry then has one meaning: the vertex is a leaf.

**Why the test of 21.3 and not evaluation.** Evaluating `F(s)` for all `s`
is `2^v` evaluations for `v` spiders. The coefficients are one sum per set
of at most `e + 1` spiders: polynomial in `v` for bounded denominators,
`v^3` for phases that are multiples of `pi/4`. It is the test a checker of
part II already has, on masks instead of sets of vertices.

**Why not supplementarity or a list of identities.** The complete
axiomatisations of the Clifford+T fragment of the ZX calculus add rules of
fixed shape (supplementarity is the smallest: two leaves with the phases
`alpha` and `alpha + pi` on one hub). Each is an instance of a trivial or
shorter phase polynomial, a derivation that used them would need many steps
per nest and a search over which instance to use where, and the nests on
five and six wires that the gate set reaches (phases `pi/8`, `pi/16`) are
outside the Clifford+T fragment altogether. One rule with an exact
criterion covers all of them and costs a checker about forty lines.

**Why a minor version and a feature.** A new rule changes no file that
exists, so it is a minor version (12). The feature makes an older checker
stop at `requires` with a reason that says what it lacks (39.1).

**Why this is still not complete.** `pp` closes the family of section 37 and
every identity between gadgets on the same spiders. It does not make the
calculus complete: a re-phasing is over the bits of the spiders as
independent variables, and identities that hold only through the Hadamard
edges between spiders with phases that are not multiples of `pi/2` have no
derivation that the search of section 43 finds, and possibly none at all.
The remark of section 37 stands: more rules can be added by a minor version.

## 46. Clarifications within 1.3

The points below were found after part IV was written, by a review of the
rule and its proof and by comparing the independent checker (qucert) with
qassert's reference checker on generated, mutated and hostile certificates
of versions 1.2 and 1.3. Each is settled in the section named. No flaw of
soundness was found: neither implementation accepted a certificate it
should not have, and the rule accepts no step that changes the map of a
diagram. The version stays 1.3, and no certificate that a conformant
generator issued under the earlier text changes its status; the examples of
section 44 are unchanged, and one file that must be rejected was added.

| point | settled as | section |
|---|---|---|
| a JSON number that breaks the rule of section 2 (`2^53` or more in magnitude, or a fraction or an exponent, `1.0`) in a file that also has another major version, an unknown member, an unknown feature or an unknown rule | `invalid` (`malformed`), decided when the file is read, before step 1 of 16.1: the order of 16.1 and 29.1 is an order of checks on a JSON value that was read, and the general rules of section 2 (no key twice, ASCII keys, numbers) belong to the reading, with the parse of section 10. A MUST, for every version of the file | 16.1, 29.1, 41 |
| what is reported for such a file | no work and no step: the check did not reach the evidence. (`work` is reported, as 0 or more, from the point where the claim and the evidence are looked at, 29.1 (h)) | 33, 41 |
| the clause "no edge between two hubs" of (A) | necessary; (B) does not imply it. The counterexample is two spiders that are each other's hub: re-phased from 0 and 0 to `pi/4` and `pi/4` the pair changes from `sqrt(2)` to `1.707... + 0.292... i`, and (B) asks nothing | 40.2 |
| the clause `h_i != h_i'` of (A) | implied by (B) for every step that changes a phase; kept, so that the `2j` vertices of a step are different and such a step is refused in (A) | 40.2 |
| what "a step" is, for `requires` and for the replay | the same thing: a JSON array. An implementation that works on a value in memory must not take as a step, in point 2 and in the replay, something that it did not take as a step when it decided the feature `zx-pp` | 39.1, 41 |
| the number of entries of a step that passes (A) | at most half the number of spiders, `2^21` | 42 |
| the memory of (B) | bounded by `T <= 2^22`, and at that limit a transient of 0.25 to 0.45 GB in the implementations that exist; not "of the order of the diagram" | 42 |

Why the number rule is read this way and not the other (the version and the
unknown names first, the numbers where they are met). Part I has the rule
on numbers as a rule for the whole file, `context` included, where no
member-by-member validation ever looks; it recommends "parse" as the first
step and allows either status for a file that is both malformed and beyond
the checker (10); and its only statement on versions is that another major
version is `unsupported` (12), without an order. So neither reading
contradicts part I, and 16.1, which made the order a MUST, did not say on
which side of it the reading of the file is. The independent checker has
decided it with the parse since its first release, for files of versions
1.0, 1.1 and 1.2; qassert's reference checker met such a number later, in
point 2 of section 33, and only for evidence `zx-rewrite`. Settling it as
reading changes no released behaviour of the independent checker, and of
the reference checker only the answer to files that no generator writes.
The price is stated in 16.1: the form of a number is the same in every
version, and a file that a later *major* version might write with other
numbers would be `malformed`, not `unsupported` (`version`), to a checker
of this one. A later major version that wants to be recognised keeps the
reading.

One reading that conformant checkers share is recorded here as well: a
checker that is given a value in memory instead of the bytes of a file
applies the same reading to it (a float, an integer of `2^53` or more, a
key that is not ASCII are `malformed` before the version is looked at), so
that it answers for the value what it would answer for the file.

Three changes on the generator's side accompany these (section 43):
qassert's reference checker reads the numbers and the keys of the whole
value before the version, and reports no work for a file it refuses there;
it has one predicate for a step (a list) in the feature test, in the form
of the derivation and in the replay, where before a step given as a tuple
in memory was replayed without being counted for `zx-pp`; and
`docs/examples/v1.3/invalid/number-and-unknown-rule.json` was added.
