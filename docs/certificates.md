# Proof certificates (`qucert` format, version 1.0)

A *certificate* is a JSON file that lets a small program re-verify a verdict
that qassert reported with confidence `proven`, without running or trusting
qassert, Qiskit or numpy. This document is the format and the verification
procedure. It is meant to be precise enough to write a checker from, and
independent checkers written from it must accept exactly the same
certificates.

- qassert writes certificates (`--certificate PATH`, `certificate=`; section
  13 says what it emits).
- `qucert`, a separate package, checks them: pure Python, standard library
  only. Everything it needs is integer arithmetic, JSON and SHA-256.
- Small hand-checked examples are in [`docs/examples/`](examples/), a JSON
  Schema for the structure in
  [`schemas/qucert-v1.schema.json`](../schemas/qucert-v1.schema.json). Where the
  schema and this text differ, this text is right.

The words MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119.

Contents: 1 what is certified · 2 file format · 3 numbers · 4 circuits ·
5 angles read from floats · 6 the ring · 7 exact inequalities · 8 claims and
their verification · 9 the float circuit · 10 checker results · 11 limits and
hostile input · 12 versions and extensions · 13 emitting from qassert ·
14 examples · 15 rationale.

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
| S3 | `F` is the user's circuit: gate definitions expanded, final measurements stripped, transpiler layout undone, idle qubits dropped as qassert describes. | **Not checked by a v1 checker.** The certificate binds itself to the source by SHA-256 (`source`), so the lowering can be audited or redone independently, but `valid` says nothing about it. |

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
  "generator": {"name": "qassert", "version": "0.2.0"},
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
methods in without touching v1. Reserved for later minor versions:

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

- **When.** Only when the final result has confidence `proven` and
  `details.exact.decision == "exact_arithmetic"`. The result then has
  `result.certificate` (the JSON value), `details.certificate = {"emitted":
  true, "sha256", "scope"}` and `details.exact.certificate = {"sha256",
  "scope"}`, each with `"path"` when the certificate was also written to a
  file. Any other result has no certificate and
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
  "0000000000000000"]`; its shift is 0). A *global phase* (of the circuit, of a
  definition, the `gamma` of a `CUGate`) whose float is exactly zero is not
  written at all. One whose float is not zero but was read as 0 is written as
  `gphase [0, 0, f]`: no matrix is applied for it, but `delta` has to count it.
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
