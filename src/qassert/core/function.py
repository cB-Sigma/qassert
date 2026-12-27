"""assert_function(): does a circuit implement a classical function (an oracle)?

The claim
---------
Qubits have roles: *input* registers hold ``x``, *output* registers receive
the value, *ancillas* start in |0> and must end in |0>, *borrowed* qubits may
start in any state and must be returned unchanged, *garbage* qubits start in
|0> and may end in anything. Every qubit without a role is an ancilla. With
``b`` the value of the borrowed qubits, the four kinds of oracle are::

    xor          |x>|y>|0>|b>  ->  |x>|y XOR f(x)>|0>|b>      for every x, y, b
    compute      |x>|0>|0>|b>  ->  |x>|f(x)>|0>|b>            for every x, b
    permutation  |x>|0>|b>     ->  |f(x)>|0>|b>               for every x, b (f injective)
    phase        |x>|0>|b>     ->  (-1)^f(x) |x>|0>|b>        for every x, b

Let ``S`` be the span of the listed inputs, ``W`` the circuit restricted to
``S`` and ``V`` the map on the right. The circuit implements the oracle iff ::

    d = min_theta || W - e^{i theta} V ||_op  <=  atol

(``up_to_global_phase=False``: ``theta = 0``). The operator norm is the largest
error over every *superposition* of inputs, so this is exactly "the circuit can
replace the oracle inside any algorithm". In particular a circuit that maps
every basis state correctly but with phases that depend on ``x`` is not a
correct oracle (QA504): ``d = 2 sin(arc/4)`` for phases spread over ``arc``.
For ``phase``, a global phase of -1 is the oracle of ``1 - f``; it passes by
default and is reported (QA508).

With garbage qubits the output is entangled with them, so no phase relation
between inputs is observable: the claim is then that for every basis input the
state of all other qubits is the expected basis state (weight outside it
``<= atol**2`` in total), and phases are not compared.

``f(x) = None`` marks ``x`` as a don't-care input: it is left out of ``S``.

How it is decided
-----------------
For every basis input ``s`` of ``S`` the circuit's output is summarised by the
most probable basis state ``j`` (of the qubits that are not garbage), its
amplitude ``z`` and the squared norm ``r`` of everything else. With ``t`` the
expected basis state, input ``s`` is *wrong* when ``j != t``; then at most half
of the weight is on ``t`` and the column error is at least ``sqrt(1/2)``.
Otherwise the column error for phase ``c`` is ``sqrt(r + |z - c|**2)``, and ::

    lower = max( sqrt(1/2) if an input is wrong,  max_s sqrt(r_s + (1 - |z_s|)**2),  |z_s - z_t| / 2 )
    upper = sqrt( sum_s  r_s + |z_s - c|**2 )      (a wrong input counts 4; c = phase of sum z)

bracket ``d`` (largest column from below, Frobenius norm from above). Verdict:
``upper <= atol`` pass, ``lower > atol`` fail, otherwise inconclusive (QA903:
the error is comparable to ``atol``; for an exactly correct circuit ``upper`` is
rounding noise, about ``1e-15 sqrt(inputs)``). ``atol`` must be at most 0.5.

Methods
-------
*bitstring*: a circuit of classical reversible gates (X, CX, CCX, MCX, SWAP,
CSWAP, any gate whose matrix is a permutation) and diagonal / phase gates is
simulated on bitstrings, all inputs at once (:mod:`qassert.core._bitsim`).
Width does not matter; the cost is linear in the number of inputs. Bits are
exact; phases, if any, are float sums. No engine is involved.

*engine*: any other circuit is simulated from every basis input by an engine
(``statevector``, ``exact``, ...). With the ``exact`` engine the decision is
repeated in exact arithmetic and the result is ``proven``.

Above ``max_basis_states`` inputs (or the work budget of the engine path) a
fixed, seeded sample of inputs is simulated instead. A wrong input found that
way is a definite fail; finding none decides nothing: verdict "inconclusive",
confidence "heuristic" (QA509). A sample never passes.
"""

from __future__ import annotations

import math
import numbers
import random
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Sequence

import numpy as np
from qiskit import QuantumCircuit

from qassert.core import _bitsim, _sim
from qassert.core._funcspec import Register, Roles, Spec, SpecError, resolve_roles, unpack
from qassert.core._sim import BIT_ORDER_NOTE, CircuitInputError, Op, Prepared
from qassert.engines import base as _engines
from qassert.engines import session as _session
from qassert.engines.select import Strategy
from qassert.result import CheckResult, Finding, input_error

TOOL = "assert_function"

#: Default number of basis inputs up to which every input is checked.
MAX_BASIS_STATES = 2**24
#: The same for circuits with phase gates on the bitstring path (one float per input).
MAX_BASIS_STATES_PHASES = 2**22
#: Largest number of evaluations of the function when every input is checked.
MAX_EVALUATIONS = 2**24
#: Work budget of the engine path, in amplitude updates (inputs x gates x 2**qubits).
DENSE_WORK_BUDGET = 2**32
#: Work budget of an exact-arithmetic engine, in its own cost units (``Engine.estimate``).
EXACT_WORK_BUDGET = 2**35
#: Inputs simulated when not every input can be checked.
SAMPLES_BITSTRING = 4096
SAMPLES_ENGINE = 256
#: `auto` considers an exact-arithmetic engine up to this width (only for engines that opt in).
AUTO_EXACT_QUBITS = 12
#: Counterexamples listed per finding.
MAX_EXAMPLES = 4
#: Diagnoses (bit order, constant offsets) are tried up to these sizes.
DIAGNOSIS_MAX_INPUTS = 2**16
DIAGNOSIS_MAX_SAMPLES = 2**20
#: A wrong input has at most half of its weight on the expected state: column error >= sqrt(1/2).
WRONG_LOWER = math.sqrt(0.5)
MAX_ATOL = 0.5

SEMANTICS = {
    "xor": "|x>|y> -> |x>|y XOR f(x)> for every x and every y",
    "compute": "|x>|0> -> |x>|f(x)> for every x (the output register starts in |0>)",
    "permutation": "|x> -> |f(x)> for every x (in place; f must be injective)",
    "phase": "|x> -> (-1)^f(x) |x> for every x",
}


# --------------------------------------------------------------------------- inputs to simulate


class _Samples:
    """The basis inputs that are simulated, as bit-vectors.

    Free bit ``i`` of an input is the value of qubit ``free[i]``; the first
    ``n_in`` free bits are ``x``. Either every one of the ``2**len(free)``
    inputs in order (``states is None``; needs at least 3 free bits so that
    vectors are whole bytes), or an explicit list.
    """

    def __init__(self, free: Sequence[int], n_in: int, states: Sequence[int] | None) -> None:
        self.free = list(free)
        self.n_in = n_in
        self.tile = states is None
        self.states = None if states is None else list(states)
        self.count = 2 ** len(self.free) if states is None else len(self.states)  # type: ignore[arg-type]
        self.nbytes = (self.count + 7) // 8
        self._xmask = 2**n_in - 1

    def state(self, position: int) -> int:
        return position if self.states is None else self.states[position]

    def full(self, position: int) -> int:
        """The input as a basis state of the whole circuit."""
        s = self.state(position)
        out = 0
        for i, q in enumerate(self.free):
            if (s >> i) & 1:
                out |= 1 << q
        return out

    def entry(self, position: int) -> int:
        """Index into a function table (aligned to :meth:`domain`) of the sample at ``position``."""
        return position & self._xmask if self.states is None else position

    def domain(self) -> Any:
        """The ``x`` every entry of a function table refers to (all of them in order, or one per sample)."""
        if self.states is None:
            return range(2**self.n_in)
        return [s & self._xmask for s in self.states]

    def pack(self, bits: Any) -> np.ndarray:
        """A bit-vector from one bit per sample."""
        out = np.packbits(np.asarray(bits, dtype=bool), bitorder="little")
        assert out.shape[0] == self.nbytes
        return out

    def init_wire(self, i: int) -> np.ndarray:
        """Bit-vector of free bit ``i`` over the samples."""
        if self.states is not None:
            return self.pack([(s >> i) & 1 for s in self.states])
        if i < 3:
            return np.full(self.nbytes, (0xAA, 0xCC, 0xF0)[i], dtype=np.uint8)
        half = 1 << (i - 3)
        block = np.concatenate([np.zeros(half, dtype=np.uint8), np.full(half, 0xFF, dtype=np.uint8)])
        return np.tile(block, self.nbytes // (2 * half))

    def spread(self, bits: np.ndarray) -> np.ndarray:
        """Bit-vector over the samples from one bit per entry of :meth:`domain`."""
        bits = np.asarray(bits, dtype=bool)
        if self.states is not None:
            return self.pack(bits)
        if self.n_in >= 3:
            return np.tile(np.packbits(bits, bitorder="little"), self.count >> self.n_in)
        byte = np.packbits(np.tile(bits, 8 >> self.n_in), bitorder="little")
        return np.tile(byte, self.nbytes)

    def zeros(self) -> np.ndarray:
        return np.zeros(self.nbytes, dtype=np.uint8)

    def unpack(self, vector: np.ndarray) -> np.ndarray:
        return np.unpackbits(vector, count=self.count, bitorder="little").view(bool)

    def slice_positions(self) -> tuple[np.ndarray, np.ndarray] | None:
        """``(positions, x)`` of the samples whose free bits other than ``x`` are all zero."""
        if self.states is None:
            xs = np.arange(2**self.n_in, dtype=np.int64)
            return xs, xs
        pos = [p for p, s in enumerate(self.states) if s >> self.n_in == 0]
        return np.array(pos, dtype=np.int64), np.array([self.states[p] for p in pos], dtype=object)


@dataclass
class _Table:
    """Function values aligned to ``_Samples.domain()``; ``care`` False marks don't-care inputs."""

    values: np.ndarray
    care: np.ndarray
    width: int


def _tabulate(fn: Callable[[int], int | None], domain: Any, width: int) -> _Table:
    size = len(domain)
    care = np.ones(size, dtype=bool)
    values: np.ndarray = np.zeros(size, dtype=np.uint64 if width <= 63 else object)
    for i, x in enumerate(domain):
        v = fn(int(x))
        if v is None:
            care[i] = False
        else:
            values[i] = v
    return _Table(values, care, width)


def _bit(values: np.ndarray, j: int) -> np.ndarray:
    if values.dtype == object:
        return np.array([(int(v) >> j) & 1 for v in values], dtype=bool)
    return ((values >> np.uint64(j)) & np.uint64(1)).astype(bool)


def _sample_states(roles: Roles, widths_free: Sequence[int], count: int) -> list[int]:
    """A fixed list of free-bit states: corners and boundaries of every register first, then seeded random ones."""
    kf = sum(widths_free)
    full = 2**kf - 1
    out: list[int] = []
    seen: set[int] = set()

    def add(s: int) -> None:
        if s not in seen and len(out) < count:
            seen.add(s)
            out.append(s)

    add(0)
    add(full)
    offsets, shift = [], 0
    for w in widths_free:
        offsets.append(shift)
        shift += w
    corners = []
    for w in widths_free:
        top = 2**w - 1
        corners.append(sorted({0, 1 % (top + 1), top, max(top - 1, 0), top >> 1, (top >> 1) + 1 & top}))
    # one register at a boundary, the others at 0 or all ones
    for i, values in enumerate(corners):
        for v in values:
            add(v << offsets[i])
            add((full & ~((2 ** widths_free[i] - 1) << offsets[i])) | (v << offsets[i]))
    # pairs of registers at boundaries
    for i in range(len(corners)):
        for j in range(i + 1, len(corners)):
            for a in corners[i]:
                for b in corners[j]:
                    add((a << offsets[i]) | (b << offsets[j]))
    for i in range(kf):
        add(1 << i)
        add(full ^ (1 << i))
    rng = random.Random(0x5EED)
    attempts = 0
    while len(out) < count and attempts < 8 * count and len(seen) <= full:
        add(rng.getrandbits(kf) if kf else 0)
        attempts += 1
    return out


# --------------------------------------------------------------------------- what was observed


@dataclass
class _Obs:
    """Per sample: the most probable basis state of the checked qubits (as wires), its amplitude and the rest."""

    init: dict[int, np.ndarray]
    wires: dict[int, np.ndarray]
    angles: np.ndarray | None  # phase angle of the amplitude (None: 0 for every sample)
    mod: np.ndarray | None  # modulus of the amplitude (None: 1)
    rsq: np.ndarray | None  # squared norm outside the observed basis state (None: 0)
    weight: np.ndarray | None = None  # squared norm of the whole simulated state (None: 1)
    gamma: float = 0.0  # constant phase angle not included in ``angles``
    error_bound: float | None = 0.0  # 2-norm bound over all samples from a bounded engine (None: unknown)
    exact: list[Any] | None = None  # the exact states, engine order = sample order
    sim_index: Callable[[int], int] | None = None  # full basis state -> index in the simulated qubits


@dataclass
class _Context:
    roles: Roles
    samples: _Samples
    obs: _Obs
    atol: float
    strict: bool
    exhaustive: bool
    checked: list[int]  # ancilla-like qubits whose wires must be zero
    phases_ignored: bool  # garbage qubits: no phase is compared


@dataclass
class _Judgement:
    verdict: str
    lower: float
    upper: float
    num_checked: int
    num_wrong: int
    wrong: np.ndarray  # bool per sample
    categories: dict[str, np.ndarray]  # packed bit-vectors: "inputs", "outputs", "ancillas", "borrowed"
    care: np.ndarray  # bool per sample
    phase: complex  # the common phase c the upper bound was computed for (times e^{i gamma})
    z: np.ndarray | None  # amplitude relative to the expected one, per sample (None: 1 everywhere)
    rsq: np.ndarray | None
    leak: float = 0.0  # largest sqrt(r + (1 - |z|)**2) among inputs that are not wrong
    spread: float = 0.0  # half the largest distance found between two relative amplitudes
    strict: float = 0.0  # largest sqrt(r + |z - 1|**2) (only with the global phase)
    worst_leak: tuple[int, ...] = ()  # sample positions behind the three numbers
    worst_pair: tuple[int, ...] = ()
    worst_strict: tuple[int, ...] = ()


def _judge(ctx: _Context, table: _Table) -> _Judgement:
    """Compare the observation with the function values ``table`` (aligned to the samples' domain)."""
    roles, samples, obs = ctx.roles, ctx.samples, ctx.obs
    zero = samples.zeros()
    cats = {"inputs": zero.copy(), "outputs": zero.copy(), "ancillas": zero.copy(), "borrowed": zero.copy()}
    for i, q in enumerate(roles.in_bits):
        if roles.kind == "permutation":
            cats["outputs"] |= obs.wires[q] ^ samples.spread(_bit(table.values, i))
        else:
            cats["inputs"] |= obs.wires[q] ^ obs.init[q]
    for j, q in enumerate(roles.out_bits):
        cats["outputs"] |= obs.wires[q] ^ obs.init[q] ^ samples.spread(_bit(table.values, j))
    for q in ctx.checked:
        cats["ancillas"] |= obs.wires[q]
    for q in roles.borrowed:
        cats["borrowed"] |= obs.wires[q] ^ obs.init[q]
    care = samples.unpack(samples.spread(table.care))
    wrong = samples.unpack(cats["inputs"] | cats["outputs"] | cats["ancillas"] | cats["borrowed"]) & care
    good = care & ~wrong
    n_good = int(np.count_nonzero(good))
    n_wrong = int(np.count_nonzero(wrong))

    # amplitudes relative to the expected ones
    angles = None if ctx.phases_ignored else obs.angles
    if roles.kind == "phase" and not ctx.phases_ignored:
        marked = samples.unpack(samples.spread(_bit(table.values, 0)))
        angles = (np.zeros(samples.count) if angles is None else angles.copy())
        angles[marked] -= math.pi
    mod = None if ctx.phases_ignored else obs.mod
    z: np.ndarray | None = None
    if angles is not None or mod is not None:
        z = np.exp(1j * (angles if angles is not None else 0.0)) * (mod if mod is not None else 1.0)
        z = np.asarray(z, dtype=complex)
    rsq = obs.rsq
    gamma = 0.0 if ctx.phases_ignored else obs.gamma
    turn = complex(math.cos(gamma), math.sin(gamma))

    # A wrong input has at most half of its weight on the expected state (see the module docstring).
    lower = 0.0
    if n_wrong:
        lower = WRONG_LOWER if obs.weight is None else math.sqrt(0.5 * max(float(np.max(obs.weight[wrong])), 0.0))
    total = 4.0 * n_wrong
    c0 = 1.0 + 0.0j
    leak_max = spread = strict_max = 0.0
    worst_leak: tuple[int, ...] = ()
    worst_pair: tuple[int, ...] = ()
    worst_strict: tuple[int, ...] = ()
    if n_good:
        positions = np.flatnonzero(good)
        rg = None if rsq is None else rsq[good]
        zg = None if z is None else z[good]
        if rg is not None or zg is not None:
            leak = (rg if rg is not None else 0.0) + ((1.0 - np.abs(zg)) ** 2 if zg is not None else 0.0)
            k = int(np.argmax(leak))
            leak_max = math.sqrt(max(float(leak[k]), 0.0))
            worst_leak = (int(positions[k]),)
        dist = None
        if zg is not None:
            mean = complex(np.sum(zg))
            if abs(mean) > 1e-9 * n_good:
                c0 = mean / abs(mean)
            elif abs(zg[0]) > 0:
                c0 = complex(zg[0] / abs(zg[0]))
            dist = np.abs(zg - c0)
            a = int(np.argmax(dist))
            far = np.abs(zg - zg[a])
            b = int(np.argmax(far))
            spread = float(far[b]) / 2.0
            worst_pair = (int(positions[a]), int(positions[b]))
        if ctx.strict:
            if zg is None:
                phase2 = np.full(n_good, abs(turn - 1.0) ** 2)
            else:
                phase2 = np.abs(zg * turn - 1.0) ** 2
            dev2 = phase2 + (rg if rg is not None else 0.0)
            k = int(np.argmax(dev2))
            strict_max = math.sqrt(float(dev2[k]))
            worst_strict = (int(positions[k]),)
            total += float(np.sum(dev2))
        else:
            if rg is not None:
                total += float(np.sum(rg))
            if dist is not None:
                total += float(np.sum(dist**2))
        lower = max(lower, leak_max, spread, strict_max)
    upper = math.sqrt(total) if ctx.exhaustive else math.inf
    if lower > ctx.atol:
        verdict = "fail"
    elif upper <= ctx.atol:
        verdict = "pass"
    else:
        verdict = "inconclusive"
    return _Judgement(verdict, lower, upper, n_good + n_wrong, n_wrong, wrong, cats, care, c0 * turn, z, rsq,
                      leak=leak_max, spread=spread, strict=strict_max, worst_leak=worst_leak, worst_pair=worst_pair,
                      worst_strict=worst_strict)


# --------------------------------------------------------------------------- observing: bitstrings


def _tracked(roles: Roles, touched: set[int]) -> tuple[list[int], list[int]]:
    """``(wires to keep, ancilla-like qubits that must end in 0)``: untouched ancillas are trivially |0>."""
    checked = [q for q in roles.ancillas + roles.implicit if q in touched]
    role = roles.in_bits + roles.out_bits + roles.borrowed
    garbage = [q for q in roles.garbage if q in touched]
    return sorted(set(role) | set(checked) | set(garbage)), checked


def _initial_wires(samples: _Samples, tracked: Sequence[int]) -> dict[int, np.ndarray]:
    where = {q: i for i, q in enumerate(samples.free)}
    return {q: samples.init_wire(where[q]) if q in where else samples.zeros() for q in tracked}


def _observe_bits(program: _bitsim.Program, samples: _Samples, tracked: Sequence[int]) -> _Obs:
    init = _initial_wires(samples, tracked)
    wires = dict(init)
    angles = _bitsim.run(program, wires, samples.count)
    return _Obs(init, wires, angles, None, None, gamma=program.gamma)


# --------------------------------------------------------------------------- observing: engines


class _NonFinite(Exception):
    """A simulated state has NaN or infinite amplitudes (a NaN gate parameter or global phase)."""


def _is_dense_kernel(choice: Any) -> bool:
    from qassert.engines import registry

    return choice.name == "statevector" and registry.source("statevector") == "builtin"


def _with_input(prepared: Prepared, index: int) -> Prepared:
    """``prepared`` preceded by X gates that turn |0...0> into basis state ``index``."""
    from qiskit.circuit.library import XGate

    flips = [Op(-1, XGate(), (q,)) for q in range(prepared.num_qubits) if (index >> q) & 1]
    return Prepared(num_qubits=prepared.num_qubits, ops=flips + list(prepared.ops), global_phase=prepared.global_phase)


def _columns(choice: Any, prepared: Prepared, indices: Sequence[int], exact: list[Any] | None,
             bounds: list[float | None]) -> np.ndarray:
    """Output states (columns) of ``prepared`` for the basis inputs ``indices``."""
    dim = 2**prepared.num_qubits
    m = len(indices)
    if _is_dense_kernel(choice):
        batch = np.zeros((dim, m), dtype=complex)
        batch[np.asarray(indices, dtype=np.int64), np.arange(m)] = 1.0
        out = _sim.simulate(prepared, batch)
        if isinstance(out, _sim.Unsupported):
            raise _engines.EngineUnsupported(out.reason, out)
        bounds.extend([0.0] * m)
        return out
    out = np.empty((dim, m), dtype=complex)
    for col, index in enumerate(indices):
        shifted = _with_input(prepared, int(index))
        if choice.operation == _engines.EXACT_STATE:
            from qassert.core import _exactcheck

            x = _exactcheck.exact_state(choice, shifted, f"the circuit on basis input {int(index)}")
            assert exact is not None
            exact.append(x)
            out[:, col] = x.to_dense()
            bounds.append(0.0)
        else:
            raw = choice.engine.statevector(shifted)
            state, bound = _engines.unwrap(raw)
            if choice.guarantee == "bounded" and not isinstance(raw, _engines.Bounded):
                bounds.append(None)
            else:
                bounds.append(float(bound))
            out[:, col] = np.asarray(state, dtype=complex).reshape(dim)
    return out


def _observe_engine(choice: Any, prepared: Prepared, keep: Sequence[int], samples: _Samples,
                    tracked: Sequence[int], garbage: Sequence[int]) -> _Obs:
    """Simulate every sample with the engine and summarise each output state."""
    n = prepared.num_qubits
    pos = {q: i for i, q in enumerate(keep)}
    gpos = sorted(pos[q] for q in garbage if q in pos)
    rest = [p for p in range(n) if p not in gpos]  # compact index bit i = simulated qubit rest[i]

    def sim_index(full: int) -> int:
        return sum(1 << i for q, i in pos.items() if (full >> q) & 1)

    count = samples.count
    observed: list[int] = []
    weight = np.ones(count)
    angles = np.zeros(count)
    mod = np.ones(count)
    rsq = np.zeros(count)
    exact: list[Any] | None = [] if choice.operation == _engines.EXACT_STATE else None
    bounds: list[float | None] = []
    chunk = max(1, (2**22) >> n)
    for start in range(0, count, chunk):
        stop = min(count, start + chunk)
        m = stop - start
        cols = _columns(choice, prepared, [sim_index(samples.full(p)) for p in range(start, stop)], exact, bounds)
        if not np.all(np.isfinite(cols)):
            raise _NonFinite()
        ar = np.arange(m)
        prob = cols.real**2 + cols.imag**2
        weight[start:stop] = prob.sum(axis=0)
        if gpos:
            marg = prob.reshape((2,) * n + (m,)).sum(axis=tuple(n - 1 - p for p in gpos)).reshape(-1, m)
            top = np.argmax(marg, axis=0)
            marg[top, ar] = 0.0
            rsq[start:stop] = marg.sum(axis=0)
        else:
            top = np.argmax(prob, axis=0)
            amp = cols[top, ar]
            prob[top, ar] = 0.0
            rsq[start:stop] = prob.sum(axis=0)
            angles[start:stop] = np.angle(amp)
            mod[start:stop] = np.abs(amp)
        for t in top:
            t = int(t)
            observed.append(sum(1 << keep[rest[i]] for i in range(len(rest)) if (t >> i) & 1))
    init = _initial_wires(samples, tracked)
    wires = {q: (samples.pack([(s >> q) & 1 for s in observed]) if q in pos else init[q]) for q in tracked}
    if any(b is None for b in bounds):
        error_bound: float | None = None
    else:
        error_bound = math.sqrt(sum(float(b) ** 2 for b in bounds))  # type: ignore[arg-type]
    # the engine's own state norms only matter when it is approximate: an exact state has weight 1
    approximate = error_bound is None or error_bound > 0
    kept = weight if approximate else None
    if gpos:
        return _Obs(init, wires, None, None, rsq, kept, error_bound=error_bound, exact=exact, sim_index=sim_index)
    return _Obs(init, wires, angles, mod, rsq, kept, error_bound=error_bound, exact=exact, sim_index=sim_index)


# --------------------------------------------------------------------------- the exact decision


def _decide_exact(ctx: _Context, table: _Table, judgement: _Judgement, garbage_offsets: Sequence[int]) -> str:
    """The verdict in exact arithmetic, or ``_exactcheck.Undecided``.

    pass: every exact output state is exactly a multiple ``v`` of its expected basis state, with
    the same ``v`` for every input (``v = 1`` with the global phase); then ``d = 0``.
    fail: one exact number proves ``d > atol``: the weight outside the expected state of one
    input (``1 - w > atol**2``), ``|v_s - v_t|**2 > 4 atol**2`` for two inputs, or
    ``|v_s - 1|**2 > atol**2`` with the global phase. Both are sufficient conditions.
    """
    from qassert.core import _cyclo, _exactcheck
    from qassert.core._cyclo import Scalar

    obs, samples, roles = ctx.obs, ctx.samples, ctx.roles
    assert obs.exact is not None and obs.sim_index is not None
    xs = obs.exact
    order = max(x.order for x in xs)
    tol2 = Fraction(ctx.atol) ** 2
    values = table.values

    def expected_full(position: int) -> int:
        """Expected basis state of the whole circuit (garbage bits 0) for a care sample."""
        full = samples.full(position)
        v = int(values[samples.entry(position)])
        if roles.kind == "permutation":
            for i, q in enumerate(roles.in_bits):
                full = (full & ~(1 << q)) | (((v >> i) & 1) << q)
        elif roles.kind != "phase":
            for j, q in enumerate(roles.out_bits):
                full ^= ((v >> j) & 1) << q
        return full

    def entry(x: Any, index: int) -> Scalar:
        return Scalar(order, _cyclo.lift(_cyclo.to_object(x.coefficients[index]), x.order, order), 2**x.exponent)

    def weight(x: Any, allowed: Sequence[int]) -> Scalar:
        block = _cyclo.to_object(x.coefficients[list(allowed)])
        return Scalar(x.order, _cyclo.abs2(block).sum(axis=0), 4**x.exponent).lifted(order)

    care_positions = [p for p in range(samples.count) if judgement.care[p]]
    allowed_of: dict[int, list[int]] = {}
    sign_of: dict[int, int] = {}
    for p in care_positions:
        t = obs.sim_index(expected_full(p))
        allowed_of[p] = [t + g for g in garbage_offsets] if garbage_offsets else [t]
        sign_of[p] = -1 if roles.kind == "phase" and int(values[samples.entry(p)]) & 1 else 1

    def value(p: int) -> Scalar:
        return entry(xs[p], allowed_of[p][0]) * sign_of[p]

    # ---- pass
    exact_everywhere = True
    for p in care_positions:
        nonzero = np.flatnonzero(np.any(np.asarray(xs[p].coefficients != 0), axis=-1))
        if not set(int(i) for i in nonzero) <= set(allowed_of[p]):
            exact_everywhere = False
            break
    if exact_everywhere:
        if ctx.phases_ignored:
            return "pass"
        reference = Scalar.rational(order, 1) if ctx.strict else value(care_positions[0])
        if all(value(p) == reference for p in care_positions):
            return "pass"
    # ---- fail
    candidates: list[int] = [int(p) for p in np.flatnonzero(judgement.wrong)[:4]]
    candidates += [p for p in judgement.worst_leak if p not in candidates]
    for p in candidates:
        if 1 - weight(xs[p], allowed_of[p]) > tol2:
            return "fail"
    if not ctx.phases_ignored:
        if ctx.strict:
            for p in judgement.worst_strict:
                if (value(p) - 1).abs2() > tol2:
                    return "fail"
        if len(judgement.worst_pair) == 2:
            first, second = judgement.worst_pair
            if (value(first) - value(second)).abs2() > 4 * tol2:
                return "fail"
    raise _exactcheck.Undecided(
        "the outputs are not exactly the expected basis states with one common phase, and no single exact "
        "number proves the distance larger than atol"
    )


# --------------------------------------------------------------------------- describing states


def _bits_text(value: int, width: int) -> str:
    return format(value, f"0{width}b") if width else ""


def _register_values(full: int, registers: Sequence[Register]) -> dict[str, int]:
    return {r.name: sum(((full >> q) & 1) << i for i, q in enumerate(r.bits)) for r in registers}


def _qubit_string(full: int, qubits: Sequence[int]) -> str:
    """Bits of ``qubits`` with the first listed qubit rightmost (Qiskit order)."""
    return "".join(str((full >> q) & 1) for q in reversed(list(qubits)))


def _describe_state(full: int, roles: Roles, checked: Sequence[int]) -> dict[str, Any]:
    out: dict[str, Any] = {"inputs": _register_values(full, roles.inputs)}
    if roles.outputs:
        out["outputs"] = _register_values(full, roles.outputs)
    if checked:
        out["ancillas"] = _qubit_string(full, checked)
        dirty = [q for q in checked if (full >> q) & 1]
        if dirty:
            out["ancilla_qubits_not_zero"] = dirty
    if roles.borrowed:
        out["borrowed"] = _qubit_string(full, roles.borrowed)
    return out


def _fmt_values(values: dict[str, int]) -> str:
    return ", ".join(f"{k}={v}" for k, v in values.items())


# --------------------------------------------------------------------------- entry point


def assert_function(
    circuit: QuantumCircuit,
    function: Any,
    *,
    inputs: Any,
    outputs: Any = None,
    kind: str = "xor",
    ancillas: Any = None,
    borrowed: Any = None,
    garbage: Any = None,
    bit_order: Any = "little",
    atol: float = 1e-8,
    up_to_global_phase: bool = True,
    method: str = "auto",
    max_basis_states: int | None = None,
    apply_layout: bool = True,
    engine: str = "auto",
    certificate: Any = False,
) -> CheckResult:
    """Check that ``circuit`` implements the classical function ``function`` as an oracle.

    ``function``: a callable taking one integer per input register and
    returning an integer (one per output register as a tuple; ``None`` for a
    don't-care input), a truth table (``{x: f(x)}`` or a list with entry ``x``
    = ``f(x)``; text keys and values are binary numerals of the register's
    width or decimal numbers) or an expression string over the register names
    (``"(a + b) % 16"``, ``"x == 5"``; see ``_funcspec.Expression``).

    ``kind``: ``"xor"`` (bit-flip oracle ``|x>|y> -> |x>|y XOR f(x)>``, for
    every ``y``), ``"compute"`` (``|x>|0> -> |x>|f(x)>``), ``"permutation"``
    (in place, ``|x> -> |f(x)>``) or ``"phase"`` (``|x> -> (-1)^f(x)|x>``).

    ``inputs`` / ``outputs``: qubit indices of one register (``[0, 1, 2]``),
    several registers (``[[0, 1], [2, 3]]`` or ``{"a": [0, 1], "b": [2, 3]}``),
    or names of the circuit's quantum registers. ``bit_order``: ``"little"``
    (default: the first listed qubit is the least significant bit, as in
    Qiskit) or ``"big"``, for all registers or per register name.
    ``ancillas`` start in |0> and must end in |0>; ``borrowed`` qubits may hold
    anything and must be returned unchanged; ``garbage`` qubits start in |0>
    and are not checked afterwards (then no phases are compared). Every other
    qubit of the circuit is an ancilla.

    Phases matter: the pass criterion is an operator-norm distance on the
    whole input subspace, so input-dependent phases fail (QA504). One global
    phase is ignored unless ``up_to_global_phase=False``. ``atol`` bounds that
    distance (at most 0.5).

    ``method``: ``"auto"`` simulates circuits of classical reversible and
    diagonal gates on bitstrings (any width) and everything else with an
    engine; ``"bitstring"`` and ``"simulate"`` force one of the two.
    ``max_basis_states`` (default 2**24): above it only a sample of the
    inputs is simulated, which can fail but never pass. ``engine`` and
    ``certificate`` as in ``assert_state``; a certificate exists only for a
    ``proven`` result of kind "xor" or "phase" without ancillas (it certifies
    equivalence to a reference circuit written from the truth table).
    """
    from qassert import certificate as _certificate
    from qassert.convert import convert_args

    (circuit,), rejected = convert_args(TOOL, circuit)  # Cirq / PennyLane inputs
    if rejected is not None:
        return _session.no_engine(rejected, "a Cirq / PennyLane input could not be converted to a Qiskit circuit")
    try:
        request = _certificate.parse_request(certificate)
    except ValueError as exc:
        return _session.no_engine(input_error(TOOL, str(exc)), "the certificate argument was rejected")
    carrier: dict[str, Any] = {}
    result = _session.run(
        TOOL,
        engine,
        lambda session: _check(
            circuit, function, inputs=inputs, outputs=outputs, kind=kind, ancillas=ancillas, borrowed=borrowed,
            garbage=garbage, bit_order=bit_order, atol=atol, up_to_global_phase=up_to_global_phase, method=method,
            max_basis_states=max_basis_states, apply_layout=apply_layout, session=session, carrier=carrier,
        ),
    )
    if request is not None:
        _attach_certificate(result, request, circuit, carrier, atol, up_to_global_phase)
    return result


def _inconclusive(message: str, code: str, hint: str, metrics: dict[str, Any], details: dict[str, Any],
                  info: list[Finding], data: dict[str, Any] | None = None) -> CheckResult:
    return CheckResult(
        TOOL, "inconclusive", message, confidence="none", metrics=metrics,
        findings=[Finding(code, message, severity="warning", hint=hint, data=data)] + info, details=details,
    )


def _check(
    circuit: Any,
    function: Any,
    *,
    inputs: Any,
    outputs: Any,
    kind: Any,
    ancillas: Any,
    borrowed: Any,
    garbage: Any,
    bit_order: Any,
    atol: Any,
    up_to_global_phase: Any,
    method: Any,
    max_basis_states: Any,
    apply_layout: Any,
    session: _session.Session,
    carrier: dict[str, Any],
) -> CheckResult:
    # ---- arguments
    if isinstance(atol, bool) or not isinstance(atol, numbers.Real) or not math.isfinite(atol) or not 0 < atol <= MAX_ATOL:
        return input_error(
            TOOL, f"atol must be a positive number of at most {MAX_ATOL}, got {atol!r}",
            hint="atol bounds the operator-norm distance to the oracle; a wrong output has distance >= 0.707.",
        )
    atol = float(atol)
    if method not in ("auto", "bitstring", "simulate"):
        return input_error(TOOL, f"unknown method {method!r}", hint="Use 'auto', 'bitstring' or 'simulate'.")
    if max_basis_states is None:
        max_basis_states = MAX_BASIS_STATES
    if isinstance(max_basis_states, bool) or not isinstance(max_basis_states, numbers.Integral) or max_basis_states < 1:
        return input_error(TOOL, f"max_basis_states must be a positive integer, got {max_basis_states!r}")
    max_basis_states = int(max_basis_states)
    strict = not bool(up_to_global_phase)
    try:
        prepared = _sim.prepare(circuit, allow_state_prep=False)
    except CircuitInputError as exc:
        return input_error(TOOL, exc.message, exc.hint)
    if prepared.num_qubits == 0:
        return input_error(TOOL, "circuit has no qubits")
    if prepared.unsupported is not None or _sim.hides_nonunitary(prepared):
        reason = prepared.unsupported.reason if prepared.unsupported is not None else (
            "a composite instruction measures, resets or uses classical bits"
        )
        message = f"assert_function needs a unitary circuit: {reason}."
        return CheckResult(
            TOOL, "error", message, confidence="none",
            findings=[Finding(
                "QA901", message,
                hint="Remove mid-circuit measurements, resets and classical control (final measurements are "
                "ignored); an oracle must work on superpositions of its inputs.",
            )],
        )

    # ---- transpiler layout (as assert_state): afterwards qubits 0..n-1 are the original qubits
    physical = prepared.num_qubits
    n = physical
    has_layout = getattr(circuit, "layout", None) is not None
    layout_info: dict[str, Any] | None = None
    if has_layout and apply_layout:
        try:
            prepared = _sim.to_virtual_order(circuit, prepared)
        except CircuitInputError as exc:
            return input_error(TOOL, exc.message, exc.hint)
        n = prepared.logical_qubits if prepared.logical_qubits is not None else physical
        layout_info = {"applied": True, "logical_qubits": n, "physical_qubits": physical}
    elif has_layout:
        layout_info = {"applied": False, "physical_qubits": physical}
    try:
        roles = resolve_roles(circuit, n, kind, inputs, outputs, ancillas, borrowed, garbage, bit_order,
                              names_allowed=not (has_layout and apply_layout))
        spec = Spec(function, roles)
    except SpecError as exc:
        return input_error(TOOL, exc.message, exc.hint)
    roles.implicit += list(range(n, physical))  # transpiler ancillas
    kind = roles.kind
    n_in = len(roles.in_bits)
    result_width = 1 if kind == "phase" else sum(r.width for r in roles.result_registers)

    touched = _sim.touched_qubits(prepared)
    tracked, checked = _tracked(roles, touched)
    garbage_used = [q for q in roles.garbage if q in touched]
    phases_ignored = bool(roles.garbage)
    free = roles.in_bits + (roles.out_bits if kind == "xor" else []) + roles.borrowed
    kf = len(free)

    details: dict[str, Any] = {
        "kind": kind,
        "semantics": SEMANTICS[kind],
        "function": {"form": spec.form, "text": spec.text[:200]},
        "registers": roles.to_dict(),
        "bit_order": BIT_ORDER_NOTE + " A register value has its least significant bit on "
        "`least_significant_qubit` (bit_order 'little': the first listed qubit).",
        "up_to_global_phase": not strict,
        "atol": atol,
        "measurements_stripped": prepared.stripped_measurements,
    }
    if phases_ignored:
        details["phases_compared"] = False
        details["phases_note"] = (
            "garbage qubits are entangled with the input, so no phase between inputs is observable; only the "
            "basis-state outputs were compared"
        )
    if layout_info is not None:
        details["layout"] = layout_info
    metrics: dict[str, Any] = {"num_qubits": n, "num_input_qubits": n_in}
    info: list[Finding] = []
    if prepared.stripped_measurements:
        info.append(Finding(
            "QA103",
            f"{prepared.stripped_measurements} final measurement(s) were removed; the unitary before them was checked.",
            severity="info",
        ))

    # ---- which method
    program: _bitsim.Program | None = None
    why_not: str | None = None
    engines_only = session.forced or session.mode == _session.CROSS_CHECK
    if method == "bitstring" and engines_only:
        return input_error(
            TOOL, f"method='bitstring' uses no engine and cannot be combined with engine={session.requested!r}",
            hint="Drop engine= (or method=).",
        )
    if method == "bitstring" or (method == "auto" and not engines_only):
        try:
            program = _bitsim.compile_circuit(prepared)
        except _bitsim.NotMonomial as exc:
            why_not = exc.reason
            if method == "bitstring":
                return input_error(
                    TOOL, f"method='bitstring' needs a circuit of classical reversible and phase gates: {why_not}",
                    hint="Use method='auto': other circuits are simulated by an engine.",
                )

    # ---- every input, or a sample
    limit = max_basis_states
    if program is not None and program.has_phases and not phases_ignored:
        limit = min(limit, MAX_BASIS_STATES_PHASES)
    exhaustive = 2**kf <= limit and 2**n_in <= MAX_EVALUATIONS
    keep: list[int] = []
    sim: Prepared | None = None
    choice = None
    budget_note: str | None = None
    if program is None:
        keep = sorted(touched | set(roles.in_bits + roles.out_bits + roles.borrowed))
        sim = _sim.restrict_qubits(prepared, keep) if len(keep) < prepared.num_qubits else prepared
        sim = Prepared(num_qubits=sim.num_qubits, ops=sim.ops, global_phase=sim.global_phase)
        choice = session.select([
            Strategy(_engines.EXACT_STATE, (sim,), auto_max_qubits=AUTO_EXACT_QUBITS),
            Strategy(_engines.STATEVECTOR, (sim,)),
        ])
        if choice is None:
            message = (
                f"The circuit is not classical reversible ({why_not or 'engine requested'}) and no engine can "
                f"simulate its {sim.num_qubits} active qubits."
            )
            metrics["num_qubits_simulated"] = sim.num_qubits
            return _inconclusive(
                message, "QA902",
                "Check a smaller instance, or build the oracle from X / CX / CCX / MCX / SWAP and phase gates only "
                "(simulated on bitstrings at any width).",
                metrics, details, info,
            )
        if choice.operation == _engines.EXACT_STATE:
            unit = choice.candidate.cost
            budget = EXACT_WORK_BUDGET
        else:
            unit = float(len(sim.ops) + 1) * 2.0**sim.num_qubits
            budget = DENSE_WORK_BUDGET
        affordable = int(budget // max(unit, 1.0))
        if exhaustive and 2**kf > affordable:
            exhaustive = False
            budget_note = (
                f"simulating all {2**kf} basis inputs on {sim.num_qubits} qubits exceeds the work budget of the "
                f"engine path"
            )
        if not exhaustive and affordable < 1:
            metrics["num_qubits_simulated"] = sim.num_qubits
            return _inconclusive(
                f"Too large: one simulation of the {sim.num_qubits} active qubits exceeds the work budget.", "QA902",
                "Check a smaller instance.", metrics, details, info,
            )
        sample_count = max(1, min(SAMPLES_ENGINE, affordable))
    else:
        sample_count = SAMPLES_BITSTRING

    # ---- the function on every input (exhaustive), or on the sampled ones
    cache: dict[int, int | None] = {}

    def fn(x: int) -> int | None:
        if x not in cache:
            cache[x] = spec.evaluate(x)
        return cache[x]

    try:
        if exhaustive:
            full_table = _tabulate(spec.evaluate, range(2**n_in), result_width)
            if not full_table.care.any():
                return input_error(TOOL, "the function is None (don't care) for every input: nothing to check")
            if kind == "permutation":
                images = full_table.values[full_table.care]
                if len(set(images.tolist())) != len(images):
                    seen: dict[int, int] = {}
                    for x in np.flatnonzero(full_table.care):
                        v = int(full_table.values[x])
                        if v in seen:
                            return input_error(
                                TOOL,
                                f"the function is not injective: f({spec.describe_input(seen[v])}) = "
                                f"f({spec.describe_input(int(x))}), so no unitary maps |x> to |f(x)>",
                                hint="Use kind='xor' or 'compute' with an output register for a function that is "
                                "not a permutation.",
                            )
                        seen[v] = int(x)
            use_tile = program is not None and kf >= 3
            if use_tile:
                samples = _Samples(free, n_in, None)
                table = full_table
            else:
                xmask = 2**n_in - 1
                states = [s for s in range(2**kf) if full_table.care[s & xmask]]
                samples = _Samples(free, n_in, _pad(states))
                table = _Table(full_table.values[[s & xmask for s in samples.states]],  # type: ignore[union-attr]
                               _real(len(states), samples.count), result_width)
            num_inputs = int(np.count_nonzero(full_table.care)) << (kf - n_in)
        else:
            widths = [r.width for r in roles.inputs]
            if kind == "xor":
                widths += [r.width for r in roles.outputs]
            widths += [1] * len(roles.borrowed)
            xmask = 2**n_in - 1
            states = []
            for s in _sample_states(roles, widths, 4 * sample_count):
                if fn(s & xmask) is not None:
                    states.append(s)
                if len(states) >= sample_count:
                    break
            if not states:
                return input_error(TOOL, "the function is None (don't care) for every sampled input")
            if kind == "permutation":
                images: dict[int, int] = {}
                for s in states:
                    v, x = fn(s & xmask), s & xmask
                    assert v is not None
                    if images.setdefault(v, x) != x:
                        return input_error(
                            TOOL,
                            f"the function is not injective: f({spec.describe_input(images[v])}) = "
                            f"f({spec.describe_input(x)})",
                        )
            samples = _Samples(free, n_in, _pad(states))
            table = _tabulate(fn, samples.domain(), result_width)
            table.care = _real(len(states), samples.count)
            full_table = None
            num_inputs = None
    except SpecError as exc:
        return input_error(TOOL, exc.message, exc.hint)

    # ---- observe
    if program is not None:
        obs = _observe_bits(program, samples, tracked)
        session.back("exact", by="bitstring simulation of a classical reversible circuit"
                     + (" with phase gates" if program.has_phases else ""))
        session.reason = (
            "every gate maps basis states to basis states (with phases), so the check simulated the circuit on "
            "bitstrings itself; no engine was run"
        )
        details["method"] = "bitstring"
    else:
        assert sim is not None and choice is not None
        try:
            obs = _observe_engine(choice, sim, keep, samples, tracked, garbage_used)
        except _NonFinite:
            return input_error(
                TOOL, "the circuit's output has NaN or infinite amplitudes",
                hint="A gate parameter or the global phase of the circuit is NaN or infinite.",
            )
        except _engines.EngineUnsupported as exc:
            message = f"Engine '{choice.name}' could not simulate the circuit: {exc}."
            if choice.guarantee == "bounded":
                return _inconclusive(message, "QA902", "Use engine='auto'.", metrics, details, info)
            return CheckResult(TOOL, "error", message, confidence="none",
                               findings=[Finding("QA901", message)] + info, details=details)
        details["method"] = "exact" if choice.operation == _engines.EXACT_STATE else "statevector"
        metrics["num_qubits_simulated"] = sim.num_qubits
        if why_not is not None:
            details["bitstring_not_used"] = why_not
    details["exhaustive"] = exhaustive

    ctx = _Context(roles, samples, obs, atol, strict, exhaustive, checked, phases_ignored)
    judgement = _judge(ctx, table)
    metrics["num_basis_inputs_checked"] = judgement.num_checked
    if num_inputs is not None:
        metrics["num_basis_inputs"] = num_inputs
    else:
        details["num_basis_inputs_log2"] = kf
    metrics["num_failing_inputs"] = judgement.num_wrong
    metrics["operator_distance_lower_bound"] = judgement.lower
    if exhaustive:
        metrics["operator_distance_upper_bound"] = judgement.upper
    if not phases_ignored:
        metrics["global_phase"] = math.atan2(judgement.phase.imag, judgement.phase.real)
    if program is None:
        distance = judgement.upper if judgement.verdict == "pass" else judgement.lower
        session.evidence(atol=atol, distance=distance, error_bound=obs.error_bound)

    result = _report(ctx, judgement, table, full_table, spec, metrics, details, info, program, sim, keep, choice,
                     budget_note, garbage_used)

    # ---- exact arithmetic
    if obs.exact is not None and choice is not None:
        result = _with_exact(ctx, table, judgement, result, session, choice, keep, garbage_used)
    carrier.update(result=result, roles=roles, table=full_table, exhaustive=exhaustive, touched=touched,
                   has_layout=has_layout, physical=physical)
    return result


def _pad(states: list[int]) -> list[int]:
    """Whole bytes: repeat the first state (the copies are masked out of every count)."""
    return states + [states[0]] * (-len(states) % 8) if states else states


def _real(count: int, padded: int) -> np.ndarray:
    care = np.zeros(padded, dtype=bool)
    care[:count] = True
    return care


# --------------------------------------------------------------------------- exact arithmetic


def _with_exact(ctx: _Context, table: _Table, judgement: _Judgement, result: CheckResult, session: _session.Session,
                choice: Any, keep: Sequence[int], garbage_used: Sequence[int]) -> CheckResult:
    from qassert.core import _exactcheck

    xs = ctx.obs.exact
    assert xs is not None
    pos = {q: i for i, q in enumerate(keep)}
    gbits = [pos[q] for q in garbage_used]
    offsets = [sum(1 << gbits[i] for i in range(len(gbits)) if (g >> i) & 1) for g in range(2 ** len(gbits))]
    decision: str | None = None
    reason: str | None = None
    if result.verdict in ("pass", "fail"):
        try:
            decision = _decide_exact(ctx, table, judgement, offsets if gbits else [])
            if decision == "pass" and not ctx.exhaustive:
                decision, reason = None, "only a sample of the inputs was simulated"
        except _exactcheck.Undecided as exc:
            reason = exc.reason
        except ArithmeticError as exc:
            reason = str(exc)
        except (_session.EngineFailure, _engines.EngineUnsupported):
            raise
        except Exception as exc:  # noqa: BLE001 - a fault in the exact decision must not escape as a traceback
            raise _session.EngineFailure(choice.name, "the exact decision", exc) from exc
    block = _exactcheck.record(max(x.order for x in xs), _exactcheck.labelled(xs[0], "circuit"))
    block["states"] = len(xs)
    return _exactcheck.combine(
        result, decision, reason, block, session, what="output states", mismatch_code="QA501",
        margin=_exactcheck.at_margin(ctx.atol, [judgement.lower, judgement.upper]),
    )


# --------------------------------------------------------------------------- findings


def _example(ctx: _Context, position: int, table: _Table, judgement: _Judgement, observed: list[dict[str, Any]]
             ) -> dict[str, Any]:
    roles, samples = ctx.roles, ctx.samples
    full = samples.full(position)
    value = int(table.values[samples.entry(position)])
    out: dict[str, Any] = {"input": _register_values(full, roles.inputs)}
    out["input_bits"] = {r.name: _bits_text(v, r.width) for r, v in zip(roles.inputs, out["input"].values())}
    if roles.kind == "xor":
        out["output_register_before"] = _register_values(full, roles.outputs)
    if roles.borrowed:
        out["borrowed_before"] = _qubit_string(full, roles.borrowed)
    if roles.kind == "phase":
        out["f"] = value
        out["expected_phase"] = -1 if value else 1
    else:
        results = roles.result_registers
        fvals = dict(zip([r.name for r in results], unpack(value, results)))
        out["f"] = fvals
        if roles.kind == "xor":
            before = out["output_register_before"]
            out["expected"] = {name: before[name] ^ v for name, v in fvals.items()}
        else:
            out["expected"] = fvals
    wrong = [name for name, vector in judgement.categories.items()
             if (int(vector[position >> 3]) >> (position & 7)) & 1]
    if wrong:
        out["wrong"] = wrong
    out["observed"] = observed
    return out


def _report(ctx: _Context, judgement: _Judgement, table: _Table, full_table: _Table | None, spec: Spec,
            metrics: dict[str, Any], details: dict[str, Any], info: list[Finding], program: Any, sim: Any,
            keep: Sequence[int], choice: Any, budget_note: str | None, garbage_used: Sequence[int]) -> CheckResult:
    roles, samples, obs, atol = ctx.roles, ctx.samples, ctx.obs, ctx.atol
    kind = roles.kind
    n_checked = judgement.num_checked
    what = {"xor": "bit-flip (XOR) oracle", "compute": "compute oracle", "permutation": "in-place map",
            "phase": "phase oracle"}[kind]

    def observed_at(position: int) -> list[dict[str, Any]]:
        """What the circuit does on the sample: the basis states it outputs with their probabilities."""
        if program is not None:
            full = sum(((int(obs.wires[q][position >> 3]) >> (position & 7)) & 1) << q for q in obs.wires)
            return [{"probability": 1.0, **_describe_state(full, roles, ctx.checked)}]
        bounds: list[float | None] = []
        assert obs.sim_index is not None
        column = _columns(choice, sim, [obs.sim_index(samples.full(position))], None if obs.exact is None else [],
                          bounds)[:, 0]
        prob = np.abs(column) ** 2
        out = []
        for index in _sim.top_indices(prob, 4):
            if prob[index] < 1e-12:
                continue
            full = sum(1 << keep[i] for i in range(len(keep)) if (int(index) >> i) & 1)
            entry = {"probability": float(prob[index]), **_describe_state(full, roles, ctx.checked)}
            if garbage_used:
                entry["garbage"] = _qubit_string(full, garbage_used)
            out.append(entry)
        return out

    def examples(mask: np.ndarray, limit: int = MAX_EXAMPLES) -> list[dict[str, Any]]:
        return [_example(ctx, int(p), table, judgement, observed_at(int(p))) for p in np.flatnonzero(mask)[:limit]]

    def describe(example: dict[str, Any]) -> str:
        text = _fmt_values(example["input"])
        if kind == "xor":
            text += "; " + _fmt_values(example["output_register_before"]) + " before"
        return text

    # ---- wrong basis-state outputs
    if judgement.num_wrong:
        findings: list[Finding] = []
        cats = {name: samples.unpack(vector) & judgement.care for name, vector in judgement.categories.items()}
        count = judgement.num_wrong
        if cats["outputs"].any():
            ex = examples(cats["outputs"])
            first = ex[0]
            seen_text = "; ".join(
                f"{_fmt_values(o.get('outputs') or o['inputs'])} (p={o['probability']:.4g})" for o in first["observed"][:2]
            )
            if kind == "permutation":
                message = (
                    f"Wrong result for {int(np.count_nonzero(cats['outputs']))} of {n_checked} basis input(s), e.g. "
                    f"{describe(first)}: expected {_fmt_values(first['expected'])}, the circuit gives {seen_text}."
                )
            else:
                message = (
                    f"Wrong output for {int(np.count_nonzero(cats['outputs']))} of {n_checked} basis input(s), e.g. "
                    f"{describe(first)}: expected {_fmt_values(first['expected'])}, the circuit gives {seen_text}."
                )
            findings.append(Finding(
                "QA501", message,
                hint="Compare the listed inputs with the function; QA505-QA507 below name a systematic cause when "
                "there is one.",
                data={"counterexamples": ex, "num_failing": int(np.count_nonzero(cats["outputs"])),
                      "num_checked": n_checked},
            ))
        changed = cats["inputs"] | cats["borrowed"]
        if changed.any():
            ex = examples(changed)
            first = ex[0]
            which = "input" if cats["inputs"].any() else "borrowed"
            if kind == "phase":
                message = (
                    f"Not diagonal: for {int(np.count_nonzero(changed))} of {n_checked} basis input(s) the circuit "
                    f"changes the {which} qubits, e.g. {describe(first)} becomes "
                    f"{_fmt_values(first['observed'][0]['inputs'])} (p={first['observed'][0]['probability']:.4g}). "
                    "A phase oracle must leave every basis state in place."
                )
            else:
                message = (
                    f"The {which} qubits are not preserved for {int(np.count_nonzero(changed))} of {n_checked} "
                    f"basis input(s), e.g. {describe(first)} ends as "
                    f"{_fmt_values(first['observed'][0]['inputs'])} (p={first['observed'][0]['probability']:.4g})."
                )
            findings.append(Finding(
                "QA502", message,
                hint="An oracle must return its input (and borrowed) qubits unchanged: uncompute every gate "
                "that acts on them, and check for a control and target that were swapped.",
                data={"counterexamples": ex, "num_failing": int(np.count_nonzero(changed)), "num_checked": n_checked},
            ))
        if cats["ancillas"].any():
            ex = examples(cats["ancillas"])
            first = ex[0]
            dirty = first["observed"][0].get("ancilla_qubits_not_zero", [])
            findings.append(Finding(
                "QA503",
                f"Work qubits are not returned to |0> for {int(np.count_nonzero(cats['ancillas']))} of {n_checked} "
                f"basis input(s), e.g. {describe(first)} leaves qubit(s) {dirty} in |1>"
                f" (p={first['observed'][0]['probability']:.4g}).",
                hint="Uncompute the ancillas (repeat the compute steps in reverse after copying the result). "
                "If the leftover is intended, list those qubits in garbage=; a qubit that may start in any "
                "state belongs in borrowed=.",
                data={"counterexamples": ex, "num_failing": int(np.count_nonzero(cats["ancillas"])),
                      "num_checked": n_checked, "ancilla_qubits": list(ctx.checked)},
            ))
        findings += _diagnoses(ctx, judgement, table, full_table, spec)
        summary = (
            f"Not the {what}: {count} of {n_checked} basis input(s){'' if ctx.exhaustive else ' sampled'} give a "
            f"wrong result. {findings[0].message}"
        )
        if not ctx.exhaustive:
            details["sampled"] = True
        return CheckResult(TOOL, "fail", summary, metrics=metrics, findings=findings + info, details=details)

    # ---- every basis output is right: amplitudes
    if judgement.verdict == "fail":
        findings = []
        if judgement.leak > atol:
            p = judgement.worst_leak[0]
            mask = np.zeros(samples.count, dtype=bool)
            mask[p] = True
            ex = examples(mask)
            weight = float(judgement.rsq[p]) if judgement.rsq is not None else 0.0
            findings.append(Finding(
                "QA501",
                f"The most probable output is right for every input, but not certain: for {describe(ex[0])} "
                f"the weight outside the expected basis state is {weight:.3g} (column error {judgement.leak:.3g} > "
                f"atol {atol:g}).",
                hint="A gate that creates a superposition (H, RX, RY, ...) is not undone, or a rotation angle "
                "is slightly off.",
                data={"counterexamples": ex, "weight_outside_expected": weight, "column_error": judgement.leak},
            ))
        elif judgement.spread > atol:
            findings.append(_phase_finding(ctx, judgement, table, describe))
            if kind == "phase":
                findings += _diagnoses(ctx, judgement, table, full_table, spec)
        else:
            angle = math.atan2(judgement.phase.imag, judgement.phase.real)
            findings.append(Finding(
                "QA508",
                f"Correct up to the global phase exp({angle / math.pi:.6g}i*pi): every output is right and all "
                "carry this same phase.",
                hint="Pass up_to_global_phase=True (the default) unless the oracle will be controlled by other "
                "qubits, where its global phase becomes a relative one."
                + (" For a phase oracle, a global phase of -1 is the oracle of 1 - f." if kind == "phase" else ""),
                data={"global_phase": angle, "global_phase_over_pi": angle / math.pi},
            ))
        if not ctx.exhaustive:
            details["sampled"] = True
        summary = f"Not the {what}: {findings[0].message}"
        return CheckResult(TOOL, "fail", summary, metrics=metrics, findings=findings + info, details=details)

    if not ctx.exhaustive:
        total_text = f"2**{len(samples.free)}"
        message = (
            f"No counterexample among {n_checked} sampled basis inputs (of {total_text}"
            + (f": {budget_note}" if budget_note else "") + "). This is not a proof: verdict inconclusive."
        )
        details["sampled"] = True
        result = _inconclusive(
            message, "QA509",
            "Check a smaller instance of the same construction exhaustively, or raise max_basis_states if the "
            "number of inputs is within reach.",
            metrics, details, info,
            data={"num_sampled": n_checked, "num_basis_inputs_log2": len(samples.free),
                  "sampling": "register corners and boundaries, single bits, then seeded random inputs"},
        )
        result.confidence = "heuristic"
        return result

    if judgement.verdict == "inconclusive":
        message = (
            f"Every basis input gives the expected basis state, but the distance to the oracle is between "
            f"{judgement.lower:.3g} and {judgement.upper:.3g}, on either side of atol {atol:g}."
        )
        return _inconclusive(
            message, "QA903",
            "The error is comparable to atol: choose an atol clearly above or below it.",
            metrics, details, info,
            data={"operator_distance_lower_bound": judgement.lower, "operator_distance_upper_bound": judgement.upper},
        )

    findings = []
    if not ctx.phases_ignored and abs(judgement.phase - 1.0) > max(atol, 1e-9):
        angle = math.atan2(judgement.phase.imag, judgement.phase.real)
        extra = ""
        if kind == "phase" and abs(judgement.phase + 1.0) <= 1e-6:
            extra = " For a phase oracle this is the oracle of 1 - f (the unmarked inputs get -1)."
        findings.append(Finding(
            "QA508",
            f"Correct up to the global phase exp({angle / math.pi:.6g}i*pi).{extra}",
            severity="info",
            data={"global_phase": angle, "global_phase_over_pi": angle / math.pi},
        ))
    summary = (
        f"Circuit implements the {what} on all {n_checked} basis inputs"
        + ("" if ctx.phases_ignored else " with one common phase")
        + f" (distance to the oracle <= {judgement.upper:.3g})."
    )
    if ctx.phases_ignored:
        summary += " Garbage qubits are entangled with the input: phases were not compared."
    unlisted = [q for q in roles.implicit if q in ctx.checked]
    if unlisted:
        shown = str(unlisted) if len(unlisted) <= 12 else f"{unlisted[:12]} and {len(unlisted) - 12} more"
        summary += f" Qubit(s) {shown} have no role and were taken as ancillas: they start in |0> and end in |0>."
    return CheckResult(TOOL, "pass", summary, metrics=metrics, findings=findings + info, details=details)


def _phase_finding(ctx: _Context, judgement: _Judgement, table: _Table, describe: Callable[[dict[str, Any]], str]
                   ) -> Finding:
    """QA504 (or QA501 for a phase oracle that marks the wrong inputs): the phases depend on the input."""
    roles = ctx.roles
    z = judgement.z
    assert z is not None
    care = judgement.care
    positions = np.flatnonzero(care)
    # phases relative to the most frequent one (display only; the verdict does not depend on it)
    zc = z[care]
    keys = np.round(zc.real, 9) + 1j * np.round(zc.imag, 9)
    uniq, counts = np.unique(keys, return_counts=True)
    c = complex(uniq[int(np.argmax(counts))])
    c = c / abs(c) if abs(c) > 1e-6 else 1.0 + 0.0j
    rel = zc / c
    off = np.abs(rel - 1.0) > max(ctx.atol, 1e-9)
    listed = []
    for k in np.flatnonzero(off)[:8]:
        p = int(positions[k])
        ex = _example(ctx, p, table, judgement, [])
        ex.pop("observed", None)
        ex.pop("expected", None)
        ex["relative_phase"] = [float(rel[k].real), float(rel[k].imag)]
        ex["relative_phase_over_pi"] = math.atan2(rel[k].imag, rel[k].real) / math.pi
        listed.append(ex)
    n_off = int(np.count_nonzero(off))
    signs = bool(np.all(np.abs(np.abs(rel.real) - 1.0) < 1e-6) and np.all(np.abs(rel.imag) < 1e-6))
    first = listed[0] if listed else {"input": {}, "relative_phase_over_pi": 0.0}
    where = _fmt_values(first["input"])
    if first.get("output_register_before"):
        where += "; " + _fmt_values(first["output_register_before"]) + " before"
    if roles.kind == "phase" and signs:
        return Finding(
            "QA501",
            f"The phase oracle marks the wrong inputs: {n_off} of {judgement.num_checked} basis input(s) have the "
            f"opposite sign of what f says (relative to the majority), e.g. {where} "
            f"(f = {first.get('f')}: the circuit {'does not flip' if first.get('f') else 'flips'} its sign).",
            hint="Check which inputs the multi-controlled Z fires on: bit order of the controls, X gates around "
            "controls that should be 0, and an off-by-one in the marked value.",
            data={"wrong_sign_inputs": listed, "num_failing": n_off, "num_checked": judgement.num_checked},
        )
    example = f"{where} acquires exp({first['relative_phase_over_pi']:.6g}i*pi)"
    if roles.kind == "phase":
        message = (
            f"The circuit is diagonal but its phases are not (-1)^f(x): {n_off} of {judgement.num_checked} basis "
            f"input(s) deviate, e.g. {example} relative to the expected sign."
        )
        hint = "A phase oracle needs phases of exactly +1 and -1: use Z / CZ / MCZ (or H-MCX-H), not S, T or P(theta)."
    else:
        message = (
            f"Every basis input gives the right output, but with a phase that depends on the input: {n_off} of "
            f"{judgement.num_checked} deviate from the most frequent phase, e.g. {example}. On a superposition of "
            "inputs this is a different unitary and breaks interference."
        )
        hint = (
            "Remove or uncompute the phase: typical causes are a relative-phase Toffoli (RCCX, 'margolus') that "
            "is not uncomputed, a CZ / S / T left in, or a decomposition that is only correct up to a diagonal."
        )
    return Finding(
        "QA504", message, hint=hint,
        data={"inputs_with_other_phase": listed, "num_deviating": n_off, "num_checked": judgement.num_checked,
              "phases_are_signs": signs, "distance_lower_bound": judgement.lower},
    )


# --------------------------------------------------------------------------- diagnoses


def _reverse(value: int, registers: Sequence[Register], which: Sequence[int]) -> int:
    """``value`` with the bits of the registers ``which`` reversed."""
    out, shift = 0, 0
    for i, reg in enumerate(registers):
        v = (value >> shift) & (2**reg.width - 1)
        if i in which:
            v = int(format(v, f"0{reg.width}b")[::-1], 2)
        out |= v << shift
        shift += reg.width
    return out


def _swap(value: int, registers: Sequence[Register], a: int, b: int) -> int:
    parts = unpack(value, registers)
    parts[a], parts[b] = parts[b], parts[a]
    out, shift = 0, 0
    for v, reg in zip(parts, registers):
        out |= v << shift
        shift += reg.width
    return out


def _diagnoses(ctx: _Context, judgement: _Judgement, table: _Table, full_table: _Table | None, spec: Spec
               ) -> list[Finding]:
    """Systematic causes of a mismatch. Each one is a function ``g`` for which the same observation
    passes the full check (every input, every y, phases included), so it is verified, not guessed."""
    roles, samples = ctx.roles, ctx.samples
    kind = roles.kind
    if (not ctx.exhaustive or full_table is None or samples.count > DIAGNOSIS_MAX_SAMPLES
            or len(full_table.values) > DIAGNOSIS_MAX_INPUTS or not bool(full_table.care.all())):
        return []
    n_in = samples.n_in
    width = full_table.width
    domain = samples.domain()
    base_values, base_care = full_table.values, full_table.care
    ins, results = roles.inputs, roles.result_registers

    def base(x: int) -> int | None:
        return int(base_values[x]) if base_care[x] else None

    def passes(g: Callable[[int], int | None]) -> bool:
        try:
            candidate = _tabulate(g, domain, width)
        except (SpecError, OverflowError, ValueError):
            return False
        if samples.states is not None:
            candidate.care &= table.care  # padding copies stay masked
        if not candidate.care.any():
            return False
        return _judge(ctx, candidate).verdict == "pass"

    findings: list[Finding] = []

    # ---- QA505: an XOR oracle that is only right for y = 0
    if kind == "xor":
        m = len(roles.out_bits)
        positions = np.flatnonzero(judgement.wrong)
        ys = np.array([(samples.state(int(p)) >> n_in) & (2**m - 1) for p in positions[:100000]], dtype=object)
        if len(positions) <= 100000 and len(ys) and all(int(y) != 0 for y in ys):
            p = int(positions[0])
            before = _register_values(samples.full(p), roles.outputs)
            findings.append(Finding(
                "QA505",
                "Correct whenever the output register starts in |0>, wrong for other values of it (first at "
                f"{_fmt_values(_register_values(samples.full(p), roles.inputs))}; {_fmt_values(before)}): the circuit "
                "does not XOR f(x) into the register for every y.",
                hint="A bit-flip oracle must act as y -> y XOR f(x) (this is what phase kickback with |-> needs). "
                "Typical causes: the output qubit is also used as a control, or the value is set with gates that "
                "only work from |0>. If the register always starts in |0>, check with kind='compute' instead.",
                data={"num_failing": int(len(positions)), "first_failing_output_register_value": before},
            ))

    # ---- QA506: bit order
    def reversed_variant(which_in: Sequence[int], which_out: Sequence[int]) -> Callable[[int], int | None]:
        def g(x: int) -> int | None:
            v = base(_reverse(x, ins, which_in))
            if v is None or kind == "phase":
                return v
            return _reverse(v, results, which_in if kind == "permutation" else which_out)
        return g

    def swapped_variant(a: int, b: int) -> Callable[[int], int | None]:
        def g(x: int) -> int | None:
            v = base(_swap(x, ins, a, b))
            return _swap(v, ins, a, b) if v is not None and kind == "permutation" else v
        return g

    candidates: list[tuple[str, dict[str, Any], Callable[[int], int | None]]] = []
    wide_in = [i for i, r in enumerate(ins) if r.width > 1]
    wide_out = [i for i, r in enumerate(roles.outputs) if r.width > 1]

    def flipped(regs: Sequence[Register], which: Sequence[int]) -> dict[str, str]:
        return {regs[i].name: ("big" if regs[i].order == "little" else "little") for i in which}

    groups_in = [[i] for i in wide_in] + ([wide_in] if len(wide_in) > 1 else [])
    groups_out = [[i] for i in wide_out] + ([wide_out] if len(wide_out) > 1 else [])
    for gi in groups_in:
        names = ", ".join(f"'{ins[i].name}'" for i in gi)
        candidates.append((f"input register(s) {names} read in the opposite bit order",
                           {"bit_order": flipped(ins, gi)}, reversed_variant(gi, [])))
    for go in groups_out:
        names = ", ".join(f"'{roles.outputs[i].name}'" for i in go)
        candidates.append((f"output register(s) {names} read in the opposite bit order",
                           {"bit_order": flipped(roles.outputs, go)}, reversed_variant([], go)))
    if wide_in and wide_out:
        candidates.append(("every register read in the opposite bit order",
                           {"bit_order": {**flipped(ins, wide_in), **flipped(roles.outputs, wide_out)}},
                           reversed_variant(wide_in, wide_out)))
    pairs = [(a, b) for a in range(len(ins)) for b in range(a + 1, len(ins)) if ins[a].width == ins[b].width]
    for a, b in pairs[:3]:
        candidates.append((f"input registers '{ins[a].name}' and '{ins[b].name}' exchanged",
                           {"swap_registers": [ins[a].name, ins[b].name]}, swapped_variant(a, b)))
    for text, data, g in candidates:
        if passes(g):
            fix = (
                f"pass bit_order={data['bit_order']!r} (or reverse those qubit lists)" if "bit_order" in data
                else "exchange the two registers in inputs="
            )
            findings.append(Finding(
                "QA506",
                f"The circuit implements the function with {text}.",
                hint=f"If the circuit is what you meant, {fix}; otherwise the circuit wires the bits the wrong "
                "way round. Qiskit is little-endian: qubit 0 is the least significant bit.",
                data=data,
            ))
            break

    # ---- QA507: constants
    if kind in ("xor", "compute", "permutation") and width <= 63:
        sliced = samples.slice_positions()
        observed: dict[int, int] = {}
        if sliced is not None:
            positions, xs = sliced
            bits = roles.in_bits if kind == "permutation" else roles.out_bits
            acc = np.zeros(len(positions), dtype=np.uint64)
            for j, q in enumerate(bits):
                acc |= samples.unpack(ctx.obs.wires[q])[positions].astype(np.uint64) << np.uint64(j)
            observed = {int(x): int(v) for x, v in zip(xs, acc)}
        cared = [x for x in range(2**n_in) if base_care[x] and x in observed]
        if cared:
            x0 = cared[0]
            xor_mask = observed[x0] ^ int(base_values[x0])
            offset = xor_mask  # some register differs at x0

            def _try_offsets() -> bool:
                """Every result register off by its own constant (mod 2**width)?"""
                seen_parts = unpack(observed[x0], results)
                want_parts = unpack(int(base_values[x0]), results)
                shifts = [(o - e) % 2**r.width for o, e, r in zip(seen_parts, want_parts, results)]

                def g(x: int) -> int | None:
                    v = base(x)
                    if v is None:
                        return None
                    out, shift = 0, 0
                    for part, c, r in zip(unpack(v, results), shifts, results):
                        out |= ((part + c) % 2**r.width) << shift
                        shift += r.width
                    return out

                if not passes(g):
                    return False
                signed = {r.name: (c if c <= 2**r.width // 2 else c - 2**r.width)
                          for c, r in zip(shifts, results) if c}
                text = ", ".join(f"'{name}' by {'+' if c >= 0 else '-'}{abs(c)}" for name, c in signed.items())
                findings.append(Finding(
                    "QA507",
                    f"The circuit computes the function with result register {text} (modulo the register size): "
                    "off by a constant for every input.",
                    hint="Check initial carries, loop bounds and constants (an off-by-one).",
                    data={"additive_offset": signed},
                ))
                return True

            if xor_mask and kind != "permutation" and passes(lambda x: None if base(x) is None else base(x) ^ xor_mask):
                bits_set = [j for j in range(width) if (xor_mask >> j) & 1]
                qubits = [roles.out_bits[j] for j in bits_set]
                findings.append(Finding(
                    "QA507",
                    f"The circuit computes f(x) XOR {xor_mask}: output bit(s) {bits_set} (qubit(s) {qubits}) are "
                    "inverted for every input.",
                    hint=f"An X on qubit(s) {qubits} is missing or extra"
                    + (" (for a one-bit function: the oracle of NOT f)." if width == 1 else "."),
                    data={"xor_mask": xor_mask, "output_bits": bits_set, "qubits": qubits},
                ))
            elif offset and _try_offsets():
                pass
            elif len(ins) == 1 and n_in > 1:
                size = 2**n_in
                for shift in (1, -1):
                    if passes(lambda x, shift=shift: base((x + shift) % size)):
                        findings.append(Finding(
                            "QA507",
                            f"The circuit computes f(x {'+' if shift > 0 else '-'} 1) (mod 2**{n_in}): the input is "
                            "off by one.",
                            hint="Check the constant the input is compared with or the marked value (an off-by-one).",
                            data={"input_offset": shift, "modulus": size},
                        ))
                        break
    elif kind == "phase" and len(ins) == 1 and n_in > 1:
        size = 2**n_in
        for shift in (1, -1):
            if passes(lambda x, shift=shift: base((x + shift) % size)):
                findings.append(Finding(
                    "QA507",
                    f"The circuit marks f(x {'+' if shift > 0 else '-'} 1) (mod 2**{n_in}): the marked inputs are "
                    "off by one.",
                    hint="Check the marked value (an off-by-one).",
                    data={"input_offset": shift, "modulus": size},
                ))
                break
    return findings


# --------------------------------------------------------------------------- certificates


def reference_circuit(roles: Roles, table: _Table, num_qubits: int) -> QuantumCircuit:
    """The truth table written out as a circuit: one multi-controlled gate per input and output bit.

    ``xor``: for every ``x`` and every set bit ``j`` of ``f(x)``, an X on output bit ``j``
    controlled on the input register holding ``x``. ``phase``: for every ``x`` with ``f(x) = 1``,
    a Z on the input register's last bit controlled on the others, X gates around zero bits.
    """
    from qiskit.circuit.library import MCXGate, XGate

    qc = QuantumCircuit(num_qubits)
    in_bits = roles.in_bits
    n_in = len(in_bits)
    for x in range(2**n_in):
        v = int(table.values[x])
        if roles.kind == "xor":
            for j, q in enumerate(roles.out_bits):
                if (v >> j) & 1:
                    gate = MCXGate(n_in, ctrl_state=x) if n_in > 0 else XGate()
                    qc.append(gate, in_bits + [q])
        elif v & 1:
            zeros = [q for i, q in enumerate(in_bits) if not (x >> i) & 1]
            for q in zeros:
                qc.x(q)
            if n_in == 1:
                qc.z(in_bits[0])
            else:
                qc.h(in_bits[-1])
                qc.append(MCXGate(n_in - 1), in_bits)
                qc.h(in_bits[-1])
            for q in zeros:
                qc.x(q)
    return qc


def _attach_certificate(result: CheckResult, request: Any, circuit: Any, carrier: dict[str, Any], atol: Any,
                        up_to_global_phase: Any) -> None:
    """``certificate=``: a qucert 1.0 certificate has two claims, a state and an equivalence of two
    circuits. A function check fits the second when the checked subspace is the whole space (no
    ancilla that must start in |0>): then it is the equivalence of the circuit with the reference
    circuit of the truth table, which is certified by running ``equiv`` on the two."""
    info: dict[str, Any] = {"emitted": False}
    result.details["certificate"] = info

    def no(reason: str) -> None:
        info["reason"] = reason

    if "roles" not in carrier or result.verdict not in ("pass", "fail"):
        return no(f"the check did not reach a pass or fail (verdict '{result.verdict}')")
    if result.confidence != "proven":
        return no(
            f"the result has confidence '{result.confidence}'; a certificate exists only for confidence 'proven', "
            "which the engine 'exact' gives (engine='exact')"
        )
    roles: Roles = carrier["roles"]
    table: _Table | None = carrier["table"]
    unsupported = None
    if roles.kind not in ("xor", "phase"):
        unsupported = f"kind '{roles.kind}' is not an equivalence with a reference circuit that qassert writes out"
    elif table is None or not carrier["exhaustive"] or not bool(table.care.all()):
        unsupported = "the function has don't-care inputs or was only sampled"
    elif carrier["has_layout"]:
        unsupported = "the circuit has a transpiler layout"
    else:
        restricted = [q for q in roles.ancillas + roles.implicit + roles.garbage if q in carrier["touched"]]
        if restricted:
            unsupported = (
                f"qubit(s) {restricted} are ancillas that must start in |0>: the claim is about a subspace, which "
                "the certificate format (state and circuit-equivalence claims) cannot express"
            )
    if unsupported is not None:
        return no(f"not supported for this check: {unsupported}")
    from qassert.core.equiv import equiv

    try:
        reference = reference_circuit(roles, table, circuit.num_qubits)  # type: ignore[arg-type]
        from qassert.certificate import Request

        sources = {"a": request.sources["circuit"]} if "circuit" in request.sources else {}
        inner = Request(path=request.path, sources=sources, link_source=request.link_source)
        other = equiv(circuit, reference, up_to_global_phase=bool(up_to_global_phase), atol=float(atol),
                      method="operator", engine="exact", certificate=inner)
    except Exception as exc:  # noqa: BLE001 - the verdict stands without its certificate
        return no(f"internal error while building the certificate ({type(exc).__name__}: {exc})"[:500])
    theirs = other.details.get("certificate") if isinstance(other.details, dict) else None
    if other.confidence == "proven" and {other.verdict, result.verdict} == {"pass", "fail"}:
        # two exact decisions of the same claim disagree: a bug, never a verdict
        message = (
            f"The exact decision of the function check ({result.verdict}) and the exact equivalence check against "
            f"the reference circuit of the truth table ({other.verdict}) disagree. This is a bug in qassert, not a "
            "property of the circuit."
        )
        info["reason"] = message
        result.findings = [Finding(
            "QA907", message, hint="Please report the circuit and this result. Do not rely on either verdict.",
            data={"function_check": result.verdict, "equivalence_check": other.verdict,
                  "function_summary": result.summary, "equivalence_summary": other.summary},
        )]
        result.verdict = "error"
        result.confidence = "none"
        result.summary = message
        return None
    if other.verdict != result.verdict or other.certificate is None or not isinstance(theirs, dict):
        why = (theirs or {}).get("reason") if isinstance(theirs, dict) else None
        return no(
            "the equivalence check against the reference circuit did not produce a certificate of the same verdict "
            f"(its verdict: '{other.verdict}', confidence '{other.confidence}'" + (f"; {why}" if why else "") + ")"
        )
    result.certificate = other.certificate
    info.clear()
    info.update(theirs)
    info["claim"] = (
        "equivalence of the circuit (certificate circuit 'a') with the reference circuit of the truth table "
        "(circuit 'b': " + ("one multi-controlled X per input x and set bit of f(x)" if roles.kind == "xor"
                            else "one multi-controlled Z per input x with f(x) = 1") + ")"
    )
    info["truth_table"] = [int(v) for v in table.values]  # type: ignore[union-attr]
