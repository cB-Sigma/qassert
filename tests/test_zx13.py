"""The rule ``pp`` of qucert 1.3 (docs/certificates.md part IV): phase-polynomial rewriting.

* the rule against numpy: on random diagrams with gadgets, a step that the rule accepts leaves the map of
  the diagram unchanged (factor 1), and the rule accepts a step exactly when the two phase polynomials are
  the same function of the bits of the spiders, decided here by evaluating every assignment;
* ``qassert.core._zx`` against the second implementation ``tests/zxspec.py``, written from sections 40 to 42;
* condition (A): hubs with a boundary neighbour, with a phase, shared, joined; the pair of spiders that are
  each other's hub, whose value could be made 0;
* the form of a step, the version and the feature ``zx-pp``, the order of the tests, the limits and what a
  hostile step costs;
* the examples of ``docs/examples/v1.3``;
* the search: the gates that have no derivation in 1.2 against themselves, and claims that are false.
"""

from __future__ import annotations

import copy
import itertools
import json
import os
import random
import sys
import time
from fractions import Fraction as F
from pathlib import Path

import jsonschema
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import PhaseGate, XGate, ZGate
from qiskit.quantum_info import Operator

import qassert
from qassert import certificate as fmt
from qassert.core import _cert11, _zx, _zxcheck, _zxprove

sys.path.insert(0, str(Path(__file__).resolve().parent))
import zxref  # noqa: E402
import zxspec  # noqa: E402
from test_zx import CHECKED, SCHEMA, SCHEMA_13, _state, assert_valid, handmade, qucert, spec_copy, spec_result  # noqa: E402

pytestmark = pytest.mark.bundled_engines

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "docs" / "examples" / "v1.3"


# --------------------------------------------------------------------------- helpers


def entry(g, value):
    """The entry of a ``pp`` step that gives leaf ``g`` the phase ``pi * value``."""
    value = F(value) % 2
    return [g, value.numerator, value.denominator.bit_length() - 1]


def gadget(d, spiders, phase, hub=_zx.ZERO):
    """A phase gadget on ``spiders``: ``(leaf, hub)``."""
    h = d._new(hub)
    g = d._new(phase)
    d._toggle(h, g)
    for v in spiders:
        d._toggle(h, v)
    return g, h


def wires(d, count, phases=None):
    """``count`` spiders, spider ``q`` between the input and the output of wire ``q`` when there is one."""
    vs = [d._new(phases[i] if phases else _zx.ZERO) for i in range(count)]
    for q in range(d.n):
        d._attach(q, vs[q], 0)
        d._attach(d.n + q, vs[q], 0)
    return vs


def nest(spiders, turns=1):
    """The differences of ``PHASE(2 pi * turns; spiders)`` (31.2), a phase polynomial that is 0: ``{set: d}``."""
    m = len(spiders)
    return {part: F(2 * turns, 2 ** (m - 1)) * (1 if size % 2 else -1)
            for size in range(1, m + 1) for part in itertools.combinations(spiders, size)}


def both(d, step):
    """Apply ``step`` with ``_zx`` and with the second implementation: the same result, diagram and work.
    Returns the outcome: None, or the code of the refusal."""
    mirror = spec_copy(d)
    mirror.budget = d.budget
    try:
        d.apply(step)
        outcome = None
    except _zx.BadStep:
        outcome = "rewrite_step"
    except _zx.Over:
        outcome = "resource_limit"
    except _zx.Malformed:
        outcome = "malformed"
    try:
        if outcome == "malformed":
            with pytest.raises(zxspec.Invalid, match="malformed"):
                zxspec.check_form([step])
            return outcome
        zxspec.check_form([step])
        zxspec.apply(mirror, step)
        other = None
    except zxspec.Invalid as exc:
        other = exc.args[0]
    except zxspec.Unsupported as exc:
        other = exc.args[0]
    assert other == outcome, (step, outcome, other)
    assert mirror.state() == _state(d), step  # also after a refusal: what was charged, and nothing else
    return outcome


def same_function(d, entries) -> bool:
    """Whether the phase polynomial of the gadgets of ``entries`` is, with the new phases, the same function
    of the bits of their spiders modulo 2 pi: by evaluation of every assignment."""
    hubs = [next(iter(d.adj[g])) for g, _, _ in entries]
    around = [sorted(d.adj[h] - {g}) for (g, _, _), h in zip(entries, hubs)]
    deltas = [(d.phase[g][1] - F(m, 2**k)) % 2 for g, m, k in entries]
    variables = sorted({v for part in around for v in part})
    for bits in itertools.product((0, 1), repeat=len(variables)):
        value = dict(zip(variables, bits))
        if sum(delta * (sum(value[v] for v in part) % 2) for delta, part in zip(deltas, around)) % 2:
            return False
    return True


def condition_a(d, entries) -> bool:
    """40.2 (A), written out once more."""
    hubs = []
    for g, _, _ in entries:
        if g not in d.phase or d.degree(g) != 1 or g in d.ends:
            return False
        (h,) = d.adj[g]
        if h in d.ends or d.phase[h] != _zx.ZERO:
            return False
        hubs.append(h)
    return len(set(hubs)) == len(hubs) and not any(b in d.adj[a] for a in hubs for b in hubs)


# --------------------------------------------------------------------------- the rule against numpy


def random_gadget_diagram(rng):
    n = rng.choice([0, 1, 1, 2])
    d = _zx.Diagram(n)

    def phase():
        return rng.choice([F(0), F(0), F(3, 10)]), F(rng.randrange(0, 32), 16)

    vs = [d._new(phase()) for _ in range(rng.randint(1, 5))]
    for a, b in itertools.combinations(vs, 2):
        if rng.random() < 0.4:
            d._toggle(a, b)
    subsets = [part for size in range(len(vs) + 1) for part in itertools.combinations(vs, size)]
    rng.shuffle(subsets)
    gadgets = []
    every = rng.random() < 0.5
    for part in subsets:
        if not every and rng.random() < 0.5:
            continue
        for _ in range(rng.choice([1, 1, 1, 2])):
            hub = _zx.ZERO if rng.random() < 0.93 else rng.choice([_zx.PI, (F(0), F(1, 2))])
            g, h = gadget(d, part, phase(), hub)
            gadgets.append((g, h, part))
    r = rng.random()  # sometimes a defect: two hubs joined, a second leaf on a hub
    if r < 0.05 and len(gadgets) >= 2:
        (_, h1, _), (_, h2, _) = rng.sample(gadgets, 2)
        d._toggle(h1, h2)
    elif r < 0.08 and gadgets:
        d._toggle(rng.choice(gadgets)[1], d._new(phase()))
    for b in rng.sample(range(2 * n), 2 * n):  # a boundary edge to a spider, now and then to a hub
        target = rng.choice(gadgets)[1] if gadgets and rng.random() < 0.05 else rng.choice(vs)
        d._attach(b, target, rng.randint(0, 1))
    return d, vs, gadgets


def random_entries(rng, d, vs, gadgets):
    """A ``pp`` step for ``d``: one that keeps the polynomial (sums of nests), a near miss, or any."""
    kind = rng.choice(["nests", "nests", "near", "any"])
    leaves = [g for g, _, _ in gadgets]
    if kind == "any":
        named = sorted(rng.sample(leaves, rng.randint(1, len(leaves))))
        return kind, [entry(g, F(rng.randrange(16), 8)) for g in named]
    by_set: dict[tuple, list[int]] = {}
    for g, _, part in gadgets:
        by_set.setdefault(tuple(sorted(part)), []).append(g)
    delta: dict[int, F] = {}
    for _ in range(rng.randint(1, 3)):
        chosen = tuple(sorted(rng.sample(vs, rng.randint(1, len(vs)))))
        turns = rng.choice([1, 1, 2, 3, -1, F(1, 2) if kind == "near" else 1])
        terms = nest(chosen, turns)
        if all(part in by_set for part in terms):
            for part, value in terms.items():
                g = rng.choice(by_set[part])
                delta[g] = delta.get(g, F(0)) + value
    if kind == "near":
        g = rng.choice(leaves)
        delta[g] = delta.get(g, F(0)) + rng.choice([F(1), F(1, 2), F(1, 4), F(1, 8), F(1, 2**20)])
    named = sorted(set(delta) | set(rng.sample(leaves, rng.randint(0, min(2, len(leaves))))))
    return kind, [entry(g, d.phase[g][1] - delta.get(g, F(0))) for g in named]


def test_pp_keeps_the_map_and_accepts_exactly_the_steps_that_keep_the_polynomial():
    """40.5: for a step that the rule accepts, ``[D] = [D']`` with the factor 1; and (B) holds exactly when
    the polynomial is the same function (the claim of exactness), on some thousand random steps."""
    rng = random.Random(1340)
    count = dict(accepted=0, nonzero=0, polynomial=0, gadgets=0, changed=0, unchanged=0)
    for _ in range(1500):
        d, vs, gadgets = random_gadget_diagram(rng)
        if not gadgets:
            continue
        kind, entries = random_entries(rng, d, vs, gadgets)
        expected_a = condition_a(d, entries)
        expected = expected_a and same_function(d, entries)
        before = zxref.tensor(d)
        after = d.copy()
        outcome = both(after, ["pp", entries])
        assert (outcome is None) == expected, (kind, entries, outcome)
        if outcome is None:
            count["accepted"] += 1
            count["nonzero"] += any(m for _, m, _ in entries)
            assert np.allclose(before, zxref.tensor(after), atol=1e-9), entries  # the factor is 1
            assert all(after.phase[g] == (d.phase[g][0], F(m, 2**k)) for g, m, k in entries)
            assert {v: p for v, p in after.phase.items() if v not in {e[0] for e in entries}} == {
                v: p for v, p in d.phase.items() if v not in {e[0] for e in entries}}
            assert after.edges() == d.edges() and after.next == d.next
            continue
        assert outcome == "rewrite_step" and after.phase == d.phase and after.edges() == d.edges()
        if not expected_a:
            count["gadgets"] += 1
            assert after.work == d.work  # (A) is tested before anything is charged
            continue
        count["polynomial"] += 1
        assert after.work > d.work  # (B) is tested after the charge (40.4)
        forced = d.copy()  # what the step would have done
        for g, m, k in entries:
            forced.phase[g] = (forced.phase[g][0], F(m, 2**k))
        count["unchanged" if np.allclose(before, zxref.tensor(forced), atol=1e-9) else "changed"] += 1
    assert count["accepted"] > 400 and count["nonzero"] > 300, count
    assert count["polynomial"] > 250 and count["gadgets"] > 250, count
    # most refused steps would have changed the map; the others are on diagrams whose map does not depend on
    # the bits in question (the rule is about the polynomial, 40.5)
    assert count["changed"] > 5 * count["unchanged"] > 0, count


def test_the_criterion_of_the_text_term_by_term():
    """40.2 on small cases: ``e`` from the difference in lowest terms, the sets that are formed, ``T``."""
    d = _zx.Diagram(0)
    vs = wires(d, 3)
    g, h = gadget(d, vs, (F(0), F(7, 4)))
    # the new phase 3pi/4: the difference is 1, e = 0, three sets of one spider with the term 1 each
    work = d.work
    assert both(d, ["pp", [entry(g, F(3, 4))]]) == "rewrite_step" and d.work - work == 1 + 4 + 3
    # the same difference on two gadgets on the same set: 1 + 1 = 2 for every spider, and the pairs are not
    # formed although their coefficient -2 * (1 + 1) would be even as well
    g2, _ = gadget(d, vs, (F(0), F(1, 4)))
    work = d.work
    assert both(d, ["pp", [entry(g, F(3, 4)), entry(g2, F(5, 4))]]) is None and d.work - work == 1 + 8 + 6
    assert d.phase[g] == (F(0), F(3, 4)) and d.phase[g2] == (F(0), F(5, 4))
    # a difference of 0 has no terms
    work = d.work
    assert both(d, ["pp", [entry(g, F(3, 4))]]) is None and d.work - work == 1 + 4
    # the empty step
    work = d.work
    assert both(d, ["pp", []]) is None and d.work - work == 1
    # the radian part stays
    d.phase[g] = (F(3, 10), F(1))
    d.phase[g2] = (F(-1, 8), F(1))
    assert both(d, ["pp", [entry(g, 0), entry(g2, 0)]]) is None
    assert d.phase[g] == (F(3, 10), F(0)) and d.phase[g2] == (F(-1, 8), F(0))


@pytest.mark.parametrize("m", [1, 2, 3, 4, 5, 6])
def test_a_spider_nest_is_removed_by_one_step(m):
    """The polynomial of ``PHASE(2 pi; m wires)`` is 0: one step sets its ``2^m - 1`` gadgets to 0, with
    ``T = 3^m - 2^m - 1`` (42); any single other phase among them is refused."""
    d = _zx.Diagram(0)
    vs = wires(d, m)
    leaves = {part: gadget(d, part, (F(0), value % 2))[0] for part, value in nest(vs).items()}
    entries = sorted(entry(g, 0) for g in leaves.values())
    before = zxref.tensor(d)
    for g in list(leaves.values())[:: max(1, len(leaves) // 5)]:
        wrong = [e if e[0] != g else entry(g, F(1, 2 ** max(m - 2, 0)) if m > 1 else 1) for e in entries]
        if wrong != entries:
            assert both(d.copy(), ["pp", wrong]) == "rewrite_step"
        assert both(d.copy(), ["pp", [e for e in entries if e[0] != g]]) == "rewrite_step" or m == 1
    work = d.work
    assert both(d, ["pp", entries]) is None
    terms = 3**m - 2**m - 1 if m > 1 else 0  # (m = 1: the phase 2 pi is the phase 0, no difference)
    assert d.work - work == 1 + sum(len(part) + 1 for part in leaves) + terms
    assert all(d.phase[g] == _zx.ZERO for g in leaves.values())
    assert np.allclose(before, zxref.tensor(d), atol=1e-9)


# --------------------------------------------------------------------------- condition (A)


def test_condition_a():
    def fresh():
        d = _zx.Diagram(1)
        (v,) = wires(d, 1)
        u = d._new()
        d._toggle(u, v)
        return d, v, u

    # a hub with a boundary neighbour: the leaf hangs on the wire's spider itself
    d, v, u = fresh()
    leaf = d._new((F(0), F(1)))
    d._toggle(leaf, v)
    assert both(d, ["pp", [entry(leaf, 0)]]) == "rewrite_step"
    # a hub with a phase: pi needs `neg` first, and then the leaf has the opposite phase
    d, v, u = fresh()
    g, h = gadget(d, [v, u], (F(0), F(1, 4)), _zx.PI)
    g2, _ = gadget(d, [v, u], (F(0), F(1, 4)))
    step = ["pp", [entry(g, 0), entry(g2, 0)]]  # (7pi/4 + pi/4 = 2 pi on the same set, once `neg` is applied)
    assert both(d, step) == "rewrite_step"
    assert both(d, ["neg", g]) is None and d.phase[g] == (F(0), F(7, 4))
    before = zxref.tensor(d)
    assert both(d, step) is None and np.allclose(before, zxref.tensor(d))
    for hub_phase in ((F(0), F(1, 2)), (F(3, 10), F(0)), (F(0), F(1, 1024))):
        d, v, u = fresh()
        g, h = gadget(d, [v], _zx.ZERO, hub_phase)
        assert both(d, ["pp", [entry(g, 0)]]) == "rewrite_step"  # (also a step that changes nothing)
    # two leaves on one hub: one can be named (the other is then a spider of its set), both cannot
    d, v, u = fresh()
    g, h = gadget(d, [v, u], (F(0), F(1, 4)))
    twin = d._new((F(0), F(7, 4)))
    d._toggle(twin, h)
    assert both(d.copy(), ["pp", [entry(g, F(1, 4)), entry(twin, F(7, 4))]]) == "rewrite_step"
    assert both(d.copy(), ["pp", [entry(g, 0)]]) == "rewrite_step"  # (pi/4 on the parity of v, u and twin)
    assert both(d.copy(), ["pp", [entry(g, F(1, 4))]]) is None
    # two hubs joined by an edge
    d, v, u = fresh()
    g1, h1 = gadget(d, [v], _zx.ZERO)
    g2, h2 = gadget(d, [u], _zx.ZERO)
    assert both(d.copy(), ["pp", [entry(g1, 0), entry(g2, 0)]]) is None
    d._toggle(h1, h2)
    assert both(d.copy(), ["pp", [entry(g1, 0), entry(g2, 0)]]) == "rewrite_step"
    assert both(d.copy(), ["pp", [entry(g1, 0)]]) is None  # (one of them: its set is {v, h2})
    # not a leaf, not a spider, not a vertex
    d, v, u = fresh()
    g, h = gadget(d, [v, u], _zx.ZERO)
    for name in (v, h, 0, 1, d.next, d.next + 7, 2**53 - 1):
        assert both(d.copy(), ["pp", [entry(name, 0)]]) == "rewrite_step", name
    lone = d._new()
    assert both(d.copy(), ["pp", [entry(lone, 0)]]) == "rewrite_step"  # (degree 0)
    # a leaf whose neighbour is a boundary vertex is not a leaf (30.1)
    d = _zx.Diagram(1)
    end = d._new()
    d._attach(0, end, 1)
    other = d._new()
    d._attach(1, other, 0)
    assert both(d, ["pp", [entry(end, 0)]]) == "rewrite_step"


def test_two_spiders_that_are_each_others_hub():
    """40.5: one of the pair can be named, with any new phase (its set is empty); both cannot, and that is
    what keeps the step from making the number 0."""
    def pair(first=_zx.ZERO, second=_zx.ZERO):
        d = _zx.Diagram(0)
        a, b = d._new(first), d._new(second)
        d._toggle(a, b)
        return d, a, b

    d, a, b = pair()
    value = zxref.tensor(d)
    assert abs(value - 2**0.5) < 1e-12
    for phase in (F(1, 2), F(3, 2), F(1), F(5, 8)):
        after = d.copy()
        work = after.work
        assert both(after, ["pp", [entry(a, phase)]]) is None and after.work - work == 1 + 1  # (T = 0)
        assert abs(zxref.tensor(after) - value) < 1e-12
    assert both(d.copy(), ["pp", [entry(a, F(1, 2)), entry(b, F(3, 2))]]) == "rewrite_step"
    assert both(d.copy(), ["pp", [entry(a, 0), entry(b, 0)]]) == "rewrite_step"  # (whatever the phases)
    zero, a, b = pair((F(0), F(1, 2)), (F(0), F(3, 2)))
    assert abs(zxref.tensor(zero)) < 1e-12  # the number that the step must not be able to make
    assert both(zero.copy(), ["pp", [entry(a, 0)]]) == "rewrite_step"  # (the hub b has a phase)
    assert both(zero.copy(), ["pp", [entry(b, 0)]]) == "rewrite_step"
    # after one of the pair has a phase, the other cannot be named any more
    d, a, b = pair()
    assert both(d, ["pp", [entry(a, F(1, 2))]]) is None
    assert both(d, ["pp", [entry(b, F(3, 2))]]) == "rewrite_step"
    assert abs(zxref.tensor(d) - value) < 1e-12


# --------------------------------------------------------------------------- form, version, feature

BAD_FORMS = [
    ["pp"], ["pp", [], []], ["pp", 4], ["pp", {"a": 1}], ["pp", "x"], ["pp", [4]], ["pp", [[4, 0]]],
    ["pp", [[4, 0, 0, 0]]], ["pp", [[4, 2, 0]]], ["pp", [[4, 2, 1]]], ["pp", [[4, 4, 2]]], ["pp", [[4, 0, 1]]],
    ["pp", [[4, -1, 0]]], ["pp", [[4, 1, -1]]], ["pp", [[4, 1, 30]]], ["pp", [[4, 2**30, 29]]],
    ["pp", [[4, "1", 0]]], ["pp", [[4, 1, "0"]]], ["pp", [["4", 1, 0]]], ["pp", [[4, True, 0]]],
    ["pp", [[4, 1, False]]], ["pp", [[True, 1, 0]]], ["pp", [[2**53, 1, 0]]], ["pp", [[-1, 1, 0]]],
    ["pp", [[4, 1, 0], [4, 1, 0]]], ["pp", [[5, 1, 0], [4, 1, 0]]], ["pp", [[4, 1, 0], None]],
    ["pp", [[4, [1, 0]]]], ["pp", [{"g": 4, "m": 1, "k": 0}]], ["pp", [[4, 1, 0]], 0],
]
#: (the schema does not state lowest terms, the range of m for its k, or the order of the entries)
LOOSE_IN_THE_SCHEMA = [["pp", [[4, 2, 0]]], ["pp", [[4, 2, 1]]], ["pp", [[4, 4, 2]]], ["pp", [[4, 0, 1]]],
                       ["pp", [[4, 1, 0], [4, 1, 0]]], ["pp", [[5, 1, 0], [4, 1, 0]]]]
GOOD_FORMS = [
    ["pp", []], ["pp", [[4, 0, 0]]], ["pp", [[4, 1, 0]]], ["pp", [[4, 3, 1]]], ["pp", [[4, 2**30 - 1, 29]]],
    ["pp", [[4, 1, 29]]], ["pp", [[0, 1, 0], [2**53 - 1, 7, 2]]],
]


def test_the_form_of_a_step():
    for step in BAD_FORMS:
        with pytest.raises(_zx.Malformed):
            _zx.check_steps([step])
        with pytest.raises(zxspec.Invalid, match="malformed"):
            zxspec.check_form([step])
        if step not in LOOSE_IN_THE_SCHEMA:
            with pytest.raises(jsonschema.ValidationError):
                jsonschema.Draft202012Validator(SCHEMA_13).validate(handmade(1, [], [], [step], version="1.3"))
    for step in GOOD_FORMS:
        _zx.check_steps([step])
        zxspec.check_form([step])
        jsonschema.Draft202012Validator(SCHEMA_13).validate(handmade(1, [], [], [step], version="1.3"))
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(SCHEMA).validate(handmade(1, [], [], [step], version="1.3"))
        # in a file of minor version 2 the rule is not known (39.1, 41)
        with pytest.raises(_zx.UnknownRule):
            _zx.check_steps([step], _zx.RULES_1_2)
        with pytest.raises(zxspec.Unsupported, match="rewrite_rule"):
            zxspec.check_form([step], minor=2)
    # the order of point 2 of the check: forms of steps, unknown rules, arguments
    with pytest.raises(_zx.UnknownRule):
        _zx.check_steps([["pp", [[4, 2, 1]]], ["supp", 1]])
    with pytest.raises(_zx.Malformed):
        _zx.check_steps([["pp", [[4, 2, 1]]], ["id", 1]])
    with pytest.raises(_zx.Malformed):
        _zx.check_steps([["supp", 1], [], ["pp", []]])
    with pytest.raises(_zx.UnknownRule):  # minor version 2: an unknown rule before the arguments of another
        _zx.check_steps([["id"], ["pp", []]], _zx.RULES_1_2)


CCP = [{"g": "p", "q": [2], "c": [[0, 1], [1, 1]], "a": [[2, 0]]}]
CCP_STEPS = ([["unfuse", 6, [], 1], ["unfuse", 7, [], 1], ["unfuse", 10, [], 1],
              ["pp", [[9, 0, 0], [12, 0, 0], [14, 0, 0], [16, 0, 0], [18, 0, 0], [20, 0, 0], [22, 0, 0]]]]
             + [["copy", g] for g in (9, 12, 14, 16, 18, 20, 22)] + [["id", 6], ["id", 7], ["id", 10]])
HTH = [{"g": "h", "q": [0]}, {"g": "t", "q": [0]}, {"g": "h", "q": [0]}]
RX = [{"g": "rx", "q": [0], "a": [[1, 2]]}]


def answer(certificate, **limits):
    result = _zxcheck.check_bytes(json.dumps(certificate).encode("utf-8"), **limits)
    return result.status, result.reason


def older(certificate):
    """What the importable qucert answers when it is a checker for 1.2 and not for 1.3; else None."""
    if qucert is None or tuple(int(x) for x in qucert.__version__.split(".")[:2]) != (0, 2):
        return None
    report = qucert.check(certificate)
    return report.status, report.reason


def test_version_and_feature():
    """39.1: which version has the rule, and what `requires` must say."""
    def cert(version, requires, steps=CCP_STEPS, gates=(CCP, [])):
        return handmade(3 if gates[0] is CCP else 1, gates[0], gates[1], copy.deepcopy(steps), version=version,
                        requires=requires)

    both_features = ["zx-pp", "zx-rewrite"]
    expected = {
        ("1.3", tuple(both_features)): ("valid", None),
        ("1.3", ("zx-rewrite",)): ("invalid", "malformed"),  # a pp step without the feature
        ("1.3", ("zx-pp",)): ("invalid", "malformed"),
        ("1.3", ()): ("invalid", "malformed"),
        ("1.3", ("zx-rewrite", "zx-pp")): ("invalid", "malformed"),  # not sorted
        ("1.2", ("zx-rewrite",)): ("unsupported", "rewrite_rule"),  # 1.2 does not have the rule
        ("1.2", tuple(both_features)): ("unsupported", "feature"),  # nor the feature
        ("1.1", tuple(both_features)): ("unsupported", "feature"),
        ("1.1", ()): ("unsupported", "evidence_type"),
        ("1.4", tuple(both_features)): ("valid", None),  # a later minor version, by the rules of 1.3
        ("1.17", ("zx-rewrite",)): ("invalid", "malformed"),
        ("2.0", tuple(both_features)): ("unsupported", "version"),
    }
    for (version, requires), result in expected.items():
        certificate = cert(version, list(requires))
        assert answer(certificate) == result, (version, requires)
        was = older(certificate)
        if was is not None:  # a checker for 1.2: `unsupported` for everything that 1.3 decides
            assert was[0] != "valid" and (was[0] == "unsupported" or result[0] != "valid"), (version, requires, was)
            if "zx-pp" in requires and version.startswith("1."):
                assert was == ("unsupported", "feature")
    assert spec_result(cert("1.3", both_features)) == ("valid", None, 96)
    assert spec_result(cert("1.2", ["zx-rewrite"]))[:2] == ("unsupported", "rewrite_rule")
    # a file without a pp step: 1.3 is allowed (the lowest version is a rule for generators), the feature is not
    assert answer(cert("1.3", ["zx-rewrite"], [["id", 2]], (HTH, RX))) == ("valid", None)
    assert answer(cert("1.3", both_features, [["id", 2]], (HTH, RX))) == ("invalid", "malformed")
    assert answer(cert("1.2", ["zx-rewrite"], [["id", 2]], (HTH, RX))) == ("valid", None)
    # the feature is a matter of the JSON value alone (39.1): a step named pp, whatever else it is
    assert answer(cert("1.3", both_features, [["pp"]], (HTH, RX))) == ("invalid", "malformed")  # in point 2
    assert answer(cert("1.3", ["zx-rewrite"], [["pp"]], (HTH, RX))) == ("invalid", "malformed")  # in (d)
    assert answer(cert("1.3", both_features, [["pp", 1, 2, 3], ["supp"]], (HTH, RX))) == ("unsupported", "rewrite_rule")
    assert answer(cert("1.3", ["zx-rewrite"], [["pp", 1, 2, 3], ["supp"]], (HTH, RX))) == ("invalid", "malformed")
    assert answer(cert("1.3", ["zx-rewrite"], [["PP", []], [["pp"]], "pp", ["id", 2]], (HTH, RX))) == (
        "invalid", "malformed")  # (none of these is a pp step; the list is malformed in point 2)
    assert not _zx.uses_pp({"type": "zx-rewrite", "steps": [["PP", []], [["pp"]], "pp", [], [1, "pp"]]})
    assert not _zx.uses_pp({"type": "zx-rewrite", "steps": {"0": ["pp"]}})
    assert not _zx.uses_pp({"type": "interval", "steps": [["pp"]]}) and not _zx.uses_pp([["pp"]])
    assert _zx.uses_pp({"type": "zx-rewrite", "steps": [["id", 2], ["pp"]], "more": 1})
    # the hashes come before the evidence, the feature names before everything (16.1)
    certificate = cert("1.3", both_features)
    certificate["evidence"]["steps"][3][1][0] = [9, 1, 0]
    assert answer(certificate) == ("invalid", "hash_mismatch")
    certificate = cert("1.3", both_features + ["zz-later"])
    assert answer(certificate) == ("unsupported", "feature")
    certificate = cert("1.3", both_features)
    certificate["evidence"]["extra"] = 1
    certificate = handmade(3, CCP, [], CCP_STEPS, version="1.3") | {"evidence": certificate["evidence"]}
    certificate.pop("sha256")
    certificate["sha256"] = fmt.sha256(certificate)
    assert answer(certificate) == ("unsupported", "unknown_member")
    # a claim that a rewrite proof does not prove stays malformed
    for change in ({"verdict": "fail"}, {"up_to_global_phase": False}, {"compare": "measured"}):
        assert answer(handmade(3, CCP, [], CCP_STEPS, version="1.3", claim=change)) == ("invalid", "malformed")


# --------------------------------------------------------------------------- order of tests, limits, cost


def star(width, phase, extra=0):
    """One gadget on ``width`` spiders (and ``extra`` more gadgets on the same)."""
    d = _zx.Diagram(0)
    vs = [d._new() for _ in range(width)]
    return d, vs, [gadget(d, vs, phase)[0] for _ in range(1 + extra)]


def test_terms_are_counted_without_forming_a_set():
    assert [_zx.pp_terms(w, e) for w, e in ((0, 5), (1, 0), (1, 9), (3, 0), (3, 1), (3, 2), (3, 7), (10, 2))] == [
        0, 1, 1, 3, 6, 7, 7, 175]
    for w, e in ((40, 29), (100, 3), (1000, 2), (2**22, 29), (2**22, 0), (2048, 1)):
        exact = sum(_binomial(w, s) for s in range(1, min(w, e + 1) + 1))
        got = _zx.pp_terms(w, e)
        assert got == exact if exact <= _zx.MAX_TERMS else got > _zx.MAX_TERMS, (w, e)


def _binomial(n, k):
    import math

    return math.comb(n, k)


def test_the_order_of_the_tests_of_a_step(monkeypatch):
    """40.4: (A), the limit on T, the work, (B), the effect."""
    # (A) before everything: a step that fails (A) and would be over every limit is `rewrite_step`
    d, vs, (g,) = star(60, (F(0), F(1, 2**20)))
    lone = d._new()
    d.budget = d.work
    assert both(d.copy(), ["pp", [entry(g, 0), entry(lone, 0)]]) == "rewrite_step"
    # T over its limit: `resource_limit`, and nothing is charged
    work = d.work
    after = d.copy()
    assert both(after, ["pp", [entry(g, 0)]]) == "resource_limit" and after.work == work
    assert _zx.pp_terms(60, 20) > _zx.MAX_TERMS
    # the work over the budget, with a polynomial that is not kept: `resource_limit`, charged
    d, vs, (g,) = star(8, (F(0), F(1, 4)))
    terms = 8 + 28 + 56
    d.budget = d.work + 1 + 9 + terms - 1
    after = d.copy()
    assert both(after, ["pp", [entry(g, 0)]]) == "resource_limit" and after.work == d.work + 1 + 9 + terms
    # within the budget: (B) fails, `rewrite_step`, and the work is charged all the same
    d.budget += 1
    after = d.copy()
    assert both(after, ["pp", [entry(g, 0)]]) == "rewrite_step" and after.work == d.work + 1 + 9 + terms
    assert after.phase == d.phase
    # the limit on T is one number for the step: two entries that are within it one by one
    monkeypatch.setattr(_zx, "MAX_TERMS", 2 * terms - 1)
    monkeypatch.setattr(zxspec, "MAX_TERMS", 2 * terms - 1)
    d, vs, (g1, g2) = star(8, (F(0), F(1, 4)), extra=1)
    assert both(d.copy(), ["pp", [entry(g1, 0)]]) == "rewrite_step"
    assert both(d.copy(), ["pp", [entry(g1, 0), entry(g2, 0)]]) == "resource_limit"
    assert both(d.copy(), ["pp", [entry(g1, F(1, 2)), entry(g2, 0)]]) == "resource_limit"
    monkeypatch.setattr(_zx, "MAX_TERMS", 2 * terms)
    monkeypatch.setattr(zxspec, "MAX_TERMS", 2 * terms)
    assert both(d.copy(), ["pp", [entry(g1, F(1, 2)), entry(g2, 0)]]) is None  # (pi/4 - pi/4 on one set)


def test_a_hostile_step_is_refused_before_it_costs_anything():
    """42: the sets of a step are not formed before they are counted and charged. A hub with 3000
    neighbours and a difference with denominator 2^29 would have about 10^72 sets."""
    d, vs, (g,) = star(3000, (F(0), F(1, 2**29)))
    started = time.perf_counter()
    work = d.work
    with pytest.raises(_zx.Over):
        d.apply(["pp", [entry(g, 0)]])
    assert d.work == work and time.perf_counter() - started < 0.5
    mirror = spec_copy(d)
    with pytest.raises(zxspec.Unsupported, match="resource_limit"):
        zxspec.apply(mirror, ["pp", [entry(g, 0)]])
    # just within the limit the step is decided, in a time that the work accounts for
    d, vs, (g,) = star(293, (F(0), F(1, 4)))  # 293 + C(293, 2) + C(293, 3) = 4 192 537 sets
    assert _zx.pp_terms(293, 2) == 4192537 <= _zx.MAX_TERMS < _zx.pp_terms(294, 2)
    started = time.perf_counter()
    with pytest.raises(_zx.BadStep):
        d.apply(["pp", [entry(g, 0)]])
    assert d.work == 1 + 294 + 4192537 and time.perf_counter() - started < 30
    d, vs, (g,) = star(294, (F(0), F(1, 4)))
    with pytest.raises(_zx.Over):
        d.apply(["pp", [entry(g, 0)]])
    assert d.work == 0
    # a step of that size that holds: two gadgets on 232 spiders whose phases cancel
    d, vs, leaves = star(232, (F(0), F(1, 4)), extra=1)
    d.phase[leaves[1]] = (F(0), F(7, 4))
    started = time.perf_counter()
    d.apply(["pp", [entry(g, 0) for g in leaves]])
    assert d.work == 1 + 2 * 233 + 2 * 2081388 == 4163243 and time.perf_counter() - started < 30
    assert d.phase[leaves[0]] == d.phase[leaves[1]] == _zx.ZERO
    # many entries with nothing to sum: the work is the degrees
    d.work = 0
    d, vs, leaves = star(50, (F(0), F(1, 4)), extra=199)
    d.apply(["pp", [entry(g, F(1, 4)) for g in leaves]])
    assert d.work == 1 + 200 * 51


def test_reports_of_a_replay_that_stops_at_a_pp_step(monkeypatch):
    """41: the index of the step, and the work with or without its charge."""
    def report(steps, **limits):
        result = _zxcheck.check(handmade(3, CCP, [], steps, version="1.3"), **limits)
        return result.status, result.reason, result.report.get("failed_step"), result.report.get("work")

    assert report(CCP_STEPS) == ("valid", None, None, 96)
    wrong = copy.deepcopy(CCP_STEPS)
    wrong[3][1][4] = [18, 1, 1]
    assert report(wrong) == ("invalid", "rewrite_step", 3, 29 + 1 + 19 + 17)  # (B): charged
    assert spec_result(handmade(3, CCP, [], wrong, version="1.3")) == ("invalid", "rewrite_step", 66)
    wrong = copy.deepcopy(CCP_STEPS)
    wrong[3][1][0] = [8, 0, 0]
    assert report(wrong) == ("invalid", "rewrite_step", 3, 29)  # (A): not charged
    assert report(CCP_STEPS, budget=66) == ("unsupported", "resource_limit", 3, 67)
    assert report(CCP_STEPS, budget=67)[:3] == ("unsupported", "resource_limit", 4)
    assert report(CCP_STEPS, budget=96)[0] == "valid"
    monkeypatch.setattr(_zx, "MAX_TERMS", 17)
    assert report(CCP_STEPS) == ("unsupported", "resource_limit", 3, 29)  # T = 18: not charged
    monkeypatch.setattr(_zx, "MAX_TERMS", 18)
    assert report(CCP_STEPS)[0] == "valid"


# --------------------------------------------------------------------------- the examples


def _examples(directory):
    return sorted((EXAMPLES / directory).glob("*.json")) if directory else sorted(EXAMPLES.glob("*.json"))


def test_examples_regenerate_byte_for_byte(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("qucert_examples_13", EXAMPLES / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    written = module.generate(tmp_path)
    committed = sorted(EXAMPLES.rglob("*.json"))
    assert sorted(p.relative_to(tmp_path) for p in written) == [p.relative_to(EXAMPLES) for p in committed]
    assert len(committed) == 1 + 11 + 3 + 3
    for path in committed:
        assert (tmp_path / path.relative_to(EXAMPLES)).read_bytes() == path.read_bytes(), (
            f"{path.name} differs from what the generator writes now; run python docs/examples/v1.3/generate.py")


@pytest.mark.parametrize("path", _examples("") + _examples("emitted"), ids=lambda p: p.name)
def test_valid_examples_are_proven(path):
    certificate = json.loads(path.read_text(encoding="utf-8"))
    assert certificate["qucert_version"] == "1.3" and "zx-pp" in certificate["requires"]
    result = assert_valid(certificate)
    assert _zxcheck.check_bytes(path.read_bytes()).status == "valid"
    a, b = certificate["circuits"]["a"], certificate["circuits"]["b"]
    assert zxref.proportional(Operator(_cert11.to_qiskit(a["num_qubits"], a["gates"])).data,
                              Operator(_cert11.to_qiskit(b["num_qubits"], b["gates"])).data) is not None
    steps = certificate["evidence"]["steps"]
    # none of them has a derivation with the seven rules: the search of 1.2 finds none
    assert _zxprove.prove(a["num_qubits"], a["gates"], b["gates"], pp=False)[0] is None or path.parent.name != "emitted"
    if path.parent.name == "emitted":
        for circuit in certificate["circuits"].values():
            stem = circuit["source"]["name"]
            assert (EXAMPLES / "emitted" / "sources" / stem).read_text(encoding="utf-8") == circuit["source"]["text"]
        numbers = {"c3x-c3x-equiv-pass": (35, 427), "c3z-other-target-equiv-pass": (35, 431),
                   "grover5-diffusion-equiv-pass": (78, 1349)}[path.stem]  # the numbers of section 44
        assert (len(steps), result.report["work"]) == numbers
    else:
        assert result.report["work"] == 96 and steps == CCP_STEPS  # section 44
    was = older(certificate)
    if was is not None:
        assert was == ("unsupported", "feature")


def test_the_example_of_the_text_step_by_step():
    """Section 44: the diagram, the work of each step, the table of the pp step."""
    d = _zx.translate(3, CCP)
    assert d.work == 26 and d.next == 17
    half, back = (F(0), F(1, 2)), (F(0), F(3, 2))
    assert d.phase == {6: half, 7: half, 8: _zx.ZERO, 9: back, 10: half, 11: _zx.ZERO, 12: back, 13: _zx.ZERO,
                       14: back, 15: _zx.ZERO, 16: half}
    assert d.adj[8] == {6, 7, 9} and d.adj[11] == {6, 10, 12} and d.adj[13] == {7, 10, 14}
    assert d.adj[15] == {6, 7, 10, 16}
    works = []
    start = zxref.matrix(d)
    assert zxref.proportional(start, np.eye(8)) is not None
    for step in CCP_STEPS:
        before = d.work
        assert both(d, step) is None
        works.append(d.work - before)
        # every step keeps the map up to a factor, and the pp step keeps it exactly
        now = zxref.matrix(d)
        assert zxref.proportional(now, start) is not None
        if step[0] == "pp":
            assert np.allclose(now, previous, atol=1e-9)
        previous = now
    assert works == [1, 1, 1, 38, 4, 4, 4, 5, 3, 3, 3, 1, 1, 1] and d.work == 96 and d.is_identity()
    # the claim has a derivation in 1.2 as well, and that is what the search writes
    steps, _ = _zxprove.prove(3, CCP, [])
    assert steps is not None and not any(step[0] == "pp" for step in steps)


@pytest.mark.parametrize("path", _examples("invalid") + _examples("unsupported"), ids=lambda p: p.name)
def test_examples_that_must_be_rejected(path):
    certificate = json.loads(path.read_text(encoding="utf-8"))
    status, code = certificate["context"]["description"].split()[-2:]
    assert status == path.parent.name
    result = _zxcheck.check_bytes(path.read_bytes())
    assert (result.status, result.reason) == (status, code), result.message
    if code in ("rewrite_step", "rewrite_rule") or path.stem in ("pp-unsorted", "pp-not-lowest-terms",
                                                                  "pp-phase-out-of-range"):
        assert spec_result(certificate)[:2] == (status, code)
    was = older(certificate)
    if path.stem == "number-and-unknown-rule":  # sections 16.1 and 46: refused when the file is read
        assert "work" not in result.report and _zxcheck.check(certificate).reason == "malformed"
        if qucert is not None:  # a checker of any version
            assert (qucert.check(path.read_bytes()).status, qucert.check(path.read_bytes()).reason) == (status, code)
            assert "work" not in qucert.check(path.read_bytes()).report
    elif was is not None:  # section 44: what a checker for 1.2 answers
        assert was == ("unsupported", "feature" if "zx-pp" in certificate["requires"] else "rewrite_rule")
    if path.stem in ("pp-cz-vs-identity", "pp-t-vs-identity"):  # these claims are false
        a, b = certificate["circuits"]["a"], certificate["circuits"]["b"]
        assert zxref.proportional(Operator(_cert11.to_qiskit(a["num_qubits"], a["gates"])).data,
                                  Operator(_cert11.to_qiskit(b["num_qubits"], b["gates"])).data) is None
        assert _zxprove.prove(a["num_qubits"], a["gates"], b["gates"])[0] is None


def test_the_step_that_would_make_the_number_zero():
    """``invalid/pp-two-hubs-joined.json``: without (A) a derivation could pass through a diagram whose map
    is zero and end in the identity diagram."""
    certificate = json.loads((EXAMPLES / "invalid" / "pp-two-hubs-joined.json").read_text(encoding="utf-8"))
    gates, steps = certificate["circuits"]["a"]["gates"], certificate["evidence"]["steps"]
    d = _zx.translate(1, _zx.composed(gates, gates))
    for step in steps[:5]:
        d.apply(step)
    assert d.adj[6] == {8} and d.adj[8] == {6} and d.phase[6] == d.phase[8] == _zx.ZERO
    assert steps[5] == ["pp", [[6, 1, 1], [8, 3, 1]]] and steps[6] == ["pp", [[6, 0, 0], [8, 0, 0]]]
    for step in steps[5:7]:
        with pytest.raises(_zx.BadStep):
            d.copy().apply(step)
    before = zxref.matrix(d)
    assert zxref.proportional(before, np.eye(2)) is not None
    d.phase[6], d.phase[8] = (F(0), F(1, 2)), (F(0), F(3, 2))  # what the first step asks for
    assert np.linalg.norm(zxref.matrix(d)) < 1e-12  # the zero map
    d.phase[6], d.phase[8] = _zx.ZERO, _zx.ZERO  # and the second
    for step in steps[7:]:
        d.apply(step)
    assert d.is_identity()
    # one of the two alone is an instance of the rule, and the pair keeps its value
    d = _zx.translate(1, _zx.composed(gates, gates))
    for step in steps[:5] + [["pp", [[6, 1, 1]]]]:
        d.apply(step)
    assert np.allclose(zxref.matrix(d), before)
    with pytest.raises(_zx.BadStep):
        d.apply(["pp", [[8, 3, 1]]])  # (its hub 6 has a phase now)


# --------------------------------------------------------------------------- the search


def controlled(gate, controls, state=None):
    n = gate.num_qubits + controls
    qc = QuantumCircuit(n)
    if controls:
        qubits = list(range(gate.num_qubits, n)) + list(range(gate.num_qubits))
        qc.append(gate.control(controls, ctrl_state=state, annotated=False), qubits)
    else:
        qc.append(gate, list(range(n)))
    return qc


def lowered(qc):
    return _cert11.lowered(qc, "circuit")


CLOSED = [("x", 3), ("x", 4), ("x", 5), ("y", 3), ("y", 4), ("z", 3), ("z", 5), ("h", 3), ("h", 4), ("h", 5),
          ("swap", 2), ("swap", 3), ("swap", 4), ("iswap", 2), ("iswap", 3), ("iswap", 4)]


@pytest.mark.parametrize("name,controls", CLOSED)
def test_a_gate_against_itself_that_1_2_does_not_prove(name, controls):
    """Section 37 names these as having no derivation with seven rules; with `pp` each has one (43)."""
    targets = 2 if name in ("swap", "iswap") else 1
    n = targets + controls
    gates = [{"g": name, "q": list(range(targets)),  # (an open control now and then)
              "c": [[w, 0 if controls % 2 == 0 and w == targets else 1] for w in range(targets, n)]}]
    assert _zxprove.prove(n, gates, gates, pp=False)[0] is None
    steps, info = _zxprove.prove(n, gates, gates)
    assert steps is not None and 1 <= sum(1 for step in steps if step[0] == "pp") <= 2
    certificate = handmade(n, gates, gates, steps, version="1.3")
    result = assert_valid(certificate)
    assert result.report["work"] == info["work"] <= 2**15
    assert answer(handmade(n, gates, gates, steps, version="1.2")) == ("unsupported", "rewrite_rule")
    if n == 4 and name != "iswap":  # every diagram of the derivation is the same map up to a factor, exactly after `pp`
        d = _zx.translate(n, _zx.composed(gates, gates))
        previous = zxref.matrix(d)
        assert zxref.proportional(previous, np.eye(16)) is not None
        for step in steps:
            d.apply(step)
            now = zxref.matrix(d)
            if step[0] == "pp":
                assert np.allclose(now, previous, atol=1e-9)
            else:
                assert zxref.proportional(now, previous) is not None
            previous = now
        assert d.is_identity()
    # tampering with the pp step: another phase for one leaf, or a leaf left out
    index = next(i for i, step in enumerate(steps) if step[0] == "pp")
    rng = random.Random(controls)
    for _ in range(6):
        changed = copy.deepcopy(steps)
        entries = changed[index][1]
        position = rng.randrange(len(entries))
        if rng.random() < 0.5:
            g, m, k = entries[position]
            entries[position] = entry(g, F(m, 2**k) + rng.choice([F(1), F(1, 2), F(1, 4), F(1, 16), F(1, 2**29)]))
        else:
            del entries[position]
        status, code, _ = spec_result(handmade(n, gates, gates, changed, version="1.3"))
        assert (status, code) == ("invalid", "rewrite_step")
        result = _zxcheck.check(handmade(n, gates, gates, changed, version="1.3"))
        assert (result.status, result.reason, result.report["failed_step"]) == ("invalid", "rewrite_step", index)


def test_the_vocabulary_against_itself():
    """Every gate with every number of controls that the gate set has, against itself: a derivation, of
    version 1.2 where the seven rules find one."""
    names = {"x": (1, 0), "y": (1, 0), "z": (1, 0), "h": (1, 0), "s": (1, 0), "t": (1, 0), "sx": (1, 0),
             "p": (1, 1), "rz": (1, 1), "rx": (1, 1), "ry": (1, 1), "u": (1, 3), "r": (1, 2), "swap": (2, 0),
             "iswap": (2, 0), "rzz": (2, 1), "gphase": (0, 1)}
    total = with_pp = 0
    for name, (targets, angles) in names.items():
        for radians in ((False, True) if angles else (False,)):
            for controls in range(0, 6):
                if controls + {"gphase": 0, "swap": 2, "iswap": 2}.get(name, 1) > _zx.MAX_FACTORS:
                    continue
                for opened in ((False, True) if controls else (False,)):
                    gate = {"g": name, "q": list(range(targets))}
                    if controls:
                        gate["c"] = [[w, 0 if opened and i % 2 == 0 else 1]
                                     for i, w in enumerate(range(targets, targets + controls))]
                    if angles:
                        gate["a"] = [{"rad": [3, 8]} if radians else [1, 3]] * angles
                    n = max(targets + controls, 1)
                    steps, info = _zxprove.prove(n, [gate], [gate])
                    assert steps is not None, (gate, info)
                    total += 1
                    used = any(step[0] == "pp" for step in steps)
                    with_pp += used
                    assert used == (_zxprove.prove(n, [gate], [gate], pp=False)[0] is None)
    assert total == 271 and with_pp == 36


def test_a_1_2_derivation_is_what_it_was():
    """43: the search with the seven rules comes first, and what it finds is not touched."""
    rng = random.Random(43)
    for _ in range(12):
        n = rng.randint(2, 6)
        a = QuantumCircuit(n)
        for _ in range(rng.randint(5, 40)):
            r = rng.random()
            q = rng.randrange(n)
            if r < 0.3:
                getattr(a, rng.choice(["t", "tdg", "s", "h"]))(q)
            elif r < 0.5:
                a.h(q)
            elif r < 0.8:
                a.cx(q, (q + 1) % n)
            else:
                a.ccx(q, (q + 1) % n, (q + 2) % n) if n > 2 else a.cz(0, 1)
        b = a.decompose()
        (_, ga), (_, gb) = lowered(a), lowered(b)
        old, _ = _zxprove.prove(n, ga, gb, pp=False)
        new, _ = _zxprove.prove(n, ga, gb)
        if old is not None:
            assert new == old
    a = QuantumCircuit(3)
    a.ccx(0, 1, 2)
    result = qassert.equiv(a, a.decompose(), engine="zx", certificate=True)
    assert result.certificate["qucert_version"] == "1.2"
    assert result.certificate["requires"] == ["source-text", "zx-rewrite"]
    assert result.details["proof"]["format"] == "qucert 1.2"


def diagonal(rng, n, gates):
    """A circuit of diagonal gates with controls: its phase polynomial is not zero in general."""
    qc = QuantumCircuit(n)
    for _ in range(gates):
        k = rng.randint(1, min(4, n))
        qubits = rng.sample(range(n), k)
        angle = rng.choice([np.pi, np.pi / 2, np.pi / 4, -np.pi / 4, 2 * np.pi, np.pi / 8])
        if k == 1:
            qc.p(angle, qubits[0])
        else:
            qc.append(PhaseGate(angle).control(k - 1, annotated=False), qubits)
    return qc


def test_false_claims_are_never_proven():
    """The search with `pp` on pairs of circuits that differ, some of them by one phase in a nest: no
    derivation; and whatever it proves is true (numpy)."""
    rng = random.Random(1300)
    proven = refused = 0
    for trial in range(60):
        n = rng.randint(3, 6)
        a = diagonal(rng, n, rng.randint(2, 6))
        b = QuantumCircuit(n)
        instructions = list(a.data)
        rng.shuffle(instructions)  # (diagonal gates commute; the targets and controls of each are permuted)
        for instruction in instructions:
            qubits = [a.find_bit(q).index for q in instruction.qubits]
            rng.shuffle(qubits)
            b.append(instruction.operation, qubits)
        kind = rng.choice(["same", "same", "extra", "angle", "wire"])
        if kind == "extra":
            b.append(PhaseGate(rng.choice([np.pi, np.pi / 4])).control(n - 1, annotated=False), list(range(n)))
        elif kind == "angle":
            b.p(rng.choice([np.pi / 4, np.pi / 2, np.pi, np.pi / 16]), rng.randrange(n))
        elif kind == "wire":
            b.cz(0, 1) if rng.random() < 0.5 else b.append(ZGate().control(2, annotated=False), [0, 1, 2])
        truth = zxref.proportional(Operator(a).data, Operator(b).data) is not None
        (_, ga), (_, gb) = lowered(a), lowered(b)
        steps, info = _zxprove.prove(n, ga, gb)
        if steps is None:
            refused += 1
            assert not truth or kind != "same", (kind, info)  # (the equal ones are all proven)
            continue
        assert truth, (trial, kind)
        proven += 1
        assert_valid(handmade(n, ga, gb, steps, version="1.3" if any(s[0] == "pp" for s in steps) else "1.2"))
    assert proven >= 15 and refused >= 15, (proven, refused)
    # one phase of a nest: c3x against c3x followed by t on a control, by a cz, by a c3z
    base = controlled(XGate(), 3)
    for change in ("t", "cz", "ccz", "c3z", "tdg-t"):
        b = base.copy()
        if change == "t":
            b.t(1)
        elif change == "cz":
            b.cz(1, 2)
        elif change == "ccz":
            b.append(ZGate().control(2, annotated=False), [1, 2, 3])
        elif change == "c3z":
            b.append(ZGate().control(3, annotated=False), [0, 1, 2, 3])
        else:
            b.tdg(2)
            b.t(2)
        (n, ga), (_, gb) = lowered(base), lowered(b)
        steps, _ = _zxprove.prove(n, ga, gb)
        equal = zxref.proportional(Operator(base).data, Operator(b).data) is not None
        assert (steps is not None) == (change == "tdg-t") == equal


def test_the_engine_writes_version_1_3_only_for_a_derivation_with_pp(tmp_path):
    a = controlled(XGate(), 3)
    result = qassert.equiv(a, a, engine="zx", certificate=tmp_path / "proof.json")
    assert result.verdict == "pass" and result.confidence == "proven"
    certificate = result.certificate
    assert certificate["qucert_version"] == "1.3" and certificate["requires"] == ["source-text", "zx-pp", "zx-rewrite"]
    assert result.details["proof"]["format"] == "qucert 1.3" and result.details["certificate"]["version"] == "1.3"
    assert json.loads((tmp_path / "proof.json").read_text(encoding="utf-8")) == certificate
    assert_valid(certificate)
    lines = (tmp_path / "proof.json").read_text(encoding="utf-8").splitlines()
    assert sum(1 for line in lines if line.strip().startswith('["pp"')) == 1  # one step per line
    # in `auto` the engine is the last resort as before, within its work limit (35, 43)
    b = controlled(ZGate(), 4)
    c = QuantumCircuit(5)
    c.h(0)
    c.append(XGate().control(4, annotated=False), [1, 2, 3, 4, 0])
    c.h(0)
    result = qassert.equiv(b, c, engine="zx", certificate=True)
    assert result.verdict == "pass" and result.certificate["qucert_version"] == "1.3"
    assert result.details["proof"]["work"] < 2**23


def test_the_search_with_pp_keeps_within_its_limits():
    """A claim that the search does not prove costs little more with `pp` than without, and the work limit
    holds for it."""
    gate = {"g": "x", "q": [0], "c": [[w, 1] for w in range(1, 6)]}
    for budget in (500, 2000, 2500):
        steps, info = _zxprove.prove(6, [gate], [gate], budget=budget)
        assert steps is None and ("work limit" in info["reason"] or "above" in info["reason"]), info
    # (the last of these stops where the `pp` step would begin, without solving for it)
    steps, info = _zxprove.prove(6, [gate], [gate], budget=2**23)
    assert steps is not None and info["work"] < 3000


# --------------------------------------------------------------------------- the clarifications of section 46


def test_a_step_is_a_json_array_for_the_feature_and_for_the_replay_alike():
    """One predicate for "a step": a list. A value held in memory whose `pp` step is a tuple is not a JSON
    array for `requires` (39.1), so it must not be one for the replay either: such a certificate replayed the
    rule `pp` without the feature `zx-pp`."""
    both = ["zx-pp", "zx-rewrite"]
    as_tuple = [tuple(step) if step[0] == "pp" else step for step in copy.deepcopy(CCP_STEPS)]
    entries = copy.deepcopy(CCP_STEPS)
    entries[3][1] = tuple(entries[3][1])
    entry_tuples = copy.deepcopy(CCP_STEPS)
    entry_tuples[3][1] = [tuple(e) for e in entry_tuples[3][1]]
    unfused = [("unfuse", 6, [], 1)] + copy.deepcopy(CCP_STEPS[1:])
    moved = [["unfuse", 6, (), 1]] + copy.deepcopy(CCP_STEPS[1:])
    assert _zxcheck.check(handmade(3, CCP, [], copy.deepcopy(CCP_STEPS), version="1.3", requires=both)).status == "valid"
    for steps in (as_tuple, entries, entry_tuples, unfused, moved):
        for requires in (both, ["zx-rewrite"]):
            certificate = handmade(3, CCP, [], steps, version="1.3", requires=requires)
            result = _zxcheck.check(certificate)
            assert (result.status, result.reason) == ("invalid", "malformed"), (steps[0], steps[3], requires)
        with pytest.raises(_zx.Malformed):
            _zx.check_steps(steps)
    assert not _zx.uses_pp({"type": "zx-rewrite", "steps": [("pp", [])]})
    assert not _zx.uses_pp({"type": "zx-rewrite", "steps": (["pp", []],)})
    d = _zx.translate(3, _zx.composed(CCP, []))
    for step in CCP_STEPS[:3]:
        d.apply(step)
    with pytest.raises(_zx.Malformed):
        d.apply(tuple(CCP_STEPS[3]))
    d.apply(CCP_STEPS[3])


def _with(certificate, change):
    certificate = copy.deepcopy(certificate)
    change(certificate)
    certificate.pop("sha256", None)
    try:
        certificate["sha256"] = fmt.sha256(certificate)
    except (TypeError, ValueError, OverflowError):  # a value that has no canonical form: any hash will do
        certificate["sha256"] = "0" * 64
    return certificate


def test_the_number_rule_is_decided_with_the_reading_of_the_file():
    """Section 46 (2, 10, 16.1): a JSON number that is not an integer below 2^53 in magnitude, anywhere in the
    file, is `malformed` before the version, an unknown member, an unknown feature or an unknown rule is
    looked at; the report of such a file has no `work`. The independent checker has always read it so."""
    base = handmade(3, CCP, [], copy.deepcopy(CCP_STEPS), version="1.3", requires=["zx-pp", "zx-rewrite"])
    assert answer(base) == ("valid", None)

    def big(c):
        c["evidence"]["steps"][3][1][-1][0] = 2**53

    def real(c):
        c["evidence"]["steps"][3][1][0][1] = 1.0

    others = {
        "alone": lambda c: None,
        "version 2.0": lambda c: c.update(qucert_version="2.0", requires=["zx-rewrite"]),
        "unknown member": lambda c: c.update(zz=1),
        "unknown feature": lambda c: c.update(requires=["zx-pp", "zx-rewrite", "zz-later"]),
        "zx-pp in 1.2": lambda c: c.update(qucert_version="1.2"),
        "unknown rule": lambda c: c["evidence"]["steps"].append(["supp", 1]),
        "unknown evidence member": lambda c: c["evidence"].update(more=1),
        "in context": lambda c: (c["evidence"]["steps"][3][1].__setitem__(-1, [22, 0, 0]),
                                 c["evidence"]["steps"][3][1][0].__setitem__(1, 0),
                                 c.setdefault("context", {}).update(n=[-(2**53)])),
    }
    without = {"alone": ("invalid", "rewrite_step"), "version 2.0": ("unsupported", "version"),
               "unknown member": ("unsupported", "unknown_member"), "unknown feature": ("unsupported", "feature"),
               "zx-pp in 1.2": ("unsupported", "feature"), "unknown rule": ("unsupported", "rewrite_rule"),
               "unknown evidence member": ("unsupported", "unknown_member")}
    for name, other in others.items():
        for number in (big, real):
            def change(c, number=number, other=other):
                number(c)
                other(c)

            certificate = _with(base, change)
            for result in (_zxcheck.check(certificate),
                           _zxcheck.check_bytes(json.dumps(certificate).encode("utf-8"))):
                assert (result.status, result.reason) == ("invalid", "malformed"), name
                assert "work" not in result.report and "failed_step" not in result.report, name
            if qucert is not None:
                report = qucert.check(certificate)
                assert (report.status, report.reason) == ("invalid", "malformed"), name
                assert "work" not in report.report, name
        if name in without:  # the other fault alone is answered as before (2^53 - 1 is a JSON number)
            def only(c, other=other):
                c["evidence"]["steps"][3][1][-1][0] = 2**53 - 1
                other(c)

            assert answer(_with(base, only)) == without[name], name
    # a key that is not ASCII is of the same reading, in `context` too; a string may hold anything
    assert answer(_with(base, lambda c: c.setdefault("context", {}).update({"clé": 1}))) == ("invalid", "malformed")
    assert answer(_with(base, lambda c: c.setdefault("context", {}).update({"key": "clé"}))) == ("valid", None)


def test_the_independent_checker_decided_the_certificates_with_pp():
    """(Last: the counter of ``assert_valid``.) With ``QASSERT_REQUIRE_QUCERT_1_3=1`` (the CI job that installs
    ``qucert``) the certificates with a `pp` step that this module built must have been decided, as `valid`,
    by the independent checker: an installed checker that does not read version 1.3 answers `unsupported`
    for them and counts for nothing."""
    if os.environ.get("QASSERT_REQUIRE_QUCERT_1_3") == "1":
        assert qucert is not None, "QASSERT_REQUIRE_QUCERT_1_3 is set but the package qucert cannot be imported"
        assert hasattr(qucert.Limits(), "max_zx_pp_terms"), "this qucert does not have the limit of section 42"
        assert CHECKED.get("qucert-pp", 0) >= 20, CHECKED
