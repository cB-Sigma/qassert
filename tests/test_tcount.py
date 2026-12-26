"""T-count, T-depth and the non-Clifford counts of `cost` (qassert.core._tcount)."""

import math
import random

import pytest
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Gate, Parameter
from qiskit.circuit.library import UnitaryGate

from qassert.core import _tcount
from qassert.core.cost import cost

PI = math.pi


def counts(qc):
    return _tcount.analyse(qc)


def one(build, n=1):
    qc = QuantumCircuit(n)
    build(qc)
    return counts(qc)


# ---------------------------------------------------------------- leaves


@pytest.mark.parametrize("name", ["id", "x", "y", "z", "h", "s", "sdg", "sx", "sxdg"])
def test_single_qubit_cliffords_cost_nothing(name):
    c = one(lambda qc: getattr(qc, name)(0))
    assert (c["t_count"], c["t_depth"], c["rotation_count"], c["clifford_gates"]) == (0, 0, 0, 1)
    assert c["clifford_plus_t"] is True


@pytest.mark.parametrize("name", ["cx", "cy", "cz", "swap", "iswap", "ecr", "dcx"])
def test_two_qubit_cliffords_cost_nothing(name):
    c = one(lambda qc: getattr(qc, name)(0, 1), 2)
    assert (c["t_count"], c["rotation_count"], c["non_clifford_gates"]) == (0, 0, 0)


def test_t_and_tdg():
    c = one(lambda qc: (qc.t(0), qc.tdg(0), qc.t(0)))
    assert (c["t_count"], c["t_depth"]) == (3, 3)


@pytest.mark.parametrize("gate", ["p", "rz", "rx", "ry"])
@pytest.mark.parametrize("m", range(-9, 10))
def test_rotations_on_the_quarter_grid(gate, m):
    c = one(lambda qc: getattr(qc, gate)(m * PI / 4, 0))
    assert c["t_count"] == (1 if m % 2 else 0)
    assert c["rotation_count"] == 0 and c["clifford_plus_t"] is True


@pytest.mark.parametrize("gate", ["rzz", "rxx", "ryy", "rzx"])
def test_two_qubit_rotations(gate):
    assert one(lambda qc: getattr(qc, gate)(PI / 2, 0, 1), 2)["t_count"] == 0
    c = one(lambda qc: getattr(qc, gate)(3 * PI / 4, 0, 1), 2)
    assert (c["t_count"], c["t_depth"], c["rotation_count"]) == (1, 1, 0)
    c = one(lambda qc: getattr(qc, gate)(0.3, 0, 1), 2)
    assert (c["t_count"], c["rotation_count"], c["clifford_plus_t"]) == (0, 1, False)


@pytest.mark.parametrize("angle", [PI / 8, 0.1, 1.0, PI / 3, PI / 4 + 1e-9, 1e-300, PI / 16])
def test_other_angles_are_rotations_never_t(angle):
    c = one(lambda qc: qc.rz(angle, 0))
    assert c["t_count"] == 0 and c["rotation_count"] == 1
    assert c["clifford_plus_t"] is False and c["non_clifford_depth"] == 1 and c["t_depth"] == 0


def test_angle_rule_is_the_exact_one_not_a_tolerance():
    # a few units in the last place away is still pi/4; 1e-12 away is not
    near = math.nextafter(math.nextafter(PI / 4, 1), 1)
    assert one(lambda qc: qc.rz(near, 0))["t_count"] == 1
    assert one(lambda qc: qc.rz(PI / 4 + 1e-12, 0))["t_count"] == 0
    assert one(lambda qc: qc.rz(PI / 4 + 1e-12, 0))["rotation_count"] == 1
    # an integer number of radians is never a multiple of pi
    assert one(lambda qc: qc.rz(1, 0))["rotation_count"] == 1
    assert one(lambda qc: qc.rz(0, 0))["clifford_gates"] == 1


def test_u_gates():
    assert one(lambda qc: qc.u(PI / 2, PI / 2, PI, 0))["t_count"] == 0
    assert one(lambda qc: qc.u(PI / 4, PI / 4, PI / 4, 0))["t_count"] == 3
    assert one(lambda qc: qc.u(PI / 4, 0, 0, 0))["t_count"] == 1
    # theta = 0: a single rotation by phi + lam
    assert one(lambda qc: qc.u(0, PI / 4, -PI / 4, 0))["t_count"] == 0
    assert one(lambda qc: qc.u(0, PI / 4, PI / 2, 0))["t_count"] == 1
    c = one(lambda qc: qc.u(0, PI / 8, PI / 8, 0))  # = p(pi/4): the sum is what counts
    assert (c["t_count"], c["rotation_count"]) == (1, 0)
    c = one(lambda qc: qc.u(0, PI / 8, PI / 16, 0))
    assert (c["t_count"], c["rotation_count"]) == (0, 1)
    c = one(lambda qc: qc.u(0, 0.3, -0.3, 0))
    assert (c["t_count"], c["rotation_count"]) == (0, 0)
    # theta = pi: a single rotation by phi - lam
    assert one(lambda qc: qc.u(PI, PI / 4, PI / 4, 0))["t_count"] == 0
    assert one(lambda qc: qc.u(PI, PI / 4, 0, 0))["t_count"] == 1
    assert one(lambda qc: qc.u(0.3, 0.2, 0.1, 0))["rotation_count"] == 3
    from qiskit.circuit.library import U2Gate

    c = one(lambda qc: qc.append(U2Gate(PI / 4, 0.1), [0]))
    assert (c["t_count"], c["rotation_count"]) == (1, 1)


def test_measure_reset_barrier_do_not_count():
    qc = QuantumCircuit(2, 2)
    qc.t(0)
    qc.barrier()
    qc.measure(0, 0)
    qc.reset(0)
    qc.t(0)
    qc.delay(10, 1)
    qc.measure_all()
    c = counts(qc)
    assert (c["t_count"], c["t_depth"], c["clifford_gates"], c["unknown_gates"]) == (2, 2, 0, 0)


# ---------------------------------------------------------------- definitions


@pytest.mark.parametrize("name,qubits,expected", [
    ("ccx", 3, 7), ("ccz", 3, 7), ("cswap", 3, 7), ("cs", 2, 3), ("csdg", 2, 3), ("csx", 2, 3), ("ch", 2, 2),
])
def test_standard_decompositions(name, qubits, expected):
    c = one(lambda qc: getattr(qc, name)(*range(qubits)), qubits)
    assert c["t_count"] == expected and c["rotation_count"] == 0 and c["clifford_plus_t"] is True
    assert c["by_gate"][name]["t_count"] == expected and c["by_gate"][name]["count"] == 1


def test_ccx_matches_its_decomposition():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    flat = qc.decompose()
    assert set(flat.count_ops()) <= {"h", "cx", "t", "tdg"}
    ops = flat.count_ops()
    c = counts(qc)
    assert c["t_count"] == ops["t"] + ops["tdg"] == 7
    assert c["t_depth"] == flat.depth(lambda inst: inst.operation.name in ("t", "tdg"))
    assert counts(flat)["t_depth"] == c["t_depth"]


def test_controlled_rotations():
    assert one(lambda qc: qc.cp(PI / 2, 0, 1), 2)["t_count"] == 3  # = cs
    assert one(lambda qc: qc.crz(PI / 2, 0, 1), 2)["t_count"] == 2
    c = one(lambda qc: qc.cp(PI / 4, 0, 1), 2)  # three rotations by pi/8: not T gates
    assert (c["t_count"], c["rotation_count"], c["clifford_plus_t"]) == (0, 3, False)


def test_user_gate_named_like_a_standard_gate_uses_its_own_definition():
    inner = QuantumCircuit(1, name="t")
    inner.h(0)
    qc = QuantumCircuit(1)
    qc.append(inner.to_gate(), [0])
    c = counts(qc)
    assert (c["t_count"], c["clifford_gates"]) == (0, 1)
    inner = QuantumCircuit(1, name="h")
    inner.t(0)
    inner.t(0)
    qc = QuantumCircuit(1)
    qc.append(inner.to_gate(), [0])
    assert counts(qc)["t_count"] == 2


def test_nested_definitions_and_by_gate():
    block = QuantumCircuit(3, name="block")
    block.ccx(0, 1, 2)
    block.t(0)
    outer = QuantumCircuit(3, name="outer")
    outer.append(block.to_gate(), [0, 1, 2])
    outer.append(block.to_gate(), [2, 1, 0])
    qc = QuantumCircuit(4)
    qc.append(outer.to_gate(), [0, 1, 2])
    qc.append(outer.to_gate(), [1, 2, 3])
    qc.t(3)
    c = counts(qc)
    assert c["t_count"] == 4 * 8 + 1
    assert c["by_gate"] == {
        "outer": {"count": 2, "t_count": 32, "rotation_count": 0, "parameterized_rotation_count": 0,
                  "unknown_gates": 0},
        "t": {"count": 1, "t_count": 1, "rotation_count": 0, "parameterized_rotation_count": 0, "unknown_gates": 0},
    }
    flat = qc.decompose(gates_to_decompose=["outer"]).decompose(gates_to_decompose=["block"])
    flat = flat.decompose(gates_to_decompose=["ccx"])
    assert set(flat.count_ops()) <= {"h", "cx", "t", "tdg"}
    assert c["t_depth"] == flat.depth(lambda inst: inst.operation.name in ("t", "tdg"))


def test_opaque_gate_is_unknown_and_gives_lower_bounds():
    qc = QuantumCircuit(2)
    qc.t(0)
    qc.append(Gate("mystery", 2, []), [0, 1])
    qc.t(1)
    c = counts(qc)
    assert c["t_count"] is None and c["t_depth"] is None
    assert (c["t_count_lower_bound"], c["t_depth_lower_bound"], c["unknown_gates"]) == (2, 1, 1)
    assert c["clifford_plus_t"] is False
    assert c["unknown_examples"][0]["gate"] == "mystery"


def test_control_flow_is_unknown():
    qc = QuantumCircuit(1, 1)
    qc.h(0)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.t(0)
    c = counts(qc)
    assert c["t_count"] is None and c["unknown_gates"] == 1 and c["t_count_lower_bound"] == 0


def test_unitary_gate_goes_through_its_synthesised_definition():
    import numpy as np

    qc = QuantumCircuit(1)
    qc.append(UnitaryGate(np.array([[1, 0], [0, np.exp(0.3j)]])), [0])
    c = counts(qc)
    assert c["t_count"] == 0 and c["rotation_count"] >= 1 and c["clifford_plus_t"] is False


def test_parameterised_rotations_are_counted_apart():
    a = Parameter("a")
    qc = QuantumCircuit(2)
    qc.rz(a, 0)
    qc.crz(a, 0, 1)
    qc.t(1)
    c = counts(qc)
    assert (c["t_count"], c["rotation_count"], c["parameterized_rotation_count"]) == (1, 0, 3)
    assert c["clifford_plus_t"] is False
    bound = counts(qc.assign_parameters({a: PI / 2}))
    assert (bound["t_count"], bound["parameterized_rotation_count"], bound["clifford_plus_t"]) == (3, 0, True)


# ---------------------------------------------------------------- T-depth


def test_t_depth_parallel_and_sequential():
    qc = QuantumCircuit(3)
    for q in range(3):
        qc.t(q)
    assert counts(qc)["t_depth"] == 1
    qc.cx(0, 1)
    qc.t(1)
    assert counts(qc)["t_depth"] == 2
    qc.h(2)  # Clifford gates add no layer
    qc.s(2)
    qc.t(2)
    assert counts(qc)["t_depth"] == 2
    qc.cx(1, 2)  # ... but they order the T gates on the qubits they join
    qc.t(2)
    assert counts(qc)["t_depth"] == 3


def test_t_depth_ignores_rotations_but_non_clifford_depth_does_not():
    qc = QuantumCircuit(1)
    qc.t(0)
    qc.rz(0.3, 0)
    qc.t(0)
    c = counts(qc)
    assert (c["t_depth"], c["non_clifford_depth"]) == (2, 3)


def _random_clifford_t(rng, n, size):
    qc = QuantumCircuit(n)
    for _ in range(size):
        kind = rng.choice(["t", "tdg", "h", "s", "cx", "cz", "x", "swap"])
        if kind in ("cx", "cz", "swap") and n > 1:
            a, b = rng.sample(range(n), 2)
            getattr(qc, kind)(a, b)
        elif kind not in ("cx", "cz", "swap"):
            getattr(qc, kind)(rng.randrange(n))
    return qc


def _longest_t_path(qc):
    """Independent reference: longest path in the DAG, counting T gates (networkx-free dynamic programme)."""
    from qiskit.converters import circuit_to_dag

    dag = circuit_to_dag(qc)
    best = {}
    for node in dag.topological_op_nodes():
        weight = 1 if node.op.name in ("t", "tdg") else 0
        before = [best[p._node_id] for p in dag.predecessors(node) if p._node_id in best]
        best[node._node_id] = weight + max(before, default=0)
    return max(best.values(), default=0)


@pytest.mark.parametrize("seed", range(40))
def test_t_depth_differential(seed):
    rng = random.Random(seed)
    qc = _random_clifford_t(rng, rng.randint(1, 6), rng.randint(0, 60))
    c = counts(qc)
    ops = qc.count_ops()
    assert c["t_count"] == ops.get("t", 0) + ops.get("tdg", 0)
    assert c["t_depth"] == _longest_t_path(qc)
    assert c["t_depth"] == qc.depth(lambda inst: inst.operation.name in ("t", "tdg"))
    assert c["t_depth"] <= c["t_count"] and c["clifford_plus_t"] is True


@pytest.mark.parametrize("seed", range(10))
def test_wrapping_in_gates_does_not_change_the_counts(seed):
    rng = random.Random(100 + seed)
    qc = _random_clifford_t(rng, 4, 40)
    wrapped = QuantumCircuit(4)
    wrapped.append(qc.to_gate(label="w"), range(4))
    a, b = counts(qc), counts(wrapped)
    for key in ("t_count", "t_depth", "clifford_gates", "non_clifford_gates", "rotation_count"):
        assert a[key] == b[key]


# ---------------------------------------------------------------- cost(): metrics and budgets


def toffoli():
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    return qc


def test_cost_reports_t_metrics_and_keeps_old_fields():
    r = cost(toffoli(), backend="all-to-all")
    assert r.verdict == "pass" and r.findings == []
    assert r.metrics["t_count"] == 7 and r.metrics["rotation_count"] == 0
    assert r.metrics["t_depth"] == r.details["t"]["before"]["t_depth"]
    assert r.details["t"]["before"]["clifford_plus_t"] is True
    assert set(r.details["t"]) == {"semantics", "before", "after"}
    assert r.details["before"]["count_ops"] == {"ccx": 1}
    assert "t" not in r.details["before"]
    # the transpiled circuit is analysed the same way (its rz angles are classified exactly)
    after = r.details["t"]["after"]
    assert after["unknown_gates"] == 0 and after["t_count"] is not None


def test_t_budget_pass_fail():
    assert cost(toffoli(), backend="all-to-all", budget={"t_count": 7}).verdict == "pass"
    r = cost(toffoli(), backend="all-to-all", budget={"t_count": 6})
    assert r.verdict == "fail" and r.confidence == "exact"
    assert [f.code for f in r.findings] == ["QA401"]
    assert r.findings[0].data["metric"] == "t_count" and r.findings[0].data["actual"] == 7
    depth = cost(toffoli(), backend="all-to-all").metrics["t_depth"]
    assert cost(toffoli(), backend="all-to-all", budget={"t_depth": depth}).verdict == "pass"
    r = cost(toffoli(), backend="all-to-all", budget={"t_depth": depth - 1})
    assert r.verdict == "fail" and r.findings[0].data["metric"] == "t_depth"


def test_t_budget_is_not_a_pass_for_a_circuit_with_other_rotations():
    qc = toffoli()
    qc.rz(0.1, 0)
    r = cost(qc, backend="all-to-all", budget={"t_count": 100})
    assert r.verdict == "inconclusive" and r.confidence == "none"
    assert [f.code for f in r.findings] == ["QA402"] and r.findings[0].severity == "warning"
    # ... but it is a fail as soon as the T gates alone exceed the budget
    r = cost(qc, backend="all-to-all", budget={"t_count": 6})
    assert r.verdict == "fail" and [f.code for f in r.findings] == ["QA401"]
    assert "at least 7" in r.findings[0].message


def test_t_budget_with_unknown_gate_and_parameters():
    qc = QuantumCircuit(2)
    qc.t(0)
    qc.append(Gate("mystery", 2, []), [0, 1])
    r = cost(qc, optimization_level=0, budget={"t_count": 5})
    assert r.verdict in ("inconclusive", "error")  # (the transpiler may refuse an opaque gate)
    a = Parameter("a")
    qc = QuantumCircuit(1)
    qc.rz(a, 0)
    r = cost(qc, budget={"t_count": 5})
    assert r.verdict == "inconclusive" and r.findings[0].code == "QA402"
    r = cost(qc, budget={"t_count": 5}, bindings={"a": "pi/4"})
    assert r.verdict == "pass" and r.metrics["t_count"] == 1 and r.details["bindings"] == {"a": PI / 4}
    r = cost(qc, budget={"t_count": 0}, bindings=[{"a": "pi/2"}, {"a": "pi/4"}])
    assert r.verdict == "fail" and r.details["aggregate"]["verdicts"] == ["pass", "fail"]


def test_old_and_new_budgets_combine():
    qc = toffoli()
    r = cost(qc, backend="all-to-all", budget={"two_qubit_gates": 0, "t_count": 0})
    assert r.verdict == "fail" and {f.data["metric"] for f in r.findings} == {"two_qubit_gates", "t_count"}
    bad = cost(qc, budget={"t_counts": 1})
    assert bad.verdict == "error" and "t_count" in bad.summary


def test_synthesis_estimate_is_labelled_and_never_a_verdict():
    qc = QuantumCircuit(1)
    qc.t(0)
    qc.rz(0.3, 0)
    r = cost(qc, synthesis_epsilon=1e-10, budget={"t_count": 1000})
    estimate = r.details["t"]["before"]["synthesis_estimate"]
    assert estimate["exact"] is False and "ESTIMATE" in estimate["note"]
    assert estimate["t_per_rotation"] == math.ceil(3 * math.log2(1e10))
    assert estimate["t_count_estimate"] == 1 + estimate["t_per_rotation"]
    assert r.metrics["t_count"] == 1  # the count itself is untouched
    assert r.verdict == "inconclusive"  # an estimate does not decide a budget
    assert "synthesis_estimate" not in cost(qc).details["t"]["before"]
    assert cost(qc, synthesis_epsilon=0).verdict == "error"
    assert cost(qc, synthesis_epsilon=2).verdict == "error"


def test_transpiled_t_count_never_counts_a_rotation_as_t():
    qc = QuantumCircuit(2)
    qc.h(0)
    qc.rz(0.3, 0)
    qc.cx(0, 1)
    qc.t(1)
    r = cost(qc, backend="all-to-all")
    after = r.details["t"]["after"]
    assert after["rotation_count"] >= 1 and after["clifford_plus_t"] is False
    out = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1, seed_transpiler=0)
    c = counts(out)
    quarter = sum(
        1 for inst in out.data
        if inst.operation.name == "rz" and abs((inst.operation.params[0] / (PI / 4)) % 2 - 1) < 1e-9
    )
    assert c["t_count"] == quarter


# ---------------------------------------------------------------- the classes are right (against the matrices)


def _pauli_like(m):
    """True when the matrix is a Pauli string up to a phase (one Pauli coefficient of modulus 1)."""
    import itertools

    import numpy as np

    n = int(round(math.log2(m.shape[0])))
    paulis = {
        "I": np.eye(2), "X": np.array([[0, 1], [1, 0]]), "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.array([[1, 0], [0, -1]]),
    }
    weights = []
    for label in itertools.product("IXYZ", repeat=n):
        p = np.array([[1]])
        for ch in label:
            p = np.kron(p, paulis[ch])
        weights.append(abs(np.trace(p.conj().T @ m)) / 2**n)
    weights.sort()
    return abs(weights[-1] - 1) < 1e-9 and weights[-2] < 1e-9


def _generators(n):
    import numpy as np
    from qiskit.quantum_info import Pauli

    out = []
    for q in range(n):
        for ch in "XZ":
            label = ["I"] * n
            label[n - 1 - q] = ch
            out.append(Pauli("".join(label)).to_matrix())
    return [np.asarray(p) for p in out]


def is_clifford(u):
    return all(_pauli_like(u @ p @ u.conj().T) for p in _generators(int(round(math.log2(u.shape[0])))))


def in_third_level(u):
    """U P U^dagger is Clifford for every Pauli P (true for one T gate between Clifford gates)."""
    return all(is_clifford(u @ p @ u.conj().T) for p in _generators(int(round(math.log2(u.shape[0])))))


@pytest.mark.parametrize("gate,qubits", [
    ("p", 1), ("rz", 1), ("rx", 1), ("ry", 1), ("rzz", 2), ("rxx", 2), ("ryy", 2), ("rzx", 2),
])
@pytest.mark.parametrize("m", range(-4, 9))
def test_rotation_classes_agree_with_the_unitary(gate, qubits, m):
    from qiskit.quantum_info import Operator

    qc = QuantumCircuit(qubits)
    getattr(qc, gate)(m * PI / 4, *range(qubits))
    c = counts(qc)
    u = Operator(qc).data
    if c["t_count"] == 0:
        assert c["clifford_plus_t"] and is_clifford(u)
    else:
        assert c["t_count"] == 1 and not is_clifford(u) and in_third_level(u)


@pytest.mark.parametrize("name,qubits", [
    ("id", 1), ("x", 1), ("y", 1), ("z", 1), ("h", 1), ("s", 1), ("sdg", 1), ("sx", 1), ("sxdg", 1),
    ("cx", 2), ("cy", 2), ("cz", 2), ("swap", 2), ("iswap", 2), ("ecr", 2), ("dcx", 2),
])
def test_clifford_leaves_are_clifford(name, qubits):
    from qiskit.quantum_info import Operator

    qc = QuantumCircuit(qubits)
    getattr(qc, name)(*range(qubits))
    assert is_clifford(Operator(qc).data) and counts(qc)["non_clifford_gates"] == 0


@pytest.mark.parametrize("seed", range(60))
def test_zero_t_count_means_clifford(seed):
    """Random circuits over every leaf kind with angles on the pi/4 grid: a Clifford+T expansion without
    T gates must be a Clifford unitary, and u gates must never be under-counted."""
    from qiskit.quantum_info import Operator

    rng = random.Random(7000 + seed)
    n = rng.randint(1, 3)
    qc = QuantumCircuit(n)
    for _ in range(rng.randint(1, 8)):
        kind = rng.choice(["u", "u", "rz", "rx", "ry", "p", "h", "s", "cx", "rzz", "rxx", "cz", "sx", "u2"])
        angles = [rng.randint(-8, 8) * PI / 4 * rng.choice([1, 1, 2, 2, 2]) for _ in range(3)]
        two = rng.sample(range(n), 2) if n > 1 else None
        if kind == "u":
            qc.u(*angles, rng.randrange(n))
        elif kind == "u2":
            from qiskit.circuit.library import U2Gate

            qc.append(U2Gate(angles[0], angles[1]), [rng.randrange(n)])
        elif kind in ("rz", "rx", "ry", "p"):
            getattr(qc, kind)(angles[0], rng.randrange(n))
        elif kind in ("h", "s", "sx"):
            getattr(qc, kind)(rng.randrange(n))
        elif two and kind in ("cx", "cz"):
            getattr(qc, kind)(*two)
        elif two:
            getattr(qc, kind)(angles[0], *two)
    c = counts(qc)
    assert c["clifford_plus_t"] is True and c["rotation_count"] == 0
    if c["t_count"] == 0:
        assert is_clifford(Operator(qc).data)
    if not is_clifford(Operator(qc).data):
        assert c["t_count"] >= 1


def _reference_counts(qc):
    """Independent reference: decompose with Qiskit until only one-angle leaves are left, then count
    T-like gates (numerically: an odd multiple of pi/4) and take Qiskit's filtered depth."""
    leaves = {"h", "s", "sdg", "t", "tdg", "x", "y", "z", "cx", "cz", "p", "rz", "u1", "sx", "sxdg", "swap", "id"}
    flat = qc
    for _ in range(12):
        todo = [name for name in flat.count_ops() if name not in leaves]
        if not todo:
            break
        flat = flat.decompose(gates_to_decompose=todo)
    assert set(flat.count_ops()) <= leaves, flat.count_ops()

    def is_t(inst):
        op = inst.operation
        if op.name in ("t", "tdg"):
            return True
        if op.name in ("p", "rz", "u1"):
            ratio = float(op.params[0]) / (PI / 4)
            assert abs(ratio - round(ratio)) < 1e-9, "the reference only handles angles on the pi/4 grid"
            return round(ratio) % 2 == 1
        return False

    return sum(1 for inst in flat.data if is_t(inst)), flat.depth(is_t)


@pytest.mark.parametrize("seed", range(40))
def test_composite_gates_differential(seed):
    rng = random.Random(4200 + seed)
    n = rng.randint(3, 5)
    qc = QuantumCircuit(n)
    for _ in range(rng.randint(1, 12)):
        kind = rng.choice(["ccx", "ccz", "cswap", "cs", "csdg", "ch", "csx", "t", "tdg", "h", "cx", "s", "crz", "cp"])
        if kind in ("ccx", "ccz", "cswap"):
            getattr(qc, kind)(*rng.sample(range(n), 3))
        elif kind in ("cs", "csdg", "ch", "csx", "cx"):
            getattr(qc, kind)(*rng.sample(range(n), 2))
        elif kind in ("crz", "cp"):
            getattr(qc, kind)(rng.choice([PI / 2, -PI / 2, PI, 3 * PI / 2]), *rng.sample(range(n), 2))
        else:
            getattr(qc, kind)(rng.randrange(n))
    c = counts(qc)
    t_count, t_depth = _reference_counts(qc)
    assert c["clifford_plus_t"] is True
    assert (c["t_count"], c["t_depth"]) == (t_count, t_depth)
