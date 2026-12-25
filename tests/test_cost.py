import pytest
from qiskit import QuantumCircuit

from qassert.core.cost import available_backends, circuit_stats, cost, resolve_backend


def ghz(n=3, measure=False):
    qc = QuantumCircuit(n)
    qc.h(0)
    for i in range(n - 1):
        qc.cx(i, i + 1)
    if measure:
        qc.measure_all()
    return qc


def test_before_counts_and_pass():
    r = cost(ghz(3), backend="all-to-all")
    assert r.verdict == "pass"
    d = r.to_dict()
    before = d["details"]["before"]
    assert before == {
        "num_qubits": 3, "active_qubits": 3, "depth": 3, "two_qubit_depth": 2, "size": 3,
        "two_qubit_gates": 2, "multi_qubit_gates": 0, "count_ops": {"cx": 2, "h": 1},
    }
    assert d["metrics"]["two_qubit_gates_before"] == 2
    after = d["details"]["after"]
    assert set(after["count_ops"]) <= {"cx", "rz", "sx", "x"}
    assert after["two_qubit_gates"] == 2
    assert d["details"]["backend"]["basis_gates"] == ["cx", "rz", "sx", "x"]


def test_barriers_and_measures_excluded_from_2q():
    qc = ghz(2, measure=True)
    s = circuit_stats(qc)
    assert s["two_qubit_gates"] == 1
    assert s["count_ops"]["barrier"] == 1
    assert s["count_ops"]["measure"] == 2


def test_deterministic_with_seed():
    qc = QuantumCircuit(5)
    for i in range(5):
        for j in range(i + 1, 5):
            qc.cx(i, j)
    a = cost(qc, backend="generic-line-5", seed=7).to_json()
    b = cost(qc, backend="generic-line-5", seed=7).to_json()
    assert a == b


def test_line_routing_adds_swaps():
    qc = QuantumCircuit(4)
    qc.cx(0, 3)
    qc.cx(1, 3)
    qc.cx(0, 2)
    qc.cx(1, 2)
    full = cost(qc, backend="all-to-all", optimization_level=1)
    line = cost(qc, backend="generic-line", optimization_level=1)
    assert full.metrics["two_qubit_gates_after"] == 4
    assert line.metrics["two_qubit_gates_after"] >= full.metrics["two_qubit_gates_after"]


def test_default_backend_heavyhex():
    r = cost(ghz(3))
    assert r.details["backend"]["name"] == "generic-heavyhex"
    assert r.details["backend"]["num_qubits"] == 57
    assert r.details["layout"]["initial"] and len(r.details["layout"]["initial"]) == 3


def test_budget_fail():
    r = cost(ghz(4), backend="all-to-all", budget={"two_qubit_gates": 1, "depth": 1000})
    assert r.verdict == "fail"
    codes = [f.code for f in r.findings]
    assert codes == ["QA401"]
    assert r.findings[0].data["metric"] == "two_qubit_gates"


def test_budget_pass():
    assert cost(ghz(4), backend="all-to-all", budget={"two_qubit_gates": 10}).ok


@pytest.mark.parametrize("budget", [{"gates": 3}, {"depth": -1}, {"depth": 1.5}, [1]])
def test_bad_budget(budget):
    r = cost(ghz(2), backend="all-to-all", budget=budget)
    assert r.verdict == "error" and r.findings[0].code == "QA904"


def test_unknown_backend_lists_valid():
    r = cost(ghz(2), backend="FakeNope")
    assert r.verdict == "error"
    f = r.findings[0]
    assert f.code == "QA904"
    assert "generic-heavyhex" in f.hint and "all-to-all" in f.hint


def test_too_wide_for_backend():
    r = cost(ghz(6), backend="generic-line-4")
    assert r.verdict == "error" and "6 qubits" in r.summary


def test_bad_inputs():
    assert cost("not a circuit").verdict == "error"
    assert cost(ghz(2), optimization_level=5).verdict == "error"


@pytest.mark.parametrize("name,n", [("generic-ring-5", 5), ("generic-grid-2x3", 6), ("all-to-all-4", 4),
                                    ("generic-line-3", 3)])
def test_generic_backends(name, n):
    be, info = resolve_backend(name, 2)
    assert info["num_qubits"] == n == be.num_qubits
    assert cost(ghz(2), backend=name).ok


def test_available_backends():
    names = available_backends()
    assert "generic-heavyhex" in names and "all-to-all" in names


def test_json_serialisable():
    import json
    json.loads(cost(ghz(3, measure=True)).to_json())
