"""Regression tests for the review of parameterised circuits, T-counts, assert_function, the
converters and the linter."""

from __future__ import annotations

import cmath
import math

import pytest
from qiskit import QuantumCircuit
from qiskit.circuit.library import Initialize, MCXVChain

from qassert import assert_function, assert_state, equiv, trace
from qassert.core import _sim, _tcount
from qassert.core._funcspec import Expression, SpecError
from qassert.core.cost import cost
from qassert.lint import lint_source

RESERVED = ["barrier", "delay", "measure", "reset", "initialize"]


def _impostor(name: str, width: int = 1, nested: bool = False):
    """A user-defined gate that flips qubit 0 and applies three T gates, called ``name``."""
    body = QuantumCircuit(width, name=name)
    body.x(0)
    body.t(0)
    body.t(0)
    body.h(0)
    body.t(0)
    body.h(0)
    gate = body.to_gate()
    if nested:
        outer = QuantumCircuit(width, name="outer")
        outer.append(gate, range(width))
        gate = outer.to_gate()
    return gate


def _with(gate, width: int) -> QuantumCircuit:
    qc = QuantumCircuit(max(width, 2))
    qc.append(gate, range(width))
    return qc


# ---------------------------------------------------------------- gates named like instructions


@pytest.mark.parametrize("name", RESERVED)
@pytest.mark.parametrize("width", [1, 4])
@pytest.mark.parametrize("nested", [False, True])
def test_gate_named_like_an_instruction_is_never_dropped(name, width, nested):
    # it used to be skipped as a barrier / stripped as a final measurement: "equivalent to the identity"
    qc = _with(_impostor(name, width, nested), width)
    identity = QuantumCircuit(qc.num_qubits)
    for result in (
        equiv(qc, identity),
        equiv(identity, qc),
        assert_state(qc, "zero"),
        assert_function(qc, lambda x: 0, inputs=[1], outputs=[0]),
        assert_function(qc, lambda x: 0, inputs=[1], outputs=[0], method="simulate"),
        trace(qc),
    ):
        assert result.verdict == "error", (result.tool, result.verdict, result.summary)
        assert [f.code for f in result.findings] == ["QA904"]
        assert f"named '{name}'" in result.summary


def test_misnamed_instruction_is_found_in_control_flow_and_wrappers():
    qc = QuantumCircuit(2, 1)
    qc.measure(0, 0)
    with qc.if_test((qc.clbits[0], 1)):
        qc.append(_impostor("barrier"), [1])
    assert _sim.misnamed_instruction(qc) == ("barrier", "Barrier")
    assert equiv(qc, qc).verdict == "error"

    controlled = QuantumCircuit(2)
    controlled.append(_impostor("delay").control(1), [0, 1])
    assert _sim.misnamed_instruction(controlled) == ("delay", "Delay")


def test_real_instructions_are_still_accepted():
    qc = QuantumCircuit(2, 2)
    qc.append(Initialize([0, 1]), [0])
    qc.h(1)
    qc.barrier()
    qc.delay(10, 0)
    qc.measure([0, 1], [0, 1])
    assert _sim.misnamed_instruction(qc) is None
    assert _sim.prepare(qc).stripped_measurements == 2
    reset = QuantumCircuit(1)
    reset.reset(0)
    reset.x(0)
    assert assert_state(reset, "one").verdict == "pass"
    inner = QuantumCircuit(2, name="block")
    inner.h(0)
    inner.barrier()
    inner.cx(0, 1)
    outer = QuantumCircuit(2)
    outer.append(inner.to_instruction(), [0, 1])
    assert assert_state(outer, "bell").verdict == "pass"


# ---------------------------------------------------------------- T-count


@pytest.mark.parametrize("name", RESERVED)
def test_t_count_expands_gates_named_like_instructions(name):
    # by class, not by name: the three T gates used to disappear, and a T budget of 0 passed
    qc = _with(_impostor(name), 1)
    counts = _tcount.analyse(qc)
    assert counts["t_count"] == 3 and counts["clifford_plus_t"] is True
    result = cost(qc, budget={"t_count": 0})
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA904"]


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_t_count_does_not_share_expansions_between_different_gates():
    # same class, parameters, width and ctrl_state, different definitions
    clean, dirty = MCXVChain(4, dirty_ancillas=False), MCXVChain(4, dirty_ancillas=True)

    def alone(gate):
        qc = QuantumCircuit(gate.num_qubits)
        qc.append(gate, range(gate.num_qubits))
        return _tcount.analyse(qc)

    a, b = alone(clean), alone(dirty)
    assert a["t_count"] != b["t_count"]
    for first, second in ((clean, dirty), (dirty, clean)):
        qc = QuantumCircuit(first.num_qubits)
        qc.append(first, range(first.num_qubits))
        qc.append(second, range(second.num_qubits))
        both = _tcount.analyse(qc)
        assert both["t_count"] == a["t_count"] + b["t_count"]
        assert both["rotation_count"] == a["rotation_count"] + b["rotation_count"]
    over = cost(qc, budget={"t_count": a["t_count"] + b["t_count"] - 1})
    assert over.verdict == "fail" and "QA401" in [f.code for f in over.findings]


def test_t_count_still_caches_standard_gates():
    qc = QuantumCircuit(3)
    for _ in range(50):
        qc.ccx(0, 1, 2)
        qc.cp(math.pi / 2, 0, 1)
    counts = _tcount.analyse(qc)
    assert counts["t_count"] == 50 * (7 + 3) and counts["clifford_plus_t"] is True


# ---------------------------------------------------------------- function expressions


def test_expression_shift_cannot_build_huge_numbers():
    text = "(1" + " << 4096" * 40 + ") % 2"
    with pytest.raises(SpecError, match="shift"):
        Expression(text, ["x"])(0)
    assert Expression("(x << 4096) >> 4095", ["x"])(1) == 2
    qc = QuantumCircuit(3)
    qc.ccx(0, 1, 2)
    result = assert_function(qc, text, inputs=[0, 1], outputs=[2])
    assert result.verdict == "error" and [f.code for f in result.findings] == ["QA904"]


# ---------------------------------------------------------------- lint

_RUNTIME = {"qiskit_version": "2.0", "package_versions": {"qiskit-ibm-runtime": "0.40"}}


@pytest.mark.parametrize("call", ["SamplerV2(session=s, backend=b)", "SamplerV2(backend=b, session=s)"])
def test_fix_does_not_rename_two_keywords_to_the_same_name(call):
    # both would become `mode=`: "keyword argument repeated", a SyntaxError the AST parser does not report
    source = f"from qiskit_ibm_runtime import SamplerV2\nsampler = {call}\n"
    result = lint_source(source, fix=True, **_RUNTIME)
    assert result.verdict == "fail" and [f.code for f in result.findings] == ["QL054", "QL054"]
    assert result.details["fixed_source"] is None and result.metrics["fixed"] == 0
    assert all(f.data["fixable"] is False for f in result.findings)
    one = lint_source("from qiskit_ibm_runtime import SamplerV2\nsampler = SamplerV2(session=s)\n", fix=True,
                      **_RUNTIME)
    assert one.details["fixed_source"].endswith("SamplerV2(mode=s)\n")
    compile(one.details["fixed_source"], "<fixed>", "exec")


def test_lint_reports_source_the_parser_gives_up_on():
    # CPython raises MemoryError ("Parser stack overflowed") or RecursionError here, not SyntaxError
    for source in ("x = " + "-" * 200000 + "1\n", "x = " + "(" * 100000 + "1" + ")" * 100000 + "\n"):
        result = lint_source(source)
        assert result.verdict == "error" and [f.code for f in result.findings] == ["QA904"]
    nested = lint_source("[" * 200000, kind="notebook")
    assert nested.verdict == "error" and [f.code for f in nested.findings] == ["QA904"]


# ---------------------------------------------------------------- PennyLane


def test_pennylane_power_of_a_global_phase_converts():
    qml = pytest.importorskip("pennylane")
    from qiskit.quantum_info import Operator

    from qassert.convert import from_pennylane

    tape = qml.tape.QuantumScript([qml.Hadamard(0), qml.pow(qml.GlobalPhase(0.3), 3),
                                   qml.adjoint(qml.GlobalPhase(0.2))], [qml.state()])
    qc = from_pennylane(tape)  # used to be refused: the matrix of the power is a bare scalar
    expected = cmath.exp(-0.7j) * qml.matrix(qml.Hadamard(0))
    assert abs(Operator(qc).data - expected).max() < 1e-12
    assert qc.global_phase == pytest.approx((-0.9 + 0.2) % (2 * math.pi))


def test_pennylane_user_operation_with_a_library_name_is_not_converted_unchecked():
    qml = pytest.importorskip("pennylane")
    from qassert.convert import ConversionError, from_pennylane

    class MultiRZ(qml.operation.Operation):  # not PennyLane's MultiRZ: it flips its first wire
        num_params = 1

        @staticmethod
        def compute_decomposition(theta, wires):
            return [qml.PauliX(wires[0])]

    wires = list(range(12))
    tape = qml.tape.QuantumScript([MultiRZ(0.0, wires=wires)], [qml.state()])
    with pytest.raises(ConversionError, match="user-defined operation called 'MultiRZ'"):
        from_pennylane(tape)  # used to become an identity (rz(0) between CX ladders)
    assert assert_state(tape, {"0" * 12: 1.0}).verdict == "error"
    # PennyLane's own wide operations still convert
    real = qml.tape.QuantumScript([qml.PauliX(0), qml.MultiRZ(0.3, wires=wires)], [qml.state()])
    assert assert_state(real, {"0" * 11 + "1": 1.0}).verdict == "pass"


def test_ibm_quantum_channel_rule_fires_from_its_deprecation():
    source = ("from qiskit_ibm_runtime import QiskitRuntimeService\n"
              "service = QiskitRuntimeService(channel='ibm_quantum', token='x')\n")
    severities = {}
    for version in ("0.37", "0.38", "0.40", "0.41"):
        result = lint_source(source, package_versions={"qiskit-ibm-runtime": version})
        severities[version] = [f.severity for f in result.findings if f.code == "QL053"]
    # release notes of 0.38.0: "The ibm_quantum channel option is deprecated"; 0.41.0: no longer supported
    assert severities == {"0.37": [], "0.38": ["warning"], "0.40": ["warning"], "0.41": ["error"]}
