import json

import numpy as np
import pytest
from qiskit import QuantumCircuit, qasm2
from qiskit.quantum_info import Statevector

from qassert.io import QAssertInputError, load_circuit, load_target, parse_qasm, qasm_version

BELL2 = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\nh q[0];\ncx q[0],q[1];\n'
BELL3 = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[2] q;\nh q[0];\ncx q[0], q[1];\n'


def _has_qasm3_importer():
    try:
        import qiskit_qasm3_import  # noqa: F401
        return True
    except ImportError:
        return False


def test_circuit_passthrough():
    qc = QuantumCircuit(1)
    assert load_circuit(qc) is qc


def test_qasm2_text():
    qc = load_circuit(BELL2)
    assert qc.num_qubits == 2
    assert [i.operation.name for i in qc.data] == ["h", "cx"]


def test_qasm2_roundtrip_with_legacy_gates():
    qc = QuantumCircuit(2)
    qc.rzz(0.3, 0, 1)
    qc.sx(0)
    out = load_circuit(qasm2.dumps(qc))
    assert Statevector(out).equiv(Statevector(qc))


def test_version_detection():
    assert qasm_version(BELL2) == 2
    assert qasm_version(BELL3) == 3
    assert qasm_version("// OPENQASM 3.0;\nOPENQASM 2.0;") == 2
    assert qasm_version("qreg q[1];") is None


def test_qasm3_text():
    if _has_qasm3_importer():
        assert load_circuit(BELL3).num_qubits == 2
    else:
        with pytest.raises(QAssertInputError) as e:
            load_circuit(BELL3)
        assert "qiskit_qasm3_import" in e.value.message
        assert "pip install" in e.value.hint


def test_bad_qasm():
    with pytest.raises(QAssertInputError) as e:
        load_circuit('OPENQASM 2.0;\nqreg q[1];\nfoo q[0];')
    assert "OpenQASM 2" in e.value.message


def test_qasm_file(tmp_path):
    p = tmp_path / "bell.qasm"
    p.write_text(BELL2)
    assert load_circuit(str(p)).num_qubits == 2
    assert load_circuit(p).num_qubits == 2


def test_qasm_file_include(tmp_path):
    (tmp_path / "mygates.inc").write_text("gate myh a { h a; }\n")
    p = tmp_path / "c.qasm"
    p.write_text('OPENQASM 2.0;\ninclude "qelib1.inc";\ninclude "mygates.inc";\nqreg q[1];\nmyh q[0];\n')
    assert load_circuit(str(p)).num_qubits == 1


def test_missing_file():
    with pytest.raises(QAssertInputError, match="no such file"):
        load_circuit("/nonexistent/x.qasm")


def test_files_disabled(tmp_path):
    p = tmp_path / "bell.qasm"
    p.write_text(BELL2)
    with pytest.raises(QAssertInputError, match="disabled"):
        load_circuit(str(p), allow_files=False)
    with pytest.raises(QAssertInputError, match="disabled"):
        load_circuit(str(tmp_path / "x.py"), allow_python=False)
    # text still fine
    assert load_circuit(BELL2, allow_files=False).num_qubits == 2


PY_SINGLE = """
from qiskit import QuantumCircuit
bell = QuantumCircuit(2)
bell.h(0)
bell.cx(0, 1)
if __name__ == "__main__":
    raise SystemExit("should not run")
"""

PY_BUILD = """
from qiskit import QuantumCircuit
def build():
    qc = QuantumCircuit(3)
    qc.h(0)
    return qc
"""

PY_MULTI = """
from qiskit import QuantumCircuit
a = QuantumCircuit(1)
b = QuantumCircuit(2)
def make(n=4):
    return QuantumCircuit(n)
"""


def test_python_single(tmp_path):
    p = tmp_path / "c.py"
    p.write_text(PY_SINGLE)
    assert load_circuit(str(p)).num_qubits == 2


def test_python_build(tmp_path):
    p = tmp_path / "c.py"
    p.write_text(PY_BUILD)
    assert load_circuit(str(p)).num_qubits == 3


def test_python_named(tmp_path):
    p = tmp_path / "c.py"
    p.write_text(PY_MULTI)
    assert load_circuit(f"{p}:b").num_qubits == 2
    assert load_circuit(f"{p}:make").num_qubits == 4
    with pytest.raises(QAssertInputError, match="several"):
        load_circuit(str(p))
    with pytest.raises(QAssertInputError, match="no name"):
        load_circuit(f"{p}:zzz")


def test_python_error(tmp_path):
    p = tmp_path / "c.py"
    p.write_text("raise RuntimeError('boom')\n")
    with pytest.raises(QAssertInputError, match="boom"):
        load_circuit(str(p))


def test_garbage():
    with pytest.raises(QAssertInputError):
        load_circuit("hello")
    with pytest.raises(QAssertInputError):
        load_circuit(42)
    with pytest.raises(QAssertInputError):
        load_circuit("   ")


# ---- targets

@pytest.mark.parametrize("name", ["bell", "GHZ", " w ", "plus", "zero"])
def test_named(name):
    assert load_target(name) == name.strip().lower()


def test_amplitude_forms():
    s = 2 ** -0.5
    for spec in ([s, 0, 0, s], [[s, 0], [0, 0], [0, 0], [s, 0]], [f"{s}+0j", "0", "0", f"{s}"],
                 json.dumps([s, 0, 0, s]), np.array([s, 0, 0, s])):
        v = load_target(spec, num_qubits=2)
        assert isinstance(v, np.ndarray) and v.dtype == complex
        assert np.allclose(v, [s, 0, 0, s])


def test_complex_amplitudes():
    v = load_target([[0, 0.7071067811865476], "0.7071067811865476j"])
    assert np.allclose(v, [1j * 2 ** -0.5, 1j * 2 ** -0.5])


def test_amplitudes_not_renormalised_by_io():
    # io validates format only; the core decides about rounding / renormalisation.
    v = load_target([0.7071, 0, 0, 0.7071])
    assert np.allclose(v, [0.7071, 0, 0, 0.7071])
    v = load_target([1, 1])
    assert np.allclose(v, [1, 1])


def test_amplitude_errors():
    with pytest.raises(QAssertInputError, match="power of two"):
        load_target([1, 0, 0])
    with pytest.raises(QAssertInputError, match="expected"):
        load_target([1, 0], num_qubits=2)
    with pytest.raises(QAssertInputError, match="all zeros"):
        load_target([0, 0])
    with pytest.raises(QAssertInputError, match="NaN"):
        load_target([float("nan"), 1])
    with pytest.raises(QAssertInputError, match="not a number"):
        load_target(["x", 0])


def test_probability_dict():
    d = load_target({"00": 0.5, "11": 0.5}, num_qubits=2)
    assert d == {"00": 0.5, "11": 0.5}
    assert load_target('{"0": 1}') == {"0": 1.0}


def test_probability_errors():
    with pytest.raises(QAssertInputError, match="bitstring"):
        load_target({"0a": 1.0})
    assert load_target({"0": 0.5}) == {"0": 0.5}  # sum is checked by the core
    with pytest.raises(QAssertInputError, match="all zero"):
        load_target({"0": 0.0})
    with pytest.raises(QAssertInputError, match="more than once"):
        load_target({"01": 0.5, "0 1": 0.5})
    with pytest.raises(QAssertInputError, match=">= 0"):
        load_target({"0": -0.1, "1": 1.1})
    with pytest.raises(QAssertInputError, match="bits"):
        load_target({"0": 1.0}, num_qubits=2)
    with pytest.raises(QAssertInputError, match="different lengths"):
        load_target({"0": 0.5, "11": 0.5})


def test_target_passthrough_and_circuit():
    sv = Statevector.from_label("01")
    assert load_target(sv) is sv
    qc = QuantumCircuit(2)
    assert load_target(qc) is qc
    assert isinstance(load_target(BELL2), QuantumCircuit)


def test_target_json_file(tmp_path):
    p = tmp_path / "t.json"
    p.write_text('{"00": 0.5, "11": 0.5}')
    assert load_target(str(p)) == {"00": 0.5, "11": 0.5}
    p.write_text('"ghz"')
    assert load_target(str(p)) == "ghz"


def test_target_garbage():
    with pytest.raises(QAssertInputError) as e:
        load_target("bel")
    assert "bell" in e.value.hint
    with pytest.raises(QAssertInputError, match="JSON"):
        load_target("[1, 0")
    with pytest.raises(QAssertInputError):
        load_target(3.5)


def test_parse_qasm_empty():
    with pytest.raises(QAssertInputError):
        parse_qasm("")


# ---- named states come from the core

def test_named_states_single_source():
    import qassert.io as io
    from qassert.core.states import NAMED_STATES

    assert io.named_states() == tuple(NAMED_STATES)
    assert io.NAMED_STATES == tuple(NAMED_STATES)
    for name in NAMED_STATES:
        assert load_target(name.upper()) == name


# ---- OpenQASM 3

QASM3_PROGRAM = """OPENQASM 3.0;
include "stdgates.inc";
// a parameterised two-qubit gate definition
gate entangle(theta) a, b {
  h a;
  cx a, b;
  rz(theta) b;
}
qubit[3] q;
bit[3] c;
entangle(pi/2) q[0], q[1];
ccx q[0], q[1], q[2];
U(pi/2, 0, pi) q[2];
c = measure q;
"""


def _reference_qasm3_program():
    from qiskit.circuit import Gate  # noqa: F401

    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 1)
    qc.rz(np.pi / 2, 1)
    qc.ccx(0, 1, 2)
    qc.u(np.pi / 2, 0, np.pi, 2)
    return qc


def test_qasm3_importer_installed():
    import qiskit_qasm3_import  # noqa: F401  (a declared dependency)


def test_qasm3_program_with_gate_definitions_and_measurements():
    qc = load_circuit(QASM3_PROGRAM)
    assert qc.num_qubits == 3 and qc.num_clbits == 3
    names = [i.operation.name for i in qc.data]
    assert names[0] == "entangle" and names.count("measure") == 3
    stripped = qc.remove_final_measurements(inplace=False)
    assert Statevector(stripped).equiv(Statevector(_reference_qasm3_program()))


def test_qasm3_scalar_qubit_and_modifiers():
    qc = load_circuit('OPENQASM 3.0; include "stdgates.inc"; qubit[2] q; h q[0]; ctrl @ x q[0], q[1]; '
                      'inv @ s q[1];')
    ref = QuantumCircuit(2)
    ref.h(0)
    ref.cx(0, 1)
    ref.sdg(1)
    assert Statevector(qc).equiv(Statevector(ref))
    qc = load_circuit('OPENQASM 3; include "stdgates.inc"; qubit q; x q;')
    assert qc.num_qubits == 1


@pytest.mark.parametrize("build", ["bell", "mixed", "controlled"])
def test_qasm3_dumps_roundtrip(build):
    from qiskit import qasm3

    qc = QuantumCircuit(3)
    if build == "bell":
        qc.h(0)
        qc.cx(0, 1)
    elif build == "mixed":
        qc.h(0)
        qc.rzz(0.3, 0, 1)
        qc.sx(2)
        qc.cswap(0, 1, 2)
        qc.ry(1.1, 2)
        qc.cp(0.4, 2, 0)
    else:
        sub = QuantumCircuit(2, name="mysub")
        sub.h(0)
        sub.cx(0, 1)
        qc.append(sub.to_gate(), [1, 2])
        qc.ccx(1, 2, 0)
    out = load_circuit(qasm3.dumps(qc))
    assert Statevector(out).equiv(Statevector(qc))
    qc.measure_all()
    out = load_circuit(qasm3.dumps(qc))
    assert out.num_clbits == 3


def test_qasm3_file_and_local_include(tmp_path):
    (tmp_path / "mygates.inc").write_text('gate myh a { h a; }\n')
    p = tmp_path / "c.qasm3"
    p.write_text('OPENQASM 3.0;\ninclude "stdgates.inc";\ninclude "mygates.inc";\nqubit[1] q;\nmyh q[0];\n')
    qc = load_circuit(str(p))
    assert Statevector(qc).equiv(Statevector.from_label("+"))
    with pytest.raises(QAssertInputError, match="not allowed"):
        load_circuit(p.read_text(), allow_files=False)
    (tmp_path / "d.qasm3").write_text('OPENQASM 3.0;\ninclude "missing.inc";\nqubit q;\n')
    with pytest.raises(QAssertInputError, match="not found"):
        load_circuit(str(tmp_path / "d.qasm3"))


def test_qasm3_errors_have_hints():
    with pytest.raises(QAssertInputError) as e:
        load_circuit("OPENQASM 3.0; qubit[1] q; h q[0];")
    assert "OpenQASM 3" in e.value.message and "stdgates.inc" in e.value.hint
    with pytest.raises(QAssertInputError) as e:
        load_circuit('OPENQASM 3.0; include "stdgates.inc"; qubit[1] q; h q[0]')
    assert "OpenQASM 3" in e.value.message


def test_includes_cannot_read_files_when_disabled(tmp_path):
    secret = tmp_path / "secret.inc"
    secret.write_text("topsecret q;\n")
    for text in (f'OPENQASM 2.0; include "{secret}"; qreg q[1];',
                 f'OPENQASM 3.0; include "{secret}"; qubit q;'):
        with pytest.raises(QAssertInputError) as e:
            load_circuit(text, allow_files=False)
        assert "topsecret" not in e.value.message and "not allowed" in e.value.message
    assert load_circuit(BELL2, allow_files=False).num_qubits == 2
    assert load_circuit(BELL3, allow_files=False).num_qubits == 2
