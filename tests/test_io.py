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


def test_rounded_amplitudes_renormalised():
    v = load_target([0.7071, 0, 0, 0.7071])
    assert abs(np.linalg.norm(v) - 1) < 1e-12


def test_amplitude_errors():
    with pytest.raises(QAssertInputError, match="power of two"):
        load_target([1, 0, 0])
    with pytest.raises(QAssertInputError, match="expected"):
        load_target([1, 0], num_qubits=2)
    with pytest.raises(QAssertInputError, match="normalised"):
        load_target([1, 1])
    with pytest.raises(QAssertInputError, match="not a number"):
        load_target(["x", 0])


def test_probability_dict():
    d = load_target({"00": 0.5, "11": 0.5}, num_qubits=2)
    assert d == {"00": 0.5, "11": 0.5}
    assert load_target('{"0": 1}') == {"0": 1.0}


def test_probability_errors():
    with pytest.raises(QAssertInputError, match="bitstring"):
        load_target({"0a": 1.0})
    with pytest.raises(QAssertInputError, match="sum"):
        load_target({"0": 0.5})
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
