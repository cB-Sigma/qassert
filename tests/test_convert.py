"""qassert.convert without Cirq or PennyLane: pass-through, laziness, missing libraries."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from qiskit import QuantumCircuit

from qassert import convert
from qassert.convert import ConversionError, error_result, from_cirq, from_pennylane, is_foreign, to_qiskit


def test_non_library_objects_pass_through():
    qc = QuantumCircuit(1)
    vec = np.array([1, 0])
    for obj in (qc, "OPENQASM 2.0;", vec, [1, 0], {"0": 1.0}, None, 3):
        assert to_qiskit(obj) is obj
        assert not is_foreign(obj)
    values, rejected = convert.convert_args("assert_state", qc, vec)
    assert rejected is None and values[0] is qc and values[1] is vec


def test_checks_do_not_import_the_libraries():
    code = ("import sys, qassert\nfrom qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\nqc.h(0)\nqc.cx(0, 1)\n"
            "assert qassert.assert_state(qc, 'bell').verdict == 'pass'\n"
            "assert qassert.equiv(qc, qc).verdict == 'pass'\n"
            "print('cirq' in sys.modules, 'pennylane' in sys.modules)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["False", "False"]


@pytest.mark.parametrize("module, func, extra", [("cirq", from_cirq, "cirq"), ("pennylane", from_pennylane, "pennylane")])
def test_missing_library_is_a_helpful_input_error(monkeypatch, module, func, extra):
    monkeypatch.setitem(sys.modules, module, None)  # makes `import module` raise ImportError
    with pytest.raises(ConversionError) as info:
        func(object())
    assert info.value.code == "QA904"
    assert f'qassert[{extra}]' in info.value.hint


def test_error_result_carries_the_code():
    r = error_result("equiv", ConversionError("nope", hint="fix it"))
    assert r.verdict == "error" and r.findings[0].code == "QA901" and r.findings[0].hint == "fix it"
    from qassert.io import QAssertInputError

    assert error_result("equiv", QAssertInputError("bad")).findings[0].code == "QA904"
