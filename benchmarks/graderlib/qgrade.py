# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""qgrade: helpers for the hidden graders.

Rules this module follows (see benchmarks/DESIGN.md, "Hidden graders"):

* It never imports qassert. Candidate circuits are read out with
  ``qiskit.quantum_info`` (Statevector / Operator) and compared with references
  built in plain numpy.
* Bit order is Qiskit's: qubit 0 is the least significant bit of a basis-state
  index, so ``index = sum(bit_i << i)``.
* Comparisons are exact linear algebra with an absolute tolerance. Nothing is
  sampled, so a grader gives the same verdict on every run.

``np_unitary`` is a small simulator written from the gate definitions. It does
not call Qiskit, so references built with it do not share a bug with the Qiskit
code the candidate used. ``benchmarks/tests/test_qgrade.py`` checks it against
``qiskit.quantum_info.Operator`` gate by gate.
"""
from __future__ import annotations

import importlib.util
import math
import os
from typing import Callable, Iterable, Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

ATOL = 1e-6


# --------------------------------------------------------------- loading

def load(entry_point: str):
    """Import the candidate's solution file and return ``entry_point`` from it."""
    path = os.environ.get("QBENCH_SOLUTION")
    if not path or not os.path.isfile(path):
        raise AssertionError(f"solution file not found (QBENCH_SOLUTION={path!r})")
    spec = importlib.util.spec_from_file_location("solution", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # import errors surface as test errors
    if not hasattr(module, entry_point):
        raise AssertionError(f"solution.py does not define `{entry_point}`")
    fn = getattr(module, entry_point)
    if not callable(fn):
        raise AssertionError(f"`{entry_point}` is not callable")
    return fn


# --------------------------------------------------------------- reading candidates

def check_circuit(qc, num_qubits: int | None = None) -> QuantumCircuit:
    assert isinstance(qc, QuantumCircuit), f"expected a QuantumCircuit, got {type(qc).__name__}"
    if num_qubits is not None:
        assert qc.num_qubits == num_qubits, f"expected {num_qubits} qubits, got {qc.num_qubits}"
    assert not qc.parameters, f"circuit has unbound parameters: {sorted(p.name for p in qc.parameters)}"
    return qc


def op_names(qc: QuantumCircuit, *, recursive: bool = False) -> set[str]:
    """Instruction names in the circuit. With ``recursive`` also the names found
    inside the definitions of composite instructions (so a forbidden instruction
    cannot hide in a sub-circuit or behind ``.control()``)."""
    names: set[str] = set()
    for inst in qc.data:
        op = inst.operation
        names.add(op.name)
        if recursive:
            base = getattr(op, "base_gate", None)
            if base is not None:
                names.add(base.name)
            for inner in (op, base):
                definition = getattr(inner, "definition", None) if inner is not None else None
                if definition is not None and definition is not qc and len(definition.data) > 0:
                    if not (len(definition.data) == 1 and definition.data[0].operation.name == op.name):
                        names |= op_names(definition, recursive=True)
    return names


def assert_no_measurement(qc: QuantumCircuit) -> None:
    assert "measure" not in op_names(qc), "circuit must not contain measurements"


def assert_only_gates(qc: QuantumCircuit, allowed: Iterable[str]) -> None:
    """Top-level instructions must all be in ``allowed`` (barriers are ignored)."""
    extra = op_names(qc) - set(allowed) - {"barrier"}
    assert not extra, f"gates outside the allowed set {sorted(allowed)}: {sorted(extra)}"


#: instructions that load a state or matrix directly instead of building it from gates
DIRECT_LOADERS = ("initialize", "state_preparation", "unitary", "reset", "isometry", "diagonal", "uc")


def assert_built_from_gates(qc: QuantumCircuit, forbidden: Iterable[str] = DIRECT_LOADERS) -> None:
    """No initialize / StatePreparation / UnitaryGate / reset, at any nesting level."""
    for name in sorted(op_names(qc)):
        assert name not in forbidden, f"forbidden instruction used: {name}"
    # Standard gates decompose into other standard gates only; composite user
    # gates are searched recursively.
    std = {"initialize", "state_preparation", "unitary", "isometry"}
    bad = (op_names(qc, recursive=True) & std)
    assert not bad, f"forbidden instruction used inside a sub-circuit: {sorted(bad)}"


def state_of(qc, num_qubits: int | None = None) -> np.ndarray:
    """Output statevector of a measurement-free circuit run on |0...0>."""
    check_circuit(qc, num_qubits)
    assert_no_measurement(qc)
    return np.asarray(Statevector(qc).data, dtype=complex)


def unitary_of(qc, num_qubits: int | None = None) -> np.ndarray:
    """Unitary of the circuit as written (layout metadata is ignored)."""
    check_circuit(qc, num_qubits)
    return np.asarray(Operator(qc).data, dtype=complex)


def clbit_distribution(qc: QuantumCircuit) -> dict[str, float]:
    """Exact distribution over classical bitstrings for a circuit whose only
    measurements are final ones. Keys follow Qiskit: clbit 0 is the rightmost
    character. Clbits that are never written read 0."""
    assert isinstance(qc, QuantumCircuit), f"expected a QuantumCircuit, got {type(qc).__name__}"
    measured: dict[int, int] = {}  # qubit -> clbit
    seen_measure: set[int] = set()
    bare = QuantumCircuit(qc.num_qubits)
    for inst in qc.data:
        qs = [qc.find_bit(q).index for q in inst.qubits]
        name = inst.operation.name
        if name == "barrier":
            continue
        if name == "measure":
            measured[qs[0]] = qc.find_bit(inst.clbits[0]).index
            seen_measure.add(qs[0])
            continue
        assert name != "reset" and not inst.clbits, f"unsupported instruction {name!r}"
        assert not (set(qs) & seen_measure), "a gate acts on a qubit after it was measured"
        bare.append(inst.operation, qs)
    assert measured, "circuit has no measurements"
    probs = np.abs(np.asarray(Statevector(bare).data)) ** 2
    out: dict[str, float] = {}
    for idx, p in enumerate(probs):
        if p < 1e-12:
            continue
        bits = ["0"] * qc.num_clbits
        for q, c in measured.items():
            bits[c] = str((idx >> q) & 1)
        key = "".join(reversed(bits))
        out[key] = out.get(key, 0.0) + float(p)
    return out


# --------------------------------------------------------------- comparisons

def assert_state(actual, expected, *, global_phase_ok: bool = True, atol: float = ATOL, what: str = "state") -> None:
    a = np.asarray(actual, dtype=complex).ravel()
    e = np.asarray(expected, dtype=complex).ravel()
    assert a.shape == e.shape, f"{what}: dimension {a.shape[0]} != expected {e.shape[0]}"
    assert abs(np.linalg.norm(e) - 1) < 1e-9, "grader bug: reference state is not normalised"
    assert abs(np.linalg.norm(a) - 1) < atol, f"{what}: not normalised"
    if global_phase_ok:
        ov = np.vdot(e, a)
        assert abs(ov) > 1 - atol, f"{what}: wrong state (fidelity {abs(ov) ** 2:.6f})"
        a = a * (ov.conjugate() / abs(ov))
    assert np.allclose(a, e, atol=10 * atol), (
        f"{what}: amplitudes differ (max abs error {np.max(np.abs(a - e)):.3e})")


def assert_unitary(actual, expected, *, global_phase_ok: bool = True, atol: float = ATOL, what: str = "unitary") -> None:
    a = np.asarray(actual, dtype=complex)
    e = np.asarray(expected, dtype=complex)
    assert a.shape == e.shape, f"{what}: shape {a.shape} != expected {e.shape}"
    assert np.allclose(e.conj().T @ e, np.eye(e.shape[0]), atol=1e-9), "grader bug: reference is not unitary"
    if global_phase_ok:
        tr = np.trace(e.conj().T @ a)
        assert abs(tr) > 1e-9, f"{what}: not equal to the reference even up to a global phase"
        a = a * (tr.conjugate() / abs(tr))
    assert np.allclose(a, e, atol=10 * atol), (
        f"{what}: matrices differ (max abs error {np.max(np.abs(a - e)):.3e})")


# --------------------------------------------------------------- numpy references

def ket(num_qubits: int, index: int) -> np.ndarray:
    v = np.zeros(2 ** num_qubits, dtype=complex)
    v[index] = 1
    return v


def bit(index: int, qubit: int) -> int:
    return (index >> qubit) & 1


def perm_unitary(num_qubits: int, f: Callable[[int], int]) -> np.ndarray:
    """Unitary of the reversible classical map index -> f(index)."""
    dim = 2 ** num_qubits
    u = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        u[f(i), i] = 1
    assert np.allclose(u.sum(axis=1), 1), "grader bug: f is not a bijection"
    return u


def embed(num_qubits: int, mat: np.ndarray, qubits: Sequence[int]) -> np.ndarray:
    """Lift a k-qubit matrix to num_qubits. ``qubits[j]`` carries bit j of the
    small matrix's index (same convention as QuantumCircuit.append)."""
    k = len(qubits)
    assert len(set(qubits)) == k and mat.shape == (2 ** k, 2 ** k)
    dim = 2 ** num_qubits
    mask = sum(1 << q for q in qubits)
    u = np.zeros((dim, dim), dtype=complex)
    for i in range(dim):
        sub = sum(bit(i, q) << j for j, q in enumerate(qubits))
        rest = i & ~mask
        for sub2 in range(2 ** k):
            amp = mat[sub2, sub]
            if amp != 0:
                u[rest | sum(bit(sub2, j) << q for j, q in enumerate(qubits)), i] += amp
    return u


def controlled(mat: np.ndarray, num_controls: int = 1) -> np.ndarray:
    """Matrix of controlled-``mat``: the first ``num_controls`` qubits of the
    qubit list are controls (all must be 1), the remaining ones are targets."""
    t = mat.shape[0]
    dim = t * 2 ** num_controls
    u = np.eye(dim, dtype=complex)
    all_on = 2 ** num_controls - 1
    for r in range(t):
        for c in range(t):
            u[(r << num_controls) | all_on, (c << num_controls) | all_on] = mat[r, c]
    return u


_S2 = 1 / math.sqrt(2)
_FIXED = {
    "id": np.eye(2),
    "h": np.array([[_S2, _S2], [_S2, -_S2]]),
    "x": np.array([[0, 1], [1, 0]]),
    "y": np.array([[0, -1j], [1j, 0]]),
    "z": np.diag([1, -1]),
    "s": np.diag([1, 1j]),
    "sdg": np.diag([1, -1j]),
    "t": np.diag([1, np.exp(1j * math.pi / 4)]),
    "tdg": np.diag([1, np.exp(-1j * math.pi / 4)]),
    "sx": 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]]),
    "swap": np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]]),
}


def gate_matrix(name: str, params: Sequence[float] = ()) -> np.ndarray:
    """Matrix of a named gate, written from the textbook definition."""
    if name in _FIXED:
        return np.asarray(_FIXED[name], dtype=complex)
    if name == "rx":
        c, s = math.cos(params[0] / 2), math.sin(params[0] / 2)
        return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)
    if name == "ry":
        c, s = math.cos(params[0] / 2), math.sin(params[0] / 2)
        return np.array([[c, -s], [s, c]], dtype=complex)
    if name == "rz":
        return np.diag([np.exp(-1j * params[0] / 2), np.exp(1j * params[0] / 2)])
    if name == "p":
        return np.diag([1, np.exp(1j * params[0])]).astype(complex)
    if name in ("cx", "cy", "cz", "ch", "cs", "csdg", "crx", "cry", "crz", "cp"):
        return controlled(gate_matrix(name[1:], params), 1)
    if name == "ccx":
        return controlled(gate_matrix("x"), 2)
    if name == "ccz":
        return controlled(gate_matrix("z"), 2)
    if name == "cswap":
        return controlled(gate_matrix("swap"), 1)
    raise KeyError(f"qgrade has no matrix for gate {name!r}")


Op = tuple  # (name, qubits) or (name, qubits, params)


def np_unitary(num_qubits: int, ops: Sequence[Op]) -> np.ndarray:
    """Unitary of a gate list, computed in numpy only (first op is applied first)."""
    u = np.eye(2 ** num_qubits, dtype=complex)
    for op in ops:
        name, qubits = op[0], list(op[1])
        params = list(op[2]) if len(op) > 2 else []
        u = embed(num_qubits, gate_matrix(name, params), qubits) @ u
    return u


def circuit_from_ops(num_qubits: int, ops: Sequence[Op]) -> QuantumCircuit:
    """The same gate list as a QuantumCircuit (handed to candidates as input)."""
    qc = QuantumCircuit(num_qubits)
    for op in ops:
        name, qubits = op[0], list(op[1])
        params = list(op[2]) if len(op) > 2 else []
        getattr(qc, name)(*params, *qubits)
    return qc
