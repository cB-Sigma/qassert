# Circuits for tests/test_zx.py

Pairs of circuits that are equal up to a global phase, exactly: a random
Clifford+T circuit and what an optimiser made of it.

- `pyzx<i>_original.qasm` and `pyzx<i>_full_reduce.qasm`, `_basic.qasm`,
  `_full_optimize.qasm`: PyZX 0.10.9 (`full_reduce` and `extract_circuit`,
  `basic_optimization`, `full_optimize`) on `CNOT_HAD_PHASE_circuit` with 5, 8
  and 12 qubits.
- `qiskit<i>_original.qasm` and `qiskit<i>_level3.qasm`: Qiskit 2.6.3,
  `transpile(..., basis_gates=[h, s, sdg, t, tdg, cx, x, z],
  optimization_level=3)`, on 5, 12 and 40 qubits. (Qiskit re-synthesises some
  single-qubit runs approximately, to about `1e-12`; such a pair is not
  exactly equal and has no rewrite proof. These three are exact.)

They are stored so that the tests do not depend on the optimiser's version.
