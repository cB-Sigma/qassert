"""`qassert lint`: rules (one positive and one negative fixture each at least), import aliases,
target versions, autofix, notebooks, SARIF, CLI, MCP and the pytest helper."""

from __future__ import annotations

import ast
import importlib
import io
import json
import re
import sys
import warnings
from pathlib import Path

import pytest

from qassert import lint
from qassert.cli import main
from qassert.lint import RULES, lint_paths, lint_source, to_sarif
from qassert.lint import rules as rules_module

ROOT = Path(__file__).resolve().parents[1]
#: Fixed targets, so the tests do not depend on what is installed next to qassert.
TARGET = {"qiskit_version": "2.6", "package_versions": {"qiskit-ibm-runtime": "0.53", "qiskit-ibm-provider": "0.11"}}

HEAD = "from qiskit import QuantumCircuit, transpile\n"
RT = "from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, EstimatorV2\nservice = QiskitRuntimeService()\n"
V2 = ("from qiskit import QuantumCircuit\n"
      "from qiskit.primitives import StatevectorSampler, StatevectorEstimator\n"
      "sampler = StatevectorSampler()\nestimator = StatevectorEstimator()\nqc = QuantumCircuit(2)\n")


def codes(source: str, **kw) -> list[str]:
    options = {**TARGET, **kw}
    return [f.code for f in lint_source(source, **options).findings]


def findings(source: str, **kw) -> list[dict]:
    options = {**TARGET, **kw}
    return lint_source(source, **options).to_dict()["findings"]


# --------------------------------------------------------------------------------------------
# One table for every rule: sources that must fire it, and close relatives that must not.
# --------------------------------------------------------------------------------------------

CASES: dict[str, dict[str, list[str]]] = {
    "QL001": {
        "pos": ["from qiskit import execute\n", "import qiskit\nqiskit.execute(None, None)\n",
                "from qiskit.execute_function import execute\n", "from qiskit import *\nexecute(1, 2)\n"],
        "neg": ["from mylib import execute\nexecute()\n", "def execute(a): ...\nexecute(1)\n",
                "import qiskit\ncursor = object()\ncursor.execute('select 1')\n",
                "from qiskit import *\ndef execute(a, b): ...\nexecute(1, 2)\n"],
    },
    "QL002": {
        "pos": ["from qiskit import Aer\n", "import qiskit as qk\nb = qk.Aer.get_backend('aer_simulator')\n"],
        "neg": ["from qiskit_aer import Aer\n", "from qiskit_aer import AerSimulator\nAer = AerSimulator\n"],
    },
    "QL003": {
        "pos": ["from qiskit import BasicAer\n", "from qiskit.providers.basicaer import QasmSimulatorPy\n"],
        "neg": ["from qiskit.providers.basic_provider import BasicProvider, BasicSimulator\n"],
    },
    "QL004": {
        "pos": ["from qiskit import IBMQ\nIBMQ.load_account()\n", "from qiskit.providers.ibmq import least_busy\n"],
        "neg": ["from qiskit_ibm_runtime import QiskitRuntimeService\n", "IBMQ = 1\nprint(IBMQ)\n"],
    },
    "QL005": {
        "pos": ["from qiskit.providers.aer import AerSimulator\n", "import qiskit.providers.aer.noise as noise\n",
                "from qiskit.providers.aer.noise import NoiseModel\n", "from qiskit.providers import aer\n",
                "import qiskit\nsim = qiskit.providers.aer.AerSimulator()\n"],
        "neg": ["from qiskit_aer import AerSimulator\nfrom qiskit_aer.noise import NoiseModel\n",
                "from qiskit.providers import BackendV2\n"],
    },
    "QL006": {
        "pos": ["from qiskit.opflow import X, Z, I, PauliSumOp\n", "import qiskit.opflow as opflow\n"],
        "neg": ["from qiskit.quantum_info import SparsePauliOp\n"],
    },
    "QL007": {
        "pos": ["from qiskit.algorithms import VQE\n", "from qiskit.algorithms.optimizers import COBYLA\n"],
        "neg": ["from qiskit_algorithms import VQE\nfrom qiskit_algorithms.optimizers import COBYLA\n"],
    },
    "QL008": {
        "pos": ["from qiskit.utils import QuantumInstance\n", "from qiskit.utils import algorithm_globals\n"],
        "neg": ["from qiskit.utils import optionals, parallel_map\n"],
    },
    "QL009": {
        "pos": ["from qiskit.extensions import UnitaryGate\n", "from qiskit.extensions import Snapshot\n",
                "from qiskit.extensions.unitary import UnitaryGate\n"],
        "neg": ["from qiskit.circuit.library import UnitaryGate, Initialize\n"],
    },
    "QL010": {
        "pos": ["from qiskit.tools.monitor import job_monitor\n", "from qiskit.tools.visualization import plot_histogram\n",
                "from qiskit.tools import parallel_map\n", "from qiskit.tools.jupyter import *\n"],
        "neg": ["from qiskit.visualization import plot_histogram\n", "import tools\nfrom tools.monitor import x\n"],
    },
    "QL011": {
        "pos": ["from qiskit.test import QiskitTestCase\n", "from qiskit.test.mock import FakeVigo\n"],
        "neg": ["from unittest import TestCase\n"],
    },
    "QL012": {
        "pos": ["from qiskit.providers.fake_provider import FakeManila\n",
                "from qiskit.providers.fake_provider import FakeSherbrooke, GenericBackendV2\n",
                "from qiskit.providers import fake_provider\nb = fake_provider.FakeProvider()\n"],
        "neg": ["from qiskit.providers.fake_provider import GenericBackendV2\n",
                "from qiskit_ibm_runtime.fake_provider import FakeManilaV2\n"],
    },
    "QL013": {
        "pos": ["from qiskit.quantum_info.synthesis import OneQubitEulerDecomposer\n",
                "from qiskit.quantum_info.synthesis.two_qubit_decompose import TwoQubitBasisDecomposer\n"],
        "neg": ["from qiskit.synthesis import OneQubitEulerDecomposer\n", "from qiskit.quantum_info import Operator\n"],
    },
    "QL014": {
        "pos": [HEAD + "qc = QuantumCircuit(2)\nprint(qc.qasm())\n",
                HEAD + "def dump(c: QuantumCircuit):\n    return c.qasm()\n"],
        "neg": [HEAD + "from qiskit import qasm2\nqc = QuantumCircuit(2)\nprint(qasm2.dumps(qc))\n",
                "import qiskit\ndef dump(c):\n    return c.qasm()\n"],
    },
    "QL015": {
        "pos": [HEAD + "qc = QuantumCircuit(3)\nqc.cnot(0, 1)\n", HEAD + "qc = QuantumCircuit(3)\nqc.toffoli(0, 1, 2)\n",
                HEAD + "qc = QuantumCircuit(3)\nqc.fredkin(0, 1, 2)\n", HEAD + "qc = QuantumCircuit(3)\nqc.mct([0, 1], 2)\n",
                HEAD + "qc = QuantumCircuit(3)\nqc.i(0)\n",
                HEAD + "QuantumCircuit(2).cnot(0, 1)\n"],
        "neg": [HEAD + "qc = QuantumCircuit(3)\nqc.cx(0, 1)\nqc.ccx(0, 1, 2)\nqc.cswap(0, 1, 2)\nqc.mcx([0, 1], 2)\nqc.id(0)\n",
                "from braket.circuits import Circuit\nc = Circuit()\nc.cnot(0, 1)\nc.i(0)\n",
                # a name that is sometimes not a circuit: not proven, and `.i` is never reported unproven
                HEAD + "qc = QuantumCircuit(2)\nqc = object()\nqc.i(0)\n"],
    },
    "QL016": {
        "pos": [HEAD + "qc = QuantumCircuit(1)\nbound = qc.bind_parameters({})\n",
                "from qiskit.circuit.library import RealAmplitudes\nansatz = RealAmplitudes(2)\nb = ansatz.bind_parameters([0.1] * 4)\n"],
        "neg": [HEAD + "qc = QuantumCircuit(1)\nbound = qc.assign_parameters({})\n"],
    },
    "QL017": {
        "pos": [HEAD + "qc = QuantumCircuit(3)\nqc.u1(0.1, 0)\n", HEAD + "qc = QuantumCircuit(3)\nqc.u2(0.1, 0.2, 0)\n",
                HEAD + "qc = QuantumCircuit(3)\nqc.u3(0.1, 0.2, 0.3, 0)\n", HEAD + "qc = QuantumCircuit(3)\nqc.cu1(0.1, 0, 1)\n",
                HEAD + "qc = QuantumCircuit(3)\nqc.cu3(0.1, 0.2, 0.3, 0, 1)\n",
                HEAD + "qc = QuantumCircuit(3)\nqc.mcu1(0.1, [0, 1], 2)\n"],
        "neg": [HEAD + "qc = QuantumCircuit(3)\nqc.p(0.1, 0)\nqc.u(0.1, 0.2, 0.3, 0)\nqc.cp(0.1, 0, 1)\nqc.cu(0.1, 0.2, 0.3, 0, 0, 1)\n"],
    },
    "QL018": {
        "pos": [HEAD + "qc = QuantumCircuit(2)\nqc.diagonal([1, 1, 1, -1], [0, 1])\n",
                HEAD + "qc = QuantumCircuit(2)\nqc.isometry([1, 0], [0], [])\n",
                HEAD + "qc = QuantumCircuit(2)\nqc.snapshot('a')\n", HEAD + "qc = QuantumCircuit(2)\nqc.squ([[1, 0], [0, 1]], 0)\n"],
        "neg": ["import numpy as np\nm = np.eye(2)\nd = m.diagonal()\n",
                HEAD + "from qiskit.circuit.library import DiagonalGate\nqc = QuantumCircuit(2)\nqc.append(DiagonalGate([1, 1, 1, -1]), [0, 1])\n"],
    },
    "QL019": {
        "pos": ["from qiskit.transpiler.passes import Unroller\n",
                "from qiskit.transpiler import passes\np = passes.NoiseAdaptiveLayout(None)\n"],
        "neg": ["from qiskit.transpiler.passes import BasisTranslator, VF2Layout\n"],
    },
    "QL020": {
        "pos": ["from qiskit.aqua import QuantumInstance\n", "from qiskit.aqua.algorithms import VQE\n",
                "from qiskit.chemistry.drivers import PySCFDriver\n", "from qiskit.optimization import QuadraticProgram\n"],
        "neg": ["from qiskit_nature.second_q.drivers import PySCFDriver\nfrom qiskit_optimization import QuadraticProgram\n"],
    },
    "QL021": {
        "pos": ["from qiskit.ignis.mitigation.measurement import complete_meas_cal\n", "import qiskit.ignis\n"],
        "neg": ["from qiskit_experiments.library import StateTomography\n"],
    },
    "QL030": {
        "pos": [HEAD + "qc = QuantumCircuit(1, 1)\nqc.x(0).c_if(0, 1)\n",
                "from qiskit.circuit.library import XGate\ng = XGate().c_if(None, 1)\n"],
        "neg": [HEAD + "qc = QuantumCircuit(1, 1)\nwith qc.if_test((qc.clbits[0], 1)):\n    qc.x(0)\n",
                "class Thing:\n    def c_if(self, a, b): ...\nThing().c_if(0, 1)\n"],
    },
    "QL031": {
        "pos": [HEAD + "qc = QuantumCircuit(1, 1)\nfor inst in qc.data:\n    print(inst.operation.condition)\n",
                HEAD + "def bits(gate):\n    return gate.condition_bits\n"],
        "neg": [HEAD + "from qiskit.circuit import IfElseOp\nqc = QuantumCircuit(1, 1)\nfor inst in qc.data:\n"
                       "    if isinstance(inst.operation, IfElseOp):\n        print(inst.operation.condition)\n",
                "class Rule:\n    condition = None\nr = Rule()\nprint(r.operation.condition if False else r.condition)\n"],
    },
    "QL032": {
        "pos": ["from qiskit.primitives import Sampler\n", "from qiskit.primitives import Estimator as E\n",
                "from qiskit.primitives import BackendSampler, BackendEstimator\n",
                "import qiskit.primitives as prim\ns = prim.Sampler()\n", "from qiskit.primitives import BaseSampler\n"],
        "neg": ["from qiskit.primitives import StatevectorSampler, StatevectorEstimator, BackendSamplerV2\n",
                "from qiskit.primitives import BaseSamplerV1, BaseSamplerV2, SamplerResult\n",
                "from qiskit_aer.primitives import Sampler\n"],
    },
    "QL033": {
        "pos": ["from qiskit import pulse\n", "import qiskit.pulse as pulse\n", "from qiskit import schedule\n",
                "from qiskit.pulse import Schedule, DriveChannel\n",
                HEAD + "qc = QuantumCircuit(1)\nqc.add_calibration('x', [0], None)\n",
                HEAD + "qc = QuantumCircuit(1)\nprint(qc.calibrations)\n",
                "from qiskit.transpiler.passes import RZXCalibrationBuilder\n"],
        "neg": ["from qiskit.circuit import Delay\n", "class Dev:\n    calibrations = {}\nprint(Dev().calibrations)\n"],
    },
    "QL034": {
        "pos": ["from qiskit import assemble\n", "from qiskit.compiler import assemble\n",
                "from qiskit.qobj import QasmQobj\n", "import qiskit\nq = qiskit.assemble([])\n"],
        "neg": ["from qiskit import transpile\nfrom qiskit.compiler import transpile as t2\n"],
    },
    "QL035": {
        "pos": ["from qiskit.providers import BackendV1\n", "from qiskit.providers.models import BackendConfiguration\n",
                "from qiskit.providers.fake_provider import Fake5QV1\n", "from qiskit.providers import BackendV2Converter\n"],
        "neg": ["from qiskit.providers import BackendV2, Options\n"],
    },
    "QL036": {
        "pos": [HEAD + "t = transpile(QuantumCircuit(1), backend_properties=None)\n",
                "from qiskit.compiler import transpile as tp\nt = tp([], instruction_durations=[])\n",
                "from qiskit.transpiler import generate_preset_pass_manager\npm = generate_preset_pass_manager(1, timing_constraints=None)\n",
                "import qiskit\nqiskit.transpile([], inst_map=None)\n"],
        "neg": [HEAD + "t = transpile(QuantumCircuit(1), basis_gates=['cx', 'u'], optimization_level=1)\n",
                "def transpile(c, backend_properties=None): ...\ntranspile(1, backend_properties=2)\n"],
    },
    "QL037": {
        "pos": ["from qiskit.transpiler.passes import StochasticSwap\n", "from qiskit.transpiler.passes import CXCancellation\n",
                "from qiskit.transpiler.passes import ALAPSchedule, DynamicalDecoupling\n"],
        "neg": ["from qiskit.transpiler.passes import SabreSwap, InverseCancellation, PadDynamicalDecoupling\n"],
    },
    "QL038": {
        "pos": ["from qiskit.circuit.classicalfunction import classical_function\n",
                "from qiskit.result import LocalReadoutMitigator\n", "from qiskit.result.mitigation.utils import x\n"],
        "neg": ["from qiskit.result import Result, Counts\n"],
    },
    "QL039": {
        "pos": ["from qiskit.circuit.library import QFT\n", "from qiskit.circuit.library import TwoLocal, RealAmplitudes\n",
                "import qiskit.circuit.library as lib\na = lib.EfficientSU2(2)\n"],
        "neg": ["from qiskit.circuit.library import QFTGate, real_amplitudes, efficient_su2, n_local\n"],
    },
    "QL050": {
        "pos": ["from qiskit_ibm_provider import IBMProvider\n", "import qiskit_ibm_provider\n"],
        "neg": ["from qiskit_ibm_runtime import QiskitRuntimeService\n"],
    },
    "QL051": {
        "pos": [RT + "backend = service.backend('ibm_fez')\njob = backend.run([])\n",
                RT + "job = service.least_busy(operational=True).run([])\n",
                "import qiskit_ibm_runtime as rt\nb = rt.QiskitRuntimeService().backend('x')\nb.run([])\n"],
        "neg": ["from qiskit_aer import AerSimulator\nbackend = AerSimulator()\njob = backend.run([])\n",
                "from qiskit_ibm_runtime import QiskitRuntimeService\nservice = QiskitRuntimeService(channel='local')\n"
                "backend = service.backend('fake_manila')\nbackend.run([])\n",
                RT + "from qiskit_aer import AerSimulator\nbackend = service.backend('x')\nbackend = AerSimulator()\nbackend.run([])\n",
                "def go(backend):\n    return backend.run([])\n"],
    },
    "QL052": {
        "pos": ["name = 'ibmq_qasm_simulator'\n", RT + "b = service.backend('ibmq_qasm_simulator')\n",
                "def run(circuit, backend_name='ibmq_qasm_simulator'): ...\n", "connect(backend=\"ibmq_qasm_simulator\")\n"],
        "neg": ['"""Do not use ibmq_qasm_simulator."""\n', "name = 'ibm_fez'\n# ibmq_qasm_simulator\n",
                "'ibmq_qasm_simulator'\n", "msg = 'ibmq_qasm_simulator was retired'\n",
                "def ok(name):\n    return name != 'ibmq_qasm_simulator' and name not in ['ibmq_qasm_simulator']\n"],
    },
    "QL053": {
        "pos": ["from qiskit_ibm_runtime import QiskitRuntimeService\ns = QiskitRuntimeService(channel='ibm_quantum', token='x')\n",
                "from qiskit_ibm_runtime import QiskitRuntimeService\nQiskitRuntimeService.save_account(channel=\"ibm_quantum\", token='x')\n"],
        "neg": ["from qiskit_ibm_runtime import QiskitRuntimeService\ns = QiskitRuntimeService(channel='ibm_quantum_platform')\n",
                "def connect(channel): ...\nconnect(channel='ibm_quantum')\n"],
    },
    "QL054": {
        "pos": [RT + "b = service.backend('x')\ns = SamplerV2(backend=b)\n",
                "from qiskit_ibm_runtime import Session, Estimator\nwith Session(backend=None) as session:\n    e = Estimator(session=session)\n",
                RT + "s = SamplerV2(backend='ibm_fez')\n"],
        "neg": [RT + "b = service.backend('x')\ns = SamplerV2(mode=b)\ne = EstimatorV2(b)\n",
                "from qiskit.primitives import BackendSamplerV2\ns = BackendSamplerV2(backend=None)\n"],
    },
    "QL055": {
        "pos": [RT + "b = service.get_backend('ibm_fez')\n",
                "from qiskit_ibm_runtime import QiskitRuntimeService\nb = QiskitRuntimeService().get_backend('x')\n"],
        "neg": ["from qiskit_aer import Aer\nb = Aer.get_backend('aer_simulator')\n",
                "from qiskit.providers.basic_provider import BasicProvider\nb = BasicProvider().get_backend('basic_simulator')\n",
                RT + "b = service.backend('ibm_fez')\n"],
    },
    "QL056": {
        "pos": ["from qiskit_ibm_runtime import SamplerV1\n", "from qiskit_ibm_runtime import EstimatorV1 as Estimator\n"],
        "neg": ["from qiskit_ibm_runtime import SamplerV2, EstimatorV2, Sampler, Estimator\n"],
    },
    "QL070": {
        "pos": [V2 + "result = sampler.run([qc]).result()\nprint(result.quasi_dists[0])\n",
                V2 + "job = sampler.run([qc])\nresult = job.result()\ncounts = result.get_counts()\n",
                V2 + "pub = sampler.run([qc]).result()[0]\nprint(pub.quasi_dists)\n",
                V2 + "ev = estimator.run([(qc, 'ZZ')]).result().values[0]\n",
                V2 + "r = estimator.run([(qc, 'ZZ')]).result()\nprint(r[0].values)\n",
                "from qiskit_ibm_runtime import Sampler\ns = Sampler(mode=None)\nprint(s.run([]).result().quasi_dists)\n"],
        "neg": [V2 + "result = sampler.run([qc]).result()\nprint(result[0].data.meas.get_counts())\n",
                V2 + "r = estimator.run([(qc, 'ZZ')]).result()\nprint(r[0].data.evs, r[0].data.values())\n",
                # an Aer / backend result does have get_counts
                "from qiskit_aer import AerSimulator\nresult = AerSimulator().run([]).result()\nprint(result.get_counts())\n",
                # the V1 Aer sampler does have quasi_dists
                "from qiskit_aer.primitives import Sampler\nprint(Sampler().run([]).result().quasi_dists)\n",
                # unknown provenance
                "def show(result):\n    return result.quasi_dists\n"],
    },
    "QL071": {
        "pos": [V2 + "job = sampler.run(qc)\n", V2 + "job = sampler.run(circuits=[qc])\n",
                V2 + "job = estimator.run(qc, 'ZZ')\n", V2 + "job = estimator.run([qc], ['ZZ'], [[0.1]])\n",
                V2 + "job = estimator.run(circuits=[qc], observables=['ZZ'])\n",
                V2 + "job = sampler.run([qc], [[0.1]])\n"],
        "neg": [V2 + "job = sampler.run([qc], shots=100)\njob2 = sampler.run([(qc, [0.1])])\n",
                V2 + "job = estimator.run([(qc, 'ZZ')], precision=0.01)\n",
                V2 + "pubs = [qc]\njob = sampler.run(pubs)\n",
                "from qiskit_aer import AerSimulator\nfrom qiskit import QuantumCircuit\nqc = QuantumCircuit(1)\nAerSimulator().run(qc)\n"],
    },
    "QL072": {
        "pos": [HEAD + "qc = QuantumCircuit(2, 2)\nqc.h(0)\nqc.measure_all()\n",
                "from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister\n"
                "qc = QuantumCircuit(QuantumRegister(2, 'q'), ClassicalRegister(2, 'out'))\nqc.measure_all()\n",
                HEAD + "def build():\n    qc = QuantumCircuit(3, 3)\n    qc.h(0)\n    qc.measure_all()\n    return qc\n"],
        "neg": [HEAD + "qc = QuantumCircuit(2)\nqc.measure_all()\n",
                HEAD + "qc = QuantumCircuit(2, 2)\nqc.measure_all(add_bits=False)\n",
                HEAD + "qc = QuantumCircuit(2, 2)\nqc.measure(0, 0)\nqc.measure_all()\n",
                HEAD + "qc = QuantumCircuit(2, 0)\nqc.measure_all()\n",
                HEAD + "n = 2\nqc = QuantumCircuit(n, n)\nqc.measure_all()\n",
                HEAD + "def prepare(c): ...\nqc = QuantumCircuit(2, 2)\nprepare(qc)\nqc.measure_all()\n",
                HEAD + "qc = QuantumCircuit(2, 2)\nwith qc.if_test((qc.clbits[0], 1)):\n    qc.x(0)\nqc.measure_all()\n"],
    },
    "QL073": {
        "pos": [V2 + "c2 = QuantumCircuit(2, 2)\nc2.measure([0, 1], [0, 1])\nres = sampler.run([c2]).result()\nprint(res[0].data.meas.get_counts())\n",
                V2 + "c2 = QuantumCircuit(2)\nc2.measure_all()\nres = sampler.run([c2]).result()\nprint(res[0].data.c.get_counts())\n",
                V2 + "c2 = QuantumCircuit(2)\nc2.measure_all()\nisa = transpile_ok = c2.copy()\njob = sampler.run([(isa, None)])\n"
                     "pub = job.result()[0]\nprint(pub.data.c0.get_counts())\n".replace("isa = transpile_ok = ", "isa = "),
                "from qiskit import QuantumCircuit, ClassicalRegister, QuantumRegister, transpile\n"
                "from qiskit.primitives import StatevectorSampler\n"
                "cr = ClassicalRegister(2, 'out')\nc2 = QuantumCircuit(QuantumRegister(2), cr)\nc2.measure([0, 1], cr)\n"
                "t = transpile(c2)\nr = StatevectorSampler().run([t]).result()\nprint(r[0].data.meas)\n"],
        "neg": [V2 + "c2 = QuantumCircuit(2)\nc2.measure_all()\nres = sampler.run([c2]).result()\nprint(res[0].data.meas.get_counts())\n",
                V2 + "c2 = QuantumCircuit(2, 2)\nc2.measure([0, 1], [0, 1])\nres = sampler.run([c2]).result()\nprint(res[0].data.c.get_counts())\n",
                # registers not knowable: built elsewhere / modified by a helper / pubs not literal
                V2 + "def make(): ...\nc2 = make()\nres = sampler.run([c2]).result()\nprint(res[0].data.foo)\n",
                V2 + "def add(c): ...\nc2 = QuantumCircuit(2, 2)\nadd(c2)\nres = sampler.run([c2]).result()\nprint(res[0].data.foo)\n",
                V2 + "c2 = QuantumCircuit(2, 2)\npubs = [c2] * 3\nres = sampler.run(pubs).result()\nprint(res[1].data.foo)\n",
                V2 + "from mylib import add_measurements\nc2 = QuantumCircuit(2, 2)\nadd_measurements(c2)\n"
                     "res = sampler.run([c2]).result()\nprint(res[0].data.foo)\n",
                V2 + "class Job:\n    def go(self):\n        c2 = QuantumCircuit(2, 2)\n        self.prepare(c2)\n"
                     "        return sampler.run([c2]).result()[0].data.foo\n",
                V2 + "c2 = QuantumCircuit(2, 2)\nc2.add_register(object())\nres = sampler.run([c2]).result()\nprint(res[0].data.foo)\n",
                V2 + "c2 = QuantumCircuit(2, 2)\nalias = c2\nres = sampler.run([c2]).result()\nprint(res[0].data.foo)\n",
                V2 + "c2 = QuantumCircuit(2, 2)\nres = sampler.run([c2]).result()\nprint(res[0].data.keys())\n"],
    },
    "QL074": {
        "pos": [HEAD + "a = QuantumCircuit(1)\nb = QuantumCircuit(1)\na.compose(b)\n",
                HEAD + "a = QuantumCircuit(1)\na.assign_parameters({})\n", HEAD + "a = QuantumCircuit(1)\na.inverse()\n",
                HEAD + "a = QuantumCircuit(1)\na.decompose()\n"],
        "neg": [HEAD + "a = QuantumCircuit(1)\nb = QuantumCircuit(1)\na.compose(b, inplace=True)\na = a.compose(b)\nc = a.inverse()\n",
                HEAD + "a = QuantumCircuit(1)\nprint(a.decompose())\na.decompose().draw()\n",
                "import numpy as np\nm = np.eye(2)\nm.repeat(2)\n",
                HEAD + "a = QuantumCircuit(1)\nflag = True\na.compose(a, inplace=flag)\n"],
    },
    "QL075": {
        "pos": [HEAD + "qc = QuantumCircuit(1)\nm = qc.measure_all()\n", HEAD + "qc = QuantumCircuit(1)\nqc.measure_all().draw()\n",
                HEAD + "qc = QuantumCircuit(1)\nb = qc.assign_parameters({}, inplace=True)\n",
                HEAD + "def f():\n    qc = QuantumCircuit(1)\n    return qc.remove_final_measurements()\n",
                HEAD + "a = QuantumCircuit(1)\na = a.compose(a, inplace=True)\n"],
        "neg": [HEAD + "qc = QuantumCircuit(1)\nqc.measure_all()\nm = qc.measure_all(inplace=False)\n",
                HEAD + "qc = QuantumCircuit(1)\nb = qc.assign_parameters({})\nc = qc.remove_final_measurements(inplace=False)\n",
                "class K:\n    def measure_all(self): return 1\nx = K().measure_all()\n"],
    },
}

POSITIVE = [(rule, src) for rule, case in CASES.items() for src in case["pos"]]
NEGATIVE = [(rule, src) for rule, case in CASES.items() for src in case["neg"]]


def test_every_rule_has_positive_and_negative_fixtures():
    assert set(CASES) == set(RULES) - {"QL900"}
    for rule, case in CASES.items():
        assert case["pos"] and case["neg"], rule


@pytest.mark.parametrize("rule,source", POSITIVE, ids=[f"{r}-{i}" for i, (r, _) in enumerate(POSITIVE)])
def test_rule_fires(rule, source):
    ast.parse(source)
    found = findings(source)
    hits = [f for f in found if f["code"] == rule]
    assert hits, (rule, source, [f["code"] for f in found])
    for f in hits:
        assert f["severity"] in ("error", "warning", "info")
        assert f["message"] and f["hint"] and f["title"] == RULES[rule].title
        loc = f["location"]
        assert loc["path"] == "<source>" and loc["line"] >= 1 and loc["column"] >= 1
        assert (loc["end_line"], loc["end_column"]) >= (loc["line"], loc["column"])
        assert f["data"]["rule"] == RULES[rule].name
        assert f["data"]["source"].startswith("https://")


@pytest.mark.parametrize("rule,source", NEGATIVE, ids=[f"{r}-{i}" for i, (r, _) in enumerate(NEGATIVE)])
def test_rule_does_not_fire(rule, source):
    ast.parse(source)
    assert rule not in codes(source), (rule, source)


def test_finding_points_at_the_offending_text():
    src = HEAD + "qc = QuantumCircuit(2)\nqc.cnot(0, 1)\n"
    (f,) = findings(src)
    loc = f["location"]
    line = src.split("\n")[loc["line"] - 1]
    assert line[loc["column"] - 1:loc["end_column"] - 1] == "cnot"
    src = "x = 'é'; from qiskit import execute\n"   # columns count characters, not UTF-8 bytes
    (f,) = findings(src)
    assert src[f["location"]["column"] - 1:f["location"]["end_column"] - 1] == "execute"


# --------------------------------------------------------------------------------------------
# Imports, aliases, scopes
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("source,expected", [
    ("import qiskit as qk\nqk.execute(1, 2)\n", ["QL001"]),
    ("from qiskit import execute as run_it\nrun_it(1, 2)\n", ["QL001"]),           # once, at the import
    ("import qiskit\nfrom qiskit import providers\nb = providers.aer.AerSimulator()\n", ["QL005"]),
    ("import qiskit.providers.aer\ns = qiskit.providers.aer.AerSimulator()\n", ["QL005"]),  # not twice
    ("from qiskit import QuantumCircuit as QC\nc = QC(2)\nc.cnot(0, 1)\n", ["QL015"]),
    ("import qiskit.circuit as qcirc\nc = qcirc.QuantumCircuit(2)\nc.cnot(0, 1)\n", ["QL015"]),
    ("from qiskit.circuit.quantumcircuit import QuantumCircuit\nc = QuantumCircuit(2)\nc.toffoli(0, 1, 1)\n", ["QL015"]),
    ("from qiskit import *\nqc = QuantumCircuit(2)\nqc.cnot(0, 1)\nb = Aer.get_backend('x')\n", ["QL015", "QL002"]),
    ("import qiskit as q\nimport qiskit.primitives as p\nx = p.Sampler()\ny = q.primitives.Estimator()\n",
     ["QL032", "QL032"]),
    ("from qiskit import opflow as of\nz = of.Z\n", ["QL006"]),
    ("from qiskit.opflow import X, Y, Z\n", ["QL006"]),                          # one finding per statement
])
def test_aliases_and_attribute_chains(source, expected):
    assert sorted(c for c in codes(source)) == sorted(expected)


def test_grouped_import_lists_the_names():
    (f,) = findings("from qiskit.opflow import X, Y, Z\n")
    assert f["data"]["imported_names"] == ["X", "Y", "Z"] and f["data"]["symbol"] == "qiskit.opflow"


@pytest.mark.parametrize("source", [
    # an import the code is prepared to fail
    "try:\n    from qiskit import Aer\nexcept ImportError:\n    from qiskit_aer import Aer\nb = Aer.get_backend('x')\n",
    "try:\n    from qiskit.providers.aer import AerSimulator\nexcept Exception:\n    AerSimulator = None\n",
    "try:\n    import qiskit.providers.aer\nexcept ModuleNotFoundError:\n    pass\nelse:\n    s = qiskit.providers.aer.AerSimulator()\n",
    # rebinding: the name is not (only) the removed thing
    "from qiskit import transpile\ndef execute(c, b):\n    return b.run(transpile(c, b))\nexecute(1, 2)\n",
    "import qiskit\nqiskit = None\nqiskit.execute\n",
    # a parameter shadows the module-level circuit
    "from qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\ndef f(qc):\n    qc.i(0)\n",
    # two star imports: the origin of a bare name is not known
    "from qiskit import *\nfrom mylib import *\nexecute(1, 2)\n",
    # relative import of a module that happens to be called qiskit
    "from .qiskit import execute\n",
])
def test_no_finding_when_the_source_does_not_prove_it(source):
    assert codes(source) == []


@pytest.mark.parametrize("source,expected", [
    # code that is explicitly written for several Qiskit versions is left alone ...
    ("import qiskit\nif qiskit.__version__ < '1.0':\n    from qiskit import execute\nelse:\n    from qiskit import transpile\n", []),
    ("import sys\nfrom qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\nOLD_VERSION = False\n"
     "if OLD_VERSION:\n    qc.cnot(0, 1)\nelse:\n    qc.cx(0, 1)\n", []),
    ("from qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\ntry:\n    qc.cnot(0, 1)\nexcept AttributeError:\n    qc.cx(0, 1)\n", []),
    # ... but only there: the handler, and a try that catches something else, are ordinary code
    ("from qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\ntry:\n    qc.cx(0, 1)\nexcept AttributeError:\n    qc.cnot(0, 1)\n", ["QL015"]),
    ("from qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\ntry:\n    qc.cnot(0, 1)\nexcept ValueError:\n    pass\n", ["QL015"]),
    ("from qiskit import QuantumCircuit\nqc = QuantumCircuit(2)\nif qc.num_qubits > 1:\n    qc.cnot(0, 1)\n", ["QL015"]),
])
def test_version_guards(source, expected):
    assert codes(source) == expected


def test_scopes_class_attributes_and_annotations():
    src = (
        "from qiskit import QuantumCircuit\n"
        "class Builder:\n"
        "    def __init__(self):\n"
        "        self.qc = QuantumCircuit(2)\n"
        "    def entangle(self):\n"
        "        self.qc.cnot(0, 1)\n"                              # proven through self.qc
        "def helper(circuit: QuantumCircuit, other: 'QuantumCircuit', untyped):\n"
        "    circuit.cnot(0, 1)\n"                                  # proven through the annotation
        "    other.toffoli(0, 1, 2)\n"                              # string annotation
        "    untyped.cnot(0, 1)\n"                                  # not proven: info only
        "    local = circuit.copy()\n"
        "    local.mct([0], 1)\n"                                   # derived circuit
        "qc = QuantumCircuit(2)\n"
        "qc = qc.compose(qc)\n"                                     # self-reference keeps the kind
        "qc.fredkin(0, 1, 1)\n"
    )
    by_line = {f["location"]["line"]: f for f in findings(src)}
    assert {n: f["severity"] for n, f in by_line.items()} == {
        6: "error", 8: "error", 9: "error", 10: "info", 12: "error", 15: "error"}
    assert by_line[10]["data"]["receiver_proven"] is False and by_line[10]["data"]["fixable"] is False


def test_unproven_receiver_is_silent_next_to_another_framework():
    src = "import qiskit\nfrom braket.circuits import Circuit\ndef f(c):\n    c.cnot(0, 1)\n"
    assert codes(src) == []
    assert codes("import qiskit\ndef f(c):\n    c.cnot(0, 1)\n") == ["QL015"]
    assert codes("def f(c):\n    c.cnot(0, 1)\n") == []          # no qiskit import at all


def test_c_if_hint_contains_the_rewrite():
    (f,) = findings(HEAD + "qc = QuantumCircuit(1, 1)\nqc.x(0).c_if(0, 1)\n")
    assert f["data"]["rewrite"] == "with qc.if_test((qc.clbits[0], 1)):\n    qc.x(0)"
    assert "if_test" in f["hint"]


# --------------------------------------------------------------------------------------------
# Target versions
# --------------------------------------------------------------------------------------------

@pytest.mark.parametrize("source,rule,versions", [
    ("from qiskit import execute\n", "QL001", {"0.45": None, "0.46": "warning", "1.0": "error", "2.3.1": "error"}),
    (HEAD + "qc = QuantumCircuit(1)\nqc.cnot(0, 0)\n", "QL015", {"0.44": None, "0.45": "warning", "1.0": "error"}),
    (HEAD + "qc = QuantumCircuit(1, 1)\nqc.x(0).c_if(0, 1)\n", "QL030", {"1.2": None, "1.3": "warning", "1.4.2": "warning", "2.0": "error"}),
    ("from qiskit.primitives import Sampler\n", "QL032", {"1.1": None, "1.2": "warning", "2.0": "error"}),
    ("from qiskit.circuit.library import QFT\n", "QL039", {"2.0": None, "2.1": "warning", "2.6": "warning", "3.0": "error"}),
    ("from qiskit.transpiler.passes import CXCancellation\n", "QL037", {"1.0": None, "1.1": "warning", "2.0": "error"}),
    ("from qiskit.transpiler.passes import StochasticSwap\n", "QL037", {"1.2": None, "1.3": "warning", "2.0": "error"}),
    (V2 + "r = sampler.run([qc]).result().quasi_dists\n", "QL070", {"0.46": None, "1.0": "error"}),
])
def test_rules_follow_the_target_version(source, rule, versions):
    for version, severity in versions.items():
        got = [f["severity"] for f in findings(source, qiskit_version=version) if f["code"] == rule]
        assert got == ([severity] if severity else []), (version, got)


def test_other_packages_have_their_own_target():
    src = RT + "backend = service.backend('x')\njob = backend.run([])\n"

    def severity(version):
        got = lint_source(src, qiskit_version="2.0", package_versions={"qiskit-ibm-runtime": version})
        return [f.severity for f in got.findings if f.code == "QL051"]

    assert severity("0.22") == [] and severity("0.23") == ["warning"] and severity("0.35") == ["error"]
    # the unversioned runtime Sampler is only known to be V2 from 0.28
    src = "from qiskit_ibm_runtime import Sampler\nr = Sampler().run([]).result().quasi_dists\n"
    assert "QL070" not in codes(src, package_versions={"qiskit-ibm-runtime": "0.27"})
    assert "QL070" in codes(src, package_versions={"qiskit-ibm-runtime": "0.28"})


def test_default_target_is_the_installed_qiskit():
    from importlib.metadata import version

    result = lint_source("x = 1\n")
    assert result.details["target"]["qiskit"] == {"version": version("qiskit"), "source": "installed"}
    result = lint_source("x = 1\n", qiskit_version="1.4")
    assert result.details["target"]["qiskit"] == {"version": "1.4", "source": "option"}
    assert "target Qiskit 1.4" in result.summary


def test_default_target_without_qiskit_is_the_latest_known(monkeypatch):
    from qassert.lint import _engine

    monkeypatch.setattr(_engine, "_installed", lambda package: None)
    result = lint_source("from qiskit import execute\n")
    assert result.details["target"]["qiskit"] == {"version": lint.LATEST_QISKIT, "source": "default"}
    assert result.details["target"]["qiskit-ibm-runtime"] == {"version": "latest", "source": "default"}
    assert result.verdict == "fail"


@pytest.mark.parametrize("options", [
    {"qiskit_version": "latest"}, {"package_versions": {"numpy": "2.0"}}, {"select": ["QL999"]},
    {"ignore": "nope"}, {"fail_on": "sometimes"}, {"kind": "jupyter"},
])
def test_bad_options_are_input_errors(options):
    result = lint_source("x = 1\n", **options)
    assert result.verdict == "error" and result.findings[0].code == "QA904"
    json.dumps(result.to_dict())


# --------------------------------------------------------------------------------------------
# Result shape, verdicts, selection
# --------------------------------------------------------------------------------------------

def test_result_shape_matches_the_other_checks():
    d = lint_source("from qiskit import execute\n", filename="a.py", **TARGET).to_dict()
    assert list(d) == ["tool", "qassert_version", "verdict", "confidence", "summary", "metrics", "findings", "details"]
    assert d["tool"] == "lint" and d["verdict"] == "fail" and d["confidence"] == "none"
    assert d["metrics"] == {"files": 1, "files_linted": 1, "findings": 1, "errors": 1, "warnings": 0, "infos": 0,
                            "fixable": 0}
    (f,) = d["findings"]
    assert set(f) == {"code", "title", "severity", "message", "hint", "location", "data"}
    assert f["location"] == {"path": "a.py", "line": 1, "column": 20, "end_line": 1, "end_column": 27}
    assert f["data"]["deprecated_in"] == "0.46" and f["data"]["removed_in"] == "1.0" and f["data"]["status"] == "removed"
    assert d["details"]["files"] == [{"path": "a.py", "kind": "python", "status": "ok", "findings": 1}]
    assert d["details"]["fail_on"] == "warning" and "QL001" in d["details"]["rules"]
    assert json.loads(json.dumps(d)) == d
    assert "QL001" in str(lint_source("from qiskit import execute\n"))


def test_verdicts_and_fail_on():
    clean = lint_source("from qiskit import QuantumCircuit\nqc = QuantumCircuit(1)\nqc.h(0)\n", **TARGET)
    assert clean.verdict == "pass" and clean.ok and "no Qiskit drift" in clean.summary
    warn = "from qiskit.circuit.library import QFT\n"
    assert lint_source(warn, **TARGET).verdict == "fail"
    assert lint_source(warn, fail_on="error", **TARGET).verdict == "pass"
    info = "import qiskit\ndef f(c):\n    c.cnot(0, 1)\n"
    assert lint_source(info, **TARGET).verdict == "pass" and lint_source(info, **TARGET).metrics["infos"] == 1
    assert lint_source(info, fail_on="info", **TARGET).verdict == "fail"
    assert lint_source("from qiskit import execute\n", fail_on="never", **TARGET).verdict == "pass"
    bad = lint_source("def broken(:\n", filename="bad.py")
    assert bad.verdict == "error" and bad.findings[0].code == "QA904"
    assert bad.findings[0].location == {"path": "bad.py", "line": 1, "column": 12}


def test_select_and_ignore_by_id_or_name():
    src = "from qiskit import execute, Aer\n"
    assert codes(src) == ["QL001", "QL002"]
    assert codes(src, select=["QL002"]) == ["QL002"]
    assert codes(src, select="removed-execute") == ["QL001"]
    assert codes(src, ignore=["ql001", "removed-qiskit-aer-alias"]) == []


def test_modern_code_is_clean():
    src = '''
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile, qasm2, qasm3
from qiskit.circuit import Parameter
from qiskit.circuit.library import QFTGate, UnitaryGate, efficient_su2, real_amplitudes
from qiskit.primitives import StatevectorSampler, StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp, Statevector, Operator
from qiskit.transpiler import generate_preset_pass_manager
from qiskit.providers.fake_provider import GenericBackendV2
from qiskit_aer import AerSimulator
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, EstimatorV2, Session

theta = Parameter("t")
qc = QuantumCircuit(2)
qc.h(0); qc.cx(0, 1); qc.rz(theta, 1)
bound = qc.assign_parameters({theta: 0.3})
bound.measure_all()
backend = GenericBackendV2(num_qubits=5)
pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
isa = pm.run(bound)
result = StatevectorSampler().run([isa], shots=1000).result()
counts = result[0].data.meas.get_counts()
ev = StatevectorEstimator().run([(qc, SparsePauliOp("ZZ"), [0.3])]).result()[0].data.evs
sim = AerSimulator()
print(sim.run(transpile(bound, sim)).result().get_counts(), qasm2.dumps(qc.assign_parameters([0.1])))

dyn = QuantumCircuit(QuantumRegister(2, "q"), ClassicalRegister(2, "c"))
dyn.h(0); dyn.measure(0, 0)
with dyn.if_test((dyn.clbits[0], 1)):
    dyn.x(1)
dyn.measure(1, 1)

service = QiskitRuntimeService()
ibm = service.least_busy(operational=True, simulator=False)
with Session(backend=ibm) as session:
    sampler = SamplerV2(mode=session)
    job = sampler.run([generate_preset_pass_manager(1, backend=ibm).run(dyn)])
    print(job.result()[0].data.c.get_counts())
'''
    result = lint_source(src, **TARGET)
    assert result.verdict == "pass" and result.findings == [], [f.to_dict() for f in result.findings]


def test_qassert_own_sources_are_clean():
    result = lint_paths([str(ROOT / "src")], **TARGET)
    assert result.verdict == "pass" and result.metrics["findings"] == 0 and result.metrics["files"] > 40


def test_never_crashes_on_odd_input():
    deep = "x = " + " + ".join(["1"] * 6000) + "\nfrom qiskit import execute\n"
    got = lint_source(deep, **TARGET)
    assert got.verdict in ("fail", "error")          # analysed, or declined as too deep: never an exception
    for text in ["", "\n", "\ufeffx = 1\n", "x = 1\r\nfrom qiskit import execute\r\n", "\x00", "print 'python 2'\n",
                 "async def f():\n    await g()\n", "match x:\n    case [a, *rest]:\n        pass\n    case {'k': v, **kw}:\n        pass\n",
                 "class A:\n    x: int\n    def f(self):\n        global y\n        nonlocal_ = lambda q=1, *a, **k: (yield)\n",
                 "{}", "[1, 2]", '{"cells": 3}']:
        d = lint_source(text, **TARGET).to_dict()
        assert d["verdict"] in ("pass", "fail", "error", "inconclusive")
        json.dumps(d)
    with warnings.catch_warnings():
        warnings.simplefilter("error")               # a SyntaxWarning of the linted text must not leak
        assert lint_source("s = '\\e'\n", **TARGET).verdict == "pass"


# --------------------------------------------------------------------------------------------
# Rule table: metadata, documentation, and the installed Qiskit as the ground truth
# --------------------------------------------------------------------------------------------

def test_rule_metadata_is_complete():
    names = set()
    for rule_id, rule in RULES.items():
        assert re.fullmatch(r"QL\d{3}", rule_id) and rule.id == rule_id
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", rule.name) and rule.name not in names
        names.add(rule.name)
        assert rule.title and rule.summary and rule.fix and rule.detection and rule.precision_note
        assert rule.precision in ("exact", "very high", "high")
        assert rule.category in ("removal", "deprecation", "service", "semantic", "meta")
        if rule.category == "removal":
            assert rule.removed_in and rule.sources
        if rule.category == "deprecation":
            assert rule.deprecated_in and rule.sources
        if rule.category in ("semantic", "service", "meta"):
            assert rule.severity in ("error", "warning")
        if rule.category != "meta":
            assert rule.sources and all(s.startswith("https://") for s in rule.sources)
        for version in (rule.deprecated_in, rule.removed_in, rule.since):
            assert version is None or re.fullmatch(r"\d+\.\d+", version)
        json.dumps(rule.to_dict())
    assert {e.rule for e in rules_module.NAMES.values()} <= set(RULES)
    assert lint.rules_table()[0]["id"] == "QL001"


def test_documentation_lists_every_rule():
    text = (ROOT / "docs" / "lint-rules.md").read_text(encoding="utf-8")
    for rule in RULES.values():
        assert f"### {rule.id} `{rule.name}`" in text, rule.id
        section = text.split(f"### {rule.id} `{rule.name}`", 1)[1].split("\n### ", 1)[0]
        for source in rule.sources:
            assert source in section, (rule.id, source)
        for version in (rule.deprecated_in, rule.removed_in):
            if version:
                assert version in section, (rule.id, version)
        assert rule.precision in section


def _exists(dotted: str) -> bool:
    parts = dotted.split(".")
    for n in range(len(parts), 0, -1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                obj = importlib.import_module(".".join(parts[:n]))
        except Exception:
            continue
        try:
            for attr in parts[n:]:
                obj = getattr(obj, attr)
        except AttributeError:
            return False
        return True
    return False


def test_removed_names_are_really_gone_from_the_installed_qiskit():
    """Ground truth: what a rule calls removed in version <= installed must not be importable."""
    from importlib.metadata import version

    from qassert.lint._engine import parse_version

    installed = parse_version(version("qiskit"))
    checked = 0
    for dotted, entry in rules_module.NAMES.items():
        rule = RULES[entry.rule]
        if rule.package != "qiskit":
            continue
        removed = entry.removed_in or rule.removed_in
        if parse_version(removed) <= installed:
            assert not _exists(dotted), f"{dotted} is said to be removed in {removed} but can be imported"
            checked += 1
        else:
            assert _exists(dotted), f"{dotted} is only deprecated at {installed} but cannot be imported"
    assert checked > 40
    from qiskit import QuantumCircuit

    gone = set(rules_module._RENAMES) | (set(rules_module._NO_RENAME))
    for method in gone:
        assert not hasattr(QuantumCircuit, method), method
    for new in {new for _, new in rules_module._RENAMES.values()}:
        assert hasattr(QuantumCircuit, new), new
    for name in rules_module._FAKE_V1 | {"FakeManila", "FakeProvider"}:
        assert not _exists("qiskit.providers.fake_provider." + name)
    # every documented new location exists
    for name in rules_module._EXTENSIONS_MOVED:
        assert _exists(rules_module.moved_to("qiskit.extensions." + name))
    for name in rules_module._SYNTHESIS_MOVED:
        assert _exists(rules_module.moved_to("qiskit.quantum_info.synthesis." + name))
    assert _exists("qiskit.visualization.plot_histogram") and _exists("qiskit.utils.parallel_map")
    import inspect

    import qiskit

    params = inspect.signature(qiskit.transpile).parameters
    assert not set(rules_module._TRANSPILE_KWARGS) & set(params)


def test_semantic_rules_match_the_installed_qiskit():
    """The behaviour QL070-QL075 describe, observed on real objects."""
    from qiskit import QuantumCircuit
    from qiskit.primitives import StatevectorEstimator, StatevectorSampler
    from qiskit.quantum_info import SparsePauliOp

    qc = QuantumCircuit(2, 2)
    qc.h(0)
    assert qc.compose(qc) is not qc and qc.size() == 1                       # QL074
    assert qc.measure_all() is None                                          # QL075
    assert [r.name for r in qc.cregs] == ["c", "meas"]                       # QL072
    assert qc.copy().assign_parameters({}, inplace=True) is None
    sampler = StatevectorSampler(seed=1)
    result = sampler.run([qc], shots=20).result()
    for attr in ("quasi_dists", "get_counts"):                               # QL070
        assert not hasattr(result, attr) and not hasattr(result[0], attr)
    assert set(result[0].data.keys()) == {"c", "meas"}                       # QL073
    assert set(result[0].data.c.get_counts()) == {"00"}
    assert all(key.endswith("00") for key in result[0].join_data().get_counts())
    with pytest.raises(AttributeError):
        result[0].data.c0
    with pytest.raises(ValueError):                                          # QL071
        sampler.run(qc)
    with pytest.raises(TypeError):
        sampler.run(circuits=[qc])
    estimator = StatevectorEstimator()
    plain = QuantumCircuit(2)
    with pytest.raises(TypeError):
        estimator.run(plain, SparsePauliOp("ZZ"))
    est = estimator.run([(plain, SparsePauliOp("ZZ"))]).result()
    assert not hasattr(est, "values") and not hasattr(est[0], "values") and float(est[0].data.evs) == 1.0


# --------------------------------------------------------------------------------------------
# Autofix
# --------------------------------------------------------------------------------------------

FIXES = [
    # (source, rule, fixed source)
    (HEAD + "qc = QuantumCircuit(3)\nqc.cnot(0, 1)\nqc.toffoli(0, 1, 2)\nqc.fredkin(0, 1, 2)\nqc.mct([0, 1], 2)\nqc.i(0)\n",
     "QL015", HEAD + "qc = QuantumCircuit(3)\nqc.cx(0, 1)\nqc.ccx(0, 1, 2)\nqc.cswap(0, 1, 2)\nqc.mcx([0, 1], 2)\nqc.id(0)\n"),
    (HEAD + "qc = QuantumCircuit(1)\nb = qc.bind_parameters([])\n", "QL016",
     HEAD + "qc = QuantumCircuit(1)\nb = qc.assign_parameters([])\n"),
    (HEAD + "qc = QuantumCircuit(3)\nqc.u1(0.1, 0)\nqc.u3(0.1, 0.2, 0.3, 1)\nqc.cu1(0.4, 0, 1)\nqc.mcu1(0.5, [0, 1], 2)\n", "QL017",
     HEAD + "qc = QuantumCircuit(3)\nqc.p(0.1, 0)\nqc.u(0.1, 0.2, 0.3, 1)\nqc.cp(0.4, 0, 1)\nqc.mcp(0.5, [0, 1], 2)\n"),
    ("from qiskit import Aer\n", "QL002", "from qiskit_aer import Aer\n"),
    ("from qiskit import QuantumCircuit, Aer, transpile\n", "QL002",
     "from qiskit import QuantumCircuit, transpile\nfrom qiskit_aer import Aer\n"),
    ("def f():\n    from qiskit import Aer as A, QuantumCircuit\n    return A\n", "QL002",
     "def f():\n    from qiskit import QuantumCircuit\n    from qiskit_aer import Aer as A\n    return A\n"),
    ("from qiskit.providers.aer import AerSimulator\nfrom qiskit.providers.aer.noise import NoiseModel as NM, depolarizing_error\n",
     "QL005", "from qiskit_aer import AerSimulator\nfrom qiskit_aer.noise import depolarizing_error\nfrom qiskit_aer.noise import NoiseModel as NM\n"),
    ("import qiskit.providers.aer as aer\nimport qiskit.providers.aer.noise as noise\n", "QL005",
     "import qiskit_aer as aer\nimport qiskit_aer.noise as noise\n"),
    ("from qiskit.providers import aer\n", "QL005", "import qiskit_aer as aer\n"),
    ("from qiskit.extensions import UnitaryGate, Initialize\n", "QL009",
     "from qiskit.circuit.library import Initialize\nfrom qiskit.circuit.library import UnitaryGate\n"),
    ("from qiskit.tools.visualization import plot_histogram, plot_bloch_multivector as bloch\n", "QL010",
     "from qiskit.visualization import plot_bloch_multivector as bloch\nfrom qiskit.visualization import plot_histogram\n"),
    ("from qiskit.tools import parallel_map\n", "QL010", "from qiskit.utils import parallel_map\n"),
    ("from qiskit.quantum_info.synthesis import OneQubitEulerDecomposer\n", "QL013",
     "from qiskit.synthesis import OneQubitEulerDecomposer\n"),
    (RT + "b = service.get_backend('x')\n", "QL055", RT + "b = service.backend('x')\n"),
    (RT + "b = service.backend('x')\ns = SamplerV2(backend=b)\ne = EstimatorV2(session=None, options={})\n", "QL054",
     RT + "b = service.backend('x')\ns = SamplerV2(mode=b)\ne = EstimatorV2(mode=None, options={})\n"),
]


@pytest.mark.parametrize("source,rule,expected", FIXES, ids=[f"{r}-{i}" for i, (_, r, _) in enumerate(FIXES)])
def test_fix_round_trip(source, rule, expected):
    before = lint_source(source, **TARGET)
    assert rule in [f.code for f in before.findings] and before.metrics["fixable"] >= 1
    assert RULES[rule].autofix
    result = lint_source(source, fix=True, **TARGET)
    fixed = result.details["fixed_source"]
    assert fixed == expected
    ast.parse(fixed)                                               # still Python
    assert rule not in [f.code for f in result.findings]           # the rule no longer fires
    assert result.metrics["fixed"] >= 1 and result.metrics["fixable"] == 0
    again = lint_source(fixed, fix=True, **TARGET)                 # idempotent
    assert again.details["fixed_source"] is None and again.metrics["fixed"] == 0
    assert rule not in codes(fixed)


@pytest.mark.parametrize("source", [
    # suggestion only: no rewrite that is certainly equivalent
    "from qiskit import execute\n",
    HEAD + "qc = QuantumCircuit(1)\nqc.u2(0.1, 0.2, 0)\n",
    HEAD + "qc = QuantumCircuit(1)\nqc.cu3(0.1, 0.2, 0.3, 0, 0)\n",
    HEAD + "qc = QuantumCircuit(1)\nprint(qc.qasm())\n",
    HEAD + "qc = QuantumCircuit(1, 1)\nqc.x(0).c_if(0, 1)\n",
    HEAD + "qc = QuantumCircuit(1)\nb = qc.bind_parameters(values={})\n",     # keyword name differs
    "import qiskit\ndef f(c):\n    c.cnot(0, 1)\n",                           # receiver not proven
    "import qiskit.providers.aer\n",                                         # binds `qiskit`: uses would change
    "from qiskit.extensions import Snapshot\n",                              # removed, not moved
    "from qiskit.tools.monitor import job_monitor\n",
    "from qiskit import Aer  # the simulator\n",                             # would lose the comment
    "import os; from qiskit import Aer\n",                                   # not alone on its line
    "from qiskit import (\n    Aer,  # sim\n    QuantumCircuit,\n)\n",
    RT + "s = SamplerV2(backend='ibm_fez')\n",                               # a name is not a valid mode
    RT + "s = SamplerV2(backend=None, mode=None)\n",
    V2 + "r = sampler.run([qc]).result().quasi_dists\n",
])
def test_no_fix_without_a_safe_rewrite(source):
    result = lint_source(source, fix=True, **TARGET)
    assert result.details["fixed_source"] is None and result.metrics["fixed"] == 0
    assert result.metrics["fixable"] == 0 and result.findings


def test_fix_keeps_everything_else_byte_for_byte():
    src = ("#!/usr/bin/env python\n# -*- coding: utf-8 -*-\n\"\"\"Dócstring.\"\"\"\n"
           "from qiskit import (\n    QuantumCircuit,\n    Aer,\n)\n\n\n"
           "def bell(n):   # keep me\n\tqc = QuantumCircuit(n)\n\tqc.h(0)   ;   qc.cnot( 0 , 1 )   # é\n\treturn qc\n")
    fixed = lint_source(src, fix=True, **TARGET).details["fixed_source"]
    assert fixed == src.replace("from qiskit import (\n    QuantumCircuit,\n    Aer,\n)",
                                "from qiskit import QuantumCircuit\nfrom qiskit_aer import Aer").replace("cnot", "cx")
    crlf = "from qiskit import QuantumCircuit, Aer\r\nqc = QuantumCircuit(2)\r\nqc.cnot(0, 1)\r\n"
    fixed = lint_source(crlf, fix=True, **TARGET).details["fixed_source"]
    assert fixed == "from qiskit import QuantumCircuit\r\nfrom qiskit_aer import Aer\r\nqc = QuantumCircuit(2)\r\nqc.cx(0, 1)\r\n"


def test_fixed_code_computes_the_same_circuit():
    """Where it can be run: the fixed program builds the circuit the legacy methods used to build."""
    import numpy as np
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import (CCXGate, CPhaseGate, CSwapGate, CU1Gate, CXGate, IGate, MCPhaseGate,
                                        MCU1Gate, MCXGate, PhaseGate, U1Gate, U3Gate, UGate)
    from qiskit.quantum_info import Operator

    legacy = ("from qiskit import QuantumCircuit\nqc = QuantumCircuit(4)\nqc.h(0)\nqc.cnot(0, 1)\nqc.toffoli(0, 1, 2)\n"
              "qc.fredkin(2, 0, 3)\nqc.mct([0, 1, 2], 3)\nqc.i(1)\nqc.u1(0.3, 0)\nqc.u3(0.1, 0.2, 0.4, 1)\n"
              "qc.cu1(0.7, 2, 3)\nqc.mcu1(0.9, [0, 1], 2)\nbound = qc.bind_parameters({})\n")
    result = lint_source(legacy, fix=True, **TARGET)
    assert result.verdict == "pass" and result.metrics["fixed"] == 10
    namespace: dict = {}
    exec(compile(result.details["fixed_source"], "<fixed>", "exec"), namespace)   # the test's own fixture
    expected = QuantumCircuit(4)
    expected.h(0)
    # the gates the removed methods appended (their classes still exist, legacy names included)
    for gate, qubits in [(CXGate(), [0, 1]), (CCXGate(), [0, 1, 2]), (CSwapGate(), [2, 0, 3]),
                         (MCXGate(3), [0, 1, 2, 3]), (IGate(), [1]), (U1Gate(0.3), [0]), (U3Gate(0.1, 0.2, 0.4), [1]),
                         (CU1Gate(0.7), [2, 3]), (MCU1Gate(0.9, 2), [0, 1, 2])]:
        expected.append(gate, qubits)
    assert np.allclose(Operator(namespace["bound"]).data, Operator(expected).data, atol=1e-12)
    assert Operator(namespace["qc"]) == Operator(expected)
    # the gate identities behind QL017's renames, exactly
    for old, new in [(U1Gate(0.37), PhaseGate(0.37)), (U3Gate(0.1, 0.2, 0.3), UGate(0.1, 0.2, 0.3)),
                     (CU1Gate(0.37), CPhaseGate(0.37)), (MCU1Gate(0.37, 3), MCPhaseGate(0.37, 3))]:
        assert np.array_equal(Operator(old).data, Operator(new).data)


def test_fixed_imports_resolve_on_the_installed_packages():
    pytest.importorskip("qiskit_aer")
    legacy = ("from qiskit import Aer, QuantumCircuit\nfrom qiskit.providers.aer import AerSimulator\n"
              "from qiskit.providers.aer.noise import NoiseModel\nfrom qiskit.extensions import UnitaryGate, Initialize\n"
              "from qiskit.tools.visualization import plot_histogram\nfrom qiskit.tools import parallel_map\n"
              "from qiskit.quantum_info.synthesis import OneQubitEulerDecomposer, TwoQubitBasisDecomposer\n"
              "import qiskit.providers.aer as aer\n")
    result = lint_source(legacy, fix=True, **TARGET)
    assert result.verdict == "pass" and result.findings == []
    namespace: dict = {}
    exec(compile(result.details["fixed_source"], "<fixed>", "exec"), namespace)   # every import works
    import qiskit_aer

    assert namespace["Aer"] is qiskit_aer.Aer and namespace["aer"] is qiskit_aer
    assert namespace["AerSimulator"] is qiskit_aer.AerSimulator


# --------------------------------------------------------------------------------------------
# Notebooks
# --------------------------------------------------------------------------------------------

def notebook(*cells, language="python", as_string=False, ids=True) -> str:
    out = []
    for i, cell in enumerate(cells):
        kind, text = cell if isinstance(cell, tuple) else ("code", cell)
        entry = {"cell_type": kind, "metadata": {}, "source": text if as_string else text.splitlines(keepends=True)}
        if ids:
            entry["id"] = f"cell-{i}"
        if kind == "code":
            entry.update(execution_count=None, outputs=[{"output_type": "stream", "name": "stdout",
                                                         "text": ["from qiskit import execute\n"]}])
        out.append(entry)
    nb = {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": language, "name": "python3"},
                                     "language_info": {"name": language}}, "nbformat": 4, "nbformat_minor": 5}
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


NB = notebook(
    ("markdown", "# Bell state\n`from qiskit import execute` is how it used to be done."),
    "%matplotlib inline\n!pip install qiskit\nfrom qiskit import QuantumCircuit, Aer\nimport numpy as np",
    "qc = QuantumCircuit(2)\nqc.h(0)\nqc.cnot(0, 1)\nqc.draw()",
    "%%bash\necho from qiskit import execute",
    "%%time\nqc.toffoli(0, 1, 1)\nqc.decompose()",
    "",
)


def test_notebook_cells_and_lines():
    result = lint_source(NB, filename="demo.ipynb", **TARGET)
    d = result.to_dict()
    assert d["verdict"] == "fail"
    got = [(f["code"], f["location"]["cell"], f["location"]["line"], f["location"]["column"]) for f in d["findings"]]
    # the markdown cell, the outputs and the %%bash cell are not code; names carry over between cells
    assert got == [("QL002", 2, 3, 36), ("QL015", 3, 3, 4), ("QL015", 5, 2, 4)]
    assert all(f["location"]["path"] == "demo.ipynb" for f in d["findings"])
    assert d["findings"][0]["location"]["cell_id"] == "cell-1"
    (entry,) = d["details"]["files"]
    assert entry["kind"] == "notebook" and entry["code_cells"] == 5 and entry["status"] == "ok"
    assert entry["cells_not_python"] == [{"cell": 4, "reason": "cell magic %%bash"}]
    # `file_line` is the line of the .ipynb file that holds the source line
    raw = NB.split("\n")
    for f in d["findings"]:
        text = raw[f["location"]["file_line"] - 1]
        assert {"QL002": "Aer", "QL015": "qc."}[f["code"]] in text
    # detected as a notebook without a file name, and with `source` stored as one string
    assert [f.code for f in lint_source(NB, **TARGET).findings] == ["QL002", "QL015", "QL015"]
    same = notebook(*[c for c in ("from qiskit import Aer\n", "x = 1")], as_string=True, ids=False)
    (f,) = lint_source(same, **TARGET).to_dict()["findings"]
    assert (f["location"]["cell"], f["location"]["line"]) == (1, 1) and "cell_id" not in f["location"]


def test_notebook_last_expression_of_a_cell_is_displayed_not_discarded():
    nb = notebook("from qiskit import QuantumCircuit\nqc = QuantumCircuit(1)", "qc.decompose()", "qc.inverse()\nqc.h(0)")
    got = [(f["code"], f["location"]["cell"]) for f in lint_source(nb, **TARGET).to_dict()["findings"]]
    assert got == [("QL074", 3)]


def test_notebook_cell_that_does_not_parse_is_reported_and_skipped():
    nb = notebook("from qiskit import QuantumCircuit", "this is (not python !!\n", "qc = QuantumCircuit(1)\nqc.h(0)")
    result = lint_source(nb, filename="n.ipynb", **TARGET)
    assert result.verdict == "inconclusive"
    (f,) = result.to_dict()["findings"]
    assert f["code"] == "QL900" and f["severity"] == "warning" and f["location"]["cell"] == 2
    assert result.details["files"][0]["status"] == "partial"
    bad = notebook("from qiskit import execute", "also not python !!\n")
    result = lint_source(bad, **TARGET)
    assert result.verdict == "fail" and sorted(f.code for f in result.findings) == ["QL001", "QL900"]
    assert lint_source(bad, ignore=["QL001", "QL900"], **TARGET).verdict == "inconclusive"


def test_notebooks_in_other_languages_and_broken_notebooks():
    julia = notebook("using Yao\nprintln(1)", language="julia")
    result = lint_source(julia, filename="j.ipynb")
    assert result.verdict == "error" and "julia" in result.summary and result.findings[0].code == "QA904"
    for text in ["{not json", '{"cells": 1}', '{"cells": [{"cell_type": "code", "source": 3}]}', "[]"]:
        result = lint_source(text, filename="x.ipynb")
        assert result.verdict == "error" and result.findings[0].code == "QA904"


def test_notebook_fix_round_trip():
    result = lint_source(NB, filename="demo.ipynb", fix=True, **TARGET)
    fixed = result.details["fixed_source"]
    nb = json.loads(fixed)
    sources = ["".join(c["source"]) for c in nb["cells"]]
    assert sources[1] == ("%matplotlib inline\n!pip install qiskit\nfrom qiskit import QuantumCircuit\n"
                          "from qiskit_aer import Aer\nimport numpy as np")
    assert sources[2] == "qc = QuantumCircuit(2)\nqc.h(0)\nqc.cx(0, 1)\nqc.draw()"
    assert sources[4] == "%%time\nqc.ccx(0, 1, 1)\nqc.decompose()"
    assert sources[0].startswith("# Bell state") and sources[3].startswith("%%bash")
    # nothing but the three source lines changed
    before, after = json.loads(NB), nb
    for a, b in zip(before["cells"], after["cells"]):
        assert {k: v for k, v in a.items() if k != "source"} == {k: v for k, v in b.items() if k != "source"}
    assert before["metadata"] == after["metadata"] and fixed.endswith("\n")
    assert result.verdict == "pass" and result.metrics["fixed"] == 3
    assert lint_source(fixed, fix=True, **TARGET).details["fixed_source"] is None
    changed = [l for l in fixed.split("\n") if l not in NB.split("\n")]
    assert len(changed) == 4       # the split import (2 lines) and the two renames


# --------------------------------------------------------------------------------------------
# SARIF
# --------------------------------------------------------------------------------------------

def _sarif_fixture(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "legacy.py").write_text(
        "from qiskit import QuantumCircuit, execute, Aer\nqc = QuantumCircuit(2)\nqc.cnot(0, 1)\n"
        "from qiskit.circuit.library import QFT\ndef f(c):\n    c.toffoli(0, 1, 2)\n", encoding="utf-8")
    (tmp_path / "demo.ipynb").write_text(NB, encoding="utf-8")
    (tmp_path / "broken.py").write_text("def broken(:\n", encoding="utf-8")
    return lint_paths([str(tmp_path)], **TARGET)


def test_sarif_is_valid_2_1_0(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((ROOT / "tests" / "data" / "sarif-schema-2.1.0.json").read_text(encoding="utf-8"))
    jsonschema.Draft4Validator.check_schema(schema)
    validator = jsonschema.Draft4Validator(schema)
    for result in (_sarif_fixture(tmp_path), lint_source("x = 1\n"), lint_source("def broken(:\n"),
                   lint_source("x = 1\n", select=["nope"]), lint_source(NB, filename="demo.ipynb", **TARGET)):
        log = to_sarif(result, base_dir=str(tmp_path))
        errors = sorted(validator.iter_errors(log), key=lambda e: list(e.path))
        assert not errors, errors[0].message
        assert json.loads(json.dumps(log)) == log


def test_sarif_structure(tmp_path):
    result = _sarif_fixture(tmp_path)
    log = to_sarif(result, base_dir=str(tmp_path))
    assert log["version"] == "2.1.0" and log["$schema"].endswith("sarif-schema-2.1.0.json")
    (run,) = log["runs"]
    driver = run["tool"]["driver"]
    assert driver["name"] == "qassert-lint" and driver["version"]
    rule_ids = [r["id"] for r in driver["rules"]]
    assert rule_ids == list(RULES)
    for descriptor in driver["rules"]:
        rule = RULES[descriptor["id"]]
        assert descriptor["shortDescription"]["text"] == rule.title
        assert descriptor["defaultConfiguration"]["level"] in ("error", "warning", "note")
        assert descriptor["helpUri"].startswith("https://") and descriptor["help"]["markdown"]
        assert descriptor["properties"]["precision"] in ("very-high", "high")
        assert re.fullmatch(r"[A-Z][A-Za-z0-9]+", descriptor["name"])
    assert run["columnKind"] == "unicodeCodePoints"
    lint_findings = [f for f in result.to_dict()["findings"] if f["code"] in RULES]
    assert len(run["results"]) == len(lint_findings) == 8
    levels = {"error": "error", "warning": "warning", "info": "note"}
    fingerprints = set()
    for entry, f in zip(run["results"], lint_findings):
        assert entry["ruleId"] == f["code"] and rule_ids[entry["ruleIndex"]] == f["code"]
        assert entry["level"] == levels[f["severity"]]
        assert f["message"] in entry["message"]["text"]
        (location,) = entry["locations"]
        physical = location["physicalLocation"]
        uri = physical["artifactLocation"]["uri"]
        assert uri in ("pkg/legacy.py", "demo.ipynb")           # relative to base_dir, forward slashes
        region = physical["region"]
        if uri.endswith(".ipynb"):
            # points into the .ipynb file itself; the cell and its line are properties
            raw = NB.split("\n")[region["startLine"] - 1]
            assert ("Aer" in raw) or ("qc." in raw)
            assert entry["properties"]["cell"] == f["location"]["cell"] and f"cell {f['location']['cell']}" in entry["message"]["text"]
        else:
            assert region == {"startLine": f["location"]["line"], "startColumn": f["location"]["column"],
                              "endLine": f["location"]["end_line"], "endColumn": f["location"]["end_column"]}
        fingerprints.add(entry["partialFingerprints"]["qassertLint/v1"])
        assert entry["properties"]["source"].startswith("https://")
    assert len(fingerprints) == len(run["results"])
    (invocation,) = run["invocations"]
    assert invocation["executionSuccessful"] is True
    (note,) = invocation["toolExecutionNotifications"]            # broken.py
    assert note["descriptor"]["id"] == "QA904" and note["level"] == "error"
    assert note["locations"][0]["physicalLocation"]["artifactLocation"]["uri"] == "broken.py"
    assert run["properties"]["verdict"] == "fail"
    # fingerprints do not depend on line numbers
    shifted = lint_source("\n\n" + "from qiskit import execute\n", filename="a.py")
    plain = lint_source("from qiskit import execute\n", filename="a.py")
    assert (to_sarif(shifted)["runs"][0]["results"][0]["partialFingerprints"]
            == to_sarif(plain)["runs"][0]["results"][0]["partialFingerprints"])
    assert to_sarif(lint_source("def broken(:\n"))["runs"][0]["invocations"][0]["executionSuccessful"] is False


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

ARGS = ["--qiskit-version", "2.6", "--package-version", "qiskit-ibm-runtime=0.53"]


def cli(capsys, *argv):
    code = main(["lint", *argv])
    return code, capsys.readouterr().out


def test_cli_exit_codes_and_formats(tmp_path, capsys):
    good = tmp_path / "good.py"
    good.write_text("from qiskit import QuantumCircuit\nqc = QuantumCircuit(1)\nqc.h(0)\n")
    legacy = tmp_path / "legacy.py"
    legacy.write_text("from qiskit import execute\n")
    broken = tmp_path / "broken.py"
    broken.write_text("def broken(:\n")
    partial = tmp_path / "partial.ipynb"
    partial.write_text(notebook("x = 1", "not python at all !!"))

    code, out = cli(capsys, str(good), "--format", "json", *ARGS)
    d = json.loads(out)
    assert code == 0 and d["verdict"] == "pass" and d["tool"] == "lint"
    code, out = cli(capsys, str(legacy), "--format", "json", *ARGS)
    assert code == 1 and json.loads(out)["findings"][0]["code"] == "QL001"
    code, out = cli(capsys, str(partial), "--format", "json", *ARGS)
    assert code == 2 and json.loads(out)["verdict"] == "inconclusive"
    code, out = cli(capsys, str(broken), "--format", "json", *ARGS)
    assert code == 3 and json.loads(out)["findings"][0]["code"] == "QA904"
    code, out = cli(capsys, str(tmp_path / "missing.py"), "--format", "json")
    assert code == 3 and "no such file" in json.loads(out)["summary"]
    code, out = cli(capsys, "--format", "json")
    assert code == 3 and "at least one" in json.loads(out)["summary"]
    code, out = cli(capsys, str(good), "--package-version", "oops", "--format", "json")
    assert code == 3 and json.loads(out)["findings"][0]["code"] == "QA904"
    code, out = cli(capsys, str(good), "--fail-on", "maybe", "--format", "json")
    assert code == 3

    # a directory: recursive, sorted, one JSON document; a failing file wins over the unparseable one
    code, out = cli(capsys, str(tmp_path), "--format", "json", *ARGS)
    d = json.loads(out)
    assert code == 1 and [Path(f["path"]).name for f in d["details"]["files"]] == [
        "broken.py", "good.py", "legacy.py", "partial.ipynb"]
    assert d["metrics"]["files"] == 4 and d["metrics"]["files_linted"] == 3
    code, out = cli(capsys, str(legacy), "--fail-on", "never", "--format", "json", *ARGS)
    assert code == 0
    code, out = cli(capsys, str(legacy), "--ignore", "QL001", "--format", "json", *ARGS)
    assert code == 0 and json.loads(out)["findings"] == []
    code, out = cli(capsys, str(legacy), "--qiskit-version", "0.46", "--fail-on", "error", "--format", "json")
    assert code == 0 and json.loads(out)["findings"][0]["severity"] == "warning"

    code, out = cli(capsys, str(legacy), "--format", "text", *ARGS)
    assert code == 1 and f"{str(legacy).replace(chr(92), '/')}:1:20: QL001 error:" in out
    assert "fix: " in out and "source: https://" in out and out.rstrip().endswith("target Qiskit 2.6)")
    code, out = cli(capsys, str(legacy), str(partial), "--format", "sarif", *ARGS)
    log = json.loads(out)
    assert code == 1 and log["version"] == "2.1.0" and [r["ruleId"] for r in log["runs"][0]["results"]] == ["QL001", "QL900"]


def test_cli_list_rules(capsys):
    code, out = cli(capsys, "--list-rules", "--format", "json")
    d = json.loads(out)
    assert code == 0 and [r["id"] for r in d["details"]["rules"]] == list(RULES)
    assert d["details"]["rules"][0]["sources"][0].startswith("https://")
    code, out = cli(capsys, "--list-rules", "--format", "text")
    assert code == 0 and "QL015  removed-duplicate-gate-methods" in out and "(autofix)" in out


def test_cli_fix_writes_only_what_changes(tmp_path, capsys):
    legacy = tmp_path / "legacy.py"
    legacy.write_text("from qiskit import QuantumCircuit, execute\nqc = QuantumCircuit(2)\nqc.cnot(0, 1)\n")
    clean = tmp_path / "clean.py"
    clean.write_text("x = 1\n")
    nb = tmp_path / "demo.ipynb"
    nb.write_text(NB, encoding="utf-8")
    stamp = clean.stat().st_mtime_ns
    code, out = cli(capsys, str(tmp_path), "--fix", "--format", "json", *ARGS)
    d = json.loads(out)
    assert code == 1                                         # `execute` has no safe rewrite and remains
    assert [f["code"] for f in d["findings"]] == ["QL001"] and d["metrics"]["fixed"] == 4
    assert legacy.read_text() == "from qiskit import QuantumCircuit, execute\nqc = QuantumCircuit(2)\nqc.cx(0, 1)\n"
    assert clean.stat().st_mtime_ns == stamp
    assert "qc.cx(0, 1)" in "".join(json.loads(nb.read_text(encoding="utf-8"))["cells"][2]["source"])
    files = {Path(f["path"]).name: f for f in d["details"]["files"]}
    assert files["legacy.py"]["changed"] and files["demo.ipynb"]["fixed"] == 3 and not files["clean.py"]["changed"]
    code, out = cli(capsys, str(tmp_path), "--fix", "--format", "text", *ARGS)
    assert "fixed" not in out.split("[FAIL]")[0].replace("fixable", "")


def test_cli_stdin(monkeypatch, capsys):
    monkeypatch.setattr(sys, "stdin", io.StringIO("from qiskit import Aer\n"))
    code, out = cli(capsys, "-", "--fix", "--format", "json", *ARGS)
    d = json.loads(out)
    assert code == 0 and d["details"]["fixed_source"] == "from qiskit_aer import Aer\n"
    assert d["details"]["files"][0]["path"] == "<stdin>"
    monkeypatch.setattr(sys, "stdin", io.StringIO(NB))
    code, out = cli(capsys, "-", "--stdin-filename", "n.ipynb", "--format", "json", *ARGS)
    assert code == 1 and json.loads(out)["findings"][0]["location"]["path"] == "n.ipynb"
    code, out = cli(capsys, "-", "other.py", "--format", "json")
    assert code == 3


def test_linted_files_are_never_executed_or_imported(tmp_path, capsys, monkeypatch):
    marker = tmp_path / "executed.txt"
    hostile = tmp_path / "hostile.py"
    hostile.write_text(
        f"import pathlib, sys\npathlib.Path({str(marker)!r}).write_text('ran')\n"
        "from qiskit import execute\nraise SystemExit(99)\n")
    nb = tmp_path / "hostile.ipynb"
    nb.write_text(notebook(f"open({str(marker)!r}, 'w').write('ran')\nfrom qiskit import Aer\n"))
    monkeypatch.chdir(tmp_path)
    before = set(sys.modules)
    code, out = cli(capsys, str(tmp_path), "--format", "json", *ARGS)
    assert code == 1 and sorted(f["code"] for f in json.loads(out)["findings"]) == ["QL001", "QL002"]
    code, out = cli(capsys, str(tmp_path), "--fix", "--format", "sarif", *ARGS)
    assert not marker.exists()
    assert "hostile" not in sys.modules and not {m for m in set(sys.modules) - before if "hostile" in m}
    assert not list(tmp_path.glob("**/__pycache__"))


def test_lint_paths_skips_hidden_and_vendored_directories(tmp_path):
    for sub in (".venv/lib", "node_modules/x", "__pycache__", ".ipynb_checkpoints", "src"):
        (tmp_path / sub).mkdir(parents=True)
        (tmp_path / sub / "m.py").write_text("from qiskit import execute\n")
    (tmp_path / "notes.txt").write_text("from qiskit import execute\n")
    result = lint_paths([tmp_path], **TARGET)
    assert [Path(f["path"]).parent.name for f in result.details["files"]] == ["src"]
    # a file named explicitly is linted whatever its extension; the same file twice counts once
    result = lint_paths([tmp_path / "notes.txt", tmp_path / "notes.txt", tmp_path / "src"], **TARGET)
    assert result.metrics["files"] == 2 and result.metrics["findings"] == 2
    latin = tmp_path / "latin.py"
    latin.write_bytes("# -*- coding: latin-1 -*-\ns = 'caf\xe9'\nfrom qiskit import execute\n".encode("latin-1"))
    assert [f.code for f in lint_paths([latin], **TARGET).findings] == ["QL001"]
    binary = tmp_path / "bin.py"
    binary.write_bytes(b"\xff\xfe\x00\x00garbage\x80")
    assert lint_paths([binary]).verdict == "error"


# --------------------------------------------------------------------------------------------
# MCP tool and pytest helper
# --------------------------------------------------------------------------------------------

def test_mcp_tool():
    pytest.importorskip("mcp")
    import anyio

    from qassert import mcp_server as ms

    tools = {t.name: t for t in anyio.run(ms.build_server().list_tools)}
    tool = tools["qassert_lint"]
    assert "never" in tool.description or "nothing is executed" in tool.description.lower()
    props = tool.input_schema["properties"]
    assert tool.input_schema["required"] == ["source"]
    assert {"source", "filename", "qiskit_version", "package_versions", "select", "ignore", "fail_on", "fix",
            "sarif"} == set(props)
    assert "qassert_lint" in ms.INSTRUCTIONS

    d = ms.qassert_lint("from qiskit import QuantumCircuit, Aer\nqc = QuantumCircuit(2)\nqc.cnot(0, 1)\n",
                        qiskit_version="2.6", fix=True, sarif=True)
    assert d["tool"] == "lint" and d["verdict"] == "pass" and d["metrics"]["fixed"] == 2
    assert d["details"]["fixed_source"] == ("from qiskit import QuantumCircuit\nfrom qiskit_aer import Aer\n"
                                           "qc = QuantumCircuit(2)\nqc.cx(0, 1)\n")
    assert d["details"]["sarif"]["version"] == "2.1.0"
    d = ms.qassert_lint("from qiskit import execute\n", filename="job.py", qiskit_version="0.46", fail_on="error")
    assert d["verdict"] == "pass" and d["findings"][0]["severity"] == "warning"
    assert d["findings"][0]["location"]["path"] == "job.py"
    d = ms.qassert_lint(NB, filename="demo.ipynb", qiskit_version="2.6")
    assert [f["location"]["cell"] for f in d["findings"]] == [2, 3, 5]
    for bad in ({"source": "def broken(:\n"}, {"source": "x = 1\n", "qiskit_version": "new"},
                {"source": "x = 1\n", "select": ["QL999"]}, {"source": None}, {"source": 3}):
        d = ms.qassert_lint(**bad)
        assert d["verdict"] == "error" and d["tool"] == "lint"
        json.dumps(d)


def test_mcp_tool_does_not_open_files(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from qassert import mcp_server as ms

    secret = tmp_path / "secret.py"
    secret.write_text("from qiskit import execute\n")
    opened = []
    real_open = open

    def spy(file, *a, **k):
        opened.append(str(file))
        return real_open(file, *a, **k)

    monkeypatch.setattr("builtins.open", spy)
    monkeypatch.setattr("io.open", spy)
    # a path is just (invalid) source text, and `filename` is only a label
    d = ms.qassert_lint(str(secret), qiskit_version="2.6", package_versions={"qiskit-ibm-runtime": "0.53"})
    assert d["verdict"] in ("error", "pass") and not d["metrics"].get("findings")
    d = ms.qassert_lint("x = 1\n", filename=str(secret), qiskit_version="2.6", fix=True,
                        package_versions={"qiskit-ibm-runtime": "0.53", "qiskit-ibm-provider": "0.11"})
    assert d["verdict"] == "pass" and d["details"]["files"][0]["path"] == str(secret)
    assert not [p for p in opened if "secret" in p]
    assert secret.read_text() == "from qiskit import execute\n"


def test_pytest_helper(tmp_path):
    from qassert.pytest_plugin import QAssertHelpers, assert_lint_ok

    good = tmp_path / "good.py"
    good.write_text("from qiskit import QuantumCircuit\n")
    assert assert_lint_ok(good, **TARGET).verdict == "pass"
    assert assert_lint_ok(source="x = 1\n").tool == "lint"
    bad = tmp_path / "bad.py"
    bad.write_text("from qiskit import execute\n")
    with pytest.raises(AssertionError) as exc:
        assert_lint_ok(tmp_path, **TARGET)
    assert "QL001" in str(exc.value) and "bad.py:1:20" in str(exc.value)
    assert assert_lint_ok(tmp_path, ignore=["QL001"], **TARGET).verdict == "pass"
    with pytest.raises(AssertionError):
        QAssertHelpers.assert_lint_ok(source="from qiskit import execute\n")
    with pytest.raises(TypeError):
        assert_lint_ok()
    with pytest.raises(AssertionError):
        assert_lint_ok(source=notebook("x = 1", "not python !!"))
    assert assert_lint_ok(source=notebook("x = 1", "not python !!"), allow_inconclusive=True).verdict == "inconclusive"
