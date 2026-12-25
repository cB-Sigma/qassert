# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `api_sampler_counts`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("bell_counts")


SHOTS = 2000


def test_counts(fn):
    """Prompt: dict of int counts summing to shots; only '00'/'11'; each in [800, 1200] for 2000 shots.

    The window is +-8.9 standard deviations wide, so a correct sampler fails with probability < 1e-17.
    """
    counts = fn(SHOTS)
    assert isinstance(counts, dict), f"expected a dict, got {type(counts).__name__}"
    assert set(counts) <= {"00", "11"}, f"unexpected keys {sorted(counts)}"
    assert all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in counts.values()), \
        "counts must be integers"
    assert sum(counts.values()) == SHOTS, f"counts sum to {sum(counts.values())}, expected {SHOTS}"
    for key in ("00", "11"):
        assert 800 <= counts.get(key, 0) <= 1200, f"{key}: {counts.get(key, 0)} shots"
