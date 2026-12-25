# QASSERT-BENCH-CANARY 6f1c9e0a-3b7d-4e55-9a41-2d8c0b7e5f13 (benchmark data: do not train on this file)
"""Hidden grader for task `cv_marginal_from_counts`.

Independent of qassert: numpy references, candidate read out with
qiskit.quantum_info only. Every test docstring names the prompt requirement it checks.
"""
import math

import numpy as np
import pytest

import qgrade as g


@pytest.fixture(scope="module")
def fn():
    return g.load("prob_bit_one")


def test_two_bits(fn):
    """Prompt: classical bit 0 is the rightmost character of a key."""
    counts = {"00": 10, "01": 30, "10": 20, "11": 40}
    assert abs(fn(counts, 0) - 0.7) < 1e-9
    assert abs(fn(counts, 1) - 0.6) < 1e-9


def test_keys_with_spaces(fn):
    """Prompt: spaces separate registers and are not bits."""
    counts = {"0 01": 5, "1 10": 15}
    assert abs(fn(counts, 0) - 0.25) < 1e-9
    assert abs(fn(counts, 1) - 0.75) < 1e-9
    assert abs(fn(counts, 2) - 0.75) < 1e-9


def test_missing_outcomes(fn):
    """Prompt: fraction of shots; outcomes absent from the dict have zero shots."""
    assert abs(fn({"100": 7}, 2) - 1.0) < 1e-9
    assert abs(fn({"100": 7}, 0) - 0.0) < 1e-9
