import math

import numpy as np
import pytest

from qbench import stats


def test_mcnemar_matches_scipy_binomtest():
    scipy_stats = pytest.importorskip("scipy.stats")
    for b, c in [(0, 0), (1, 0), (5, 5), (12, 3), (3, 12), (30, 11), (0, 9)]:
        expected = 1.0 if b + c == 0 else scipy_stats.binomtest(b, b + c, 0.5).pvalue
        assert stats.mcnemar_exact(b, c) == pytest.approx(expected, abs=1e-12)


def test_mcnemar_hand_case():
    # 8 discordant pairs, all one way: p = 2 * (1/2)^8
    assert stats.mcnemar_exact(8, 0) == pytest.approx(2 / 256)


def test_wilson_matches_known_values():
    lo, hi = stats.wilson_ci(8, 10)
    assert lo == pytest.approx(0.4902, abs=2e-4) and hi == pytest.approx(0.9433, abs=2e-4)
    assert stats.wilson_ci(0, 10)[0] == 0.0
    assert math.isnan(stats.wilson_ci(0, 0)[0])


def test_holm_textbook_example():
    assert stats.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])
    assert stats.holm([]) == []


def test_signflip_exact_small_case():
    # 5 tasks all positive: only the all-plus and all-minus sign patterns are as extreme -> p = 2/32
    assert stats.signflip_pvalue(np.array([0.2, 0.4, 0.1, 0.3, 0.5])) == pytest.approx(2 / 32)
    assert stats.signflip_pvalue(np.zeros(7)) == 1.0
    # zeros carry no information and do not change the p-value
    assert stats.signflip_pvalue(np.array([0.2, 0.4, 0.1, 0.3, 0.5, 0, 0, 0])) == pytest.approx(2 / 32)


def test_signflip_monte_carlo_agrees_with_exact():
    rng = np.random.default_rng(1)
    d = rng.normal(0.15, 0.4, size=20)
    exact = stats.signflip_pvalue(d)
    mc = stats.signflip_pvalue(np.concatenate([d, [1e-300]]), n_perm=200_000, seed=3)   # 21 values -> Monte Carlo
    assert mc == pytest.approx(exact, abs=0.01)


def test_signflip_holds_its_level_under_the_null():
    rng = np.random.default_rng(7)
    rejections = 0
    for i in range(400):
        p = rng.uniform(0.2, 0.9, size=30)                       # heterogeneous tasks, no treatment effect
        d = (rng.binomial(3, p) - rng.binomial(3, p)) / 3
        rejections += stats.signflip_pvalue(d, n_perm=2000, seed=i) <= 0.05
    assert rejections / 400 < 0.085                               # nominal 5%, generous Monte Carlo margin


def test_cluster_bootstrap_recovers_known_difference_and_is_deterministic():
    a = {f"t{i}": [0.0, 1.0, 0.0] for i in range(30)}
    b = {f"t{i}": [1.0, 1.0, 0.0] for i in range(30)}
    est, lo, hi = stats.cluster_bootstrap_ci(a, b, n_boot=2000, seed=5)
    assert est == pytest.approx(1 / 3)
    assert lo < est < hi and lo > 0
    assert (est, lo, hi) == stats.cluster_bootstrap_ci(a, b, n_boot=2000, seed=5)


def test_cluster_bootstrap_handles_ragged_repetitions():
    a = {"x": [0, 1], "y": [1, 1, 0]}
    b = {"x": [1, 1, 1], "y": [1]}
    est, lo, hi = stats.cluster_bootstrap_ci(a, b, n_boot=500, seed=0)
    assert est == pytest.approx(((1 - 0.5) + (1 - 2 / 3)) / 2)
    assert lo <= est <= hi


def test_cluster_interval_is_wider_than_naive_when_tasks_are_heterogeneous():
    # every task is all-pass or all-fail in each arm: repetitions add no information
    rng = np.random.default_rng(0)
    a = {f"t{i}": [float(rng.random() < 0.5)] * 10 for i in range(20)}
    b = {f"t{i}": [float(rng.random() < 0.7)] * 10 for i in range(20)}
    _, lo, hi = stats.cluster_bootstrap_ci(a, b, n_boot=4000, seed=1)
    naive_se = math.sqrt(0.25 / 200 + 0.21 / 200)                 # pretends 200 independent runs per arm
    assert (hi - lo) > 2 * 1.96 * naive_se * 1.5


def test_pairs_needed_formula():
    assert stats.mcnemar_pairs_needed(0.25, 0.15) == pytest.approx(84.7, abs=0.5)
    with pytest.raises(ValueError):
        stats.mcnemar_pairs_needed(0.1, 0.2)


def test_power_simulation_is_calibrated_and_monotone():
    null = stats.simulate_power(n_tasks=40, reps=3, base_rate=0.6, effect=0.0, n_sim=600, n_perm=600, seed=1)
    assert null["power"] < 0.09                                   # type-I error near 5%
    small = stats.simulate_power(n_tasks=40, reps=3, base_rate=0.6, effect=0.10, n_sim=600, n_perm=600, seed=1)
    big = stats.simulate_power(n_tasks=40, reps=3, base_rate=0.6, effect=0.20, n_sim=600, n_perm=600, seed=1)
    assert null["power"] < small["power"] < big["power"]
    assert big["mean_observed_effect"] == pytest.approx(0.20, abs=0.02)
