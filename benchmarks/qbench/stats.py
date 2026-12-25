"""Statistics for the paired, task-clustered design. Pure numpy + math; no scipy.

Everything random takes an explicit seed, so a report can be regenerated bit for bit.
Unit tests (benchmarks/tests/test_stats.py) check these against scipy and against
hand-computed cases.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np


# ----------------------------------------------------------------- single proportions

def wilson_ci(successes: int, n: int, conf: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    z = _z(conf)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    lo = 0.0 if successes == 0 else max(0.0, centre - half)
    hi = 1.0 if successes == n else min(1.0, centre + half)
    return (lo, hi)


def _z(conf: float) -> float:
    # inverse normal CDF by bisection on erf: no scipy needed
    target = 0.5 + conf / 2
    lo, hi = 0.0, 10.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if 0.5 * (1 + math.erf(mid / math.sqrt(2))) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ----------------------------------------------------------------- McNemar

def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value.

    ``b`` = pairs where only the treatment arm passed, ``c`` = pairs where only the
    control arm passed. Under H0 each discordant pair is a fair coin, so the
    p-value is the two-sided exact binomial test of b out of b + c at 1/2.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def mcnemar_pairs_needed(p_disc: float, delta: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Independent pairs needed by McNemar's test (Connor 1987 approximation).

    ``p_disc`` = probability that a pair is discordant, ``delta`` = difference in
    pass rates (= p10 - p01). Requires |delta| <= p_disc.
    """
    if not 0 < abs(delta) <= p_disc:
        raise ValueError("need 0 < |delta| <= p_disc")
    za, zb = _z(1 - alpha), _z(2 * power - 1)
    return (za * math.sqrt(p_disc) + zb * math.sqrt(p_disc - delta * delta)) ** 2 / delta ** 2


# ----------------------------------------------------------------- clustered paired inference

def task_differences(a: dict[str, Sequence[float]], b: dict[str, Sequence[float]]) -> tuple[list[str], np.ndarray]:
    """Per-task mean(b) - mean(a) over the tasks present in both arms."""
    tasks = sorted(set(a) & set(b))
    return tasks, np.array([float(np.mean(b[t])) - float(np.mean(a[t])) for t in tasks])


def signflip_pvalue(diffs: np.ndarray, *, n_perm: int = 100_000, seed: int = 0) -> float:
    """Two-sided paired randomisation (sign-flip) test of mean(diffs) = 0.

    The unit is the task, so runs of the same task are never treated as
    independent. Exact enumeration when there are at most 20 tasks, otherwise
    Monte Carlo with the +1 correction (so p is never 0).
    """
    d = np.asarray(diffs, dtype=float)
    d = d[d != 0] if np.any(d != 0) else d[:0]
    n = d.size
    if n == 0:
        return 1.0
    obs = abs(d.sum())
    tol = 1e-12 * max(1.0, obs)
    if n <= 20:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
        stats = np.abs(signs @ d)
        return float(np.mean(stats >= obs - tol))
    rng = np.random.default_rng(seed)
    count = 0
    done = 0
    while done < n_perm:
        m = min(20_000, n_perm - done)
        signs = rng.integers(0, 2, size=(m, n), dtype=np.int8) * 2 - 1
        count += int(np.sum(np.abs(signs @ d) >= obs - tol))
        done += m
    return (count + 1) / (n_perm + 1)


def cluster_bootstrap_ci(a: dict[str, Sequence[float]], b: dict[str, Sequence[float]], *, n_boot: int = 10_000,
                         conf: float = 0.95, seed: int = 0) -> tuple[float, float, float]:
    """Point estimate and percentile CI for mean over tasks of mean(b_t) - mean(a_t).

    Two-stage bootstrap: resample tasks with replacement, then resample
    repetitions within each drawn task (paired by repetition index when both
    arms have the same number of repetitions). This carries both between-task
    and within-task variation into the interval.
    """
    tasks = sorted(set(a) & set(b))
    if not tasks:
        return (float("nan"),) * 3
    av = [np.asarray(a[t], dtype=float) for t in tasks]
    bv = [np.asarray(b[t], dtype=float) for t in tasks]
    est = float(np.mean([y.mean() - x.mean() for x, y in zip(av, bv)]))
    rng = np.random.default_rng(seed)
    n = len(tasks)
    sizes = {x.size for x in av} | {y.size for y in bv}
    if len(sizes) == 1:
        # rectangular data (the usual case): fully vectorised, pairs kept by repetition index
        r = sizes.pop()
        d = np.stack(bv) - np.stack(av)                       # (tasks, reps)
        boots = np.empty(n_boot)
        for start in range(0, n_boot, 2000):
            m = min(2000, n_boot - start)
            t_idx = rng.integers(0, n, size=(m, n))
            r_idx = rng.integers(0, r, size=(m, n, r))
            boots[start:start + m] = d[t_idx[:, :, None], r_idx].mean(axis=(1, 2))
    else:
        boots = np.empty(n_boot)
        for i in range(n_boot):
            total = 0.0
            for t in rng.integers(0, n, size=n):
                x, y = av[t], bv[t]
                total += (y[rng.integers(0, y.size, size=y.size)].mean()
                          - x[rng.integers(0, x.size, size=x.size)].mean())
            boots[i] = total / n
    lo, hi = np.quantile(boots, [(1 - conf) / 2, 1 - (1 - conf) / 2])
    return est, float(lo), float(hi)


def cluster_bootstrap_mean_ci(values: dict[str, Sequence[float]], *, n_boot: int = 10_000, conf: float = 0.95,
                              seed: int = 0) -> tuple[float, float, float]:
    """Mean over tasks of the task mean, with a two-stage bootstrap CI (single arm)."""
    zero = {t: [0.0] * len(v) for t, v in values.items()}
    return cluster_bootstrap_ci(zero, values, n_boot=n_boot, conf=conf, seed=seed)


# ----------------------------------------------------------------- multiplicity

def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in the input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adj[i] = running
    return adj


# ----------------------------------------------------------------- power by simulation

def simulate_power(*, n_tasks: int, reps: int, base_rate: float, effect: float, task_sd: float = 1.5,
                   responder_fraction: float = 1.0, alpha: float = 0.05, n_sim: int = 2000, n_perm: int = 2000,
                   seed: int = 0) -> dict:
    """Power of the pre-registered primary test for this design, by simulation.

    Model: task t has control pass probability expit(mu + u_t) with
    u_t ~ N(0, task_sd^2) (tasks differ a lot in difficulty); mu is solved so the
    average is ``base_rate``. The treatment adds a constant logit shift on a
    random ``responder_fraction`` of the tasks (the tool can only help where the
    failure is one it can detect); the shift is solved so the average pass rate
    rises by ``effect``. Each arm runs ``reps`` independent repetitions per task.
    The test is the task-level sign-flip test at two-sided ``alpha``.
    """
    rng = np.random.default_rng(seed)
    expit = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731
    big_u = rng.normal(0, task_sd, size=200_000)
    big_r = rng.random(200_000) < responder_fraction

    def solve(f, lo, hi):
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return (lo + hi) / 2

    mu = solve(lambda m: expit(m + big_u).mean() - base_rate, -15, 15)
    max_gain = (np.where(big_r, 1.0, expit(mu + big_u))).mean() - base_rate
    if effect >= max_gain:
        raise ValueError(f"effect {effect} not reachable with responder_fraction {responder_fraction} "
                         f"(max {max_gain:.3f})")
    beta = 0.0 if effect == 0 else solve(
        lambda s: expit(mu + big_u + s * big_r).mean() - base_rate - effect, 0, 40)

    signs = rng.integers(0, 2, size=(n_perm, n_tasks), dtype=np.int8) * 2 - 1
    u = rng.normal(0, task_sd, size=(n_sim, n_tasks))
    resp = rng.random((n_sim, n_tasks)) < responder_fraction
    pa = expit(mu + u)
    pb = expit(mu + u + beta * resp)
    d = (rng.binomial(reps, pb) - rng.binomial(reps, pa)) / reps
    obs = np.abs(d.sum(axis=1))
    perm = np.abs(d @ signs.T.astype(float))
    pvals = ((perm >= obs[:, None] - 1e-12).sum(axis=1) + 1) / (n_perm + 1)
    power = float(np.mean(pvals <= alpha))
    return {"n_tasks": n_tasks, "reps": reps, "base_rate": base_rate, "effect": effect, "task_sd": task_sd,
            "responder_fraction": responder_fraction, "alpha": alpha, "power": power,
            "mc_se": math.sqrt(max(power * (1 - power), 1e-9) / n_sim), "mean_observed_effect": float(d.mean()),
            "sd_observed_effect": float(d.mean(axis=1).std())}
