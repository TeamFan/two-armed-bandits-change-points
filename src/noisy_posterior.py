"""Sequential posterior sampling with known Laplace scales and change dates."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from cpbandits import Environment, NoiseSchedule
from paired import FIRST, SECOND, T, allocation, compare

RESULTS = Path(__file__).resolve().parents[1] / "results"


def update(weights, grid, y, scale):
    """Bayes update on the rows of weights, cancelling common density factors."""
    log_odds = (np.abs(y) - np.abs(y - 1)) / scale
    left = np.exp(-np.maximum(log_odds, 0))
    right = np.exp(np.minimum(log_odds, 0))
    out = weights * (left[:, None] + (right - left)[:, None] * grid)
    return out / out.sum(axis=1, keepdims=True)


def simulation(env, noise, runs, points, seed):
    if np.any(noise.levels <= 0):
        raise ValueError("positive Laplace scales required")
    grid = (np.arange(points) + 0.5) / points
    weights = np.full((runs, 2, points), 1 / points)
    rng = np.random.default_rng(seed)
    draws = np.random.default_rng(np.random.SeedSequence([seed, 230]))
    regret = np.zeros((runs, 3))
    row = np.arange(runs)
    for t, scale in enumerate(noise.b(), 1):
        if t == env.tau1 + 1:
            weights[:, 0] = 1 / points
        elif t == env.tau2 + 1:
            weights[:] = 1 / points
        cdf = weights.cumsum(axis=2)
        sampled = (cdf < draws.random((runs, 2, 1))).sum(axis=2)
        ties = draws.integers(2, size=runs)
        arm = np.where(sampled[:, 1] == sampled[:, 0], ties, sampled.argmax(axis=1))
        phase = env.phase(t)
        mu = env.means[phase]
        x = (rng.random(runs) < mu[arm]).astype(float)
        y = x + rng.laplace(0, scale, runs)
        weights[row, arm] = update(weights[row, arm], grid, y, scale)
        regret[:, phase] += mu.max() - mu[arm]
    return regret


def symmetric(h=2000):
    """Match the recovery rate at all three phase starts, including round one."""
    blocks, costs = [], []
    for start, end in ((1, FIRST), (FIRST + 1, SECOND), (SECOND + 1, T)):
        blocks.extend([(start, start + h - 1), (start + h, end)])
        costs.extend([0.125 * 2 * T, (1 / 3 - 0.125) * 2 * T])
    noise = NoiseSchedule.blocks(T, blocks, costs)
    np.testing.assert_allclose(noise.total_cost(), 2 * T)
    return noise


def initialization(env):
    # A common finer grid and a fresh stream for the three-way comparison.
    rows = []
    for name, noise in [("uniform", allocation(4000 / T)), ("two", allocation(0.25)),
                        ("three", symmetric())]:
        x = simulation(env, noise, 500, 160, 5120500)
        if name == "uniform":
            reference = x
        if name == "two":
            recovery = x
        r = dict(blocks=name, points=160, seed=5120500, **compare(x, reference))
        if name == "three":
            d = compare(x, recovery)
            r.update(vs_two=d["total_delta"], vs_two_se=d["total_se"])
        rows.append(r)
        print(name, r["total"], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "initialization.csv", index=False)


def main():
    means = json.loads((RESULTS / "run_info.json").read_text())["config"]["scenarios"]["S1"]
    env = Environment(T, FIRST, SECOND, means)
    initialization(env)
    uniform = 4000 / T
    rows = []
    for sample, seed, points in (("grid", 5120300, 80), ("holdout", 5120400, 160)):
        if sample == "grid":
            shares = [uniform, 0.25, 0.4, 0.55, 0.7]
        else:
            # Fix a single alternative before using the second stream.
            shares = [uniform, min(rows[1:], key=lambda r: r["total"])["rho"]]
        for share in shares:
            phases = simulation(env, allocation(share), 500, points, seed)
            if share == uniform:
                ref = phases
            rows.append(dict(sample=sample, seed=seed, points=points, rho=share,
                             **compare(phases, ref)))
            print(sample, share, rows[-1]["total"], flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "noisy_posterior.csv", index=False)


if __name__ == "__main__":
    main()
