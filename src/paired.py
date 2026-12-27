"""Paired policy and budget comparisons on independent simulation streams."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from cpbandits import Environment, NoiseSchedule, PolicyConfig, simulate

RESULTS = Path(__file__).resolve().parents[1] / "results"
T, FIRST, SECOND = 30_000, 10_000, 20_000
RUNS = 500


def phases(env, config, seed, noise=None):
    res = simulate(env, config, RUNS, seed, noise=noise)
    return np.column_stack([a.sum(axis=1, dtype=float) for a in
                            np.split(res.regret, [FIRST, SECOND], axis=1)])


def compare(x, ref):
    post, base = x[:, 1:].sum(axis=1), ref[:, 1:].sum(axis=1)
    diff = post - base
    total = x.sum(axis=1) - ref.sum(axis=1)

    def se(v):
        return v.std(ddof=1) / np.sqrt(len(v))

    ratio = post.mean() / base.mean()
    return dict(runs=len(x), first=x[:, 0].mean(), second=x[:, 1].mean(),
                third=x[:, 2].mean(), post=post.mean(), p95=np.quantile(post, 0.95),
                delta=diff.mean(), delta_se=se(diff), ratio=ratio,
                ratio_se=se(post - ratio * base) / base.mean(),
                total=x.sum(axis=1).mean(), total_delta=total.mean(), total_se=se(total))


def policy_grid(envs):
    sweep = pd.read_csv(RESULTS / "window_sweep.csv")
    rows = []
    for i, (name, env) in enumerate(envs.items()):
        d = sweep[(sweep.scenario == name) & (sweep.variant == "sw_bias")]
        w = int(d.loc[(d.p1_mean + d.p2_mean).idxmin(), "window"])
        seed = 5120100 + i
        ref = phases(env, PolicyConfig("sw_bias", w), seed)
        for rule in ("sw_bias", "reset", "bounded_reset", "posterior"):
            x = ref if rule == "sw_bias" else phases(env, PolicyConfig(rule, T), seed)
            np.testing.assert_array_equal(ref[:, 0], x[:, 0])
            rows.append(dict(scenario=name, policy=rule, window=w if rule == "sw_bias" else T,
                             seed=seed, **compare(x, ref)))
        print(name, "completed", flush=True)
    pd.DataFrame(rows).to_csv(RESULTS / "paired_policies.csv", index=False)


def allocation(rho, h=2000):
    blocks = [(1, FIRST), (FIRST + 1, FIRST + h), (FIRST + h + 1, SECOND),
              (SECOND + 1, SECOND + h), (SECOND + h + 1, T)]
    sizes = np.array([end - start + 1 for start, end in blocks])
    recovery = np.array([False, True, False, True, False])
    shares = np.where(recovery, rho / (2 * h), (1 - rho) / (T - 2 * h))
    noise = NoiseSchedule.blocks(T, blocks, (2 * T * sizes * shares).tolist())
    np.testing.assert_allclose(noise.total_cost(), 2 * T, rtol=1e-10)
    return noise


def spending(env):
    rows = []
    seed = 5120200
    for w in (100, 300, 1000, 3000):
        # The same standard Laplace innovations and reward uniforms across all rows.
        config = PolicyConfig("sw_bias", w, schedule_levels=2)
        uniform = allocation(4000 / T)
        ref = phases(env, config, seed, uniform)
        for rho in (4000 / T, 0.25, 0.4, 0.55, 0.7):
            x = ref if rho == 4000 / T else phases(env, config, seed, allocation(rho))
            rows.append(dict(window=w, rho=rho, levels=2, seed=seed, **compare(x, ref)))
        x = phases(env, PolicyConfig("sw_bias", w), seed, uniform)
        np.testing.assert_array_equal(ref[:, 0], x[:, 0])
        rows.append(dict(window=w, rho=4000 / T, levels=1, seed=seed, **compare(x, ref)))
        print("window", w, "completed", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "paired_budget.csv", index=False)
    return df


def plot_budget(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3))
    for w, d in df[df.levels == 2].groupby("window"):
        ax.errorbar(d.rho, d.ratio, yerr=1.96 * d.ratio_se, fmt="o-", ms=3,
                    capsize=2, label=f"w = {w}")
    ax.axhline(1, color="grey", ls="--", lw=1)
    ax.set_xlabel(r"Recovery share $\rho$")
    ax.set_ylabel("Post-change regret / uniform")
    ax.set_xticks(sorted(df.rho.unique()))
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1), fontsize=8)
    for ext in ("pdf", "png"):
        fig.savefig(RESULTS / "figures" / f"budget_allocation.{ext}", bbox_inches="tight", dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    import json
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    means = json.loads((RESULTS / "run_info.json").read_text())["config"]["scenarios"]
    envs = {k: Environment(T, FIRST, SECOND, means[k]) for k in sorted(means)}
    policy_grid(envs)
    data = spending(envs["S1"])
    if not args.no_plot:
        plot_budget(data)
