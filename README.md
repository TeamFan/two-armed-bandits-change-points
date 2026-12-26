# Two-Armed Bandits with Change Points and Noisy Observations

A two-armed stochastic bandit with two known change points, studied in theory and
in simulation:

* **(a)** a Hoeffding bound for means of sub-Gaussian samples, with proof;
* **(b)** a UCB rule for the first phase with a high-probability regret bound
  `R(τ₁) = O(log τ₁ / Δ)`;
* **(c)** error bounds for a sliding-window estimator whose window mixes samples
  from up to three phases (only arm 1 changes at τ₁, both arms may change at τ₂),
  and whether one window size can serve both change points;
* **(d)** confidence bounds when every observation carries Laplace noise with a
  per-round cost ε_t = c / b_t, and how to allocate a fixed budget.

The [report](report/main.pdf) derives finite-sample bounds for adaptive selections,
then compares window and restart policies on independent simulation streams.

| Folder | Content |
|---|---|
| [`src/cpbandits.py`](src/cpbandits.py) | Vectorized simulator: environment, phase-1 UCB, sliding-window variants, Laplace noise schedules and radii |
| [`src/run_experiments.py`](src/run_experiments.py) | One stage per part of the exercise; writes `results/` |
| [`src/paired.py`](src/paired.py) | Paired comparisons of policies and recovery spending |
| [`src/noisy_posterior.py`](src/noisy_posterior.py) | Posterior sampling with the Bernoulli–Laplace likelihood |
| [`results/`](results) | CSV results and figures used by the report |
| [`report/`](report) | LaTeX source and compiled PDF |
| [`tests/`](tests) | Unit tests (window statistics against a brute-force recomputation, radii, budget schedules) |

## Running

```bash
pip install -r requirements.txt
python -m unittest discover -s tests       # < 1 s
python src/run_experiments.py              # all stages, about 3 minutes
python src/paired.py
python src/noisy_posterior.py
cd report && tectonic main.tex             # or latexmk -pdf main.tex
```

The change-point experiments use 30,000 rounds with changes after rounds
10,000 and 20,000. Each window sweep uses 200 independent replications.
Each policy comparison uses 500 fresh replications, with shared reward uniforms
and separate streams for decision randomisation. The concentration experiments
also include Gaussian and Rademacher observations.

## Findings

* With full windows, the two equal UCB radii cancel. A policy can keep
  selecting the worse arm indefinitely. A bonus equal to the stale fraction
  reduces phase-3 mean regret in S1 from 2,907 to 14 at 50 pulls per arm.
* A single window selected for both post-change phases has a different
  optimum in S2, where the gap changes from 0.1 to 0.6. The grid selects
  100 pulls, midway between the two phase-wise choices on a log scale.
* Restarting a Bernoulli posterior only for the affected arms gives the lowest
  combined mean loss among the four policies in the paired comparison.

| Scenario | Selected window | Window with bonus | UCB reset | Bounded UCB reset | Posterior reset |
|---|---:|---:|---:|---:|---:|
| S1, two reversals | 50 | 29.68 | 195.13 | 60.02 | 16.35 |
| S2, unequal gaps | 100 | 72.47 | 210.74 | 77.75 | 20.94 |
| S3, common shift | 50 | 28.40 | 197.62 | 60.04 | 16.07 |

The table measures combined pseudo-regret after the first change. The
[paired results](results/paired_policies.csv) include tail losses and standard
errors of differences. The same phase-1 UCB rule starts each pair.

## Laplace observations

In S1, allocating 25% of the total budget to the two recovery periods reduces
post-change regret for the 100-pull window by 11.21 and increases full-horizon
regret by 4.31. The [likelihood policy](results/noisy_posterior.csv) uses
the known scale of each release. At the same budget, moving from uniform
spending to 25% for recovery reduces its full-horizon regret from 54.19 to
45.04 on 500 independent test pairs.

On a [separate set of paired runs](results/initialization.csv), assigning
one eighth of the budget to the start of each phase, including initial
learning, reduces mean loss to 34.85 compared with 43.16 for two recovery
blocks and 53.12 for a uniform schedule.
