# Two-armed bandits with change points and noisy observations

[Read PDF](https://teamfan.github.io/two-armed-bandits-change-points/bandits-with-change-points.pdf) · [GitHub](report/main.pdf) · [LaTeX](report/main.tex) · [Simulator](src/cpbandits.py)

[Garivier and Moulines (2011)](https://doi.org/10.1007/978-3-642-24412-4_16)
discard observations after a fixed number of rounds. The
window here counts pulls of each arm. Its observations stay in memory
while the policy leaves that arm unplayed. Once both windows fill, identical
confidence bonuses cancel. A poor estimate can then keep the better arm
out of play after a change.

The [analysis](report/theory.tex) bounds the error from sampling,
observations from earlier phases and additive Laplace noise. In the
simulations, only arm 1 changes after round 10,000. Both arms may change
after round 20,000. The policy knows the change times and affected arms,
and the experiment ends at round 30,000.

## Policy performance after a change in rewards

In scenario S1, adding the fraction of stale observations to the index
reduces mean third-phase pseudo-regret from 2,907 to 14 at 50 pulls per
arm. Restarting a Bernoulli posterior for each affected arm gives the
lowest mean loss over the two later phases in all three scenarios.

| Scenario | Pulls per arm | Window with bonus | UCB reset | Bounded UCB reset | Posterior reset |
| --- | ---: | ---: | ---: | ---: | ---: |
| S1, two reversals | 50 | 29.68 | 195.13 | 60.02 | 16.35 |
| S2, unequal gaps | 100 | 72.47 | 210.74 | 77.75 | 20.94 |
| S3, common shift | 50 | 28.40 | 197.62 | 60.04 | 16.07 |

The [window sweep](results/window_sweep.csv) uses 200 replications
per setting. With those choices fixed, each [paired comparison](results/paired_policies.csv)
uses 500 fresh replications, a common first-phase rule and shared reward
uniforms. Each entry is the mean cumulative pseudo-regret in phases 2
and 3. The posterior policy uses [Thompson sampling](https://proceedings.mlr.press/v23/agrawal12.html).

## Spending a fixed noise budget

With Laplace scale *b* each release costs *c/b*. Uniform spending
minimises the sum of the noise variances. The [paired budget comparison](results/paired_budget.csv) asks
when a more precise observation affects later decisions. In S1, allocating 25%
of the budget to the two recovery periods reduces post-change regret
by 11.21 for the 100-pull window but raises full-horizon regret by 4.31.

![Effect of the recovery budget on regret for different windows](results/figures/budget_allocation.png)

Using the [Bernoulli–Laplace likelihood](src/noisy_posterior.py) changes
that trade-off. On [500 paired runs](results/noisy_posterior.csv),
the same reallocation lowers mean full-horizon regret from 54.19 to
45.04. A [separate experiment](results/initialization.csv) includes
initial learning. Reserving one eighth of the total budget for the start
of each phase gives mean regret 34.85, compared with 43.16 for two
recovery blocks and 53.12 for uniform spending.

## Reproduction

The PDF builds from the archived figures with `latexmk -cd -pdf report/main.tex`.
To reproduce the simulations, run the commands below from the repository
root. The [run settings](results/run_info.json) record the base seed
20260929 for the window and concentration experiments. The paired
experiments use separate seeds. Both `run_experiments.py` and `paired.py`
accept `--no-plot` for numerical output alone. The `--quick` option
of `run_experiments.py` writes to `results/quick/`. The paired comparisons
read the full window sweep in `results/`.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python src/run_experiments.py
python src/paired.py
python src/noisy_posterior.py
```
