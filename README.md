# Inventory Control with Deep Reinforcement Learning

Endterm project, Reinforcement Learning course (individual project).

A warehouse manager decides every day how many units of a product to order.
Demand is random and seasonal (weekly pattern), orders take 2 days to arrive,
holding stock costs money, and unmet demand is lost and penalised.
I train a **Deep Q-Network (DQN)** to maximise profit and compare it with a
tabular **Q-learning** agent and with classic operations-research baselines:
a tuned **(s,S) policy**, a forecast-based **seasonal (s,S) policy**, and a
**random** policy.

The full report is in [`report/report_en.md`](report/report_en.md)
(a Russian version for the author is in `report/report_ru.md`).

## Project structure

```
inventory_rl/
  config.py        all parameters (environment, DQN, Q-learning, experiment)
  env.py           Gymnasium environment InventoryEnv
  baselines.py     Random, (s,S), Seasonal (s,S) policies + grid-search tuning
  dqn.py           DQN agent (PyTorch): replay buffer, target network, Double DQN
  qlearning.py     tabular Q-learning agent
  evaluation.py    evaluation on fixed test seeds (common random numbers)
run_experiments.py main experiment: tune baselines, train 5 seeds, evaluate, save results
make_figures.py    all figures for the report from the saved results
demo.py            day-by-day demonstration of a trained policy
results/           saved results (CSV/JSON) of the main experiment
models/            trained DQN weights (.pt) and Q-tables (.npy) for each seed
figures/           figures used in the report
report/            report (English) + Russian version
run_log.txt        console output of the reported run
run_log_v1_last_iterate.txt  first run (before checkpoint selection), kept for transparency
```

## How to run

Requires Python 3.10+ (tested with 3.13, CPU only, Windows 11).

```bash
pip install -r requirements.txt

# 1) smoke test (~1 minute): checks that the whole pipeline works
python run_experiments.py --quick

# 2) full experiment: 5 seeds x (DQN 150k steps + Q-learning 4000 episodes)
#    ~17 minutes on an 8-core laptop (seeds run in parallel; use --workers 1 to run them one by one)
python run_experiments.py

# 3) figures for the report -> figures/
python make_figures.py

# 4) demonstration: a trained DQN manages the warehouse for one test episode
python demo.py
python demo.py --policy "Seasonal (s,S)" --episode 3
```

`run_experiments.py` prints the summary table and writes:

| file | content |
|---|---|
| `results/summary.csv` | per method: mean profit, std across seeds, 95% CI, fill rate, avg stock, #orders |
| `results/per_seed.csv` | test results of every training seed |
| `results/test_episodes.csv` | every test episode of every method/seed |
| `results/learning_curves.csv` | evaluation profit during training |
| `results/paired_tests.csv` | paired t-tests DQN vs. every other method on identical test episodes |
| `results/tuning_*.csv`, `baseline_params.json` | baseline grid searches and chosen parameters |
| `results/config.json` | the exact configuration used |

## Reproducibility

* Every random source is seeded: training seeds 0-4 (env, NumPy, PyTorch),
  baseline tuning episodes use seeds 30000+, learning-curve evaluation 20000+,
  and the final test set uses seeds 10000-10199. These ranges do not overlap, so
  baselines are not tuned on the test set.
* All methods are tested on the **same 200 test episodes with the same demand
  sequences** (common random numbers), so differences come from the policies, not luck.
* PyTorch runs single-threaded on CPU, so re-running the script gives the same numbers
  on the same machine and library versions. Different CPUs or library versions can change the
  floating-point results slightly.
* All hyper-parameters are in `inventory_rl/config.py`.

## AI-use statement

See the "AI-use statement" section of the report.

## Contributions

Individual project: all work (problem formulation, implementation, experiments,
analysis and report) was done by the single team member.
