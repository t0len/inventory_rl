"""Main experiment: tune baselines, train DQN + Q-learning on several seeds, evaluate.

Usage:
    python run_experiments.py              # full experiment (5 seeds), writes results/ and models/
    python run_experiments.py --quick      # smoke test (~1 min), writes results_quick/
    python run_experiments.py --workers 1  # run seeds sequentially
"""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from scipy import stats

from inventory_rl.config import ExperimentConfig
from inventory_rl.baselines import RandomPolicy, tune_ss, tune_seasonal_ss
from inventory_rl.dqn import QNetwork, DQNPolicy, train_dqn
from inventory_rl.env import InventoryEnv
from inventory_rl.evaluation import evaluate
from inventory_rl.qlearning import QTablePolicy, train_qlearning


def train_one_seed(args):
    """Train both RL agents for one seed (runs in a worker process)."""
    cfg, seed, out_dir, model_dir = args
    torch.set_num_threads(1)
    t0 = time.time()
    log = lambda m: print(m, flush=True)

    dqn_policy, dqn_last, dqn_curve = train_dqn(cfg.env, cfg.dqn, seed, cfg.curve_eval_seed, log)
    torch.save(dqn_policy.net.state_dict(), os.path.join(model_dir, f"dqn_seed{seed}.pt"))
    torch.save(dqn_last.net.state_dict(), os.path.join(model_dir, f"dqn_last_seed{seed}.pt"))
    t_dqn = time.time() - t0

    ql_policy, ql_curve = train_qlearning(cfg.env, cfg.ql, seed, cfg.curve_eval_seed, log)
    np.save(os.path.join(model_dir, f"qtable_seed{seed}.npy"), ql_policy.Q)
    t_ql = time.time() - t0 - t_dqn

    rows = []
    for method, policy in (("DQN", dqn_policy), ("DQN (last iterate)", dqn_last),
                           ("Q-learning", ql_policy)):
        for i, ep in enumerate(evaluate(policy, cfg.env, cfg.final_eval_episodes, cfg.final_eval_seed)):
            rows.append({"method": method, "seed": seed, "episode": i, **ep})
    curves = ([{"method": "DQN", "seed": seed, **c} for c in dqn_curve]
              + [{"method": "Q-learning", "seed": seed, **c} for c in ql_curve])
    log(f"seed {seed} done: DQN {t_dqn:.0f}s, Q-learning {t_ql:.0f}s")
    return rows, curves, {"seed": seed, "dqn_train_sec": t_dqn, "ql_train_sec": t_ql}


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    """Per method: mean over seeds of per-seed mean, std across seeds, episode-level stats."""
    out = []
    for method, g in df.groupby("method", sort=False):
        per_seed = g.groupby("seed")["profit"].mean()
        n_seeds = len(per_seed)
        out.append({
            "method": method,
            "n_seeds": n_seeds,
            "profit_mean": per_seed.mean(),
            "profit_std_seeds": per_seed.std(ddof=1) if n_seeds > 1 else 0.0,
            "profit_min_seed": per_seed.min(),
            "profit_max_seed": per_seed.max(),
            "profit_std_episodes": g["profit"].std(ddof=1),
            "profit_ci95_episodes": 1.96 * g["profit"].std(ddof=1) / np.sqrt(len(g)),
            "fill_rate": g["fill_rate"].mean(),
            "avg_stock": g["avg_stock"].mean(),
            "n_orders": g["n_orders"].mean(),
            "lost_units": g["lost_units"].mean(),
            "wasted_units": g["wasted_units"].mean(),
        })
    return pd.DataFrame(out)


def paired_tests(df: pd.DataFrame, reference: str = "DQN") -> pd.DataFrame:
    """Paired comparison on identical test episodes (same demand sequences)."""
    ref = df[df.method == reference].groupby("episode")["profit"].mean()  # average over seeds
    rows = []
    for method in df.method.unique():
        if method == reference:
            continue
        other = df[df.method == method].groupby("episode")["profit"].mean()
        diff = (ref - other).dropna()
        t, p = stats.ttest_rel(ref.loc[diff.index], other.loc[diff.index])
        rows.append({"comparison": f"{reference} - {method}", "mean_diff": diff.mean(),
                     "ci95": 1.96 * diff.std(ddof=1) / np.sqrt(len(diff)),
                     "win_rate": (diff > 0).mean(), "t_stat": t, "p_value": p})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="tiny run to check that everything works")
    ap.add_argument("--workers", type=int, default=min(5, os.cpu_count() or 1))
    args = ap.parse_args()

    cfg = ExperimentConfig()
    out_dir, model_dir = "results", "models"
    if args.quick:
        cfg = replace(cfg, seeds=(0, 1), final_eval_episodes=30, tuning_episodes=20,
                      dqn=replace(cfg.dqn, total_steps=6_000, eval_every=2_000, learning_starts=500),
                      ql=replace(cfg.ql, episodes=200, eval_every_episodes=50))
        out_dir, model_dir = "results_quick", "models_quick"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    t0 = time.time()
    # ---------------------------------------------------------------- baselines
    print("Tuning (s,S) baseline on tuning episodes ...", flush=True)
    ss_policy, ss_rows = tune_ss(cfg.env, cfg.tuning_episodes, cfg.tuning_seed)
    pd.DataFrame(ss_rows).to_csv(os.path.join(out_dir, "tuning_ss.csv"), index=False)
    print(f"  best (s,S) = ({ss_policy.s}, {ss_policy.S})")
    print("Tuning seasonal (s,S) baseline ...", flush=True)
    sss_policy, sss_rows = tune_seasonal_ss(cfg.env, cfg.tuning_episodes, cfg.tuning_seed)
    pd.DataFrame(sss_rows).to_csv(os.path.join(out_dir, "tuning_seasonal_ss.csv"), index=False)
    print(f"  best seasonal: z = {sss_policy.z}, extra_days = {sss_policy.extra_days}")
    with open(os.path.join(out_dir, "baseline_params.json"), "w") as f:
        json.dump({"ss": {"s": ss_policy.s, "S": ss_policy.S},
                   "seasonal_ss": {"z": sss_policy.z, "extra_days": sss_policy.extra_days}}, f, indent=2)

    rows = []
    for seed in cfg.seeds:  # random baseline gets the same seeds as the agents
        for i, ep in enumerate(evaluate(RandomPolicy(cfg.env, seed), cfg.env,
                                        cfg.final_eval_episodes, cfg.final_eval_seed)):
            rows.append({"method": "Random", "seed": seed, "episode": i, **ep})
    for name, pol in (("(s,S)", ss_policy), ("Seasonal (s,S)", sss_policy)):
        for i, ep in enumerate(evaluate(pol, cfg.env, cfg.final_eval_episodes, cfg.final_eval_seed)):
            rows.append({"method": name, "seed": -1, "episode": i, **ep})  # deterministic
    print(f"Baselines done in {time.time() - t0:.0f}s", flush=True)

    # ---------------------------------------------------------------- RL agents
    jobs = [(cfg, s, out_dir, model_dir) for s in cfg.seeds]
    print(f"Training DQN and Q-learning on seeds {list(cfg.seeds)} with {args.workers} workers ...",
          flush=True)
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(train_one_seed, jobs))
    else:
        results = [train_one_seed(j) for j in jobs]

    curves, timing = [], []
    for r, c, tm in results:
        rows += r
        curves += c
        timing.append(tm)

    # ---------------------------------------------------------------- save
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "test_episodes.csv"), index=False)
    pd.DataFrame(curves).to_csv(os.path.join(out_dir, "learning_curves.csv"), index=False)
    pd.DataFrame(timing).to_csv(os.path.join(out_dir, "timing.csv"), index=False)
    summary = summarise(df)
    summary.to_csv(os.path.join(out_dir, "summary.csv"), index=False)
    tests = paired_tests(df)
    tests.to_csv(os.path.join(out_dir, "paired_tests.csv"), index=False)
    per_seed = (df[df.method.isin(["DQN", "DQN (last iterate)", "Q-learning"])]
                .groupby(["method", "seed"])[["profit", "fill_rate", "avg_stock", "n_orders"]]
                .mean().reset_index())
    per_seed.to_csv(os.path.join(out_dir, "per_seed.csv"), index=False)

    pd.set_option("display.width", 200)
    print("\n=== Test results (mean over seeds; std across seeds) ===")
    print(summary[["method", "profit_mean", "profit_std_seeds", "profit_ci95_episodes",
                   "fill_rate", "avg_stock", "n_orders"]].round(3).to_string(index=False))
    print("\n=== Per-seed results ===")
    print(per_seed.round(3).to_string(index=False))
    print("\n=== Paired tests on identical test episodes ===")
    print(tests.round(4).to_string(index=False))
    print(f"\nTotal time {time.time() - t0:.0f}s. Results in {out_dir}/, models in {model_dir}/")


if __name__ == "__main__":
    main()
