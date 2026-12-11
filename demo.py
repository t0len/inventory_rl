"""Live demonstration: run trained policies on one test episode, day by day.

Usage:
    python demo.py                       # DQN (seed 0) vs Seasonal (s,S), test episode 0
    python demo.py --episode 7 --delay 0.15 --policy DQN
    python demo.py --compare-only        # just the final comparison of all policies
"""
from __future__ import annotations

import argparse
import json
import os
import time

from inventory_rl.config import EnvConfig
from inventory_rl.env import InventoryEnv, DAY_NAMES
from inventory_rl.evaluation import run_episode
from make_figures import load_policies


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--models", default="models")
    ap.add_argument("--policy", default="DQN", choices=["DQN", "Q-learning", "(s,S)", "Seasonal (s,S)"])
    ap.add_argument("--seed", type=int, default=0, help="which trained seed to load")
    ap.add_argument("--episode", type=int, default=0, help="index of the test episode")
    ap.add_argument("--delay", type=float, default=0.05, help="seconds between printed days")
    ap.add_argument("--compare-only", action="store_true")
    args = ap.parse_args()

    conf = json.load(open(os.path.join(args.results, "config.json")))
    env_cfg = EnvConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in conf["env"].items()})
    test_seed = conf["final_eval_seed"] + args.episode
    pols = load_policies(args.results, args.models, env_cfg, seed=args.seed)
    env = InventoryEnv(env_cfg)

    if not args.compare_only:
        pol = pols[args.policy]
        obs, info = env.reset(seed=test_seed)
        print(f"Policy: {args.policy} | test episode {args.episode} | start stock {env.on_hand}, "
              f"first day {DAY_NAMES[env.dow]}\n")
        total, done = 0.0, False
        while not done:
            a = pol(obs, info["state"])
            obs, r, term, trunc, info = env.step(a)
            total += r
            print(env.render() + f" | cumulative {total:8.1f}")
            time.sleep(args.delay)
            done = term or trunc

    print(f"\nAll policies on test episode {args.episode} (identical demand):")
    for name, pol in pols.items():
        s = run_episode(pol, env, test_seed)
        print(f"  {name:15s} profit {s['profit']:8.1f} | fill rate {s['fill_rate']:.3f} | "
              f"avg stock {s['avg_stock']:5.1f} | orders {s['n_orders']:2d}")


if __name__ == "__main__":
    main()
