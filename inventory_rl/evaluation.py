"""Policy evaluation with common random numbers.

A policy is any callable `policy(obs, state) -> action_index`, where `state` is
the raw state dict from the environment. Episode i is always reset with seed
`seed0 + i`, so every policy faces exactly the same demand sequences (demand is
drawn from the env RNG once per day regardless of the action).
"""
from __future__ import annotations

import numpy as np

from .config import EnvConfig
from .env import InventoryEnv


def run_episode(policy, env: InventoryEnv, seed: int, record: bool = False):
    obs, info = env.reset(seed=seed)
    state = info["state"]
    totals = dict(profit=0.0, demand=0, sales=0, lost=0, orders=0, wasted=0, on_hand_sum=0)
    trace = []
    done = False
    while not done:
        a = policy(obs, state)
        obs, r, term, trunc, info = env.step(a)
        state = info["state"]
        totals["profit"] += r
        totals["demand"] += info["demand"]
        totals["sales"] += info["sales"]
        totals["lost"] += info["lost"]
        totals["orders"] += int(info["order"] > 0)
        totals["wasted"] += info["wasted"]
        totals["on_hand_sum"] += info["on_hand"]
        if record:
            trace.append({k: v for k, v in info.items() if k != "state"})
        done = term or trunc
    T = env.cfg.horizon
    summary = {
        "profit": totals["profit"],
        "fill_rate": totals["sales"] / max(1, totals["demand"]),
        "avg_stock": totals["on_hand_sum"] / T,
        "n_orders": totals["orders"],
        "lost_units": totals["lost"],
        "wasted_units": totals["wasted"],
    }
    return (summary, trace) if record else summary


def evaluate(policy, env_cfg: EnvConfig, n_episodes: int, seed0: int) -> list[dict]:
    env = InventoryEnv(env_cfg)
    return [run_episode(policy, env, seed0 + i) for i in range(n_episodes)]


def mean_profit(policy, env_cfg: EnvConfig, n_episodes: int, seed0: int) -> float:
    return float(np.mean([e["profit"] for e in evaluate(policy, env_cfg, n_episodes, seed0)]))
