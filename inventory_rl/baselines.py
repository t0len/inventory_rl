"""Non-learning baselines from operations research, plus a random policy.

All baselines use the same discrete action set as the RL agents
(order sizes 0, 4, ..., 40), so the comparison is fair.
"""
from __future__ import annotations

import itertools

import numpy as np

from .config import EnvConfig
from .evaluation import mean_profit


def _to_action(q: float, cfg: EnvConfig) -> int:
    """Round a desired order quantity to the nearest allowed order size."""
    q = float(np.clip(q, 0, cfg.max_order))
    return int(round(q / cfg.order_step))


class RandomPolicy:
    name = "Random"

    def __init__(self, cfg: EnvConfig, seed: int = 0):
        self.n = cfg.max_order // cfg.order_step + 1
        self.rng = np.random.default_rng(seed)

    def __call__(self, obs, state):
        return int(self.rng.integers(self.n))


class SSPolicy:
    """Classic stationary (s, S) policy: if inventory position <= s, order up to S."""
    name = "(s,S)"

    def __init__(self, cfg: EnvConfig, s: int, S: int):
        self.cfg, self.s, self.S = cfg, s, S

    def __call__(self, obs, state):
        ip = state["inventory_position"]
        if ip <= self.s:
            return _to_action(self.S - ip, self.cfg)
        return 0


class SeasonalSSPolicy:
    """Forecast-based (s_t, S_t) policy that knows the true weekly demand pattern.

    Reorder point s_t covers expected demand over the protection interval
    (today + lead time) plus z standard deviations of safety stock; the
    order-up-to level S_t covers `extra_days` more days. This is a strong,
    hand-crafted heuristic that uses knowledge the RL agent must learn itself.
    """
    name = "Seasonal (s,S)"

    def __init__(self, cfg: EnvConfig, z: float, extra_days: int):
        self.cfg, self.z, self.extra_days = cfg, z, extra_days
        self.mu = cfg.base_demand * np.asarray(cfg.weekly_pattern)

    def _cover(self, dow: int, days: int) -> float:
        return float(sum(self.mu[(dow + k) % 7] for k in range(days)))

    def __call__(self, obs, state):
        L, dow, ip = self.cfg.lead_time, state["dow"], state["inventory_position"]
        protect = self._cover(dow, L + 1)
        safety = self.z * np.sqrt(protect)          # Poisson: variance = mean
        s_t = protect + safety
        if ip < s_t:
            S_t = self._cover(dow, L + 1 + self.extra_days) + safety
            return _to_action(S_t - ip, self.cfg)
        return 0


def tune_ss(cfg: EnvConfig, n_episodes: int, seed0: int):
    """Grid search over (s, S) on tuning episodes (disjoint from the test set)."""
    rows = []
    for s in range(0, 81, 4):
        for S in range(s + 4, 161, 4):
            p = mean_profit(SSPolicy(cfg, s, S), cfg, n_episodes, seed0)
            rows.append({"s": s, "S": S, "profit": p})
    best = max(rows, key=lambda r: r["profit"])
    return SSPolicy(cfg, best["s"], best["S"]), rows


def tune_seasonal_ss(cfg: EnvConfig, n_episodes: int, seed0: int):
    rows = []
    for z, extra in itertools.product(np.arange(-1.0, 3.01, 0.25), range(0, 7)):
        p = mean_profit(SeasonalSSPolicy(cfg, float(z), extra), cfg, n_episodes, seed0)
        rows.append({"z": float(z), "extra_days": extra, "profit": p})
    best = max(rows, key=lambda r: r["profit"])
    return SeasonalSSPolicy(cfg, best["z"], best["extra_days"]), rows
