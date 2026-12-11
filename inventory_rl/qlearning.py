"""Tabular Q-learning on a hand-crafted discretisation of the state.

State features: (day of week, bucketed inventory position). The split of the
inventory position between "on hand" and "in transit" is dropped to keep the
table small (7 x 31 states x 11 actions); this aliasing is one of the reasons
function approximation (DQN) is expected to do better.
"""
from __future__ import annotations

import numpy as np

from .config import EnvConfig, QLConfig
from .env import InventoryEnv
from .evaluation import mean_profit


class QTablePolicy:
    name = "Q-learning"

    def __init__(self, Q: np.ndarray, env_cfg: EnvConfig, ql_cfg: QLConfig):
        self.Q, self.env_cfg, self.ql_cfg = Q, env_cfg, ql_cfg
        self.n_bins = ql_cfg.ip_max // ql_cfg.ip_bin + 1

    def index(self, state) -> int:
        b = min(state["inventory_position"] // self.ql_cfg.ip_bin, self.n_bins - 1)
        return state["dow"] * self.n_bins + b

    def __call__(self, obs, state):
        return int(np.argmax(self.Q[self.index(state)]))


def train_qlearning(env_cfg: EnvConfig, cfg: QLConfig, seed: int, curve_seed0: int, log=print):
    rng = np.random.default_rng(seed)
    env = InventoryEnv(env_cfg)
    n_bins = cfg.ip_max // cfg.ip_bin + 1
    Q = np.zeros((7 * n_bins, env.action_space.n))
    policy = QTablePolicy(Q, env_cfg, cfg)
    decay_eps = max(1, int(cfg.eps_fraction * cfg.episodes))
    curve, steps = [], 0

    obs, info = env.reset(seed=seed)
    for ep in range(cfg.episodes):
        if ep > 0:
            obs, info = env.reset()
        s = policy.index(info["state"])
        eps = cfg.eps_start + (cfg.eps_end - cfg.eps_start) * min(1.0, ep / decay_eps)
        done = False
        while not done:
            a = int(rng.integers(Q.shape[1])) if rng.random() < eps else int(np.argmax(Q[s]))
            obs, r, term, trunc, info = env.step(a)
            s2 = policy.index(info["state"])
            # time-limit truncation is not a true terminal state -> still bootstrap
            target = r + (0.0 if term else cfg.gamma * Q[s2].max())
            Q[s, a] += cfg.alpha * (target - Q[s, a])
            s, steps, done = s2, steps + 1, term or trunc
        if (ep + 1) % cfg.eval_every_episodes == 0 or ep == cfg.episodes - 1:
            p = mean_profit(policy, env_cfg, cfg.eval_episodes, curve_seed0)
            curve.append({"step": steps, "episode": ep + 1, "eval_profit": p, "epsilon": eps})
            if (ep + 1) % (cfg.eval_every_episodes * 10) == 0:
                log(f"  [QL seed {seed}] ep {ep + 1:5d} steps {steps:7d} eps {eps:.2f} eval profit {p:8.1f}")
    return policy, curve
