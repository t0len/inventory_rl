"""Deep Q-Network (Mnih et al., 2015) with Double-DQN targets (van Hasselt et al., 2016).

Components: experience replay, a target network with periodic hard updates,
epsilon-greedy exploration with linear decay, Huber loss, gradient clipping.
"""
from __future__ import annotations

import copy
import random

import numpy as np
import torch
import torch.nn as nn

from .config import DQNConfig, EnvConfig
from .env import InventoryEnv
from .evaluation import mean_profit


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    def __init__(self, obs_dim: int, size: int, rng: np.random.Generator):
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.act = np.zeros(size, dtype=np.int64)
        self.rew = np.zeros(size, dtype=np.float32)
        self.term = np.zeros(size, dtype=np.float32)
        self.size, self.ptr, self.full, self.rng = size, 0, False, rng

    def add(self, o, a, r, o2, term):
        i = self.ptr
        self.obs[i], self.act[i], self.rew[i], self.next_obs[i], self.term[i] = o, a, r, o2, term
        self.ptr = (i + 1) % self.size
        self.full = self.full or self.ptr == 0

    def __len__(self):
        return self.size if self.full else self.ptr

    def sample(self, n):
        idx = self.rng.integers(0, len(self), size=n)
        return (torch.from_numpy(self.obs[idx]), torch.from_numpy(self.act[idx]),
                torch.from_numpy(self.rew[idx]), torch.from_numpy(self.next_obs[idx]),
                torch.from_numpy(self.term[idx]))


class DQNPolicy:
    name = "DQN"

    def __init__(self, net: QNetwork):
        self.net = net

    @torch.no_grad()
    def __call__(self, obs, state):
        q = self.net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return int(q.argmax(dim=1).item())

    @torch.no_grad()
    def q_values(self, obs):
        return self.net(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)).squeeze(0).numpy()


def train_dqn(env_cfg: EnvConfig, cfg: DQNConfig, seed: int, curve_seed0: int, log=print):
    """Returns (best-checkpoint policy, last-iterate policy, learning curve)."""
    set_global_seed(seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    env = InventoryEnv(env_cfg)
    n_actions = env.action_space.n

    q_net = QNetwork(env.obs_dim, n_actions, cfg.hidden)
    target_net = QNetwork(env.obs_dim, n_actions, cfg.hidden)
    target_net.load_state_dict(q_net.state_dict())
    opt = torch.optim.Adam(q_net.parameters(), lr=cfg.lr)
    buffer = ReplayBuffer(env.obs_dim, cfg.buffer_size, rng)
    policy = DQNPolicy(q_net)
    decay_steps = max(1, int(cfg.eps_fraction * cfg.total_steps))

    curve = []
    best_profit, best_state = -np.inf, copy.deepcopy(q_net.state_dict())
    obs, _ = env.reset(seed=seed)
    episode = 0
    for step in range(1, cfg.total_steps + 1):
        eps = cfg.eps_start + (cfg.eps_end - cfg.eps_start) * min(1.0, step / decay_steps)
        a = int(rng.integers(n_actions)) if rng.random() < eps else policy(obs, None)
        obs2, r, term, trunc, _ = env.step(a)
        buffer.add(obs, a, r * cfg.reward_scale, obs2, float(term))
        obs = obs2
        if term or trunc:
            obs, _ = env.reset()
            episode += 1

        if step >= cfg.learning_starts and step % cfg.train_freq == 0:
            o, a_b, r_b, o2, t_b = buffer.sample(cfg.batch_size)
            with torch.no_grad():
                if cfg.double_dqn:
                    a2 = q_net(o2).argmax(dim=1, keepdim=True)
                    q_next = target_net(o2).gather(1, a2).squeeze(1)
                else:
                    q_next = target_net(o2).max(dim=1).values
                target = r_b + cfg.gamma * (1.0 - t_b) * q_next
            q = q_net(o).gather(1, a_b.unsqueeze(1)).squeeze(1)
            loss = nn.functional.smooth_l1_loss(q, target)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_net.parameters(), cfg.grad_clip)
            opt.step()

        if step % cfg.target_update == 0:
            target_net.load_state_dict(q_net.state_dict())

        if step % cfg.eval_every == 0:
            p = mean_profit(policy, env_cfg, cfg.eval_episodes, curve_seed0)
            curve.append({"step": step, "episode": episode, "eval_profit": p, "epsilon": eps})
            # checkpoint selection on validation episodes (disjoint from the test set)
            if p > best_profit:
                best_profit, best_state = p, copy.deepcopy(q_net.state_dict())
            if step % (cfg.eval_every * 6) == 0:
                log(f"  [DQN seed {seed}] step {step:7d} eps {eps:.2f} eval profit {p:8.1f}")
    best_net = QNetwork(env.obs_dim, n_actions, cfg.hidden)
    best_net.load_state_dict(best_state)
    return DQNPolicy(best_net), policy, curve
