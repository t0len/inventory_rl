"""Single-product inventory control environment with stochastic seasonal demand.

Every day (one step):
  1. The order placed `lead_time` days ago arrives and is added to stock
     (anything above warehouse capacity is wasted).
  2. The agent chooses how many units to order (arrives in `lead_time` days).
  3. Customer demand ~ Poisson(base_demand * weekly_pattern[day_of_week]) is
     realised. Unmet demand is lost (no backorders).
  4. Reward = revenue - ordering cost - holding cost - stockout penalty.

The episode is cut after `horizon` days. That is a time limit, not a real end
state, so it is reported as `truncated=True` (the business keeps running).
"""
from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .config import EnvConfig

DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


class InventoryEnv(gym.Env):
    metadata = {"render_modes": ["ansi"]}

    def __init__(self, config: EnvConfig | None = None, render_mode: str | None = None):
        super().__init__()
        self.cfg = config or EnvConfig()
        c = self.cfg
        assert c.lead_time >= 1
        self.order_levels = np.arange(0, c.max_order + 1, c.order_step, dtype=np.int64)
        self.action_space = spaces.Discrete(len(self.order_levels))
        # obs = [on_hand/capacity, pipeline_1..L / max_order, one-hot day of week]
        self.obs_dim = 1 + c.lead_time + 7
        self.observation_space = spaces.Box(0.0, 1.0, shape=(self.obs_dim,), dtype=np.float32)
        self.render_mode = render_mode
        self.weekly_pattern = np.asarray(c.weekly_pattern, dtype=np.float64)

        self.on_hand = 0
        self.pipeline = np.zeros(c.lead_time, dtype=np.int64)  # pipeline[0] arrives tomorrow
        self.dow = 0
        self.t = 0
        self.last_info: dict = {}

    # ------------------------------------------------------------------ helpers
    def mean_demand(self, dow: int) -> float:
        return self.cfg.base_demand * self.weekly_pattern[dow % 7]

    @property
    def inventory_position(self) -> int:
        """Stock on hand plus everything already ordered but not yet received."""
        return int(self.on_hand + self.pipeline.sum())

    def state_dict(self) -> dict:
        """Raw (un-normalised) state, used by heuristic baselines and tabular Q-learning."""
        return {
            "on_hand": int(self.on_hand),
            "pipeline": self.pipeline.copy(),
            "dow": int(self.dow),
            "t": int(self.t),
            "inventory_position": self.inventory_position,
        }

    def _obs(self) -> np.ndarray:
        c = self.cfg
        obs = np.zeros(self.obs_dim, dtype=np.float32)
        obs[0] = self.on_hand / c.capacity
        obs[1:1 + c.lead_time] = self.pipeline / c.max_order
        obs[1 + c.lead_time + self.dow] = 1.0
        return obs

    # ---------------------------------------------------------------- gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        c = self.cfg
        self.on_hand = int(self.np_random.integers(0, c.init_inventory_max + 1))
        self.pipeline = np.zeros(c.lead_time, dtype=np.int64)
        self.dow = int(self.np_random.integers(0, 7))
        self.t = 0
        self.last_info = {}
        return self._obs(), {"state": self.state_dict()}

    def step(self, action):
        c = self.cfg
        action = int(action)
        assert self.action_space.contains(action), f"invalid action {action}"

        # 1) receive the order that is due today
        arrived = int(self.pipeline[0])
        self.pipeline[:-1] = self.pipeline[1:]
        self.pipeline[-1] = 0
        stock = self.on_hand + arrived
        wasted = max(0, stock - c.capacity)
        self.on_hand = min(stock, c.capacity)

        # 2) place a new order (arrives after lead_time days)
        q = int(self.order_levels[action])
        self.pipeline[-1] = q

        # 3) demand and sales
        demand = int(self.np_random.poisson(self.mean_demand(self.dow)))
        sales = min(self.on_hand, demand)
        lost = demand - sales
        self.on_hand -= sales

        # 4) reward
        revenue = c.price * sales
        order_cost = (c.fixed_cost if q > 0 else 0.0) + c.unit_cost * q
        holding = c.holding_cost * self.on_hand
        penalty = c.stockout_penalty * lost
        reward = revenue - order_cost - holding - penalty

        info = {
            "day": self.t, "dow": self.dow, "arrived": arrived, "wasted": wasted,
            "order": q, "demand": demand, "sales": sales, "lost": lost,
            "on_hand": int(self.on_hand), "revenue": revenue, "order_cost": order_cost,
            "holding_cost": holding, "stockout_penalty": penalty, "reward": reward,
        }
        self.last_info = info

        self.t += 1
        self.dow = (self.dow + 1) % 7
        terminated = False
        truncated = self.t >= c.horizon
        info["state"] = self.state_dict()
        return self._obs(), float(reward), terminated, truncated, info

    def render(self):
        i = self.last_info
        if not i:
            return f"t=0 on_hand={self.on_hand} pipeline={self.pipeline.tolist()}"
        return (f"day {i['day']:3d} {DAY_NAMES[i['dow']]} | order {i['order']:2d} | "
                f"demand {i['demand']:2d} sold {i['sales']:2d} lost {i['lost']:2d} | "
                f"stock {i['on_hand']:3d} | reward {i['reward']:7.2f}")
