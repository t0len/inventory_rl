"""All experiment parameters in one place, so results are reproducible."""
from dataclasses import dataclass, field, asdict


@dataclass
class EnvConfig:
    horizon: int = 91                 # days per episode (13 weeks)
    lead_time: int = 2                # days between placing an order and receiving it
    capacity: int = 80                # warehouse capacity (units); overflow is wasted
    max_order: int = 40               # largest order size
    order_step: int = 4               # order sizes are 0, 4, 8, ..., 40  -> 11 actions
    base_demand: float = 10.0         # mean daily demand before seasonality
    # Multiplier of mean demand for Mon..Sun (averages to 1.0)
    weekly_pattern: tuple = (0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 1.2)
    price: float = 5.0                # revenue per unit sold
    unit_cost: float = 2.0            # purchase cost per unit ordered
    fixed_cost: float = 10.0          # fixed cost per order (delivery), paid if order > 0
    holding_cost: float = 0.25        # cost per unit kept in stock overnight
    stockout_penalty: float = 2.0     # goodwill penalty per unit of unmet demand (lost sale)
    init_inventory_max: int = 40      # initial on-hand stock ~ U{0..init_inventory_max}


@dataclass
class DQNConfig:
    total_steps: int = 150_000
    gamma: float = 0.99
    lr: float = 5e-4
    batch_size: int = 128
    buffer_size: int = 100_000
    learning_starts: int = 2_000
    train_freq: int = 1
    target_update: int = 1_000        # hard target-network update period (steps)
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_fraction: float = 0.4         # fraction of training over which epsilon decays
    hidden: int = 128
    reward_scale: float = 0.01        # rewards are divided by 100 for stable Q-targets
    double_dqn: bool = True
    grad_clip: float = 10.0
    eval_every: int = 5_000           # steps between validation evaluations
    eval_episodes: int = 50           # validation episodes (also used to pick the best checkpoint)


@dataclass
class QLConfig:
    episodes: int = 4_000
    gamma: float = 0.99
    alpha: float = 0.1
    eps_start: float = 1.0
    eps_end: float = 0.02
    eps_fraction: float = 0.6
    ip_bin: int = 4                   # inventory-position bucket width
    ip_max: int = 120                 # inventory positions above this share the last bucket
    eval_every_episodes: int = 55     # ~5k env steps, aligned with DQN curves
    eval_episodes: int = 50


@dataclass
class ExperimentConfig:
    seeds: tuple = (0, 1, 2, 3, 4)
    final_eval_episodes: int = 200
    final_eval_seed: int = 10_000     # test episodes use seeds 10000..10199
    curve_eval_seed: int = 20_000     # validation episodes (learning curves, checkpoint selection) use 20000..
    tuning_seed: int = 30_000         # baseline tuning uses 30000.. (disjoint from test)
    tuning_episodes: int = 60
    env: EnvConfig = field(default_factory=EnvConfig)
    dqn: DQNConfig = field(default_factory=DQNConfig)
    ql: QLConfig = field(default_factory=QLConfig)

    def to_dict(self):
        return asdict(self)
