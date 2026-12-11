"""Build all report figures from saved results (no retraining needed).

Usage:
    python make_figures.py                 # reads results/ + models/, writes figures/
    python make_figures.py --quick         # reads results_quick/ + models_quick/
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from inventory_rl.config import EnvConfig, DQNConfig, QLConfig
from inventory_rl.baselines import SSPolicy, SeasonalSSPolicy
from inventory_rl.dqn import QNetwork, DQNPolicy
from inventory_rl.env import InventoryEnv, DAY_NAMES
from inventory_rl.evaluation import run_episode
from inventory_rl.qlearning import QTablePolicy

# Fixed colour per method (identity never changes between figures)
COLORS = {
    "DQN": "#257de0",
    "DQN (last iterate)": "#6a4ce2",
    "Q-learning": "#f47230",
    "(s,S)": "#00b894",
    "Seasonal (s,S)": "#c98a00",
    "Random": "#9c9c9c",
}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
ORDER = ["Seasonal (s,S)", "DQN", "DQN (last iterate)", "(s,S)", "Q-learning", "Random"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
})


def load_policies(res, mdl, env_cfg, seed=0):
    params = json.load(open(os.path.join(res, "baseline_params.json")))
    ss = SSPolicy(env_cfg, params["ss"]["s"], params["ss"]["S"])
    sss = SeasonalSSPolicy(env_cfg, params["seasonal_ss"]["z"], params["seasonal_ss"]["extra_days"])
    env = InventoryEnv(env_cfg)
    net = QNetwork(env.obs_dim, env.action_space.n, DQNConfig().hidden)
    net.load_state_dict(torch.load(os.path.join(mdl, f"dqn_seed{seed}.pt")))
    net.eval()
    dqn = DQNPolicy(net)
    ql = QTablePolicy(np.load(os.path.join(mdl, f"qtable_seed{seed}.npy")), env_cfg, QLConfig())
    return {"DQN": dqn, "Q-learning": ql, "(s,S)": ss, "Seasonal (s,S)": sss}


def fig_learning_curves(res, fig_dir):
    curves = pd.read_csv(os.path.join(res, "learning_curves.csv"))
    summary = pd.read_csv(os.path.join(res, "summary.csv")).set_index("method")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for m in ["DQN", "Q-learning"]:
        g = curves[curves.method == m]
        # Q-learning evaluates per episode count; put both on a common env-step grid
        piv = g.pivot_table(index="step", columns="seed", values="eval_profit")
        piv = piv.interpolate(limit_area="inside")
        mu, sd = piv.mean(axis=1), piv.std(axis=1, ddof=1)
        ax.plot(piv.index, mu, color=COLORS[m], lw=2, label=f"{m} (mean of {piv.shape[1]} seeds)")
        ax.fill_between(piv.index, mu - sd, mu + sd, color=COLORS[m], alpha=0.18, lw=0)
    for b in ["Seasonal (s,S)", "(s,S)"]:
        y = summary.loc[b, "profit_mean"]
        ax.axhline(y, color=COLORS[b], lw=1.5, ls="--")
        ax.text(ax.get_xlim()[1], y, f" {b}", color=TEXT, va="center", fontsize=9)
    ax.set_xlabel("Environment steps (days simulated)")
    ax.set_ylabel("Mean profit per episode\n(50 validation episodes)")
    ax.set_title("Learning curves (shaded: ±1 std across seeds)", loc="left")
    lo = min(summary.loc["(s,S)", "profit_mean"] - 900, 0)
    ax.set_ylim(lo, summary.loc["Seasonal (s,S)", "profit_mean"] + 250)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "learning_curves.png"), bbox_inches="tight")
    plt.close(fig)


def fig_final_profit(res, fig_dir):
    df = pd.read_csv(os.path.join(res, "test_episodes.csv"))
    summary = pd.read_csv(os.path.join(res, "summary.csv")).set_index("method")
    methods = [m for m in ORDER if m != "Random"]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for i, m in enumerate(methods):
        y = len(methods) - 1 - i
        mu = summary.loc[m, "profit_mean"]
        if m in ("DQN", "DQN (last iterate)", "Q-learning"):
            per_seed = df[df.method == m].groupby("seed")["profit"].mean()
            err = summary.loc[m, "profit_std_seeds"]
            ax.scatter(per_seed, np.full(len(per_seed), y), s=40, color=COLORS[m],
                       edgecolor="white", linewidth=1.5, zorder=3)
            lab = f"{mu:,.0f} ± {err:,.0f} (std over {len(per_seed)} seeds)"
        else:
            err = summary.loc[m, "profit_ci95_episodes"]
            lab = f"{mu:,.0f} ± {err:,.0f} (95% CI, deterministic)"
        ax.errorbar(mu, y, xerr=err, fmt="|", color=TEXT, ms=18, mew=2, capsize=4, zorder=4)
        ax.text(mu, y + 0.28, lab, ha="center", fontsize=8.5, color=TEXT)
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels(methods[::-1])
    ax.set_ylim(-0.6, len(methods) - 0.3)
    ax.set_xlabel("Mean profit per 91-day episode on 200 test episodes")
    rnd = summary.loc["Random", "profit_mean"]
    ax.set_title(f"Test performance (dots: individual seeds; Random policy = {rnd:,.0f}, off scale)",
                 loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "final_profit.png"), bbox_inches="tight")
    plt.close(fig)


def fig_profit_distribution(res, fig_dir):
    df = pd.read_csv(os.path.join(res, "test_episodes.csv"))
    methods = [m for m in ORDER if m != "Random"]
    data = [df[df.method == m]["profit"].values for m in methods]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bp = ax.boxplot(data, orientation="horizontal", patch_artist=True, widths=0.55, showfliers=False,
                    medianprops=dict(color=TEXT, lw=1.5))
    for patch, m in zip(bp["boxes"], methods):
        patch.set_facecolor(COLORS[m]); patch.set_alpha(0.55); patch.set_edgecolor(COLORS[m])
    ax.set_yticks(range(1, len(methods) + 1))
    ax.set_yticklabels(methods)
    ax.invert_yaxis()
    ax.set_xlabel("Profit per episode (all test episodes; RL methods pooled over seeds)")
    ax.set_title("Distribution of episode profit", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "profit_distribution.png"), bbox_inches="tight")
    plt.close(fig)


def policy_grid(policy, env_cfg, pipeline=(0, 0)):
    """Order size chosen for each (day of week, on-hand stock) with a fixed pipeline."""
    env = InventoryEnv(env_cfg)
    on_hands = np.arange(0, env_cfg.capacity + 1, 2)
    grid = np.zeros((7, len(on_hands)))
    for d in range(7):
        for j, oh in enumerate(on_hands):
            env.on_hand, env.dow = int(oh), d
            env.pipeline = np.array(pipeline, dtype=np.int64)
            a = policy(env._obs(), env.state_dict())
            grid[d, j] = env.order_levels[a]
    return on_hands, grid


def fig_policy_heatmaps(res, mdl, fig_dir, env_cfg):
    pols = load_policies(res, mdl, env_cfg)
    names = ["DQN", "Seasonal (s,S)", "(s,S)", "Q-learning"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.2), sharex=True, sharey=True)
    im = None
    for ax, n in zip(axes.flat, names):
        x, g = policy_grid(pols[n], env_cfg)
        im = ax.imshow(g, aspect="auto", cmap="Blues", vmin=0, vmax=env_cfg.max_order,
                       extent=[x[0] - 1, x[-1] + 1, 6.5, -0.5], interpolation="nearest")
        ax.set_title(n + (" (seed 0)" if n in ("DQN", "Q-learning") else ""), loc="left")
        ax.set_yticks(range(7)); ax.set_yticklabels(DAY_NAMES)
        ax.grid(False)
    for ax in axes[1]:
        ax.set_xlabel("Units on hand (nothing in transit)")
    cb = fig.colorbar(im, ax=axes, shrink=0.85, pad=0.02)
    cb.set_label("Order size (units)")
    fig.suptitle("Learned vs. hand-crafted ordering policies", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.savefig(os.path.join(fig_dir, "policy_heatmaps.png"), bbox_inches="tight")
    plt.close(fig)


def fig_trajectory(res, mdl, fig_dir, env_cfg, test_seed):
    pols = load_policies(res, mdl, env_cfg)
    env = InventoryEnv(env_cfg)
    traces = {}
    for n in ["DQN", "Seasonal (s,S)"]:
        summ, tr = run_episode(pols[n], env, test_seed, record=True)
        traces[n] = (summ, pd.DataFrame(tr))
    days = np.arange(env_cfg.horizon)[:42]   # first 6 weeks for readability
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.4, 1]})
    d0 = traces["DQN"][1].iloc[days]
    axes[0].bar(days, d0["demand"], color="#bdbdbd", width=0.8)
    axes[0].set_ylabel("Demand")
    axes[0].set_title("Example test episode, first 6 weeks (same demand for both policies)", loc="left")
    w = 0.4
    for k, (n, (summ, tr)) in enumerate(traces.items()):
        t = tr.iloc[days]
        axes[1].step(days, t["on_hand"], where="mid", color=COLORS[n], lw=2,
                     label=f"{n}: episode profit {summ['profit']:,.0f}")
        lost_days = t[t["lost"] > 0]
        axes[1].scatter(lost_days["day"], np.zeros(len(lost_days)) - 2 - 2 * k, marker="v", s=30,
                        color=COLORS[n], zorder=3)
        axes[2].bar(days + (k - 0.5) * w, t["order"], width=w, color=COLORS[n], label=n)
    axes[1].set_ylabel("Stock at end of day")
    axes[1].legend(loc="upper right")
    axes[1].text(days[-1], -6.5, "▼ = day with lost sales", fontsize=8, color=MUTED, ha="right")
    axes[2].set_ylabel("Order size")
    axes[2].set_xlabel("Day")
    for d in days[::7]:
        for ax in axes:
            ax.axvline(d - 0.5, color=GRID, lw=0.8, zorder=0)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "trajectory.png"), bbox_inches="tight")
    plt.close(fig)


def fig_ss_tuning(res, fig_dir):
    t = pd.read_csv(os.path.join(res, "tuning_ss.csv"))
    piv = t.pivot(index="S", columns="s", values="profit")
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    im = ax.imshow(piv.clip(lower=0).values, origin="lower", aspect="auto", cmap="Blues",
                   extent=[piv.columns.min() - 2, piv.columns.max() + 2,
                           piv.index.min() - 2, piv.index.max() + 2])
    best = t.loc[t.profit.idxmax()]
    ax.scatter([best.s], [best.S], marker="x", color=TEXT, s=60)
    ax.annotate(f"best: s={int(best.s)}, S={int(best.S)}\nprofit {best.profit:,.0f}",
                (best.s, best.S), xytext=(12, 12), textcoords="offset points", fontsize=9)
    ax.set_xlabel("Reorder point s"); ax.set_ylabel("Order-up-to level S")
    ax.set_title("(s,S) baseline grid search (tuning episodes)", loc="left")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax); cb.set_label("Mean profit (negative clipped to 0)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "ss_tuning.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    res, mdl, fig_dir = (("results_quick", "models_quick", "figures_quick") if args.quick
                         else ("results", "models", "figures"))
    os.makedirs(fig_dir, exist_ok=True)
    env_cfg = EnvConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in
                           json.load(open(os.path.join(res, "config.json")))["env"].items()})
    test_seed = json.load(open(os.path.join(res, "config.json")))["final_eval_seed"]
    fig_learning_curves(res, fig_dir)
    fig_final_profit(res, fig_dir)
    fig_profit_distribution(res, fig_dir)
    fig_policy_heatmaps(res, mdl, fig_dir, env_cfg)
    fig_trajectory(res, mdl, fig_dir, env_cfg, test_seed)
    fig_ss_tuning(res, fig_dir)
    print(f"Figures written to {fig_dir}/")


if __name__ == "__main__":
    main()
