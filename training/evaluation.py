"""
Shared evaluation helpers: run a policy for many episodes on fresh classroom
starts and summarise the results. Used by evaluate.py (report figures/tables)
and training/seed_study.py (several training seeds).

Two scenarios are used, both on starting states the agents were never trained on
(the environment seed is different from the training seed):
  unseen_start  the normal environment, 100 new random starting states
  stress_test   a harder classroom: power cuts 2.5x as often and learners
                struggle 1.5x as fast
"""
from __future__ import annotations

import csv
import math
from collections import Counter, deque

import numpy as np
import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type

from environment.custom_env import ClassroomTutorEnv as Env

EVAL_SEED0 = 5000          # training uses seed 0; evaluation starts are 5000, 5001, ...


def make_unseen_env(seed: int, shaping_gamma: float = Env.SHAPING_GAMMA) -> Env:
    return Env(seed=seed, shaping_gamma=shaping_gamma)


def make_stress_env(seed: int, shaping_gamma: float = Env.SHAPING_GAMMA) -> Env:
    env = Env(seed=seed, shaping_gamma=shaping_gamma)
    env.P_POWER_CUT = 0.10
    env.P_POWER_BACK = 0.05
    env.GAP_RATE = (env.GAP_RATE * 1.5).astype(np.float32)
    return env


SCENARIOS = {"unseen_start": make_unseen_env, "stress_test": make_stress_env}


# ---------------------------------------------------------------- policies
def actor_policy(actor, kind: str, greedy: bool | None = None):
    """Wrap a trained TorchRL actor as policy(env, obs) -> action. DQN is greedy; PG models sample unless greedy=True."""
    use_greedy = (kind == "dqn") if greedy is None else greedy
    mode = ExplorationType.MODE if use_greedy else ExplorationType.RANDOM

    def policy(env, obs):
        td = TensorDict({"observation": torch.as_tensor(obs).unsqueeze(0)}, batch_size=[1])
        with torch.no_grad(), set_exploration_type(mode):
            return int(actor(td)["action"].item())
    return policy


def random_policy(env, obs):
    return int(env.action_space.sample())


def scripted_tutor(env, obs):
    """Hand-written reference: charge when low (and the power is on), otherwise go to the learner with the best need per walking distance."""
    if (env.battery < 0.38 and env.power_ok) or env.battery < 0.2:
        return Env.CHARGE_ACTION
    best = None
    for i in range(Env.N_LEARNERS):
        if env.present[i]:
            score = env.gap[i] / (env.distance_to_learner(i) + 3) + (0.4 * env.gap[i] if env.patience[i] < 0.5 else 0.0)
            if best is None or score > best[0]:
                best = (score, i)
    return best[1] if best else Env.WAIT_ACTION


def nearest_first(env, obs):
    """Naive reference: always help whoever is closest."""
    if (env.battery < 0.38 and env.power_ok) or env.battery < 0.2:
        return Env.CHARGE_ACTION
    options = [(env.distance_to_learner(i), i) for i in range(Env.N_LEARNERS) if env.present[i]]
    return min(options)[1] if options else Env.WAIT_ACTION


# ---------------------------------------------------------------- running
def run_episode(env: Env, policy, seed: int) -> dict:
    torch.manual_seed(seed)
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    total, shaped_total, done, actions = 0.0, 0.0, False, Counter()
    while not done:
        action = policy(env, obs)
        obs, reward, terminated, truncated, info = env.step(action)
        shaped_total += reward
        # I remove this bonus for the score, since I want all four agents compared on the same task reward.
        total += reward - env.last_reward_terms["guidance"]
        done = terminated or truncated
        actions["help" if action < Env.CHARGE_ACTION else "charge" if action == Env.CHARGE_ACTION else "wait"] += 1
    return {"reward": total, "shaped_reward": shaped_total,
            "points": info["points"], "kept": info["n_present"],
            "dead_tablet": int(info["stranded"]), "actions": actions}


def evaluate(
    policy,
    scenario: str = "unseen_start",
    n: int = 100,
    seed0: int = EVAL_SEED0,
    shaping_gamma: float = Env.SHAPING_GAMMA,
) -> dict:
    """Score the task return separately so different shaping gammas compare fairly."""
    make_env = SCENARIOS[scenario]
    runs = [
        run_episode(make_env(seed0 + i, shaping_gamma), policy, seed0 + i)
        for i in range(n)
    ]
    rewards = np.array([r["reward"] for r in runs])
    shaped_rewards = np.array([r["shaped_reward"] for r in runs])
    totals = sum((r["actions"] for r in runs), Counter())
    n_act = max(1, sum(totals.values()))
    return {
        "episodes": n,
        "mean_reward": float(rewards.mean()),
        "std_reward": float(rewards.std(ddof=1)) if n > 1 else 0.0,
        "ci95": float(1.96 * rewards.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0,
        "mean_shaped_reward": float(shaped_rewards.mean()),
        "mean_points": float(np.mean([r["points"] for r in runs])),
        "mean_learners_kept": float(np.mean([r["kept"] for r in runs])),
        "dead_tablet_rate": float(np.mean([r["dead_tablet"] for r in runs])),
        "help_share": totals["help"] / n_act,
        "charge_share": totals["charge"] / n_act,
        "wait_share": totals["wait"] / n_act,
    }


# ---------------------------------------------------------------- loading
def final_hidden_size(algo: str) -> int:
    if algo == "dqn":
        return 128
    with open(f"logs/{algo}_runs.csv") as f:
        for row in csv.DictReader(f):
            if row["run_name"] == f"{algo}_model":
                return int(row.get("hidden_size") or 128)
    return 128


def final_gamma(algo: str) -> float:
    with open(f"logs/{algo}_runs.csv") as f:
        for row in csv.DictReader(f):
            if row["run_name"] == f"{algo}_model":
                return float(row["gamma"])
    raise ValueError(f"No final model row found for {algo} in logs/{algo}_runs.csv")


def load_actor(algo: str, checkpoint: str):
    from play import load_policy          # the same loader play.py uses
    kind = "dqn" if algo == "dqn" else "pg"
    return load_policy(kind, checkpoint, final_hidden_size(algo)), kind
