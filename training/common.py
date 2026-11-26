"""
Small helper functions shared by dqn_training.py and pg_training.py, so I'm
not copy-pasting the same "wrap the env for torchrl" / "build a network"
code twice. Nothing fancy, just the setup bits.
"""
from __future__ import annotations

import csv
import os
import random

import numpy as np
import torch
import torch.nn as nn
from tensordict.nn import TensorDictModule
from torchrl.envs import TransformedEnv, DoubleToFloat, StepCounter
from torchrl.envs.libs.gym import GymWrapper
from torchrl.modules import MLP, ProbabilisticActor, ValueOperator

from environment.custom_env import ClassroomTutorEnv


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_env(seed: int | None = None, shaping_gamma: float | None = None) -> TransformedEnv:
    """Wraps ClassroomTutorEnv so torchrl can use it.

    categorical_action_encoding=True just means actions come in as a single
    integer (0-5) instead of a one-hot vector, which is simpler to work
    with for a plain Discrete action space like ours. Pass the training
    discount through so battery guidance uses the same gamma.
    """
    env = GymWrapper(
        ClassroomTutorEnv(seed=seed, shaping_gamma=shaping_gamma),
        categorical_action_encoding=True,
    )
    env = TransformedEnv(env, DoubleToFloat())
    env = TransformedEnv(env, StepCounter(max_steps=ClassroomTutorEnv.MAX_STEPS))
    if seed is not None:
        env.set_seed(seed)
    return env


def build_q_network(env, hidden_size=128):
    """A plain 2-hidden-layer MLP that predicts a Q-value for every action."""
    n_obs = env.observation_spec["observation"].shape[-1]
    n_actions = env.action_spec.space.n
    net = MLP(
        in_features=n_obs,
        out_features=n_actions,
        num_cells=[hidden_size, hidden_size],
        activation_class=nn.ReLU,
    )
    return TensorDictModule(net, in_keys=["observation"], out_keys=["action_value"])


def build_actor_critic(env, hidden_size=128):
    """Builds the policy (actor) and value function (critic) used by
    REINFORCE / A2C / PPO. All three share this exact same network shape,
    which makes comparing them fair - the only thing that changes between
    them is the loss function / training loop.
    """
    n_obs = env.observation_spec["observation"].shape[-1]
    n_actions = env.action_spec.space.n

    policy_net = MLP(
        in_features=n_obs,
        out_features=n_actions,
        num_cells=[hidden_size, hidden_size],
        activation_class=nn.ReLU,
    )
    policy_module = TensorDictModule(policy_net, in_keys=["observation"], out_keys=["logits"])
    actor = ProbabilisticActor(
        module=policy_module,
        spec=env.action_spec,
        in_keys=["logits"],
        distribution_class=torch.distributions.Categorical,
        return_log_prob=True,
    )

    value_net = MLP(
        in_features=n_obs,
        out_features=1,
        num_cells=[hidden_size, hidden_size],
        activation_class=nn.ReLU,
    )
    critic = ValueOperator(module=value_net, in_keys=["observation"])

    return actor, critic


def log_run(csv_path: str, row: dict) -> None:
    """Records one training run (one summary row) in a CSV in logs/. If a row
    with the same run_name already exists it is replaced, so re-running a run
    never leaves duplicates behind. This feeds the >=10 hyperparameter runs
    per algorithm tables in the report.
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    rows = []
    if os.path.isfile(csv_path):
        with open(csv_path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if r["run_name"] != row["run_name"]]
    rows.append({k: row.get(k, "") for k in row})
    fieldnames = list(row.keys())
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def log_series(csv_path: str, column: str, values) -> None:
    """Writes a per-step series (one row per episode or per update) to its
    own CSV: columns are `index` and `column`. Overwrites on rerun.
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["index", column])
        for i, v in enumerate(values, start=1):
            writer.writerow([i, v])


def episode_rewards_from_batch(batch):
    """A Collector batch can contain several finished episodes glued
    together. This just walks through it and splits out the total reward
    for each episode that actually finished inside this batch.
    """
    reward = batch.get(("next", "reward")).reshape(-1)
    done = batch.get(("next", "done")).reshape(-1)

    episodes = []
    running_total = 0.0
    for r, d in zip(reward.tolist(), done.tolist()):
        running_total += r
        if d:
            episodes.append(running_total)
            running_total = 0.0
    return episodes
