"""
Picks and trains the FINAL model of each algorithm with a two-stage selection.

Stage 1 (the notebook's sweeps): 10-14 short runs per algorithm, one setting changed at a
        time. Each run is one seed and 30k frames, so small differences are mostly noise.
Stage 2 (this file): take the TOP_K best sweep configurations of each algorithm, train each
        one at the algorithm's full budget, score them on 30 *validation* classrooms
        (seeds 3000+, different from both the training seed and the 5000+ test seeds used
        by evaluate.py), and keep the winner as <algo>_model.

Budgets: REINFORCE / A2C / PPO train for 150k frames. DQN is unstable on this task if it
trains for long (it peaks near 30k frames and then degrades), so its final models stop at 30k.

    uv run python -m training.final_models

Writes logs/final_selection.csv (every candidate and its validation score).
"""
from __future__ import annotations

import csv
import logging
import os
import shutil

import training.dqn_training as dqn
import training.pg_training as pg
from training.evaluation import actor_policy, evaluate, load_actor

TOP_K = 3
VAL_SEED0, N_VAL = 3000, 30
FINAL_FRAMES = {"dqn": 30_000, "reinforce": 150_000, "a2c": 150_000, "ppo": 150_000}
ALGOS = ("dqn", "reinforce", "a2c", "ppo")
logging.getLogger("torchrl").setLevel(logging.WARNING)


def _folder(algo: str) -> str:
    return "dqn" if algo == "dqn" else "pg"


def sweep_rows(algo: str) -> list[dict]:
    with open(f"logs/{algo}_runs.csv") as f:
        rows = [r for r in csv.DictReader(f) if "_run" in r["run_name"]]
    return rows


def train_from_row(algo: str, row: dict, run_name: str, seed: int = 0, frames: int | None = None) -> list[float]:
    """Train `algo` with the hyperparameters in a logs/<algo>_runs.csv row; returns the episode rewards."""
    frames = frames or FINAL_FRAMES[algo]
    if algo == "dqn":
        dqn.SEED, dqn.RUN_NAME, dqn.TOTAL_FRAMES = seed, run_name, frames
        dqn.LR, dqn.GAMMA = float(row["learning_rate"]), float(row["gamma"])
        dqn.BUFFER_SIZE, dqn.BATCH_SIZE = int(row["replay_buffer_size"]), int(row["batch_size"])
        dqn.EPS_END, dqn.EPS_DECAY_FRAMES = float(row["eps_end"]), int(row["eps_decay_frames"])
        dqn.TARGET_UPDATE_TAU = float(row["target_update_tau"])
        return dqn.main(verbose=False)
    pg.ALGO, pg.SEED, pg.RUN_NAME, pg.TOTAL_FRAMES = algo, seed, run_name, frames
    pg.LR, pg.GAMMA = float(row["learning_rate"]), float(row["gamma"])
    pg.HIDDEN_SIZE, pg.FRAMES_PER_BATCH = int(row["hidden_size"]), int(row["frames_per_batch"])
    pg.MAX_GRAD_NORM = float(row["max_grad_norm"] or 1.0)
    pg.GAE_LAMBDA = float(row["gae_lambda"] or 0.95)
    pg.ENTROPY_COEF = float(row["entropy_coef"] or 0.01)
    pg.CRITIC_COEF = float(row["critic_coef"] or 0.5)
    pg.CLIP_EPSILON = float(row["clip_epsilon"] or 0.2)
    pg.PPO_EPOCHS = int(row["ppo_epochs"] or 4)
    return pg.main(verbose=False)


def _remove_candidate(algo: str, name: str):
    """Delete a losing candidate's checkpoint, plots, logs and its row in the summary CSV."""
    for p in (f"models/{_folder(algo)}/{name}.pt",):
        if os.path.exists(p):
            os.remove(p)
    shutil.rmtree(f"assets/{algo}/{name}", ignore_errors=True)
    for suffix in ("episodes", "updates"):
        p = f"logs/{algo}/{name}_{suffix}.csv"
        if os.path.exists(p):
            os.remove(p)
    path = f"logs/{algo}_runs.csv"
    with open(path) as f:
        rows = list(csv.DictReader(f))
    keep = [r for r in rows if r["run_name"] != name]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(keep)


def select_and_train_finals(verbose: bool = True) -> dict[str, list[float]]:
    selection, final_rewards = [], {}
    for algo in ALGOS:
        top = sorted(sweep_rows(algo), key=lambda r: float(r["mean_reward_last20"]), reverse=True)[:TOP_K]
        scored = []
        for k, row in enumerate(top, start=1):
            name = f"{algo}_cand{k}"
            train_from_row(algo, row, name)
            actor, kind = load_actor(algo, f"models/{_folder(algo)}/{name}.pt")
            val = evaluate(
                actor_policy(actor, kind),
                "unseen_start",
                n=N_VAL,
                seed0=VAL_SEED0,
                shaping_gamma=float(row["gamma"]),
            )["mean_reward"]
            scored.append((val, row))
            selection.append({"algorithm": algo, "candidate_run": row["run_name"],
                              "sweep_reward_30k": row["mean_reward_last20"], "validation_reward": round(val, 2)})
            _remove_candidate(algo, name)
            if verbose:
                print(f"{algo:10s} {row['run_name']:16s} sweep {float(row['mean_reward_last20']):5.1f}  validation {val:6.1f}", flush=True)
        winner = max(scored, key=lambda s: s[0])[1]
        for s in selection:
            if s["algorithm"] == algo:
                s["chosen"] = "yes" if s["candidate_run"] == winner["run_name"] else ""
        final_rewards[algo] = train_from_row(algo, winner, f"{algo}_model")
        if verbose:
            print(f"{algo:10s} -> final model uses the settings of {winner['run_name']}", flush=True)
    with open("logs/final_selection.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["algorithm", "candidate_run", "sweep_reward_30k", "validation_reward", "chosen"])
        writer.writeheader()
        writer.writerows(selection)
    return final_rewards


if __name__ == "__main__":
    select_and_train_finals()
