"""
Does the ranking survive a different random seed?

Re-trains each algorithm's FINAL configuration (the sweep run chosen in
logs/final_selection.csv) with two more training seeds, then scores all three seeds
on the same 100 unseen classroom starts. Writes logs/seed_study.csv.

    uv run python -m training.seed_study

Takes about 10 minutes. Seed 0 is the existing final model; seeds 1 and 2 are
saved as <algo>_seed1 / <algo>_seed2 in models/.
"""
from __future__ import annotations

import csv
import logging

from training.evaluation import actor_policy, evaluate, load_actor
from training.final_models import train_from_row

SEEDS = (1, 2)
logging.getLogger("torchrl").setLevel(logging.WARNING)


def final_row(algo: str) -> dict:
    """The settings the final model was trained with: the sweep run named in logs/final_selection.csv."""
    with open("logs/final_selection.csv") as f:
        chosen = next(r["candidate_run"] for r in csv.DictReader(f) if r["algorithm"] == algo and r["chosen"] == "yes")
    with open(f"logs/{algo}_runs.csv") as f:
        return next(r for r in csv.DictReader(f) if r["run_name"] == chosen)


def train(algo: str, seed: int, run_name: str):
    train_from_row(algo, final_row(algo), run_name, seed=seed)


def main():
    out = []
    for algo in ("dqn", "reinforce", "a2c", "ppo"):
        folder = "dqn" if algo == "dqn" else "pg"
        for seed in (0,) + SEEDS:
            name = f"{algo}_model" if seed == 0 else f"{algo}_seed{seed}"
            if seed != 0:
                train(algo, seed, name)
            actor, kind = load_actor(algo, f"models/{folder}/{name}.pt")
            stats = evaluate(
                actor_policy(actor, kind),
                "unseen_start",
                n=100,
                shaping_gamma=float(final_row(algo)["gamma"]),
            )
            out.append({"algo": algo, "training_seed": seed, **{k: round(v, 3) for k, v in stats.items()}})
            print(f"{algo:10s} seed {seed}  reward {stats['mean_reward']:6.1f}  dead tablets {stats['dead_tablet_rate']:.2f}", flush=True)
    with open("logs/seed_study.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        writer.writeheader()
        writer.writerows(out)
    print("wrote logs/seed_study.csv")


if __name__ == "__main__":
    main()
