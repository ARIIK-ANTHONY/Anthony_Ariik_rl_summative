"""
Policy-gradient training for ClassroomTutorEnv: REINFORCE, A2C, or PPO.

I kept all three in one file because they share almost everything (same
network, same environment, same collector loop) - the only real
difference between them is which torchrl loss object gets built and how
the update step is written. Switch ALGO below and run again for each one.

    uv run python -m training.pg_training

All three use the same actor/critic network shapes (see training/common.py)
so the comparison between them is fair.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torchrl.collectors import Collector
from torchrl.objectives import A2CLoss, ClipPPOLoss, ReinforceLoss, ValueEstimators

from training.common import build_actor_critic, make_env, set_seed, episode_rewards_from_batch, log_run, log_series

# ---------------------------------------------------------------------
# pick which algorithm to train - this is the main thing I changed
# ---------------------------------------------------------------------
ALGO = "ppo"   # one of: "reinforce", "a2c", "ppo"

SEED = 0
RUN_NAME = f"{ALGO}_model"

TOTAL_FRAMES = 150_000
FRAMES_PER_BATCH = 600   # how many steps to collect before each policy update
LR = 3e-4
GAMMA = 0.98
HIDDEN_SIZE = 128
MAX_GRAD_NORM = 1.0

# only used by a2c / ppo (advantage estimation + entropy bonus)
GAE_LAMBDA = 0.95
ENTROPY_COEF = 0.01
CRITIC_COEF = 0.5

# only used by ppo
CLIP_EPSILON = 0.2
PPO_EPOCHS = 4
PPO_MINIBATCHES = 4


def build_loss(actor, critic):
    if ALGO == "reinforce":
        # plain REINFORCE: no clipping, no GAE, just full-return advantage
        loss_fn = ReinforceLoss(actor_network=actor, critic_network=critic)
        loss_fn.make_value_estimator(ValueEstimators.TD1, gamma=GAMMA)

    elif ALGO == "a2c":
        loss_fn = A2CLoss(
            actor_network=actor,
            critic_network=critic,
            entropy_coeff=ENTROPY_COEF,
            critic_coeff=CRITIC_COEF,
        )
        loss_fn.make_value_estimator(ValueEstimators.GAE, gamma=GAMMA, lmbda=GAE_LAMBDA)

    elif ALGO == "ppo":
        loss_fn = ClipPPOLoss(
            actor_network=actor,
            critic_network=critic,
            clip_epsilon=CLIP_EPSILON,
            entropy_coeff=ENTROPY_COEF,
            critic_coeff=CRITIC_COEF,
        )
        loss_fn.make_value_estimator(ValueEstimators.GAE, gamma=GAMMA, lmbda=GAE_LAMBDA)

    else:
        raise ValueError(f"unknown ALGO {ALGO!r}")

    return loss_fn


def update_step(loss_fn, optimizer, batch):
    """One policy update from a batch of collected steps.

    REINFORCE/A2C use the whole batch in a single gradient step. PPO instead
    reuses the batch for a few epochs over small minibatches, which is the
    thing that makes PPO "proximal" - it keeps the new policy close to the
    one that collected the data by clipping how far it's allowed to move.
    """
    flat_batch = batch.reshape(-1)

    # REINFORCE exposes "loss_actor"/"loss_value", A2C and PPO expose
    # "loss_objective"/"loss_critic" - just reading off whichever applies.
    actor_key = "loss_actor" if ALGO == "reinforce" else "loss_objective"
    value_key = "loss_value" if ALGO == "reinforce" else "loss_critic"

    epochs = PPO_EPOCHS if ALGO == "ppo" else 1
    minibatches = PPO_MINIBATCHES if ALGO == "ppo" else 1

    last_actor_loss, last_value_loss, last_entropy = None, None, None
    for _ in range(epochs):
        shuffled = torch.randperm(flat_batch.numel())
        for idx in shuffled.chunk(minibatches):
            minibatch = flat_batch[idx]
            loss_td = loss_fn(minibatch)

            loss = loss_td[actor_key] + loss_td[value_key]
            if "loss_entropy" in loss_td.keys():
                loss = loss + loss_td["loss_entropy"]

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(loss_fn.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            last_actor_loss = loss_td[actor_key].item()
            last_value_loss = loss_td[value_key].item()
            if "entropy" in loss_td.keys():
                last_entropy = loss_td["entropy"].mean().item()
            else:
                # REINFORCE has no entropy term in its loss, but the policy still has an
                # entropy - measure it (no gradient) so all three methods can be compared
                with torch.no_grad():
                    last_entropy = loss_fn.actor_network.get_dist(minibatch).entropy().mean().item()

    return last_actor_loss, last_value_loss, last_entropy


def main(verbose: bool = True):
    """verbose=False is what the notebook's sweep cells use - it skips the
    per-batch progress prints and per-file save prints, so running many of
    these back to back doesn't flood the notebook with console spam. The
    model/plots/log row are still saved exactly the same either way."""
    set_seed(SEED)
    env = make_env(seed=SEED, shaping_gamma=GAMMA)
    actor, critic = build_actor_critic(env, HIDDEN_SIZE)
    loss_fn = build_loss(actor, critic)
    optimizer = torch.optim.Adam(loss_fn.parameters(), lr=LR)

    collector = Collector(
        create_env_fn=lambda: make_env(seed=SEED, shaping_gamma=GAMMA),
        policy=actor,
        frames_per_batch=FRAMES_PER_BATCH,
        total_frames=TOTAL_FRAMES,
    )

    episode_rewards = []
    entropy_history = []  # policy entropy per update (measured for REINFORCE, which has no entropy term)
    frames_seen = 0

    for batch in collector:
        frames_seen += batch.numel()
        episode_rewards += episode_rewards_from_batch(batch)

        actor_loss, value_loss, entropy = update_step(loss_fn, optimizer, batch)
        if entropy is not None:
            entropy_history.append(entropy)

        if verbose:
            print(f"frames {frames_seen}/{TOTAL_FRAMES}  "
                  f"episodes {len(episode_rewards)}  "
                  f"actor_loss {actor_loss:.3f}  value_loss {value_loss:.3f}"
                  + (f"  entropy {entropy:.3f}" if entropy is not None else ""))

    if verbose:
        print(f"\nfinished: {len(episode_rewards)} episodes, {frames_seen} frames")

    torch.save(actor.state_dict(), f"models/pg/{RUN_NAME}.pt")
    if verbose:
        print(f"saved model -> models/pg/{RUN_NAME}.pt")

    plot_dir = Path(f"assets/{ALGO}/{RUN_NAME}")
    plot_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.plot(episode_rewards)
    plt.xlabel("episode")
    plt.ylabel("total reward")
    plt.title(f"{ALGO.upper()} on ClassroomTutorEnv ({RUN_NAME})")
    plt.tight_layout()
    plt.savefig(str(plot_dir / "reward.png"), dpi=140)
    plt.close()
    if verbose:
        print(f"saved reward plot -> {plot_dir / 'reward.png'}")

    if entropy_history:
        plt.figure(figsize=(7, 4))
        plt.plot(entropy_history)
        plt.xlabel("policy update")
        plt.ylabel("policy entropy")
        plt.title(f"{ALGO.upper()} policy entropy on ClassroomTutorEnv ({RUN_NAME})")
        plt.tight_layout()
        plt.savefig(str(plot_dir / "entropy.png"), dpi=140)
        plt.close()
        if verbose:
            print(f"saved entropy plot -> {plot_dir / 'entropy.png'}")

    # one row per run, for the hyperparameter-comparison tables in the report
    log_series(f"logs/{ALGO}/{RUN_NAME}_episodes.csv", "reward", episode_rewards)
    if entropy_history:
        log_series(f"logs/{ALGO}/{RUN_NAME}_updates.csv", "entropy", entropy_history)

    mean_reward = sum(episode_rewards[-20:]) / len(episode_rewards[-20:]) if episode_rewards else 0.0
    log_run(f"logs/{ALGO}_runs.csv", {
        "run_name": RUN_NAME,
        "algo": ALGO,
        "learning_rate": LR,
        "gamma": GAMMA,
        "hidden_size": HIDDEN_SIZE,
        "frames_per_batch": FRAMES_PER_BATCH,
        "gae_lambda": GAE_LAMBDA if ALGO != "reinforce" else "",
        "entropy_coef": ENTROPY_COEF if ALGO != "reinforce" else "",
        "critic_coef": CRITIC_COEF if ALGO != "reinforce" else "",
        "max_grad_norm": MAX_GRAD_NORM,
        "clip_epsilon": CLIP_EPSILON if ALGO == "ppo" else "",
        "ppo_epochs": PPO_EPOCHS if ALGO == "ppo" else "",
        "episodes": len(episode_rewards),
        "mean_reward_last20": round(mean_reward, 3),
    })
    if verbose:
        print(f"logged this run -> logs/{ALGO}_runs.csv")

    return episode_rewards  # handy when calling main() from a notebook


if __name__ == "__main__":
    main()
