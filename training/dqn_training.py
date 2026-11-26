"""
DQN (value-based) training for ClassroomTutorEnv.

Just run:
    uv run python -m training.dqn_training

If you want to try different hyperparameters, just change the constants
right below and run it again - that's literally how I did the tuning
for the report, editing these numbers and comparing the reward plots
that get saved to assets/<algo>/<run_name>/.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from tensordict.nn import TensorDictSequential
from torchrl.collectors import Collector
from torchrl.data import LazyTensorStorage, TensorDictReplayBuffer
from torchrl.modules import EGreedyModule, QValueActor
from torchrl.objectives import DQNLoss, SoftUpdate

from training.common import build_q_network, make_env, set_seed, episode_rewards_from_batch, log_run, log_series

# ---------------------------------------------------------------------
# hyperparameters - this is the stuff I changed between sweep runs
# ---------------------------------------------------------------------
SEED = 0
RUN_NAME = "dqn_model"

TOTAL_FRAMES = 150_000     # how many env steps to train for overall
FRAMES_PER_BATCH = 200     # how many steps to collect before each update round
BUFFER_SIZE = 20_000       # replay buffer capacity
BATCH_SIZE = 128           # minibatch size sampled from the buffer
UPDATES_PER_BATCH = 8      # gradient steps per collected batch
INIT_RANDOM_FRAMES = 2_000  # act randomly at the very start to fill the buffer a bit

LR = 1e-3
GAMMA = 0.98
HIDDEN_SIZE = 128

EPS_START = 1.0            # starts fully random (exploration)
EPS_END = 0.05             # ends mostly greedy
EPS_DECAY_FRAMES = 60_000  # how many frames it takes to anneal eps_start -> eps_end

TARGET_UPDATE_TAU = 0.01   # how fast the target network tracks the main one


def main(verbose: bool = True):
    """verbose=False is what the notebook's sweep cells use - it skips the
    per-batch progress prints and per-file save prints, so running 10 of
    these back to back doesn't flood the notebook with console spam. The
    model/plots/log row are still saved exactly the same either way."""
    set_seed(SEED)
    env = make_env(seed=SEED, shaping_gamma=GAMMA)

    q_net = build_q_network(env, HIDDEN_SIZE)
    actor = QValueActor(q_net, in_keys=["observation"], action_space="categorical", spec=env.action_spec)

    # epsilon-greedy exploration wrapped around the greedy Q-actor
    explorer = EGreedyModule(
        spec=env.action_spec,
        annealing_num_steps=EPS_DECAY_FRAMES,
        eps_init=EPS_START,
        eps_end=EPS_END,
    )
    exploring_policy = TensorDictSequential(actor, explorer)

    collector = Collector(
        create_env_fn=lambda: make_env(seed=SEED, shaping_gamma=GAMMA),
        policy=exploring_policy,
        frames_per_batch=FRAMES_PER_BATCH,
        total_frames=TOTAL_FRAMES,
        init_random_frames=INIT_RANDOM_FRAMES,
    )

    replay_buffer = TensorDictReplayBuffer(
        storage=LazyTensorStorage(BUFFER_SIZE),
        batch_size=BATCH_SIZE,
    )

    loss_fn = DQNLoss(actor, action_space="categorical", delay_value=True)
    loss_fn.make_value_estimator(gamma=GAMMA)
    target_updater = SoftUpdate(loss_fn, tau=TARGET_UPDATE_TAU)
    optimizer = torch.optim.Adam(loss_fn.parameters(), lr=LR)

    episode_rewards = []
    loss_history = []  # one value per gradient step - this is what the
                        # report's "DQN training stability" plot needs
    frames_seen = 0

    for batch in collector:
        frames_seen += batch.numel()
        replay_buffer.extend(batch.reshape(-1))
        episode_rewards += episode_rewards_from_batch(batch)

        # only start training once the buffer has a bit of real data in it
        if frames_seen >= INIT_RANDOM_FRAMES:
            for _ in range(UPDATES_PER_BATCH):
                sample = replay_buffer.sample()
                loss_td = loss_fn(sample)
                loss = loss_td["loss"]

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(loss_fn.parameters(), 10.0)
                optimizer.step()
                target_updater.step()

                loss_history.append(loss.item())

        explorer.step(batch.numel())

        if verbose and episode_rewards and len(episode_rewards) % 20 == 0:
            recent = episode_rewards[-20:]
            print(f"frames {frames_seen}/{TOTAL_FRAMES}  "
                  f"episodes {len(episode_rewards)}  "
                  f"avg reward (last 20 eps) {sum(recent) / len(recent):.2f}  "
                  f"eps {explorer.eps.item():.2f}")

    if verbose:
        print(f"\nfinished: {len(episode_rewards)} episodes, {frames_seen} frames")

    torch.save(actor.state_dict(), f"models/dqn/{RUN_NAME}.pt")
    if verbose:
        print(f"saved model -> models/dqn/{RUN_NAME}.pt")

    plot_dir = Path(f"assets/dqn/{RUN_NAME}")
    plot_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(7, 4))
    plt.plot(episode_rewards)
    plt.xlabel("episode")
    plt.ylabel("total reward")
    plt.title(f"DQN on ClassroomTutorEnv ({RUN_NAME})")
    plt.tight_layout()
    plt.savefig(str(plot_dir / "reward.png"), dpi=140)
    plt.close()
    if verbose:
        print(f"saved reward plot -> {plot_dir / 'reward.png'}")

    plt.figure(figsize=(7, 4))
    plt.plot(loss_history)
    plt.xlabel("gradient update")
    plt.ylabel("DQN loss")
    plt.title(f"DQN loss on ClassroomTutorEnv ({RUN_NAME})")
    plt.tight_layout()
    plt.savefig(str(plot_dir / "loss.png"), dpi=140)
    plt.close()
    if verbose:
        print(f"saved loss plot -> {plot_dir / 'loss.png'}")

    # one row per run, for the hyperparameter-comparison tables in the report
    log_series(f"logs/dqn/{RUN_NAME}_episodes.csv", "reward", episode_rewards)
    log_series(f"logs/dqn/{RUN_NAME}_updates.csv", "loss", loss_history)

    mean_reward = sum(episode_rewards[-20:]) / len(episode_rewards[-20:]) if episode_rewards else 0.0
    log_run("logs/dqn_runs.csv", {
        "run_name": RUN_NAME,
        "learning_rate": LR,
        "gamma": GAMMA,
        "replay_buffer_size": BUFFER_SIZE,
        "batch_size": BATCH_SIZE,
        "eps_start": EPS_START,
        "eps_end": EPS_END,
        "eps_decay_frames": EPS_DECAY_FRAMES,
        "target_update_tau": TARGET_UPDATE_TAU,
        "episodes": len(episode_rewards),
        "mean_reward_last20": round(mean_reward, 3),
    })
    if verbose:
        print("logged this run -> logs/dqn_runs.csv")

    return episode_rewards  # handy when calling main() from a notebook


if __name__ == "__main__":
    main()
