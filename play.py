"""
Loads a trained checkpoint and runs it in the environment with the
pygame window open, so you can actually watch what the agent learned to
do. This is what I run for the demo video.

Usage:
    uv run play.py --algo dqn --checkpoint models/dqn/dqn_model.pt
    uv run play.py --algo pg  --checkpoint models/pg/ppo_model.pt --episodes 3

--algo dqn picks greedily off the Q-network (that is how a Q-network is meant
to be used).
--algo pg works for a REINFORCE/A2C/PPO checkpoint (they all share the
same actor network shape). These policies are trained by SAMPLING actions
from a probability distribution, so by default play.py samples too - that
is the behaviour that was actually trained and evaluated. Always taking the
single most likely action instead (--greedy) can behave very differently,
e.g. a policy that mixes walking, helping and charging when sampled can get stuck
repeating one action when forced to be greedy.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type

from environment.custom_env import ClassroomTutorEnv
from training.common import build_actor_critic


def load_policy(algo: str, checkpoint: str, hidden_size: int):
    from environment.custom_env import ClassroomTutorEnv as _T
    from torchrl.envs.libs.gym import GymWrapper

    dummy_env = GymWrapper(_T(), categorical_action_encoding=True)

    if algo == "dqn":
        import torch.nn as nn
        from tensordict.nn import TensorDictModule
        from torchrl.modules import MLP, QValueActor

        n_obs = dummy_env.observation_spec["observation"].shape[-1]
        n_actions = dummy_env.action_spec.space.n
        net = MLP(in_features=n_obs, out_features=n_actions,
                  num_cells=[hidden_size, hidden_size], activation_class=nn.ReLU)
        module = TensorDictModule(net, in_keys=["observation"], out_keys=["action_value"])
        actor = QValueActor(module, in_keys=["observation"], action_space="categorical",
                            spec=dummy_env.action_spec)
    else:
        actor, _critic = build_actor_critic(dummy_env, hidden_size)

    state_dict = torch.load(checkpoint, map_location="cpu")
    actor.load_state_dict(state_dict)
    actor.eval()
    return actor


def main():
    parser = argparse.ArgumentParser(description="Run a trained ClassroomTutorEnv agent")
    parser.add_argument("--algo", choices=["dqn", "pg"], required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--greedy", action="store_true",
                         help="For --algo pg: always take the most likely action instead of "
                              "sampling (default is to sample, as the policy was trained).")
    parser.add_argument("--render", choices=["human", "rgb_array", "none"], default="human")
    parser.add_argument("--save-gif", type=str, default=None,
                         help="If set (with --render rgb_array), save frames as a GIF here.")
    parser.add_argument("--step-delay", type=float, default=0.5,
                         help="Seconds to hold each decision on screen after the tutor has arrived.")
    args = parser.parse_args()

    actor = load_policy(args.algo, args.checkpoint, args.hidden_size)

    render_mode = None if args.render == "none" else args.render
    env = ClassroomTutorEnv(render_mode=render_mode, seed=123)
    env.model_name = args.algo.upper()  # shown in the HUD, purely cosmetic

    frames = []
    sample = args.algo == "pg" and not args.greedy
    exploration_ctx = set_exploration_type(ExplorationType.RANDOM if sample else ExplorationType.MODE)
    exploration_ctx.__enter__()
    for ep in range(args.episodes):
        obs, info = env.reset()
        total_reward = 0.0
        print(f"\n=== Episode {ep + 1}/{args.episodes} ===")
        print(f"Objective: collect learning points by walking to the {ClassroomTutorEnv.N_LEARNERS} learners and helping the ones who")
        print(f"are struggling, keep them all in class for the {ClassroomTutorEnv.MAX_STEPS}-step term, and keep the battery charged through power cuts.")
        for _ in range(env.MAX_STEPS):
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                in_td = TensorDict({"observation": obs_t}, batch_size=[1])
                action = int(actor(in_td)["action"].item())

            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

            if render_mode == "human":
                # draw the tutor walking its route, then hold the frame so the points are visible
                env.render()
                while env._renderer is not None and env._renderer.busy():
                    env.render()
                for _ in range(max(1, int(args.step_delay * 30))):
                    env.render()
            elif render_mode == "rgb_array":
                frames.append(env.render())

            print(f"  step {env.step_count:>3}  {env.last_action_desc:<30} "
                  f"reward={reward:+6.2f}  points={info['points']:5.1f}  battery={info['battery']:.2f}  "
                  f"power={'on ' if info['power_ok'] else 'CUT'}  learners={info['n_present']}/{ClassroomTutorEnv.N_LEARNERS}")

            if terminated or truncated:
                outcome = ("THE TABLET DIED IN THE AISLE" if info["stranded"] else
                           "ALL LEARNERS LEFT" if info["n_present"] == 0 else "TERM COMPLETED")
                print(f"  --> episode ended: {outcome}  (points={info['points']:.1f}, "
                      f"learners kept={info['n_present']}/{ClassroomTutorEnv.N_LEARNERS})  total_reward={total_reward:.2f}")
                break

    exploration_ctx.__exit__(None, None, None)
    env.close()

    if args.save_gif and frames:
        try:
            import imageio
        except ImportError:
            print("Install imageio to save GIFs: uv add imageio")
        else:
            Path(args.save_gif).parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(args.save_gif, frames, fps=env.metadata.get("render_fps", 4))
            print(f"Saved {len(frames)} frames to {args.save_gif}")


if __name__ == "__main__":
    main()
