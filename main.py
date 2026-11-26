"""
Entry point for the project. This is what `uv run main.py` runs.

It doesn't train anything - it's just a quick way to check the environment
actually works, by running a few random steps and printing what happens.
To actually train an agent, run one of the training scripts directly:

    uv run python -m training.dqn_training
    uv run python -m training.pg_training

(for pg_training.py, open the file and change ALGO at the top to switch
between reinforce / a2c / ppo)
"""
from environment.custom_env import ClassroomTutorEnv


def main():
    env = ClassroomTutorEnv(seed=0)
    obs, info = env.reset()
    total_reward = 0.0

    print("ClassroomTutorEnv quick demo - random actions, no trained agent yet")
    print(f"observation space: {env.observation_space}")
    print(f"action space: {env.action_space}\n")

    for _ in range(25):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        print(f"  step {env.step_count:>3}  {env.last_action_desc:<30}  reward={reward:+6.2f}  "
              f"points={info['points']:5.1f}  battery={info['battery']:.2f}  "
              f"power={'on ' if info['power_ok'] else 'CUT'}  learners={info['n_present']}/{env.N_LEARNERS}")
        if terminated or truncated:
            print(f"\n  term ended -> learners kept={info['n_present']}/{env.N_LEARNERS}  stranded={info['stranded']}")
            break

    print(f"\ntotal reward this rollout: {total_reward:.2f}")
    print("(just 25 random decisions to show the dynamics - a full term is 150 steps, and")
    print(" learners you ignore lose patience and eventually leave school for good)")
    print("\nTo train: uv run python -m training.dqn_training")
    print("          uv run python -m training.pg_training")
    print("To watch a trained agent: uv run play.py --algo pg --checkpoint models/pg/ppo_model.pt")


if __name__ == "__main__":
    main()
