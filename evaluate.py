"""
Builds everything the report needs from the training results, in one command:

    uv run evaluate.py

  logs/final_evaluation.csv     the four final models + reference policies, scored on 100 unseen
                                classroom starts, in the normal and the harder "stress" classroom
  logs/convergence.csv          episodes each method needed to reach stable performance
  assets/report/*.png           the report figures (rewards, loss/entropy, convergence, generalization,
                                and screenshots of the classroom)
  assets/report/tables.md       the report tables (observations, actions, the four hyperparameter
                                tables, evaluation, convergence, seed study) as markdown
  assets/report/*.csv           the same hyperparameter tables as CSV

Takes a few minutes (it plays a few thousand episodes).
"""
from __future__ import annotations

import csv
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")      # rendering screenshots needs no real window

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from environment.custom_env import ClassroomTutorEnv as Env
from training.evaluation import (EVAL_SEED0, SCENARIOS, actor_policy, evaluate, final_gamma, load_actor,
                                 nearest_first, random_policy, scripted_tutor)

OUT = Path("assets/report")
OUT.mkdir(parents=True, exist_ok=True)

FINALS = {
    "DQN": ("dqn", "models/dqn/dqn_model.pt"),
    "PPO": ("ppo", "models/pg/ppo_model.pt"),
    "A2C": ("a2c", "models/pg/a2c_model.pt"),
    "REINFORCE": ("reinforce", "models/pg/reinforce_model.pt"),
}
# fixed colour per algorithm (the entity), never reassigned by rank. Reference palette slots 1-4.
COLOR = {"DQN": "#2a78d6", "PPO": "#eb6834", "A2C": "#1baf7a", "REINFORCE": "#eda100"}
GRAY = "#8a8984"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e7e6e2"
SMOOTH = 50


def style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK2)
    ax.yaxis.label.set_color(INK2)


def new_fig(*args, **kwargs):
    fig, axes = plt.subplots(*args, **kwargs)
    fig.patch.set_facecolor(SURFACE)
    for ax in np.atleast_1d(axes).ravel():
        style(ax)
    return fig, axes


def series(path: str) -> np.ndarray:
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    return np.array([float(r[1]) for r in rows])


def moving_average(x: np.ndarray, window: int = SMOOTH) -> np.ndarray:
    if len(x) < window:
        return x.copy()
    return np.convolve(x, np.ones(window) / window, mode="valid")


# ------------------------------------------------------------------ 1. evaluation
def run_evaluation() -> list[dict]:
    rows = []
    best_name, best_score = None, -1e9
    for scenario in SCENARIOS:
        policies = []
        for name, (algo, path) in FINALS.items():
            actor, kind = load_actor(algo, path)
            gamma = final_gamma(algo)
            policies.append((name, "greedy" if kind == "dqn" else "sampled", actor_policy(actor, kind), gamma))
            if kind == "pg":
                policies.append((name, "greedy", actor_policy(actor, kind, greedy=True), gamma))
        policies += [
            ("Scripted tutor", "reference", scripted_tutor, Env.SHAPING_GAMMA),
            ("Nearest first", "reference", nearest_first, Env.SHAPING_GAMMA),
            ("Random", "reference", random_policy, Env.SHAPING_GAMMA),
        ]
        for name, mode, policy, gamma in policies:
            stats = evaluate(
                policy,
                scenario,
                n=100,
                shaping_gamma=gamma,
            )
            rows.append({"scenario": scenario, "policy": name, "mode": mode,
                         **{k: round(v, 3) for k, v in stats.items()}})
            print(f"{scenario:13s} {name:15s} {mode:9s} reward {stats['mean_reward']:6.1f} "
                  f"+/- {stats['ci95']:.1f}  dead tablets {stats['dead_tablet_rate']:.2f}", flush=True)
            if scenario == "unseen_start" and name in FINALS and mode in ("greedy", "sampled") \
                    and (name == "DQN" or mode == "sampled") and stats["mean_reward"] > best_score:
                best_name, best_score = name, stats["mean_reward"]
    with open("logs/final_evaluation.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows, best_name


# ------------------------------------------------------------------ 2. convergence
def convergence(rewards: np.ndarray) -> dict:
    n = len(rewards)
    start = float(rewards[:SMOOTH].mean())
    final = float(rewards[-max(SMOOTH, n // 5):].mean())
    gain = final - start
    ma = moving_average(rewards)
    out = {
        "episodes": n,
        "start_shaped_return": round(start, 2),
        "final_shaped_return": round(final, 2),
        "shaped_return_gain": round(gain, 2),
    }
    if gain < 3.0:
        return {**out, "learned": False, "episodes_to_converge": ""}
    target = start + 0.9 * gain
    reached = int(np.argmax(ma >= target)) + SMOOTH
    return {**out, "learned": True, "episodes_to_converge": reached}


def run_convergence() -> dict:
    result = {}
    for name, (algo, _) in FINALS.items():
        result[name] = convergence(series(f"logs/{algo}/{algo}_model_episodes.csv"))
    with open("logs/convergence.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["algorithm", "training_episodes", "start_shaped_return", "final_shaped_return",
                         "shaped_return_gain", "learned", "episodes_to_converge"])
        for name, r in result.items():
            writer.writerow([name, r["episodes"], r["start_shaped_return"], r["final_shaped_return"],
                             r["shaped_return_gain"], r["learned"], r["episodes_to_converge"]])
    return result


# ------------------------------------------------------------------ 3. figures
def fig_rewards():
    fig, axes = new_fig(2, 4, figsize=(15, 6.2), sharex=False)
    for col, (name, (algo, _)) in enumerate(FINALS.items()):
        r = series(f"logs/{algo}/{algo}_model_episodes.csv")
        ma = moving_average(r)
        x = np.arange(len(r)) + 1
        top, bottom = axes[0, col], axes[1, col]
        top.plot(x, r, color=COLOR[name], alpha=0.18, linewidth=1)
        top.plot(np.arange(len(ma)) + SMOOTH, ma, color=COLOR[name], linewidth=2)
        top.set_title(name, color=INK, fontsize=11, loc="left")
        top.set_xlabel("training episode", fontsize=8)
        if col == 0:
            top.set_ylabel("shaped return (50-episode average)", fontsize=8)
        bottom.plot(x, np.cumsum(r), color=COLOR[name], linewidth=2)
        bottom.set_xlabel("training episode", fontsize=8)
        if col == 0:
            bottom.set_ylabel("cumulative shaped return", fontsize=8)
    fig.suptitle("Shaped training return for each final model", color=INK, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "fig_cumulative_rewards.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_stability():
    fig, axes = new_fig(1, 4, figsize=(15, 3.6))
    panels = [("DQN", "dqn", "loss", "DQN loss (per gradient update)"),
              ("PPO", "ppo", "entropy", "PPO policy entropy"),
              ("A2C", "a2c", "entropy", "A2C policy entropy"),
              ("REINFORCE", "reinforce", "entropy", "REINFORCE policy entropy")]
    for ax, (name, algo, col, title) in zip(axes, panels):
        y = series(f"logs/{algo}/{algo}_model_updates.csv")
        ma = moving_average(y, 20 if len(y) > 100 else max(1, len(y) // 10))
        ax.plot(np.arange(len(y)) + 1, y, color=COLOR[name], alpha=0.2, linewidth=1)
        ax.plot(np.arange(len(ma)) + (len(y) - len(ma)) + 1, ma, color=COLOR[name], linewidth=2)
        ax.set_title(title, color=INK, fontsize=10, loc="left")
        ax.set_xlabel("update", fontsize=8)
        if col == "entropy":
            ax.axhline(np.log(Env.N_ACTIONS), color=GRAY, linewidth=1)
            ax.text(len(y), np.log(Env.N_ACTIONS), " uniform random policy", color=INK2, fontsize=7, va="bottom", ha="right")
            ax.set_ylim(0, np.log(Env.N_ACTIONS) * 1.15)
    fig.tight_layout()
    fig.savefig(OUT / "fig_training_stability.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_convergence(conv):
    fig, ax = new_fig(figsize=(7.5, 3.4))
    names = list(conv.keys())
    ypos = np.arange(len(names))[::-1]
    for y, name in zip(ypos, names):
        c = conv[name]
        if c["learned"]:
            ax.barh(y, c["episodes_to_converge"], height=0.28, color=COLOR[name], edgecolor=SURFACE, linewidth=2)
            ax.text(c["episodes_to_converge"], y, f"  {c['episodes_to_converge']} of {c['episodes']} episodes", va="center", fontsize=8, color=INK2)
        else:
            ax.plot([0, 0], [y, y], marker="o", color=COLOR[name], markersize=8)
            ax.text(0, y, "  did not learn (reward moved by less than 3)", va="center", fontsize=8, color=INK2)
    ax.set_yticks(ypos)
    ax.set_yticklabels(names, fontsize=9, color=INK)
    ax.set_xlabel("episodes until smoothed shaped return reached 90% of its final improvement", fontsize=8)
    ax.set_xlim(0, max([c["episodes"] for c in conv.values()]) * 1.0)
    ax.grid(axis="y", visible=False)
    ax.set_title("Episodes to converge", color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_convergence.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_generalization(eval_rows):
    fig, axes = new_fig(1, 2, figsize=(12, 4.2), sharey=True)
    order = ["DQN", "PPO", "A2C", "REINFORCE", "Scripted tutor", "Nearest first", "Random"]
    titles = {"unseen_start": "Unseen starting classrooms (100 episodes)",
              "stress_test": "Harder classroom: 2.5x power cuts, learners struggle 1.5x faster"}
    for ax, scenario in zip(axes, SCENARIOS):
        ypos = np.arange(len(order))[::-1]
        for y, name in zip(ypos, order):
            row = next(r for r in eval_rows if r["scenario"] == scenario and r["policy"] == name
                       and (r["mode"] in ("reference",) or name == "DQN" and r["mode"] == "greedy" or r["mode"] == "sampled"))
            color = COLOR.get(name, GRAY)
            ax.barh(y, row["mean_reward"], height=0.3, color=color, edgecolor=SURFACE, linewidth=2)
            ax.errorbar(row["mean_reward"], y, xerr=row["ci95"], color=INK2, linewidth=1, capsize=3)
        ax.axvline(0, color=INK2, linewidth=1)
        ax.set_yticks(ypos)
        ax.set_yticklabels(order, fontsize=9, color=INK)
        ax.set_xlabel("mean task return, without shaping (95% confidence interval)", fontsize=8)
        ax.set_title(titles[scenario], color=INK, fontsize=10, loc="left")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_generalization.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def screenshots(best_name):
    algo, path = FINALS[best_name]
    actor, kind = load_actor(algo, path)
    policy = actor_policy(actor, kind)
    env = Env(render_mode="rgb_array", seed=EVAL_SEED0)
    obs, _ = env.reset(seed=EVAL_SEED0)
    env.model_name = best_name
    got = {}
    import torch
    torch.manual_seed(EVAL_SEED0)
    done = False
    while not done and len(got) < 2:
        obs, _, t, tr, _ = env.step(policy(env, obs))
        done = t or tr
        frame = env.render()
        spins = 0
        while env._renderer.busy() and spins < 600:
            frame = env.render()
            spins += 1
        for _ in range(5):
            frame = env.render()
        if "classroom" not in got and env.last_helped >= 0 and env.step_count >= 8 and env.present.all():
            got["classroom"] = frame
        if "powercut" not in got and not env.power_ok and env.step_count >= 5:
            got["powercut"] = frame
    plt.imsave(OUT / "fig_environment.png", got.get("classroom", frame))
    if "powercut" in got:
        plt.imsave(OUT / "fig_environment_powercut.png", got["powercut"])
    env.close()


# ------------------------------------------------------------------ 4. tables
def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def fmt(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return v
    if x == int(x) and abs(x) >= 10:
        return f"{int(x):,}"
    return f"{x:g}"


def sweep_table(algo: str, columns: list[tuple[str, str]], title: str):
    """columns: (csv column, heading). Bold = value changed from the baseline run0."""
    with open(f"logs/{algo}_runs.csv") as f:
        rows = [r for r in csv.DictReader(f) if "_run" in r["run_name"]]      # sweep runs only
    rows.sort(key=lambda r: int(r["run_name"].split("run")[-1]))
    base = rows[0]
    table, csv_rows = [], []
    for r in rows:
        cells = [r["run_name"].split("_")[-1].replace("run", "")]
        for col, _ in columns:
            v = fmt(r[col])
            cells.append(f"**{v}**" if r is not base and r[col] != base[col] else v)
        cells += [r["episodes"], f"{float(r['mean_reward_last20']):.1f}"]
        table.append(cells)
        csv_rows.append([r["run_name"]] + [r[c] for c, _ in columns] + [r["episodes"], r["mean_reward_last20"]])
    headers = ["Run"] + [h for _, h in columns] + ["Episodes", "Mean shaped reward (last 20)"]
    with open(OUT / f"table_{algo}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_name"] + [c for c, _ in columns] + ["episodes", "mean_reward_last20"])
        w.writerows(csv_rows)
    return f"### {title}\n\n(run 0 is the baseline; bold = the setting changed in that run)\n\n" + md_table(headers, table)


def write_tables(eval_rows, conv):
    parts = ["# Report tables (generated by evaluate.py)\n"]
    parts.append("## Observation space\n\n" + md_table(
        ["Observation", "Count", "Description", "Source (sensor / API / dataset)", "Encoding / data type", "Range", "Update cadence"],
        [[r["name"], r["count"], r["description"], r["source"], r["encoding"], r["range"], r["cadence"]]
         for r in Env.OBSERVATION_TABLE]))
    parts.append("## Action space (Discrete, 8 actions)\n\n" + md_table(
        ["Action", "Meaning"], [[k, v] for k, v in Env.ACTION_MEANINGS.items()]))
    parts.append("## Hyperparameter experiments\n")
    parts.append(sweep_table("dqn", [("learning_rate", "Learning rate"), ("gamma", "Gamma"),
                                     ("replay_buffer_size", "Replay buffer"), ("batch_size", "Batch size"),
                                     ("eps_end", "Epsilon end"), ("eps_decay_frames", "Epsilon decay (frames)"),
                                     ("target_update_tau", "Target update tau")], "DQN"))
    parts.append(sweep_table("reinforce", [("learning_rate", "Learning rate"), ("gamma", "Gamma"),
                                           ("hidden_size", "Hidden units"), ("frames_per_batch", "Frames per update"),
                                           ("max_grad_norm", "Grad clip")], "REINFORCE"))
    parts.append(sweep_table("a2c", [("learning_rate", "Learning rate"), ("gamma", "Gamma"), ("gae_lambda", "GAE lambda"),
                                     ("entropy_coef", "Entropy bonus"), ("critic_coef", "Critic weight")], "A2C"))
    parts.append(sweep_table("ppo", [("learning_rate", "Learning rate"), ("gamma", "Gamma"), ("gae_lambda", "GAE lambda"),
                                     ("clip_epsilon", "Clip epsilon"), ("ppo_epochs", "Epochs per batch")], "PPO"))

    def eval_table(scenario):
        rows = [r for r in eval_rows if r["scenario"] == scenario]
        return md_table(
            ["Policy", "How it acts", "Mean reward", "95% CI", "Points", "Learners kept (of 6)", "Dead tablets", "Help / charge / wait"],
            [[r["policy"], r["mode"], f"{r['mean_reward']:.1f}", f"+/-{r['ci95']:.1f}", f"{r['mean_points']:.1f}",
              f"{r['mean_learners_kept']:.1f}", f"{r['dead_tablet_rate'] * 100:.0f}%",
              f"{r['help_share'] * 100:.0f}% / {r['charge_share'] * 100:.0f}% / {r['wait_share'] * 100:.0f}%"] for r in rows])
    parts.append("## Final models on unseen starting classrooms (100 episodes)\n\n" + eval_table("unseen_start"))
    parts.append("## Final models in the harder stress-test classroom (100 episodes)\n\n" + eval_table("stress_test"))
    parts.append("## Episodes to converge\n\n" + md_table(
        ["Algorithm", "Training episodes", "Start shaped return", "Final shaped return",
         "Learned?", "Episodes to 90% of final gain"],
        [[n, c["episodes"], c["start_shaped_return"], c["final_shaped_return"],
          "yes" if c["learned"] else "no", c["episodes_to_converge"] or "-"]
         for n, c in conv.items()]))
    seed_path = Path("logs/seed_study.csv")
    if seed_path.exists():
        with open(seed_path) as f:
            seed_rows = list(csv.DictReader(f))
        table = []
        for algo in ("dqn", "ppo", "a2c", "reinforce"):
            r = [float(x["mean_reward"]) for x in seed_rows if x["algo"] == algo]
            d = [float(x["dead_tablet_rate"]) for x in seed_rows if x["algo"] == algo]
            table.append([algo.upper() if algo != "reinforce" else "REINFORCE", ", ".join(f"{v:.1f}" for v in r),
                          f"{np.mean(r):.1f} +/- {np.std(r, ddof=1):.1f}", f"{np.mean(d) * 100:.0f}%"])
        parts.append("## Three training seeds (final configuration, 100 unseen episodes each)\n\n" + md_table(
            ["Algorithm", "Reward for seeds 0, 1, 2", "Mean +/- std across seeds", "Dead tablets (mean)"], table))
    (OUT / "tables.md").write_text("\n\n".join(parts) + "\n")


def main():
    eval_rows, best = run_evaluation()
    conv = run_convergence()
    fig_rewards()
    fig_stability()
    fig_convergence(conv)
    fig_generalization(eval_rows)
    screenshots(best)
    write_tables(eval_rows, conv)
    print(f"\nbest final model: {best}\nwrote logs/final_evaluation.csv, logs/convergence.csv and assets/report/*")


if __name__ == "__main__":
    main()
