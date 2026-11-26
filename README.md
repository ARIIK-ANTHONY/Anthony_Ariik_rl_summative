# ClassroomTutorEnv — Mission Based Reinforcement Learning

This is my RL summative, built around the mission from my own capstone
proposal: an AI tutor for underserved learners in Juba, South Sudan. In
February 2025, Eye Radio reported that Juba Girls Primary had registered 35
pupils, compared with more than 500 at the same time the previous year; the
headmistress linked the drop to economic hardship. I use that report as context
for the learner-retention goal. Power cuts and classroom logistics in this
project are simulation assumptions, not claims made by that report
([Africa-Press / Eye Radio, 2025](https://www.africa-press.net/south-sudan/all-news/juba-schools-see-low-enrollment-rate-on-reopening-weeks)).

`ClassroomTutorEnv` (in `environment/custom_env.py`) is a custom Gymnasium
environment. The agent is a battery-powered **tutor cart that walks around a
classroom**. Six learners sit at their desks. Over time they start to struggle,
and a learner who is left struggling loses patience and eventually leaves
school for good. The tutor earns **learning points** by walking to a learner and
helping them — the more they were struggling, the more points.

Four algorithms are trained on this same environment so they can be fairly
compared: **DQN** (value-based) and **REINFORCE / A2C / PPO**
(policy-gradient), all using [TorchRL](https://pytorch.org/rl/).

## How it works, in plain language

**The room.** A 10×7 classroom. Six desks (learners 1–6), a charging mat in the
bottom-left corner, and the tutor, who starts at the bottom middle. A term is
150 ticks of school time; walking one cell takes one tick.

**What the agent decides** (8 choices, each one is "where do I go next?"):

| Action | What happens |
|---|---|
| HELP learner 1–6 (6 choices) | The cart walks to that desk (shortest route around the desks), then helps. Points = how much struggle was removed. Walking costs time and battery. |
| CHARGE | Walk to the mat and plug in for 3 ticks. Only charges while the power is on. |
| WAIT | Stay put for one tick. |

While the cart walks, the school day keeps going: **every learner you are not
helping keeps struggling.**

**What the agent sees** (30 numbers, all between 0 and 1):

| What | How many | Where it comes from |
|---|---|---|
| Tutor position (x, y) | 2 | Where the cart is on the grid. |
| Battery | 1 | Falls with every cell walked and every help. |
| Power on | 1 | 1 if the power is on right now. Cuts start and end at random. |
| Term progress | 1 | Ticks used out of 150. |
| Per learner: struggle, patience, still in class, walking distance | 4 × 6 | Struggle rises over time and falls when helped. Patience drains while a learner struggles badly; at zero they leave. |
| Walking distance to the charger | 1 | Route length from the cart to the mat. |

**What it is rewarded for.**
- **Points** for each help: 4 × the struggle removed (a well-timed help is worth up to 2 points).
- A small cost for every tick that passes, and for wasted actions (helping someone who is fine, charging while the power is out).
- A big penalty (−4) every time a learner leaves school, and (−5) if the tablet dies away from the charger.
- A bonus (+2) at the end of the term for every learner still in class.
- A small *battery guidance* term: it uses the standard potential-based formula, with battery charge capped at half full. I use the same discount as the training run, and set the potential to zero when the term ends. That way the guidance helps the agent notice charging without changing the best policy for that discount.

**Start and end.** Each term starts with the tutor at the bottom middle, a full
battery, the power on, and every learner mildly struggling. It ends after 150
ticks, or early if the tablet dies in the aisle or every learner has left.

**Why this needs RL.** The nearest learner is not always the one who needs you
most; a long walk is time other learners spend struggling; the battery will not
last the term and the only charger is in a corner; the power cuts out at random
so a trip to charge can be wasted; and a learner who leaves is gone for good, so
neglect now has a lasting cost. There is no single best action, so the agent has
to learn a plan for the whole term.

**What a good agent looks like.** It visits the learners who are struggling most
without wasting long walks, keeps everyone in class, and charges at a moment
when the power is on and the battery is getting low. A hand-written scripted
tutor (best need-per-walking-distance, charge when battery is low) averages
+57.5 task return and keeps 5.9 learners out of 6 in 100 test episodes. Random
play averages +15.3 and the tablet dies in 35% of those episodes; always
helping the nearest learner averages −23.0 and keeps 1 learner. Evaluation
return does not include the battery-shaping bonus.

**Reading the demo output.** Each line of `play.py` is one decision:
`step  12  HELP learner 3  reward= +1.65  points= 18.2  battery=0.71  power=on  learners=6/6`
means: the tutor walked to learner 3 and helped, earned +1.65 reward, has
collected 18.2 points so far, has 71% battery left, the power is on, and all 6
learners are still in class.

## Layout

```
project_root/
├── pyproject.toml          # dependencies (managed with uv)
├── uv.lock
├── README.md
├── main.py                 # quick random-action demo of the environment
├── play.py                 # watch a trained checkpoint (pygame window)
├── train_models.ipynb      # optional: interactive sweeps for all 4 algorithms
│
├── environment/
│   ├── custom_env.py       # ClassroomTutorEnv (the Gymnasium environment)
│   ├── rendering.py        # pixel-art pygame view of the classroom
│   └── assets/             # CC0 pixel art by Kenney (see CREDITS.txt)
│
├── training/
│   ├── common.py           # shared setup code (env wrapper, network builders)
│   ├── dqn_training.py     # DQN
│   └── pg_training.py      # REINFORCE / A2C / PPO (change ALGO at the top)
│
├── models/dqn/, models/pg/ # saved checkpoints
├── logs/                   # run summaries + per-episode / per-update CSVs
├── assets/                 # plots per run: assets/<algo>/<run_name>/
└── tests/                  # sanity checks on the environment
```

## Setup

### Prerequisites

- **Python 3.11**. The project pins this version in `.python-version`.
- **uv**, which creates the project environment and installs the dependencies.
  Install it using the instructions for your operating system at
  [docs.astral.sh/uv](https://docs.astral.sh/uv/getting-started/installation/).
- **Git**, to clone the repository.

### First-time setup

Clone the repository and enter its folder:

```bash
git clone https://github.com/ARIIK-ANTHONY/Anthony_Ariik_rl_summative.git
cd Anthony_Ariik_rl_summative
```

Then create the environment and install the project dependencies:

```bash
uv sync
```

`uv sync` uses the project's Python 3.11 requirement and lockfile. If Python
3.11 is not installed and uv cannot find or install it automatically, install
Python 3.11 and run `uv sync` again.

### Run the demo

The trained model checkpoints are included in the repository, so you do not
need to train a model first. To watch the DQN tutor in the animated classroom,
run:

```bash
uv run play.py --algo dqn --checkpoint models/dqn/dqn_model.pt --episodes 1
```

This opens a pygame window and plays one episode using the saved DQN model.
Keep the window visible while it runs. To watch a policy-gradient model
instead, for example PPO, use:

```bash
uv run play.py --algo pg --checkpoint models/pg/ppo_model.pt --episodes 1
```

The following quick check runs random actions and prints the environment
progress in the terminal; it does not open the animated demo:

```bash
uv run main.py
```

To run the environment tests:

```bash
uv run pytest
```

To open the training notebook with the project environment:

```bash
uv run jupyter notebook train_models.ipynb
```

(If you open the notebook in VS Code, pick the project's `.venv` kernel.)

## Training

```bash
uv run python -m training.dqn_training
uv run python -m training.pg_training
```

There's no CLI for hyperparameters — open the file and edit the constants near
the top (learning rate, gamma, epsilon schedule, etc.), then run it again.
For `pg_training.py`, the main thing to change is `ALGO` at the top
(`"reinforce"`, `"a2c"`, or `"ppo"`) since all three share the same file.

Every run writes:

- a checkpoint to `models/dqn/` or `models/pg/`,
- reward (and DQN loss / policy entropy) plots to `assets/<algo>/<run_name>/`,
- `logs/<algo>/<run_name>_episodes.csv` (one row per episode) and
  `_updates.csv` (loss or entropy per update),
- a summary row to `logs/<algo>_runs.csv` (re-running a run replaces its row).

The easiest way to run the whole hyperparameter study (10+ runs per
algorithm, then the final models at the budgets noted above) is `train_models.ipynb`.
Sections 2–3 run the sweeps, section 4 picks the best config per algorithm
from the CSVs and trains the final `*_model.pt` checkpoints, section 5
compares all four, and section 6 replays any checkpoint inside the notebook.

## Watching a trained agent

```bash
uv run play.py --algo dqn --checkpoint models/dqn/dqn_model.pt --episodes 3
```

Opens a pixel-art classroom. The tutor cart walks its real route around the
desks to the learner it chose; when it arrives and helps, the points pop up
over the learner and fly to the **learning points** counter. A "?" bubble marks
a struggling learner, a red "!" one who is about to give up, and a learner who
has left shows an empty desk. The side panel shows points, battery, whether the
power is on (the charger mat goes dead during a power cut), the term clock,
and each learner's struggle and patience. The bottom bar shows the last
decision and a breakdown of its reward. DQN runs greedily off its Q-network;
REINFORCE/A2C/PPO sample actions from their policy, as they were trained (pass
`--greedy` to always take the most likely action instead). It also prints each
decision to the terminal, plus how the term ended.

For the assignment video, show the full screen with the camera on, explain the
mission, objective and reward structure, then run the DQN checkpoint above.
Keep the classroom and terminal output visible while the episode plays, and
finish by discussing the evaluation results and the battery failures of the
policy-gradient agents. The report and plots are evidence, but do not replace
the video recording.

## The mission behind it

This models the mission from my own capstone proposal: closing the resource
gap for underserved learners in South Sudan with an AI tutor that keeps
working through unreliable power. `ClassroomTutorEnv` is a simplified,
simulate-able slice of that: the allocation decision the tutoring system
actually faces — who to help next given walking time, a limited battery,
random power cuts and learners who give up if they are neglected.

The final DQN checkpoint uses 30,000 training frames; REINFORCE, A2C and PPO
use 150,000. This difference is a limitation of the final-model comparison;
the hyperparameter sweep itself uses the same 30,000-frame budget for every
configuration. The sweep results, final checkpoints and figures in this folder
were regenerated with the terminal battery-shaping correction. To reproduce
them:

```bash
# Run the sweep cells in train_models.ipynb, then:
uv run python -m training.final_models
uv run python -m training.seed_study
uv run evaluate.py
uv run python assets/report/build_report.py
```

The last command regenerates the DOCX and PDF assignment report from the saved
results and figures in `logs/` and `assets/report/`.

Training plots and the sweep-table "last 20" column show shaped training
returns. Policy comparison and model selection use task returns with the
shaping term removed, so the different discount settings are compared on the
same reward.
