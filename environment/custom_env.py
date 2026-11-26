"""
ClassroomTutorEnv - my custom Gymnasium environment for this assignment.

The mission: this is based on my own capstone proposal - an AI tutor for
underserved learners in Juba, South Sudan. Classes are big, there are not
enough teachers, and power can be unreliable. A February 2025 Eye Radio report
said Juba Girls Primary had registered 35 pupils, compared with more than 500
at the same time the year before; its headmistress pointed to economic
hardship. This simulator uses learner retention as the goal, while its power
cuts and tutor-cart setup are my own simplified assumptions.

The agent is a battery-powered tutor cart that physically WALKS around a
classroom. Six learners sit at their desks. Over time each learner starts to
struggle (their "gap" grows) and, if nobody helps, they lose patience and
eventually drop out of school. The tutor collects LEARNING POINTS by walking
up to a learner and helping them; the more they were struggling, the more
points the help is worth.

Each decision the agent makes is "where do I go next?":
  HELP learner 1..6   walk to that learner's desk, then help them
  CHARGE              walk to the charging mat in the corner and plug in
  WAIT                stay where you are for one tick

Walking takes time (one tick per cell) and battery, and the school day keeps
moving while you walk - every learner you are NOT helping keeps struggling.

What makes it a real sequential decision problem:
  - the nearest learner is not always the one who needs you most, and a long
    walk to one desk is time other learners spend struggling, so the ORDER
    you visit them in matters;
  - the battery will not last the whole term and the only charger is in the
    corner of the room, so the tutor has to decide when to leave the learners
    and go and charge;
  - the power cuts out at random and the charger only works when the power is
    on, so a trip to the charger can be wasted - the tutor has to time it;
  - learners drop out for good, so neglecting one now has a lasting cost.

Observation (30 numbers, all in [0, 1]):
  agent x, agent y, battery, power_ok, term_frac
  for each of the 6 learners: gap, patience, present, walking distance to them
  walking distance to the charger

Reward = learning points from helping, minus a small cost for every tick that
passes and for wasted actions, a big penalty when a learner drops out or the
tablet dies in the aisle, and a bonus at the end of the term for every learner
who is still in class.

The benefit of charging only shows up much later (the tablet does not die),
which is hard for an agent to discover, so a small potential-based "battery
guidance" term is added (Ng, Harada & Russell, 1999): the potential is a little
credit for battery charge, up to half full. Rewarding the change in potential
gives immediate credit for charging when low and a small cost for burning
battery. The shaping discount matches the training run, and the final potential
is zero when an episode ends, so the shaping does not change the best policy.
"""
from __future__ import annotations

from collections import deque

import numpy as np
import gymnasium as gym
from gymnasium import spaces


class ClassroomTutorEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 8}

    # ---- the classroom grid (x to the right, y downwards)
    W, H = 10, 7
    LEARNER_CELLS = [(2, 1), (5, 1), (8, 1), (2, 4), (5, 4), (8, 4)]   # desks
    N_LEARNERS = 6
    CHARGER = (0, 6)
    START = (5, 6)

    # ---- actions: HELP learner i = i, then CHARGE and WAIT
    CHARGE_ACTION = N_LEARNERS            # 6
    WAIT_ACTION = N_LEARNERS + 1          # 7
    N_ACTIONS = N_LEARNERS + 2

    MAX_TICKS = 150           # length of the term, in ticks (one tick = one step of walking)
    MAX_STEPS = 150           # ceiling on decisions (every decision takes at least one tick)

    # ---- learners
    GAP_RATE = np.array([0.010, 0.016, 0.012, 0.020, 0.014, 0.018], dtype=np.float32)
    HELP_AMOUNT = 0.5         # how much one help reduces a learner's gap
    POINTS_PER_GAP = 4.0      # learning points for each unit of gap removed
    USEFUL_HELP = 0.05        # helping someone with less gap than this is wasted
    STRUGGLE_LEVEL = 0.5      # above this gap a learner starts losing patience
    PATIENCE_LOSS = 0.025
    PATIENCE_GAIN = 0.006

    # ---- battery and power
    MOVE_COST = 0.006         # per cell walked
    TUTOR_COST = 0.040        # per help
    CHARGE_TICKS = 3          # how long the tutor stays plugged in
    CHARGE_GAIN = 0.20        # battery gained per tick plugged in, while the power is on
    P_POWER_CUT = 0.04        # chance per tick the power goes off
    P_POWER_BACK = 0.08       # chance per tick it comes back

    # ---- reward terms
    TICK_COST = 0.01
    WASTED_COST = 0.15
    DROPOUT_PENALTY = 4.0
    STRANDED_PENALTY = 5.0
    RETENTION_BONUS = 2.0     # per learner still in class at the end of the term
    BATTERY_POTENTIAL = 3.0   # guidance reward per unit of battery gained (counted up to half full)
    SHAPING_GAMMA = 0.98

    # ---- what each observation is, where it would come from in a real classroom,
    # ---- and how it is encoded. Single source of truth for the README, the report
    # ---- and the policy API (environment/policy_api.py).
    ACTION_MEANINGS = {
        **{i: f"walk to learner {i + 1}'s desk and help them" for i in range(6)},
        6: "walk to the charging mat and plug in",
        7: "wait one tick",
    }
    OBSERVATION_TABLE = [
        dict(name="agent_x, agent_y", count=2,
             description="Where the tutor cart is on the classroom grid",
             source="Floor-marker camera (AprilTag/ArUco on the floor) + wheel odometry on the cart",
             encoding="float32, cell index / (grid size - 1)", range="[0, 1]", cadence="every tick (each cell walked)"),
        dict(name="battery", count=1,
             description="Charge left in the tutor tablet/cart",
             source="Battery fuel-gauge IC / battery management system (I2C state-of-charge reading)",
             encoding="float32, fraction of full charge", range="[0, 1]", cadence="every tick"),
        dict(name="power_ok", count=1,
             description="Is the charging mat live right now (mains or solar available)?",
             source="Voltage sensor on the charging mat / solar-inverter status API",
             encoding="float32 flag, 1 = power on, 0 = power cut", range="{0, 1}", cadence="every tick"),
        dict(name="term_progress", count=1,
             description="How far through the school term we are",
             source="Device real-time clock compared with the school timetable (dataset)",
             encoding="float32, ticks used / 150", range="[0, 1]", cadence="every tick"),
        dict(name="learner_i_struggle", count=6,
             description="How much learner i is currently struggling (their learning gap)",
             source="Tutor app learning log (API): recent quiz error rate and response time per learner",
             encoding="float32, 0 = fine, 1 = completely lost", range="[0, 1]", cadence="after every quiz or exercise"),
        dict(name="learner_i_patience", count=6,
             description="How much patience learner i has left before giving up",
             source="Engagement score from tablet interaction logs (hesitation, skipped tasks) plus teacher check-in",
             encoding="float32, 1 = fully engaged, 0 = about to leave", range="[0, 1]", cadence="every few minutes"),
        dict(name="learner_i_present", count=6,
             description="Is learner i still attending school?",
             source="Attendance register (teacher app) or RFID learner-card scan at the door",
             encoding="float32 flag, 1 = present", range="{0, 1}", cadence="daily, updated on each roll call"),
        dict(name="learner_i_walk_distance", count=6,
             description="Walking distance from the cart to the nearest free spot beside learner i's desk",
             source="Computed: breadth-first search over the classroom floor plan (dataset) from the cart position",
             encoding="float32, cells / (grid width + height)", range="[0, 1]", cadence="every decision"),
        dict(name="charger_walk_distance", count=1,
             description="Walking distance from the cart to the charging mat",
             source="Computed: breadth-first search over the classroom floor plan from the cart position",
             encoding="float32, cells / (grid width + height)", range="[0, 1]", cadence="every decision"),
    ]

    @classmethod
    def observation_names(cls) -> list[str]:
        """The 30 observation entries, in the order the agent receives them."""
        names = ["agent_x", "agent_y", "battery", "power_ok", "term_progress"]
        for i in range(1, cls.N_LEARNERS + 1):
            names += [f"learner{i}_struggle", f"learner{i}_patience", f"learner{i}_present", f"learner{i}_walk_distance"]
        names.append("charger_walk_distance")
        return names

    def __init__(
        self,
        render_mode: str | None = None,
        seed: int | None = None,
        shaping_gamma: float | None = None,
    ):
        super().__init__()
        self.render_mode = render_mode
        self._rng = np.random.default_rng(seed)
        self._renderer = None
        self.shaping_gamma = self.SHAPING_GAMMA if shaping_gamma is None else float(shaping_gamma)
        if not 0.0 <= self.shaping_gamma <= 1.0:
            raise ValueError("shaping_gamma must be between 0 and 1")

        obs_dim = 5 + 4 * self.N_LEARNERS + 1
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Discrete(self.N_ACTIONS)

        self.agent = self.START
        self.battery = 1.0
        self.power_ok = True
        self.gap = np.zeros(self.N_LEARNERS, dtype=np.float32)
        self.patience = np.ones(self.N_LEARNERS, dtype=np.float32)
        self.present = np.ones(self.N_LEARNERS, dtype=bool)
        self.tick = 0
        self.step_count = 0
        self.points = 0.0
        self.last_action = -1
        self.last_helped = -1
        self.last_points = 0.0
        self.last_charged = 0.0
        self.last_path: list[tuple[int, int]] = []
        self.last_ticks = 0
        self.last_dropout = -1
        self.last_action_desc = ""
        self.last_reward_terms: dict[str, float] = {}
        self.last_reward = 0.0
        self.episode_reward = 0.0
        self.last_alert = ""
        self.model_name = ""

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._rng = np.random.default_rng(seed) if seed is not None else self.np_random

        self.agent = self.START
        self.battery = 1.0
        self.power_ok = True
        self.gap = self._rng.uniform(0.0, 0.35, size=self.N_LEARNERS).astype(np.float32)
        self.patience = np.ones(self.N_LEARNERS, dtype=np.float32)
        self.present = np.ones(self.N_LEARNERS, dtype=bool)
        self.tick = 0
        self.step_count = 0
        self.points = 0.0
        self.last_action = -1
        self.last_helped = -1
        self.last_points = 0.0
        self.last_charged = 0.0
        self.last_path = []
        self.last_ticks = 0
        self.last_dropout = -1
        self.last_action_desc = "START OF TERM"
        self.last_reward_terms = {}
        self.last_reward = 0.0
        self.episode_reward = 0.0
        self.last_alert = ""
        return self._obs(), {}

    # ------------------------------------------------------------------ walking
    def _blocked(self, x: int, y: int) -> bool:
        return not (0 <= x < self.W and 0 <= y < self.H) or (x, y) in self.LEARNER_CELLS

    def spots_next_to(self, i: int) -> list[tuple[int, int]]:
        lx, ly = self.LEARNER_CELLS[i]
        return [(lx + dx, ly + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                if not self._blocked(lx + dx, ly + dy)]

    def path_to(self, goals, start=None) -> list[tuple[int, int]]:
        """Shortest walk (list of cells, not including the start) to the nearest goal cell."""
        start = start or self.agent
        goals = set(goals)
        if start in goals:
            return []
        queue, seen = deque([(start, [])]), {start}
        while queue:
            cell, path = queue.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt = (cell[0] + dx, cell[1] + dy)
                if nxt in seen or self._blocked(*nxt):
                    continue
                if nxt in goals:
                    return path + [nxt]
                seen.add(nxt)
                queue.append((nxt, path + [nxt]))
        return []

    def distance_to_learner(self, i: int) -> int:
        return len(self.path_to(self.spots_next_to(i)))

    def distance_to_charger(self) -> int:
        return len(self.path_to([self.CHARGER]))

    def _potential(self) -> float:
        return self.BATTERY_POTENTIAL * min(self.battery, 0.5)

    # ------------------------------------------------------------------ one tick of school time
    def _tick(self) -> float:
        """Advance the room by one tick. Returns the dropout penalty incurred (<= 0)."""
        self.tick += 1
        self.gap = np.where(self.present, np.minimum(1.0, self.gap + self.GAP_RATE), self.gap).astype(np.float32)
        struggling = self.gap > self.STRUGGLE_LEVEL
        self.patience = np.where(
            self.present & struggling,
            self.patience - self.PATIENCE_LOSS * (self.gap - self.STRUGGLE_LEVEL) * 2.0,
            np.minimum(1.0, self.patience + self.PATIENCE_GAIN),
        ).astype(np.float32)
        penalty = 0.0
        for i in range(self.N_LEARNERS):
            if self.present[i] and self.patience[i] <= 0.0:
                self.present[i] = False
                penalty -= self.DROPOUT_PENALTY
                self.last_dropout = i
                self.last_alert = f"LEARNER {i + 1} HAS LEFT SCHOOL"
        if self.power_ok:
            if self._rng.random() < self.P_POWER_CUT:
                self.power_ok = False
        elif self._rng.random() < self.P_POWER_BACK:
            self.power_ok = True
        return penalty

    def _walk(self, path) -> tuple[float, bool]:
        """Walk along `path` one cell (= one tick) at a time. Returns (dropout penalty, ran_out_of_battery)."""
        penalty = 0.0
        walked = []
        for cell in path:
            if self.tick >= self.MAX_TICKS:
                break
            self.battery = max(0.0, self.battery - self.MOVE_COST)
            self.agent = cell
            walked.append(cell)
            penalty += self._tick()
            if self.battery <= 0.0:
                self.last_path = walked
                return penalty, True
        self.last_path = walked
        return penalty, False

    # ------------------------------------------------------------------
    def step(self, action: int):
        self.step_count += 1
        action = int(action)
        self.last_alert = ""
        self.last_helped = -1
        self.last_points = 0.0
        self.last_charged = 0.0
        self.last_dropout = -1
        self.last_path = []
        tick_before = self.tick
        potential_before = self._potential()

        points = 0.0
        wasted = 0.0
        dropout_penalty = 0.0
        out_of_battery = False

        if action < self.N_LEARNERS:
            i = action
            if not self.present[i]:
                self.last_action_desc = f"HELP learner {i + 1} (already left)"
                wasted = self.WASTED_COST
                dropout_penalty += self._tick()
            else:
                path = self.path_to(self.spots_next_to(i))
                penalty, out_of_battery = self._walk(path)
                dropout_penalty += penalty
                if not out_of_battery and self.tick < self.MAX_TICKS:
                    # help happens when we arrive (one tick of teaching)
                    if not self.present[i]:
                        self.last_action_desc = f"HELP learner {i + 1} (left while I walked)"
                        wasted = self.WASTED_COST
                    else:
                        removed = min(float(self.gap[i]), self.HELP_AMOUNT)
                        self.gap[i] -= removed
                        self.battery = max(0.0, self.battery - self.TUTOR_COST)
                        if removed < self.USEFUL_HELP:
                            wasted = self.WASTED_COST
                            self.last_action_desc = f"TUTOR learner {i + 1} (they are fine)"
                        else:
                            points = self.POINTS_PER_GAP * removed
                            self.last_helped = i
                            self.last_points = points
                            self.last_action_desc = f"HELP learner {i + 1}"
                    dropout_penalty += self._tick()
                    if self.battery <= 0.0:
                        out_of_battery = True
                elif out_of_battery:
                    self.last_action_desc = f"HELP learner {i + 1} (ran out of battery)"
                else:
                    self.last_action_desc = f"HELP learner {i + 1} (the term ended)"
        elif action == self.CHARGE_ACTION:
            path = self.path_to([self.CHARGER])
            penalty, out_of_battery = self._walk(path)
            dropout_penalty += penalty
            if not out_of_battery:
                gained = 0.0
                for _ in range(self.CHARGE_TICKS):
                    if self.tick >= self.MAX_TICKS:
                        break
                    if self.power_ok:
                        add = min(self.CHARGE_GAIN, 1.0 - self.battery)
                        self.battery += add
                        gained += add
                    dropout_penalty += self._tick()
                self.last_charged = gained
                if gained > 1e-6:
                    self.last_action_desc = "CHARGING"
                elif self.tick >= self.MAX_TICKS and self.power_ok:
                    self.last_action_desc = "CHARGE (the term ended)"
                elif self.battery >= 1.0:
                    self.last_action_desc = "CHARGE (already full)"
                    wasted = self.WASTED_COST
                else:
                    wasted = self.WASTED_COST
                    self.last_action_desc = "CHARGE (the power was out)"
        else:  # WAIT
            self.last_action_desc = "WAIT"
            dropout_penalty += self._tick()

        ticks_used = self.tick - tick_before
        self.last_ticks = ticks_used
        self.battery = float(np.clip(self.battery, 0.0, 1.0))

        # --- ending
        stranded = self.battery <= 0.0 and self.agent != self.CHARGER
        term_over = self.tick >= self.MAX_TICKS
        all_gone = not self.present.any()
        terminated = bool(stranded or all_gone)
        truncated = bool(term_over and not terminated)

        stranded_penalty = 0.0
        retention = 0.0
        if stranded:
            stranded_penalty = -self.STRANDED_PENALTY
            self.last_alert = "THE TABLET DIED IN THE AISLE"
        if truncated:
            retention = self.RETENTION_BONUS * float(self.present.sum())

        # I use the same discount as the learner, and count the end of a term as zero potential.
        next_potential = 0.0 if (terminated or truncated) else self._potential()
        guidance = self.shaping_gamma * next_potential - potential_before
        reward_terms = {
            "points": points,
            "time_cost": -(self.TICK_COST * max(1, ticks_used) + wasted),
            "guidance": guidance,
            "dropout_penalty": dropout_penalty,
            "stranded_penalty": stranded_penalty,
            "retention_bonus": retention,
        }
        reward = float(sum(reward_terms.values()))
        self.points += points
        self.last_action = action
        self.last_reward_terms = reward_terms
        self.last_reward = reward
        self.episode_reward += reward

        info = {
            "points": float(self.points),
            "n_present": int(self.present.sum()),
            "battery": float(self.battery),
            "power_ok": bool(self.power_ok),
            "mean_gap": float(self.gap[self.present].mean()) if self.present.any() else 1.0,
            "stranded": bool(stranded),
            "term_over": bool(term_over),
        }
        return self._obs(), reward, terminated, truncated, info

    # ------------------------------------------------------------------
    def _obs(self):
        ax, ay = self.agent
        far = float(self.W + self.H)
        parts = [ax / (self.W - 1), ay / (self.H - 1), self.battery,
                 1.0 if self.power_ok else 0.0, min(1.0, self.tick / self.MAX_TICKS)]
        for i in range(self.N_LEARNERS):
            parts += [float(self.gap[i]), float(self.patience[i]), 1.0 if self.present[i] else 0.0,
                      min(1.0, self.distance_to_learner(i) / far)]
        parts.append(min(1.0, self.distance_to_charger() / far))
        return np.array(parts, dtype=np.float32)

    def render(self):
        if self.render_mode is None:
            return None
        from . import rendering  # only import pygame if we actually render
        if self._renderer is None:
            self._renderer = rendering.ClassroomRenderer(self)
        return self._renderer.render(self.render_mode)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
