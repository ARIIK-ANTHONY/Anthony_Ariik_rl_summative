"""Basic correctness tests for ClassroomTutorEnv - run with `uv run pytest`."""
import numpy as np
import pytest

from environment.custom_env import ClassroomTutorEnv as Env


def quiet(env):
    """Stop the clock from changing anything we are measuring (no new struggling, no power changes)."""
    env.GAP_RATE = np.zeros(Env.N_LEARNERS, dtype=np.float32)
    env.P_POWER_CUT = 0.0
    env.P_POWER_BACK = 0.0


def test_reset_returns_valid_obs():
    env = Env(seed=0)
    obs, info = env.reset()
    assert env.observation_space.contains(obs)
    assert obs.shape == (5 + 4 * Env.N_LEARNERS + 1,)
    assert info == {}


def test_action_space_size():
    assert Env().action_space.n == Env.N_LEARNERS + 2


def test_step_returns_valid_types():
    env = Env(seed=1)
    env.reset()
    obs, reward, terminated, truncated, info = env.step(0)
    assert env.observation_space.contains(obs)
    assert isinstance(reward, float)
    assert isinstance(terminated, bool)
    assert isinstance(truncated, bool)
    assert set(info) == {"points", "n_present", "battery", "power_ok", "mean_gap",
                          "stranded", "term_over"}


def test_walking_to_a_learner_ends_next_to_their_desk_and_takes_time():
    env = Env(seed=2)
    env.reset()
    quiet(env)
    battery, tick = env.battery, env.tick
    env.step(2)                                   # learner 3, far side of the room
    lx, ly = Env.LEARNER_CELLS[2]
    assert abs(env.agent[0] - lx) + abs(env.agent[1] - ly) == 1
    assert env.tick - tick == env.last_ticks > 3
    assert env.battery < battery
    assert env.last_path and env.last_path[-1] == env.agent


def test_cannot_walk_through_desks():
    env = Env(seed=3)
    env.reset()
    for i in range(Env.N_LEARNERS):
        for cell in env.path_to(env.spots_next_to(i)):
            assert cell not in Env.LEARNER_CELLS


def test_helping_a_struggling_learner_collects_points():
    env = Env(seed=4)
    env.reset()
    quiet(env)
    env.gap[0] = 0.8
    _, reward, _, _, info = env.step(0)
    assert info["points"] == pytest.approx(Env.POINTS_PER_GAP * Env.HELP_AMOUNT)
    assert reward > 1.0
    assert env.last_helped == 0 and env.last_points > 0


def test_more_struggling_means_more_points():
    def points_for(gap):
        env = Env(seed=5)
        env.reset()
        quiet(env)
        env.gap[0] = gap
        env.step(0)
        return env.points
    assert points_for(0.9) > points_for(0.2) > 0.0


def test_helping_someone_who_is_fine_earns_nothing_and_is_penalised():
    env = Env(seed=6)
    env.reset()
    quiet(env)
    env.gap[0] = 0.0
    _, reward, _, _, info = env.step(0)
    assert info["points"] == 0.0
    assert reward < 0.0


def test_a_long_walk_costs_other_learners_time():
    env = Env(seed=7)
    env.reset()
    env.gap[:] = 0.1
    far = max(range(Env.N_LEARNERS), key=env.distance_to_learner)
    others_before = env.gap.copy()
    env.step(far)
    others = [i for i in range(Env.N_LEARNERS) if i != far]
    assert all(env.gap[i] > others_before[i] for i in others)


def test_charging_needs_the_power_to_be_on():
    env = Env(seed=8)
    env.reset()
    quiet(env)
    env.battery = 0.4
    env.power_ok = True
    env.step(Env.CHARGE_ACTION)
    assert env.agent == Env.CHARGER
    assert env.battery > 0.8
    assert env.last_charged > 0.4

    env.reset()
    quiet(env)
    env.battery = 0.4
    env.power_ok = False
    _, reward, _, _, _ = env.step(Env.CHARGE_ACTION)
    assert env.battery < 0.4                       # walked there, power out, nothing gained
    assert env.last_charged == 0.0
    assert reward < 0.0


def test_ignored_learner_eventually_drops_out_with_a_penalty():
    env = Env(seed=9)
    env.reset()
    env.gap[:] = 0.9
    env.patience[0] = 0.01
    _, reward, _, _, _ = env.step(Env.WAIT_ACTION)
    assert not env.present[0]
    assert reward < -Env.DROPOUT_PENALTY * 0.5
    assert "LEARNER 1" in env.last_alert


def test_helping_a_learner_who_has_left_is_wasted():
    env = Env(seed=10)
    env.reset()
    quiet(env)
    env.present[0] = False
    _, reward, _, _, info = env.step(0)
    assert info["points"] == 0.0 and reward < 0.0


def test_tablet_dying_away_from_the_charger_ends_the_episode():
    env = Env(seed=11)
    env.reset()
    quiet(env)
    env.battery = 0.01
    _, reward, terminated, truncated, info = env.step(2)       # walk to a far learner
    assert terminated and not truncated
    assert info["stranded"]
    assert reward < -Env.STRANDED_PENALTY * 0.5


def test_term_ends_at_max_ticks_with_retention_bonus():
    env = Env(seed=12)
    env.reset()
    quiet(env)
    last = None
    while True:
        env.battery = 1.0
        _, r, terminated, truncated, info = env.step(Env.WAIT_ACTION)
        last = (r, terminated, truncated, info)
        if terminated or truncated:
            break
    r, terminated, truncated, info = last
    assert truncated and not terminated and info["term_over"]
    assert env.tick == Env.MAX_TICKS
    assert r > Env.RETENTION_BONUS * 3 - 1


def test_terminal_transition_removes_remaining_battery_potential():
    env = Env(seed=14, shaping_gamma=0.95)
    env.reset()
    quiet(env)
    env.MAX_TICKS = 1
    env.battery = 0.4

    _, _, terminated, truncated, _ = env.step(Env.WAIT_ACTION)

    assert not terminated and truncated
    assert env.last_reward_terms["guidance"] == pytest.approx(-1.2)


def test_nonterminal_shaping_uses_the_run_discount():
    env = Env(seed=15, shaping_gamma=0.95)
    env.reset()
    quiet(env)
    env.battery = 0.4

    _, _, terminated, truncated, _ = env.step(Env.WAIT_ACTION)

    assert not terminated and not truncated
    assert env.last_reward_terms["guidance"] == pytest.approx((0.95 - 1.0) * 1.2)


def test_shaping_discount_must_be_in_range():
    with pytest.raises(ValueError, match="shaping_gamma"):
        Env(shaping_gamma=1.1)


def test_evaluation_environment_uses_the_requested_shaping_discount():
    from training.evaluation import make_unseen_env

    env = make_unseen_env(seed=16, shaping_gamma=0.95)
    assert env.shaping_gamma == 0.95


def test_evaluation_scores_the_task_reward_independently_of_shaping_gamma():
    from training.evaluation import evaluate

    def wait_policy(env, obs):
        return Env.WAIT_ACTION

    lower_gamma = evaluate(wait_policy, n=1, seed0=17, shaping_gamma=0.95)
    higher_gamma = evaluate(wait_policy, n=1, seed0=17, shaping_gamma=0.99)

    assert lower_gamma["mean_reward"] == pytest.approx(higher_gamma["mean_reward"])
    assert "mean_shaped_reward" in lower_gamma


def test_repeating_one_action_is_not_rewarded():
    for action in (0, Env.CHARGE_ACTION, Env.WAIT_ACTION):
        env = Env(seed=13)
        env.reset()
        total, done = 0.0, False
        while not done:
            _, r, t, tr, _ = env.step(action)
            total += r
            done = t or tr
        assert total < 0.0


def test_a_sensible_tutor_beats_random_play():
    def tutor(env):
        if (env.battery < 0.38 and env.power_ok) or env.battery < 0.2:
            return Env.CHARGE_ACTION
        best = None
        for i in range(Env.N_LEARNERS):
            if env.present[i]:
                score = env.gap[i] / (env.distance_to_learner(i) + 3)
                if best is None or score > best[0]:
                    best = (score, i)
        return best[1] if best else Env.WAIT_ACTION

    def run(policy, seed):
        env = Env(seed=seed)
        env.reset(seed=seed)
        total, done = 0.0, False
        while not done:
            _, r, t, tr, _ = env.step(policy(env))
            total += r
            done = t or tr
        return total

    rng = np.random.default_rng(0)
    random_score = np.mean([run(lambda e: int(rng.integers(Env.N_ACTIONS)), s) for s in range(10)])
    tutor_score = np.mean([run(tutor, s) for s in range(10)])
    assert tutor_score > random_score + 25


def test_observation_table_matches_the_observation_vector():
    names = Env.observation_names()
    assert len(names) == Env().observation_space.shape[0]
    assert sum(row["count"] for row in Env.OBSERVATION_TABLE) == len(names)
    assert set(Env.ACTION_MEANINGS) == set(range(Env.N_ACTIONS))


def test_policy_api_returns_a_valid_action():
    from environment.policy_api import make_app
    from training.common import build_actor_critic, make_env

    actor, _ = build_actor_critic(make_env(seed=0), 32)
    client = make_app(actor, "pg", "untrained").test_client()
    env = Env(seed=0)
    obs, _ = env.reset()

    assert client.get("/health").get_json()["status"] == "ok"
    spec = client.get("/spec").get_json()
    assert spec["observation_length"] == 30 and len(spec["observation_order"]) == 30

    reply = client.post("/act", json={"observation": obs.tolist()})
    assert reply.status_code == 200 and 0 <= reply.get_json()["action"] < Env.N_ACTIONS

    named = dict(zip(spec["observation_order"], obs.tolist()))
    assert client.post("/act", json={"sensors": named, "greedy": True}).status_code == 200

    assert client.post("/act", json={"observation": [0.5, 0.5]}).status_code == 400      # wrong length
    assert client.post("/act", json={"observation": [2.0] * 30}).status_code == 400      # out of range
