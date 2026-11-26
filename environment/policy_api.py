"""
A tiny HTTP API around a trained tutor policy - the integration path from real
classroom sensors to the agent and back.

A tablet app (or a Raspberry Pi on the cart) reads the 30 observation values
described in ClassroomTutorEnv.OBSERVATION_TABLE (battery gauge, position,
attendance register, tutor-app learning log, ...), POSTs them as JSON, and gets
back the action to carry out ("walk to learner 3's desk and help them").

    uv run python -m environment.policy_api --algo pg --checkpoint models/pg/ppo_model.pt

    curl localhost:8000/spec
    curl -X POST localhost:8000/act -H 'Content-Type: application/json' \
         -d '{"observation": [0.5,1,0.9,1,0.1, ...30 numbers...]}'

The policy itself is serialised as a plain PyTorch state_dict (the .pt files in
models/), loaded exactly the way play.py loads it.
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
from flask import Flask, jsonify, request
from tensordict import TensorDict
from torchrl.envs.utils import ExplorationType, set_exploration_type

from environment.custom_env import ClassroomTutorEnv

OBS_DIM = 5 + 4 * ClassroomTutorEnv.N_LEARNERS + 1


def choose_action(actor, kind: str, observation, greedy: bool | None = None) -> int:
    """Run the policy on one observation. DQN is greedy; policy-gradient models sample unless greedy=True."""
    obs = torch.as_tensor(np.asarray(observation, dtype=np.float32)).unsqueeze(0)
    td = TensorDict({"observation": obs}, batch_size=[1])
    use_greedy = (kind == "dqn") if greedy is None else greedy
    mode = ExplorationType.MODE if use_greedy else ExplorationType.RANDOM
    with torch.no_grad(), set_exploration_type(mode):
        return int(actor(td)["action"].item())


def make_app(actor, kind: str, model_name: str = "model") -> Flask:
    app = Flask(__name__)
    names = ClassroomTutorEnv.observation_names()

    @app.get("/health")
    def health():
        return jsonify({"status": "ok", "model": model_name, "kind": kind})

    @app.get("/spec")
    def spec():
        return jsonify({
            "observation_length": OBS_DIM,
            "observation_order": names,
            "observation_table": ClassroomTutorEnv.OBSERVATION_TABLE,
            "actions": {str(k): v for k, v in ClassroomTutorEnv.ACTION_MEANINGS.items()},
        })

    @app.post("/act")
    def act():
        body = request.get_json(force=True, silent=True) or {}
        if "observation" in body:
            values = body["observation"]
        elif "sensors" in body:                      # named values, in any order
            missing = [n for n in names if n not in body["sensors"]]
            if missing:
                return jsonify({"error": f"missing sensors: {missing}"}), 400
            values = [body["sensors"][n] for n in names]
        else:
            return jsonify({"error": "send {'observation': [...]} or {'sensors': {...}}"}), 400
        try:
            values = np.asarray(values, dtype=np.float32)
        except (TypeError, ValueError):
            return jsonify({"error": "observation must be a list of numbers"}), 400
        if values.shape != (OBS_DIM,):
            return jsonify({"error": f"expected {OBS_DIM} numbers, got {values.size}"}), 400
        if not np.all((values >= 0.0) & (values <= 1.0)):
            return jsonify({"error": "every observation value must be in [0, 1]"}), 400
        action = choose_action(actor, kind, values, body.get("greedy"))
        return jsonify({"action": action, "meaning": ClassroomTutorEnv.ACTION_MEANINGS[action], "model": model_name})

    return app


def main():
    parser = argparse.ArgumentParser(description="Serve a trained tutor policy over HTTP")
    parser.add_argument("--algo", choices=["dqn", "pg"], required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    from play import load_policy        # same loader play.py uses
    actor = load_policy(args.algo, args.checkpoint, args.hidden_size)
    app = make_app(actor, args.algo, args.checkpoint)
    print(f"Serving {args.checkpoint} on http://localhost:{args.port}  (GET /spec, POST /act)")
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
