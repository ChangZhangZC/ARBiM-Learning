"""Checkpoint-driven projection and independent policy histories."""
from collections import deque
import numpy as np
from ..training.dataset import STATE_NAMES, NAMES, CAMERAS, state_view
from .router import SLICES


class PolicyRunner:
    def __init__(self, policy, spec, *, deterministic=True, arm=None, base_spec=None):
        self.policy, self.spec = policy, spec
        self.deterministic, self.arm = deterministic, arm
        self.history = deque(maxlen=policy.n_obs_steps)
        if arm is not None:
            expected = NAMES[SLICES[arm]]
            if spec["action_dim"] != 8 or tuple(spec.get("action_names", ())) != expected:
                raise ValueError(f"Expected named {arm} 8D output")
            # Training in this experiment is left-only; right checkpoint support is
            # restricted to explicitly named right or both states without anchor.
            key = spec["state_key"]
            if arm == "left":
                if key not in STATE_NAMES or tuple(spec.get("state_names", ())) != STATE_NAMES[key]:
                    raise ValueError("Invalid left recovery state contract")
            else:
                expected_state = {"observation.state_right": NAMES[8:],
                                  "observation.state_both": NAMES}
                if key not in expected_state or tuple(spec.get("state_names", ())) != expected_state[key]:
                    raise ValueError("Unsupported right recovery state contract")
            if not set(spec["camera_keys"]) <= set(CAMERAS):
                raise ValueError("Invalid recovery cameras")
            if spec.get("fps") != base_spec.get("fps"):
                raise ValueError("Recovery/base FPS mismatch")
            for k in spec["camera_keys"]:
                if tuple(spec["camera_shapes"][k]) != tuple(base_spec["camera_shapes"][k]):
                    raise ValueError("Recovery/base RGB resolution mismatch: " + k)

    def project(self, obs):
        key = self.spec["state_key"]
        if self.arm == "left":
            state = state_view(obs["observation.state"], self.anchor, key)
        elif self.arm == "right":
            state = np.asarray(obs["observation.state"], np.float32)
            if key == "observation.state_right":
                state = state[8:]
        else:
            state = obs[key]
        return {key: np.array(state, copy=True), **{
            k: np.array(obs[k], copy=True) for k in self.spec["camera_keys"]}}

    def reset(self, obs):
        self.anchor = np.asarray(obs["observation.state"])[
            SLICES[self.arm] if self.arm else slice(0,8)][:7].copy()
        self.history.clear()
        frame = self.project(obs)
        for _ in range(self.policy.n_obs_steps):
            self.history.append(frame)

    def observe(self, obs):
        self.history.append(self.project(obs))

    def chunk(self):
        from arbim.policy.inference_rl100_dp2d import prepare_observation, predict
        window = {k: np.stack([f[k] for f in self.history])[None] for k in self.history[0]}
        prepared = prepare_observation(window, self.spec, self.policy.n_obs_steps,
                                       device=next(self.policy.parameters()).device)
        return predict(self.policy, prepared, deterministic=self.deterministic
                       )["action"][0].detach().cpu().numpy()


def load(settings, arm=None, base_spec=None):
    from arbim.policy.inference_rl100_dp2d import load_inference_policy
    if not settings.get("checkpoint_path"):
        raise ValueError(f"Missing checkpoint for {arm or 'base'}")
    model, spec, _ = load_inference_policy(settings["checkpoint_path"],
        device=settings["device"], weights=settings.get("weights", "raw"),
        n_action_steps=settings.get("n_action_steps"),
        num_inference_steps=settings.get("num_inference_steps"))
    return PolicyRunner(model, spec, deterministic=settings.get("deterministic", True),
                        arm=arm, base_spec=base_spec)
