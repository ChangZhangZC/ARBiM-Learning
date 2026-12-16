"""Independent rollout: stop immediately after a detector event, before next action."""
from collections import deque
import numpy as np
from .recorder import snapshot


def run(adapter, policy, spec, cfg, seed, detect, predict_chunk, *, on_frame=None):
    """detect(obs, step, info) returns OODEvent or None; no reset on takeover."""
    rc = cfg["rollout"]
    limit = rc["max_env_steps"]
    execute = rc["execute_steps"]
    if not 1 <= execute <= policy.n_action_steps or limit < 1 or policy.n_obs_steps < 1:
        raise ValueError("Invalid rollout step limits")
    obs, info = adapter.reset(seed=seed)
    keys = (spec["state_key"], *spec["camera_keys"])
    history = deque((snapshot(obs) for _ in range(policy.n_obs_steps)),
                    maxlen=policy.n_obs_steps)
    step = 0
    last = None
    success_step = 0 if info.get("success") else None

    def stopped(event):
        return {"reason": "ood", "event": event, "step": step,
                "observation": snapshot(obs), "last_action": last, "info": info}

    event = detect(obs, step, info)
    if on_frame is not None:
        on_frame(step, info, event)
    if event is not None:
        return stopped(event)
    while step < limit:
        if success_step is not None and step - success_step >= rc.get("post_success_steps", 0):
            return {"reason": "success", "step": step}
        window = {k: np.stack([f[k] for f in history])[None] for k in keys}
        chunk = np.asarray(predict_chunk(window), np.float32)
        if chunk.shape != (policy.n_action_steps, 16) or not np.isfinite(chunk).all():
            raise ValueError("Invalid native action chunk")
        for action in chunk[:execute]:
            last = action.copy()
            last[[7, 15]] = np.clip(last[[7, 15]], 0., 1.)
            obs, _, terminated, truncated, info = adapter.step(last)
            step += 1
            history.append(snapshot(obs))
            event = detect(obs, step, info)
            if on_frame is not None:
                on_frame(step, info, event)
            if truncated or terminated:
                return {"reason": "success" if info.get("success") else "terminal",
                        "step": step}
            if event is not None:
                return stopped(event)
            if info.get("success") and success_step is None:
                success_step = step
            if success_step is not None and step - success_step >= rc.get("post_success_steps", 0):
                return {"reason": "success", "step": step}
            if step >= limit:
                break
    return {"reason": "max_env_steps", "step": step}
