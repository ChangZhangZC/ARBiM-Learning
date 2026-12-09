"""History-conditioned decision using a fixed successful calibration bank."""
import json
from pathlib import Path
import math

import numpy as np

from .build_history_bank import METHOD, verify_model
from .history_matcher import HistoryMatcher


SIDES = ("left", "right")


class HistoryThreshold:
    def __init__(self, matcher, metadata, joint_mean, joint_std):
        self.matcher = matcher
        self.artifact = metadata
        self.temporal = metadata["temporal"]
        self.joint_mean = np.asarray(joint_mean)
        self.joint_std = np.asarray(joint_std)
        self.min_neighbors = metadata["min_neighbors"]
        self.radius = metadata["radius"]
        t, stride = self.temporal["window_size"], self.temporal["sampling_stride"]
        d = metadata["state_dim"]
        if (metadata["schema_version"] != 1 or metadata["method"] != METHOD
                or type(t) is not int or type(stride) is not int or min(t, stride) < 1
                or not math.isfinite(self.temporal["rollout_frequency"])
                or self.temporal["rollout_frequency"] <= 0
                or matcher.histories.shape[1:] != (t, d)
                or self.joint_mean.shape != (d,) or self.joint_std.shape != (d,)
                or not np.isfinite(self.joint_mean).all()
                or not np.isfinite(self.joint_std).all() or np.any(self.joint_std <= 0)
                or sorted(matcher.episodes) != metadata["calibration_ids"]
                or metadata["n_windows"] != len(matcher.histories)
                or np.any(matcher.env_steps < (t-1)*stride)
                or np.any(matcher.env_steps % stride)
                or type(self.min_neighbors) is not int
                or not 1 <= self.min_neighbors <= len(matcher.episodes)
                or not math.isfinite(self.radius) or self.radius < 0
                or metadata["radius_mode"] not in ("auto", "fixed")):
            raise ValueError("Invalid history threshold artifact")

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(data["metadata"].item())
            matcher = HistoryMatcher(data["histories"], data["scores"],
                                      data["episode_ids"], data["env_steps"])
            return cls(matcher, metadata, data["joint_mean"], data["joint_std"])

    def verify_model(self, model_dir, checkpoint_mode, temporal):
        if checkpoint_mode != self.artifact["checkpoint_mode"] or temporal != self.temporal:
            raise ValueError("History bank mode or timing mismatch")
        verify_model(model_dir, self.artifact)
        with np.load(Path(model_dir) / "preprocess.npz", allow_pickle=False) as p:
            if (not np.array_equal(self.joint_mean, p["joint_mean"])
                    or not np.array_equal(self.joint_std, p["joint_std"])):
                raise ValueError("Bank joint normalization mismatch")

    def leave_out(self, ep):
        matcher = self.matcher.without_episode(ep)
        meta = dict(self.artifact, calibration_ids=sorted(matcher.episodes),
                    n_windows=len(matcher.histories))
        if meta["radius_mode"] == "auto":
            meta["radius"] = matcher.calibrate_radius(self.min_neighbors)
        return HistoryThreshold(matcher, meta, self.joint_mean, self.joint_std)

    def decide(self, step, score, history=None):
        stride = self.temporal["sampling_stride"]
        if type(step) is not int or step < 0 or step % stride:
            raise ValueError("Invalid chunk grid")
        ready = score["ready"]
        if type(ready) is not bool or ready != (step >= (self.temporal["window_size"]-1)*stride):
            raise ValueError("Invalid warmup state")
        matched = {"upper": None, "neighbor_count": 0, "nearest_distance": None, "neighbors": []}
        if ready:
            if not all(math.isfinite(float(score[f"{s}_nll"])) for s in SIDES):
                raise ValueError("Nonfinite NLL")
            matched = self.matcher.match(history, self.radius, self.min_neighbors)
        result = {k: v for k, v in matched.items() if k != "upper"}
        for i, side in enumerate(SIDES):
            upper = None if matched["upper"] is None else matched["upper"][i]
            result[f"{side}_threshold"] = upper
            result[f"{side}_status"] = (
                "warmup" if not ready else "out_of_support" if upper is None else
                "ood" if score[f"{side}_nll"] > upper else "normal")
        result["ood_arms"] = [s for s in SIDES if result[f"{s}_status"] == "ood"]
        return result


def monitor_history(monitor, step, ready):
    """Read the exact normalized joint tensors already consumed by the Flow."""
    h = monitor.history
    if h.last_step != step:
        raise ValueError("Monitor history and NLL step mismatch")
    if not ready:
        return None
    if len(h.frames) != h.t:
        raise ValueError("Incomplete monitor history")
    return np.stack([frame[2] for frame in h.frames]).astype(np.float32, copy=False)
