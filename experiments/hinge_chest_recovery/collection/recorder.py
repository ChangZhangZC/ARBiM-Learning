"""One stage.npy per run; T+1 observations, T commands; trusted local pickle."""
from pathlib import Path
import os
import numpy as np


def snapshot(obs):
    return {k: np.array(v, copy=True) for k, v in obs.items()}


class Episode:
    def __init__(self, observation, metadata):
        self.frames = [snapshot(observation)]
        self.actions = []
        self.metadata = dict(metadata)
        self.transitions = []

    def append(self, action, observation, reward, terminated, truncated, info):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError("Expected finite 16D action")
        frame = snapshot(observation)
        first = self.frames[0]
        if frame.keys() != first.keys() or any(
            frame[k].shape != first[k].shape or frame[k].dtype != first[k].dtype
            for k in first
        ):
            raise ValueError("Observation contract changed")
        self.actions.append(action.copy())
        self.frames.append(frame)
        self.transitions.append((float(reward), bool(terminated), bool(truncated),
                                 int(info.get("stage", -1))))

    def finish(self, result):
        n = len(self.actions)
        assert len(self.frames) == n + 1
        obs = {k: np.stack([f[k] for f in self.frames]) for k in self.frames[0]}
        meta = {**self.metadata, **result, "recovery_steps": n}
        return {"observations": obs,
                "actions": np.asarray(self.actions, dtype=np.float32).reshape(n, 16),
                "transitions": {"reward": np.array([x[0] for x in self.transitions], np.float32),
                                "terminated": np.array([x[1] for x in self.transitions], bool),
                                "truncated": np.array([x[2] for x in self.transitions], bool),
                                "stage": np.array([x[3] for x in self.transitions], np.int64)},
                "metadata": meta}


def save_stage(path, episodes, fps):
    path = Path(path)
    temp = path.with_suffix(".tmp")
    stage = {"format_version": 1, "task": "hinge_chest", "fps": fps,
             "episodes": episodes}
    try:
        with temp.open("wb") as f:
            np.save(f, stage, allow_pickle=True)
            f.flush()
            os.fsync(f.fileno())
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()
