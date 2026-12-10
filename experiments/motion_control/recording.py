"""Small, explicit sandbox transition recorder; not a LeRobot exporter."""
import json
from pathlib import Path
from datetime import datetime, timezone
import numpy as np


class Recorder:
    def __init__(self, root):
        self.root = Path(root)
        self.directory = None
        self.count = 0

    @property
    def active(self):
        return self.directory is not None

    def start(self, *, scene, frequency, seed, step):
        if self.active:
            raise ValueError("Already recording")
        name = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        directory = self.root / name
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "manifest.json").write_text(json.dumps({
            "format": "arbim_sandbox_transition_v1",
            "scene": scene, "frequency_hz": frequency,
            "seed": seed, "start_env_step": step,
            "action": "absolute joint targets, left 7+gripper then right 7+gripper",
            "observation": "HWC uint8 RGB; binarized state gripper",
            "alignment": "obs_t, command_t, next_obs_t after native env.step",
        }, indent=2))
        self.directory, self.count = directory, 0
        return directory

    def write(self, pre, action, post, reward, terminated, truncated, info, step):
        if not self.active:
            raise RuntimeError("Recorder not started")
        if set(pre) != set(post):
            raise ValueError("Observation keys changed")
        arrays = {f"obs/{key}": np.asarray(v) for key, v in pre.items()}
        arrays.update({f"next_obs/{key}": np.asarray(v) for key, v in post.items()})
        arrays.update(action=np.asarray(action, dtype=np.float32),
                      reward=np.float32(reward), terminated=np.bool_(terminated),
                      truncated=np.bool_(truncated), success=np.bool_(info.get("success", False)),
                      stage=np.int64(info.get("stage", -1)), env_step=np.int64(step))
        target = self.directory / f"transition_{self.count:06d}.npz"
        temp = target.with_suffix(".tmp")
        with temp.open("wb") as f:
            np.savez_compressed(f, **arrays)
        temp.replace(target)
        self.count += 1

    def stop(self):
        if not self.active:
            return None
        result = self.directory
        (result / "summary.json").write_text(json.dumps({"transitions": self.count}, indent=2))
        self.directory = None
        return result
