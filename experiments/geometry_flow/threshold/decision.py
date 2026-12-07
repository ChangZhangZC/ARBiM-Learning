"""Shared strict one-shot threshold decision; no state or policy dependency."""
import hashlib
import json
import math
from pathlib import Path

from .fit_threshold import SIDES


class ThresholdBand:
    def __init__(self, artifact):
        if (artifact["schema_version"] != 1 or
                artifact["method"] not in ("independent_one_sided_functional_split_conformal",
                                           "independent_maximum_envelope")):
            raise ValueError("Unsupported threshold artifact")
        self.artifact = artifact
        self.temporal = artifact["temporal"]
        stride, window = self.temporal["sampling_stride"], self.temporal["window_size"]
        if type(stride) is not int or type(window) is not int or min(stride, window) < 1:
            raise ValueError("Invalid temporal contract")
        self.points = {}
        for i, point in enumerate(artifact["points"]):
            step = point["env_step"]
            if step != (window - 1 + i) * stride:
                raise ValueError("Noncontiguous threshold support")
            limits = {s: float(point[s]["upper"]) for s in SIDES}
            if not all(math.isfinite(v) for v in limits.values()):
                raise ValueError("Nonfinite threshold")
            self.points[step] = limits
        support = artifact["support"]
        if (not self.points or min(self.points) != support["first_env_step"]
                or max(self.points) != support["last_env_step"]):
            raise ValueError("Invalid threshold support")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def verify_model(self, model_dir, checkpoint_mode, temporal):
        if (checkpoint_mode != self.artifact["checkpoint_mode"] or temporal != self.temporal):
            raise ValueError("Threshold checkpoint mode or timing mismatch")
        expected = self.artifact["checkpoint_sha256"]
        names = {"contract.json", "preprocess.npz",
                 *(f"{checkpoint_mode}_{s}.pt" for s in SIDES)}
        if set(expected) != names:
            raise ValueError("Incomplete threshold checkpoint fingerprints")
        for name in names:
            with (Path(model_dir) / name).open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != expected[name]:
                raise ValueError(f"Threshold checkpoint hash mismatch: {name}")

    def decide(self, step, score):
        if type(step) is not int or step < 0 or step % self.temporal["sampling_stride"]:
            raise ValueError("Step outside chunk grid")
        ready = score["ready"]
        expected_ready = step >= (self.temporal["window_size"] - 1) * self.temporal["sampling_stride"]
        if type(ready) is not bool or ready != expected_ready:
            raise ValueError("Invalid monitor warmup status")
        if ready and not all(math.isfinite(float(score[f"{s}_nll"])) for s in SIDES):
            raise ValueError("Nonfinite monitor score")
        limits = self.points.get(step) if ready else None
        result = {}
        for side in SIDES:
            upper = limits[side] if limits is not None else None
            status = ("warmup" if not ready else "out_of_support" if upper is None else
                      "ood" if float(score[f"{side}_nll"]) > upper else "normal")
            result[f"{side}_threshold"] = upper
            result[f"{side}_status"] = status
        result["ood_arms"] = [side for side in SIDES if result[f"{side}_status"] == "ood"]
        return result
