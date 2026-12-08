"""Optional independent fixed NLL limits and consecutive chunk alarms."""
import math

SIDES = ("left", "right")


class ManualNLLStop:
    def __init__(self, left=None, right=None, consecutive=1):
        if type(consecutive) is not int or consecutive < 1:
            raise ValueError("Consecutive exceedances must be a positive integer")
        self.limits = {"left": left, "right": right}
        if any(v is not None and not math.isfinite(v) for v in self.limits.values()):
            raise ValueError("NLL limits must be finite")
        self.consecutive = consecutive
        self.reset()

    @property
    def enabled(self):
        return any(v is not None for v in self.limits.values())

    def reset(self):
        self.counts = {s: 0 for s in SIDES}

    def update(self, score):
        ready = score["ready"]
        if type(ready) is not bool:
            raise ValueError("Invalid NLL readiness")
        if ready and not all(math.isfinite(float(score[f"{s}_nll"])) for s in SIDES):
            raise ValueError("Nonfinite NLL")
        result = {}
        for s in SIDES:
            limit = self.limits[s]
            exceed = ready and limit is not None and float(score[f"{s}_nll"]) > limit
            self.counts[s] = self.counts[s] + 1 if exceed else 0
            status = ("disabled" if limit is None else "warmup" if not ready else
                      "ood" if self.counts[s] >= self.consecutive else
                      "exceeding" if exceed else "normal")
            result[f"{s}_threshold"] = limit
            result[f"{s}_consecutive"] = self.counts[s]
            result[f"{s}_status"] = status
        result["ood_arms"] = [s for s in SIDES if result[f"{s}_status"] == "ood"]
        return result

from dataclasses import dataclass

@dataclass(frozen=True)
class OODEvent:
    env_step: int
    arms: tuple[str, ...]
    left_nll: float
    right_nll: float
