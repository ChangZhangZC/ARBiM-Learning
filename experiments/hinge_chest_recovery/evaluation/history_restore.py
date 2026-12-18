"""Freeze the complete rolling cache, including interleaved sampling phases."""
from copy import deepcopy


class FrozenHistory:
    def __init__(self, monitor, tick):
        history = monitor.history
        if history.last_step != tick or not history.due(tick):
            raise ValueError("Recheck requires a complete detection at the stop boundary")
        history.window(tick)
        self.tick = tick
        # Preserve all still-live features for subsequent overlapping windows.
        self.prefix = deepcopy({i: v for i, v in history.frames.items() if i < tick})

    def replace_last(self, monitor, observation):
        history = monitor.history
        history.frames = dict(self.prefix)
        history.last_step = max(self.prefix, default=None)
        monitor.last_sample = None
        score = monitor.observe(observation, self.tick)
        if score is None or not score["ready"]:
            raise RuntimeError("Recheck failed to produce a complete Flow score")
        return score
