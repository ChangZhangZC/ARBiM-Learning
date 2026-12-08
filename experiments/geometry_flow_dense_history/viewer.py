"""Reuse V1 native live overlay, with frame-sample labels."""
from contextlib import contextmanager
from experiments.geometry_flow.viewer import LiveOverlay, live_overlay as v1_overlay, write_packet
from experiments.geometry_flow.visualization import render_panel, sample_text
from experiments.geometry_flow.common import SIDES


class FrameOverlay(LiveOverlay):
    def publish(self, sample, roi, episode, sample_index, stage, monitor_ms):
        for side in SIDES:
            self.history[side].append((sample["step"], sample["score"][f"{side}_nll"]))
        image = render_panel(sample, roi, self.history)
        headings, values = sample_text(sample, episode, sample_index, stage, monitor_ms)
        headings = headings.replace("chunk sample", "frame sample").replace("/ Chunk", "/ Sample")
        write_packet(self.path, image, (headings, values))


@contextmanager
def live_overlay(enabled, env_config):
    with v1_overlay(enabled, env_config) as overlay:
        yield FrameOverlay(overlay.path) if overlay is not None else None
