"""Reuse the mature Geometry Flow stitched panel and recorder for routing Eval."""
from arbim.rollout.monitoring.viewer import write_packet


class EvaluationDisplay:
    def __init__(self, recording, overlay, episode):
        self.recording = recording
        self.overlay = overlay
        self.episode = episode

    def publish(self, step):
        if self.overlay is None:
            return
        recording = self.recording
        latest = recording.sample
        label = "N/A" if latest is None else str(latest["step"])
        values = []
        for side in ("left", "right"):
            history = recording.history[side]
            last = "N/A" if not history else f"{history[-1][1]:.2f}"
            values.append(f"{last} / {recording.limits[side]}")
        write_packet(self.overlay.path, recording.display_panel(step),
                     ("Geometry Flow status\nEpisode / step / monitor\nLeft NLL / limit\nRight NLL / limit\nOOD arms",
                      f"{recording.status}\n{self.episode} / {step} / {label}\n"
                      f"{values[0]}\n{values[1]}\n{','.join(recording.arms) or '-'}"))

    def frame(self, raw, step, stage):
        self.recording.on_frame(raw, step, stage)

    def sample(self, step, score, sample, stage, ms, *, chunk=None):
        # Detector steps restart at zero after recovery; recordings use the
        # absolute environment step. Do not mutate the detector's sample.
        if sample is not None:
            sample = {**sample, "step": step}
        self.recording.on_sample(step, score, sample, stage, ms, chunk=chunk)
        self.publish(step)

    def status(self, status, step, arms=()):
        changed = (status, tuple(arms)) != (self.recording.status, self.recording.arms)
        self.recording.set_status(status, arms)
        # During recovery there are no fresh Flow samples; refresh the step
        # label periodically while keeping the last actual NLL sample visible.
        if changed or step == 0 or (status == "RECOVERY" and step % 16 == 0):
            self.publish(step)

    def restart(self, step):
        # Do not display a stale pre-recovery sample as a fresh Flow window.
        # Retain the episode-wide NLL history for the final plots.
        self.recording.sample = None
        self.recording.panel = None
        self.recording.sample_stage = None
        self.recording.sample_chunk = None
        self.recording.monitor_ms = 0.0
        self.status("WARMUP", step)
