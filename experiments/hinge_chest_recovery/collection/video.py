"""Optional single streaming three-camera diagnostic MP4; no raw-frame archive."""
from pathlib import Path
import numpy as np


class EpisodeVideo:
    WIDTH, HEIGHT = 960, 544

    def __init__(self, path, fps, *, direct=False):
        self.direct = direct
        import cv2
        self.cv2 = cv2
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.writer = cv2.VideoWriter(str(self.path),
            cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (self.WIDTH, self.HEIGHT))
        if not self.writer.isOpened():
            self.writer.release()
            raise RuntimeError(f"Cannot open diagnostic MP4: {self.path}")
        self.pending = None
        self.last_step = -1
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        try:
            self.finish("INTERRUPTED" if kind is KeyboardInterrupt else
                        "ERROR" if kind is not None else "")
        finally:
            self.close()

    def frame(self, raw, step, stage, phase, nll=None):
        from arbim.rollout.monitoring.visualization import _fit, _label
        if step != self.last_step + 1:
            raise ValueError(f"Video frame discontinuity: {self.last_step} -> {step}")
        if self.pending is not None:
            self.writer.write(self.pending)
        cv2 = self.cv2
        canvas = np.full((self.HEIGHT, self.WIDTH, 3), 28, dtype=np.uint8)
        color = (90, 180, 255) if phase.startswith("RECOVERY") else (
            (60, 80, 255) if phase.startswith("OOD") else (220, 220, 220))
        _label(canvas, f"{phase} | env step {step} | stage {stage}", 12, 21, color)
        if nll is None:
            label = "Reset to P0 | detector off" if self.direct else "NLL: waiting for detector sample"
        else:
            sample_step, left, right = nll
            def fmt(v):
                return "N/A" if v is None else f"{v:.3f}"
            label = f"Last NLL sample @ {sample_step}: L={fmt(left)} R={fmt(right)}"
        _label(canvas, label, 12, 42)
        for name, x, y, w, h in (("head", 0, 68, 640, 432),
                                 ("left_wrist", 640, 68, 320, 206),
                                 ("right_wrist", 640, 294, 320, 206)):
            rgb = np.asarray(raw["frames"][name]["rgb"]["data"])
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError(f"Invalid native RGB: {name}")
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            canvas[y:y+h, x:x+w] = _fit(bgr, w, h)
            _label(canvas, name, x+8, y-5)
        self.pending = canvas
        self.last_step = step

    def finish(self, reason=""):
        if self.pending is None:
            return
        if reason:
            from arbim.rollout.monitoring.visualization import _label
            _label(self.pending, "END: " + str(reason)[:115], 12, 527)
        self.writer.write(self.pending)
        self.pending = None

    def close(self):
        if not self.closed:
            self.writer.release()
            self.closed = True
