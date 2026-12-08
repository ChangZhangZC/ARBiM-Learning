"""Only RGB MP4s, synchronized MP4 and left/right NLL PNGs are persisted."""
from pathlib import Path
import numpy as np
from .visualization import _fit, _label, render_panel, render_waiting, render_nll, draw_status

SIDES = ("left","right")

class EpisodeRecording:
    def __init__(self, folder, fps, roi, limits, record_video=False, live_view=False):
        import cv2
        self.cv2 = cv2
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.fps = float(fps)
        self.roi, self.limits = roi, limits
        self.record_video = record_video
        self.display = record_video or live_view
        self.writers = {}
        self.history = {s: [] for s in SIDES}
        self.pending = None
        self.panel = None
        self.sample = None
        self.sample_stage = None
        self.sample_chunk = None
        self.monitor_ms = 0.0
        self.status, self.arms = "WARMUP", ()
        self.frame_count = 0
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        try:
            if kind is None:
                self.finish()
        finally:
            self.close()

    def _write(self, name, bgr):
        cv2 = self.cv2
        h, w = bgr.shape[:2]
        if bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ValueError(f"Invalid video frame: {name}")
        # MP4 encoders may truncate odd sizes; pad rather than crop.
        if h % 2 or w % 2:
            bgr = cv2.copyMakeBorder(bgr, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT)
            h, w = bgr.shape[:2]
        if name not in self.writers:
            writer = cv2.VideoWriter(str(self.folder / (name + ".mp4")),
                                     cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(f"Cannot open MP4 writer: {name}")
            self.writers[name] = (writer, (h, w))
        writer, shape = self.writers[name]
        if shape != (h, w):
            raise ValueError(f"Video size changed: {name}")
        writer.write(np.ascontiguousarray(bgr))

    def on_frame(self, raw, step, stage):
        if not self.record_video:
            return
        self._flush()
        if step != self.frame_count:
            raise ValueError(f"Expected consecutive frame {self.frame_count}, got {step}")
        cameras = {}
        for name, source in (("head_rgb","head"),("left_rgb","left_wrist"),("right_rgb","right_wrist")):
            rgb = np.asarray(raw["frames"][source]["rgb"]["data"])
            if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
                raise ValueError(f"Invalid native RGB: {source}")
            cameras[name] = self.cv2.cvtColor(rgb,self.cv2.COLOR_RGB2BGR)
        self.pending = (step,stage,cameras)

    def on_sample(self, step, score, sample, stage, monitor_ms, *, chunk=None):
        if score["ready"]:
            for s in SIDES:
                self.history[s].append((step,score[f"{s}_nll"]))
        if sample is not None and self.display:
            if sample["step"] != step:
                raise ValueError("Monitor sample timestamp mismatch")
            self.sample = sample
            self.sample_stage = stage
            self.sample_chunk = chunk
            self.monitor_ms = monitor_ms
            self.panel = render_panel(sample,self.roi,self.history,self.limits)

    def set_status(self,status,arms=()):
        self.status,self.arms=status,tuple(arms)

    def display_panel(self,step):
        return self.panel if self.panel is not None else render_waiting(self.history,self.limits,step)

    def _flush(self):
        if self.pending is None:
            return
        step,stage,cameras=self.pending
        for name,frame in cameras.items():
            self._write(name,frame)
        canvas=np.full((862,1040,3),28,dtype=np.uint8)
        _label(canvas,f"Episode {self.folder.name} | Env step {step} | Stage {stage} | t={step/self.fps:.3f}s",12,19)
        _label(canvas,"Head RGB (current env step)",422,39)
        # Centered head image, independent side space for the status light.
        canvas[45:505,172:868]=_fit(cameras["head_rgb"],696,460)
        draw_status(canvas,self.status,self.arms)
        canvas[516:862]=self.cv2.cvtColor(self.display_panel(step),self.cv2.COLOR_RGB2BGR)
        if self.sample is None:
            _label(canvas,"Waiting for complete monitor history",12,513)
        else:
            sample=self.sample
            _label(canvas,f"Monitor step {sample['step']} | chunk {self.sample_chunk if self.sample_chunk is not None else 'N/A'} | stage {self.sample_stage} | age {step-sample['step']} | history {sample['history_size']}/{sample['history_required']} | {self.monitor_ms:.1f} ms",12,513)
        self._write("synchronized",canvas)
        self.frame_count+=1
        self.pending=None

    def finish(self):
        self._flush()
        for side in SIDES:
            plot=render_nll(self.history,side,self.limits.get(side))
            if not self.cv2.imwrite(str(self.folder/f"{side}_nll.png"),plot):
                raise RuntimeError(f"Cannot save {side} NLL plot")

    def close(self):
        if self.closed:
            return
        for writer,_ in self.writers.values():
            writer.release()
        self.writers.clear()
        self.closed=True
