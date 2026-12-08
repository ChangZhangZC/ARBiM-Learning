"""Lazy geometry extraction at OOD ticks; history spacing stays checkpoint-defined."""
from pathlib import Path
import numpy as np
import torch
from experiments.geometry_flow.common import DepthEstimator, SIDES, read_json, rgb_uint8
from experiments.geometry_flow.depth_encoder import DepthEncoder
from experiments.geometry_flow.detector import resolve_checkpoint_mode
from experiments.geometry_flow.extract_features import project
from .model import make_flow, use_geometry_history


def positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


class GeometryMonitor:
    def __init__(self, model_dir, device, da3_device=None, *, capture=False, inference_stride=16):
        self.capture = capture
        self.last_sample = None
        path=Path(model_dir)
        self.checkpoint_mode=resolve_checkpoint_mode(path)
        self.contract=read_json(path/"contract.json")
        if self.contract.get("experiment") != "geometry_flow_dense_history":
            raise ValueError("Use a checkpoint trained by the dense-history experiment")
        self.meta=self.contract["feature_meta"]
        self.expert=self.meta["expert"]
        tc=self.contract["temporal"]
        self.device=torch.device(device)
        self.window_size = positive_int(tc["window_size"], "window_size")
        self.sampling_stride = positive_int(tc["sampling_stride"], "sampling_stride")
        self.inference_stride = positive_int(inference_stride, "inference_stride")
        self.geometry_history = use_geometry_history(tc)
        self.span = (self.window_size - 1) * self.sampling_stride
        self.reset()
        self.params=dict(np.load(path/"preprocess.npz"))
        self.model=make_flow(tc,self.meta["feature_dim"],self.meta["state_dim"],self.contract["flow"]).to(device).eval()
        for side in SIDES:
            self.model.flows[side].load_state_dict(torch.load(path/f"{self.checkpoint_mode}_{side}.pt",map_location=device,weights_only=True))
        self.encoder=DepthEncoder(device)
        self.depth=DepthEstimator({"model":self.expert["da3_model"],"device":da3_device or device})

    def reset(self):
        self.frames = {}
        self.last_step = None
        self.last_sample = None

    def _cache_observation(self, observation, step, due):
        q = np.asarray(observation[self.expert["state_key"]], dtype=np.float32).reshape(-1)
        if q.shape != (self.meta["state_dim"],) or not np.isfinite(q).all():
            raise ValueError("Invalid robot state")
        frame = {"joint": q.copy(), "rgb": {}, "features": {}}
        # Historical RGB is needed only for the full geometry-history model.
        if self.geometry_history or due:
            for side in SIDES:
                rgb = rgb_uint8(observation[self.expert["camera_keys"][side]])
                if list(rgb.shape) != self.expert["rgb_shapes"][side]:
                    raise ValueError(f"{side} expert/rollout RGB resolution mismatch")
                frame["rgb"][side] = rgb.copy()
        self.frames[step] = frame
        # Keep all phases of the history lattice, not just step % sampling_stride.
        # This permits inference_stride and sampling_stride to be independent.
        oldest = step - self.span - 1
        self.frames.pop(oldest, None)

    def _geometry(self, frame, side, sample=None):
        if side not in frame["features"]:
            rgb = frame["rgb"][side]
            depth = self.depth(rgb)
            frame["features"][side] = project(
                self.encoder(depth, self.meta["roi"][side]), self.params, side
            )[0]
            if sample is not None:
                sample["rgb"][side] = rgb.copy()
                sample["depth"][side] = depth.copy()
        elif sample is not None:
            # The current frame is new at every tick, so this would be a logic error.
            raise RuntimeError("Current geometry unexpectedly cached before its detection")
        return frame["features"][side]

    @torch.inference_mode()
    def observe(self, observation, step):
        """Cache every environment observation. Return a score only on a complete OOD tick."""
        expected = 0 if self.last_step is None else self.last_step + 1
        if step != expected:
            raise ValueError(f"Expected consecutive environment step {expected}, got {step}")
        due = step >= self.span and step % self.inference_stride == 0
        self._cache_observation(observation, step, due)
        self.last_step = step
        if not due:
            return None

        indices = list(range(step - self.span, step + 1, self.sampling_stride))
        frames = [self.frames[i] for i in indices]
        current = frames[-1]
        sample = {"step": step, "rgb": {}, "depth": {}} if self.capture else None
        features = {}
        for side in SIDES:
            if self.geometry_history:
                features[side] = np.stack([
                    self._geometry(frame, side, sample if frame is current else None)
                    for frame in frames
                ])[None]
            else:
                feature = self._geometry(current, side, sample)
                # Preserve the existing CurrentGeometryFlow.scores shape contract.
                # Only the last element is consumed; no historical geometry is inferred.
                features[side] = np.repeat(feature[None, None, :], self.window_size, axis=1)
        q = np.stack([frame["joint"] for frame in frames])[None]
        q = (q - self.params["joint_mean"]) / self.params["joint_std"]
        scores = self.model.scores(*(torch.as_tensor(x, device=self.device)
                                     for x in (features["left"], features["right"], q)))
        result = {f"{side}_nll": float(scores[side].item()) for side in SIDES}
        if not all(np.isfinite(v) for v in result.values()):
            raise RuntimeError("Nonfinite monitor NLL")
        result = {"ready": True, **result}
        if sample is not None:
            sample.update(score=dict(result), joint_state=current["joint"].copy(),
                          history_size=self.window_size, history_required=self.window_size)
            self.last_sample = sample
        return result
