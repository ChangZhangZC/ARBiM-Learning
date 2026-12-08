"""Immediate V1 feature extraction at needed sample times, never cache RGB history."""
import numpy as np
import torch
from arbim.da3.inference import DepthEstimator, rgb_uint8
from .depth_encoder import DepthEncoder
from .features import project
from .checkpoint import load_flow, SIDES
from .history import WindowHistory

class GeometryMonitor:
    def __init__(self, model_dir, device, da3_device=None, *, capture=False, inference_stride=16):
        self.device = torch.device(device)
        self.model, self.contract, self.params, self.checkpoint_mode = load_flow(model_dir, self.device)
        self.meta = self.contract["feature_meta"]
        self.expert = self.meta["expert"]
        tc = self.contract["temporal"]
        self.history = WindowHistory(tc["window_size"], tc["sampling_stride"], inference_stride)
        self.geometry_history = tc["use_geometry_history"]
        self.capture = capture
        self.encoder = DepthEncoder(device)
        self.depth = DepthEstimator({"model":self.expert["da3_model"], "device":da3_device or device})
        self.reset()

    def reset(self):
        self.history.reset()
        self.last_sample = None

    def needs_observation(self, step):
        return self.history.needs_sample(step)

    @torch.inference_mode()
    def observe(self, observation, step):
        if not self.needs_observation(step):
            return None
        q = np.asarray(observation[self.expert["state_key"]], dtype=np.float32).reshape(-1)
        if q.shape != (self.meta["state_dim"],) or not np.isfinite(q).all():
            raise ValueError("Invalid robot state")
        due = self.history.due(step)
        features = None
        sample = None
        if self.geometry_history or due:
            features = {}
            sample = {"step":step, "rgb":{}, "depth":{}, "joint_state":q.copy()} if self.capture else None
            for side in SIDES:
                rgb = rgb_uint8(observation[self.expert["camera_keys"][side]])
                if list(rgb.shape) != self.expert["rgb_shapes"][side]:
                    raise ValueError(f"{side} RGB resolution mismatch")
                depth = self.depth(rgb)
                features[side] = project(self.encoder(depth,self.meta["roi"][side]),self.params,side)[0]
                if sample is not None:
                    sample["rgb"][side] = rgb.copy()
                    sample["depth"][side] = depth.copy()
        normalized = (q-self.params["joint_mean"])/self.params["joint_std"]
        self.history.append(step, normalized, features if self.geometry_history else None)
        if due:
            joints, history = self.history.window(step)
            if self.geometry_history:
                left,right = (np.stack([f[s] for f in history])[None] for s in SIDES)
            else:
                left,right = (np.repeat(features[s][None,None,:], self.history.t, axis=1) for s in SIDES)
            scores = self.model.scores(*(torch.as_tensor(x,device=self.device) for x in (left,right,joints)))
            result = {f"{s}_nll":float(scores[s].item()) for s in SIDES}
            if not all(np.isfinite(v) for v in result.values()):
                raise RuntimeError("Nonfinite monitor NLL")
            result["ready"] = True
        else:
            result = {"ready":False,"left_nll":None,"right_nll":None}
        if sample is not None and (due or step < self.history.span):
            sample.update(score=dict(result),history_size=sum(i in self.history.frames for i in range(step-self.history.span,step+1,self.history.stride)),history_required=self.history.t)
            self.last_sample = sample
        # Only scheduled, complete windows are detection ticks.
        return result if due else None
