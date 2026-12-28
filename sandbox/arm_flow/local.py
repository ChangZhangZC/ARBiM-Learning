"""DuoBench arm-local contexts, with native geometry features and window scheduling."""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from arbim.da3.inference import DepthEstimator
from arbim.envs.duobench import RCS_NAMES
from arbim.geometry_flow.checkpoint import SIDES, resolve_checkpoint_mode
from arbim.geometry_flow.depth_encoder import DepthEncoder
from arbim.geometry_flow.detector import GeometryMonitor
from arbim.geometry_flow.history import WindowHistory
from arbim.geometry_flow.model import make_flow

# RCS_NAMES is checked before these slices are used.
SLICES = {"left": slice(0, 8), "right": slice(8, 16)}

EXPERIMENT = "hinge_chest_arm_local_v1"


class LocalFlow(nn.Module):
    def __init__(self, contract):
        super().__init__()
        if contract["experiment"] != EXPERIMENT:
            raise ValueError("Expected arm-local checkpoint. Train with sandbox.arm_flow.train first.")
        meta = contract["feature_meta"]
        names = meta["expert"]["state_names"]
        if isinstance(names, dict):
            names = names.get("state_names")
        if meta["state_dim"] != 16 or tuple(names or ()) != RCS_NAMES:
            raise ValueError("Require named DuoBench left 8D followed by right 8D")
        if meta["expert"]["camera_keys"] != {s: f"observation.images.{s}_wrist" for s in SIDES}:
            raise ValueError("Use each side's wrist camera")
        self.native = make_flow(contract["temporal"], meta["feature_dim"], 8, contract["flow"])

    @property
    def flows(self):
        return self.native.flows

    def scores(self, left, right, joint, *, active_sides=None):
        if joint.ndim != 3 or joint.shape[-1] != 16:
            raise ValueError("Expected [batch, time, 16] standardized state")
        scores = {}
        for side in SIDES if active_sides is None else active_sides:
            # Slice before flattening. Native scores reads only the active wrist.
            q = joint[..., SLICES[side]]
            scores.update(self.native.scores(left, right, q, active_sides=(side,)))
        return scores


class LocalMonitor(GeometryMonitor):
    """Use native observe/reset unchanged, including capture and handback replay."""
    def __init__(self, model_dir, device, da3_device=None, *, capture=False, inference_stride=16):
        self.device = torch.device(device)
        root = Path(model_dir).expanduser()
        self.contract = json.loads((root / "contract.json").read_text())
        self.model = LocalFlow(self.contract).to(device).eval()
        self.checkpoint_mode = resolve_checkpoint_mode(root)
        for side, flow in self.model.flows.items():
            path = root / f"{self.checkpoint_mode}_{side}.pt"
            flow.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        with np.load(root / "preprocess.npz", allow_pickle=False) as f:
            self.params = dict(f)
        self.meta = self.contract["feature_meta"]
        self.expert = self.meta["expert"]
        tc = self.contract["temporal"]
        self.history = WindowHistory(tc["window_size"], tc["sampling_stride"], inference_stride)
        self.geometry_history = tc["use_geometry_history"]
        self.capture = capture
        self.encoder = DepthEncoder(device)
        self.depth = DepthEstimator({"model": self.expert["da3_model"], "device": da3_device or device})
        self.reset()
