"""Reuse V1 monitor preprocessing and history; load the new model contract."""
from pathlib import Path
import numpy as np
import torch
from experiments.geometry_flow.common import DepthEstimator, SIDES, read_json
from experiments.geometry_flow.depth_encoder import DepthEncoder
from experiments.geometry_flow.detector import GeometryMonitor as V1Monitor, WindowHistory, resolve_checkpoint_mode
from .model import make_flow


class GeometryMonitor(V1Monitor):
    def __init__(self, model_dir, device, da3_device=None, *, capture=False):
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
        self.history=WindowHistory(tc["window_size"],tc["sampling_stride"])
        self.params=dict(np.load(path/"preprocess.npz"))
        self.model=make_flow(tc,self.meta["feature_dim"],self.meta["state_dim"],self.contract["flow"]).to(device).eval()
        for side in SIDES:
            self.model.flows[side].load_state_dict(torch.load(path/f"{self.checkpoint_mode}_{side}.pt",map_location=device,weights_only=True))
        self.encoder=DepthEncoder(device)
        self.depth=DepthEstimator({"model":self.expert["da3_model"],"device":da3_device or device})
