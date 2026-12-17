"""Strict checkpoint pair selection; legacy V1 and dense-history support."""
from pathlib import Path
import json
import numpy as np
import torch
from .model import make_flow, validate_context_layout

SIDES = ("left", "right")

def resolve_checkpoint_mode(model_dir):
    """Choose one complete pair, preferring best for backward compatibility."""
    path=Path(model_dir)
    for mode in ("best","last"):
        if all((path/f"{mode}_{side}.pt").is_file() for side in SIDES):
            return mode
    raise FileNotFoundError(
        f"No complete Flow checkpoint pair in {path}: expected "
        "best_left.pt and best_right.pt, or last_left.pt and last_right.pt"
    )


def load_flow(model_dir, device):
    path = Path(model_dir)
    mode = resolve_checkpoint_mode(path)
    contract = json.loads((path / "contract.json").read_text())
    temporal = dict(contract["temporal"])
    experiment = contract.get("experiment")
    if experiment not in (None, "geometry_flow_dense_history", "geometry_flow"):
        raise ValueError(f"Unknown Flow contract: {experiment}")
    if experiment is None:
        temporal.setdefault("use_geometry_history", True)
    contract["temporal"] = temporal
    meta = contract["feature_meta"]
    validate_context_layout(contract["flow"], meta)
    with np.load(path / "preprocess.npz", allow_pickle=False) as f:
        params = dict(f)
    model = make_flow(temporal, meta["feature_dim"], meta["state_dim"], contract["flow"]).to(device).eval()
    for side in SIDES:
        model.flows[side].load_state_dict(torch.load(path / f"{mode}_{side}.pt", map_location=device, weights_only=True), strict=True)
    return model, contract, params, mode
