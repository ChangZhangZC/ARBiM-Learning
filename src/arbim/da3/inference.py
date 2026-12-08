"""Single-image DA3 adapter, preserving V1 depth inference."""
from pathlib import Path
import tempfile
import numpy as np

def rgb_uint8(image):
    x = np.asarray(image)
    if x.ndim != 3:
        raise ValueError(f"Expected RGB image, got {x.shape}")
    if x.shape[0] == 3 and x.shape[-1] != 3:
        x = np.moveaxis(x, 0, -1)
    if x.shape[-1] != 3:
        raise ValueError(f"Expected HWC RGB, got {x.shape}")
    if x.dtype != np.uint8:
        if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
            raise ValueError("Floating RGB must be finite in [0,1]")
        x = np.rint(x * 255).astype(np.uint8)
    return np.ascontiguousarray(x)

class DepthEstimator:
    def __init__(self, cfg):
        from depth_anything_3.api import DepthAnything3
        self.model = DepthAnything3.from_pretrained(cfg["model"]).to(cfg["device"]).eval()
        self.model.requires_grad_(False)

    def __call__(self, rgb):
        import torch
        from PIL import Image
        # Same single-image path API as experiments/da3; no color map or normalization.
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rgb.png"
            Image.fromarray(rgb_uint8(rgb)).save(path)
            with torch.inference_mode():
                prediction = self.model.inference(image=[str(path)])
        depth = np.asarray(prediction.depth, dtype=np.float32)
        if depth.ndim != 3 or depth.shape[0] != 1 or not np.isfinite(depth).all():
            raise ValueError(f"Invalid DA3 output {depth.shape}")
        return depth[0]
