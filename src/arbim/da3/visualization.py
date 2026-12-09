"""Depth display transforms only; never used for training."""
import numpy as np

def colorize(depth, lo, hi):
    import cv2
    if not np.isfinite(depth).all():
        raise ValueError("Nonfinite depth")
    scaled = np.clip((depth-lo)/max(hi-lo,1e-8),0,1)
    return cv2.applyColorMap(np.rint(scaled*255).astype(np.uint8),cv2.COLORMAP_TURBO)


def visualize_depth(depth):
    from depth_anything_3.utils.visualize import visualize_depth as native
    return native(depth)
