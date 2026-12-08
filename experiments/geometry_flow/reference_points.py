"""Read-only cached depth and manually selected full-image reference patches."""
from pathlib import Path
import numpy as np
from .common import SIDES, read_json, rgb_uint8


def load_episode(cfg, episode):
    root = Path(cfg["data"]["depth_root"]).expanduser() / f"episode_{episode:06d}"
    meta = read_json(root / "meta.json")
    n = meta["frames"]
    if meta["episode_id"] != episode or type(n) is not int or n < 1:
        raise ValueError(f"Invalid episode metadata: {root}")
    if (meta["dataset_root"] != str(Path(cfg["data"]["dataset_root"]).expanduser().resolve())
            or meta["camera_keys"] != cfg["data"]["cameras"]
            or meta["da3_model"] != cfg["da3"]["model"]):
        raise ValueError(f"Depth cache contract mismatch: {root}")
    fps = float(meta["fps"])
    t = np.load(root / "timestamp.npy", mmap_mode="r")
    frames = np.load(root / "frame_index.npy", mmap_mode="r")
    if (not np.isfinite(fps) or fps <= 0 or t.shape != (n,)
            or not np.isfinite(t).all() or not np.array_equal(frames, np.arange(n))
            or not np.allclose(np.diff(t), 1/fps, atol=1e-4, rtol=1e-3)):
        raise ValueError(f"Invalid frame/timestamp contract: {root}")
    depths = {}
    for side in SIDES:
        x = np.load(root / f"depth_{side}.npy", mmap_mode="r")
        if x.ndim != 3 or x.shape[0] != n or min(x.shape[1:]) < 1 or x.dtype != np.float32:
            raise ValueError(f"Invalid {side} depth: {root}")
        depths[side] = x
    return meta, np.asarray(t, dtype=np.float64) - float(t[0]), depths


def open_rgb(cfg, episode):
    from lerobot.datasets import LeRobotDataset
    root = Path(cfg["data"]["dataset_root"]).expanduser().resolve()
    return LeRobotDataset(root.name, root=root, episodes=[episode],
                          return_uint8=True, video_backend=cfg["data"].get("video_backend"))


def rgb_frame(dataset, meta, side, index):
    if len(dataset) != meta["frames"]:
        raise ValueError("RGB/depth episode length mismatch")
    row = dataset[index]
    if int(row["episode_index"]) != meta["episode_id"] or int(row["frame_index"]) != index:
        raise ValueError("RGB/depth frame index mismatch")
    rgb = rgb_uint8(row[meta["camera_keys"][side]])
    if list(rgb.shape) != meta["rgb_shapes"][side]:
        raise ValueError("RGB/depth metadata image shape mismatch")
    return rgb


def validate_reference(config):
    if not isinstance(config, dict) or not isinstance(config.get("reference_points"), dict):
        raise ValueError("Expected reference_points mapping")
    ref = config["reference_points"]
    size = ref.get("patch_size")
    if type(size) is not int or size < 1 or size % 2 != 1:
        raise ValueError("patch_size must be a positive odd integer")
    for side in SIDES:
        block = ref.get(side)
        if not isinstance(block, dict) or not block.get("anchors"):
            raise ValueError(f"{side}: at least one anchor is required")
        names = set()
        for role in ("anchors", "checks", "probes"):
            points = block.get(role, {})
            if not isinstance(points, dict):
                raise ValueError(f"{side}/{role}: expected mapping")
            for name, uv in points.items():
                if (not isinstance(name, str) or not name or name in names
                        or not all(c.isalnum() or c in "_-" for c in name)):
                    raise ValueError(f"{side}: invalid or duplicate point name {name}")
                names.add(name)
                if (not isinstance(uv, (list, tuple)) or len(uv) != 2
                        or any(type(v) not in (int, float) or not np.isfinite(v)
                               or not 0 <= v < 1 for v in uv)):
                    raise ValueError(f"{side}/{name}: expected normalized [u,v] in [0,1)")
    return ref


def points_for(ref, side):
    return [(role, name, uv) for role in ("anchors", "checks", "probes")
            for name, uv in ref[side].get(role, {}).items()]


def patch_bounds(uv, shape, size):
    h, w = shape
    x, y = int(uv[0]*w), int(uv[1]*h)
    r = size // 2
    if not (r <= x < w-r and r <= y < h-r):
        raise ValueError(f"Point {uv} too close to image boundary for {size}x{size} patch")
    return x-r, y-r, x+r+1, y+r+1


def point_depth(depth, uv, size):
    x1, y1, x2, y2 = patch_bounds(uv, depth.shape, size)
    patch = depth[y1:y2, x1:x2]
    if not np.isfinite(patch).all():
        raise ValueError("Nonfinite reference patch")
    return float(np.median(patch))


def draw_points(image, points, size, *, depth_shape, values=None):
    """Overlay normalized full-frame coordinates (OpenCV BGR image)."""
    import cv2
    vis = image.copy()
    h, w = vis.shape[:2]
    dh, dw = depth_shape
    colors = {"anchors": (0, 220, 255), "checks": (255, 220, 0), "probes": (30, 60, 255)}
    for role, name, uv in points:
        x1, y1, x2, y2 = patch_bounds(uv, depth_shape, size)
        a, b = int(x1*w/dw), int(y1*h/dh)
        c, d = max(a+1, int(np.ceil(x2*w/dw))), max(b+1, int(np.ceil(y2*h/dh)))
        color = colors[role]
        cv2.rectangle(vis, (a,b), (min(w-1,c-1),min(h-1,d-1)), color, 1)
        x, y = int(uv[0]*w), int(uv[1]*h)
        label = name if values is None else f"{name}:{values[name]:.3g}"
        cv2.putText(vis, label, (min(max(0,x+4),max(0,w-105)),max(12,y-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, (0,0,0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (min(max(0,x+4),max(0,w-105)),max(12,y-6)),
                    cv2.FONT_HERSHEY_SIMPLEX, .42, color, 1, cv2.LINE_AA)
    return vis


def aligned_coefficients(raw, canonical, mode, min_gap=1e-3):
    """Map raw anchor depths into a fixed relative reference, not metric depth.

    Single anchor uses the first selected anchor. Two anchors use the extremes
    of the canonical anchor range. Multi-anchor uses Huber IRLS (positive slope).
    Invalid/ill-conditioned fits raise; the caller must not silently substitute.
    """
    x = np.asarray(raw, dtype=np.float64)
    y = np.asarray(canonical, dtype=np.float64)
    if (x.ndim != 1 or x.shape != y.shape or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or not np.isfinite(min_gap) or min_gap <= 0):
        raise ValueError("Invalid anchor values or minimum gap")
    if mode == "shift":
        a, b = 1., y[0]-x[0]
    elif mode == "scale":
        if abs(x[0]) <= min_gap*max(np.max(np.abs(x)), np.max(np.abs(y)), 1e-12):
            raise ValueError("Single anchor near zero")
        a, b = y[0]/x[0], 0.
    elif mode in ("two", "affine"):
        if len(x) < (2 if mode == "two" else 3):
            raise ValueError("Insufficient fitting anchors")
        if (np.ptp(x) <= min_gap*max(np.max(np.abs(x)),1e-12)
                or np.ptp(y) <= min_gap*max(np.max(np.abs(y)),1e-12)):
            raise ValueError("Anchor depths too similar")
        lo, hi = int(np.argmin(y)), int(np.argmax(y))
        if mode == "two":
            gap = x[hi]-x[lo]
            if gap <= min_gap*max(np.max(np.abs(x)),1e-12):
                raise ValueError("Two-anchor gap too small or reversed")
            a = (y[hi]-y[lo])/gap
            b = y[lo]-a*x[lo]
        else:
            # Scale centered predictor for numerical conditioning.
            center, span = float(np.mean(x)), float(np.ptp(x))
            design = np.column_stack(((x-center)/span, np.ones(len(x))))
            weights = np.ones(len(x))
            for _ in range(15):
                w = np.sqrt(weights)
                coeff, _, rank, _ = np.linalg.lstsq(design*w[:,None], y*w, rcond=None)
                if rank != 2:
                    raise ValueError("Rank-deficient affine fit")
                residual = design @ coeff-y
                # Fixed relative Huber transition; no frame/global depth normalization.
                cutoff = max(.05*np.ptp(y), 1e-12)
                weights = np.minimum(1., cutoff/np.maximum(np.abs(residual),1e-12))
            a = coeff[0]/span
            b = coeff[1]-a*center
    else:
        raise ValueError(f"Unknown normalization mode: {mode}")
    if not np.isfinite([a,b]).all() or a <= 0:
        raise ValueError("Nonpositive or nonfinite alignment slope")
    return float(a), float(b)
