"""Stream expert RGB through native DA3/encoder; retain only features in CPU RAM."""
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm
from arbim.da3.inference import DepthEstimator, rgb_uint8
from arbim.geometry_flow.depth_encoder import DepthEncoder
from arbim.geometry_flow.dataset import resolve_episode_ids, split_episodes, expert_stride
from arbim.geometry_flow.features import fit_features

SIDES = ("left", "right")

def open_expert(data, selection=None):
    from lerobot.datasets import LeRobotDatasetMetadata
    if not data.get("dataset_root"):
        raise ValueError("Set data.dataset_root")
    root = Path(data["dataset_root"]).expanduser().resolve()
    meta = LeRobotDatasetMetadata(root.name, root=root)
    ids = resolve_episode_ids(data["episode_ids"] if selection is None else selection, int(meta.total_episodes))
    fps = float(meta.fps)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid dataset FPS")
    return root, meta, ids

def open_episode(root, data, ep):
    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset(root.name, root=root, episodes=[ep], return_uint8=True, video_backend=data.get("video_backend"))
    if not len(ds):
        raise ValueError("Empty episode")
    return ds

def episode_depths(cfg, episode, stride=1, extra_indices=()):
    """Inspection only: sampled raw depths in memory, never used by training."""
    data = cfg["data"]
    root, meta, _ = open_expert(data, [episode])
    ds = open_episode(root, data, episode)
    estimator = DepthEstimator(cfg["da3"])
    if type(stride) is not int or stride < 1 or any(type(i) is not int or not 0 <= i < len(ds) for i in extra_indices):
        raise ValueError("Invalid preview stride or frame index")
    indices = sorted(set(range(0, len(ds), stride)) | {len(ds)-1} | set(extra_indices))
    arrays = {s: [] for s in SIDES}
    for i in indices:
        row = ds[i]
        for s in SIDES:
            arrays[s].append(estimator(rgb_uint8(row[data["cameras"][s]])))
        if i % 50 == 0 or i == indices[-1]:
            print(f"[DEPTH] episode={episode} frame={i+1}/{len(ds)}",flush=True)
    return indices, {s: np.stack(v) for s,v in arrays.items()}, float(meta.fps)

def prepare_geometry(cfg):
    # DA3 reads this setting when its native logger is first imported.
    # Keep warnings/errors visible and allow explicit environment overrides.
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
    data, enc = cfg["data"], cfg["encoder"]
    root, meta, ids = open_expert(data)
    train, val = split_episodes(ids, data["val_ratio"], data["seed"])
    expert_stride(cfg["temporal"], float(meta.fps))
    print(f"[1/5] Dataset: {root} | train={len(train)} val={len(val)} fps={meta.fps}", flush=True)
    print("[2/5] DA3 + frozen ResNet18 feature extraction (CPU RAM only)", flush=True)
    estimator, encoder = DepthEstimator(cfg["da3"]), DepthEncoder(enc["device"])
    bs = enc["batch_size"]
    if type(bs) is not int or bs < 1:
        raise ValueError("encoder.batch_size must be positive")
    episodes, expert = {}, None
    for j, ep in enumerate(ids, 1):
        ds = open_episode(root, data, ep)
        pending, features, states, times, rgb_shapes, depth_shapes = {s: [] for s in SIDES}, {s: [] for s in SIDES}, [], [], {}, {}
        def flush(side):
            if pending[side]:
                x = encoder(np.stack(pending[side]), enc["roi"][side])
                if not np.isfinite(x).all():
                    raise ValueError("Nonfinite encoder features")
                features[side].append(x)
                pending[side].clear()
        for i in tqdm(range(len(ds)), desc=f"Episode {j}/{len(ids)} (id={ep})",
                      unit="frame", dynamic_ncols=True, mininterval=0.5):
            row = ds[i]
            if int(row["episode_index"]) != ep or int(row["frame_index"]) != i:
                raise ValueError("Episode/frame ordering mismatch")
            q = np.asarray(row[data["state_key"]], dtype=np.float32).reshape(-1)
            if not np.isfinite(q).all():
                raise ValueError("Invalid joint state")
            states.append(q.copy())
            times.append(float(row["timestamp"]))
            for s in SIDES:
                rgb = rgb_uint8(row[data["cameras"][s]])
                if list(rgb.shape) != rgb_shapes.setdefault(s, list(rgb.shape)):
                    raise ValueError("RGB resolution changed")
                depth = estimator(rgb)
                if depth.shape != depth_shapes.setdefault(s, depth.shape):
                    raise ValueError("Depth resolution changed")
                pending[s].append(depth)
                if len(pending[s]) == bs:
                    flush(s)
        for s in SIDES:
            flush(s)
        times = np.asarray(times, dtype=np.float64)
        if not np.isfinite(times).all() or not np.allclose(np.diff(times), 1/float(meta.fps), atol=1e-4, rtol=1e-3):
            raise ValueError("Non-uniform expert timestamps")
        contract = {"fps":float(meta.fps), "dataset_root":str(root), "state_key":data["state_key"],
                    "state_names":meta.features[data["state_key"]].get("names"), "camera_keys":data["cameras"],
                    "rgb_shapes":rgb_shapes, "da3_model":cfg["da3"]["model"]}
        if expert is not None and contract != expert:
            raise ValueError("Inconsistent expert metadata")
        expert = contract
        episodes[ep] = {s: np.concatenate(features[s]) for s in SIDES}
        episodes[ep]["joint"] = np.stack(states)
    del estimator, encoder
    print("[3/5] PCA + standardization on train split only", flush=True)
    params = fit_features(episodes, train, enc["feature_dim"], data["seed"])
    result_meta = {"train_ids":train, "val_ids":val, "val_ratio":data["val_ratio"], "expert":expert,
                   "roi":enc["roi"], "feature_dim":enc["feature_dim"], "state_dim":len(params["joint_mean"]),
                   "encoder":"resnet18_IMAGENET1K_V1_pool2x2", "depth_transform":"raw_imagenet_fixed"}
    size = sum(v.nbytes for frames in episodes.values() for v in frames.values())
    print(f"[4/5] RAM dataset ready: {size/1024**2:.1f} MiB (projected features + state)", flush=True)
    return episodes, result_meta, params
