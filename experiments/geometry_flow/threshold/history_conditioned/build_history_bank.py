"""Build a joint-history bank from existing NLL CSVs and their raw state cache."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from ..fit_threshold import read_extraction
from .history_matcher import HistoryMatcher


METHOD = "history_conditioned_maximum_envelope"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_model(model_dir, metadata):
    path = Path(model_dir)
    mode = metadata["checkpoint_mode"]
    if mode not in ("best", "last"):
        raise ValueError("Invalid checkpoint mode")
    actual_mode = next((m for m in ("best", "last")
                        if all((path / f"{m}_{s}.pt").is_file()
                               for s in ("left", "right"))), None)
    expected = metadata["checkpoint_sha256"]
    names = {"contract.json", "preprocess.npz", f"{mode}_left.pt", f"{mode}_right.pt"}
    if actual_mode != mode or set(expected) != names:
        raise ValueError("Checkpoint mode or fingerprint list mismatch")
    for name in names:
        if sha256(path / name) != expected[name]:
            raise ValueError(f"Checkpoint hash mismatch: {name}")
    contract = json.loads((path / "contract.json").read_text())
    if contract["temporal"] != metadata["temporal"]:
        raise ValueError("Temporal contract mismatch")
    return contract


def read_histories(folder, csv_path, curve, temporal, fps, mean, std):
    """Recreate the exact causal windows used by extract_nll, never resample."""
    folder = Path(folder)
    q = np.load(folder / "joint_state.npy", allow_pickle=False)
    times = np.load(folder / "timestamp.npy", allow_pickle=False)
    frames = np.load(folder / "frame_index.npy", allow_pickle=False)
    if (q.ndim != 2 or q.shape[1:] != mean.shape or not len(q)
            or not np.isfinite(q).all() or not np.isfinite(fps) or fps <= 0
            or times.shape != (len(q),) or not np.isfinite(times).all()
            or not np.array_equal(frames, np.arange(len(q)))
            or not np.allclose(np.diff(times), 1/fps, atol=1e-4, rtol=1e-3)):
        raise ValueError(f"Invalid state cache or clock: {folder}")
    t, stride = temporal["window_size"], temporal["sampling_stride"]
    expert_stride = stride * fps / temporal["rollout_frequency"]
    if expert_stride < 1 or not np.isclose(expert_stride, round(expert_stride),
                                           atol=1e-6, rtol=0):
        raise ValueError("Expert FPS cannot represent rollout interval exactly")
    expected = list(range(0, len(q), int(round(expert_stride))))
    with Path(csv_path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(expected):
        raise ValueError("NLL and state cache sample count mismatch")
    for chunk, (row, frame) in enumerate(zip(rows, expected)):
        if (int(row["chunk_index"]) != chunk or int(row["env_step"]) != chunk * stride
                or int(row["expert_frame"]) != frame
                or not np.isclose(float(row["time_s"]), chunk * stride /
                                  temporal["rollout_frequency"], atol=1e-8, rtol=1e-8)):
            raise ValueError("NLL and state cache frame grid mismatch")
    states = ((q[expected] - mean) / std).astype(np.float32)
    if not np.isfinite(states).all():
        raise ValueError("Nonfinite normalized state")
    return [(chunk * stride, states[chunk-t+1:chunk+1],
             [curve[chunk*stride][s] for s in ("left", "right")])
            for chunk in range(t-1, len(expected))]


def build(nll_dir, model_dir, output, depth_root=None, min_neighbors=2, radius=None):
    root = Path(nll_dir)
    manifest, curves = read_extraction(root)
    contract = verify_model(model_dir, manifest)
    meta, temporal = contract["feature_meta"], contract["temporal"]
    with np.load(Path(model_dir) / "preprocess.npz", allow_pickle=False) as params:
        mean, std = params["joint_mean"].copy(), params["joint_std"].copy()
    if (mean.shape != (meta["state_dim"],) or std.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(std).all()
            or np.any(std <= 0)):
        raise ValueError("Invalid checkpoint joint normalization")
    depth_root = Path(depth_root or manifest["depth_root"]).expanduser()
    histories, scores, ids, steps = [], [], [], []
    cache_hashes = {}
    for entry in manifest["episodes"]:
        if entry["role"] != "calibration":
            continue
        ep = entry["episode_id"]
        folder = depth_root / f"episode_{ep:06d}"
        source = json.loads((folder / "meta.json").read_text())
        if (source["episode_id"] != ep or source["fps"] != entry["fps"]
                or Path(source["dataset_root"]).resolve() != Path(manifest["calibration_dataset_root"]).resolve()
                or any(source[key] != meta["expert"][key] for key in
                       ("state_key", "state_names", "camera_keys", "rgb_shapes", "da3_model"))):
            raise ValueError(f"Calibration cache metadata mismatch: {ep}")
        path = root / entry["file"]
        windows = read_histories(folder, path, curves["calibration"][ep], temporal,
                                 entry["fps"], mean, std)
        for step, history, score in windows:
            histories.append(history)
            scores.append(score)
            ids.append(ep)
            steps.append(step)
        cache_hashes[str(ep)] = {"nll_csv": sha256(path),
                                 "joint_state": sha256(folder / "joint_state.npy")}
    matcher = HistoryMatcher(histories, scores, ids, steps)
    if type(min_neighbors) is not int or not 1 <= min_neighbors < len(matcher.episodes)-1:
        raise ValueError("Need >= min_neighbors + 2 episodes for leave-one-out validation")
    auto = radius is None
    radius = matcher.calibrate_radius(min_neighbors) if auto else float(radius)
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Invalid radius")
    metadata = {"schema_version": 1, "method": METHOD, "temporal": temporal,
                "state_dim": meta["state_dim"], "min_neighbors": min_neighbors,
                "radius": radius, "radius_mode": "auto" if auto else "fixed",
                "checkpoint_mode": manifest["checkpoint_mode"],
                "checkpoint_sha256": manifest["checkpoint_sha256"],
                "source_manifest_sha256": sha256(root / "summary.json"),
                "calibration_ids": sorted(matcher.episodes),
                "calibration_dataset_root": manifest["calibration_dataset_root"],
                "cache_sha256": cache_hashes, "n_windows": len(ids)}
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as f:
        np.savez_compressed(f, metadata=np.asarray(json.dumps(metadata, allow_nan=False)),
                            histories=matcher.histories, scores=matcher.scores,
                            episode_ids=matcher.episode_ids, env_steps=matcher.env_steps,
                            joint_mean=mean, joint_std=std)
    print(f"Saved {output}; windows={len(ids)}, episodes={len(matcher.episodes)}, "
          f"radius={radius:.6g}, min_neighbors={min_neighbors}", flush=True)
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nll-dir", required=True)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--depth-root", help="Override raw calibration cache location")
    p.add_argument("--output", required=True, help="New bank .npz file")
    p.add_argument("--min-neighbors", type=int, default=2)
    p.add_argument("--radius", type=float, help="Optional fixed RMS distance in normalized joint space")
    a = p.parse_args()
    build(a.nll_dir, a.model_dir, a.output, a.depth_root, a.min_neighbors, a.radius)


if __name__ == "__main__":
    main()
