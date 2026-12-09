"""Extract checkpoint-aligned expert NLL curves without fitting any parameters."""
import argparse
import csv
import hashlib
from pathlib import Path
import shutil
import tempfile

import numpy as np
import torch

from ..common import SIDES, read_json, write_json
from ..conditional_flow import BimanualFlow
from ..dataset import expert_stride
from ..depth_encoder import DepthEncoder
from ..detector import WindowHistory, resolve_checkpoint_mode
from ..extract_features import project
from ..episode_selection import resolve_episode_ids


FIELDS = ("chunk_index", "env_step", "expert_frame", "time_s", "ready",
          "left_nll", "right_nll")


def load_params(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def validate_reference(root, meta, params):
    if read_json(root / "meta.json") != meta:
        raise ValueError("Reference feature metadata differs from checkpoint")
    cached = load_params(root / "preprocess.npz")
    if cached.keys() != params.keys() or any(
            not np.array_equal(cached[k], params[k]) for k in params):
        raise ValueError("Reference preprocessing differs from checkpoint")


def validate_calibration(meta, expected, ep, excluded):
    if meta["episode_id"] != ep:
        raise ValueError("Calibration episode ID mismatch")
    for key in ("state_key", "state_names", "camera_keys", "rgb_shapes", "da3_model"):
        if meta[key] != expected[key]:
            raise ValueError(f"Calibration metadata mismatch: {key}")
    if (Path(meta["dataset_root"]).resolve() == Path(expected["dataset_root"]).resolve()
            and ep in excluded):
        raise ValueError(f"Calibration episode {ep} overlaps train/validation")


def sample_indices(folder, fps, temporal, length):
    if not np.isfinite(fps) or fps <= 0 or length < 1:
        raise ValueError("Invalid episode length/FPS")
    stride = expert_stride(temporal, fps)
    times = np.load(folder / "timestamp.npy", allow_pickle=False)
    frames = np.load(folder / "frame_index.npy", allow_pickle=False)
    if (times.shape != (length,) or not np.isfinite(times).all()
            or not np.array_equal(frames, np.arange(length))
            or not np.allclose(np.diff(times), 1 / fps, atol=1e-4, rtol=1e-3)):
        raise ValueError(f"Invalid expert frame clock: {folder}")
    return range(0, length, stride)


@torch.inference_mode()
def score_episode(folder, fps, temporal, meta, params, model, device, encoder=None):
    """Use the runtime history and chunk clock, not the training window stride.

    encoder=None reads already projected reference features; otherwise
    raw depth frames are projected with the checkpoint's frozen parameters.
    """
    q = np.load(folder / "joint_state.npy", mmap_mode="r", allow_pickle=False)
    if q.ndim != 2 or q.shape[1] != meta["state_dim"] or not np.isfinite(q).all():
        raise ValueError(f"Invalid joint state: {folder}")
    indices = sample_indices(folder, fps, temporal, len(q))
    arrays = {}
    for side in SIDES:
        key = "geometry" if encoder is None else "depth"
        x = np.load(folder / f"{key}_{side}.npy", mmap_mode="r", allow_pickle=False)
        if encoder is None:
            valid = x.shape == (len(q), meta["feature_dim"])
        else:
            valid = x.ndim == 3 and len(x) == len(q) and x.dtype == np.float32
        if not valid:
            raise ValueError(f"Invalid {key} array: {folder}/{side}")
        arrays[side] = x
    history = WindowHistory(temporal["window_size"], temporal["sampling_stride"])
    rows = []
    for chunk, frame in enumerate(indices):
        step = chunk * temporal["sampling_stride"]
        features = {}
        for side in SIDES:
            x = arrays[side][frame]
            if not np.isfinite(x).all():
                raise ValueError(f"Nonfinite {side} input: {folder}/{frame}")
            features[side] = (np.asarray(x, dtype=np.float32) if encoder is None
                              else project(encoder(x, meta["roi"][side]), params, side)[0])
            if (features[side].shape != (meta["feature_dim"],)
                    or not np.isfinite(features[side]).all()):
                raise ValueError("Invalid projected feature")
        state = ((q[frame] - params["joint_mean"]) / params["joint_std"]).astype(np.float32)
        if state.shape != (meta["state_dim"],) or not np.isfinite(state).all():
            raise ValueError("Invalid standardized state")
        window = history.append(step, features["left"], features["right"], state)
        row = dict(chunk_index=chunk, env_step=step, expert_frame=frame,
                   time_s=step / temporal["rollout_frequency"], ready=window is not None,
                   left_nll=None, right_nll=None)
        if window is not None:
            scores = model.scores(*(torch.as_tensor(x, device=device) for x in window))
            for side in SIDES:
                score = float(scores[side].item())
                if not np.isfinite(score):
                    raise ValueError(f"Nonfinite {side} NLL: {folder}/{frame}")
                row[f"{side}_nll"] = score
        rows.append(row)
    if not any(row["ready"] for row in rows):
        raise ValueError(f"No complete NLL history: {folder}")
    return rows


def extract(model_dir, feature_root, depth_root, calibration_ids, output, device):
    model_dir, feature_root, depth_root, output = (
        Path(p).expanduser().resolve() for p in
        (model_dir, feature_root, depth_root, output))
    if output.exists():
        raise FileExistsError(output)
    contract = read_json(model_dir / "contract.json")
    meta, temporal = contract["feature_meta"], contract["temporal"]
    expert = meta["expert"]
    params = load_params(model_dir / "preprocess.npz")
    validate_reference(feature_root, meta, params)
    train_ids, val_ids = meta["train_ids"], meta["val_ids"]
    excluded = set(train_ids + val_ids)
    if not train_ids or len(excluded) != len(train_ids) + len(val_ids):
        raise ValueError("Invalid reference split")
    if not calibration_ids or len(set(calibration_ids)) != len(calibration_ids):
        raise ValueError("Explicit, unique calibration IDs required")
    calibration = {}
    for ep in calibration_ids:
        folder = depth_root / f"episode_{ep:06d}"
        ep_meta = read_json(folder / "meta.json")
        validate_calibration(ep_meta, expert, ep, excluded)
        if np.load(folder / "joint_state.npy", mmap_mode="r").shape[0] != ep_meta["frames"]:
            raise ValueError(f"Calibration frame count mismatch: {folder}")
        calibration[ep] = ep_meta
    if len({str(Path(m["dataset_root"]).resolve()) for m in calibration.values()}) != 1:
        raise ValueError("Calibration episodes must come from one dataset")
    mode = resolve_checkpoint_mode(model_dir)
    model = BimanualFlow(temporal["window_size"], meta["feature_dim"],
                         meta["state_dim"], contract["flow"]).to(device).eval()
    filenames = ["contract.json", "preprocess.npz", *(f"{mode}_{s}.pt" for s in SIDES)]
    hashes = {}
    for name in filenames:
        with (model_dir / name).open("rb") as f:
            hashes[name] = hashlib.file_digest(f, "sha256").hexdigest()
    for side in SIDES:
        model.flows[side].load_state_dict(torch.load(
            model_dir / f"{mode}_{side}.pt", map_location=device, weights_only=True))
    model.requires_grad_(False)
    encoder = DepthEncoder(device)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=".nll-", dir=output.parent))
    try:
        summary = {"schema_version": 1, "model_dir": str(model_dir), "checkpoint_mode": mode,
                   "checkpoint_sha256": hashes, "temporal": temporal,
                   "feature_root": str(feature_root), "depth_root": str(depth_root),
                   "reference_dataset_root": expert["dataset_root"],
                   "calibration_dataset_root": next(iter(calibration.values()))["dataset_root"],
                   "reference_ids": train_ids, "calibration_ids": calibration_ids,
                   "episodes": []}
        for role, ids, root in (("reference", train_ids, feature_root),
                                ("calibration", calibration_ids, depth_root)):
            (temp / role).mkdir()
            for ep in ids:
                folder = root / f"episode_{ep:06d}"
                fps = expert["fps"] if role == "reference" else calibration[ep]["fps"]
                rows = score_episode(folder, fps, temporal, meta, params, model, device,
                                     encoder if role == "calibration" else None)
                name = f"{role}/episode_{ep:06d}.csv"
                with (temp / name).open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=FIELDS)
                    writer.writeheader()
                    writer.writerows(rows)
                summary["episodes"].append(dict(role=role, episode_id=ep, file=name,
                    fps=fps, samples=len(rows), ready_samples=sum(r["ready"] for r in rows),
                    last_env_step=rows[-1]["env_step"]))
                print(f"{role} episode={ep} samples={len(rows)}", flush=True)
        write_json(temp / "summary.json", summary)
        if output.exists():
            raise FileExistsError(output)
        temp.rename(output)
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    print(f"Saved {output}", flush=True)


def main():
    import yaml
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir", required=True)
    p.add_argument("--feature-root", required=True)
    p.add_argument("--depth-root", required=True, help="Raw depth cache of successful calibration episodes")
    p.add_argument("--calibration-ids", required=True, help='Explicit YAML list or half-open range, e.g. "100:110"')
    p.add_argument("--output", required=True)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    selection = yaml.safe_load(a.calibration_ids)
    # Resolve against cached IDs, not an assumed contiguous dataset size.
    root = Path(a.depth_root).expanduser()
    ids = [int(p.name.split("_")[1]) for p in root.glob("episode_*")
           if p.is_dir() and p.name.split("_")[-1].isdigit()
           and len(p.name.split("_")) == 2]
    if not ids or selection == "all":
        raise ValueError("Explicit calibration selection and existing raw depth cache required")
    selected = resolve_episode_ids(selection, max(ids) + 1)
    if not set(selected).issubset(ids):
        raise ValueError("Missing selected calibration cache episodes")
    extract(a.model_dir, a.feature_root, a.depth_root, selected, a.output, a.device)


if __name__ == "__main__":
    main()
