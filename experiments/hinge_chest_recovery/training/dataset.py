"""Export trusted recovery stage files to native LeRobot; no training modifications."""
import argparse
import json
from pathlib import Path
import numpy as np

CAMERAS = tuple("observation.images." + name for name in ("head", "left_wrist", "right_wrist"))
STATE = "observation.state"
NAMES = tuple(f"{side}_joint_{i}" if i < 7 else f"{side}_gripper"
              for side in ("left", "right") for i in range(8))
ANCHOR_NAMES = tuple(f"left_anchor_joint_{i}" for i in range(7))
STATE_NAMES = {
    "observation.state_left": NAMES[:8],
    "observation.state_both": NAMES,
    "observation.state_left_anchor": NAMES[:8] + ANCHOR_NAMES,
    "observation.state_both_anchor": NAMES + ANCHOR_NAMES,
}


def state_view(state, anchor, key):
    state, anchor = np.asarray(state, np.float32), np.asarray(anchor, np.float32)
    if state.shape != (16,) or anchor.shape != (7,) or not np.isfinite(state).all() or not np.isfinite(anchor).all():
        raise ValueError("Expected finite 16D state and 7D anchor")
    if key not in STATE_NAMES:
        raise ValueError(f"Unsupported recovery state key: {key}")
    value = state[:8] if key.startswith("observation.state_left") else state
    return np.concatenate((value, anchor)) if key.endswith("_anchor") else value.copy()


def read_stage(path):
    # Object-dictionary NPY is pickle-backed. Only load your own trusted files.
    stage = np.load(path, allow_pickle=True).item()
    if stage.get("format_version") != 1 or stage.get("task") != "hinge_chest":
        raise ValueError(f"Unsupported stage format: {path}")
    fps = stage["fps"]
    if not np.isfinite(fps) or fps <= 0 or int(fps) != fps:
        raise ValueError("LeRobot requires positive integral FPS")
    return stage


def validate_episode(ep):
    obs, act = ep["observations"], np.asarray(ep["actions"])
    n = len(act)
    if act.shape != (n, 16) or not np.isfinite(act).all():
        raise ValueError("Expected finite actions [T,16]")
    state = np.asarray(obs[STATE])
    if state.shape != (n+1, 16) or not np.isfinite(state).all():
        raise ValueError("Expected finite states [T+1,16]")
    anchor = np.asarray(ep["metadata"]["anchor_left_joints"])
    if anchor.shape != (7,) or not np.isfinite(anchor).all() or not np.allclose(anchor, state[0,:7], atol=1e-5):
        raise ValueError("Invalid or inconsistent recovery anchor")
    hold = np.asarray(ep["metadata"]["right_hold_action"])
    if hold.shape != (8,) or not np.isfinite(hold).all() or not np.allclose(act[:,8:], hold, atol=1e-5):
        raise ValueError("Right hold commands changed within recovery")
    shapes = {}
    for k in CAMERAS:
        rgb = np.asarray(obs[k])
        if rgb.dtype != np.uint8 or rgb.ndim != 4 or rgb.shape[0] != n+1 or rgb.shape[-1] != 3:
            raise ValueError(f"Invalid RGB sequence: {k}")
        shapes[k] = tuple(rgb.shape[1:])
    return n, shapes


def export(paths, root, repo_id, min_steps=4, use_videos=True):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    root = Path(root)
    paths = [Path(p).resolve() for p in paths]
    if len(set(paths)) != len(paths) or root.exists() or min_steps < 1:
        raise ValueError("Use unique stage files, new output root and positive min_steps")
    # Preflight before creating dataset; at most one stage file in RAM.
    selected, shapes, fps = [], None, None
    protocol = None
    for path in paths:
        stage = read_stage(path)
        if fps is None:
            fps = int(stage["fps"])
        if int(stage["fps"]) != fps:
            raise ValueError("Mixed source FPS")
        for index, ep in enumerate(stage["episodes"]):
            if ep["metadata"].get("recovery_success") is not True:
                continue
            n, current_shapes = validate_episode(ep)
            if n < min_steps:
                continue
            meta = ep["metadata"]
            current = (meta.get("skill", "anchor"), meta.get("p0"))
            if protocol is not None and protocol != current:
                raise ValueError("Mixed recovery skills or different P0 calibrations")
            protocol = current
            if shapes is None:
                shapes = current_shapes
            if shapes != current_shapes:
                raise ValueError("Mixed source camera resolutions")
            selected.append((str(path), index, n))
        del stage
    if not selected:
        raise ValueError("No successful recovery episodes with sufficient actions")
    features = {key: {"dtype": "float32", "shape": (len(names),), "names": list(names)}
                for key, names in STATE_NAMES.items()}
    features["action"] = {"dtype": "float32", "shape": (8,), "names": list(NAMES[:8])}
    for key, shape in shapes.items():
        features[key] = {"dtype": "video" if use_videos else "image",
                         "shape": shape, "names": ["height", "width", "channels"]}
    ds = LeRobotDataset.create(repo_id=repo_id, root=root, fps=fps,
        robot_type="fr3_duo", features=features, use_videos=use_videos)
    provenance = []
    try:
        for path in paths:
            stage = read_stage(path)
            for source, index, n in selected:
                if source != str(path):
                    continue
                ep = stage["episodes"][index]
                obs, actions = ep["observations"], ep["actions"]
                anchor = ep["metadata"]["anchor_left_joints"]
                for t in range(n):
                    frame = {k: np.ascontiguousarray(obs[k][t]) for k in CAMERAS}
                    frame.update({k: state_view(obs[STATE][t], anchor, k) for k in STATE_NAMES})
                    frame["action"] = np.asarray(actions[t,:8], np.float32).copy()
                    frame["task"] = ("grasp the object with the left arm, lift and return to P0"
                                     if protocol[0] == "p0_grasp_return" else
                                     "grasp the object with the left arm and lift slightly"
                                     if protocol[0] == "p0_grasp_lift" else
                                     "recover left grasp and return to the failure anchor")
                    ds.add_frame(frame)
                ds.save_episode()
                provenance.append({"source": source, "episode_index": index, "frames": n,
                                   "seed": ep["metadata"].get("seed")})
            del stage
    finally:
        ds.finalize()
    (root/"recovery_sources.json").write_text(json.dumps(provenance, indent=2))
    print(f"[EXPORT] episodes={len(provenance)} root={root}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", nargs="+", required=True)
    p.add_argument("--output", default="outputs/recovery/hinge_chest/lerobot_left")
    p.add_argument("--repo-id", default="arbim/hinge_chest_recovery_left")
    p.add_argument("--min-steps", type=int, default=4)
    p.add_argument("--images", action="store_true", help="Store images instead of videos")
    a = p.parse_args()
    export(a.stage, a.output, a.repo_id, a.min_steps, not a.images)


if __name__ == "__main__":
    main()
