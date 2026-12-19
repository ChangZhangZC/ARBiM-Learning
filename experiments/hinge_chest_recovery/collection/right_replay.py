"""Prepare a reset scene by replaying one RCS LeRobot right-arm action sequence."""
import json
from pathlib import Path

import numpy as np


def load_right_actions(config, frequency):
    import pyarrow.dataset as ds
    from arbim.envs.duobench import RCS_NAMES

    root = Path(config["root"]).expanduser()
    episode = config["episode_index"]
    stop = config.get("stop_frame")
    for name, value in (("episode_index", episode), ("stop_frame", stop)):
        if name == "stop_frame" and value is None:
            continue
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    info = json.loads((root / "meta/info.json").read_text())
    feature = info["features"]["action"]
    if feature["shape"] != [16] or tuple(feature.get("names") or ()) != RCS_NAMES:
        raise ValueError("Expected RCS absolute 16D expert actions, left then right, including grippers")
    if info["fps"] != frequency:
        raise ValueError(f"Expert fps {info['fps']} differs from env frequency {frequency}")
    # Works with one episode per file and multi-episode shards. Never decode video.
    select = ds.field("episode_index") == episode
    if stop is not None:
        select = select & (ds.field("frame_index") <= stop)
    data = ds.dataset(str(root / "data"), format="parquet", exclude_invalid_files=True)
    rows = data.to_table(columns=["frame_index", "action"], filter=select).sort_by("frame_index")
    frames = rows["frame_index"].to_pylist()
    if not frames or frames != list(range(len(rows))) or (stop is not None and frames[-1] != stop):
        raise ValueError(f"Missing, duplicate or discontinuous expert frames for episode {episode}, stop={stop}")
    actions = np.asarray(rows["action"].to_pylist(), dtype=np.float32)
    if actions.shape != (len(rows), 16) or not np.isfinite(actions[:, 8:]).all():
        raise ValueError("Invalid expert right-arm actions")
    right = actions[:, 8:].copy()
    if not np.any(np.ptp(right[:, :7], axis=0) > 1e-6):
        raise ValueError("No right joint motion in selected prefix. Change episode_index or stop_frame.")
    return right


def replay_right(adapter, ctx, actions, video=None):
    """Keep reset left command fixed. Return the actual final observation and last command."""
    for step, right in enumerate(actions, 1):
        command = ctx["last_action"].copy()
        command[8:] = right
        obs, _, terminated, truncated, info = adapter.step(command)
        ctx.update(step=step, observation=obs, last_action=command)
        if video:
            video.frame(adapter.last_raw_observation, step, info.get("stage", "?"), "RIGHT EXPERT")
        if terminated or truncated:
            ctx["reason"] = "right_replay_terminated" if terminated else "right_replay_truncated"
            break
