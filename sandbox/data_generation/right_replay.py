"""Read unnormalized RCS actions from LeRobot parquet without decoding video."""
import json
from pathlib import Path

import numpy as np

from arbim.envs.duobench import RCS_NAMES


class Experts:
    def __init__(self, config):
        import pyarrow.dataset as ds
        root = Path(config["right"]["root"]).expanduser()
        info = json.loads((root / "meta/info.json").read_text())
        feature = info["features"]["action"]
        if feature["shape"] != [16] or tuple(feature.get("names") or ()) != RCS_NAMES:
            raise ValueError("Expected absolute RCS 16D expert actions, left then right, including grippers")
        if info["fps"] != config["frequency"]:
            raise ValueError(f"Wrong expert frame rate: {info['fps']}")
        self.data = ds.dataset(str(root / "data"), format="parquet", exclude_invalid_files=True)
        self.info = info

    def episodes(self):
        return sorted(self.data.to_table(columns=["episode_index"])["episode_index"].unique().to_pylist())

    def read(self, episode, stop=None, *, state=False):
        import pyarrow.dataset as ds
        if type(episode) is not int or episode < 0:
            raise ValueError("Expected nonnegative episode index")
        select = ds.field("episode_index") == episode
        if stop is not None:
            if type(stop) is not int or stop < 0:
                raise ValueError("Invalid inclusive stop frame")
            select = select & (ds.field("frame_index") <= stop)
        columns = ["frame_index", "action"]
        if state:
            spec = self.info["features"]["observation.state"]
            if spec["shape"] != [16] or tuple(spec.get("names") or ()) != RCS_NAMES:
                raise ValueError("Unexpected observation.state layout")
            columns.append("observation.state")
        rows = self.data.to_table(columns=columns, filter=select).sort_by("frame_index")
        frames = rows["frame_index"].to_pylist()
        if not frames or frames != list(range(len(rows))) or (stop is not None and frames[-1] != stop):
            raise ValueError(f"Missing, duplicate or discontinuous frames for episode {episode}, stop={stop}")

        def matrix(key):
            a = np.asarray(rows[key].to_pylist(), dtype=np.float32)
            if a.shape != (len(rows), 16) or not np.isfinite(a).all():
                raise ValueError(f"Invalid expert {key}")
            return a

        actions = matrix("action")
        if not np.any(np.ptp(actions[:, 8:15], axis=0) > 1e-6):
            raise ValueError("No right joint motion in selected prefix")
        if state:
            return actions, matrix("observation.state")
        return actions[:, 8:].copy()


def release_joints(actions, states, frame=None):
    """Use state at the final closed-to-open command, before env.step(action)."""
    if frame is None:
        closed = actions[:, 7] < .5
        edges = np.flatnonzero(closed[:-1] & ~closed[1:]) + 1
        if not len(edges):
            return None, None
        frame = int(edges[-1])
    if type(frame) is not int or not 0 <= frame < len(states):
        raise ValueError("expert_release_frame outside the full episode")
    return frame, states[frame, :7].astype(float)
