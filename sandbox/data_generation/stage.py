"""One successful episode per structured NPY. No pickle or video."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from arbim.envs.duobench import CAMERAS, RCS_NAMES, to_dataset_observation

STATE = "observation.state"
CAMERA_MAP = {f"observation.images.{arm}": arm for arm in CAMERAS}
IMAGE_SHAPE = (224, 224, 3)
SPEC = dict(state_key=STATE, state_dim=16, action_dim=16, state_shape=(16,), action_shape=(16,),
            state_names=RCS_NAMES, action_names=RCS_NAMES, camera_keys=tuple(CAMERA_MAP),
            camera_shapes={key: (3, *IMAGE_SHAPE[:2]) for key in CAMERA_MAP})


def stage_dtype(shape):
    return np.dtype([(STATE, "f4", (16,)), ("action", "f4", (16,)),
                     *[(key, "u1", shape) for key in CAMERA_MAP],
                     ("fps", "i4"), ("seed", "i8"), ("expert_episode", "i8")])


DTYPE = stage_dtype(IMAGE_SHAPE)
LEGACY_DTYPE = stage_dtype((180, 320, 3))


class Episode:
    def __init__(self, cfg):
        self.meta = (cfg["frequency"], cfg["seed"], cfg["right"]["episode_index"])
        self.frames = []

    def append(self, obs, command):
        # Take ownership now: RCS can reuse its buffers during step().
        sample = to_dataset_observation(obs, SPEC, CAMERA_MAP, binarize_state_gripper=True)
        action = np.concatenate([command[arm][key] for arm in ("left", "right")
                                 for key in ("joints", "gripper")])
        row = np.empty(1, dtype=DTYPE)
        for key, value in sample.items():
            row[key][0] = value
        row["action"][0] = action
        row["fps"], row["seed"], row["expert_episode"] = self.meta
        self.frames.append(row)

    def save(self, root: Path, index: int):
        # Only called after successful release. Publish one complete directory.
        target = root / f"episode_{index:06d}"
        with TemporaryDirectory(dir=root) as tmp:
            path = Path(tmp) / "stage.npy"
            with path.open("wb") as out:
                np.lib.format.write_array_header_1_0(out, dict(
                    descr=DTYPE.descr, fortran_order=False, shape=(len(self.frames),)))
                for row in self.frames:
                    out.write(row.data)
            os.rename(tmp, target)
        return target
