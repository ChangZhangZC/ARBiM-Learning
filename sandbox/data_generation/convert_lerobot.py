"""Merge one or more successful V2 stage directories into a new local LeRobot dataset."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from arbim.envs.duobench import RCS_NAMES
from .stage import CAMERA_MAP, DTYPE, STATE

TASK = "Open the chest with the right arm and place the black cube inside with the left arm."


def discover(roots):
    paths = {}
    for root in roots:
        root = root.expanduser().resolve(strict=True)
        if not root.is_dir():
            raise NotADirectoryError(root)
        matches = sorted(root.rglob("stage.npy"))
        if not matches:
            raise ValueError(f"No stage.npy under {root}")
        for path in matches:
            path = path.resolve(strict=True)
            paths[path] = None
    return list(paths)


def read_episode(path):
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    if rows.dtype != DTYPE or rows.ndim != 1 or not len(rows):
        raise ValueError(f"Expected a nonempty Hinge Chest collection stage: {path}")
    if not np.all(rows["fps"] == 30):
        raise ValueError(f"Expected 30 Hz: {path}")
    for key in (STATE, "action"):
        if not np.isfinite(rows[key]).all():
            raise ValueError(f"Invalid {key} values: {path}")
    return rows


def features():
    fields = {key: dict(dtype="float32", shape=(16,), names=list(RCS_NAMES))
              for key in (STATE, "action")}
    for key in CAMERA_MAP:
        fields[key] = dict(dtype="image", shape=DTYPE[key].shape, names=["height", "width", "channels"])
    return fields


def convert(paths, output, repo_id, dataset_cls):
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "dataset"
        fields = features()
        dataset = dataset_cls.create(repo_id=repo_id, root=root, fps=30,
                                     features=fields, robot_type="fr3_duo", use_videos=False)
        try:
            for index, path in enumerate(paths):
                rows = read_episode(path)
                for row in rows:
                    frame = {key: row[key].copy() for key in (STATE, "action", *CAMERA_MAP)}
                    frame["task"] = TASK
                    dataset.add_frame(frame)
                dataset.save_episode()
                print(f"[{index + 1}/{len(paths)}] {path} frames={len(rows)}", flush=True)
        finally:
            dataset.finalize()
        root.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repo-id", default="arbim/hinge_chest_v2")
    args = parser.parse_args()
    paths = discover(args.inputs)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    convert(paths, args.output, args.repo_id, LeRobotDataset)
    print(f"[complete] {len(paths)} episodes in {args.output}")


if __name__ == "__main__":
    main()
