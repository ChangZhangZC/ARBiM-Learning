"""Merge one or more successful V2 stage directories into a new local LeRobot dataset."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from arbim.envs.duobench import RCS_NAMES, _rgb_frame
from .stage import CAMERA_MAP, DTYPE, LEGACY_DTYPE, SPEC, STATE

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
    if rows.dtype not in (DTYPE, LEGACY_DTYPE) or rows.ndim != 1 or not len(rows):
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
        fields[key] = dict(dtype="video", shape=DTYPE[key].shape, names=["height", "width", "channel"])
    return fields


def verify_output(root, episodes, frames):
    """Check the stream metadata read back by LeRobot after encoding."""
    info = json.loads((root / "meta/info.json").read_text())
    expected = dict(codebase_version="v3.0", robot_type="FR3", fps=30,
                    total_episodes=episodes, total_frames=frames)
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError(f"{key}: expected {value}, got {info.get(key)}")
    for key in CAMERA_MAP:
        feature = info["features"][key]
        if feature["dtype"] != "video" or feature["shape"] != list(DTYPE[key].shape):
            raise ValueError(f"Invalid video specification for {key}: {feature}")
        stream = feature["info"]
        for field, value in {"video.codec": "av1", "video.pix_fmt": "yuv420p",
                             "video.width": 224, "video.height": 224, "video.fps": 30,
                             "video.channels": 3, "has_audio": False}.items():
            if stream.get(field) != value:
                raise ValueError(f"{key} {field}: expected {value}, got {stream.get(field)}")


def convert(paths, output, repo_id, dataset_cls):
    output = output.expanduser().absolute()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / "dataset"
        frames = 0
        fields = features()
        dataset = dataset_cls.create(repo_id=repo_id, root=root, fps=30,
                                     features=fields, robot_type="FR3", use_videos=True,
                                     vcodec="libsvtav1")
        try:
            for index, path in enumerate(paths):
                rows = read_episode(path)
                legacy = rows.dtype == LEGACY_DTYPE
                if legacy:
                    print(f"[legacy] resizing 320x180 to 224x224: {path}")
                for row in rows:
                    frame = {key: row[key].copy() for key in (STATE, "action", *CAMERA_MAP)}
                    if legacy:
                        for key in CAMERA_MAP:
                            frame[key] = _rgb_frame(frame[key], SPEC["camera_shapes"][key], key)
                    frame["task"] = TASK
                    dataset.add_frame(frame)
                dataset.save_episode()
                frames += len(rows)
                print(f"[{index + 1}/{len(paths)}] {path} frames={len(rows)}", flush=True)
        finally:
            dataset.finalize()
        verify_output(root, len(paths), frames)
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
