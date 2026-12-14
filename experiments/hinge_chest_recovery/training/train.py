"""Thin entry point to the unchanged ARBiM native DP-2D trainer."""
import argparse
from pathlib import Path
import yaml
from .dataset import STATE_NAMES, CAMERAS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="experiments/hinge_chest_recovery/training/config.yaml")
    p.add_argument("--dataset")
    p.add_argument("--state", choices=tuple(STATE_NAMES))
    p.add_argument("--cameras", nargs="+", choices=CAMERAS)
    p.add_argument("--resume")
    p.add_argument("--stop-after", type=int)
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.resume and any(x is not None for x in (args.dataset, args.state, args.cameras)):
        p.error("Do not change dataset or inputs on resume")
    if args.resume:
        path = Path(args.resume)
        run_dir = path.parent.parent if path.is_file() else path
        cfg = yaml.safe_load((run_dir/"config_resolved.yaml").read_text())
    data = cfg["dataset"]
    if args.dataset:
        data["root"] = args.dataset
    if args.state:
        data["state_key"] = args.state
    if args.cameras:
        data["camera_keys"] = args.cameras
    if data["state_key"] not in STATE_NAMES or data.get("action_key") != "action":
        p.error("Use exported recovery state/action keys")
    cameras = data["camera_keys"]
    if not cameras or len(set(cameras)) != len(cameras) or not set(cameras) <= set(CAMERAS):
        p.error("Select unique recovery camera keys")
    from arbim.data.lerobot_adapter import infer_dataset_spec
    from lerobot.datasets import LeRobotDatasetMetadata
    meta = LeRobotDatasetMetadata(data["repo_id"], root=data["root"])
    spec = infer_dataset_spec(meta, state_key=data["state_key"], action_key="action", camera_keys=cameras)
    from .dataset import NAMES
    if spec["action_dim"] != 8 or tuple(spec["action_names"]) != NAMES[:8] or tuple(spec["state_names"]) != STATE_NAMES[data["state_key"]]:
        p.error("Recovery dataset has incompatible semantics")
    from arbim.training.train_rl100_dp2d import run
    run(cfg, resume=args.resume, stop_after=args.stop_after)


if __name__ == "__main__":
    main()
