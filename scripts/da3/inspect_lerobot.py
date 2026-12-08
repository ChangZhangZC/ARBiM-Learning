"""Inspect selected LeRobot RGB frames with native DA3 depth visualization."""
import argparse
from pathlib import Path
import numpy as np
import yaml
from PIL import Image
from arbim.da3.inference import DepthEstimator, rgb_uint8
from arbim.da3.visualization import visualize_depth

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/da3/inference.yaml")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text())
    from lerobot.datasets import LeRobotDataset
    root = Path(cfg["dataset_root"]).expanduser().resolve()
    ds = LeRobotDataset(root.name, root=root, episodes=[cfg["episode"]], return_uint8=True)
    estimator = DepthEstimator(cfg["da3"])
    output = Path(cfg["output"])
    output.mkdir(parents=True, exist_ok=False)
    for i in cfg["frames"]:
        if not 0 <= i < len(ds):
            raise IndexError(i)
        rgb = rgb_uint8(ds[i][cfg["camera"]])
        depth = estimator(rgb)
        Image.fromarray(rgb).save(output / f"frame_{i:06d}_rgb.png")
        Image.fromarray(visualize_depth(depth)).save(output / f"frame_{i:06d}_depth.png")
        if cfg.get("npy_save", False):
            np.save(output / f"frame_{i:06d}_depth.npy", depth)
        print(f"[DA3] frame={i} RGB={rgb.shape} depth={depth.shape}", flush=True)

if __name__ == "__main__":
    main()
