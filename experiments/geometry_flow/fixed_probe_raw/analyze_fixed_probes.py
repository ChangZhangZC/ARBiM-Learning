"""Raw DA3 fixed-pixel probes: one point per plot, no alignment or normalization."""
import argparse
import csv
from pathlib import Path
import re

import numpy as np
import yaml

from ..common import SIDES, load_config, write_json
from ..reference_points import load_episode, patch_bounds, point_depth
from ..episode_selection import resolve_episode_ids


def validate_probes(config):
    """Accept probe-only YAML, or reuse probes from an existing reference YAML."""
    ref = config.get("reference_points")
    if not isinstance(ref, dict):
        raise ValueError("Expected reference_points mapping")
    size = ref.get("patch_size", 5)
    if type(size) is not int or size < 1 or size % 2 != 1:
        raise ValueError("patch_size must be a positive odd integer")
    result = {"patch_size": size}
    for side in SIDES:
        block = ref.get(side, {})
        if not isinstance(block, dict):
            raise ValueError(f"{side}: expected mapping")
        probes = block.get("probes", {})
        if not isinstance(probes, dict):
            raise ValueError(f"{side}: expected probes mapping")
        for name, uv in probes.items():
            if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError(f"Invalid probe name: {name}")
            if (not isinstance(uv, (list, tuple)) or len(uv) != 2
                    or any(type(v) not in (int, float) or not np.isfinite(v)
                           or not 0 <= v < 1 for v in uv)):
                raise ValueError(f"{side}/{name}: expected [u,v] in [0,1)")
        result[side] = {"probes": {n:list(uv) for n,uv in probes.items()}}
    if not any(result[s]["probes"] for s in SIDES):
        raise ValueError("Select at least one environment probe")
    return result


def read_probe_series(depths, uv, size):
    """Sample a single fixed pixel patch in every cached depth frame."""
    if depths.ndim != 3 or not len(depths):
        raise ValueError("Expected nonempty [T,H,W] depth array")
    patch_bounds(uv, depths.shape[1:], size)
    values = np.full(len(depths), np.nan, dtype=np.float64)
    for i, depth in enumerate(depths):
        try:
            values[i] = point_depth(depth, uv, size)
        except ValueError:
            # Nonfinite patch: retain a gap in the curve, never replace data.
            pass
    return values


def analyze(cfg, ids, references, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref = validate_probes(references)
    ids = list(ids)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected unique nonempty episode IDs")
    out = Path(output).expanduser()
    if out.exists():
        raise FileExistsError(out)
    sides = [s for s in SIDES if ref[s]["probes"]]
    data = {}
    shapes = {}
    for ep in ids:
        meta, time, depths = load_episode(cfg, ep)
        data[ep] = {}
        for side in sides:
            shape = tuple(depths[side].shape[1:])
            if side in shapes and shapes[side] != shape:
                raise ValueError(f"Depth resolution changed: episode {ep}/{side}")
            shapes[side] = shape
            data[ep][side] = (time, {
                n:read_probe_series(depths[side], uv, ref["patch_size"])
                for n,uv in ref[side]["probes"].items()})
        print(f"Read episode {ep}", flush=True)
    out.mkdir(parents=True,exist_ok=False)
    intra, inter = out/"intra_episode", out/"inter_episode"
    intra.mkdir()
    inter.mkdir()
    with (out/"reference_points.yaml").open("x") as f:
        yaml.safe_dump({"reference_points":ref},f,sort_keys=False)

    def finish(fig, ax, title, path, legend=False):
        ax.set(title=title, xlabel="Elapsed task time (s)", ylabel="Raw DA3 relative depth")
        ax.grid(alpha=.25)
        if legend:
            ax.legend(fontsize=8,ncol=max(1,min(4,(len(ids)+9)//10)))
        fig.tight_layout()
        fig.savefig(path,dpi=140)
        plt.close(fig)

    counts={}
    with (out/"point_depth.csv").open("x",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["episode","side","point","frame","time_s","u","v","raw_relative_depth"])
        for ep in ids:
            counts[str(ep)]={}
            for side in sides:
                time,series=data[ep][side]
                counts[str(ep)][side]={}
                for name, values in series.items():
                    uv=ref[side]["probes"][name]
                    counts[str(ep)][side][name]={"frames":len(time),"finite":int(np.isfinite(values).sum())}
                    for i,(t,v) in enumerate(zip(time,values)):
                        writer.writerow([ep,side,name,i,float(t),*uv,float(v) if np.isfinite(v) else ""])
                    fig,ax=plt.subplots(figsize=(10,4.5))
                    ax.plot(time,values,lw=1.4)
                    finish(fig,ax,f"Episode {ep} | {side} | {name}",
                           intra/f"episode_{ep:06d}_{side}_{name}.png")
        for side in sides:
            for name in ref[side]["probes"]:
                fig,ax=plt.subplots(figsize=(11,5))
                colors=plt.get_cmap("turbo")
                for k,ep in enumerate(ids):
                    time,series=data[ep][side]
                    ax.plot(time,series[name],lw=1.15,color=colors(.05+.9*k/max(1,len(ids)-1)),
                            label=f"Ep {ep}")
                finish(fig,ax,f"{side} | {name} | across episodes",
                       inter/f"{side}_{name}.png",legend=True)
    write_json(out/"summary.json",{"method":"raw_fixed_pixel_probes","episodes":ids,
               "patch_size":ref["patch_size"],"depth_shapes":{s:list(v) for s,v in shapes.items()},
               "counts":counts,"note":"Fixed full-image pixels, not tracked physical points. "
               "No normalization, interpolation, temporal smoothing or task-stage alignment."})
    print(f"Saved {out.resolve()}",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="experiments/geometry_flow/config.yaml")
    p.add_argument("--episodes",help='Override expert IDs: "0:40", "[0,2]", or all')
    p.add_argument("--references",required=True)
    p.add_argument("--output",required=True)
    a=p.parse_args()
    cfg=load_config(a.config)
    from lerobot.datasets import LeRobotDatasetMetadata
    root=Path(cfg["data"]["dataset_root"]).expanduser().resolve()
    total=int(LeRobotDatasetMetadata(root.name,root=root).total_episodes)
    selection=a.episodes if a.episodes is not None else cfg["data"]["episode_ids"]
    if isinstance(selection,str) and selection.startswith("["):
        selection=yaml.safe_load(selection)
    analyze(cfg,resolve_episode_ids(selection,total),load_config(a.references),a.output)
