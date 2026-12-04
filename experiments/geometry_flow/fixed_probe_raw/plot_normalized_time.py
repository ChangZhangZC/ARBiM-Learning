"""Plot existing raw probe CSV with normalized elapsed task time (0–100%)."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np


def normalize_time(time):
    """Scale actual elapsed timestamps only; preserve every depth sample."""
    time = np.asarray(time, dtype=np.float64)
    if (time.ndim != 1 or not len(time) or not np.isfinite(time).all()
            or time[0] != 0 or np.any(np.diff(time) <= 0)):
        raise ValueError("Expected strictly increasing elapsed timestamps starting at zero")
    if len(time) == 1:
        return np.zeros_like(time)  # A single-frame episode has no elapsed duration.
    return (time / time[-1]) * 100.0


def load_series(path):
    """Group the existing fixed-probe CSV by side, point and episode."""
    groups = {}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            side, point = row["side"], row["point"]
            if side not in ("left", "right") or not re.fullmatch(r"[A-Za-z0-9_-]+", point):
                raise ValueError(f"Invalid probe identity: {side}/{point}")
            ep, frame = int(row["episode"]), int(row["frame"])
            value = float(row["raw_relative_depth"]) if row["raw_relative_depth"] else np.nan
            groups.setdefault((side, point), {}).setdefault(ep, []).append(
                (frame, float(row["time_s"]), value))
    if not groups:
        raise ValueError("No probe data")
    clocks = {}
    for key, episodes in groups.items():
        for ep, rows in episodes.items():
            arr = np.asarray(sorted(rows, key=lambda r:r[0]), dtype=float)
            if not np.array_equal(arr[:,0], np.arange(len(arr))):
                raise ValueError(f"Missing or duplicate frames: {key}/{ep}")
            time = arr[:,1]
            if ep in clocks and not np.array_equal(time, clocks[ep]):
                raise ValueError(f"Inconsistent episode timestamps: {key}/{ep}")
            clocks[ep] = time
            progress = normalize_time(time)
            values = arr[:,2].copy()
            values[~np.isfinite(values)] = np.nan
            episodes[ep] = (progress, values)
    return groups, clocks


def plot_normalized_time(results, output=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(results).expanduser()
    out = Path(output).expanduser() if output else root/"inter_episode_normalized_time"
    groups, clocks = load_series(root/"point_depth.csv")
    out.mkdir(parents=True, exist_ok=False)
    ids = sorted(clocks)
    colors = plt.get_cmap("turbo")
    palette = {ep:colors(.05+.9*k/max(1,len(ids)-1)) for k,ep in enumerate(ids)}
    for (side, point), episodes in groups.items():
        fig, ax = plt.subplots(figsize=(11,5))
        for ep, (progress, values) in sorted(episodes.items()):
            ax.plot(progress, values, lw=1.15, color=palette[ep], label=f"Ep {ep}",
                    marker="o" if len(progress)==1 else None)
        ax.set(title=f"{side} | {point} | across episodes (normalized time)",
               xlabel="Normalized task time (%)", ylabel="Raw DA3 relative depth",
               xlim=(0,100), xticks=np.arange(0,101,10))
        ax.grid(alpha=.25)
        ax.legend(fontsize=8,ncol=max(1,min(4,(len(episodes)+9)//10)))
        fig.tight_layout()
        fig.savefig(out/f"{side}_{point}.png",dpi=140)
        plt.close(fig)
    with (out/"summary.json").open("x") as f:
        json.dump({"source":str((root/"point_depth.csv").resolve()),
                   "episode_duration_s":{str(ep):float(t[-1]) for ep,t in clocks.items()},
                   "single_frame_episodes":[ep for ep,t in clocks.items() if len(t)==1],
                   "plots":len(groups),
                   "note":"100 * elapsed time / last elapsed timestamp; single-frame episodes at 0%. "
                          "Raw depths unchanged; no interpolation or task-stage alignment."},f,indent=2,allow_nan=False)
        f.write("\n")
    print(f"Saved {len(groups)} plots to {out.resolve()}",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",required=True,help="Existing fixed_probe_raw analysis output directory")
    p.add_argument("--output",help="New output directory (default: results/inter_episode_normalized_time)")
    a = p.parse_args()
    plot_normalized_time(a.results,a.output)
