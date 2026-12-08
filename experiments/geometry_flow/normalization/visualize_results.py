"""Probe-first visualization of existing dual-anchor CSV results, without DA3 or Flow."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import re

import numpy as np


def number(value):
    return float(value) if value not in ("", None) else np.nan


def episode_ids(spec, available):
    if spec is None or spec == "all":
        return sorted(available)
    selected = set()
    for part in spec.split(","):
        if ":" in part:
            lo, hi = map(int, part.split(":"))
            selected.update(range(lo, hi))
        else:
            selected.add(int(part))
    if not selected or not selected.issubset(available):
        raise ValueError(f"Unknown/empty episode selection: {spec}")
    return sorted(selected)


def load_results(root):
    root = Path(root)
    with (root / "summary.json").open() as f:
        summary = json.load(f)
    data = {}
    with (root / "point_depth.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (int(r["episode"]), r["side"])
            name = r["point"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                raise ValueError(f"Unsafe point name: {name}")
            if key[1] not in ("left", "right"):
                raise ValueError(f"Unexpected side: {key[1]}")
            item = data.setdefault(key, {})
            point = item.setdefault(name, {"role": r["role"], "rows": []})
            if point["role"] != r["role"]:
                raise ValueError("Inconsistent point role")
            if r["valid"] not in ("True", "False"):
                raise ValueError("Unexpected valid flag")
            point["rows"].append((int(r["frame"]), float(r["time_s"]),
                                  number(r["raw"]), number(r["normalized"]),
                                  r["valid"] == "True"))
    diagnostics = {}
    with (root / "anchor_validity" / "frames.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            key = (int(r["episode"]), r["side"])
            diagnostics.setdefault(key, []).append((int(r["frame"]), float(r["time_s"]),
                                                   number(r["gap"]), number(r["scale"])))
    for key, item in data.items():
        for name, point in item.items():
            arr = np.asarray(sorted(point.pop("rows")), dtype=float)
            if not np.array_equal(arr[:, 0], np.arange(len(arr))) or not np.isfinite(arr[:, 1]).all():
                raise ValueError(f"Missing/duplicate frames: {key}/{name}")
            point.update(frame=arr[:, 0], time=arr[:, 1], raw=arr[:, 2],
                         normalized=arr[:, 3], valid=arr[:, 4].astype(bool))
            point["normalized"][~point["valid"]] = np.nan
        first = next(iter(item.values()))
        for point in item.values():
            if not np.array_equal(point["time"], first["time"]) or not np.array_equal(point["valid"], first["valid"]):
                raise ValueError(f"Point frame/validity mismatch: {key}")
        diag = np.asarray(sorted(diagnostics[key]), dtype=float)
        if not np.array_equal(diag[:, :2], np.column_stack((first["frame"], first["time"]))):
            raise ValueError(f"Diagnostics frame mismatch: {key}")
        diagnostics[key] = diag
    if not data:
        raise ValueError("No point data")
    return summary, data, diagnostics


def series(item, names, reference_gap):
    """Return raw and aligned in anchor units for temporal/spatial delta plots."""
    p = item[names[0]]
    if len(names) == 1:
        # Temporal change relative to the first frame; no invented baseline.
        raw = (p["raw"] - p["raw"][0]) / reference_gap
        norm = p["normalized"] - p["normalized"][0]
    else:
        q = item[names[1]]
        raw = (q["raw"] - p["raw"]) / reference_gap
        norm = q["normalized"] - p["normalized"]
    return p["time"], raw, norm


def robust_limits(arrays):
    chunks = [np.asarray(a)[np.isfinite(a)] for a in arrays]
    v = np.concatenate(chunks) if chunks else np.array([])
    if not len(v):
        return None
    lo, hi = np.percentile(v, [1, 99])
    pad = max((hi-lo)*.08, abs(lo)*.01, abs(hi)*.01, 1e-8)
    return lo-pad, hi+pad


def curves(ax, t, raw, norm, *, legend=True):
    ax.plot(t, raw, color="#d97706", lw=1.1, label="Raw / reference gap")
    ax.plot(t, norm, color="#087f8c", lw=1.2, label="Dual-anchor")
    ax.grid(alpha=.22)
    if legend:
        ax.legend(loc="best", fontsize=8)
    ax.set_ylabel("Anchor units")


def outside_count(arrays, limits):
    if limits is None:
        return 0
    lo, hi = limits
    return sum(int(np.sum(np.isfinite(a) & ((a<lo)|(a>hi)))) for a in arrays)


def plot_single(path, title, t, raw, norm, valid, gap):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    curves(axes[0], t, raw, norm)
    axes[0].set_title("Full range (all raw frames; missing normalized frames remain gaps)")
    curves(axes[1], t, raw, norm, legend=False)
    limits = robust_limits([raw, norm])
    if limits is not None:
        axes[1].set_ylim(*limits)
    axes[1].set_title(f"Zoom: pooled 1–99% display range | {outside_count([raw,norm],limits)} values outside view")
    axes[2].plot(t, gap, color="#475569", lw=1, label="Signed anchor gap")
    axes[2].axhline(0, color="gray", lw=.7)
    axes[2].scatter(t[gap<0], gap[gap<0], s=7, color="#d97706", label="Negative gap")
    axes[2].scatter(t[~valid], gap[~valid], s=10, color="#dc2626", label="Invalid")
    axes[2].legend(fontsize=8)
    axes[2].set_ylabel("Raw gap")
    axes[2].set_xlabel("Elapsed time (s)")
    axes[2].grid(alpha=.22)
    fig.suptitle(title + f" | valid {np.mean(valid):.1%}")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_absolute(path, title, point):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), sharex=True)
    for col, (name, values) in enumerate((("Raw DA3 (raw units)", point["raw"]),
                                          ("Dual-anchor (anchor units)", point["normalized"]))):
        for row in range(2):
            ax = axes[row,col]
            ax.plot(point["time"], values, color=("#d97706" if col==0 else "#087f8c"))
            ax.grid(alpha=.2)
            if row==1:
                lim = robust_limits([values])
                if lim is not None:
                    ax.set_ylim(*lim)
                ax.set_title(f"Zoom | {outside_count([values],lim)} values outside view")
                ax.set_xlabel("Elapsed time (s)")
            else:
                ax.set_title(name + " | full range")
    fig.suptitle(title + " | different absolute units, compare delta plots for magnitude")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_grid(path, title, entries):
    import matplotlib.pyplot as plt
    cols = min(3, len(entries))
    rows = (len(entries)+cols-1)//cols
    fig, axes = plt.subplots(rows, cols, figsize=(4.5*cols, 2.7*rows),
                             sharey=True, squeeze=False)
    for ax, (ep, t, raw, norm) in zip(axes.flat, entries):
        curves(ax, t, raw, norm, legend=False)
        ax.set_title(f"Episode {ep}")
        ax.set_xlabel("Time (s)")
    for ax in list(axes.flat)[len(entries):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(title + " | full range, common y-axis within page")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def selected_series(item, point, pair, include_checks):
    if pair:
        if len(set(pair)) != 2 or any(n not in item for n in pair):
            raise ValueError(f"Unknown or repeated pair: {pair}")
        return [tuple(pair)]
    if point:
        if point not in item:
            raise ValueError(f"Unknown point: {point}")
        return [(point,)]
    probes = [n for n,p in item.items() if p["role"]=="probes"]
    if include_checks:
        probes += [n for n,p in item.items() if p["role"]=="checks"]
    anchors = [n for n,p in item.items() if p["role"]=="anchors"]
    return [(n,) for n in probes] + [(a,p) for p in probes for a in anchors] + list(combinations(probes,2))


def visualize(results, output=None, *, episodes=None, side="both", point=None, pair=None,
              include_checks=False, page_size=9):
    import matplotlib
    matplotlib.use("Agg")
    root = Path(results)
    summary, data, diagnostics = load_results(root)
    ids = episode_ids(episodes, {ep for ep,_ in data})
    sides = ("left","right") if side=="both" else (side,)
    if page_size<1 or page_size>24:
        raise ValueError("page_size must be between 1 and 24")
    out = Path(output) if output else root/"detailed_visualization"
    plans = {}
    for s in sides:
        gap_ref = float(summary["reference_gap"][s])
        if not np.isfinite(gap_ref) or gap_ref<=0:
            raise ValueError(f"Invalid display reference gap: {s}")
        names = selected_series(data[ids[0],s],point,pair,include_checks)
        if not names:
            raise ValueError(f"No selected probes: {s}")
        for ep in ids:
            if any(any(n not in data[ep,s] for n in nameset) for nameset in names):
                raise ValueError(f"Point names differ across episodes: {ep}/{s}")
        plans[s] = (gap_ref,names)
    out.mkdir(parents=True, exist_ok=False)
    cross = out/"cross_episode"
    cross.mkdir()
    for s,(gap_ref,namesets) in plans.items():
        for names in namesets:
            label = names[0] if len(names)==1 else f"{names[1]} - {names[0]}"
            stem = ("point_"+names[0]) if len(names)==1 else ("delta_"+names[1]+"_minus_"+names[0])
            entries=[]
            for ep in ids:
                item=data[ep,s]
                t,raw,norm=series(item,names,gap_ref)
                folder=out/f"episode_{ep:06d}"/s
                folder.mkdir(parents=True,exist_ok=True)
                title=f"Episode {ep} | {s} | {label}"
                if len(names)==1:
                    plot_absolute(folder/(stem+"_absolute.png"),title,item[names[0]])
                    stem_delta=stem+"_temporal"
                else:
                    stem_delta=stem
                plot_single(folder/(stem_delta+".png"),title,t,raw,norm,
                            item[names[0]]["valid"],diagnostics[ep,s][:,2])
                entries.append((ep,t,raw,norm))
            for start in range(0,len(entries),page_size):
                plot_grid(cross/f"{s}_{stem}_page_{start//page_size+1:02d}.png",
                          f"{s} | {label}",entries[start:start+page_size])
    with (out/"visualization_config.json").open("w") as f:
        json.dump({"source":str(root.resolve()),"episodes":ids,"side":side,"point":point,
                   "pair":pair,"include_checks":include_checks,"page_size":page_size,
                   "note":"Fixed pixel probes are not tracked physical points. Zoom changes axes only; no data clipped. Temporal deltas use frame zero; if invalid they remain undefined."},f,indent=2)
    print(f"Saved {out.resolve()}",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",required=True)
    p.add_argument("--output")
    p.add_argument("--episodes",help='e.g. "0:5", "2,7,20", or all (default all)')
    p.add_argument("--side",choices=["left","right","both"],default="both")
    group=p.add_mutually_exclusive_group()
    group.add_argument("--point")
    group.add_argument("--pair",nargs=2,metavar=("FROM","TO"))
    p.add_argument("--include-checks",action="store_true")
    p.add_argument("--page-size",type=int,default=9)
    a=p.parse_args()
    visualize(a.results,a.output,episodes=a.episodes,side=a.side,point=a.point,pair=a.pair,
              include_checks=a.include_checks,page_size=a.page_size)
