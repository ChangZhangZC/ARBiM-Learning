"""Read-only, probe-first visualization of saved dual-anchor CSV results.

No LeRobot, DA3, encoder, Flow or depth-cache access is needed.
"""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np


SIDES = ("left", "right")
RAW = "#D97706"
NORM = "#087F8C"


def number(value):
    return float(value) if value.strip() else np.nan


def flag(value):
    if value not in ("True", "False"):
        raise ValueError(f"Invalid CSV boolean: {value}")
    return value == "True"


def select_ids(spec, available):
    """Explicit IDs or half-open ranges, resolved against actual saved episodes."""
    if spec is None or spec == "all":
        return sorted(available)
    selected = []
    for token in spec.split(","):
        token = token.strip()
        if ":" in token:
            start, stop = map(int, token.split(":"))
            selected.extend(range(start, stop))
        else:
            selected.append(int(token))
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("Select nonempty unique episode IDs")
    missing = set(selected) - set(available)
    if missing:
        raise ValueError(f"Episodes missing from saved results: {sorted(missing)}")
    return selected


def read_results(root, episode_spec=None, sides=SIDES):
    root = Path(root)
    summary = json.loads((root / "summary.json").read_text())
    if summary.get("method") != "dual_anchor":
        raise ValueError("Expected dual-anchor result directory")
    ids = select_ids(episode_spec, summary["episodes"])
    data = {(ep, side): {"points": {}, "diagnostics": []}
            for ep in ids for side in sides}
    with (root / "point_depth.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["episode"]), row["side"])
            if key not in data:
                continue
            name, role = row["point"], row["role"]
            if not name or not all(c.isalnum() or c in "_-" for c in name):
                raise ValueError(f"Unsafe point name: {name}")
            point = data[key]["points"].setdefault(name, {"role": role, "rows": []})
            if point["role"] != role:
                raise ValueError(f"Point role changed: {key}/{name}")
            point["rows"].append((int(row["frame"]), number(row["time_s"]),
                                  number(row["raw"]), number(row["normalized"]),
                                  flag(row["valid"])))
    with (root / "anchor_validity" / "frames.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = (int(row["episode"]), row["side"])
            if key in data:
                data[key]["diagnostics"].append((int(row["frame"]), number(row["time_s"]),
                                                  number(row["gap"]), number(row["scale"]),
                                                  flag(row["valid"])))
    for (ep, side), item in data.items():
        n = int(summary["episodes_by_side"][str(ep)][side]["frames"])
        diag = np.asarray(sorted(item.pop("diagnostics")), dtype=float)
        if n < 1 or diag.shape != (n, 5) or not np.array_equal(diag[:, 0], np.arange(n)):
            raise ValueError(f"Missing or duplicate diagnostic frames: {ep}/{side}")
        time = diag[:, 1]
        if not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
            raise ValueError(f"Invalid time axis: {ep}/{side}")
        gap_ref = float(summary["reference_gap"][side])
        if not np.isfinite(gap_ref) or gap_ref <= 0:
            raise ValueError(f"Invalid saved reference gap: {side}")
        item.update(time=time, gap=diag[:, 2], scale=diag[:, 3],
                    valid=diag[:, 4].astype(bool), gap_ref=gap_ref)
        for name, p in item["points"].items():
            arr = np.asarray(sorted(p.pop("rows")), dtype=float)
            if (arr.shape != (n, 5) or not np.array_equal(arr[:, 0], np.arange(n))
                    or not np.allclose(arr[:, 1], time, rtol=0, atol=1e-8)
                    or not np.array_equal(arr[:, 4].astype(bool), item["valid"])):
                raise ValueError(f"Inconsistent point frames: {ep}/{side}/{name}")
            if not np.isfinite(arr[:, 2]).all():
                raise ValueError(f"Nonfinite raw point: {ep}/{side}/{name}")
            if not np.isfinite(arr[item["valid"], 3]).all():
                raise ValueError(f"Nonfinite normalized value on valid frame: {ep}/{side}/{name}")
            p["raw"] = arr[:, 2]
            p["norm"] = np.where(item["valid"], arr[:, 3], np.nan)
        if not {"a1", "a2"}.issubset(item["points"]):
            raise ValueError(f"Missing anchor points: {ep}/{side}")
    return ids, data, summary


def choose_series(item, point=None, pair=None, include_checks=False):
    points = item["points"]
    if point is not None:
        if point not in points:
            raise ValueError(f"Unknown point: {point}")
        return [("point", point)]
    if pair is not None:
        if pair[0] == pair[1] or any(p not in points for p in pair):
            raise ValueError(f"Invalid pair: {pair}")
        return [("delta", *pair)]
    probes = [p for p in points if points[p]["role"] == "probes"]
    checks = [p for p in points if points[p]["role"] == "checks"] if include_checks else []
    if not probes and not checks:
        raise ValueError("No probe points in saved results")
    names = probes + checks
    # Environment-to-environment deltas do not involve fitted anchors.
    # The old pairs.csv does not contain every probe pair; derive them from point_depth.csv.
    return ([("point", p) for p in names]
            + [("delta", "a1", p) for p in names]
            + [("delta", a, b) for a, b in combinations(names, 2)])


def label_for(spec):
    return spec[1] if spec[0] == "point" else f"{spec[2]} - {spec[1]}"


def filename_for(spec):
    return "_".join(spec)


def series_values(item, spec):
    points = item["points"]
    if spec[0] == "point":
        p = points[spec[1]]
        return p["raw"], p["norm"]
    a, b = (points[n] for n in spec[1:])
    return (b["raw"] - a["raw"]) / item["gap_ref"], b["norm"] - a["norm"]


def temporal_values(item, spec):
    raw, norm = series_values(item, spec)
    if spec[0] == "point":
        raw = raw / item["gap_ref"]
    common = np.isfinite(raw) & np.isfinite(norm) & item["valid"]
    indices = np.flatnonzero(common)
    if not len(indices):
        return np.full_like(raw, np.nan), np.full_like(norm, np.nan), None
    i = int(indices[0])
    return raw - raw[i], norm - norm[i], i


def zoom_bounds(*arrays, percent=1.0):
    finite = [a[np.isfinite(a)] for a in arrays]
    values = np.concatenate(finite)
    if not len(values):
        return None
    lo, hi = np.percentile(values, [percent, 100-percent])
    pad = max((hi-lo)*.07, max(abs(lo), abs(hi), 1.0)*1e-6)
    return float(lo-pad), float(hi+pad)


def annotate_zoom(ax, bounds, *values):
    if bounds is None:
        return
    ax.set_ylim(*bounds)
    count = sum(int(np.sum(np.isfinite(v) & ((v < bounds[0]) | (v > bounds[1]))))
                for v in values)
    ax.text(.99, .97, f"Outside display: {count} samples", transform=ax.transAxes,
            ha="right", va="top", fontsize=8,
            bbox={"facecolor": "white", "alpha": .9, "edgecolor": "none"})


def invalid_shading(ax, item):
    t, valid = item["time"], item["valid"]
    edges = np.r_[t[0], (t[:-1]+t[1:])/2, t[-1]] if len(t)>1 else np.array([t[0]-.01,t[0]+.01])
    starts = np.flatnonzero(~valid & np.r_[True,valid[:-1]])
    ends = np.flatnonzero(~valid & np.r_[valid[1:],True])
    for i, j in zip(starts, ends):
        ax.axvspan(edges[i], edges[j+1], color="#999999", alpha=.18, linewidth=0)


def draw_comparison(ax, item, raw, norm, *, legend=False):
    t = item["time"]
    common = item["valid"] & np.isfinite(norm)
    ax.plot(t, raw, color=RAW, lw=1.0, alpha=.45, label="Raw (all frames)")
    ax.plot(t, np.where(common,raw,np.nan), color=RAW, lw=1.3, label="Raw (matched)")
    ax.plot(t, norm, color=NORM, lw=1.3, label="Normalized")
    invalid_shading(ax,item)
    ax.grid(alpha=.2)
    if legend:
        ax.legend(loc="best",fontsize=8,ncol=3)


def plot_detail(path, ep, side, item, spec):
    import matplotlib.pyplot as plt
    raw, norm = series_values(item,spec)
    t = item["time"]
    if spec[0] == "point":
        dr,dn,baseline = temporal_values(item,spec)
        fig,axes = plt.subplots(4,1,figsize=(11,10),sharex=True)
        for ax, values, color, ylabel in (
                (axes[0],raw,RAW,"Raw depth (raw units)"),
                (axes[1],norm,NORM,"Normalized (anchor units)")):
            ax.plot(t,values,color=color,lw=1.2)
            invalid_shading(ax,item)
            ax.set_ylabel(ylabel); ax.grid(alpha=.2)
        for ax in axes[2:]:
            draw_comparison(ax,item,dr,dn,legend=ax is axes[2])
            ax.set_ylabel("Temporal delta (anchor units)")
        axes[2].set_title(f"Change from first shared valid frame: {baseline if baseline is not None else 'none'} | full range")
        axes[3].set_title("Same temporal delta | 1st–99th percentile display zoom")
        annotate_zoom(axes[3],zoom_bounds(dr,dn),dr,dn)
    else:
        fig,axes = plt.subplots(2,1,figsize=(11,7),sharex=True)
        for ax in axes:
            draw_comparison(ax,item,raw,norm,legend=ax is axes[0])
            ax.set_ylabel("Spatial delta (anchor units)")
        axes[0].set_title("Full range | raw delta / fixed reference gap")
        axes[1].set_title("Same data | 1st–99th percentile display zoom")
        annotate_zoom(axes[1],zoom_bounds(raw,norm),raw,norm)
    axes[-1].set_xlabel("Elapsed time (s)")
    fig.suptitle(f"Episode {ep} | {side} | {label_for(spec)} | valid {item['valid'].mean():.1%}")
    fig.tight_layout(); fig.savefig(path,dpi=135); plt.close(fig)


def plot_diagnostic(path, ep, side, item, spec):
    import matplotlib.pyplot as plt
    t = item["time"]
    raw,norm = series_values(item,spec)
    if spec[0] == "point":
        raw,norm,_ = temporal_values(item,spec)
    fig,axes = plt.subplots(3,1,figsize=(11,8),sharex=True)
    axes[0].plot(t,item["gap"],color="#334155",lw=1.2)
    axes[0].axhline(0,color="#B91C1C",ls="--",lw=.8)
    neg = item["gap"] < 0
    axes[0].scatter(t[neg],item["gap"][neg],s=7,color="#B91C1C",label="Negative gap")
    axes[0].set_ylabel("Signed anchor gap")
    axes[0].legend(fontsize=8)
    axes[1].plot(t,item["scale"],color="#334155",lw=1.2)
    axes[1].set_yscale("symlog",linthresh=1)
    axes[1].set_ylabel("Signed scale 1/gap (symlog)")
    draw_comparison(axes[2],item,raw,norm,legend=True)
    axes[2].set_ylabel("Delta (anchor units)")
    for ax in axes[:2]:
        invalid_shading(ax,item); ax.grid(alpha=.2)
    axes[-1].set_xlabel("Elapsed time (s)")
    fig.suptitle(f"Episode {ep} | {side} | {label_for(spec)} | negative gap {neg.mean():.1%}")
    fig.tight_layout(); fig.savefig(path,dpi=135); plt.close(fig)


def plot_grid(path, ids, side, data, spec, *, zoom=False):
    import matplotlib.pyplot as plt
    cols=3
    rows=(len(ids)+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(12,3.2*rows),sharex=True,sharey=True,squeeze=False)
    values=[]
    for ep in ids:
        item=data[ep,side]
        raw,norm=series_values(item,spec)
        if spec[0]=="point":
            raw,norm,_=temporal_values(item,spec)
        values.append((raw,norm))
    limits=zoom_bounds(*(v for pair in values for v in pair)) if zoom else None
    for ax,ep,(raw,norm) in zip(axes.flat,ids,values):
        item=data[ep,side]
        draw_comparison(ax,item,raw,norm,legend=ep==ids[0])
        if zoom:
            annotate_zoom(ax,limits,raw,norm)
        ax.set_title(f"Ep {ep} | valid {item['valid'].mean():.0%}",fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in list(axes.flat)[len(ids):]:
        ax.set_visible(False)
    fig.supxlabel("Elapsed time (s)")
    fig.supylabel("Delta (anchor units)")
    fig.suptitle(f"{side} | {label_for(spec)} | {'display zoom (1–99 percentile)' if zoom else 'full range'} | shared axes per page")
    fig.tight_layout(); fig.savefig(path,dpi=130); plt.close(fig)


def visualize(results, *, episodes=None, sides=SIDES, point=None, pair=None,
              include_checks=False, page_size=9, output=None):
    import matplotlib
    matplotlib.use("Agg")
    if not 1 <= page_size <= 24:
        raise ValueError("page_size must be in [1,24]")
    if point is not None and pair is not None:
        raise ValueError("Select either point or pair")
    ids,data,summary=read_results(results,episodes,sides)
    specs={s:choose_series(data[ids[0],s],point,pair,include_checks) for s in sides}
    for side in sides:
        for ep in ids:
            if choose_series(data[ep,side],point,pair,include_checks)!=specs[side]:
                raise ValueError(f"Different point sets/order across episodes: {ep}/{side}")
    output=Path(output) if output else Path(results)/"detailed_visualization"
    # Never overwrite previous analysis or previous visualization output.
    output.mkdir(parents=True,exist_ok=False)
    cross=output/"cross_episode"; cross.mkdir()
    index=[]
    for ep in ids:
        for side in sides:
            folder=output/f"episode_{ep:06d}"/side
            folder.mkdir(parents=True)
            item=data[ep,side]
            for spec in specs[side]:
                stem=filename_for(spec)
                path=folder/f"{stem}.png"
                plot_detail(path,ep,side,item,spec)
                if spec[0]=="delta" or point is not None:
                    plot_diagnostic(folder/f"{stem}_diagnostic.png",ep,side,item,spec)
                index.append({"episode":ep,"side":side,"series":label_for(spec),
                              "path":str(path.relative_to(output))})
        print(f"Visualized episode {ep}",flush=True)
    for side in sides:
        for spec in specs[side]:
            for start in range(0,len(ids),page_size):
                page=ids[start:start+page_size]
                stem=f"{side}_{filename_for(spec)}_page_{start//page_size+1:02d}"
                for zoom in (False,True):
                    plot_grid(cross/f"{stem}_{'zoom' if zoom else 'full'}.png",
                              page,side,data,spec,zoom=zoom)
    (output/"index.json").write_text(json.dumps(
        {"source":str(Path(results).resolve()),"episodes":ids,"sides":list(sides),
         "gap_check":summary.get("gap_check","strict"),"series":index,
         "note":"Display zoom only; full range retained. Gray spans are invalid frames. "
                "Raw deltas use fixed reference gap; point temporal deltas share first valid baseline. "
                "Probe pixels are not tracked physical surfaces; no GT comparison."},
        indent=2),encoding="utf-8")
    print(f"Saved {output.resolve()}",flush=True)
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results",required=True)
    p.add_argument("--episodes",help="Saved IDs: 20, 10:15, 0,3,20, or all (default)")
    p.add_argument("--side",choices=["left","right","both"],default="both")
    mode=p.add_mutually_exclusive_group()
    mode.add_argument("--point",help="Only one named point, e.g. p1")
    mode.add_argument("--pair",nargs=2,metavar=("FROM","TO"),help="Only one delta TO-FROM, e.g. p1 p2")
    p.add_argument("--include-checks",action="store_true",help="Also include fixed checks in default series")
    p.add_argument("--page-size",type=int,default=9)
    p.add_argument("--output",help="New directory; default RESULTS/detailed_visualization")
    a=p.parse_args()
    visualize(a.results,episodes=a.episodes,sides=SIDES if a.side=="both" else (a.side,),
              point=a.point,pair=a.pair,include_checks=a.include_checks,
              page_size=a.page_size,output=a.output)


if __name__ == "__main__":
    main()
