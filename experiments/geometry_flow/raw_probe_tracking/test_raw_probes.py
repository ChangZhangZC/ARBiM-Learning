"""Manually follow 1–2 environment points in RGB; plot untouched cached DA3 depth."""
import argparse
import csv
import json
from pathlib import Path
import re

import numpy as np

from ..common import load_config
from ..reference_points import load_episode, open_rgb, rgb_frame, point_depth, draw_points


def sample_frames(times, step_seconds):
    times = np.asarray(times, dtype=float)
    if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or times[0] != 0):
        raise ValueError("Expected increasing elapsed timestamps starting at zero")
    if not np.isfinite(step_seconds) or step_seconds <= 0:
        raise ValueError("step-seconds must be positive")
    if len(times) == 1 or step_seconds <= np.min(np.diff(times)):
        return list(range(len(times)))
    targets = np.arange(0, times[-1], step_seconds)
    right = np.minimum(np.searchsorted(times, targets), len(times)-1)
    left = np.maximum(right-1, 0)
    indices = np.where(targets-times[left] <= times[right]-targets, left, right)
    return sorted(set(indices.tolist()) | {0, len(times)-1})


def validate_names(names):
    if (not 1 <= len(names) <= 2 or len(set(names)) != len(names)
            or any(not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names)):
        raise ValueError("Choose one or two unique point names (letters, digits, _ or -)")
    return list(names)


def select(cfg, episode, side, output, *, names=("p1",), step_seconds=.5, patch_size=5):
    import cv2
    from ..select_roi import check_display

    names = validate_names(names)
    if episode < 0 or side not in ("left", "right"):
        raise ValueError("Invalid episode or side")
    if patch_size < 1 or patch_size % 2 != 1:
        raise ValueError("patch-size must be a positive odd integer")
    meta, times, depths = load_episode(cfg, episode)
    indices = sample_frames(times, step_seconds)
    output = Path(output).expanduser()
    if output.exists():
        raise FileExistsError(output)
    check_display()
    dataset = open_rgb(cfg, episode)
    frames = [{"frame": i, "time_s": float(times[i]), "points": {}} for i in indices]
    window = "Raw environment probes (RGB only)"
    pos, active = 0, 0
    last = -1
    image = depth = None
    dirty = True
    saved = False

    def mouse(event, x, y, flags, param):
        nonlocal dirty, active
        if event != cv2.EVENT_LBUTTONDOWN or depth is None or last != pos:
            return
        h, w = image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return
        uv = [(x+.5)/w, (y+.5)/h]
        try:
            value = point_depth(depth, uv, patch_size)
        except ValueError as exc:
            print(f"Cannot sample: {exc}", flush=True)
            return
        frames[pos]["points"][names[active]] = {"uv": uv, "raw_depth": value}
        active = min(active+1, len(names)-1)
        dirty = True

    def move(offset):
        cv2.setTrackbarPos("Sample", window, max(0, min(len(indices)-1, pos+offset)))

    print("Follow the SAME physical/semantic point in each RGB frame. "
          "1/2 choose point; click label; X mark invisible; U clear; "
          "J/K previous/next sample; S save & exit; Q cancel. "
          "No coordinates are carried to the next frame.", flush=True)
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar("Sample", window, 0, max(1,len(indices)-1), lambda _: None)
        cv2.setMouseCallback(window, mouse)
        while True:
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            pos = min(cv2.getTrackbarPos("Sample", window), len(indices)-1)
            if last != pos:
                i = indices[pos]
                depth = depths[side][i]
                rgb = rgb_frame(dataset, meta, side, i)
                image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                last, active, dirty = pos, 0, True
            if dirty:
                row = frames[pos]
                marked = row["points"]
                points = [("probes", n, p["uv"]) for n,p in marked.items() if p is not None]
                vis = draw_points(image, points, patch_size, depth_shape=depth.shape)
                # Do not reveal depth while selecting points; avoid selection based on the desired curve.
                # Render instructions below the image; only image clicks are accepted.
                if vis.shape[1] < 640:
                    # Keep the image coordinate system unchanged; padding is on the right only.
                    vis = cv2.copyMakeBorder(vis,0,0,0,640-vis.shape[1],cv2.BORDER_CONSTANT,value=(0,0,0))
                footer = np.zeros((84,vis.shape[1],3),dtype=np.uint8)
                lines = [
                    f"{side} | ep {episode} | frame {row['frame']} | {row['time_s']:.2f}s | {pos+1}/{len(indices)}",
                    f"Active: {names[active]} | " + " | ".join(f"{n}: " + ("unmarked" if n not in marked else "invisible" if marked[n] is None else "marked") for n in names),
                    "1/2 point | click | X invisible | U clear | J/K prev/next | S save | Q cancel",
                ]
                for j,line in enumerate(lines):
                    cv2.putText(footer,line,(5,19+j*25),cv2.FONT_HERSHEY_SIMPLEX,.43,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow(window,np.concatenate((vis,footer),axis=0))
                dirty = False
            key = cv2.waitKey(30) & 0xff
            if key in (27,ord("q")):
                break
            if key in (ord("1"),ord("2")) and key-ord("1") < len(names):
                active, dirty = key-ord("1"), True
            elif key == ord("x"):
                frames[pos]["points"][names[active]] = None
                active, dirty = min(active+1,len(names)-1), True
            elif key == ord("u"):
                frames[pos]["points"].pop(names[active],None)
                dirty = True
            elif key in (ord("j"),ord("k")):
                move(1 if key==ord("k") else -1)
            elif key == ord("s"):
                saved = True
                break
    finally:
        cv2.destroyAllWindows()
    if not saved:
        print("Cancelled; nothing saved.", flush=True)
        return
    payload = {"schema_version":1, "episode":episode, "side":side, "point_names":names,
               "step_seconds":step_seconds, "patch_size":patch_size,
               "dataset_root":meta["dataset_root"], "depth_root":str(Path(cfg["data"]["depth_root"]).expanduser().resolve()),
               "camera_key":meta["camera_keys"][side], "da3_model":meta["da3_model"],
               "frames":frames}
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open("x",encoding="utf-8") as f:
        json.dump(payload,f,indent=2,allow_nan=False)
        f.write("\n")
    counts = {n:sum(r["points"].get(n) is not None for r in frames) for n in names}
    print(f"Saved {output.resolve()} | visible samples {counts} / {len(indices)}",flush=True)


def read_annotation(path):
    with Path(path).open() as f:
        data = json.load(f)
    if data["schema_version"] != 1 or data["side"] not in ("left","right"):
        raise ValueError(f"Unsupported annotation: {path}")
    names = validate_names(data["point_names"])
    frames = data["frames"]
    time = np.asarray([r["time_s"] for r in frames],dtype=float)
    ids = [r["frame"] for r in frames]
    if (not len(time) or not np.isfinite(time).all() or time[0] != 0
            or np.any(np.diff(time)<=0) or ids[0]!=0 or any(b<=a for a,b in zip(ids,ids[1:]))):
        raise ValueError(f"Invalid annotation timestamps or frame IDs: {path}")
    values = np.full((len(frames),len(names)),np.nan)
    for i,row in enumerate(frames):
        if set(row["points"])-set(names):
            raise ValueError(f"Unknown point: {path}")
        for j,n in enumerate(names):
            p = row["points"].get(n)
            if p is not None:
                if (len(p["uv"])!=2 or not np.isfinite(p["uv"]).all()
                        or not all(0<=v<1 for v in p["uv"]) or not np.isfinite(p["raw_depth"])):
                    raise ValueError(f"Invalid sample: {path}/{i}/{n}")
                values[i,j] = p["raw_depth"]
    return data,time,values


def plot(annotations, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    loaded = [read_annotation(p) for p in annotations]
    if not loaded:
        raise ValueError("At least one annotation required")
    groups = {}
    for data,t,values in loaded:
        groups.setdefault(data["side"],[]).append((data,t,values))
    for side,items in groups.items():
        first = items[0][0]
        keys = ("point_names","dataset_root","depth_root","camera_key","da3_model","patch_size")
        if any(any(d[k]!=first[k] for k in keys) for d,_,_ in items):
            raise ValueError(f"Incompatible annotations: {side}")
        if len({d["episode"] for d,_,_ in items}) != len(items):
            raise ValueError(f"Duplicate episode: {side}")
        items.sort(key=lambda x:x[0]["episode"])
    output = Path(output).expanduser()
    output.mkdir(parents=True,exist_ok=False)
    intra,cross = output/"intra_episode",output/"inter_episode"
    intra.mkdir()
    cross.mkdir()

    def traces(values,names):
        yield from ((n,values[:,j]) for j,n in enumerate(names))
        if len(names)==2:
            yield f"{names[1]} - {names[0]}", values[:,1]-values[:,0]

    def finish(fig,ax,title,path,ylabel):
        ax.set(title=title,xlabel="Elapsed task time (s)",ylabel=ylabel)
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(path,dpi=140)
        plt.close(fig)

    with (output/"samples.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["episode","side","frame","time_s","point","status","u","v","raw_relative_depth"])
        for side,items in groups.items():
            names=items[0][0]["point_names"]
            for data,t,values in items:
                ep=data["episode"]
                for row in data["frames"]:
                    for name in names:
                        p=row["points"].get(name)
                        status="unmarked" if name not in row["points"] else "invisible" if p is None else "visible"
                        writer.writerow([ep,side,row["frame"],row["time_s"],name,status,
                                         *(p["uv"]+[p["raw_depth"]] if p is not None else ["","",""])])
                fig,ax=plt.subplots(figsize=(10,4.5))
                for j,n in enumerate(names):
                    ax.plot(t,values[:,j],".-",label=n)
                finish(fig,ax,f"Episode {ep} | {side} | raw DA3",intra/f"episode_{ep:06d}_{side}.png",
                       "Raw DA3 relative depth")
                if len(names)==2:
                    fig,ax=plt.subplots(figsize=(10,4.5))
                    ax.plot(t,values[:,1]-values[:,0],".-",label=f"{names[1]} - {names[0]}")
                    finish(fig,ax,f"Episode {ep} | {side} | spatial difference",intra/f"episode_{ep:06d}_{side}_delta.png",
                           "Raw relative-depth difference")
            for j,(label,_) in enumerate(traces(items[0][2],names)):
                stem=f"point_{names[j]}" if j<len(names) else "spatial_delta"
                ylabel="Raw DA3 relative depth" if j<len(names) else "Raw relative-depth difference"
                fig,ax=plt.subplots(figsize=(11,5))
                for data,t,values in items:
                    v=list(traces(values,names))[j][1]
                    ax.plot(t,v,".-",markersize=3,label=f"Episode {data['episode']}")
                finish(fig,ax,f"{side} | {label} | no task-stage alignment",cross/f"{side}_{stem}.png",ylabel)
    print(f"Saved {output.resolve()}",flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    s=sub.add_parser("select",help="Manually label moving points on sampled RGB frames")
    s.add_argument("--config",default="experiments/geometry_flow/config.yaml")
    s.add_argument("--episode",type=int,required=True)
    s.add_argument("--side",choices=["left","right"],required=True)
    s.add_argument("--points",nargs="+",default=["p1"])
    s.add_argument("--step-seconds",type=float,default=.5)
    s.add_argument("--patch-size",type=int,default=5)
    s.add_argument("--output",required=True)
    v=sub.add_parser("plot",help="Plot saved annotations; no dataset access")
    v.add_argument("--annotations",nargs="+",required=True)
    v.add_argument("--output",required=True)
    a=p.parse_args()
    if a.command=="select":
        select(load_config(a.config),a.episode,a.side,a.output,names=a.points,
               step_seconds=a.step_seconds,patch_size=a.patch_size)
    else:
        plot(a.annotations,a.output)
