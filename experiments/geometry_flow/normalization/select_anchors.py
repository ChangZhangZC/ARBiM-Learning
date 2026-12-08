"""Manually select exactly one near/far anchor pair per wrist for normalization."""
import argparse
from pathlib import Path
import numpy as np
import yaml
from ..common import SIDES, load_config
from ..inspect_depth import colorize
from ..select_roi import check_display
from ..reference_points import (load_episode, open_rgb, rgb_frame, points_for,
                               patch_bounds, point_depth, draw_points)
from .dual_anchor import validate_pair, validate_patches


def select(cfg, episode, output, *, frame=0, stride=1, patch_size=5, existing=None):
    import cv2
    output = Path(output).expanduser()
    if output.exists():
        raise FileExistsError(output)
    if output.suffix.lower() not in (".yaml", ".yml"):
        raise ValueError("Output must be a new YAML file")
    if stride < 1 or patch_size < 1 or patch_size % 2 != 1:
        raise ValueError("Positive stride and positive odd patch size required")
    meta, times, depths = load_episode(cfg, episode)
    if not 0 <= frame < len(times):
        raise ValueError("Initial frame outside episode")
    if existing:
        ref = validate_pair(load_config(existing))
    else:
        ref = {"patch_size":patch_size, **{
            side:{"anchors":{}, "checks":{}, "probes":{}} for side in SIDES}}
    size = ref["patch_size"]
    for side in SIDES:
        for _, _, uv in points_for(ref, side):
            patch_bounds(uv, depths[side].shape[1:], size)
    check_display()
    dataset = open_rgb(cfg, episode)
    indices = sorted(set(range(0,len(times),stride)) | {frame,len(times)-1})
    pos, side, role = indices.index(frame), "left", "anchors"
    window = "Dual Anchor | 1/2 arm | A near/far C check P probe | U undo S save Q quit"
    dirty, saved = True, False
    last = None
    rgb, depth_image, d = None, None, None
    # Undo stack is per side, including points loaded from an existing file.
    history = {s:[(r,n) for r,n,_ in points_for(ref,s)] for s in SIDES}
    prefixes = {"anchors":"a", "checks":"c", "probes":"p"}

    def mouse(event, x, y, flags, param):
        nonlocal dirty
        if event != cv2.EVENT_LBUTTONDOWN or d is None or last != (side,pos):
            return
        h,w = d.shape
        if not (0 <= x < 2*w and 0 <= y < h):
            return
        uv = [(x % w + .5)/w, (y+.5)/h]
        try:
            value = point_depth(d, uv, size)
        except ValueError as exc:
            print(exc, flush=True)
            return
        points = ref[side].setdefault(role,{})
        if role == "anchors" and len(points) >= 2:
            print("Exactly one pair per arm: undo an anchor before changing the pair.",flush=True)
            return
        i = 1
        while f"{prefixes[role]}{i}" in points:
            i += 1
        name = f"{prefixes[role]}{i}"
        points[name] = uv
        try:
            validate_patches(ref,side,d.shape)
        except ValueError as exc:
            del points[name]
            print(exc,flush=True)
            return
        history[side].append((role,name))
        print(f"{side}/{role}/{name}: {uv}, depth={value:.6g}",flush=True)
        dirty = True

    print("Click RGB or depth. 1/2 arm, A near a1 then far a2, C independent check, P scene probe, "
          "U undo, J/K prev/next frame, S save, Q quit. Inspect full episodes before trusting anchors.",
          flush=True)
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        cv2.createTrackbar("Frame",window,pos,max(1,len(indices)-1),lambda _:None)
        cv2.setMouseCallback(window,mouse)
        while True:
            if cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE) < 1:
                break
            pos = min(cv2.getTrackbarPos("Frame",window),len(indices)-1)
            if (side,pos) != last:
                i = indices[pos]
                d = depths[side][i]
                h,w = d.shape
                raw_rgb = rgb_frame(dataset,meta,side,i)
                # DA3 default aspect-preserving resize may round to patch multiples.
                # Mapping assumes the same full-image field of view, not cropped input.
                rgb = cv2.resize(cv2.cvtColor(raw_rgb,cv2.COLOR_RGB2BGR),(w,h))
                depth_image = colorize(d,float(d.min()),float(d.max()))
                last = (side,pos)
                dirty = True
            if dirty:
                points = points_for(ref,side)
                values = {n:point_depth(d,uv,size) for _,n,uv in points}
                left = draw_points(rgb,points,size,depth_shape=d.shape,values=values)
                right = draw_points(depth_image,points,size,depth_shape=d.shape,values=values)
                vis = np.concatenate((left,right),axis=1)
                footer = np.zeros((56,vis.shape[1],3),dtype=np.uint8)
                cv2.putText(footer,f"{side} | episode {episode} | frame {indices[pos]} | {times[indices[pos]]:.2f}s | mode: {role}",
                            (5,20),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),1,cv2.LINE_AA)
                cv2.putText(footer,"RGB / DA3 | a1 near, a2 far | C check, P probe | no automatic pair selection",
                            (5,43),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
                cv2.imshow(window,np.concatenate((vis,footer),axis=0))
                dirty = False
            key = cv2.waitKey(30) & 0xff
            if key in (27,ord("q")):
                break
            if key in (ord("1"),ord("2")):
                side = "left" if key==ord("1") else "right"
                dirty = True
            elif key in (ord("a"),ord("c"),ord("p")):
                role = {ord("a"):"anchors",ord("c"):"checks",ord("p"):"probes"}[key]
                dirty = True
            elif key == ord("u") and history[side]:
                r,n = history[side].pop()
                del ref[side][r][n]
                dirty = True
            elif key in (ord("j"),ord("k")):
                cv2.setTrackbarPos("Frame",window,max(0,min(len(indices)-1,pos+(1 if key==ord("k") else -1))))
            elif key == ord("s"):
                try:
                    validate_pair({"reference_points":ref})
                    for s in SIDES:
                        validate_patches(ref,s,depths[s].shape[1:],)
                    if any(len(ref[s]["anchors"])!=2 for s in SIDES):
                        raise ValueError("Exactly two anchors per wrist")
                except ValueError as exc:
                    print(exc,flush=True)
                    continue
                saved = True
                break
    finally:
        cv2.destroyAllWindows()
    if saved:
        output.parent.mkdir(parents=True,exist_ok=True)
        with output.open("x",encoding="utf-8") as f:
            yaml.safe_dump({"reference_points":ref},f,sort_keys=False)
        print(f"Saved {output.resolve()}",flush=True)
    else:
        print("Selection cancelled; no files written.",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="experiments/geometry_flow/config.yaml")
    p.add_argument("--episode",type=int,required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--frame",type=int,default=0)
    p.add_argument("--stride",type=int,default=1)
    p.add_argument("--patch-size",type=int,default=5)
    p.add_argument("--existing",help="Review/edit existing reference YAML; save to a new path")
    a=p.parse_args()
    select(load_config(a.config),a.episode,a.output,frame=a.frame,stride=a.stride,
           patch_size=a.patch_size,existing=a.existing)
