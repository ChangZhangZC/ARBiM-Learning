"""Point-based depth consistency analysis (A1/A2/A3); no DA3 or Flow inference."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import numpy as np
import yaml
from .common import SIDES, load_config, write_json
from .episode_selection import resolve_episode_ids
from .reference_points import (load_episode, open_rgb, rgb_frame, validate_reference,
                               points_for, point_depth, patch_bounds, aligned_coefficients)


def read_points(cfg, ref, episode):
    meta, time, depths = load_episode(cfg, episode)
    result = {}
    for side in SIDES:
        points = points_for(ref, side)
        raw = np.empty((len(time),len(points)),dtype=np.float64)
        for _, _, uv in points:
            patch_bounds(uv,depths[side].shape[1:],ref["patch_size"])
        for i,d in enumerate(depths[side]):
            for j,(_,_,uv) in enumerate(points):
                raw[i,j]=point_depth(d,uv,ref["patch_size"])
        result[side] = {"raw":raw, "time":time, "points":points,
                        "shape":list(depths[side].shape[1:]), "meta":meta}
    return result


def canonical_reference(calibration, ref):
    """Episode-balanced calibration template; only fitting anchors determine coefficients."""
    return {side:np.median(np.stack([
        np.median(ep[side]["raw"],axis=0) for ep in calibration
    ]),axis=0) for side in SIDES}


def fitting_indices(points, canonical, mode):
    indices = [i for i,(role,_,_) in enumerate(points) if role=="anchors"]
    if mode in ("shift","scale"):
        return indices[:1]
    if mode == "two":
        if len(indices)<2:
            raise ValueError("Two-anchor alignment needs two anchors")
        v=canonical[indices]
        lo,hi=int(np.argmin(v)),int(np.argmax(v))
        if lo==hi:
            raise ValueError("Canonical anchor depths identical")
        return [indices[lo],indices[hi]]
    return indices


def ensure_check_patches(points, shape, size, fit_indices):
    checks=[i for i,(role,_,_) in enumerate(points) if role=="checks"]
    if not checks:
        raise ValueError("Normalization requires at least one independent check anchor per arm")
    fit=[patch_bounds(points[i][2],shape,size) for i in fit_indices]
    for j in checks:
        x,y,X,Y=patch_bounds(points[j][2],shape,size)
        if any(x<c and a<X and y<d and b<Y for a,b,c,d in fit):
            raise ValueError(f"Check anchor {points[j][1]} overlaps a fitting patch")


def align_points(raw, points, canonical, mode, min_gap):
    """Positive affine transform commutes with an odd-patch median.

    Values below equal sampling the transformed full-resolution depth map,
    without persisting or allocating all normalized maps.
    """
    fit=fitting_indices(points,canonical,mode)
    normalized=np.full_like(raw,np.nan,dtype=np.float64)
    coeff=np.full((len(raw),2),np.nan)
    errors=[]
    for i, row in enumerate(raw):
        try:
            a,b=aligned_coefficients(row[fit],canonical[fit],mode,min_gap)
            value=a*row+b
            if not np.isfinite(value).all():
                raise ValueError("Nonfinite normalized points")
            normalized[i]=value
            coeff[i]=a,b
            errors.append("")
        except ValueError as exc:
            errors.append(str(exc))
    return normalized,coeff,errors,fit


def pair_indices(points):
    fixed=[i for i,(r,_,_) in enumerate(points) if r!="probes"]
    probes=[i for i,(r,_,_) in enumerate(points) if r=="probes"]
    return list(combinations(fixed,2))+[(fixed[0],j) for j in probes]


def num(x):
    return float(x) if np.isfinite(x) else ""


def plot_intra(out, episode, side, item, normalized):
    import matplotlib.pyplot as plt
    raw,time,points=item["raw"],item["time"],item["points"]
    modes=[("Raw DA3",raw)]
    if normalized is not None:
        modes.append(("Anchor-normalized",normalized))
    fig,axes=plt.subplots(3,len(modes),figsize=(8*len(modes),9),
                          sharex=True,sharey="row",squeeze=False)
    colors=plt.get_cmap("tab10")
    pairs=pair_indices(points)
    for col,(title,data) in enumerate(modes):
        for j,(role,name,_) in enumerate(points):
            label=f"{name} ({role})"
            ls="--" if role=="probes" else (":" if role=="checks" else "-")
            axes[0,col].plot(time,data[:,j],label=label,ls=ls,color=colors(j%10))
            axes[1,col].plot(time,data[:,j]-data[0,j],label=label,ls=ls,color=colors(j%10))
        for k,(i,j) in enumerate(pairs):
            axes[2,col].plot(time,data[:,j]-data[:,i],label=f"{points[j][1]}-{points[i][1]}",
                             color=colors(k%10),ls=["-","--",":"][k//10%3])
        axes[0,col].set_title(title)
        for r,label in enumerate(("Point depth (relative)","Temporal delta vs frame 0","Spatial delta")):
            axes[r,col].set_ylabel(label)
            axes[r,col].grid(alpha=.2)
            if axes[r,col].lines:
                axes[r,col].legend(fontsize=7,ncol=2,loc="best")
        axes[2,col].set_xlabel("Elapsed time (s)")
    fig.suptitle(f"A1 | {side} | episode {episode} | raw / aligned share y-axis per row")
    fig.tight_layout()
    fig.savefig(out,dpi=120)
    plt.close(fig)


def plot_inter(out, side, data, label, values, has_norm):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    ids=list(data)
    modes=2 if has_norm else 1
    fig,axes=plt.subplots(2,modes,figsize=(7*modes,6),sharex=True,sharey="row",squeeze=False)
    cmap=plt.get_cmap("viridis")
    norm=Normalize(0,max(1,len(ids)-1))
    for k,ep in enumerate(ids):
        time=data[ep][side]["time"]
        raw,aligned=values(data[ep][side])
        for col,v in enumerate([raw,aligned] if has_norm else [raw]):
            axes[0,col].plot(time,v,color=cmap(norm(k)),alpha=.8,label=str(ep))
            axes[1,col].plot(time,v-v[0],color=cmap(norm(k)),alpha=.8)
    for col in range(modes):
        axes[0,col].set_title("Raw DA3" if col==0 else "Anchor-normalized")
        axes[0,col].set_ylabel("Relative depth / spatial delta")
        axes[1,col].set_ylabel("Change from frame 0")
        axes[1,col].set_xlabel("Elapsed time (s), not task-stage aligned")
        for ax in axes[:,col]:
            ax.grid(alpha=.2)
    if len(ids)<=8:
        axes[0,0].legend(title="Episode",fontsize=7)
    else:
        ticks=np.unique(np.linspace(0,len(ids)-1,min(9,len(ids))).round().astype(int))
        bar=fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=axes.ravel().tolist(),
                         ticks=ticks,fraction=.025,pad=.03)
        bar.ax.set_yticklabels([str(ids[i]) for i in ticks])
        bar.set_label("Episode (ordered IDs)")
    fig.suptitle(f"A2/A3 | {side} | {label}")
    fig.subplots_adjust(left=.10,right=.87 if len(ids)>8 else .96,bottom=.10,top=.88,wspace=.28,hspace=.20)
    fig.savefig(out,dpi=120)
    plt.close(fig)


def preview_comparison(cfg, ref, data, preview_ids, times, output, has_norm):
    """Matched elapsed-time RGB/raw/aligned point overlays; not physical correspondences."""
    import matplotlib.pyplot as plt
    from .reference_points import draw_points
    import cv2
    sources={ep:load_episode(cfg,ep) for ep in preview_ids}
    datasets={ep:open_rgb(cfg,ep) for ep in preview_ids}
    duration=min(sources[ep][1][-1] for ep in preview_ids)
    if times is None:
        times=sorted(set([0.,float(duration)/2,float(duration)]))
    if any(not np.isfinite(t) or not 0<=t<=duration+1e-8 for t in times):
        raise ValueError("Preview times must be within all selected preview episodes")
    rows=[]
    for side in SIDES:
        for k,t in enumerate(times):
            frames=[]
            for ep in preview_ids:
                meta,clock,depths=sources[ep]
                i=int(np.argmin(np.abs(clock-t)))
                raw=np.asarray(depths[side][i],dtype=np.float64)
                item=data[ep][side]
                a,b=item["coeff"][i] if has_norm else (np.nan,np.nan)
                aligned=a*raw+b if np.isfinite([a,b]).all() else None
                rgb=rgb_frame(datasets[ep],meta,side,i)
                if not np.isfinite(raw).all() or (aligned is not None and not np.isfinite(aligned).all()):
                    raise ValueError(f"Nonfinite preview map: {ep}/{side}/{i}")
                frames.append((ep,i,clock[i],rgb,raw,aligned))
                rows.append({"side":side,"requested_time_s":float(t),"episode":ep,"frame":i,
                             "actual_time_s":float(clock[i]),"aligned_valid":bool(aligned is not None)})
            # Identical display limits for all compared raw/aligned maps. Visualization only.
            maps=[m for f in frames for m in (f[4],f[5]) if m is not None]
            lo=min(float(m.min()) for m in maps)
            hi=max(float(m.max()) for m in maps)
            cols=3 if has_norm else 2
            fig,axes=plt.subplots(len(frames),cols,figsize=(4*cols,3.6*len(frames)),squeeze=False)
            points=points_for(ref,side)
            for row,(ep,i,actual,rgb,raw,aligned) in enumerate(frames):
                vals={n:point_depth(raw,uv,ref["patch_size"]) for _,n,uv in points}
                im=draw_points(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),points,ref["patch_size"],
                               depth_shape=raw.shape,values=vals)
                axes[row,0].imshow(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
                axes[row,0].set_title(f"Ep {ep} | frame {i} | {actual:.2f}s | RGB")
                for col,m in enumerate([raw,aligned] if has_norm else [raw],start=1):
                    ax=axes[row,col]
                    title="Raw DA3" if col==1 else "Anchor-normalized"
                    if m is None:
                        ax.text(.5,.5,"Invalid alignment",ha="center",va="center",transform=ax.transAxes)
                    else:
                        imshow=ax.imshow(m,cmap="turbo",vmin=lo,vmax=max(hi,lo+1e-8))
                        h,w=m.shape
                        for role,n,uv in points:
                            x,y=uv[0]*w,uv[1]*h
                            color={"anchors":"yellow","checks":"cyan","probes":"red"}[role]
                            ax.scatter(x,y,s=12,c=color,edgecolors="black",linewidths=.4)
                            ax.text(x+3,y-3,f"{n}:{point_depth(m,uv,ref['patch_size']):.3g}",
                                    fontsize=7,color=color,bbox={"facecolor":"black","alpha":.6,"pad":1})
                        fig.colorbar(imshow,ax=ax,fraction=.045,pad=.02)
                    ax.set_title(title)
                for ax in axes[row]:
                    ax.axis("off")
            fig.suptitle(f"A3 | {side} | nearest frame to {t:.2f}s | check RGB correspondence manually")
            fig.tight_layout()
            fig.savefig(output/f"{side}_time_{k:02d}.png",dpi=130)
            plt.close(fig)
    write_json(output/"frame_matches.json",rows)


def analyze(cfg, ids, references, output, *, normalization="raw", calibration_ids=None,
            min_gap=1e-3, preview_ids=(), probe_times=None):
    import matplotlib
    matplotlib.use("Agg")
    ref=validate_reference(references)
    if normalization not in ("raw","shift","scale","two","affine"):
        raise ValueError("Invalid normalization")
    has_norm=normalization!="raw"
    if has_norm and not calibration_ids:
        raise ValueError("Normalized comparison requires explicit calibration episodes")
    if not np.isfinite(min_gap) or min_gap<=0:
        raise ValueError("min_gap must be positive")
    if not ids or len(set(ids))!=len(ids):
        raise ValueError("Explicit unique analysis episodes required")
    if not set(preview_ids).issubset(ids):
        raise ValueError("Preview episodes must belong to analysis episodes")
    output=Path(output).expanduser()
    if output.exists():
        raise FileExistsError(output)
    data={ep:read_points(cfg,ref,ep) for ep in ids}
    calibration_ids=list(calibration_ids or [])
    if len(set(calibration_ids))!=len(calibration_ids):
        raise ValueError("Duplicate calibration episodes")
    calibration=[data[ep] if ep in data else read_points(cfg,ref,ep) for ep in calibration_ids]
    # A fixed patch must refer to the same camera view and pixel footprint.
    for ep_data in list(data.values())+calibration:
        for side in SIDES:
            first=data[ids[0]][side]
            other=ep_data[side]
            if (other["shape"]!=first["shape"]
                    or other["meta"]["rgb_shapes"][side]!=first["meta"]["rgb_shapes"][side]):
                raise ValueError(f"{side}: incompatible RGB/depth image shape across episodes")
    canonical=canonical_reference(calibration,ref) if calibration else {}
    if has_norm:
        for side in SIDES:
            first=data[ids[0]][side]
            points=first["points"]
            fit=fitting_indices(points,canonical[side],normalization)
            if normalization=="affine" and len(fit)<3:
                raise ValueError(f"{side}: affine requires at least three fitting anchors")
            if normalization in ("two","affine") and np.ptp(canonical[side][fit])<=min_gap*max(np.max(np.abs(canonical[side][fit])),1e-12):
                raise ValueError(f"{side}: canonical fitting anchors have insufficient depth separation")
            for ep in ids:
                ensure_check_patches(points,data[ep][side]["shape"],ref["patch_size"],fit)
    output.mkdir(parents=True,exist_ok=False)
    for name in ("intra_episode","inter_episode","spatial_delta","probe_comparison","affine_drift"):
        (output/name).mkdir()
    (output/"reference_points.yaml").write_text(yaml.safe_dump(references,sort_keys=False),encoding="utf-8")
    summary={"episodes":ids,"normalization":normalization,"calibration_episodes":calibration_ids,
             "calibration_overlap":sorted(set(ids)&set(calibration_ids)),"min_gap":min_gap,
             "canonical":{s:{p[1]:float(canonical[s][i]) for i,p in enumerate(data[ids[0]][s]["points"])}
                          for s in canonical},
             "diagnostic_reference":"calibration template" if canonical else "episode frame 0",
             "note":"Relative depth only. Probe pixels are not verified physical correspondences. "
                    "Overlap is descriptive, not independent validation. Invalid fits are missing, not replaced.",
             "episodes_by_side":{}}
    with (output/"point_depth.csv").open("w",newline="") as pf, (output/"spatial_delta"/"pairs.csv").open("w",newline="") as sf, (output/"affine_drift"/"coefficients.csv").open("w",newline="") as af:
        pw,sw,aw=csv.writer(pf),csv.writer(sf),csv.writer(af)
        pw.writerow(["episode","side","frame","time_s","role","point","used_for_fit","raw","normalized","raw_delta_t0","normalized_delta_t0"])
        sw.writerow(["episode","side","frame","time_s","point_i","point_j","raw_j_minus_i","normalized_j_minus_i"])
        aw.writerow(["episode","side","frame","time_s","diagnostic_scale","diagnostic_shift","diagnostic_fit_rmse","diagnostic_check_rmse","diagnostic_error","applied_scale","applied_shift","fit_rmse","raw_check_rmse","check_rmse","alignment_error"])
        for ep in ids:
            summary["episodes_by_side"][str(ep)]={}
            for side in SIDES:
                item=data[ep][side]
                raw,time,points=item["raw"],item["time"],item["points"]
                anchors=[i for i,(r,_,_) in enumerate(points) if r=="anchors"]
                checks=[i for i,(r,_,_) in enumerate(points) if r=="checks"]
                target=canonical.get(side,raw[0])
                if has_norm:
                    aligned,coeff,errors,fit=align_points(raw,points,target,normalization,min_gap)
                else:
                    aligned=np.full_like(raw,np.nan)
                    coeff=np.full((len(time),2),np.nan)
                    errors=[""]*len(time)
                    fit=[]
                item.update(normalized=aligned,coeff=coeff)
                diagnostic=np.full_like(coeff,np.nan)
                residuals=np.full((len(time),5),np.nan)
                for i,t in enumerate(time):
                    # Diagnostic affine fit uses anchors only, independently of normalization mode.
                    da,db,de=np.nan,np.nan,""
                    try:
                        da,db=aligned_coefficients(raw[i,anchors],target[anchors],
                                                   "affine" if len(anchors)>=3 else "two",min_gap)
                        diagnostic[i]=da,db
                    except ValueError as exc:
                        de=str(exc)
                    a,b=coeff[i]
                    fit_rmse=np.sqrt(np.mean((aligned[i,fit]-target[fit])**2)) if fit and np.isfinite(a) else np.nan
                    check_rmse=np.sqrt(np.mean((aligned[i,checks]-target[checks])**2)) if checks and np.isfinite(a) else np.nan
                    diagnostic_fit=np.sqrt(np.mean((da*raw[i,anchors]+db-target[anchors])**2)) if np.isfinite(da) else np.nan
                    diagnostic_check=np.sqrt(np.mean((da*raw[i,checks]+db-target[checks])**2)) if checks and np.isfinite(da) else np.nan
                    raw_check=np.sqrt(np.mean((raw[i,checks]-target[checks])**2)) if checks else np.nan
                    residuals[i]=diagnostic_fit,diagnostic_check,raw_check,fit_rmse,check_rmse
                    aw.writerow([ep,side,i,float(t),num(da),num(db),num(diagnostic_fit),num(diagnostic_check),de,
                                 num(a),num(b),num(fit_rmse),num(raw_check),num(check_rmse),errors[i]])
                    for j,(role,name,_) in enumerate(points):
                        pw.writerow([ep,side,i,float(t),role,name,j in fit,num(raw[i,j]),num(aligned[i,j]),
                                     num(raw[i,j]-raw[0,j]),num(aligned[i,j]-aligned[0,j])])
                    for u,v in pair_indices(points):
                        sw.writerow([ep,side,i,float(t),points[u][1],points[v][1],
                                     num(raw[i,v]-raw[i,u]),num(aligned[i,v]-aligned[i,u])])
                summary["episodes_by_side"][str(ep)][side]={"frames":len(time),
                    "invalid_alignment_frames":sum(bool(e) for e in errors) if has_norm else None,
                    "diagnostic_invalid_frames":int(np.sum(~np.isfinite(diagnostic[:,0]))),
                    "fit_points":[points[j][1] for j in fit],
                    "check_points":[points[j][1] for j in checks]}
                plot_intra(output/"intra_episode"/f"episode_{ep:06d}_{side}.png",
                           ep,side,item,aligned if has_norm else None)
                import matplotlib.pyplot as plt
                fig,axes=plt.subplots(3,1,figsize=(9,7),sharex=True)
                for j,label in enumerate(("Scale a","Shift b")):
                    axes[j].plot(time,diagnostic[:,j],label="Diagnostic affine",color="gray")
                    if has_norm:
                        axes[j].plot(time,coeff[:,j],label="Applied alignment")
                    axes[j].set_ylabel(label)
                    axes[j].grid(alpha=.2)
                    axes[j].legend()
                for j,label in enumerate(("Diagnostic anchor fit","Diagnostic held-out check","Raw held-out check",
                                          "Applied anchor fit","Applied held-out check")):
                    if j>=3 and not has_norm:
                        continue
                    axes[2].plot(time,residuals[:,j],label=label)
                axes[2].set_ylabel("Point residual RMSE")
                axes[2].grid(alpha=.2)
                axes[2].legend(fontsize=7,ncol=2)
                axes[-1].set_xlabel("Elapsed time (s)")
                fig.suptitle(f"Episode {ep} | {side} | reference: {'calibration' if canonical else 'frame 0'}")
                fig.tight_layout()
                fig.savefig(output/"affine_drift"/f"episode_{ep:06d}_{side}.png",dpi=120)
                plt.close(fig)
    for side in SIDES:
        points=data[ids[0]][side]["points"]
        for j,(role,name,_) in enumerate(points):
            folder="probe_comparison" if role=="probes" else "inter_episode"
            plot_inter(output/folder/f"{side}_{name}.png",side,data,f"{name} ({role})",
                       lambda item,j=j:(item["raw"][:,j],item["normalized"][:,j]),has_norm)
        for i,j in pair_indices(points):
            label=f"{points[j][1]}-{points[i][1]}"
            plot_inter(output/"spatial_delta"/f"{side}_{i}_{j}.png",side,data,label,
                       lambda item,i=i,j=j:(item["raw"][:,j]-item["raw"][:,i],
                                            item["normalized"][:,j]-item["normalized"][:,i]),has_norm)
    if preview_ids:
        preview_comparison(cfg,ref,data,preview_ids,probe_times,output/"probe_comparison",has_norm)
    write_json(output/"summary.json",summary)
    print(f"Saved {output.resolve()}",flush=True)
    return summary


def parse_ids(value,total):
    return resolve_episode_ids(yaml.safe_load(value) if isinstance(value,str) and value.startswith("[") else value,total)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="experiments/geometry_flow/config.yaml")
    p.add_argument("--episodes",help='Override selected expert IDs: "0:40", "[0,2]", or all')
    p.add_argument("--references",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--normalization",choices=["raw","shift","scale","two","affine"],default="raw")
    p.add_argument("--calibration-episodes",help="Explicit reference-template episodes; disjoint preferred")
    p.add_argument("--min-anchor-gap",type=float,default=1e-3)
    p.add_argument("--preview-episodes",help="Subset of analysis IDs (default first three)")
    p.add_argument("--probe-times",type=float,nargs="+",help="Elapsed seconds for matched RGB/depth previews")
    p.add_argument("--no-previews",action="store_true",help="Skip RGB montages; retain all point plots")
    a=p.parse_args()
    cfg=load_config(a.config)
    from lerobot.datasets import LeRobotDatasetMetadata
    root=Path(cfg["data"]["dataset_root"]).expanduser().resolve()
    total=int(LeRobotDatasetMetadata(root.name,root=root).total_episodes)
    ids=parse_ids(a.episodes if a.episodes is not None else cfg["data"]["episode_ids"],total)
    calibration=parse_ids(a.calibration_episodes,total) if a.calibration_episodes else []
    previews=[] if a.no_previews else (parse_ids(a.preview_episodes,total) if a.preview_episodes else ids[:3])
    analyze(cfg,ids,load_config(a.references),a.output,normalization=a.normalization,
            calibration_ids=calibration,min_gap=a.min_anchor_gap,preview_ids=previews,probe_times=a.probe_times)
