"""Manual single-pair dual-anchor A1/A2/A3 comparison; offline, read-only."""
import argparse
import csv
from pathlib import Path
import numpy as np
import yaml

from ..common import SIDES, load_config, write_json
from ..reference_points import load_episode, open_rgb, rgb_frame, points_for, point_depth
from ..analyze_depth_consistency import read_points, parse_ids, pair_indices, num
from .dual_anchor import validate_pair, validate_patches, reference_gap, normalize_points


def longest_invalid(valid):
    longest=run=0
    for v in valid:
        run=0 if v else run+1
        longest=max(longest,run)
    return longest


def plot_intra(path, ep, side, item, gap_ref):
    import matplotlib.pyplot as plt
    time,raw,norm,points=item["time"],item["raw"],item["normalized"],item["points"]
    fig,axes=plt.subplots(3,2,figsize=(15,9),sharex=True,squeeze=False)
    for col,(name,arr) in enumerate((("Raw DA3",raw),("Dual-anchor",norm))):
        # Raw and normalized absolute values have different units. Use fixed
        # reference gap ONLY to express raw deltas in comparable anchor units.
        delta_arr=arr/gap_ref if col==0 else arr
        for j,(role,n,_) in enumerate(points):
            style={"anchors":"-","checks":":","probes":"--"}[role]
            axes[0,col].plot(time,arr[:,j],ls=style,label=f"{n} ({role})")
            axes[1,col].plot(time,delta_arr[:,j]-delta_arr[0,j],ls=style,label=n)
        for i,j in pair_indices(points):
            axes[2,col].plot(time,delta_arr[:,j]-delta_arr[:,i],label=f"{points[j][1]}-{points[i][1]}")
        axes[0,col].set_title(name)
        axes[0,col].set_ylabel("Raw depth" if col==0 else "Depth (anchor units)")
        axes[1,col].set_ylabel("Temporal delta (anchor units)")
        axes[2,col].set_ylabel("Spatial delta (anchor units)")
        axes[2,col].set_xlabel("Elapsed time (s)")
        for ax in axes[:,col]:
            ax.grid(alpha=.2)
            if ax.lines: ax.legend(fontsize=7,ncol=2)
    # Identical axis limits for comparable delta rows only.
    for row in (1,2):
        axes[row,1].sharey(axes[row,0])
        axes[row,0].relim(); axes[row,1].relim()
        axes[row,0].autoscale_view(); axes[row,1].autoscale_view()
    fig.suptitle(f"A1 | {side} | episode {ep} | raw deltas / fixed reference gap; normalized deltas per frame")
    fig.tight_layout()
    fig.savefig(path,dpi=120)
    plt.close(fig)


def plot_inter(path, side, data, label, value, gap_ref, is_delta=False):
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    ids=list(data)
    fig,axes=plt.subplots(2,2,figsize=(14,6),sharex=True,squeeze=False)
    cmap=plt.get_cmap("viridis")
    colors=Normalize(0,max(1,len(ids)-1))
    for k,ep in enumerate(ids):
        item=data[ep][side]
        t=item["time"]
        raw,aligned=value(item)
        for col,v in enumerate((raw/gap_ref if is_delta else raw,aligned)):
            axes[0,col].plot(t,v,color=cmap(colors(k)),alpha=.8,label=str(ep))
            delta=v-v[0]
            if col==0 and not is_delta: delta=delta/gap_ref
            axes[1,col].plot(t,delta,color=cmap(colors(k)),alpha=.8)
    for col in (0,1):
        axes[0,col].set_title("Raw DA3" if col==0 else "Dual-anchor")
        axes[0,col].set_ylabel("Anchor units" if col==1 or is_delta else "Raw depth")
        axes[1,col].set_ylabel("Change from frame 0 (anchor units)")
        axes[1,col].set_xlabel("Elapsed time (s), not task-stage aligned")
        for ax in axes[:,col]: ax.grid(alpha=.2)
    for row in ((0,1) if is_delta else (1,)):
        axes[row,1].sharey(axes[row,0])
        axes[row,0].relim(); axes[row,1].relim()
        axes[row,0].autoscale_view(); axes[row,1].autoscale_view()
    if len(ids)<=8: axes[0,0].legend(title="Episode",fontsize=7)
    else:
        ticks=np.unique(np.linspace(0,len(ids)-1,min(9,len(ids))).round().astype(int))
        bar=fig.colorbar(ScalarMappable(norm=colors,cmap=cmap),ax=axes.ravel().tolist(),ticks=ticks,fraction=.025,pad=.03)
        bar.ax.set_yticklabels([str(ids[i]) for i in ticks])
        bar.set_label("Episode")
    fig.suptitle(f"A2/A3 | {side} | {label} | raw deltas use fixed reference gap")
    fig.subplots_adjust(left=.1,right=.87 if len(ids)>8 else .96,bottom=.12,top=.87,wspace=.27,hspace=.25)
    fig.savefig(path,dpi=120)
    plt.close(fig)


def plot_validity(path, ep, side, item, gap_ref, ratio, *, unrestricted=False):
    import matplotlib.pyplot as plt
    t=item["time"]; gap=item["gap"]; valid=item["valid"]
    fig,axes=plt.subplots(3,1,figsize=(10,7),sharex=True)
    axes[0].plot(t,gap,label="a2-a1")
    if unrestricted:
        axes[0].axhline(0,ls=":",color="red",label="Zero gap (undefined)")
        axes[0].axhline(gap_ref,ls="--",label="Display-only gap magnitude")
    else:
        axes[0].axhline(gap_ref,ls="--",label="Reference gap")
        axes[0].axhline(max(1e-8,gap_ref*ratio),ls=":",color="red",label="Minimum valid gap")
    axes[0].scatter(t[~valid],gap[~valid],s=9,c="red",label="Invalid")
    axes[0].set_ylabel("Raw gap"); axes[0].legend()
    axes[1].plot(t,item["coeff"][:,0],label="a=1/gap")
    axes[1].set_ylabel("Scale"); axes[1].legend()
    axes[2].plot(t,item["coeff"][:,1],label="b=-a1/gap")
    axes[2].set_ylabel("Shift"); axes[2].legend()
    axes[2].set_xlabel("Elapsed time (s)")
    for ax in axes: ax.grid(alpha=.2)
    fig.suptitle(f"{side} | episode {ep} | invalid {np.mean(~valid):.1%} | negative gap {np.mean(gap<0):.1%}")
    fig.tight_layout(); fig.savefig(path,dpi=120); plt.close(fig)


def preview_comparison(cfg, ref, data, preview_ids, times, output, has_norm):
    """Matched elapsed-time RGB/raw/aligned point overlays; not physical correspondences."""
    import matplotlib.pyplot as plt
    from ..reference_points import draw_points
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
                aligned=(raw-item['raw'][i,0])/item['gap'][i] if item['valid'][i] else None
                rgb=rgb_frame(datasets[ep],meta,side,i)
                if not np.isfinite(raw).all() or (aligned is not None and not np.isfinite(aligned).all()):
                    raise ValueError(f"Nonfinite preview map: {ep}/{side}/{i}")
                frames.append((ep,i,clock[i],rgb,raw,aligned))
                rows.append({"side":side,"requested_time_s":float(t),"episode":ep,"frame":i,
                             "actual_time_s":float(clock[i]),"aligned_valid":bool(aligned is not None)})
            # Fixed color limits across compared episodes separately in each representation.
            # Raw depth units and dimensionless anchor units are not interchangeable.
            limits={}
            for col in (4,5):
                maps=[f[col] for f in frames if f[col] is not None]
                if maps:
                    limits[col]=(min(float(m.min()) for m in maps),max(float(m.max()) for m in maps))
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
                    title="Raw DA3 (raw units)" if col==1 else "Dual-anchor (anchor units)"
                    if m is None:
                        ax.text(.5,.5,"Invalid alignment",ha="center",va="center",transform=ax.transAxes)
                    else:
                        lo,hi=limits[col+3]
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



def analyze(cfg, ids, references, output, *, gap_reference_ids=None, min_gap_ratio=.3,
            preview_ids=(), probe_times=None, unrestricted=False):
    import matplotlib
    matplotlib.use("Agg")
    ref=validate_pair(references)
    ids=list(ids)
    refs=list(ids if gap_reference_ids is None else gap_reference_ids)
    if not ids or not refs or len(set(ids))!=len(ids) or len(set(refs))!=len(refs):
        raise ValueError("Unique nonempty analysis and gap-reference episode IDs required")
    if not unrestricted and (not np.isfinite(min_gap_ratio) or not 0<min_gap_ratio<=1):
        raise ValueError("min_gap_ratio must be in (0,1]")
    if not set(preview_ids).issubset(ids):
        raise ValueError("Preview IDs must belong to analysis set")
    output=Path(output).expanduser()
    if output.exists(): raise FileExistsError(output)
    data={ep:read_points(cfg,ref,ep) for ep in dict.fromkeys(ids+refs)}
    for ep,item in data.items():
        for side in SIDES:
            validate_patches(ref,side,item[side]["shape"])
            first=data[ids[0]][side]
            if (item[side]["shape"]!=first["shape"] or
                item[side]["meta"]["rgb_shapes"][side]!=first["meta"]["rgb_shapes"][side]):
                raise ValueError(f"Image shape differs: {ep}/{side}")
    gaps={side:reference_gap([data[ep][side]["raw"] for ep in refs],unrestricted=unrestricted) for side in SIDES}
    data={ep:data[ep] for ep in ids}
    output.mkdir(parents=True,exist_ok=False)
    for folder in ("intra_episode","inter_episode","spatial_delta","probe_comparison","anchor_validity"):
        (output/folder).mkdir()
    (output/"reference_points.yaml").write_text(yaml.safe_dump(references,sort_keys=False),encoding="utf-8")
    summary={"method":"dual_anchor","episodes":ids,"gap_reference_episodes":refs,
             "gap_reference_overlap":sorted(set(ids)&set(refs)),"reference_gap":gaps,
             "gap_check":"unrestricted" if unrestricted else "strict",
             "reference_gap_policy":"median of per-episode nonzero absolute gaps; all-zero fallback 1 for display only" if unrestricted else "signed episode-balanced median",
             "min_gap_ratio":None if unrestricted else min_gap_ratio,
             "pair":{"left":["a1","a2"],"right":["a1","a2"]},
             "note":("Unrestricted: negative and arbitrarily small nonzero gaps allowed; reference gap is only a raw-delta display unit. Negative gaps reverse depth ordering. "
                     if unrestricted else "Strict: reference gap is a validity gate and raw-delta display unit. ")+
                    "Normalization uses the current frame only. No clip/fallback. Analysis overlap is descriptive. Check/probe patches are not fitted.",
             "episodes_by_side":{},"totals":{}}
    totals={s:{"frames":0,"invalid":0,"negative_gap_frames":0,"zero_gap_frames":0} for s in SIDES}
    with (output/"point_depth.csv").open("w",newline="") as pf, (output/"spatial_delta"/"pairs.csv").open("w",newline="") as sf, (output/"anchor_validity"/"frames.csv").open("w",newline="") as af:
        pw,sw,aw=csv.writer(pf),csv.writer(sf),csv.writer(af)
        pw.writerow(["episode","side","frame","time_s","role","point","used_for_fit","valid","raw","normalized","raw_delta_t0","raw_delta_t0_ref_units","normalized_delta_t0"])
        sw.writerow(["episode","side","frame","time_s","point_i","point_j","valid","raw_j_minus_i","raw_delta_ref_units","normalized_j_minus_i"])
        aw.writerow(["episode","side","frame","time_s","a1","a2","gap","reference_gap","valid","reason","scale","shift"])
        for ep in ids:
            summary["episodes_by_side"][str(ep)]={}
            for side in SIDES:
                item=data[ep][side]
                raw,t,points=item["raw"],item["time"],item["points"]
                norm,coeff,gap,valid,reasons=normalize_points(raw,gaps[side],min_gap_ratio,unrestricted=unrestricted)
                item.update(normalized=norm,coeff=coeff,gap=gap,valid=valid)
                for i,time in enumerate(t):
                    aw.writerow([ep,side,i,float(time),num(raw[i,0]),num(raw[i,1]),num(gap[i]),gaps[side],bool(valid[i]),reasons[i],num(coeff[i,0]),num(coeff[i,1])])
                    for j,(role,name,_) in enumerate(points):
                        delta=raw[i,j]-raw[0,j]
                        pw.writerow([ep,side,i,float(time),role,name,j<2,bool(valid[i]),num(raw[i,j]),num(norm[i,j]),num(delta),num(delta/gaps[side]),num(norm[i,j]-norm[0,j])])
                    for u,v in pair_indices(points):
                        delta=raw[i,v]-raw[i,u]
                        sw.writerow([ep,side,i,float(time),points[u][1],points[v][1],bool(valid[i]),num(delta),num(delta/gaps[side]),num(norm[i,v]-norm[i,u])])
                counts={str(r):int(np.sum(reasons==r)) for r in set(reasons) if r}
                nbad=int((~valid).sum())
                totals[side]["frames"]+=len(t);totals[side]["invalid"]+=nbad
                negative=int(np.sum(gap<0))
                zero=int(np.sum(gap==0))
                totals[side]["negative_gap_frames"]+=negative
                totals[side]["zero_gap_frames"]+=zero
                summary["episodes_by_side"][str(ep)][side]={"frames":len(t),"invalid_frames":nbad,
                    "negative_gap_frames":negative,"zero_gap_frames":zero,
                    "invalid_rate":nbad/len(t),"longest_invalid_run_frames":longest_invalid(valid),
                    "invalid_reasons":counts,"frame_zero_valid":bool(valid[0])}
                plot_intra(output/"intra_episode"/f"episode_{ep:06d}_{side}.png",ep,side,item,gaps[side])
                plot_validity(output/"anchor_validity"/f"episode_{ep:06d}_{side}.png",ep,side,item,gaps[side],min_gap_ratio,unrestricted=unrestricted)
            print(f"Analyzed episode {ep}",flush=True)
    for side in SIDES:
        points=data[ids[0]][side]["points"]
        for j,(role,name,_) in enumerate(points):
            folder="probe_comparison" if role=="probes" else "inter_episode"
            plot_inter(output/folder/f"{side}_{name}.png",side,data,f"{name} ({role})",
                       lambda item,j=j:(item["raw"][:,j],item["normalized"][:,j]),gaps[side])
        for i,j in pair_indices(points):
            plot_inter(output/"spatial_delta"/f"{side}_{i}_{j}.png",side,data,
                       f"{points[j][1]}-{points[i][1]}",
                       lambda item,i=i,j=j:(item["raw"][:,j]-item["raw"][:,i],
                                           item["normalized"][:,j]-item["normalized"][:,i]),gaps[side],True)
        totals[side]["invalid_rate"]=totals[side]["invalid"]/totals[side]["frames"]
        summary["totals"][side]=totals[side]
    if preview_ids:
        preview_comparison(cfg,ref,data,preview_ids,probe_times,output/"probe_comparison",True)
    write_json(output/"summary.json",summary)
    print(f"Saved {output.resolve()} | invalid rates: "+", ".join(f"{s}={totals[s]['invalid_rate']:.2%}" for s in SIDES),flush=True)
    return summary


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="experiments/geometry_flow/config.yaml")
    p.add_argument("--episodes",help='Selected successful episode IDs, e.g. "0:40"')
    p.add_argument("--references",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--gap-reference-episodes",help="Fixed guard reference IDs; default analysis IDs (descriptive)")
    p.add_argument("--min-gap-ratio",type=float,default=.3)
    p.add_argument("--allow-unstable-pair",action="store_true",help="Disable signed reference and minimum gap checks; keep exact-zero/nonfinite protection")
    p.add_argument("--preview-episodes",help="Subset of analysis IDs (default first three)")
    p.add_argument("--probe-times",type=float,nargs="+")
    p.add_argument("--no-previews",action="store_true")
    a=p.parse_args()
    cfg=load_config(a.config)
    from lerobot.datasets import LeRobotDatasetMetadata
    root=Path(cfg["data"]["dataset_root"]).expanduser().resolve()
    total=int(LeRobotDatasetMetadata(root.name,root=root).total_episodes)
    ids=parse_ids(a.episodes if a.episodes is not None else cfg["data"]["episode_ids"],total)
    refs=parse_ids(a.gap_reference_episodes,total) if a.gap_reference_episodes else ids
    previews=[] if a.no_previews else (parse_ids(a.preview_episodes,total) if a.preview_episodes else ids[:3])
    analyze(cfg,ids,load_config(a.references),a.output,gap_reference_ids=refs,min_gap_ratio=a.min_gap_ratio,
            preview_ids=previews,probe_times=a.probe_times,unrestricted=a.allow_unstable_pair)
