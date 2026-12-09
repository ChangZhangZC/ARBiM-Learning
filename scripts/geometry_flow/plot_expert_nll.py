"""Plot per-arm reference and held-out successful expert NLL, no threshold fitting."""
import argparse
import os
from pathlib import Path
import numpy as np
import yaml
from tqdm import tqdm
from arbim.data.prepare_geometry import open_expert, open_episode
from arbim.geometry_flow.detector import GeometryMonitor
from arbim.geometry_flow.dataset import expert_stride, resolve_episode_ids

def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-dir",required=True)
    p.add_argument("--dataset-root",help="Override root of the SAME reference dataset")
    p.add_argument("--calibration-ids",required=True,help='Explicit successful held-out list or half-open range, e.g. "100:110"')
    p.add_argument("--inference-stride",type=int,default=16)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--da3-device")
    p.add_argument("--output",required=True)
    return p.parse_args()

def parse_calibration_ids(raw, total_episodes):
    """Keep CLI ranges as strings; YAML 1.1 can interpret 40:50 as an integer."""
    raw = raw.strip()
    if raw == "all":
        raise ValueError("Choose explicit successful held-out episodes")
    selection = yaml.safe_load(raw) if raw.startswith("[") else raw
    return resolve_episode_ids(selection, total_episodes)


def score_expert_episode(ds, ep, fps, monitor):
    temporal=monitor.contract["temporal"]
    freq=float(temporal["rollout_frequency"])
    expert_stride(temporal,fps)
    expert_stride(dict(temporal,sampling_stride=monitor.history.inference_stride),fps)
    max_step=int(np.floor((len(ds)-1)*freq/fps+1e-7))
    monitor.reset()
    steps, scores=[], {"left":[], "right":[]}
    previous=None
    for step in range(max_step+1):
        if not monitor.needs_observation(step):
            continue
        x=step*fps/freq
        frame=int(round(x))
        if not np.isclose(x,frame,atol=1e-6,rtol=0) or frame>=len(ds):
            raise ValueError("Expert FPS cannot represent detection sample exactly")
        row=ds[frame]
        if int(row["episode_index"])!=ep or int(row["frame_index"])!=frame:
            raise ValueError("Episode/frame ordering mismatch")
        timestamp=float(row["timestamp"])
        if not np.isfinite(timestamp):
            raise ValueError("Invalid timestamp")
        if previous is not None and not np.isclose(timestamp-previous[1],(frame-previous[0])/fps,atol=1e-4,rtol=1e-3):
            raise ValueError("Expert timestamp mismatch")
        previous=(frame,timestamp)
        score=monitor.observe(row,step)
        if score is None:
            continue
        steps.append(step)
        for side in scores:
            scores[side].append(score[f"{side}_nll"])
    if not steps:
        raise ValueError(f"Episode {ep} has no complete detection")
    return steps,scores

def main():
    a=parse_args()
    out=Path(a.output)
    if out.suffix.lower()!=".png" or out.exists():
        raise ValueError("Choose a new PNG output path")
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
    monitor=GeometryMonitor(a.model_dir,a.device,a.da3_device,
                            inference_stride=a.inference_stride)
    meta=monitor.meta
    expert=monitor.expert
    references=meta["train_ids"]
    data={"dataset_root":a.dataset_root or expert["dataset_root"],"episode_ids":references,
          "state_key":expert["state_key"],"cameras":expert["camera_keys"]}
    root,dsmeta,refs=open_expert(data)
    held=parse_calibration_ids(a.calibration_ids,int(dsmeta.total_episodes))
    if set(held)&(set(refs)|set(meta["val_ids"])):
        raise ValueError("Held-out IDs overlap training or validation")
    if float(dsmeta.fps)!=float(expert["fps"]) or dsmeta.features[expert["state_key"]].get("names")!=expert["state_names"]:
        raise ValueError("Expert FPS or joint names differ from checkpoint")
    print("[NLL] Caller must verify all selected episodes are successful and dataset matches checkpoint",flush=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,1,figsize=(12,8),sharex=True)
    try:
        for label,ids,color in (("reference",refs,"tab:blue"),("held-out expert",held,"tab:green")):
            with tqdm(ids,desc=f"[NLL] {label}",unit="episode",dynamic_ncols=True,mininterval=0.5) as progress:
                for j,ep in enumerate(progress):
                    progress.set_postfix(id=ep,refresh=False)
                    ds=open_episode(root,data,ep)
                    steps,scores=score_expert_episode(ds,ep,float(dsmeta.fps),monitor)
                    for i,side in enumerate(("left","right")):
                        axes[i].plot(steps,scores[side],color=color,alpha=.30,linewidth=1.2,label=label if j==0 else None)
                    progress.set_postfix(id=ep,samples=len(steps),refresh=False)
        for ax,side in zip(axes,("left","right")):
            ax.set_ylabel(f"{side} NLL")
            ax.grid(alpha=.2)
            ax.legend()
        axes[-1].set_xlabel("Environment step (detection tick)")
        fig.suptitle("Expert reference and held-out NLL")
        fig.tight_layout()
        out.parent.mkdir(parents=True,exist_ok=True)
        fig.savefig(out,dpi=160)
    finally:
        plt.close(fig)
    print(f"[NLL] saved {out}",flush=True)

if __name__=="__main__":
    main()
