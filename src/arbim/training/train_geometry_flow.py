"""Fit independent left/right flows on successful expert windows."""
import argparse
from pathlib import Path
import time
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml
from arbim.data.prepare_geometry import prepare_geometry
from arbim.geometry_flow.dataset import GeometryDataset, split_episodes
from arbim.geometry_flow.model import make_flow, use_geometry_history
from arbim.geometry_flow.checkpoint import SIDES

def load_config(path):
    return yaml.safe_load(Path(path).read_text())

def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")

def resolve_epochs(value):
    """Preserve scalar epochs; allow exact positive integer counts per arm."""
    if type(value) is int:
        value = {side:value for side in SIDES}
    if not isinstance(value,dict) or set(value) != set(SIDES):
        raise ValueError("training.epochs must be a positive integer or {left, right}")
    if any(type(n) is not int or n < 1 for n in value.values()):
        raise ValueError("training.epochs must contain positive integers")
    return {side:value[side] for side in SIDES}


def validate_cached_split(meta, ratio, seed):
    """The cached split determines which data fitted PCA and state statistics."""
    train_ids, val_ids = meta["train_ids"], meta["val_ids"]
    ids = train_ids + val_ids
    if len(set(ids)) != len(ids) or not train_ids:
        raise ValueError("Invalid cached episode split")
    expected_train, expected_val = split_episodes(ids, ratio, seed)
    # A different training seed is permitted for an existing feature cache.
    # Check split sizes (legacy caches lack val_ratio), not the random IDs.
    if (len(train_ids) != len(expected_train) or len(val_ids) != len(expected_val)
            or ("val_ratio" in meta and meta["val_ratio"] != ratio)):
        raise ValueError("Feature cache val_ratio mismatch; regenerate features in a new feature_root")
    return bool(val_ids)


def run_epoch(model,loader,device,optimizers=None, *, active_sides=None):
    training=optimizers is not None
    model.train(training)
    active_sides = tuple(SIDES if active_sides is None else active_sides)
    total={s:0.0 for s in active_sides}
    count=0
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch={k:v.to(device) for k,v in batch.items()}
            scores=model.scores(**batch,active_sides=active_sides)
            for side,score in scores.items():
                loss=score.mean()
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite {side} NLL")
                if training:
                    optimizers[side].zero_grad(set_to_none=True)
                    loss.backward()
                    optimizers[side].step()
                total[side]+=float(score.detach().sum())
            count+=len(batch["joint"])
    return {s:v/count for s,v in total.items()}

def train(cfg):
    d,tc,tr=cfg["data"],cfg["temporal"],cfg["training"]
    use_geometry_history(tc)
    save_checkpoint=tr.get("save_checkpoint","best")
    if save_checkpoint not in ("best","last"):
        raise ValueError("training.save_checkpoint must be best or last")
    epochs=resolve_epochs(tr["epochs"])
    if d["val_ratio"] == 0 and save_checkpoint == "best":
        raise ValueError("training.save_checkpoint=best requires validation; use last when val_ratio=0")
    torch.manual_seed(d["seed"])
    np.random.seed(d["seed"])
    out=Path(tr["output"]).expanduser()
    if out.exists():
        raise FileExistsError(out)
    print(f"[CONFIG] temporal={tc} epochs={epochs} checkpoint={save_checkpoint}", flush=True)
    episodes,meta,params=prepare_geometry(cfg)
    has_val=bool(meta["val_ids"])
    trainset=GeometryDataset(episodes,meta,params,tc,"train")
    valset=GeometryDataset(episodes,meta,params,tc,"val") if has_val else None
    print(f"[DATA] train windows={len(trainset)} validation windows={len(valset) if has_val else 0}",flush=True)
    if meta["roi"] != cfg["encoder"]["roi"] or meta["feature_dim"] != cfg["encoder"]["feature_dim"]:
        raise ValueError("Feature config mismatch; regenerate feature cache")
    device=torch.device(tr["device"])
    model=make_flow(tc,meta["feature_dim"],meta["state_dim"],cfg["flow"]).to(device)
    opts={s:torch.optim.Adam(f.parameters(),lr=tr["learning_rate"]) for s,f in model.flows.items()}
    train_loader=DataLoader(trainset,batch_size=tr["batch_size"],shuffle=True)
    val_loader=DataLoader(valset,batch_size=tr["batch_size"],shuffle=False) if has_val else None
    out=Path(tr["output"]).expanduser()
    out.mkdir(parents=True,exist_ok=False)
    np.savez(out/"preprocess.npz",**params)
    contract={"experiment":"geometry_flow","feature_meta":meta,"temporal":tc,"flow":cfg["flow"],"expert_stride":trainset.stride,
              "training_control":{"epochs":epochs,"save_checkpoint":save_checkpoint,"val_ratio":d["val_ratio"]}}
    write_json(out/"contract.json",contract)
    best={s:float("inf") for s in opts}
    print("[5/5] Flow training",flush=True)
    with (out/"metrics.jsonl").open("w") as log:
        for epoch in range(1,max(epochs.values())+1):
            started=time.perf_counter()
            active_sides=tuple(s for s in SIDES if epoch <= epochs[s])
            train_loss=run_epoch(model,train_loader,device,opts,active_sides=active_sides)
            val_loss=(run_epoch(model,val_loader,device,active_sides=active_sides)
                      if has_val else None)
            for s in active_sides:
                if has_val and val_loss[s] < best[s]:
                    best[s]=val_loss[s]
                    if save_checkpoint == "best":
                        torch.save(model.flows[s].state_dict(),out/f"best_{s}.pt")
                        print(f"[CHECKPOINT] best_{s}.pt val={val_loss[s]:.6f}",flush=True)
                if save_checkpoint == "last" and epoch == epochs[s]:
                    torch.save(model.flows[s].state_dict(),out/f"last_{s}.pt")
                    print(f"[CHECKPOINT] last_{s}.pt",flush=True)
            row={"epoch":epoch,"train_nll":{s:train_loss.get(s) for s in SIDES}}
            if has_val:
                row["val_nll"]={s:val_loss.get(s) for s in SIDES}
            log.write(json.dumps(row,allow_nan=False)+"\n")
            log.flush()
            details=[]
            for s in SIDES:
                if s not in active_sides:
                    details.append(f"{s} {epochs[s]}/{epochs[s]} COMPLETED")
                else:
                    val_text=f" val={val_loss[s]:.6f}" if has_val else " val=disabled"
                    status=" COMPLETED" if epoch==epochs[s] else ""
                    details.append(f"{s} {epoch}/{epochs[s]} train={train_loss[s]:.6f}"+val_text+status)
            print(f"[EPOCH {epoch}/{max(epochs.values())}] "+" | ".join(details)+f" | {time.perf_counter()-started:.2f}s",flush=True)
    # Expert validation is diagnostic, not a calibrated rollout failure threshold.
    if has_val:
        write_json(out/"best_val_nll.json",best)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/geometry_flow/train.yaml")
    train(load_config(p.parse_args().config))
