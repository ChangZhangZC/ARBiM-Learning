"""Fit arm-local flows using the mature Geometry Flow training config."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from arbim.data.prepare_geometry import prepare_geometry
from arbim.geometry_flow.dataset import GeometryDataset
from arbim.training.train_geometry_flow import load_config, resolve_epochs, run_epoch, write_json
from .local import EXPERIMENT, LocalFlow


def train(cfg):
    data, tc, tr = cfg["data"], cfg["temporal"], cfg["training"]
    epochs = resolve_epochs(tr["epochs"])
    save = tr.get("save_checkpoint", "best")
    if save not in ("best", "last") or (save == "best" and not data["val_ratio"]):
        raise ValueError("Select last or enable validation for best checkpoints")
    if "cross_arm_weight" in cfg["flow"]:
        raise ValueError("Remove cross_arm_weight. Arm-local flows always take exactly 8D.")
    out = Path(tr["output"]).expanduser()
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(data["seed"])
    np.random.seed(data["seed"])
    episodes, meta, params = prepare_geometry(cfg)
    trainset = GeometryDataset(episodes, meta, params, tc, "train")
    train_loader = DataLoader(trainset, batch_size=tr["batch_size"], shuffle=True)
    val_loader = None
    if meta["val_ids"]:
        val_loader = DataLoader(GeometryDataset(episodes, meta, params, tc, "val"),
                                batch_size=tr["batch_size"], shuffle=False)
    contract = dict(experiment=EXPERIMENT, feature_meta=meta, temporal=tc, flow=cfg["flow"],
                    expert_stride=trainset.stride, context_dim_per_frame=8,
                    training_control=dict(epochs=epochs, save_checkpoint=save, val_ratio=data["val_ratio"]))
    torch.manual_seed(data["seed"])
    np.random.seed(data["seed"])
    device = torch.device(tr["device"])
    model = LocalFlow(contract).to(device)
    opts = {s: torch.optim.Adam(f.parameters(), lr=tr["learning_rate"]) for s, f in model.flows.items()}
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "contract.json", contract)
    write_json(out / "config.json", cfg)
    np.savez(out / "preprocess.npz", **params)
    best = {s: float("inf") for s in opts}
    print(f"[5/5] Arm-local 8D | windows={len(trainset)} | {epochs} | {out}", flush=True)
    with (out / "metrics.jsonl").open("w") as log:
        for epoch in range(1, max(epochs.values()) + 1):
            active = tuple(s for s in opts if epoch <= epochs[s])
            loss = run_epoch(model, train_loader, device, opts, active_sides=active)
            val = run_epoch(model, val_loader, device, active_sides=active) if val_loader else {}
            for s in active:
                improved = s in val and val[s] < best[s]
                if improved:
                    best[s] = val[s]
                if (save == "best" and improved) or (save == "last" and epoch == epochs[s]):
                    torch.save(model.flows[s].state_dict(), out / f"{save}_{s}.pt")
            row = dict(epoch=epoch, train_nll=loss, val_nll=val)
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(f"[EPOCH {epoch}/{max(epochs.values())}] train={loss} val={val}", flush=True)
    if val_loader:
        write_json(out / "best_val_nll.json", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config") / "train.yaml"))
    parser.add_argument("--output", help="Override training.output when reusing a baseline YAML")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.output:
        cfg["training"]["output"] = args.output
    train(cfg)
