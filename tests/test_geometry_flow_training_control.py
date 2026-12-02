import json
import numpy as np
import pytest
import torch

from experiments.geometry_flow.extract_features import split_episodes
from experiments.geometry_flow.train import resolve_epochs, validate_cached_split, train


def test_epoch_config():
    assert resolve_epochs(3) == {"left": 3, "right": 3}
    assert resolve_epochs({"left": 1, "right": 2}) == {"left": 1, "right": 2}
    for value in (0, True, 1.5, {"left": 1}, {"left": 0, "right": 2}):
        with pytest.raises(ValueError):
            resolve_epochs(value)


def test_zero_validation_split():
    assert split_episodes([3, 1, 2], 0, 42) == ([1, 2, 3], [])
    assert split_episodes([1], 0, 42) == ([1], [])
    for ratio in (-.1, 1, float("nan"), False):
        with pytest.raises(ValueError):
            split_episodes([1, 2], ratio, 42)
    with pytest.raises(ValueError):
        split_episodes([], 0, 42)
    train_ids, val_ids = split_episodes(list(range(40)), .2, 42)
    assert (len(train_ids), len(val_ids)) == (32, 8)
    assert not set(train_ids) & set(val_ids)


def test_cached_split():
    meta = {"train_ids": [0, 1], "val_ids": [2]}
    assert validate_cached_split(meta, .2, 42)
    with pytest.raises(ValueError, match="cache val_ratio mismatch"):
        validate_cached_split(meta, 0, 42)
    assert not validate_cached_split({"train_ids": [0, 1, 2], "val_ids": []}, 0, 42)


def make_config(tmp_path, ratio, epochs, mode):
    root = tmp_path / "features"
    root.mkdir()
    train_ids, val_ids = split_episodes([0, 1, 2], ratio, 42)
    meta = {"train_ids": train_ids, "val_ids": val_ids, "val_ratio": ratio,
            "expert": {"fps": 30}, "roi": {"left": None, "right": None},
            "feature_dim": 4, "state_dim": 6}
    (root / "meta.json").write_text(json.dumps(meta))
    np.savez(root / "preprocess.npz", joint_mean=np.zeros(6, dtype=np.float32),
             joint_std=np.ones(6, dtype=np.float32))
    rng = np.random.default_rng(42)
    for ep in train_ids + val_ids:
        folder = root / f"episode_{ep:06d}"
        folder.mkdir()
        for key, dim in (("geometry_left", 4), ("geometry_right", 4), ("joint_state", 6)):
            np.save(folder / f"{key}.npy", rng.normal(size=(6, dim)).astype(np.float32))
    return {
        "data": {"feature_root": str(root), "seed": 42, "val_ratio": ratio},
        "encoder": {"feature_dim": 4, "roi": meta["roi"]},
        "temporal": {"window_size": 2, "sampling_stride": 1,
                     "window_stride": 1, "rollout_frequency": 30},
        "flow": {"layers": 2, "hidden_dim": 16, "residual_blocks": 1},
        "training": {"device": "cpu", "batch_size": 8, "learning_rate": .001,
                     "epochs": epochs, "save_checkpoint": mode,
                     "output": str(tmp_path / "models")},
    }


def test_no_val_independent_epochs(tmp_path, monkeypatch):
    pytest.importorskip("nflows")
    import importlib
    module = importlib.import_module("experiments.geometry_flow.train")
    from pathlib import Path
    cfg = make_config(tmp_path, 0, {"left": 1, "right": 3}, "last")
    original_dataset = module.GeometryDataset
    original_epoch = module.run_epoch
    calls = []
    frozen = {}

    def dataset(root, temporal, split):
        assert split == "train"
        return original_dataset(root, temporal, split)

    def run_epoch(model, loader, device, optimizers=None, *, active_sides=None):
        assert optimizers is not None
        calls.append(tuple(active_sides))
        # Check that an inactive arm is not even passed through log_prob.
        if "left" not in active_sides:
            def forbidden(*args, **kwargs):
                raise AssertionError("inactive left arm evaluated")
            monkeypatch.setattr(model.flows["left"], "log_prob", forbidden)
        result = original_epoch(model, loader, device, optimizers, active_sides=active_sides)
        current = model.flows["left"].state_dict()
        if not frozen:
            frozen.update({k: v.clone() for k, v in current.items()})
        else:
            for k, v in current.items():
                torch.testing.assert_close(v, frozen[k], rtol=0, atol=0)
        return result

    monkeypatch.setattr(module, "GeometryDataset", dataset)
    monkeypatch.setattr(module, "run_epoch", run_epoch)
    train(cfg)
    out = Path(cfg["training"]["output"])
    assert calls == [("left", "right"), ("right",), ("right",)]
    assert (out / "last_left.pt").is_file()
    assert (out / "last_right.pt").is_file()
    assert not (out / "best_val_nll.json").exists()
    assert not list(out.glob("best_*.pt"))
    rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert all("val_nll" not in row for row in rows)
    assert rows[-1]["train_nll"]["left"] is None
    saved = torch.load(out / "last_left.pt", weights_only=True)
    for k, v in frozen.items():
        torch.testing.assert_close(saved[k], v, rtol=0, atol=0)


def test_best_requires_val(tmp_path):
    cfg = make_config(tmp_path, 0, 1, "best")
    with pytest.raises(ValueError, match="requires validation"):
        train(cfg)


@pytest.mark.parametrize("mode", ["best", "last"])
def test_existing_validation_modes(tmp_path, mode):
    pytest.importorskip("nflows")
    from pathlib import Path
    cfg = make_config(tmp_path, .2, 1, mode)
    train(cfg)
    out = Path(cfg["training"]["output"])
    assert (out / f"{mode}_left.pt").is_file()
    assert (out / f"{mode}_right.pt").is_file()
    assert (out / "best_val_nll.json").is_file()
    row = json.loads((out / "metrics.jsonl").read_text())
    assert set(row["val_nll"]) == {"left", "right"}
