"""Synthetic windows with real nflows, standardization, checkpoint IO and recheck."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from arbim.envs.duobench import RCS_NAMES
from arbim.geometry_flow.checkpoint import SIDES
from arbim.training.train_geometry_flow import load_config
from ..evaluation.history_restore import FrozenHistory
from . import local, train


def fixture(path):
    cfg = load_config(Path(__file__).with_name("train.yaml"))
    cfg["training"].update(output=str(path), device="cpu", epochs={"left": 2, "right": 1}, batch_size=8)
    cfg["temporal"].update(window_size=3, sampling_stride=1)
    cfg["flow"].update(layers=2, hidden_dim=12, residual_blocks=1)
    cfg["encoder"]["feature_dim"] = 2
    expert = dict(state_key="observation.state", state_names=RCS_NAMES, fps=30, da3_model="stub",
                  camera_keys=cfg["data"]["cameras"], rgb_shapes={s: [4, 4, 3] for s in SIDES})
    meta = dict(train_ids=[0], val_ids=[1], state_dim=16, feature_dim=2,
                expert=expert, roi=cfg["encoder"]["roi"])
    rng = np.random.default_rng(43)
    episodes = {i: {k: rng.normal(size=(10, dim)).astype("f") for k, dim in
                    (("joint", 16), ("left", 2), ("right", 2))} for i in (0, 1)}
    params = dict(joint_mean=np.zeros(16, "f"), joint_std=np.ones(16, "f"))
    for s in SIDES:
        params[s + "_components"] = np.eye(2, dtype="f")
        for k in ("_pca_mean", "_mean", "_std"):
            params[s + k] = np.full(2, float(k == "_std"), dtype="f")
    return cfg, (episodes, meta, params)


class TestLocal(unittest.TestCase):
    def test_native_scores_and_handback(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model"
            cfg, data = fixture(path)
            with patch.object(train, "prepare_geometry", return_value=data):
                train.train(cfg)
            with patch.object(local, "DepthEstimator", return_value=lambda x: x[..., 0]), \
                    patch.object(local, "DepthEncoder", return_value=lambda d, roi: d[:1, :2].astype("f")):
                m = local.LocalMonitor(path, "cpu", capture=True, inference_stride=1)
            self.assertEqual(m.checkpoint_mode, "best")
            self.assertEqual(len((path / "metrics.jsonl").read_text().splitlines()), 2)
            obs = {k: np.zeros((4, 4, 3), "uint8") for k in m.expert["camera_keys"].values()}
            obs["observation.state"] = np.zeros(16, "f")
            for i in range(3):
                original = m.observe(obs, i)
            frozen = FrozenHistory(m, 2)
            for side, other in (("left", "right"), ("right", "left")):
                q = obs["observation.state"].copy()
                q[local.SLICES[side]] = 4.
                key = m.expert["camera_keys"][side]
                for change in ({"observation.state": q}, {key: np.full_like(obs[key], 3)}):
                    score = frozen.replace_last(m, {**obs, **change})
                    self.assertEqual(original[other + "_nll"], score[other + "_nll"])
                    self.assertNotEqual(original[side + "_nll"], score[side + "_nll"])
            self.assertEqual(original, frozen.replace_last(m, obs))
            self.assertTrue(m.observe(obs, 3)["ready"])
            contract = json.loads((path / "contract.json").read_text())
            contract["feature_meta"]["expert"]["state_names"].reverse()
            with self.assertRaises(ValueError):
                local.LocalFlow(contract)

    def test_all_frames_both_modes(self):
        cfg, (_, meta, _) = fixture("unused")
        q, l, r = torch.randn(4, 3, 16), torch.randn(4, 3, 2), torch.randn(4, 3, 2)
        for history in (True, False):
            cfg["temporal"]["use_geometry_history"] = history
            model = local.LocalFlow(dict(cfg, experiment=local.EXPERIMENT, feature_meta=meta))
            scores = model.scores(l, r, q)
            for side in SIDES:
                changed = q.clone()
                changed[..., local.SLICES[side]] += 10
                alt = model.scores(l + 5 if side == "left" else l, r + 5 if side == "right" else r, changed)
                other = "left" if side == "right" else "right"
                self.assertTrue(torch.equal(scores[other], alt[other]))
