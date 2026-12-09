import numpy as np
import pytest
import torch

from experiments.geometry_flow.threshold.extract_nll import (
    score_episode, validate_calibration, validate_reference, sample_indices,
)
from experiments.geometry_flow.common import write_json


class FakeFlow:
    def scores(self, left, right, joint):
        # Distinguishable outputs; inspect the exact history fed to the flow.
        assert left.shape == right.shape == (1, 3, 2)
        assert joint.shape == (1, 3, 1)
        return {"left": left.sum((1, 2)) + joint.sum((1, 2)),
                "right": right.sum((1, 2)) - joint.sum((1, 2))}


class FakeEncoder:
    def __call__(self, x, roi):
        return np.asarray(x, dtype=np.float32).reshape(1, 2)


def fixture_episode(folder, n=13, fps=60):
    folder.mkdir()
    q = np.arange(n, dtype=np.float32)[:, None]
    left = np.repeat(q, 2, axis=1)
    right = left + 100
    np.save(folder / "joint_state.npy", q)
    np.save(folder / "frame_index.npy", np.arange(n))
    np.save(folder / "timestamp.npy", np.arange(n) / fps)
    for side, values in (("left", left), ("right", right)):
        np.save(folder / f"geometry_{side}.npy", values)
        np.save(folder / f"depth_{side}.npy", values.reshape(n, 1, 2))
    params = {"joint_mean": np.array([0], dtype=np.float32),
              "joint_std": np.array([1], dtype=np.float32)}
    for side in ("left", "right"):
        params.update({f"{side}_pca_mean": np.zeros(2, dtype=np.float32),
                       f"{side}_components": np.eye(2, dtype=np.float32),
                       f"{side}_mean": np.zeros(2, dtype=np.float32),
                       f"{side}_std": np.ones(2, dtype=np.float32)})
    meta = {"state_dim": 1, "feature_dim": 2, "roi": {"left": None, "right": None}}
    tc = {"window_size": 3, "sampling_stride": 2,
          "window_stride": 1, "rollout_frequency": 30}
    return meta, params, tc


def test_reference_and_raw_calibration_match(tmp_path):
    folder = tmp_path / "ep"
    meta, params, tc = fixture_episode(folder)
    args = (folder, 60, tc, meta, params, FakeFlow(), "cpu")
    rows = score_episode(*args)
    assert rows == score_episode(*args, encoder=FakeEncoder())
    assert [r["env_step"] for r in rows] == [0, 2, 4, 6]
    assert [r["expert_frame"] for r in rows] == [0, 4, 8, 12]
    assert [r["ready"] for r in rows] == [False, False, True, True]
    assert rows[0]["left_nll"] is None
    assert rows[2]["left_nll"] == 36
    assert rows[2]["right_nll"] == 612
    assert rows[3]["left_nll"] == 72
    assert rows[3]["right_nll"] == 624
    assert rows[2]["time_s"] == pytest.approx(4 / 30)
    # Repeated extraction must start with fresh history.
    assert rows == score_episode(*args)


def test_short_and_invalid_clock(tmp_path):
    folder = tmp_path / "ep"
    meta, params, tc = fixture_episode(folder, n=8)
    with pytest.raises(ValueError, match="No complete"):
        score_episode(folder, 60, tc, meta, params, FakeFlow(), "cpu")
    with pytest.raises(ValueError, match="exactly"):
        sample_indices(folder, 25, tc, 8)
    np.save(folder / "frame_index.npy", np.arange(8) + 1)
    with pytest.raises(ValueError, match="clock"):
        sample_indices(folder, 60, tc, 8)


def test_metadata_and_overlap(tmp_path):
    expected = {"dataset_root": str(tmp_path), "state_key": "state",
                "state_names": ["joint"], "camera_keys": {"left": "l", "right": "r"},
                "rgb_shapes": {"left": [2, 2, 3], "right": [2, 2, 3]},
                "da3_model": "same"}
    meta = dict(expected, episode_id=9)
    validate_calibration(meta, expected, 9, {0, 1})
    with pytest.raises(ValueError, match="overlaps"):
        validate_calibration(meta, expected, 9, {9})
    with pytest.raises(ValueError, match="state_names"):
        validate_calibration(dict(meta, state_names=["wrong"]), expected, 9, set())
    with pytest.raises(ValueError, match="ID"):
        validate_calibration(meta, expected, 8, set())


def test_reference_frozen_parameters(tmp_path):
    meta = {"train_ids": [0]}
    params = {"value": np.array([1], dtype=np.float32)}
    write_json(tmp_path / "meta.json", meta)
    np.savez(tmp_path / "preprocess.npz", **params)
    validate_reference(tmp_path, meta, params)
    with pytest.raises(ValueError, match="preprocessing"):
        validate_reference(tmp_path, meta, {"value": np.array([2])})
    with pytest.raises(ValueError, match="metadata"):
        validate_reference(tmp_path, {"train_ids": [1]}, params)
