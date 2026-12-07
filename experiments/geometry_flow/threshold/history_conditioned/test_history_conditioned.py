import numpy as np
import pytest

from .build_history_bank import read_histories
from .history_matcher import HistoryMatcher
from .threshold import HistoryThreshold, monitor_history
from .evaluate import assess


TC = {"window_size": 2, "sampling_stride": 16, "rollout_frequency": 30}


def make_matcher():
    q = np.repeat(np.array([0., 0., 1., 2., 3.], dtype=np.float32)[:, None, None], 2, axis=1)
    scores = [[10., 90.], [50., 20.], [30., 60.], [40., 70.], [99., 99.]]
    return HistoryMatcher(q, scores, [40, 40, 41, 42, 43], [16, 32, 96, 64, 48])


def make_band():
    matcher = make_matcher()
    meta = {"schema_version": 1, "method": "history_conditioned_maximum_envelope",
            "temporal": TC, "state_dim": 1, "min_neighbors": 2,
            "radius": 1., "radius_mode": "fixed", "calibration_ids": [40, 41, 42, 43],
            "n_windows": 5}
    return HistoryThreshold(matcher, meta, np.zeros(1), np.ones(1))


def test_episode_balanced_ties_and_independent_maximum():
    matcher = make_matcher()
    match = matcher.match(np.zeros((2, 1)), 1., 2)
    assert match["neighbor_count"] == 2
    assert match["upper"] == [50., 90.]
    assert match["neighbors"][0]["env_steps"] == [16, 32]
    assert match["neighbors"][1]["env_steps"] == [96]
    assert matcher.match(np.zeros((2, 1)), 0., 2)["upper"] is None


def test_time_independent_and_single_crossing():
    band = make_band()
    q = np.zeros((2, 1))
    s = {"ready": True, "left_nll": 50., "right_nll": 91.}
    assert band.decide(16, s, q) == band.decide(1600, s, q)
    assert band.decide(16, s, q)["ood_arms"] == ["right"]
    assert band.decide(16, s, np.full((2, 1), 100.))["left_status"] == "out_of_support"
    assert band.decide(0, {"ready": False, "left_nll": None, "right_nll": None})["left_status"] == "warmup"
    _, stats = assess(band, [16, 32], [q, np.full((2, 1), 100.)], [[50., 90.], [1., 1.]])
    assert stats["support_fraction"] == .5
    assert not stats["fully_supported_and_covered_by_arm"]["left"]


def test_loo_refits_radius_and_excludes_episode():
    band = make_band()
    band.artifact["radius_mode"] = "auto"
    fold = band.leave_out(40)
    assert 40 not in fold.matcher.episodes
    assert fold.radius == fold.matcher.calibrate_radius(2)
    decision = fold.decide(16, {"ready": True, "left_nll": 10., "right_nll": 90.}, np.zeros((2, 1)))
    assert all(n["episode_id"] != 40 for n in decision["neighbors"])


def test_reconstruct_exact_fps_history(tmp_path):
    n = 65
    q = np.arange(n, dtype=np.float32)[:, None]
    np.save(tmp_path / "joint_state.npy", q)
    np.save(tmp_path / "timestamp.npy", np.arange(n)/60)
    np.save(tmp_path / "frame_index.npy", np.arange(n))
    path = tmp_path / "nll.csv"
    path.write_text("chunk_index,env_step,expert_frame,time_s,ready,left_nll,right_nll\n"
                    "0,0,0,0,False,,\n"
                    f"1,16,32,{16/30},True,1,2\n"
                    f"2,32,64,{32/30},True,3,4\n")
    curve = {16: {"left": 1., "right": 2.}, 32: {"left": 3., "right": 4.}}
    rows = read_histories(tmp_path, path, curve, TC, 60, np.array([2.]), np.array([2.]))
    np.testing.assert_array_equal(rows[0][1], [[-1.], [15.]])
    np.testing.assert_array_equal(rows[1][1], [[15.], [31.]])
    assert rows[1][2] == [3., 4.]
    path.write_text(path.read_text().replace("1,16,32,", "1,16,31,"))
    with pytest.raises(ValueError, match="grid"):
        read_histories(tmp_path, path, curve, TC, 60, np.array([2.]), np.array([2.]))


def test_monitor_uses_existing_normalized_window():
    from types import SimpleNamespace
    frames = [(None, None, np.array([1.], dtype=np.float32)),
              (None, None, np.array([2.], dtype=np.float32))]
    monitor = SimpleNamespace(history=SimpleNamespace(last_step=16, t=2, frames=frames))
    np.testing.assert_array_equal(monitor_history(monitor, 16, True), [[1.], [2.]])
    with pytest.raises(ValueError, match="step mismatch"):
        monitor_history(monitor, 32, True)
