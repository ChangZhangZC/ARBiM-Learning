import numpy as np
import pytest
from experiments.hinge_chest_recovery.training.dataset import (
    CAMERAS, STATE_NAMES, state_view, validate_episode, read_stage)


def example():
    state = np.arange(16, dtype=np.float32)
    observations = {"observation.state": np.stack([state]*5)}
    observations.update({k: np.zeros((5, 8, 10, 3), np.uint8) for k in CAMERAS})
    action = np.stack([state]*4)
    return {"observations": observations, "actions": action,
            "metadata": {"anchor_left_joints": state[:7].copy(),
                         "right_hold_action": state[8:].copy(),
                         "recovery_success": True}}


def test_all_state_views():
    state = np.arange(16, dtype=np.float32)
    anchor = state[:7] + 100
    for key, names in STATE_NAMES.items():
        output = state_view(state, anchor, key)
        assert output.shape == (len(names),)
        assert output.dtype == np.float32
        expected = state[:8] if "state_left" in key else state
        if key.endswith("_anchor"):
            expected = np.concatenate((expected, anchor))
        np.testing.assert_array_equal(output, expected)


def test_episode_validation_and_stage(tmp_path):
    ep = example()
    n, shapes = validate_episode(ep)
    assert n == 4 and set(shapes) == set(CAMERAS)
    path = tmp_path/"stage.npy"
    np.save(path, {"format_version":1, "task":"hinge_chest", "fps":30, "episodes":[ep]})
    assert len(read_stage(path)["episodes"]) == 1
    ep["actions"][2,8] += 1
    with pytest.raises(ValueError, match="Right hold"):
        validate_episode(ep)


def test_reject_misaligned():
    ep = example()
    ep["observations"][CAMERAS[0]] = ep["observations"][CAMERAS[0]][:-1]
    with pytest.raises(ValueError, match="RGB"):
        validate_episode(ep)
