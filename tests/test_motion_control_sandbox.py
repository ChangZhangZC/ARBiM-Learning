"""Pure controller and recording regression tests; no RCS/GPU required."""
import numpy as np
import pytest
from experiments.motion_control.controller import Controller, joint_path
from experiments.motion_control.recording import Recorder


def test_joint_path_bounds_and_discrete_gripper():
    start = np.zeros(16)
    goal = start.copy()
    goal[0], goal[7] = 0.1, 1
    path = np.array(list(joint_path(start, goal, 0.03)))
    assert np.all(np.abs(np.diff(np.r_[start[None], path], axis=0)[:, 0]) <= 0.03 + 1e-9)
    assert np.all(path[:-1, 7] == 0)
    assert np.allclose(path[-1], goal)
    assert np.all(path[:, 8:] == 0)


class FakeRobot:
    def get_config(self):
        return type("Config", (), {"joint_limits": np.array([[-2.] * 7, [2.] * 7])})()


class FakeAdapter:
    def __init__(self):
        self.q = np.zeros(16, dtype=np.float32)
        self.commands = []

    def reset(self, seed=None):
        self.q[:] = 0
        return self.obs(), {"success": False, "stage": 0}

    def obs(self):
        return {"observation.state": self.q, "observation.images.head":
                np.zeros((2, 2, 3), dtype=np.uint8)}

    def step(self, action):
        self.commands.append(action.copy())
        self.q[:] = action
        return self.obs(), 0., False, False, {"success": False, "stage": 0}


def make_controller(recorder=None):
    a = FakeAdapter()
    c = Controller(a, {"left": FakeRobot(), "right": FakeRobot()}, recorder=recorder)
    c.reset(42)
    return c, a


def test_control_and_hold_other_arm():
    c, a = make_controller()
    c.gripper("right", True)
    c.joints("left", [0.1] * 7)
    assert all(x[15] == 1 for x in a.commands)
    assert np.allclose(a.commands[-1][:7], 0.1)
    assert np.all(a.commands[-1][8:15] == 0)
    assert c.step_index == len(a.commands)


def test_reject_limits_before_step():
    c, a = make_controller()
    with pytest.raises(ValueError, match="limit"):
        c.joints("left", [3.] * 7)
    assert not a.commands


def test_record_alignment_with_reused_obs_buffer(tmp_path):
    r = Recorder(tmp_path)
    c, a = make_controller(r)
    directory = r.start(scene="hinge_chest", frequency=30, seed=42, step=0)
    with pytest.raises(ValueError, match="Stop recording"):
        c.reset()
    c.joints("left", [0.02] * 7)
    r.stop()
    with np.load(directory / "transition_000000.npz") as f:
        assert np.all(f["obs/observation.state"] == 0)
        assert np.allclose(f["action"], f["next_obs/observation.state"])
        assert int(f["env_step"]) == 0
    assert (directory / "summary.json").exists()


def test_cartesian_preflight_rejects_jump(monkeypatch):
    c, a = make_controller()
    class Pose:
        def interpolate(self, goal, t):
            return self
    pose = Pose()
    monkeypatch.setattr(c, "world_pose", lambda side: pose)
    monkeypatch.setattr(c, "pose_error", lambda a,b: (0.01, 0.))
    monkeypatch.setattr(c, "ik", lambda side, goal, seed: np.ones(7))
    with pytest.raises(ValueError, match="joint jump"):
        c.goto_pose("left", pose)
    assert not a.commands
