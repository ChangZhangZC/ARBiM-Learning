import numpy as np
import torch
import pytest

from . import rollout


class Policy(torch.nn.Module):
    n_action_steps = 4
    n_obs_steps = 2

    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))


class Adapter:
    def __init__(self, success_step=None):
        self.success_step = success_step
        self.actions = []
        self.steps = 0

    def observation(self):
        return {"state": np.array([self.steps], dtype=np.float32)}

    def reset(self, seed=None):
        self.steps = 0
        self.actions = []
        self.last_raw_observation = {"step": 0}
        return self.observation(), {"success": False, "stage": 0}

    def step(self, action):
        self.actions.append(action.copy())
        self.steps += 1
        self.last_raw_observation = {"step": self.steps}
        success = self.steps == self.success_step
        return self.observation(), 1., success, False, {"success": success, "stage": 1}


@pytest.fixture
def run(monkeypatch):
    monkeypatch.setattr(rollout, "prepare_observation", lambda w, *a, **kw: w)
    monkeypatch.setattr(rollout, "predict", lambda *a, **kw: {
        "action": torch.arange(4, dtype=torch.float32).reshape(1, 4, 1)})
    def invoke(adapter, callback=None, **kwargs):
        return rollout.run_single_episode_threshold(
            adapter, Policy(), {"state_key": "state", "camera_keys": [], "action_dim": 1},
            execute_steps=2, max_env_steps=6, on_chunk=callback, **kwargs)
    return invoke


@pytest.mark.parametrize("arms", [("left",), ("right",), ("left", "right")])
def test_single_crossing_stops_before_chunk(run, arms):
    adapter = Adapter()
    seen = []
    frames = []
    def callback(raw, step, chunk):
        assert raw["step"] == step
        seen.append((step, chunk))
        return arms if step == 2 else ()
    result = run(adapter, callback, on_frame=lambda obs, step: frames.append(step))
    assert seen == [(0, 0), (2, 1)]
    assert frames == [0, 1, 2]
    assert len(adapter.actions) == result["episode_steps"] == 2
    assert result["stop_reason"] == "ood" and result["ood_stopped"]
    assert result["ood_step"] == 2 and result["ood_arms"] == list(arms)
    assert not result["success"] and not result["max_steps_reached"]
    assert result["episode_return"] == 2


def test_no_alarm_preserves_native_actions(run):
    adapter = Adapter()
    result = run(adapter, lambda *a: ())
    assert result["stop_reason"] == "max_env_steps"
    assert result["episode_steps"] == 6
    assert not result["ood_stopped"]
    assert np.asarray(adapter.actions).reshape(-1).tolist() == [0, 1, 0, 1, 0, 1]
    assert run(Adapter(success_step=3), lambda *a: ())["stop_reason"] == "success"


def test_invalid_callback_is_not_silently_ignored(run):
    with pytest.raises(ValueError, match="unique arm"):
        run(Adapter(), lambda *a: ("wrong",))
