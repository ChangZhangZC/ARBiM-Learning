from types import SimpleNamespace
import numpy as np
import pytest

from experiments.hinge_chest_recovery.evaluation.evaluate import evaluate_episode


class Env:
    def __init__(self, success_at=None):
        self.commands = []
        self.resets = 0
        self.success_at = success_at

    def reset(self, seed=None):
        self.resets += 1
        self.last_raw_observation = {"observation.state": np.zeros(16,np.float32)}
        return self.last_raw_observation, {"stage": 0, "success": False}

    def step(self, command):
        self.commands.append(command.copy())
        self.last_raw_observation = {"observation.state": command.copy()}
        success = len(self.commands) == self.success_at
        return self.last_raw_observation, 0., success, False, {"stage": 3 if success else 0, "success": success}


class Runner:
    def __init__(self, arm=None):
        self.arm = arm
        self.spec = {"state_key": "observation.state", "camera_keys": [], "action_dim": 16}
        self.policy = SimpleNamespace(n_action_steps=4, n_obs_steps=2,
                                      parameters=lambda: iter([SimpleNamespace(device="cpu")]))
        self.deterministic = True
        self.resets = 0

    def reset(self, obs):
        self.resets += 1

    def observe(self, obs):
        pass

    def chunk(self):
        out = np.zeros((3,8), np.float32)
        out[0,0] = .2
        return out


class Monitor:
    def reset(self):
        pass

    def needs_observation(self, step):
        return True

    def observe(self, obs, step):
        return {"ready": True, "left_nll": float(step == 2), "right_nll": 0.}


class Decision:
    def reset(self):
        pass

    def update(self, value):
        return {"ood_arms": ["left"] if value["left_nll"] else []}


def config():
    return {"env": {"camera_map": {}},
            "rollout": {"max_env_steps": 20, "execute_steps": 4, "post_success_steps": 0},
            "inference": {"stop_on_ood": True},
            "routing": {"enabled": True, "right_enabled": False,
                        "policies": {"l": {"arm": "left"}},
                        "routes": {"left_ood": {"left": "l", "right": "hold"}},
                        "execute_steps": 3, "max_recovery_steps": 10, "max_attempts": 1,
                        "completion": {"mode": "anchor", "min_steps": 1, "departure_joint_tol": .1,
                                       "return_joint_tol": .01, "stable_steps": 2, "closed_gripper_max": .1},
                        "resume_base_policy": False, "oracle_metrics": False}}


@pytest.fixture
def native_inference(monkeypatch):
    import torch
    import arbim.rollout.monitored as monitored
    import arbim.rollout.monitoring.observation as observation
    monkeypatch.setattr(observation, "monitor_observation", lambda raw, *args: raw)
    monkeypatch.setattr(monitored, "prepare_observation", lambda window,*args,**kwargs: window)
    def predict(policy, prepared, deterministic):
        out = torch.full((1,4,16), .4)
        out[:,:,:8] = 0.
        return {"action": out}
    monkeypatch.setattr(monitored, "predict", predict)


def test_native_boundary_takeover_hold(native_inference, monkeypatch):
    env, base, left = Env(), Runner(), Runner("left")
    pauses, trace = [], {}
    def pause(seconds):
        # OOD step 2, native chunk boundary step 4, no recovery yet.
        assert len(env.commands) == 4 and left.resets == 0
        pauses.append(seconds)
    monkeypatch.setattr("experiments.hinge_chest_recovery.evaluation.evaluate.time.sleep", pause)
    result = evaluate_episode(env, base, {"l": left}, Monitor(), Decision(), config(), 42, trace=trace)
    assert pauses == [5.0]
    assert env.resets == 1 and base.resets == 0 and left.resets == 1
    assert result["base"]["ood_step"] == 2 and result["base"]["stop_step"] == 4
    assert result["reason"] == "recovery_only" and not result["success"]
    attempt = result["recoveries"][0]
    assert attempt["start_step"] == 4 and attempt["end_step"] == 7
    assert attempt["completion"] == "gate_complete"
    for action in env.commands[4:]:
        np.testing.assert_array_equal(action[8:], env.commands[3][8:])
    assert trace["recovery_chunks"][0]["step"] == 4
    assert len(trace["steps"]) == 8


def test_shadow_preserves_native_latched_success(native_inference):
    cfg = config()
    cfg["routing"]["enabled"] = False
    cfg["inference"]["stop_on_ood"] = False
    cfg["rollout"]["post_success_steps"] = 1
    env = Env(success_at=3)
    result = evaluate_episode(env, Runner(), {}, Monitor(), Decision(), cfg, 42)
    assert result["success"] == result["base"]["success"] == True
    assert result["steps"] == 4 and not env.last_raw_observation is None
    assert result["recoveries"] == []
    assert env.resets == 1


def test_success_at_ood_frame_does_not_take_over(native_inference):
    env = Env(success_at=2)
    result = evaluate_episode(env, Runner(), {}, Monitor(), Decision(), config(), 42)
    assert result["success"] and not result["base"]["ood_stopped"]
    assert result["recoveries"] == []


def test_resume_explicitly_rejected():
    cfg = config()
    cfg["routing"]["resume_base_policy"] = True
    with pytest.raises(ValueError, match="resume_base_policy"):
        evaluate_episode(Env(), Runner(), {}, Monitor(), Decision(), cfg, 42)
