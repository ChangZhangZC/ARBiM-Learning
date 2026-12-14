from types import SimpleNamespace
import numpy as np
from experiments.hinge_chest_recovery.collection.recorder import Episode, save_stage
from experiments.hinge_chest_recovery.collection.rollout import run


class Adapter:
    def __init__(self):
        self.step_count = self.resets = 0
        self.image = np.zeros((2, 2, 3), np.uint8)
    def frame(self):
        self.image.fill(self.step_count)
        return {"observation.state": np.full(16, self.step_count, np.float32),
                "rgb": self.image}
    def reset(self, seed=None):
        self.resets += 1
        return self.frame(), {}
    def step(self, action):
        self.step_count += 1
        return self.frame(), 0., False, False, {}


def test_immediate_stop():
    adapter = Adapter()
    policy = SimpleNamespace(n_action_steps=16, n_obs_steps=2)
    spec = {"state_key": "observation.state", "camera_keys": ["rgb"]}
    cfg = {"rollout": {"execute_steps": 16, "max_env_steps": 100}}
    calls = []
    def detect(obs, step, info):
        calls.append(step)
        return SimpleNamespace(arms=("left",), env_step=step) if step == 19 else None
    result = run(adapter, policy, spec, cfg, 42, detect,
                 lambda window: np.zeros((16, 16), np.float32))
    assert result["step"] == adapter.step_count == 19
    assert calls == list(range(20))
    assert adapter.resets == 1


def test_stage_roundtrip(tmp_path):
    adapter = Adapter()
    obs, _ = adapter.reset()
    ep = Episode(obs, {})
    for _ in range(3):
        action = np.zeros(16, np.float32)
        ep.append(action, *adapter.step(action))
    result = ep.finish({"recovery_success": True})
    path = tmp_path/"stage.npy"
    save_stage(path, [result], 30)
    item = np.load(path, allow_pickle=True).item()["episodes"][0]
    assert item["actions"].shape == (3, 16)
    assert item["observations"]["rgb"].shape == (4, 2, 2, 3)
    assert item["observations"]["rgb"][:, 0, 0, 0].tolist() == [0, 1, 2, 3]
