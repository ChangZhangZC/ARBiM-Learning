"""Exercise collector startup and detector logging without GPU or simulator."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import json
import pytest
import yaml

from experiments.hinge_chest_recovery.collection import collect


@pytest.mark.parametrize("configured, expected", [(True, True), (False, False), (None, True)])
def test_control_mode_and_detection_logging(monkeypatch, tmp_path, capsys, configured, expected):
    calls = []

    def fake_module(name, **attrs):
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)

    class Env:
        def close(self):
            calls.append("close")

    def create_env(settings):
        assert settings["async_control"] is expected
        assert settings["frequency"] == 30
        calls.append("env")
        return Env()

    class Monitor:
        def __init__(self, *args, **kwargs):
            calls.append("monitor")
            self.checkpoint_mode = "fake"
            self.contract = {"temporal": {}}
            self.history = SimpleNamespace(inference_stride=16)

        def reset(self):
            pass

        def needs_observation(self, step):
            return True

        def observe(self, obs, step):
            if step == 0:
                return None
            return {"left_nll": 1., "right_nll": 3. if step == 32 else 1.}

    class Decision:
        def __init__(self, left, right, consecutive):
            self.limits = {"left": left, "right": right}
            self.consecutive = consecutive

        def reset(self):
            pass

        def update(self, score):
            return {"ood_arms": [s for s in self.limits
                                 if score[f"{s}_nll"] > self.limits[s]]}

    def load_policy(*args, **kwargs):
        calls.append("policy")
        return None, {}, None

    fake_module("arbim.rollout.eval_geometry_flow", configure_recording_gl=lambda enabled: None)
    fake_module("arbim.envs.duobench", DuoBenchAdapter=lambda *a, **k: SimpleNamespace(last_raw_observation={}),
                create_duobench_env=create_env)
    fake_module("arbim.policy.inference_rl100_dp2d", load_inference_policy=load_policy,
                seed_inference=lambda seed: calls.append("seed"), prepare_observation=None, predict=None)
    fake_module("arbim.geometry_flow.detector", GeometryMonitor=Monitor)
    fake_module("arbim.geometry_flow.decision", ManualNLLStop=Decision, OODEvent=SimpleNamespace)
    fake_module("arbim.rollout.monitoring.observation", monitor_observation=lambda *a: {},
                validate_monitor=lambda *a: None)
    package = collect.__package__
    fake_module(package + ".privileged", Scene=None)
    fake_module(package + ".oracle", Oracle=None)
    fake_module(package + ".video", EpisodeVideo=None)

    def run(adapter, policy, spec, cfg, seed, detect, predict, **kwargs):
        # A normal tick and a right-only OOD must be logged, neither stops.
        for step in (0, 16, 32):
            assert detect({}, step, {}) is None
        return {"reason": "success", "step": 32}

    monkeypatch.setattr(collect, "run", run)
    cfg = yaml.safe_load(Path(collect.__file__).with_name("config.yaml").read_text())
    if configured is None:
        cfg["env"].pop("async_control")
    else:
        cfg["env"]["async_control"] = configured
    cfg["inference"].update(left_nll_threshold=2., right_nll_threshold=2.)
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    out = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["collect", "--config", str(config),
                                      "--episodes", "1", "--output", str(out)])
    collect.main()
    assert calls == ["monitor", "policy", "seed", "env", "close"]
    resolved = yaml.safe_load((out / "config_resolved.yaml").read_text())
    assert resolved["env"]["async_control"] is expected
    log = capsys.readouterr().out
    assert f"[CONTROL] async_control={expected}" in log
    assert ("synchronous control waits for convergence" in log) is (not expected)
    assert "[DETECT] ep=0 step=16 L=1.000 R=1.000 arms=()" in log
    assert "[DETECT] ep=0 step=32 L=1.000 R=3.000 arms=('right',)" in log
    assert "right-only ignored" in log
    summary = json.loads((out / "summary.json").read_text())
    assert summary["saved_episodes"] == 0
