"""CPU integration: native monitored rollout and WindowHistory with simulated inputs."""
from pathlib import Path
import argparse
import json
import sys
from types import SimpleNamespace as NS
import unittest
import tempfile
from unittest.mock import Mock, patch

import numpy as np
import yaml

from arbim.geometry_flow.history import WindowHistory
from arbim.geometry_flow.decision import ManualNLLStop
from .test_p0 import Simulation, Pose, Q0, HOLD, ROT, STATE, CAMERAS
from .evaluation import evaluate_closed_loop as loop


class Monitor:
    last_sample = None

    def __init__(self, scores):
        self.history = WindowHistory(3, 4, 8)
        self.windows = []
        self.scores = iter(scores)

    def reset(self):
        self.history.reset()

    def needs_observation(self, step):
        return self.history.needs_sample(step)

    def observe(self, data, step):
        self.history.append(step, data.state, len(data.commands))
        if self.history.due(step):
            self.windows.append(self.history.window(step))
            return dict(ready=True, left_nll=next(self.scores, 0.), right_nll=0.)


class ClosedLoop(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load(Path(__file__).with_name("evaluation").joinpath("closed_loop.yaml").read_text())
        self.cfg["routing"].update(oracle_metrics=False, ood_pause_seconds=0.)
        self.cfg["recovery"]["anchor"]["resolved"] = dict(joints_rad=Q0, tcp_xyz_m=Q0[:3],
                                                          tcp_rotation=ROT.tolist())
        self.cfg["rollout"]["post_success_steps"] = 0
        self.sim = Simulation()
        self.sim.reset = Mock(wraps=self.sim.reset)
        self.sim.object_pose = lambda: (self.sim.state[:3] - [0., 0., .02], ROT)
        self.trace = {}

    def rollout(self, scores, empty=False):
        loop.validate(self.cfg, argparse.ArgumentParser())
        self.sim.empty = empty
        self.monitor = Monitor(scores)
        frames = []
        display = Mock()
        display.frame.side_effect = display.p0_frame.side_effect = lambda raw, i, *a: frames.append(i)
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = np.tile(
            np.r_[np.zeros(7), 1., HOLD], (8, 1))
        base = NS(policy=NS(n_obs_steps=2, n_action_steps=8,
                            parameters=lambda: iter([NS(device="cpu")])),
                  spec=dict(state_key=STATE, camera_keys=CAMERAS, action_dim=16), deterministic=True)
        model = Mock()
        commands = [np.zeros((4, 8))] * 2 + [np.tile(Q0 + [0.], (4, 1))]
        model.chunk.side_effect = commands * 3
        self.inputs = []
        def prepare(window, *args, **kwargs):
            self.inputs.append(window[STATE].copy())
        modules = {"arbim.policy.inference_rl100_dp2d": NS(prepare_observation=prepare,
                                                           predict=lambda *a, **kw: {"action": [tensor]}),
                   "arbim.rollout.monitoring.observation": NS(monitor_observation=lambda *a: self.sim),
                   "rcs._core.common": NS(Pose=Pose)}
        step = self.sim.step
        def advance(a):
            obs, reward, term, trunc, info = step(a)
            info["success"] = len(self.sim.commands) > 8 and a[7] == 1 and self.sim.state[2] == 0 and len(self.inputs) > 2
            info["success"] = bool(info["success"])
            return obs, reward, term, trunc, info
        self.sim.step = advance
        with patch.dict(sys.modules, modules), patch.object(loop, "Scene", return_value=self.sim):
            sys.modules.pop("arbim.rollout.monitored", None)
            result = loop.evaluate_episode(self.sim, base, {"recovery_left": model}, self.monitor,
                ManualNLLStop(1000, 600), self.cfg, 42, trace=self.trace, display=display)
        self.sim.reset.assert_called_once()
        self.assertEqual(frames, list(range(result["steps"] + 1)))
        self.assertEqual(result["steps"], result["return"])
        json.dumps([result, self.trace])
        return result

    def test_resume(self):
        result = self.rollout([1100, 100])
        self.assertTrue(result["success"])
        item = result["recoveries"][0]
        self.assertTrue(item["resumed"])
        self.assertEqual(self.monitor.windows[1][1], [0, 4, item["end_step"]])
        self.assertEqual(self.monitor.windows[1][0][0, -1, 7], 0.)
        np.testing.assert_allclose(self.inputs[2][0, :, 7], 0.)
        self.assertEqual(result["monitor_step"], 9)
        for row in self.trace["steps"]:
            if row["phase"].startswith("REVERSE"):
                self.assertEqual(row["action"][7], 0.)
        self.assertLess(item["return_joint_error"], 1e-6)

    def test_retry_reuses_original_prefix(self):
        result = self.rollout([1200, 1100, 50], empty=True)
        self.assertEqual(len(result["recoveries"]), 2)
        self.assertTrue(result["success"])
        for _, frames in self.monitor.windows:
            self.assertEqual(frames[:2], [0, 4])

    def test_holding_never_reopens(self):
        result = self.rollout([1200, 1100])
        self.assertEqual(result["reason"], "recheck_ood_while_holding")
        self.assertEqual(len(result["recoveries"]), 1)

    def test_limit(self):
        result = self.rollout([1100] * 4, empty=True)
        self.assertEqual(result["reason"], "attempt_limit")
        self.assertEqual(len(result["recoveries"]), 3)

    def test_episode_budget(self):
        self.cfg["rollout"]["max_env_steps"] = 11
        result = self.rollout([1100])
        self.assertEqual(result["reason"], "episode_budget")
        self.assertEqual(result["steps"], 11)


    def test_carried_collision_stops_before_replay(self):
        def check(path, allow_object, carrying):
            if carrying:
                raise ValueError("planned_collision")
        self.sim.check_waypoints = check
        result = self.rollout([1100])
        self.assertEqual(result["reason"], "planned_collision")
        self.assertEqual(len(self.monitor.windows), 1)
        self.assertFalse(result["recoveries"][0]["resumed"])

    def test_interleaved_history_survives_replacement(self):
        monitor = Monitor([1100, 100, 120])
        monitor.history = WindowHistory(3, 16, 8)
        for tick in range(0, 33, 8):
            monitor.history.append(tick, np.array([tick]), tick)
        frozen = loop.FrozenHistory(monitor, 32)
        self.sim.reset()
        self.sim.state = np.array([111])
        frozen.replace_last(monitor, self.sim)
        self.sim.state = np.array([40])
        monitor.observe(self.sim, 40)
        self.assertEqual(monitor.windows[-1][1], [8, 24, 0])
        self.assertEqual(monitor.windows[0][0].flatten().tolist(), [0, 16, 111])


    def test_yaml_checkpoint(self):
        policy = self.cfg["routing"]["policies"]["recovery_left"]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            policy["checkpoint_path"] = str(root / Path(policy["checkpoint_path"]))
            paths = []
            for stamp in ("20261218_123000", "20261218_100000", "20261218_143000"):
                path = Path(policy["checkpoint_path"].replace("*", stamp))
                path.parent.mkdir(parents=True)
                paths.append(path)
            paths[0].touch()
            paths[1].touch()
            loop.resolve_checkpoint(self.cfg, argparse.ArgumentParser())
            self.assertEqual(policy["checkpoint_path"], str(paths[0].resolve()))
            policy["checkpoint_path"] = str(paths[1])
            loop.resolve_checkpoint(self.cfg, argparse.ArgumentParser())
            self.assertEqual(policy["checkpoint_path"], str(paths[1].resolve()))

    def test_missing_checkpoint(self):
        parser = Mock()
        parser.error.side_effect = ValueError
        with tempfile.TemporaryDirectory() as d:
            self.cfg["routing"]["policies"]["recovery_left"]["checkpoint_path"] = d + "/*/last.ckpt"
            with self.assertRaises(ValueError):
                loop.resolve_checkpoint(self.cfg, parser)
