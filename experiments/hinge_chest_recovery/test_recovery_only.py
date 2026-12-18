"""Recovery-only rollout tests with the native adapter contract and a CPU arm double."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from arbim.envs.duobench import validate_dataset_spec
from .evaluation import evaluate_recovery_only as standalone
from .test_p0 import Simulation, Pose, Q0, ROT, STATE, CAMERAS
from .training.dataset import NAMES


class RecoveryOnly(unittest.TestCase):
    def setUp(self):
        self.cfg = yaml.safe_load(Path(__file__).with_name("evaluation").joinpath("recovery_only.yaml").read_text())
        self.cfg["recovery"]["anchor"]["resolved"] = dict(joints_rad=Q0, tcp_xyz_m=Q0[:3],
                                                          tcp_rotation=ROT.tolist())
        self.sim = Simulation()
        self.model = Mock()
        self.video = Mock()
        self.trace = {}

    def rollout(self):
        self.model.chunk.side_effect = [np.zeros((4, 8))] * 2 + [np.tile(Q0 + [0.], (4, 1))]
        modules = {"rcs._core.common": NS(Pose=Pose), "arbim.geometry_flow.detector": None,
                   "arbim.da3.inference": None}
        with patch.dict(sys.modules, modules), patch.object(standalone, "Scene", return_value=self.sim):
            result = standalone.episode(self.sim, self.model, self.cfg, 10000, self.video, self.trace)
        json.dumps([result, self.trace])
        self.assertEqual([c.args[1] for c in self.video.frame.call_args_list],
                         list(range(len(self.sim.commands) + 1)))
        return result

    def test_observation_projection(self):
        spec = dict(state_key="observation.state_left", state_dim=8, state_names=NAMES[:8],
                    action_names=NAMES[:8], action_dim=8, fps=30, camera_keys=CAMERAS[:2],
                    camera_shapes={k: (3, 2, 2) for k in CAMERAS[:2]})
        full = standalone.adapter_spec(spec, 30)
        validate_dataset_spec(full, self.cfg["env"]["camera_map"])
        runner = standalone.PolicyRunner(NS(n_obs_steps=2), spec, arm="left", base_spec=full)
        runner.reset(self.sim.reset()[0])
        self.assertEqual(set(runner.history[0]), {spec["state_key"], *CAMERAS[:2]})
        self.assertEqual(runner.history[0][spec["state_key"]].shape, (8,))
        with self.assertRaises(ValueError):
            standalone.adapter_spec(dict(spec, camera_keys=CAMERAS), 30)

    def test_return(self):
        result = self.rollout()
        self.assertTrue(result["success"])
        self.assertEqual(result["policy_steps"], 12)
        self.model.reset.assert_called_once()
        np.testing.assert_allclose(self.model.reset.call_args.args[0][STATE][:8], Q0 + [1.])

    def test_empty_return(self):
        self.sim.empty = True
        result = self.rollout()
        self.assertTrue(result["returned"])
        self.assertFalse(result["success"])

    def test_approach_failed(self):
        self.sim.blocked = True
        result = self.rollout()
        self.assertFalse(result["reached_p0"])
        self.model.chunk.assert_not_called()

    def test_timeout(self):
        self.cfg["rollout"]["max_policy_steps"] = 7
        result = self.rollout()
        self.assertEqual(result["policy_steps"], 7)
        self.assertEqual(result["reason"], "timeout")

    def test_checkpoint_only_policy(self):
        policy = self.cfg["policy"]
        self.assertEqual(standalone.policy_settings({"checkpoint_path": policy["checkpoint_path"]}), policy)

    def test_explicit_overrides(self):
        values = dict(checkpoint_path="last.ckpt", device="cuda:1", weights="ema",
                      n_action_steps=2, num_inference_steps=6, deterministic=False)
        self.assertEqual(standalone.policy_settings(values), values)
