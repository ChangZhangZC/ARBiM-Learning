"""CPU tests with a translational arm double and the real monitored rollout."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from .collection.p0 import P0Motion, resolve_p0
from .evaluation import evaluate
from .training.dataset import CAMERAS, STATE, export, validate_episode
from .collection.recorder import save_stage

ROT = np.diag([1., -1., -1.])
Q0 = [.1, 0., .15, 0., 0., 0., 0.]
HOLD = np.arange(8, dtype=np.float32) / 10


class Pose:
    def __init__(self, translation, rotation):
        self.xyz, self.rot = np.asarray(translation), np.asarray(rotation)

    def translation(self):
        return self.xyz

    def rotation_m(self):
        return self.rot

    def interpolate(self, other, t):
        np.testing.assert_allclose(self.rot, other.rot)
        return Pose(self.xyz + (other.xyz - self.xyz) * t, self.rot)


class Simulation:
    """Identity IK for translation, constant tool rotation and contact at z=.02."""
    env = data = last_raw_observation = None
    blocked = False
    empty = False

    def __init__(self):
        self.robots = {"left": self}
        self.commands = []

    def reset(self, **kwargs):
        self.state = np.r_[np.zeros(7), 1., HOLD]
        return self.obs(), {"success": False}

    def obs(self):
        return {STATE: self.state.copy(), **{k: np.zeros((2, 2, 3), np.uint8) for k in CAMERAS}}

    def step(self, a):
        np.testing.assert_allclose(a[8:], HOLD)
        self.commands.append(a.copy())
        self.state = a.copy()
        return self.obs(), 1., False, False, {"success": False}

    def tcp(self):
        return Pose(self.state[:3], ROT)

    def grasped(self):
        return not self.empty and self.state[7] == 0

    def object_pose(self):
        z = self.state[2] - .02 if self.grasped() else 0.
        return np.array([.12, 0., z]), np.eye(3)

    def get_config(self):
        return NS(tcp_offset=None, joint_limits=np.array([[-1.] * 7, [1.] * 7]))

    def forward(self, q, offset):
        return Pose(q[:3], ROT)

    def inverse(self, goal, seed, offset):
        return np.r_[goal.xyz, seed[3:]]

    def check_waypoints(self, *args):
        if self.blocked:
            raise ValueError("planned_collision")

    def unexpected(self, *args):
        return None

    def door_angle(self):
        return 0.

    def get_ik(self):
        return self

    def to_pose_in_world_coordinates(self, pose):
        return pose

    to_pose_in_robot_coordinates = to_pose_in_world_coordinates


class TestP0(unittest.TestCase):
    def setUp(self):
        self.sim = Simulation()
        self.cfg = yaml.safe_load(Path(__file__).with_name("p0_run.yaml").read_text())
        self.rec = self.cfg["recovery"]
        self.assertEqual(self.rec["output"]["speed"], 1.)
        self.assertEqual(self.rec["output"]["pause_seconds"], 0.)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "p0.yaml"
            path.write_text(yaml.safe_dump({"p0": dict(task="hinge_chest", arm="left",
                frame="world", gripper=1., joints_rad=Q0, tcp_xyz_m=Q0[:3], tcp_rotation=ROT.tolist())}))
            self.rec["anchor"]["path"] = str(path)
            resolve_p0(self.cfg)
        modules = patch.dict(sys.modules, {"rcs._core.common": NS(Pose=Pose)})
        modules.start()
        self.addCleanup(modules.stop)

    def collect(self, trigger="ood"):
        obs, _ = self.sim.reset()
        arm = P0Motion(self.sim, self.sim, self.rec, obs, obs[STATE], None)
        result = arm.collect({"trigger": trigger, "right_hold_action": HOLD, "object_pose_start": self.sim.object_pose()})
        return arm, result

    def test_staging_starts_after_handover(self):
        arm, result = self.collect()
        self.assertTrue(result["recovery_success"])
        episode = arm.record.finish(result)
        n, _ = validate_episode(episode)
        self.assertAlmostEqual(episode["actions"][:, 2].min(), .015, places=5)
        self.assertEqual(n + episode["metadata"]["handover_steps"], len(self.sim.commands))
        np.testing.assert_allclose(episode["observations"][STATE][0, :8], Q0 + [1.])
        np.testing.assert_allclose(episode["observations"][STATE][-1, :8], Q0 + [0.])
        self.assertAlmostEqual(result["object_pose_end"][0][2], .13, places=5)
        self.assertEqual(arm.phase, "RETURN_SETTLE")
        self.assertEqual(episode["metadata"]["skill"], "p0_grasp_return")

    def test_return_collision_rejected(self):
        def screen(path, allow_object, carrying):
            if carrying and path[-1][2] > .10:
                self.assertTrue(allow_object)
                raise ValueError("planned_collision")
        self.sim.check_waypoints = screen
        arm, result = self.collect()
        self.assertEqual(arm.phase, "RETURN_P0")
        self.assertFalse(result["recovery_success"])

    def test_return_grasp_lost(self):
        grasped = self.sim.grasped
        self.sim.grasped = lambda: grasped() and self.sim.state[2] < .11
        _, result = self.collect()
        self.assertFalse(result["recovery_success"])

    def test_lift_only_config(self):
        self.rec["grasp"]["tcp_height_offset"] = .02  # legacy grasp height
        del self.rec["return_to_p0"]
        self.rec["validation"].pop("final_object_radius_m", None)
        arm, result = self.collect()
        self.assertTrue(result["recovery_success"])
        self.assertAlmostEqual(result["object_pose_end"][0][2], .04, places=5)
        self.assertEqual(arm.phase, "LIFT")

    def test_export_and_prevent_mixed_training_data(self):
        arm, result = self.collect()
        ep = arm.record.finish(result)
        with tempfile.TemporaryDirectory() as d:
            stage, root = Path(d) / "stage.npy", Path(d) / "lerobot"
            save_stage(stage, [ep], 30)
            api = Mock()
            api.create.return_value = Mock()
            def create(**kwargs):
                kwargs["root"].mkdir()
                return api.create.return_value
            api.create.side_effect = create
            with patch.dict(sys.modules, {"lerobot.datasets.lerobot_dataset": NS(LeRobotDataset=api)}):
                export([stage], root, "test/p0")
                frame = api.create.return_value.add_frame.call_args.args[0]
                self.assertEqual(frame["action"].shape, (8,))
                self.assertIn("return to P0", frame["task"])
                old = dict(ep, metadata=dict(ep["metadata"]))
                del old["metadata"]["skill"], old["metadata"]["p0"]
                save_stage(stage, [ep, old], 30)
                with self.assertRaisesRegex(ValueError, "Mixed recovery"):
                    export([stage], Path(d) / "mixed", "test/mixed")

    def test_collision_before_recording(self):
        self.sim.blocked = True
        arm, result = self.collect()
        self.assertIsNone(arm.record)
        self.assertFalse(result["recovery_success"])

    def test_empty_grasp_rejected(self):
        self.sim.empty = True
        _, result = self.collect()
        self.assertEqual(result["failure_reason"], "grasp_failed")

    def rollout(self, left=True):
        from arbim.geometry_flow.decision import ManualNLLStop
        base = NS(policy=NS(n_action_steps=8, n_obs_steps=2,
                            parameters=lambda: iter([NS(device="cpu")])),
                  spec=dict(state_key=STATE, camera_keys=CAMERAS, action_dim=16), deterministic=True)
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = np.tile(
            np.r_[np.zeros(7), 1., HOLD], (8, 1))
        inference = NS(prepare_observation=Mock(), predict=lambda *a, **k: {"action": [tensor]})
        modules = {"arbim.policy.inference_rl100_dp2d": inference,
                   "arbim.rollout.monitoring.observation": NS(monitor_observation=Mock())}
        monitor = Mock(last_sample=None)
        monitor.needs_observation.side_effect = lambda step: step == 3
        monitor.observe.return_value = dict(ready=True, left_nll=1100 if left else 0, right_nll=700)
        self.model = Mock()
        chunk = np.zeros((4, 8))
        chunk[:, 2] = .02
        self.model.chunk.side_effect = [chunk, chunk, chunk + [0, 0, .04, 0, 0, 0, 0, 0],
                                        np.tile(Q0 + [0.], (4, 1))]
        self.trace = {}
        display = Mock()
        def metric(*args):
            return {"left_grasped": self.sim.grasped(),
                    "object_position": self.sim.object_pose()[0].tolist()}
        with patch.dict(sys.modules, modules), patch.object(evaluate, "Scene", return_value=self.sim), \
                patch.object(evaluate, "snapshot", metric), patch.object(evaluate.time, "sleep") as pause:
            sys.modules.pop("arbim.rollout.monitored", None)
            result = evaluate.evaluate_episode(self.sim, base, {"recovery_left": self.model},
                monitor, ManualNLLStop(1000, 600), self.cfg, 42, display=display, trace=self.trace)
            pause.assert_called_once_with(5.)
        self.assertEqual(result["base"]["ood_step"], 3)
        self.assertEqual(result["base"]["stop_step"], 8)
        self.assertEqual(result["steps"], result["return"])
        self.assertEqual(display.frame.call_count + display.p0_frame.call_count, result["steps"] + 1)
        return result

    def test_eval_handover(self):
        item = self.rollout()["recoveries"][0]
        self.assertTrue(item["verified_lift"])
        self.assertTrue(item["verified_return"])
        self.assertEqual(item["recovery_steps"], 15)
        self.assertEqual(item["completion"], "gate_complete")
        self.assertEqual(item["policy_start_step"], 8 + item["handover_steps"])
        self.assertEqual(self.trace["recovery_chunks"][0]["step"], item["policy_start_step"])
        np.testing.assert_allclose(self.model.reset.call_args.args[0][STATE][:8], Q0 + [1.])

    def test_eval_empty_lift_separate_from_gate(self):
        self.sim.empty = True
        item = self.rollout()["recoveries"][0]
        self.assertEqual(item["completion"], "gate_complete")
        self.assertFalse(item["verified_lift"])
        self.assertFalse(item["verified_return"])

    def test_lift_alone_does_not_finish_return(self):
        self.cfg["routing"]["max_recovery_steps"] = 12
        item = self.rollout()["recoveries"][0]
        self.assertEqual(item["completion"], "timeout")
        self.assertTrue(item["verified_lift"])
        self.assertFalse(item["verified_return"])

    def test_eval_lift_only_config(self):
        del self.rec["return_to_p0"]
        self.rec["validation"].pop("final_object_radius_m", None)
        self.cfg["routing"]["completion"].update(mode="lift", lift_m=.025)
        item = self.rollout()["recoveries"][0]
        self.assertEqual(item["recovery_steps"], 12)
        self.assertNotIn("verified_return", item)

    def test_eval_blocked(self):
        self.sim.blocked = True
        self.assertEqual(self.rollout()["reason"], "handover_failed")
        self.model.reset.assert_not_called()

    def test_budget(self):
        self.cfg["rollout"]["max_env_steps"] = 10
        self.assertEqual(self.rollout()["reason"], "episode_budget")
        self.model.reset.assert_not_called()

    def test_right_only(self):
        self.assertEqual(self.rollout(left=False)["reason"], "ood_unrouted")
        self.model.reset.assert_not_called()


    def test_legacy_does_not_move_to_p0(self):
        del self.cfg["recovery"]
        self.cfg["routing"]["completion"] = {"mode": "fixed_steps", "fixed_steps": 2}
        attempt = self.rollout()["recoveries"][0]
        self.assertEqual(attempt["recovery_steps"], 2)
        self.assertNotIn("p0_state", attempt)
        self.assertEqual(self.trace["recovery_chunks"][0]["step"], 8)

    def test_reset_collection_cli(self):
        import json
        from .collection import collect, privileged
        for k in ("policy", "da3", "geometry_flow", "inference", "routing"):
            del self.cfg[k]
        self.rec["dataset"]["rgb_size"] = [2, 2]
        self.sim.close = Mock()
        env_api = NS(create_duobench_env=lambda ec: self.sim, RCS_NAMES=tuple(range(16)),
                     DuoBenchAdapter=lambda env, *a, **kw: env)
        with tempfile.TemporaryDirectory() as d:
            path, out = Path(d) / "config.yaml", Path(d) / "out"
            pose = Path(d) / "p0.yaml"
            pose.write_text(yaml.safe_dump({"p0": self.rec["anchor"]["resolved"]}))
            self.rec["anchor"]["path"] = str(pose)
            path.write_text(yaml.safe_dump(self.cfg))
            argv = ["collect", "--config", str(path), "--output", str(out),
                    "--episodes", "4", "--target-success", "2", "--grasp-z-mm", "12"]
            with patch.dict(sys.modules, {"arbim.envs.duobench": env_api,
                                         "arbim.geometry_flow.detector": None}), \
                    patch.object(privileged, "Scene", return_value=self.sim), \
                    patch.object(sys, "argv", argv), patch.object(collect, "run") as base:
                collect.main()
                base.assert_not_called()
            self.sim.close.assert_called_once()
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["left_ood_episodes"], 0)
            self.assertEqual(summary["saved_successful"], 2)
            self.assertEqual(summary["attempts_completed"], 2)
            for i in range(2):
                data = np.load(out / "staging" / f"episode_{i:06d}.npy", allow_pickle=True).item()
                ep = data["episodes"][0]
                validate_episode(ep)
                self.assertAlmostEqual(ep["actions"][:, 2].min(), .012, places=5)
                self.assertEqual(ep["metadata"]["seed"], 42 + i)
                self.assertEqual(ep["metadata"]["trigger"], "reset")
                self.assertNotIn("ood_left_joints", ep["metadata"])
                np.testing.assert_allclose(ep["observations"][STATE][0, :8], Q0 + [1.])
                np.testing.assert_allclose(ep["observations"][STATE][-1, :8], Q0 + [0.])

    def test_auto_resolution_metadata(self):
        from .collection.collect import reset_spec
        spec = {"camera_shapes": {k: (3, 72, 128) for k in CAMERAS}}
        torch = Mock()
        torch.load.return_value = {"contract": {"dataset_spec": spec}}
        with patch.dict(sys.modules, {"torch": torch}):
            self.assertEqual(reset_spec(self.cfg), spec)
        torch.load.assert_called_once_with(self.cfg["policy"]["checkpoint_path"],
                                           map_location="meta", weights_only=True)

    def test_preview_no_extra_steps(self):
        self.rec["output"]["pause_seconds"] = 2.
        with patch("time.sleep") as sleep:
            arm, result = self.collect()
        self.assertEqual(sleep.call_count, 3)
        self.assertEqual(list(result["checkpoints"]), ["CLOSE_CONTACT", "LIFT_OK", "RETURN_OK"])
        self.assertAlmostEqual(result["checkpoints"]["RETURN_OK"]["p0_error_m"], 0., places=5)
        self.assertEqual(result["checkpoints"]["RETURN_OK"]["step"], arm.steps)

    def test_failed_return_retains_lift_diagnostics(self):
        self.rec["output"]["pause_seconds"] = 2.
        grasped = self.sim.grasped
        self.sim.grasped = lambda: grasped() and self.sim.state[2] < .11
        with patch("time.sleep") as sleep:
            _, result = self.collect()
        self.assertEqual(sleep.call_count, 3)
        self.assertTrue(result["grasp_success"])
        self.assertFalse(result["recovery_success"])
        self.assertIn("STOP", result["checkpoints"])

    def test_reset_ignores_intermediate_contact_and_only_checks_position(self):
        self.sim.unexpected = lambda *a: (1, 2) if self.sim.state[7] == 0 else None
        self.sim.grasped = lambda: False
        self.sim.object_pose = lambda: (np.array([.12, 0., self.sim.state[2] - .02]), np.eye(3))
        arm, result = self.collect("reset")
        self.assertTrue(result["recovery_success"])
        self.assertEqual(arm.phase, "RETURN_SETTLE")
        self.assertTrue(self.rec["validation"]["collision_check"])
        self.assertAlmostEqual(result["checkpoints"]["FINAL_OBJECT"]["distance_m"], np.hypot(.02, .02), places=5)

    def test_reset_empty_grasp_runs_to_end_then_rejects(self):
        self.sim.empty = True
        arm, result = self.collect("reset")
        self.assertEqual(arm.phase, "RETURN_SETTLE")
        self.assertEqual(result["failure_reason"], "object_outside_p0")
        self.assertFalse(result["recovery_success"])
