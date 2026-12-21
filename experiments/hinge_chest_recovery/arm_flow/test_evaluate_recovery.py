"""CPU integration with the native rollout and simulated P0 control."""
import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from . import evaluate_recovery as entry
from ..test_closed_loop import Monitor
from ..test_p0 import Simulation, Pose, Q0, HOLD, ROT, STATE, CAMERAS


class TestRecoveryEntry(unittest.TestCase):
    def test_base_options_and_limits(self):
        with TemporaryDirectory() as tmp:
            base = yaml.safe_load(Path(__file__).with_name("eval.yaml").read_text())
            base["inference"].update(left_nll_threshold=420, right_nll_threshold=550)
            base["geometry_flow"]["model_dir"] = "local-run"
            path = Path(tmp) / "my.yaml"
            path.write_text(yaml.safe_dump(base))
            cfg = entry.settings(["--config", str(path), "--episodes", "2", "--record-video",
                                  "--device", "cpu"], argparse.ArgumentParser(allow_abbrev=False))
            self.assertEqual(cfg["geometry_flow"]["model_dir"], "local-run")
            self.assertEqual(cfg["rollout"]["num_episodes"], 2)
            self.assertTrue(cfg["inference"]["stop_on_ood"])
            self.assertEqual(cfg["inference"]["left_nll_threshold"], 420)
            self.assertEqual(cfg["inference"]["right_nll_threshold"], 550)
            self.assertTrue(cfg["routing"]["output"]["record_video"])
            self.assertEqual(cfg["routing"]["policies"]["recovery_left"]["device"], "cpu")

    def test_entry_takeover_recheck_and_resume(self):
        self.run_takeover(False)

    def test_recording_is_continuous_across_recovery(self):
        self.run_takeover(True)

    def run_takeover(self, video):
        sim = Simulation()
        sim.last_raw_observation = {"frames": {name: {"rgb": {"data": np.zeros((16, 16, 3), np.uint8)}}
                                                for name in ("head", "left_wrist", "right_wrist")}}
        sim.reset = Mock(wraps=sim.reset)
        sim.close = Mock()
        sim.object_pose = lambda: (sim.state[:3] - [0., 0., .02], ROT)
        monitor = Monitor([1100, 100])
        monitor.contract = {"temporal": {}}
        monitor.checkpoint_mode = "last"
        monitor.meta = {"roi": {"left": None, "right": None}}
        local = Mock(return_value=monitor)
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = np.tile(
            np.r_[np.zeros(7), 1., HOLD], (8, 1))
        base = NS(policy=NS(n_obs_steps=2, n_action_steps=8,
                            parameters=lambda: iter([NS(device="cpu")])),
                  spec=dict(state_key=STATE, camera_keys=CAMERAS, action_dim=16), deterministic=True)
        recovery = Mock()
        recovery.chunk.side_effect = [np.zeros((4, 8))] * 2 + [np.tile(Q0 + [0.], (4, 1))]
        modules = {
            "arbim.policy.inference_rl100_dp2d": NS(prepare_observation=Mock(), predict=Mock(
                return_value={"action": [tensor]}), seed_inference=Mock()),
            "arbim.envs.duobench": NS(DuoBenchAdapter=Mock(return_value=sim),
                create_duobench_env=Mock(return_value=sim), validate_dataset_spec=Mock()),
            "arbim.rollout.monitoring.observation": NS(monitor_observation=lambda *a: sim, validate_monitor=Mock()),
            "arbim.geometry_flow.checkpoint": NS(SIDES=("left", "right")),
            "arbim.geometry_flow.depth_preprocess": NS(crop_roi=lambda x, roi: x),
            __package__ + ".local": NS(LocalMonitor=local),
            "rcs._core.common": NS(Pose=Pose),
        }
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), \
                patch.object(entry.evaluate_closed_loop, "Scene", return_value=sim), \
                patch.object(entry.evaluate, "load", side_effect=[base, recovery]):
            sys.modules.pop("arbim.rollout.monitored", None)
            root = Path(tmp)
            (root / "contract.json").write_text("{}")
            (root / "last.ckpt").touch()
            p0 = root / "p0.yaml"
            p0.write_text(yaml.safe_dump({"p0": dict(task="hinge_chest", arm="left", frame="world",
                gripper=1., joints_rad=Q0, tcp_xyz_m=Q0[:3], tcp_rotation=ROT.tolist())}))
            extra = yaml.safe_load(Path(__file__).with_name("recovery.yaml").read_text())
            extra["routing"].update(oracle_metrics=False, ood_pause_seconds=0.)
            extra["recovery"]["anchor"]["path"] = str(p0)
            path = root / "recovery.yaml"
            path.write_text(yaml.safe_dump(extra))
            out = root / "out"
            base_cfg = yaml.safe_load(Path(__file__).with_name("eval.yaml").read_text())
            base_cfg["rollout"]["max_env_steps"] = 112
            base_path = root / "eval.yaml"
            base_path.write_text(yaml.safe_dump(base_cfg))
            entry.main(["--config", str(base_path), "--episodes", "1", "--model-dir", str(root), "--no-live-view",
                        "--record-video" if video else "--no-record-video", "--output", str(out), "--recovery-config", str(path),
                        "--left-checkpoint", str(root / "last.ckpt"), "--left-nll-threshold", "900"])
            sim.reset.assert_called_once()
            sim.close.assert_called_once()
            local.assert_called_once()
            recovery.reset.assert_called_once()
            summary = json.loads((out / "summary.json").read_text())
            self.assertEqual(summary["rechecks"], 1)
            self.assertEqual(summary["base_resumptions"], 1)
            folder = out / "episode_000000"
            self.assertTrue((folder / "left_nll.png").is_file())
            scores = json.loads((folder / "trace.json").read_text())["flow_scores"]
            self.assertEqual(scores[0]["ood_arms"], ["left"])
            self.assertTrue(scores[1]["recheck"])
            self.assertEqual(scores[1]["monitor_step"], scores[0]["monitor_step"])
            self.assertGreater(scores[1]["step"], scores[0]["step"])
            self.assertFalse(scores[2]["recheck"])
            if video:
                import cv2
                stream = cv2.VideoCapture(str(folder / "synchronized.mp4"))
                try:
                    self.assertEqual(int(stream.get(cv2.CAP_PROP_FRAME_COUNT)), len(sim.commands) + 1)
                finally:
                    stream.release()
