"""CPU check of the native rollout, adapter, stop logic and recorder without MuJoCo."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from arbim.envs import duobench
from . import evaluate


class TestEvaluate(unittest.TestCase):
    def test_defaults(self):
        cfg = evaluate.settings([])
        self.assertNotIn("routing", cfg)
        self.assertNotIn("recovery", cfg)
        self.assertEqual(cfg["geometry_flow"]["context"], "arm_local")
        self.assertFalse(cfg["inference"]["stop_on_ood"])

    def test_shadow_and_chunk_stop(self):
        cfg = evaluate.settings([])
        cams = cfg["env"]["camera_map"]
        cfg["rollout"].update(execute_steps=4, max_env_steps=6)
        cfg["inference"].update(left_nll_threshold=5, stop_on_ood=True, inference_stride=1)
        spec = dict(state_key="observation.state", state_dim=16, action_dim=16,
                    state_names=duobench.RCS_NAMES, action_names=duobench.RCS_NAMES,
                    state_shape=[16], action_shape=[16], camera_keys=list(cams),
                    camera_shapes={k: [3, 16, 16] for k in cams})
        rgb = np.zeros((16, 16, 3), np.uint8)
        arm = dict(joints=np.zeros(7), gripper=[.4])
        raw = dict(left=arm, right=arm, frames={v: {"rgb": {"data": rgb}} for v in cams.values()})
        env = NS(reset=Mock(return_value=(raw, {})), close=Mock(),
                 step=Mock(return_value=(raw, 0., False, False, {"success": False})))
        policy = NS(n_action_steps=4, n_obs_steps=2, parameters=lambda: iter([NS(device="cpu")]))
        chunk = Mock()
        chunk.detach.return_value.cpu.return_value.numpy.return_value = np.zeros((4, 16))
        inference = NS(load_inference_policy=Mock(return_value=(policy, spec, None)), seed_inference=Mock(),
                       predict=Mock(return_value={"action": [chunk]}), prepare_observation=Mock())
        sides = ("left", "right")
        expert = dict(state_key=spec["state_key"], state_names=duobench.RCS_NAMES,
                      camera_keys={s: f"observation.images.{s}_wrist" for s in sides},
                      rgb_shapes={s: [16, 16, 3] for s in sides})
        monitor = NS(reset=Mock(), needs_observation=lambda step: True, last_sample=None,
                     meta=dict(roi=dict.fromkeys(sides), state_dim=16), expert=expert,
                     contract=dict(temporal=dict(rollout_frequency=30)), checkpoint_mode="last")

        def observe(frame, step):
            self.assertAlmostEqual(frame["observation.state"][7], .4)
            if step < 2:
                monitor.last_sample = None
                return None
            monitor.last_sample = dict(step=step, rgb=dict.fromkeys(sides, rgb),
                depth=dict.fromkeys(sides, np.ones((16, 16))), history_size=3, history_required=3)
            monitor.last_sample["score"] = dict(ready=True, left_nll=10., right_nll=1.)
            return monitor.last_sample["score"]

        monitor.observe = observe
        modules = {"arbim.policy.inference_rl100_dp2d": inference,
                   __package__ + ".local": NS(LocalMonitor=Mock(return_value=monitor)),
                   "arbim.geometry_flow.checkpoint": NS(SIDES=sides),
                   "arbim.geometry_flow.depth_preprocess": NS(crop_roi=lambda x, roi: x),
                   "arbim.rollout.monitored": None}
        with TemporaryDirectory() as tmp, patch.dict(sys.modules, modules), \
                patch.object(duobench, "create_duobench_env", return_value=env), \
                patch.object(evaluate, "configure_recording_gl"):
            del sys.modules["arbim.rollout.monitored"]
            path = Path(tmp) / "eval.yaml"
            path.write_text(yaml.safe_dump(cfg))
            for shadow in (True, False):
                out = Path(tmp) / str(shadow)
                flags = ["--shadow", "--record-video"] if shadow else ["--no-record-video"]
                evaluate.main(["--config", str(path), "--episodes", "1", "--output", str(out),
                               "--no-live-view", *flags])
                row = json.loads((out / "summary.json").read_text())["episodes"][0]
                self.assertEqual(row["episode_steps"], 6 if shadow else 4)
                self.assertEqual(row["first_alert_step"], 2)
                self.assertEqual(row["ood_stopped"], not shadow)
                folder = out / "episode_000000"
                trace = json.loads((folder / "trace.json").read_text())["flow_scores"]
                self.assertEqual(trace[0]["ood_arms"], ["left"])
                self.assertEqual(len(trace), row["episode_steps"] - 1)
                for side in sides:
                    self.assertTrue((folder / f"{side}_nll.png").is_file())
                self.assertEqual((folder / "synchronized.mp4").exists(), shadow)
                if shadow:
                    import cv2
                    video = cv2.VideoCapture(str(folder / "synchronized.mp4"))
                    try:
                        self.assertEqual(int(video.get(cv2.CAP_PROP_FRAME_COUNT)), 7)
                    finally:
                        video.release()
        self.assertEqual(env.close.call_count, 2)
