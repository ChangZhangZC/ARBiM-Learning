import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from .collection.right_replay import load_right_actions, replay_right
from . import test_p0 as p0


class TestRightReplay(unittest.TestCase):
    def test_parquet_selection(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        from arbim.envs.duobench import RCS_NAMES
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "meta").mkdir()
            (root / "data/chunk-000").mkdir(parents=True)
            info = dict(fps=30, features=dict(action=dict(shape=[16], names=RCS_NAMES)))
            (root / "meta/info.json").write_text(json.dumps(info))
            rows = pa.table(dict(episode_index=[1, 0, 1, 1], frame_index=[1, 0, 0, 2],
                                 action=[[99.] * 8 + [i] * 8 for i in (.5, 1., 0., .7)]))
            pq.write_table(rows, root / "data/chunk-000/file-000.parquet")
            cfg = dict(root=d, episode_index=1, stop_frame=1)
            np.testing.assert_allclose(load_right_actions(cfg, 30), [[0.] * 8, [.5] * 8])
            with self.assertRaises(ValueError):
                load_right_actions(cfg, 60)
            with self.assertRaises(ValueError):
                load_right_actions(dict(cfg, stop_frame=3), 30)
            self.assertEqual(load_right_actions(dict(cfg, stop_frame=None), 30).shape, (3, 8))

    def test_replay_before_recording(self):
        case = p0.TestP0()
        case.setUp()
        self.addCleanup(case.doCleanups)
        sim = case.sim
        obs, _ = sim.reset()
        initial = obs[p0.STATE].copy()
        ctx = dict(reason="reset", last_action=initial)
        def step(command):
            sim.commands.append(command.copy())
            sim.state = command.copy()
            return sim.obs(), 0., False, False, {}
        sim.step = step
        actions = np.array([p0.HOLD + .05, p0.HOLD + .1])
        replay_right(sim, ctx, actions)
        for cmd, right in zip(sim.commands, actions):
            np.testing.assert_allclose(cmd[:8], initial[:8])
            np.testing.assert_allclose(cmd[8:], right)
        arm = p0.P0Motion(sim, sim, case.rec, ctx["observation"], ctx["last_action"], None)
        result = arm.collect(dict(trigger="reset", right_hold_action=actions[-1],
                                  object_pose_start=sim.object_pose()))
        self.assertTrue(result["recovery_success"])
        ep = arm.record.finish(result)
        p0.validate_episode(ep)
        for cmd in sim.commands[2:]:
            np.testing.assert_allclose(cmd[8:], actions[-1])
        np.testing.assert_allclose(ep["observations"][p0.STATE][0, :8], p0.Q0 + [1.])
        np.testing.assert_allclose(ep["observations"][p0.STATE][-1, :8], p0.Q0 + [0.])

    def test_terminal(self):
        adapter = Mock()
        adapter.step.return_value = ({}, 0., False, True, {})
        ctx = dict(reason="reset", last_action=np.zeros(16))
        replay_right(adapter, ctx, np.ones((5, 8)))
        self.assertEqual(ctx["reason"], "right_replay_truncated")
        adapter.step.assert_called_once()
