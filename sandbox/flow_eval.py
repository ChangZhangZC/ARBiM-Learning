"""Shared front-lit Hinge Chest evaluation for both Flow contexts."""
from contextlib import ExitStack
from datetime import datetime
from unittest.mock import patch

from sandbox.eval import front_scene


def run_flow_eval(*, arm_local):
    with front_scene(), ExitStack() as stack:
        import numpy as np
        from arbim.envs import duobench
        from arbim.rollout import eval_geometry_flow as native

        class PairedAdapter(duobench.DuoBenchAdapter):
            def reset(self, *, seed=None):
                # DuoBench samples the cube before the inner env receives reset(seed).
                if seed is not None:
                    self.env.unwrapped.np_random = np.random.default_rng(seed)
                return super().reset(seed=seed)

        stack.enter_context(patch.object(duobench, "DuoBenchAdapter", PairedAdapter))

        # Preserve the old recovery eval YAML's optional timestamp placeholder.
        resolve = native.resolve_output_options

        def output_options(args, cfg):
            directory, live, video = resolve(args, cfg)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            return directory.replace("{timestep}", stamp), live, video

        stack.enter_context(patch.object(native, "resolve_output_options", output_options))
        if arm_local:
            from arbim.geometry_flow import detector
            from sandbox.arm_flow.local import LocalMonitor

            stack.enter_context(patch.object(detector, "GeometryMonitor", LocalMonitor))

        print("[FLOW] context=" + ("arm_local" if arm_local else "coupled"), flush=True)
        native.main()
