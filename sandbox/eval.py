"""Run arbim.rollout.eval unchanged, using the sandbox front-light environment."""
import os
import sys
from unittest.mock import patch


def main():
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    from arbim.envs import duobench
    from arbim.rollout import eval as rollout_eval
    from sandbox.lighting.environment import create_lighting_env, register_egl_cleanup
    from sandbox.lighting.lighting import DEFAULT_CONFIG

    def front_env(settings):
        print(f"[lighting] {DEFAULT_CONFIG}", flush=True)
        env = create_lighting_env(settings, DEFAULT_CONFIG)
        register_egl_cleanup()
        return env

    # The native main imports its factory at call time. Keep this override local
    # to the evaluation call and leave CLI, YAML, validation and rollout intact.
    with patch.object(duobench, "create_duobench_env", front_env):
        rollout_eval.main()


if __name__ == "__main__":
    main()
