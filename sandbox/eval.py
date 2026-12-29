"""Run arbim.rollout.eval unchanged, using the sandbox front-light environment."""
import argparse
import os
import sys
from contextlib import contextmanager
from unittest.mock import patch

from sandbox.cube_sampling import scale_cube_xy


@contextmanager
def front_scene():
    """Apply sandbox scene options only while the selected native CLI runs."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--cube-xy-scale", type=float, default=0.6,
                        help="Cube XY side length relative to DuoBench (0 < scale <= 1, default 0.6)")
    args, remaining = parser.parse_known_args()
    if not 0 < args.cube_xy_scale <= 1:
        parser.error("--cube-xy-scale must be in (0, 1]")
    if "-h" in remaining or "--help" in remaining:
        print(parser.format_help())

    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    from arbim.envs import duobench
    from sandbox.lighting.environment import create_lighting_env, register_egl_cleanup
    from sandbox.lighting.lighting import DEFAULT_CONFIG

    def front_env(settings):
        print(f"[lighting] {DEFAULT_CONFIG}", flush=True)
        env = create_lighting_env(settings, DEFAULT_CONFIG)
        register_egl_cleanup()
        try:
            scale_cube_xy(env, args.cube_xy_scale)
        except Exception:
            env.close()
            raise
        print(f"[scene] cube_xy_scale={args.cube_xy_scale:g}", flush=True)
        return env

    # The native main imports its factory at call time. Keep this override local
    # to the evaluation call and leave CLI, YAML, validation and rollout intact.
    with (patch.object(sys, "argv", [sys.argv[0], *remaining]),
          patch.object(duobench, "create_duobench_env", front_env)):
        yield


def main():
    with front_scene():
        from arbim.rollout import eval as rollout_eval
        rollout_eval.main()


if __name__ == "__main__":
    main()
