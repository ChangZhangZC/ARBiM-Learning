"""Preview one Hinge Chest trajectory in the front-lit sandbox. No dataset writes."""
import argparse
import os
from pathlib import Path
import sys

import numpy as np
import yaml

from sandbox.lighting.environment import create_lighting_env, register_egl_cleanup
from .motion import MotionError, Preview
from .right_replay import Experts, release_joints

DEFAULT = Path(__file__).with_name("config") / "hinge_chest.yaml"


def read_config(args):
    cfg = yaml.safe_load(args.config.read_text())
    if args.dataset_root is not None:
        cfg["right"]["root"] = args.dataset_root
    if args.seed is not None:
        cfg["seed"] = args.seed
    right, left = cfg["right"], cfg["left"]
    if not (-1.55 <= right["open_angle"] <= -0.8 and right["stable_steps"] >= 2
            and right["angle_tolerance"] > 0):
        raise ValueError("Invalid lid angle or stability window")
    if not (left["travel_height"] > left["release_height"] > 0.03):
        raise ValueError("Release must be above the native goal and below travel height")
    if any(left[k] <= 0 for k in ("speed", "vertical_speed", "angular_speed", "max_joint_step",
                                  "close_hold_steps", "settle_steps", "min_lift_height", "pre_grasp_height")):
        raise ValueError("Motion speeds, step counts and clearances must be positive")
    return cfg


def _scale_cube_xy(env, scale):
    """Scale only this environment's cube sampler, once before the first reset."""
    if type(scale) not in (float, int) or not 0 < scale <= 1:
        raise ValueError("cube_xy_scale must be in (0, 1]")
    if scale == 1:
        return
    from duobench.utils.helper_wrappers import RandomSquareObjsPos

    layer = env
    while layer is not None:
        if isinstance(layer, RandomSquareObjsPos) and layer.obj_joint_names == ["HingeChest_black_box_joint"]:
            layer.x_width *= scale
            layer.y_width *= scale
            return
        layer = getattr(layer, "env", None)
    raise RuntimeError("Hinge Chest cube sampler not found, cannot apply cube_xy_scale")


def make_env(cfg, headless, *, camera_resolution=(320, 180)):
    if sys.platform.startswith("linux"):
        if not headless and not os.environ.get("DISPLAY"):
            raise RuntimeError("No DISPLAY. Use --headless or a desktop session.")
        os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"
    env = create_lighting_env(dict(headless=headless, realtime=not headless,
                                   frequency=cfg["frequency"], async_control=True,
                                   camera_resolution=list(camera_resolution)))
    register_egl_cleanup()
    try:
        _scale_cube_xy(env, cfg.get("cube_xy_scale", 1.0))
    except Exception:
        env.close()
        raise
    return env


def reset(env, cfg):
    seed = cfg["seed"]
    env.unwrapped.np_random = np.random.default_rng(seed)
    obs, _ = env.reset(seed=seed)
    return Preview(env, obs, cfg)


def expert_inputs(experts, cfg, full_mode):
    right, left = cfg["right"], cfg["left"]
    episode, stop = right["episode_index"], right["stop_frame"]
    reference = None
    if full_mode and left["use_expert_rotation"]:
        # Read the release state before cropping the right replay.
        full, state = experts.read(episode, state=True)
        frame, reference = release_joints(full, state, left["expert_release_frame"])
        if reference is None:
            if not left["allow_rotation_fallback"]:
                raise ValueError("Missing left release. Set left.expert_release_frame.")
            print("[expert] no release edge, using geometric placement")
        else:
            print(f"[expert] left release frame={frame}")
        actions = full[:, 8:].copy() if stop is None else experts.read(episode, stop)
    else:
        actions = experts.read(episode, stop)
    print(f"[expert] episode={episode} frames={len(actions)}")
    return actions, reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--episode", type=int)
    parser.add_argument("--stop-frame", type=int, help="Inclusive right-arm hold frame")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--mode", choices=["full", "left", "right"], default="full",
                        help="left: standalone grasp/lift, right: open/hold, full: sequential task")
    args = parser.parse_args()
    cfg = read_config(args)
    right = cfg["right"]
    if args.episode is not None:
        right["episode_index"] = args.episode
    if args.stop_frame is not None:
        right["stop_frame"] = args.stop_frame
    if args.mode != "left":
        actions, reference = expert_inputs(Experts(cfg), cfg, args.mode == "full")
    else:
        reference = None
    print(f"[preview] mode={args.mode} seed={cfg['seed']} lighting=front")
    env = make_env(cfg, args.headless)
    try:
        run = reset(env, cfg)
        try:
            if args.mode != "left":
                run.open_lid(actions, verify_steps=3 * cfg["frequency"] if args.mode == "right" else 0)
            if args.mode != "right":
                run.run_left(lift_only=args.mode == "left", reference=reference)
        except MotionError as exc:
            raise SystemExit(f"[FAIL] phase={run.phase} step={run.steps} {exc}") from exc
        print(f"[PASS] {args.mode} steps={run.steps} cube={run.cube.xpos.round(4)}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
