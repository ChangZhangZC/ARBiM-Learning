"""Run a live Hinge Chest simulation with a sandbox lighting preset."""
from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys

import numpy as np

from .lighting import DEFAULT_CONFIG, apply_lighting, load_config
from .scene import CAMERAS, register_egl_cleanup


def _compose(creator, cfg, lighting):
    """Finish lighting before RCS compiles the model or opens its GUI."""
    sources = lighting.get("lights", [])
    if not sources or not hasattr(cfg, "visual_randomization"):
        # In particular, no_shadow must preserve every original light.
        composer = creator.create_model(cfg)
        apply_lighting(composer.spec, lighting)
        return composer

    from rcs.sim.visual_randomization import (
        LightingPreset, LightingRandomizerConfig, LightSpec, VisualRandomizerConfig,
    )

    lights = []
    for source in sources:
        fields = {k: v for k, v in source.items()
                  if k not in ("position", "direction", "name", "active")}
        fields.setdefault("castshadow", lighting.get("castshadow", True))
        lights.append(LightSpec(pos=source.get("position", (0, 0, 2)),
                                dir=source.get("direction", (0, 0, -1)), **fields))

    preset = LightingPreset(lights=lights, replace_scene_lights=lighting.get("replace_scene_lights", False))
    visual = cfg.visual_randomization or VisualRandomizerConfig()
    cfg.visual_randomization = replace(
        visual, lighting=LightingRandomizerConfig(enabled=True, presets=[preset]))
    composer = creator.create_model(cfg)
    # LightSpec in RCS 0.7.4 omits names, per-light activation and some
    # headlight fields. Apply these on the same uncompiled instance.
    spec = composer.spec
    for key, value in lighting.get("headlight", {}).items():
        setattr(spec.visual.headlight, key, value)
    existing = list(spec.lights)[:-len(sources)]
    if "castshadow" in lighting:
        for light in existing:
            light.castshadow = lighting["castshadow"]
    for light, source in zip(list(spec.lights)[-len(sources):], sources, strict=True):
        if any(other.name == source["name"] for other in existing):
            raise ValueError(f"Light already exists: {source['name']}")
        light.name = source["name"]
        light.active = source.get("active", True)
    return composer


def create_lighting_env(env_cfg, lighting_config=None):
    """Return a native Gymnasium env, with absolute joints and binary grippers."""
    import gymnasium as gym
    from duobench.tasks.hinge_chest import HingeChestEnvConfig
    from rcs.envs.base import ControlMode, RelativeTo

    for key, expected in (("backend", "duobench"), ("task", "hinge_chest"),
                          ("control_mode", "joints"), ("relative_to", "none"),
                          ("binary_gripper", True)):
        if env_cfg.get(key, expected) != expected:
            raise ValueError(f"Expected {key}={expected!r}")
    for key in ("headless", "async_control", "realtime"):
        if key in env_cfg and type(env_cfg[key]) is not bool:
            raise ValueError(f"{key} must be boolean")
    frequency = env_cfg.get("frequency", 30)
    if type(frequency) not in (int, float) or not np.isfinite(frequency) or frequency <= 0:
        raise ValueError("frequency must be positive and finite")

    creator = HingeChestEnvConfig()
    cfg = creator.config()
    cfg.control_mode, cfg.relative_to = ControlMode.JOINTS, RelativeTo.NONE
    cfg.max_relative_movement = None
    cfg.wrapper_cfg.binary_gripper = True
    cfg.wrapper_cfg.include_depth = False
    cfg.headless = env_cfg.get("headless", True)
    cfg.sim_cfg.frequency = frequency
    cfg.sim_cfg.realtime = env_cfg.get("realtime", False)
    cfg.sim_cfg.async_control = env_cfg.get("async_control", True)
    size = env_cfg.get("camera_resolution")
    if size is not None:
        if (not isinstance(size, (tuple, list)) or len(size) != 2
                or any(type(n) is not int or n < 2 or n % 2 for n in size)):
            raise ValueError("camera_resolution must be [even_width, even_height]")
        for name in CAMERAS:
            cam = cfg.camera_cfgs[name]
            cam.resolution_width, cam.resolution_height = size

    path = lighting_config if lighting_config is not None else env_cfg.get("lighting_config", DEFAULT_CONFIG)
    lighting = load_config(path) if path is not None else {"enabled": False}
    task = "duobench/hinge_chest"
    if not lighting["enabled"]:
        return gym.make(task, cfg=cfg)

    def make_scene(cfg):
        composer = _compose(creator, cfg, lighting)
        return creator.create_env_from_model(cfg, composer)

    # Keep the Gymnasium wrappers and leave the global registry untouched.
    return gym.make(replace(gym.spec(task), entry_point=make_scene), cfg=cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Lighting preset (default: front.yaml)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--steps", type=int, help="Default: until Ctrl+C in GUI, 30 steps headless")
    parser.add_argument("--save-rgb", type=Path, help="Output directory for final native RGB frames")
    args = parser.parse_args()
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if sys.platform.startswith("linux"):
        if not args.headless and not os.environ.get("DISPLAY"):
            parser.error("No DISPLAY. Use a desktop session or pass --headless.")
        # RCS renders cameras via EGL even when its separate GUI is active.
        os.environ["MUJOCO_GL"] = os.environ["PYOPENGL_PLATFORM"] = "egl"

    steps = args.steps or (30 if args.headless else None)
    print(f"[lighting] {args.config} seed={args.seed} headless={args.headless}", flush=True)
    env = create_lighting_env({"headless": args.headless, "realtime": not args.headless}, args.config)
    register_egl_cleanup()
    try:
        # The object placement wrapper draws its sample before forwarding reset.
        env.unwrapped.np_random = np.random.default_rng(args.seed)
        obs, _ = env.reset(seed=args.seed)
        model = env.get_wrapper_attr("sim").model
        print(f"[lighting] lights={model.nlight} castshadow={model.light_castshadow.tolist()}", flush=True)
        joints = {arm: np.array(obs[arm]["joints"], copy=True) for arm in ("left", "right")}
        count = 0
        print("[lighting] Holding reset joints. Ctrl+C to exit.", flush=True)
        try:
            while steps is None or count < steps:
                # Some RCS wrappers consume the action dict in place.
                action = {arm: {"joints": q.copy(), "gripper": np.ones(1, np.float32)}
                          for arm, q in joints.items()}
                obs, _, terminated, truncated, _ = env.step(action)
                count += 1
                if terminated or truncated:
                    break
        except KeyboardInterrupt:
            pass
        print(f"[lighting] steps={count}")
        if args.save_rgb:
            from PIL import Image
            args.save_rgb.mkdir(parents=True, exist_ok=True)
            for camera in CAMERAS:
                frame = obs["frames"][camera]["rgb"]["data"]
                Image.fromarray(frame).save(args.save_rgb / f"{camera}.png")
            print(f"[lighting] RGB saved to {args.save_rgb}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
