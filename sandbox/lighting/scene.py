"""One reset, one frozen pose, independent in-memory lighting variants."""
import argparse
import atexit
from datetime import datetime
import os
from pathlib import Path
import sys

import numpy as np
import yaml

from .lighting import apply_lighting

CAMERAS = ("head", "left_wrist", "right_wrist")


def options(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pose", choices=("reset", "pregrasp"), default="reset")
    parser.add_argument("--output", type=Path, default=Path("outputs/sandbox/lighting"))
    return parser


def setup_gl(headless):
    # Set the backend before importing MuJoCo or RCS.
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        if not headless:
            print("No DISPLAY. Saving RGB frames without the viewer.")
        headless = True
        os.environ.setdefault("MUJOCO_GL", "egl")
    return headless


def _pregrasp(env, sim, qpos):
    """Place the left TCP 6 cm above the cube in the render snapshot only."""
    from rcs._core.common import Pose

    robot = env.get_wrapper_attr("envs")["left"].get_wrapper_attr("robot")
    cfg, ik = robot.get_config(), robot.get_ik()
    indices = [int(sim.model.joint(name).qposadr[0]) for name in cfg.joints]
    box = sim.data.body("HingeChest_black_box_body")
    target = box.xpos + np.array([0., 0., 0.06])
    yaw = np.arctan2(box.xmat[3], box.xmat[0])
    angles = yaw + np.arange(4) * np.pi / 2
    for angle in sorted(angles, key=lambda a: -np.cos(a)):
        c, s = np.cos(angle), np.sin(angle)
        rot = np.array([[c, s, 0.], [s, -c, 0.], [0., 0., -1.]])
        goal = robot.to_pose_in_robot_coordinates(Pose(translation=target, rotation=rot))
        joints = ik.inverse(goal, qpos[indices], cfg.tcp_offset)
        if joints is None or not np.isfinite(joints).all():
            continue
        lo, hi = np.asarray(cfg.joint_limits)
        if np.any(joints < lo) or np.any(joints > hi):
            continue
        actual = robot.to_pose_in_world_coordinates(ik.forward(joints, cfg.tcp_offset))
        if (np.linalg.norm(actual.translation() - target) <= 0.002
                and np.trace(actual.rotation_m().T @ rot) >= 1 + 2 * np.cos(np.deg2rad(2))):
            qpos[indices] = joints
            return
    raise RuntimeError("Pregrasp IK failed. Try another --seed or --pose reset.")


def register_egl_cleanup():
    # RCS 0.7.4 holds a process-wide context past MuJoCo's EGL termination.
    # Release it first on CLI exit. Other backends need no intervention.
    bootstrap = sys.modules.get("rcs.sim.render_context_bootstrap")
    backend = getattr(bootstrap, "_state", None)
    context = getattr(backend, "gl_context", None)
    if getattr(backend, "backend", None) == "egl" and hasattr(context, "free"):
        atexit.register(context.free)


def snapshot(seed, pose):
    from duobench.tasks.hinge_chest import HingeChestEnvConfig
    from rcs.envs.base import ControlMode, RelativeTo

    register_egl_cleanup()
    creator = HingeChestEnvConfig()
    cfg = creator.config()
    cfg.headless = True
    cfg.control_mode, cfg.relative_to = ControlMode.JOINTS, RelativeTo.NONE
    cfg.sim_cfg.async_control, cfg.sim_cfg.realtime = True, False
    cfg.sim_cfg.frequency = 30
    cfg.wrapper_cfg.include_depth = False
    composer = creator.create_model(cfg)
    env = creator.create_env_from_model(cfg, composer)
    try:
        # RandomSquareObjsPos samples before forwarding reset(seed) to its base.
        env.unwrapped.np_random = np.random.default_rng(seed)
        env.reset(seed=seed)
        sim = env.get_wrapper_attr("sim")
        qpos = sim.data.qpos.copy()
        if pose == "pregrasp":
            _pregrasp(env, sim, qpos)
        return composer, qpos
    finally:
        env.close()


def build_scene(composer, qpos, cfg):
    import mujoco as mj

    spec = composer.spec.copy()
    apply_lighting(spec, cfg)
    model = spec.compile()
    data = mj.MjData(model)
    data.qpos[:] = qpos
    mj.mj_forward(model, data)
    return model, data


def render(model, data):
    import mujoco as mj
    from PIL import Image

    # Use the native 16:9 aspect ratio for all three Hinge Chest cameras.
    width, height = 1280, 720
    model.vis.global_.offwidth = width
    model.vis.global_.offheight = height
    frames = {}
    with mj.Renderer(model, height=height, width=width) as renderer:
        for camera in CAMERAS:
            renderer.update_scene(data, camera=camera)
            frames[camera] = Image.fromarray(renderer.render()).copy()
    return frames


def output_dir(args, qpos, presets):
    folder = args.output / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    configs = folder / "resolved_configs"
    configs.mkdir(parents=True)
    state = {"seed": args.seed, "pose": args.pose, "qpos": qpos.tolist()}
    (folder / "state.yaml").write_text(yaml.safe_dump(state))
    for name, cfg in presets.items():
        (configs / f"{name}.yaml").write_text(yaml.safe_dump({"lighting": cfg}, sort_keys=False))
    return folder
