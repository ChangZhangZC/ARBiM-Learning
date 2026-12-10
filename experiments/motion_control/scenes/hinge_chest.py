"""Reuse ARBiM's existing absolute-joint Hinge-Chest environment contract."""
from arbim.envs.duobench import (
    CAMERAS, RCS_NAMES, DuoBenchAdapter, create_duobench_env,
)


def create_scene(settings, image_size):
    if settings.get("task") != "hinge_chest":
        raise ValueError("Only hinge_chest is supported in V1")
    width, height = image_size
    if any(type(v) is not int or v < 2 or v % 2 for v in (width, height)):
        raise ValueError("image_size must be two positive even integers")
    camera_map = {f"observation.images.{name}": name for name in CAMERAS}
    spec = {
        "state_key": "observation.state",
        "state_dim": 16, "action_dim": 16,
        "state_shape": (16,), "action_shape": (16,),
        "state_names": RCS_NAMES, "action_names": RCS_NAMES,
        "camera_keys": tuple(camera_map),
        "camera_shapes": {key: (3, height, width) for key in camera_map},
    }
    env = create_duobench_env(settings)
    try:
        adapter = DuoBenchAdapter(
            env, spec, camera_map,
            binarize_state_gripper=True,
            gripper_threshold=settings.get("gripper_threshold", 0.9),
        )
        # RCS MultiRobotWrapper owns the two RobotWrapper chains.
        envs = env.get_wrapper_attr("envs")
        robots = {side: envs[side].get_wrapper_attr("robot")
                  for side in ("left", "right")}
        return adapter, robots
    except Exception:
        env.close()
        raise
