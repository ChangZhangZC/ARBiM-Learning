"""Read-only simulator metrics, never used to choose actions or switch policies."""
import numpy as np


def snapshot(env, cfg):
    from duobench.utils.helper_wrappers import get_bodies_in_contact_with_gripper_pad
    sim = env.get_wrapper_attr("sim")
    body = sim.model.body(cfg["target_body"]).id
    door = sim.data.joint(cfg["door_joint"]).qpos[0]
    return {"object_position": np.asarray(sim.data.xpos[body]).tolist(),
            "left_grasped": bool(body in get_bodies_in_contact_with_gripper_pad(sim, "left")),
            "right_grasped": bool(body in get_bodies_in_contact_with_gripper_pad(sim, "right")),
            "door_angle": float(door)}
