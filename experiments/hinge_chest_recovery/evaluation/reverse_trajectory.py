"""Reverse measured outbound left joints with no gripper or right-arm replay."""
import math
import numpy as np
from ..collection.oracle import RecoveryFailure


def reverse(motion, outbound, cfg):
    motion.set_phase("REVERSE")
    motion.carrying = bool(motion.scene.grasped())
    if motion.carrying:
        motion.relative = motion.relative_object()
    q = motion.q()
    path = []
    for target in reversed(outbound):
        target = motion.check_q(target)
        delta = target - q
        n = max(1, math.ceil(np.max(np.abs(delta)) / motion.motion["max_joint_step"]))
        if len(path) + n > motion.motion["max_path_steps"]:
            raise RecoveryFailure("reverse_path_too_long")
        path.extend(motion.action(q + delta * i / n, 0.) for i in range(1, n + 1))
        q = target
    motion.execute(path, allow_object=True)
    motion.set_phase("REVERSE_SETTLE")
    motion.hold(0., cfg["settle_steps"], True)
    err = float(np.max(np.abs(motion.check_q(motion.q()) - outbound[0])))
    if err > cfg["joint_tolerance"]:
        raise RecoveryFailure(f"reverse_joint_error:{err:.5f}")
    return err
