"""World-frame, top-down Hinge Chest grasp. Uses the native RCS solver."""
import math

import numpy as np


class MotionError(RuntimeError):
    """A failed preview, with a reason suitable for the console."""


def face_rotations(rotation, current):
    """Sort opposed face pairs (including wrist flips) by SO(3) distance."""
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    candidates = []
    for angle in yaw + np.arange(4) * np.pi / 2:
        c, s = np.cos(angle), np.sin(angle)
        candidates.append(np.array([[c, s, 0.], [s, -c, 0.], [0., 0., -1.]]))
    return sorted(candidates, key=lambda r: -np.trace(current.T @ r))


class Planner:
    def __init__(self, env, cfg, hz):
        from rcs._core.common import Pose
        self.pose = Pose
        self.cfg, self.hz = cfg, hz
        self.robot = env.get_wrapper_attr("envs")["left"].get_wrapper_attr("robot")
        self.ik = self.robot.get_ik()
        self.offset = self.robot.get_config().tcp_offset
        self.lo, self.hi = np.asarray(self.robot.get_config().joint_limits)
        if self.ik is None:
            raise MotionError("Missing left arm IK solver")

    def tcp(self):
        return self.robot.to_pose_in_world_coordinates(self.robot.get_cartesian_position())

    def fk(self, q):
        return self.robot.to_pose_in_world_coordinates(self.ik.forward(q, self.offset))

    def solve(self, goal, seed):
        local = self.robot.to_pose_in_robot_coordinates(goal)
        q = self.ik.inverse(local, seed, self.offset)
        if q is None or not np.isfinite(q).all() or np.any(q < self.lo) or np.any(q > self.hi):
            raise MotionError(f"IK/limits at {goal.translation().round(4)}")
        actual = self.fk(q)
        if (np.linalg.norm(actual.translation() - goal.translation()) > 0.002 or
                np.trace(actual.rotation_m().T @ goal.rotation_m()) < 1 + 2 * math.cos(math.radians(2))):
            raise MotionError("Excessive IK residual")
        return q

    def segment(self, seed, position, rotation, *, vertical=False):
        start = self.fk(seed)
        target = self.pose(translation=position, rotation=rotation)
        angle = math.acos(np.clip((np.trace(start.rotation_m().T @ rotation) - 1) / 2, -1, 1))
        speed = self.cfg["vertical_speed" if vertical else "speed"]
        duration = max(np.linalg.norm(position - start.translation()) / speed,
                       angle / self.cfg["angular_speed"])
        # Peak derivative of quintic smoothstep is 1.875.
        n = max(2, math.ceil(1.875 * self.hz * duration))
        for _ in range(3):
            path = []
            q = seed
            for i in range(1, n + 1):
                u = i / n
                s = u**3 * (10 - 15*u + 6*u*u)
                nxt = self.solve(start.interpolate(target, s), q)
                if np.max(np.abs(nxt - q)) > self.cfg["max_joint_step"]:
                    break
                path.append(nxt)
                q = nxt
            else:
                return path
            n *= 2
        raise MotionError("Discontinuous IK or excessive joint step")

    def pick(self, seed, cube, rotation, height, check):
        grasp = cube + [0., 0., self.cfg["tcp_height_offset"]]
        above = grasp + [0., 0., self.cfg["pre_grasp_height"]]
        errors = []
        for rot in face_rotations(rotation, self.tcp().rotation_m()):
            try:
                approach = self.segment(seed, above, rot)
                descend = self.segment(approach[-1], grasp, rot, vertical=True)
                lift = self.segment(descend[-1], grasp + [0., 0., height], rot, vertical=True)
                check(approach + descend)
                print(f"[pick] cube={cube.round(4)} yaw={np.degrees(np.arctan2(rot[1,0], rot[0,0])):.1f} deg")
                return approach, descend, lift, rot
            except MotionError as exc:
                errors.append(str(exc))
        raise MotionError(f"No feasible grasp: {errors}")

    def place(self, seed, cube, site, rot):
        # Keep orientation fixed. Measure the actual grasp offset after lifting.
        tcp = self.tcp()
        offset = tcp.rotation_m().T @ (cube - tcp.translation())
        target = site + [*self.cfg["place_xy"], self.cfg["release_height"]]
        above = target.copy()
        above[2] = site[2] + self.cfg["travel_height"]
        transfer = self.segment(seed, above - rot @ offset, rot)
        lower = self.segment(transfer[-1], target - rot @ offset, rot, vertical=True)
        return transfer, lower
