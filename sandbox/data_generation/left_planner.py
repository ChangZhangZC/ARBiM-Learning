"""World-frame Hinge Chest grasp. Uses the native RCS solver."""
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
    def __init__(self, env, cfg, hz, *, arm="left"):
        from rcs._core.common import Pose
        self.pose = Pose
        self.cfg, self.hz = cfg, hz
        self.robot = env.get_wrapper_attr("envs")[arm].get_wrapper_attr("robot")
        self.ik = self.robot.get_ik()
        self.offset = self.robot.get_config().tcp_offset
        self.lo, self.hi = np.asarray(self.robot.get_config().joint_limits)
        if self.ik is None:
            raise MotionError(f"Missing {arm} arm IK solver")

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

    def curve(self, seed, sample, duration):
        """Time-scale the entire curve together, preserving intermediate velocity."""
        n = max(4, math.ceil(duration * self.hz))
        for _ in range(4):
            path, q = [], seed
            prev = self.fk(seed)
            scale = 1.
            for i in range(1, n + 1):
                goal = sample(i / n)
                nxt = self.solve(goal, q)
                delta = goal.translation() - prev.translation()
                angle = math.acos(np.clip((np.trace(prev.rotation_m().T @ goal.rotation_m()) - 1) / 2, -1, 1))
                scale = max(scale, np.max(np.abs(nxt - q)) / self.cfg["max_joint_step"],
                            np.linalg.norm(delta) * self.hz / self.cfg["speed"],
                            angle * self.hz / self.cfg["angular_speed"])
                path.append(nxt)
                q, prev = nxt, goal
            if scale <= 1.00001:
                return path
            n = math.ceil(n * min(scale * 1.02, 2))
        raise MotionError("Discontinuous IK or excessive speed")

    def pick(self, seed, cube, rotation, check):
        start = self.fk(seed)
        p0 = start.translation()
        grasp = cube + [0., 0., self.cfg["tcp_height_offset"]]
        dz = p0[2] - grasp[2]
        if dz <= self.cfg["pre_grasp_height"]:
            raise MotionError("Insufficient approach height")
        # Finish XY alignment at the pre-grasp height. Z never stops there.
        align = float(np.interp(1 - self.cfg["pre_grasp_height"] / dz,
                                smooth(np.linspace(0, 1, 501)), np.linspace(0, 1, 501)))
        duration = max(1.875 * dz / self.cfg["speed"],
                       1.875 * self.cfg["pre_grasp_height"] / ((1 - align) * self.cfg["vertical_speed"]))
        errors = []
        align_wrist = self.cfg.get("align_grasp_to_cube", False)
        if type(align_wrist) is not bool:
            raise ValueError("left.align_grasp_to_cube must be a boolean")
        initial = start.rotation_m().copy()
        candidates = face_rotations(rotation, initial) if align_wrist else [initial]
        for rot in candidates:
            target = self.pose(translation=grasp, rotation=rot)

            def sample(t):
                pose = start.interpolate(target, smooth(t / align))
                p = pose.translation().copy()
                p[2] = p0[2] - dz * smooth(t)
                return self.pose(translation=p, rotation=pose.rotation_m() if align_wrist else initial)

            try:
                approach = self.curve(seed, sample, duration)
                check(approach)
                print(f"[pick] cube={cube.round(4)} yaw={np.degrees(np.arctan2(rot[1,0], rot[0,0])):.1f} deg")
                return approach, rot
            except MotionError as exc:
                errors.append(str(exc))
        raise MotionError(f"No feasible grasp: {errors}")

    def carry(self, seed, cube, site, rot, *, lift_only=False):
        tcp, start = self.tcp(), self.fk(seed)
        offset = tcp.rotation_m().T @ (cube - tcp.translation())
        origin = start.translation() + start.rotation_m() @ offset
        target = site + [*self.cfg["place_xy"], self.cfg["release_height"]]
        peak = site[2] + self.cfg["travel_height"]
        end = self.pose(translation=target, rotation=rot)
        up, down = peak - origin[2], peak - target[2]
        if up < self.cfg["min_lift_height"]:
            raise MotionError("Travel height too low")
        # Overlap the lateral sweep with both vertical legs. Pure vertical start
        # until the cube clears the table, then level off and descend.
        def sample(t):
            u = 0.48 * t if lift_only else t
            blend = 0. if lift_only else smooth((u - 0.20) / 0.74)
            center = origin + (target - origin) * blend
            center[2] = (origin[2] + up * smooth(u / 0.48) if u <= 0.48
                         else peak - down * smooth((u - 0.60) / 0.40))
            r = start.interpolate(end, blend).rotation_m()
            return self.pose(translation=center - r @ offset, rotation=r)

        duration = 1.875 * up / self.cfg["vertical_speed"]
        if not lift_only:
            duration = max(duration / .48, 1.875 * down / (.40 * self.cfg["vertical_speed"]),
                           1.875 * np.linalg.norm(target[:2] - origin[:2]) / (.74 * self.cfg["speed"]))
        return self.curve(seed, sample, duration)


def smooth(u):
    u = np.clip(u, 0., 1.)
    return u**3 * (10 - 15*u + 6*u*u)
