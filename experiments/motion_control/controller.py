"""World-frame TCP commands, RCS FK/IK, and absolute 16D joint execution.

This is a simulator-only interactive tool, not a collision-free motion planner.
"""
import math
import numpy as np

SIDES = ("left", "right")


def vector(value, n):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"Expected {n} finite values")
    return a


def joint_path(start, goal, max_step):
    start, goal = vector(start, 16), vector(goal, 16)
    if not math.isfinite(max_step) or max_step <= 0:
        raise ValueError("max_step must be positive")
    axes = np.r_[0:7, 8:15]
    n = max(1, math.ceil(np.max(np.abs(goal[axes] - start[axes])) / max_step))
    for i in range(1, n + 1):
        a = start + (goal - start) * (i / n)
        # Grippers are discrete commands, not interpolated widths.
        a[[7, 15]] = goal[[7, 15]] if i == n else start[[7, 15]]
        yield a


class Controller:
    def __init__(self, adapter, robots, *, max_joint_step=0.03,
                 max_translation_step=0.01, max_rotation_step_deg=5,
                 ik_position_tol=0.002, ik_rotation_tol_deg=2,
                 max_path_steps=1000, recorder=None):
        self.adapter, self.robots, self.recorder = adapter, robots, recorder
        self.max_joint_step = float(max_joint_step)
        self.max_translation_step = float(max_translation_step)
        self.max_rotation_step = math.radians(max_rotation_step_deg)
        self.ik_position_tol = float(ik_position_tol)
        self.ik_rotation_tol = math.radians(ik_rotation_tol_deg)
        self.max_path_steps = max_path_steps
        if any(not math.isfinite(v) or v <= 0 for v in (
            self.max_joint_step, self.max_translation_step, self.max_rotation_step,
            self.ik_position_tol, self.ik_rotation_tol,
        )):
            raise ValueError("Motion limits and IK tolerances must be positive")
        if type(max_path_steps) is not int or max_path_steps < 1:
            raise ValueError("max_path_steps must be a positive integer")
        self.observation = None
        self.info = {}
        self.target = None
        self.step_index = 0
        self.done = False
        self.seed = None

    def reset(self, seed=None):
        if self.recorder is not None and self.recorder.active:
            raise ValueError("Stop recording before reset")
        self.observation, self.info = self.adapter.reset(seed=seed)
        self.target = vector(self.observation["observation.state"], 16).copy()
        self.target[[7, 15]] = (self.target[[7, 15]] > 0.5).astype(float)
        self.step_index, self.done, self.seed = 0, False, seed

    def _require_ready(self):
        if self.target is None or self.done:
            raise ValueError("Reset required before executing another motion")

    @staticmethod
    def arm_slice(side):
        if side not in SIDES:
            raise ValueError("Arm must be left or right")
        offset = SIDES.index(side) * 8
        return slice(offset, offset + 7), offset + 7

    def actual_state(self):
        return vector(self.observation["observation.state"], 16).copy()

    def world_pose(self, side):
        robot = self.robots[side]
        return robot.to_pose_in_world_coordinates(robot.get_cartesian_position())

    def _check_joints(self, side, q):
        q = vector(q, 7)
        limits = np.asarray(self.robots[side].get_config().joint_limits)
        if limits.shape != (2, 7) or np.any(q < limits[0]) or np.any(q > limits[1]):
            raise ValueError(f"{side}: joint limit violation")
        return q

    def fk(self, side, q=None):
        robot = self.robots[side]
        solver = robot.get_ik()
        if solver is None:
            raise RuntimeError(f"{side}: RCS kinematics unavailable")
        q = robot.get_joint_position() if q is None else self._check_joints(side, q)
        local = solver.forward(vector(q, 7), robot.get_config().tcp_offset)
        return robot.to_pose_in_world_coordinates(local)

    @staticmethod
    def pose_error(a, b):
        distance = np.linalg.norm(a.translation() - b.translation())
        relative = a.rotation_m().T @ b.rotation_m()
        angle = math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
        return float(distance), angle

    def ik(self, side, goal_world, seed=None):
        robot = self.robots[side]
        solver = robot.get_ik()
        if solver is None:
            raise RuntimeError(f"{side}: RCS kinematics unavailable")
        q0 = robot.get_joint_position() if seed is None else seed
        local = robot.to_pose_in_robot_coordinates(goal_world)
        q = solver.inverse(local, vector(q0, 7), robot.get_config().tcp_offset)
        if q is None:
            raise ValueError(f"{side}: IK failed")
        q = self._check_joints(side, q)
        pos, rot = self.pose_error(self.fk(side, q), goal_world)
        if pos > self.ik_position_tol or rot > self.ik_rotation_tol:
            raise ValueError(f"{side}: IK residual {pos:.4f} m / {math.degrees(rot):.2f} deg")
        return q

    def _execute(self, action):
        self._require_ready()
        action = vector(action, 16)
        for side in SIDES:
            sl, g = self.arm_slice(side)
            self._check_joints(side, action[sl])
            if action[g] not in (0, 1):
                raise ValueError("Gripper commands must be 0 (close) or 1 (open)")
        # Copy pre-action images before stepping: native buffers may be reused.
        pre = None
        if self.recorder is not None and self.recorder.active:
            pre = {k: np.asarray(v).copy() for k, v in self.observation.items()}
        sent = action.astype(np.float32)
        obs, reward, terminated, truncated, info = self.adapter.step(sent)
        self.observation, self.info = obs, info
        self.target = sent.astype(np.float64)
        self.step_index += 1
        self.done = bool(terminated or truncated)
        if pre is not None:
            self.recorder.write(pre, sent, obs, reward, terminated, truncated,
                                info, self.step_index - 1)

    def _run_path(self, path):
        self._require_ready()
        if len(path) > self.max_path_steps:
            raise ValueError("Path exceeds configured maximum number of steps")
        for action in path:
            if self.done:
                break
            self._execute(action)

    def goto_joints(self, goal):
        self._require_ready()
        goal = vector(goal, 16)
        for side in SIDES:
            sl, g = self.arm_slice(side)
            self._check_joints(side, goal[sl])
            if goal[g] not in (0, 1):
                raise ValueError("Invalid gripper command")
        # Use measured moving-arm state; hold unchanged arm at last command.
        start = self.target.copy()
        actual = self.actual_state()
        for side in SIDES:
            sl, _ = self.arm_slice(side)
            if not np.array_equal(goal[sl], self.target[sl]):
                start[sl] = actual[sl]
        axes = np.r_[0:7, 8:15]
        if np.max(np.abs(goal[axes] - start[axes])) / self.max_joint_step > self.max_path_steps:
            raise ValueError("Joint path too long")
        self._run_path(list(joint_path(start, goal, self.max_joint_step)))

    def joints(self, side, q):
        self._require_ready()
        sl, _ = self.arm_slice(side)
        goal = self.target.copy()
        goal[sl] = self._check_joints(side, q)
        self.goto_joints(goal)

    def goto_pose(self, side, goal):
        self._require_ready()
        sl, _ = self.arm_slice(side)
        start = self.world_pose(side)
        distance, angle = self.pose_error(start, goal)
        n = max(1, math.ceil(distance / self.max_translation_step),
                math.ceil(angle / self.max_rotation_step))
        if n > self.max_path_steps:
            raise ValueError("Cartesian path too long")
        q = self.actual_state()[sl]
        # Precompute all IK solutions before moving. Reject discontinuous solutions.
        path = []
        for i in range(1, n + 1):
            next_q = self.ik(side, start.interpolate(goal, i / n), q)
            if np.max(np.abs(next_q - q)) > self.max_joint_step:
                raise ValueError("IK joint jump: use smaller Cartesian increments or another pose")
            a = self.target.copy()
            a[sl] = next_q
            path.append(a)
            q = next_q
        self._run_path(path)

    def translate(self, side, axis, meters):
        from rcs._core.common import Pose
        if axis not in ("x", "y", "z") or not math.isfinite(meters):
            raise ValueError("Expected x/y/z and finite meters")
        current = self.world_pose(side)
        p = np.asarray(current.translation()).copy()
        p["xyz".index(axis)] += meters
        self.goto_pose(side, Pose(translation=p, rotation=current.rotation_m()))

    def rotate(self, side, axis, degrees):
        from rcs._core.common import Pose
        from scipy.spatial.transform import Rotation
        if axis not in ("roll", "pitch", "yaw") or not math.isfinite(degrees):
            raise ValueError("Expected roll/pitch/yaw and finite degrees")
        current = self.world_pose(side)
        delta = Rotation.from_euler({"roll":"x","pitch":"y","yaw":"z"}[axis],
                                    degrees, degrees=True).as_matrix()
        self.goto_pose(side, Pose(translation=current.translation(),
                                  rotation=delta @ current.rotation_m()))

    def gripper(self, side, opened):
        self._require_ready()
        _, g = self.arm_slice(side)
        action = self.target.copy()
        action[g] = 1 if opened else 0
        self._execute(action)

    def hold(self, steps=1):
        self._require_ready()
        if type(steps) is not int or not 1 <= steps <= self.max_path_steps:
            raise ValueError("Invalid hold step count")
        self._run_path([self.target.copy() for _ in range(steps)])
