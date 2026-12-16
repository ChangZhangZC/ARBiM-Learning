"""Simulation-only waypoint recovery. All actual movement goes through adapter.step."""
import math
import numpy as np


class RecoveryFailure(Exception):
    pass


def pose_error(a, b):
    distance = np.linalg.norm(a.translation() - b.translation())
    relative = a.rotation_m().T @ b.rotation_m()
    angle = math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    return float(distance), angle


class Oracle:
    def __init__(self, adapter, scene, cfg, observation, last_action, record, *, on_step=None):
        self.adapter, self.scene, self.cfg = adapter, scene, cfg
        self.obs, self.record = observation, record
        self.on_step = on_step
        self.anchor = np.array(observation["observation.state"][:7], np.float64)
        self.right_initial = np.array(observation["observation.state"][8:15])
        self.target = np.asarray(last_action, np.float64).copy()
        if self.target.shape != (16,) or not np.isfinite(self.target).all():
            raise ValueError("Takeover requires a valid last command")
        self.right = self.target[8:].copy()
        self.target[:7] = self.anchor
        self.robot = scene.robots["left"]
        self.solver = self.robot.get_ik()
        if self.solver is None:
            raise RuntimeError("RCS IK unavailable")
        self.motion, self.grasp, self.val = cfg["motion"], cfg["grasp"], cfg["validation"]
        self.steps = 0
        self.initial_door = scene.door_angle()
        self.initial_obj = scene.object_pose()[0]
        self.grasp_success = False
        self.return_success = False
        self.carrying = False
        self.relative = None

    def q(self):
        return np.array(self.obs["observation.state"][:7], np.float64)

    def check_q(self, q):
        q = np.asarray(q, np.float64)
        limits = np.asarray(self.robot.get_config().joint_limits)
        if q.shape != (7,) or not np.isfinite(q).all() or limits.shape != (2, 7) or np.any(q < limits[0]) or np.any(q > limits[1]):
            raise RecoveryFailure("invalid_joint_solution")
        return q

    def ik(self, goal, seed):
        local = self.robot.to_pose_in_robot_coordinates(goal)
        q = self.solver.inverse(local, seed, self.robot.get_config().tcp_offset)
        if q is None:
            raise RecoveryFailure("ik_failed")
        q = self.check_q(q)
        fk = self.robot.to_pose_in_world_coordinates(
            self.solver.forward(q, self.robot.get_config().tcp_offset))
        pos, rot = pose_error(fk, goal)
        if pos > self.motion["ik_position_tol"] or rot > math.radians(self.motion["ik_rotation_tol_deg"]):
            raise RecoveryFailure("ik_residual")
        return q

    def action(self, q, gripper):
        a = np.empty(16, np.float32)
        a[:7], a[7], a[8:] = self.check_q(q), gripper, self.right
        return a

    def relative_object(self):
        p, _ = self.scene.object_pose()
        tcp = self.scene.tcp()
        return tcp.rotation_m().T @ (p - tcp.translation())

    def execute(self, path, allow_object=False):
        if len(path) > self.motion["max_path_steps"] or self.steps + len(path) > self.cfg["max_recovery_steps"]:
            raise RecoveryFailure("recovery_step_limit")
        if self.val["collision_check"]:
            try:
                self.scene.check_waypoints(path, allow_object, self.carrying)
            except ValueError as exc:
                raise RecoveryFailure(str(exc)) from exc
        for a in path:
            obs, reward, terminated, truncated, info = self.adapter.step(a)
            self.record.append(a, obs, reward, terminated, truncated, info)
            self.obs, self.target = obs, a.copy()
            self.steps += 1
            if self.on_step is not None:
                self.on_step(self.steps, info)
            if terminated or truncated:
                raise RecoveryFailure("native_terminal")
            if self.val["collision_check"] and self.scene.unexpected(self.scene.data, allow_object) is not None:
                raise RecoveryFailure("unexpected_contact")
            if self.val["verify_right_arm"]:
                if np.max(np.abs(obs["observation.state"][8:15] - self.right_initial)) > self.val["right_joint_tol"]:
                    raise RecoveryFailure("right_arm_drift")
                if abs(self.scene.door_angle() - self.initial_door) > self.val["door_angle_tol"]:
                    raise RecoveryFailure("door_drift")
            if self.carrying and np.linalg.norm(self.relative_object() - self.relative) > self.val["slip_tol"]:
                raise RecoveryFailure("object_slip")

    def cartesian_path(self, start, goal, seed, gripper):
        p, r = pose_error(start, goal)
        n = max(1, math.ceil(p / self.motion["max_translation_step"]),
                math.ceil(r / math.radians(self.motion["max_rotation_step_deg"])))
        # Adaptive subdivision handles continuous IK solutions exceeding the joint step bound.
        while n <= self.motion["max_path_steps"]:
            q, path = seed.copy(), []
            for i in range(1, n+1):
                nxt = self.ik(start.interpolate(goal, i/n), q)
                if np.max(np.abs(nxt-q)) > self.motion["max_joint_step"]:
                    break
                path.append(self.action(nxt, gripper))
                q = nxt
            if len(path) == n:
                return path, q
            n *= 2
        raise RecoveryFailure("ik_joint_jump")

    def move(self, goal, gripper, allow_object=False):
        path, _ = self.cartesian_path(self.scene.tcp(), goal, self.q(), gripper)
        self.execute(path, allow_object)

    def hold(self, gripper, steps, allow_object=False):
        self.execute([self.action(self.target[:7], gripper) for _ in range(steps)], allow_object)

    def joint_return(self):
        q = self.q()
        n = max(1, math.ceil(np.max(np.abs(self.anchor-q)) / self.motion["max_joint_step"]))
        self.execute([self.action(q+(self.anchor-q)*i/n, 0.) for i in range(1, n+1)], True)

    def recover(self):
        from rcs._core.common import Pose
        try:
            if self.scene.grasped():
                # Do not release an object already held. No positive recovery demo.
                raise RecoveryFailure("already_grasped")
            self.hold(1., self.grasp["open_hold_steps"])
            tcp = self.scene.tcp()
            p, r = self.scene.object_pose()
            height = max(float(tcp.translation()[2]), float(p[2])+self.grasp["pre_grasp_height"])
            retreat = np.array(tcp.translation(), copy=True)
            retreat[2] = height
            self.move(Pose(translation=retreat, rotation=tcp.rotation_m()), 1.)
            # Object-local orientation candidates, using DuoBench demo convention.
            p, r = self.scene.object_pose()
            grasp_p = p + np.array([0., 0., self.grasp["tcp_height_offset"]])
            above = grasp_p + np.array([0., 0., self.grasp["pre_grasp_height"]])
            chosen = None
            for yaw in self.grasp["yaw_candidates_deg"]:
                angle = math.radians(yaw)
                rz = np.array([[math.cos(angle), -math.sin(angle), 0.],
                               [math.sin(angle), math.cos(angle), 0.], [0., 0., 1.]])
                rot = r @ rz
                pre = Pose(translation=above, rotation=rot)
                goal = Pose(translation=grasp_p, rotation=rot)
                try:
                    first, q = self.cartesian_path(self.scene.tcp(), pre, self.q(), 1.)
                    second, _ = self.cartesian_path(pre, goal, q, 1.)
                    if self.val["collision_check"]:
                        self.scene.check_waypoints(first)
                        self.scene.check_waypoints(second, True)
                except (RecoveryFailure, ValueError):
                    continue
                chosen = pre, goal
                break
            if chosen is None:
                raise RecoveryFailure("no_grasp_path")
            pre, goal = chosen
            self.move(pre, 1.)
            self.move(goal, 1., True)
            self.hold(0., self.grasp["close_hold_steps"], True)
            if not self.scene.grasped():
                raise RecoveryFailure("grasp_failed")
            self.relative = self.relative_object()
            self.carrying = True
            lift = np.array(self.scene.tcp().translation(), copy=True)
            lift[2] += self.grasp["lift_height"]
            self.move(Pose(translation=lift, rotation=self.scene.tcp().rotation_m()), 0., True)
            self.grasp_success = (self.scene.grasped() and
                                  self.scene.object_pose()[0][2] - self.initial_obj[2] >= self.grasp["min_lift_height"])
            if self.val["verify_grasp"] and not self.grasp_success:
                raise RecoveryFailure("lift_failed")
            # Safe elevated intermediate over anchor, then exact joint configuration.
            anchor_pose = self.robot.to_pose_in_world_coordinates(
                self.solver.forward(self.anchor, self.robot.get_config().tcp_offset))
            above_anchor = np.array(anchor_pose.translation(), copy=True)
            above_anchor[2] = max(above_anchor[2] + self.grasp["pre_grasp_height"],
                                  float(lift[2]))
            self.move(Pose(translation=above_anchor, rotation=anchor_pose.rotation_m()), 0., True)
            self.joint_return()
            self.hold(0., self.grasp["settle_steps"], True)
            self.return_success = bool(np.max(np.abs(self.q()-self.anchor)) <= self.val["return_joint_tol"])
            if self.val["verify_return"] and not self.return_success:
                raise RecoveryFailure("return_error")
            if not self.scene.grasped():
                raise RecoveryFailure("final_grasp_lost")
            reason = None
        except RecoveryFailure as exc:
            reason = str(exc)
        return {"recovery_success": reason is None and self.grasp_success and self.return_success,
                "grasp_success": bool(self.grasp_success), "return_success": self.return_success,
                "failure_reason": reason, "object_pose_end": self.scene.object_pose(),
                "return_joint_error": float(np.max(np.abs(self.q()-self.anchor)))}
