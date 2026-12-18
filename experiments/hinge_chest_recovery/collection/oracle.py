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


def top_down_rotations(object_rotation, current_rotation, yaw_candidates_deg):
    """RCS Robotiq TCP +Z extends from flange toward fingers; target +Z down.
    
    Project an object horizontal axis onto the table plane, then sample
    headings around world vertical. Do not copy an arbitrary body +Z.
    """
    obj = np.asarray(object_rotation, dtype=float)
    current = np.asarray(current_rotation, dtype=float)
    if obj.shape != (3, 3) or current.shape != (3, 3) or not np.isfinite(obj).all() or not np.isfinite(current).all():
        raise ValueError("Invalid object or TCP rotation")
    x = obj[:, 0].copy()
    x[2] = 0.
    if np.linalg.norm(x) < 1e-6:
        x = obj[:, 1].copy()
        x[2] = 0.
    x /= np.linalg.norm(x)
    z = np.array([0., 0., -1.])
    y = np.cross(z, x)
    basis = np.column_stack((x, y, z))
    candidates = []
    for yaw in yaw_candidates_deg:
        a = math.radians(float(yaw))
        rz = np.array([[math.cos(a), -math.sin(a), 0.],
                       [math.sin(a), math.cos(a), 0.], [0., 0., 1.]])
        rotation = basis @ rz
        angle = math.acos(float(np.clip((np.trace(current.T @ rotation)-1)/2, -1, 1)))
        candidates.append((float(yaw), rotation, angle))
    return sorted(candidates, key=lambda item: item[2])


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
        self.phase = "INIT"
        self.planning_attempts = []
        self.selected_grasp = None
        self.diagnostic_only = bool(self.grasp.get("approach_only", False))

    def set_phase(self, phase):
        self.phase = phase
        print(f"[ORACLE] phase={phase} recovery_step={self.steps}", flush=True)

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
            raise RecoveryFailure(f"ik_failed target_world={np.round(goal.translation(), 4).tolist()}")
        q = self.check_q(q)
        fk = self.robot.to_pose_in_world_coordinates(
            self.solver.forward(q, self.robot.get_config().tcp_offset))
        pos, rot = pose_error(fk, goal)
        if pos > self.motion["ik_position_tol"] or rot > math.radians(self.motion["ik_rotation_tol_deg"]):
            raise RecoveryFailure(f"ik_residual position={pos:.6f}m rotation={math.degrees(rot):.3f}deg target_world={np.round(goal.translation(), 4).tolist()}")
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
            if self.record is not None:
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
        # Retry at most two finer discretizations; reject, never relax tolerances.
        last_error = "path_too_long"
        for _ in range(3):
            if n > self.motion["max_path_steps"]:
                break
            q, path = seed.copy(), []
            for i in range(1, n+1):
                try:
                    nxt = self.ik(start.interpolate(goal, i/n), q)
                except RecoveryFailure as exc:
                    last_error = f"waypoint={i}/{n}: {exc}"
                    break
                jump = float(np.max(np.abs(nxt-q)))
                if jump > self.motion["max_joint_step"]:
                    last_error = f"waypoint={i}/{n}: ik_joint_jump={jump:.5f}rad"
                    break
                path.append(self.action(nxt, gripper))
                q = nxt
            if len(path) == n:
                return path, q
            n *= 2
        raise RecoveryFailure(last_error)

    def move(self, goal, gripper, allow_object=False):
        path, _ = self.cartesian_path(self.scene.tcp(), goal, self.q(), gripper)
        self.execute(path, allow_object)

    def hold(self, gripper, steps, allow_object=False):
        self.execute([self.action(self.target[:7], gripper) for _ in range(steps)], allow_object)

    def joint_return(self):
        q = self.q()
        n = max(1, math.ceil(np.max(np.abs(self.anchor-q)) / self.motion["max_joint_step"]))
        self.execute([self.action(q+(self.anchor-q)*i/n, 0.) for i in range(1, n+1)], True)

    def screen(self, path, allow_object=False):
        if self.val["collision_check"]:
            try:
                self.scene.check_waypoints(path, allow_object, self.carrying)
            except ValueError as exc:
                raise RecoveryFailure(str(exc)) from exc

    def planning_log(self, mode, segment, yaw, error=None):
        item = {"mode": mode, "segment": segment, "yaw_deg": yaw,
                "error": None if error is None else str(error)}
        self.planning_attempts.append(item)
        print(f"[PLAN] {item}", flush=True)

    def plan_grasp(self, above, grasp_p, object_rotation):
        from rcs._core.common import Pose
        tcp, q0 = self.scene.tcp(), self.q()
        current_rotation = tcp.rotation_m()
        position_goal = Pose(translation=above, rotation=current_rotation)
        position_path, position_q = None, None
        try:
            position_path, position_q = self.cartesian_path(tcp, position_goal, q0, 1.)
            self.screen(position_path)
            self.planning_log("position_only", "translate", None)
        except RecoveryFailure as exc:
            position_path = None
            self.planning_log("position_only", "translate", None, exc)

        if self.diagnostic_only:
            if position_path is None:
                raise RecoveryFailure("position_only_path_failed")
            self.set_phase("POSITION_ONLY_TEST")
            self.execute(position_path)
            raise RecoveryFailure("diagnostic_approach_only")

        candidates = top_down_rotations(object_rotation, current_rotation,
                                       self.grasp["yaw_candidates_deg"])
        for yaw, rotation, angle in candidates:
            pre = Pose(translation=above, rotation=rotation)
            goal = Pose(translation=grasp_p, rotation=rotation)
            print(f"[PLAN] yaw={yaw:g}deg rotation_delta={math.degrees(angle):.1f}deg "
                  f"tcp_rotation={np.round(rotation, 3).tolist()}", flush=True)
            # Position first, then rotate above the object; fall back to the
            # original simultaneous Cartesian interpolation when necessary.
            for mode in ("staged", "direct"):
                if mode == "staged" and position_path is None:
                    continue
                segment = "pregrasp"
                try:
                    if mode == "staged":
                        turn, q = self.cartesian_path(position_goal, pre, position_q, 1.)
                        first = position_path + turn
                    else:
                        first, q = self.cartesian_path(tcp, pre, q0, 1.)
                    self.screen(first)
                    segment = "descent"
                    descent, _ = self.cartesian_path(pre, goal, q, 1.)
                    self.screen(descent, True)
                    if len(first)+len(descent)+self.steps > self.cfg["max_recovery_steps"]:
                        raise RecoveryFailure("recovery_step_limit")
                except RecoveryFailure as exc:
                    self.planning_log(mode, segment, yaw, exc)
                    continue
                self.selected_grasp = {"mode": mode, "yaw_deg": yaw,
                                       "rotation": rotation.tolist()}
                self.planning_log(mode, "accepted", yaw)
                return first, goal
        raise RecoveryFailure("no_grasp_path")

    def recover(self):
        from rcs._core.common import Pose
        try:
            self.set_phase("CHECK_GRASP")
            print(f"[ORACLE] anchor={self.anchor.tolist()} right_hold={self.right.tolist()}", flush=True)
            if self.scene.grasped():
                # Do not release an object already held. No positive recovery demo.
                raise RecoveryFailure("already_grasped")
            self.set_phase("OPEN_GRIPPER")
            self.hold(1., self.grasp["open_hold_steps"])
            tcp = self.scene.tcp()
            p, r = self.scene.object_pose()
            height = max(float(tcp.translation()[2]), float(p[2])+self.grasp["pre_grasp_height"])
            retreat = np.array(tcp.translation(), copy=True)
            retreat[2] = height
            self.set_phase("RETREAT")
            self.move(Pose(translation=retreat, rotation=tcp.rotation_m()), 1.)
            p, r = self.scene.object_pose()
            grasp_p = p + np.array([0., 0., self.grasp["tcp_height_offset"]])
            above = grasp_p + np.array([0., 0., self.grasp["pre_grasp_height"]])
            self.set_phase("PLAN_GRASP")
            print(f"[ORACLE] object={p.tolist()} pregrasp={above.tolist()} "
                  f"grasp={grasp_p.tolist()} current_tcp={self.scene.tcp().translation().tolist()}", flush=True)
            first, goal = self.plan_grasp(above, grasp_p, r)
            self.set_phase("PRE_GRASP")
            self.execute(first)
            self.set_phase("DESCEND")
            # Replan from measured state after the actual pre-grasp motion.
            self.move(goal, 1., True)
            self.set_phase("CLOSE_GRIPPER")
            self.hold(0., self.grasp["close_hold_steps"], True)
            if not self.scene.grasped():
                raise RecoveryFailure("grasp_failed")
            self.relative = self.relative_object()
            self.carrying = True
            lift = np.array(self.scene.tcp().translation(), copy=True)
            lift[2] += self.grasp["lift_height"]
            self.set_phase("LIFT")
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
            self.set_phase("RETURN")
            self.move(Pose(translation=above_anchor, rotation=anchor_pose.rotation_m()), 0., True)
            self.joint_return()
            self.hold(0., self.grasp["settle_steps"], True)
            self.set_phase("VERIFY")
            self.return_success = bool(np.max(np.abs(self.q()-self.anchor)) <= self.val["return_joint_tol"])
            if self.val["verify_return"] and not self.return_success:
                raise RecoveryFailure("return_error")
            if not self.scene.grasped():
                raise RecoveryFailure("final_grasp_lost")
            reason = None
        except RecoveryFailure as exc:
            reason = str(exc)
        print(f"[ORACLE END] phase={self.phase} steps={self.steps} reason={reason}", flush=True)
        return {"recovery_success": reason is None and self.grasp_success and self.return_success,
                "grasp_success": bool(self.grasp_success), "return_success": self.return_success,
                "failure_reason": reason, "failure_phase": self.phase if reason else None,
                "planning_attempts": self.planning_attempts, "selected_grasp": self.selected_grasp,
                "object_pose_end": self.scene.object_pose(),
                "return_joint_error": float(np.max(np.abs(self.q()-self.anchor)))}
