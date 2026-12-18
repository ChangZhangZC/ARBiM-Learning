"""Fixed left-arm handover shared by demonstration collection and policy eval."""
import math
import time
from pathlib import Path

import numpy as np
import yaml

from .oracle import Oracle, RecoveryFailure, pose_error
from .recorder import Episode


def resolve_p0(cfg):
    """Validate once before loading models. Embed calibration in the run snapshot."""
    recovery = cfg.get("recovery", {})
    anchor = recovery.get("anchor", {})
    if anchor.get("mode") != "fixed_p0":
        return None
    pose = yaml.safe_load(Path(anchor["path"]).read_text())["p0"]
    if (pose["task"], pose["arm"], pose["frame"], pose["gripper"]) != (
            "hinge_chest", "left", "world", 1.):
        raise ValueError("Expected open left Hinge Chest P0 in world coordinates")
    for key, shape in (("joints_rad", (7,)), ("tcp_xyz_m", (3,)), ("tcp_rotation", (3, 3))):
        value = np.asarray(pose[key], float)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid P0 {key}")
    rot = np.asarray(pose["tcp_rotation"], float)
    if (not np.allclose(rot.T @ rot, np.eye(3), atol=1e-5)
            or np.linalg.det(rot) < 0 or rot[2, 2] > -math.cos(math.radians(2))):
        raise ValueError("P0 requires a proper downward TCP rotation")
    if type(recovery.get("return_to_p0", False)) is not bool:
        raise ValueError("recovery.return_to_p0 must be boolean")
    radius = recovery["validation"].get("final_object_radius_m")
    if radius is not None and (not recovery.get("return_to_p0") or type(radius) not in (float, int)
                               or not np.isfinite(radius) or radius <= 0):
        raise ValueError("Final object check requires P0 return and positive finite radius")
    grasp = recovery["grasp"]
    if (not recovery["validation"]["collision_check"] or not recovery["validation"]["verify_right_arm"]
            or recovery["right_arm"]["mode"] != "hold_last_action"
            or not cfg["env"].get("binarize_state_gripper", True)
            or grasp.get("approach_only") or not 0 < grasp["min_lift_height"] <= grasp["lift_height"]
            or min(grasp["open_hold_steps"], grasp["close_hold_steps"], grasp["settle_steps"]) < 1):
        raise ValueError("Invalid fixed P0 motion, validation or grasp settings")
    anchor["resolved"] = pose
    return pose


class P0Motion(Oracle):
    """Use the same step, IK, collision and right-hold checks as the collector."""

    def approach(self):
        from rcs._core.common import Pose
        self.set_phase("P0_CHECK")
        p0 = self.cfg["anchor"]["resolved"]
        q0 = self.check_q(p0["joints_rad"])
        self.rotation = np.asarray(p0["tcp_rotation"], float)
        goal = Pose(translation=np.asarray(p0["tcp_xyz_m"], float), rotation=self.rotation)
        self.p0_goal = goal
        fk = self.robot.to_pose_in_world_coordinates(
            self.solver.forward(q0, self.robot.get_config().tcp_offset))
        self.check_tcp(fk, goal)
        # Never open on a held object. No object position or heading in this path.
        if self.scene.grasped():
            raise RecoveryFailure("already_grasped")
        self.set_phase("P0_OPEN")
        self.hold(1., self.grasp["open_hold_steps"])
        self.set_phase("P0_RETREAT")
        tcp = self.scene.tcp()
        retreat = np.array(tcp.translation(), copy=True)
        if retreat[2] < goal.translation()[2]:
            retreat[2] = goal.translation()[2]
            self.move(Pose(translation=retreat, rotation=tcp.rotation_m()), 1.)
        # Target the taught joints to remove redundant-IK branch ambiguity.
        self.set_phase("P0_MOVE")
        self.move_to_joints(q0, 1.)
        self.set_phase("P0_SETTLE")
        self.hold(1., self.grasp["settle_steps"])
        for _ in range(3):
            self.hold(1., 1)
            self.check_tcp(self.scene.tcp(), goal)
            if (np.max(np.abs(self.check_q(self.q()) - q0)) > self.val["return_joint_tol"]
                    or self.obs["observation.state"][7] != 1.):
                raise RecoveryFailure("p0_not_settled")
        return self.obs

    def move_to_joints(self, q0, gripper):
        q = self.q()
        n = max(1, math.ceil(np.max(np.abs(q0 - q)) / self.motion["max_joint_step"]))
        path = [self.action(q + (q0 - q) * i / n, gripper) for i in range(1, n + 1)]
        self.execute(path, allow_object=self.carrying)

    def return_with_object(self, start_z):
        # Strict mode also screens the carried object.
        self.set_phase("RETURN_P0")
        q0 = self.check_q(self.cfg["anchor"]["resolved"]["joints_rad"])
        self.move(self.p0_goal, 0., True)
        # Resolve residual redundant-joint differences at the taught TCP.
        self.move_to_joints(q0, 0.)
        self.set_phase("RETURN_SETTLE")
        self.hold(0., self.grasp["settle_steps"], True)
        if self.final_radius is not None:
            position = self.scene.object_pose()[0]
            distance = float(np.linalg.norm(position - self.p0_goal.translation()))
            self.checkpoints["FINAL_OBJECT"] = dict(position_m=position.tolist(),
                distance_m=distance, radius_m=self.final_radius)
            print(f"[FINAL_OBJECT] distance={distance*1000:.1f}mm "
                  f"limit={self.final_radius*1000:.1f}mm", flush=True)
            if not np.isfinite(distance) or distance > self.final_radius:
                raise RecoveryFailure("object_outside_p0")
            return
        for _ in range(3):
            self.hold(0., 1, True)
            self.check_tcp(self.scene.tcp(), self.p0_goal)
            if np.max(np.abs(self.check_q(self.q()) - q0)) > self.val["return_joint_tol"]:
                raise RecoveryFailure("p0_return_joint_error")
            dz = float(self.scene.object_pose()[0][2] - start_z)
            if (self.obs["observation.state"][7] != 0. or not self.scene.grasped()
                    or not np.isfinite(dz) or dz < self.grasp["min_lift_height"]):
                raise RecoveryFailure("p0_return_grasp_lost")

    def check_tcp(self, actual, goal):
        pos, rot = pose_error(actual, goal)
        if (not np.isfinite([pos, rot]).all() or pos > self.motion["ik_position_tol"]
                or rot > math.radians(self.motion["ik_rotation_tol_deg"])):
            raise RecoveryFailure(f"p0_pose_error:{pos:.5f}m/{math.degrees(rot):.2f}deg")

    def inspect_stage(self, label, start_z, failure=None):
        distance, angle = pose_error(self.scene.tcp(), self.p0_goal)
        dz = float(self.scene.object_pose()[0][2] - start_z)
        item = dict(phase=self.phase, step=self.steps, contact=None if self.final_radius is not None else bool(self.scene.grasped()),
                    gripper=float(self.obs["observation.state"][7]), lift_m=dz,
                    p0_error_m=distance, p0_angle_deg=math.degrees(angle), failure=failure)
        self.checkpoints[label] = item
        print(f"[{label}] phase={self.phase} contact={item['contact']} gripper={item['gripper']:.1f} "
              f"object_dz={dz*1000:.1f}mm P0_error={distance*1000:.1f}mm "
              f"reason={failure or '-'}", flush=True)
        pause = self.cfg.get("output", {}).get("pause_seconds", 0.)
        if pause:
            time.sleep(pause)

    def collect(self, metadata):
        """Start V1 staging only at measured P0. Drop every incomplete attempt."""
        from rcs._core.common import Pose
        self.checkpoints = {}
        self.final_radius = (self.val.get("final_object_radius_m")
                             if metadata.get("trigger") == "reset" else None)
        start = self.scene.object_pose()
        try:
            self.approach()
            if self.final_radius is not None:
                # Only the recorded simulation segment. Keep IK, limits, step
                # budget and native terminal handling. Do not mutate eval config.
                self.val = dict(self.val, collision_check=False, verify_right_arm=False)
            returning = self.cfg.get("return_to_p0", False)
            start = self.scene.object_pose()
            source = "reset" if metadata.get("trigger") == "reset" else "ood"
            self.record = Episode(self.obs, {**metadata, "anchor_left_joints": self.q(),
                f"{source}_left_joints": self.anchor.copy(), f"object_pose_{source}": metadata["object_pose_start"],
                "object_pose_start": start, "handover_steps": self.steps,
                "p0": self.cfg["anchor"]["resolved"], "skill": "p0_grasp_return" if returning else "p0_grasp_lift"})
            self.selected_grasp = {"mode": "fixed_p0", "rotation": self.rotation.tolist()}
            grasp = start[0] + [0., 0., self.grasp["tcp_height_offset"]]
            above = grasp + [0., 0., self.grasp["pre_grasp_height"]]
            self.set_phase("PRE_GRASP")
            self.move(Pose(translation=above, rotation=self.rotation), 1.)
            self.set_phase("DESCEND")
            self.move(Pose(translation=grasp, rotation=self.rotation), 1., True)
            self.set_phase("CLOSE_GRIPPER")
            self.hold(0., self.grasp["close_hold_steps"], True)
            if self.final_radius is None:
                if not self.scene.grasped():
                    raise RecoveryFailure("grasp_failed")
                self.inspect_stage("CLOSE_CONTACT", start[0][2])
                self.relative = self.relative_object()
                self.carrying = True
            else:
                self.inspect_stage("CLOSED", start[0][2])
            self.set_phase("LIFT")
            lift = self.scene.tcp().translation() + np.array([0., 0., self.grasp["lift_height"]])
            self.move(Pose(translation=lift, rotation=self.rotation), 0., True)
            self.hold(0., self.grasp["settle_steps"], True)
            if self.final_radius is None:
                end = self.scene.object_pose()
                lifted = float(end[0][2] - start[0][2])
                if not self.scene.grasped() or not np.isfinite(lifted) or lifted < self.grasp["min_lift_height"]:
                    raise RecoveryFailure("lift_failed")
                self.inspect_stage("LIFT_OK", start[0][2])
            else:
                self.inspect_stage("LIFT_END", start[0][2])
            if returning:
                self.return_with_object(start[0][2])
                self.inspect_stage("RETURN_OK", start[0][2])
            failure = None
        except RecoveryFailure as exc:
            failure = str(exc)
            if hasattr(self, "p0_goal"):
                self.inspect_stage("STOP", start[0][2], failure)
            else:
                print(f"[STOP] phase={self.phase} reason={failure}", flush=True)
        return {"recovery_success": failure is None, "grasp_success": None if self.final_radius is not None else "LIFT_OK" in self.checkpoints,
                "checkpoints": self.checkpoints,
                "failure_reason": failure, "failure_phase": self.phase if failure else None,
                "planning_attempts": [], "selected_grasp": self.selected_grasp,
                "object_pose_end": self.scene.object_pose()}
