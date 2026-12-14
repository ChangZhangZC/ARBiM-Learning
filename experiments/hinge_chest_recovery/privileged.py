"""Read-only MuJoCo scene access; collision screening uses separate MjData."""
import numpy as np


class Scene:
    def __init__(self, adapter, cfg):
        import mujoco as mj
        self.mj = mj
        env = adapter.env
        self.sim = env.get_wrapper_attr("sim")
        self.model, self.data = self.sim.model, self.sim.data
        envs = env.get_wrapper_attr("envs")
        self.robots = {s: envs[s].get_wrapper_attr("robot") for s in ("left", "right")}
        self.obj = self.id(mj.mjtObj.mjOBJ_BODY, cfg["target"]["object_body"])
        self.door = self.id(mj.mjtObj.mjOBJ_JOINT, cfg["target"]["door_joint"])
        self.pads = {self.id(mj.mjtObj.mjOBJ_BODY, f"gripperleft_{s}_pad")
                     for s in ("left", "right")}
        self.left_qadr = []
        for j in self.robots["left"].get_config().joints:
            # RCS may expose already-prefixed names; resolve strictly.
            candidates = [j, f"left_{j}", f"left{j}", f"robotleft_{j}", f"robotleft{j}"]
            matches = {mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_JOINT, name)
                       for name in candidates}
            matches.discard(-1)
            if len(matches) != 1:
                raise RuntimeError(f"Cannot uniquely resolve left joint {j}: {matches}")
            self.left_qadr.append(int(self.model.jnt_qposadr[matches.pop()]))
        if len(self.left_qadr) != 7:
            raise RuntimeError("Expected seven left joint addresses")
        self.scratch = mj.MjData(self.model)
        self.tol = float(cfg["validation"]["penetration_tol"])
        self.baseline = self.contacts(self.data)

    def id(self, kind, name):
        result = self.mj.mj_name2id(self.model, kind, name)
        if result < 0:
            raise RuntimeError(f"Missing MuJoCo object: {name}")
        return result

    def object_pose(self):
        return (np.array(self.data.xpos[self.obj], copy=True),
                np.array(self.data.xmat[self.obj], copy=True).reshape(3, 3))

    def door_angle(self):
        return float(self.data.qpos[self.model.jnt_qposadr[self.door]])

    def tcp(self):
        robot = self.robots["left"]
        return robot.to_pose_in_world_coordinates(robot.get_cartesian_position())

    def grasped(self):
        from duobench.utils.helper_wrappers import get_bodies_in_contact_with_gripper_pad
        return self.obj in get_bodies_in_contact_with_gripper_pad(self.sim, "left")

    def contacts(self, data):
        result = {}
        for c in data.contact[:data.ncon]:
            pair = tuple(sorted((int(c.geom1), int(c.geom2))))
            result[pair] = min(result.get(pair, 0.), float(c.dist))
        return result

    def unexpected(self, data, allow_object, baseline=None):
        baseline = self.baseline if baseline is None else baseline
        for pair, distance in self.contacts(data).items():
            bodies = {int(self.model.geom_bodyid[i]) for i in pair}
            if allow_object and self.obj in bodies and bodies & self.pads:
                continue
            if distance < min(0., baseline.get(pair, 0.)) - self.tol:
                return pair
        return None

    def check_waypoints(self, path, allow_object=False, carrying=False):
        """Discrete screening only, not a swept-volume collision guarantee."""
        mj, d = self.mj, self.scratch
        d.qpos[:] = self.data.qpos
        d.qvel[:] = 0
        d.ctrl[:] = self.data.ctrl
        if self.model.nmocap:
            d.mocap_pos[:] = self.data.mocap_pos
            d.mocap_quat[:] = self.data.mocap_quat
        # Carrying object moves with the TCP in scratch space.
        if carrying:
            obj_joint = int(self.model.body_jntadr[self.obj])
            if obj_joint < 0 or self.model.jnt_type[obj_joint] != mj.mjtJoint.mjJNT_FREE:
                raise RuntimeError("Target body has no free joint")
            adr = int(self.model.jnt_qposadr[obj_joint])
            p, r = self.object_pose()
            tcp = self.tcp()
            tr = tcp.rotation_m()
            relp = tr.T @ (p - tcp.translation())
            relr = tr.T @ r
        baseline = self.contacts(self.data)
        for action in path:
            d.qpos[self.left_qadr] = action[:7]
            if carrying:
                robot = self.robots["left"]
                local = robot.get_ik().forward(action[:7], robot.get_config().tcp_offset)
                pose = robot.to_pose_in_world_coordinates(local)
                rotation = pose.rotation_m()
                d.qpos[adr:adr+3] = pose.translation() + rotation @ relp
                quat = np.empty(4)
                mj.mju_mat2Quat(quat, np.ascontiguousarray(rotation @ relr).reshape(-1))
                d.qpos[adr+3:adr+7] = quat
            mj.mj_forward(self.model, d)
            pair = self.unexpected(d, allow_object, baseline)
            if pair is not None:
                raise ValueError(f"planned_collision:{pair}")
