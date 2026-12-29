"""Sequential motion execution for simulation. Only tick() advances the environment."""
import numpy as np

from arbim.envs.duobench import to_env_action
from .left_planner import MotionError, Planner


class Preview:
    def __init__(self, env, obs, config):
        import mujoco as mj
        self.env = env
        self.obs = obs
        self.on_frame = None
        sim = env.get_wrapper_attr("sim")
        self.model, self.data = sim.model, sim.data
        self.scratch = mj.MjData(self.model)
        self.cfg = config["left"]
        self.right = config["right"]
        self.seed = config["seed"]
        self.planner = Planner(env, self.cfg, config["frequency"])
        self.joints = [self.model.joint(name).qposadr[0]
                       for name in self.planner.robot.get_config().joints]
        self.cube = self.data.body("HingeChest_black_box_body")
        self.site = self.data.site("HingeChest_placement_site")
        self.hinge = self.data.joint("HingeChest_chest_hinge")
        self.pads = {self.model.body(f"gripperleft_{side}_pad").id for side in ("left", "right")}
        self.table_id = self.model.body("vention_table").id
        self.left_ids = {i for i in range(self.model.nbody)
                         if self.model.body(i).name.startswith(("robotleft_", "gripperleft_", "left_"))}
        self.action = np.r_[obs["left"]["joints"], 1., obs["right"]["joints"], 1.].astype(np.float32)
        self.require_open = False
        self.post_success_steps = config.get("collection", {}).get("post_success_steps", 10)
        if type(self.post_success_steps) is not int or self.post_success_steps < 0:
            raise ValueError("collection.post_success_steps must be a nonnegative integer")
        self.first_success_step = None
        self.done = False
        self.steps = 0
        self.phase = "reset"

    def begin(self, name):
        self.phase = name
        print(f"[{self.steps:04d}] {name} hinge={self.angle:.3f} cube={self.cube.xpos.round(4)}", flush=True)

    @property
    def angle(self):
        return float(self.hinge.qpos[0])

    def contacts(self, data):
        touched = set()
        for c in data.contact[:data.ncon]:
            a, b = (int(self.model.geom_bodyid[g]) for g in (c.geom1, c.geom2))
            if b in self.left_ids:
                a, b = b, a
            if a not in self.left_ids:
                if self.cube.id in (a, b) and self.table_id not in (a, b) and (
                        self.phase != "release" and c.dist < -0.0005):
                    raise MotionError(f"Cube collision: {self.model.body(a).name}/{self.model.body(b).name}")
                continue
            if b == self.cube.id and a in self.pads:
                if c.dist <= 0.0005:
                    touched.add(a)
            elif c.dist < -0.0005:
                raise MotionError(f"Left collision: {self.model.body(a).name}/{self.model.body(b).name}")
        return touched

    def screen(self, path, carrying=False):
        """Discrete waypoint check in scratch MjData, never edit live joint positions."""
        import mujoco as mj
        d = self.scratch
        d.qpos[:] = self.data.qpos
        if carrying:
            tcp = self.planner.tcp()
            offset = tcp.rotation_m().T @ (self.cube.xpos - tcp.translation())
            rel_rot = tcp.rotation_m().T @ self.cube.xmat.reshape(3, 3)
            adr = self.model.jnt_qposadr[self.model.body_jntadr[self.cube.id]]
        for q in path:
            d.qpos[self.joints] = q
            if carrying:
                pose = self.planner.fk(q)
                d.qpos[adr:adr+3] = pose.translation() + pose.rotation_m() @ offset
                mj.mju_mat2Quat(d.qpos[adr+3:adr+7], (pose.rotation_m() @ rel_rot).ravel())
            mj.mj_forward(self.model, d)
            self.contacts(d)

    def tick(self):
        if self.done:
            raise MotionError("Attempt to step after termination")
        command = to_env_action(self.action)
        if self.on_frame is not None:
            self.on_frame(self.obs, command)
        self.obs, _, term, trunc, info = self.env.step(command)
        self.steps += 1
        touched = self.contacts(self.data)
        if self.require_open and not self.angle < self.right["open_angle"]:
            raise MotionError(f"Lid lost at {self.angle:.3f} rad")
        # Hinge Chest latches success and returns terminated=True on every
        # subsequent step. Count from the first event, never restart the hold.
        success = info.get("success", False)
        if trunc or (term and not success) or (self.first_success_step is not None and not success):
            raise MotionError(f"Unexpected terminal: {term=} {trunc=} {success=}")
        if success:
            if self.phase != "release" or touched:
                raise MotionError("Success before release or cube still touching pads")
            if self.first_success_step is None:
                self.first_success_step = self.steps
            self.done = self.steps - self.first_success_step >= self.post_success_steps
        return touched

    def right_contact_path(self, actions, radius_mm):
        """Translate expert TCP targets before contact, then keep the same offset."""
        rng = np.random.default_rng([self.seed, 1])
        mm = rng.uniform(-radius_mm, radius_mm)
        joint_id = self.model.joint("HingeChest_chest_hinge").id
        axis = self.data.xaxis[joint_id].copy()
        axis[2] = 0.
        norm = np.linalg.norm(axis)
        if norm < 1e-6:
            raise MotionError("No horizontal hinge direction")
        axis /= norm
        delta = axis * (mm / 1000.)
        print(f"[right] contact_target_mm={mm:+.3f} delta_world_mm={(1000*delta).round(3)}", flush=True)

        # Include any handle or other child bodies attached to the moving lid.
        lid = {int(self.model.jnt_bodyid[joint_id])}
        gripper = set()
        for body in range(1, self.model.nbody):
            if int(self.model.body_parentid[body]) in lid:
                lid.add(body)
            if (int(self.model.body_parentid[body]) in gripper or
                    (self.model.body(body).name or "").startswith("gripperright_")):
                gripper.add(body)
        if not gripper:
            raise MotionError("Right gripper bodies not found")

        planner = Planner(self.env, self.cfg, self.planner.hz, arm="right")
        correction = np.zeros(7)
        previous = None
        ramp_steps = 10
        for i, command in enumerate(actions):
            q = command[:7].astype(float)
            t = min(1., (i + 1) / ramp_steps)
            alpha = t**3 * (10 - 15*t + 6*t*t)
            original = planner.fk(q)
            target = planner.pose(translation=original.translation() + alpha * delta,
                                  rotation=original.rotation_m())
            # Follow the expert's redundancy branch without modifying cached commands.
            shifted = planner.solve(target, np.clip(q + correction, planner.lo, planner.hi))
            if previous is not None and np.max(np.abs(shifted - previous)) > self.cfg["max_joint_step"]:
                raise MotionError("Discontinuous right contact IK")
            previous = shifted
            correction = shifted - q
            yield np.r_[shifted, command[7]], lid, gripper, i + 1 >= ramp_steps

    def check_lid_contact(self, i, lid, gripper, ready):
        for contact in self.data.contact[:self.data.ncon]:
            a, b = (int(self.model.geom_bodyid[g]) for g in (contact.geom1, contact.geom2))
            if contact.dist > 0 or not ((a in lid and b in gripper) or (b in lid and a in gripper)):
                continue
            if not ready:
                raise MotionError("Lid touched before offset ramp completed")
            self.right_contact_frame = i
            print(f"[right] first_contact={i} world_xyz={contact.pos.round(5)}", flush=True)
            break

    def open_lid(self, actions, *, verify_steps=0):
        if not len(actions):
            raise MotionError("Empty right replay")
        self.begin("right_replay")
        n = self.right["stable_steps"]
        tol = self.right["angle_tolerance"]
        angles = []
        self.open_frame = None
        self.right_contact_frame = None
        radius = self.right.get("offset_mm", 0.)
        replay = (self.right_contact_path(actions, radius) if radius else
                  ((command, None, None, False) for command in actions))
        recent = []
        for i, (right, lid, gripper, ready) in enumerate(replay):
            recent.append(right)
            if len(recent) > n:
                recent.pop(0)
            self.action[8:] = right
            self.tick()
            if radius and self.right_contact_frame is None:
                self.check_lid_contact(i, lid, gripper, ready)
            angles.append(self.angle)
            if self.open_frame is None and self.angle < -0.8:
                self.open_frame = i
            if (self.right["stop_frame"] is None and i + 1 >= n and
                    max(angles[-n:]) < self.right["open_angle"] and np.ptp(angles[-n:]) <= tol and
                    np.max(np.ptp(recent, axis=0)) < 0.02):
                break
        if radius and self.right_contact_frame is None:
            raise MotionError("No right gripper contact with the moving lid")
        self.begin("right_hold")
        hold = []
        for _ in range(n):
            self.tick()
            hold.append(self.angle)
        if max(hold) >= self.right["open_angle"] or np.ptp(hold) > tol:
            raise MotionError(f"Unstable opening: min={min(angles):.3f}, hold={min(hold):.3f}..{max(hold):.3f}")
        self.require_open = True
        for _ in range(verify_steps):
            self.tick()
        print(f"[right] stable hold_frame={i} angle={self.angle:.3f}", flush=True)
        return i

    def move(self, name, path, grip, *, carrying=False):
        self.begin(name)
        for q in path:
            self.action[:7], self.action[7] = q, grip
            touched = self.tick()
            if carrying and touched != self.pads:
                raise MotionError("Lost two-pad grasp")
        return touched

    def pause(self, name, steps, grip, **kwargs):
        return self.move(name, [self.action[:7].copy()] * steps, grip, **kwargs)

    def run_left(self, *, lift_only=False, reference=None):
        if not lift_only and not self.require_open:
            raise MotionError("Right arm must finish opening the lid before the left starts")
        cfg = self.cfg
        start = self.cube.xpos.copy()
        approach, rot = self.planner.pick(
            self.action[:7].astype(float), start, self.cube.xmat.reshape(3, 3), self.screen)
        self.move("approach", approach, 1.)
        self.pause("settle", cfg["settle_steps"], 1.)
        touched = self.pause("grasp", cfg["close_hold_steps"], 0.)
        if touched != self.pads:
            raise MotionError(f"Missing grasp contacts: {touched}")
        path = self.plan_carry(approach[-1], rot, reference, lift_only)
        # Verify lift in flight, without inserting a stop at the peak.
        split = len(path) if lift_only else round(.48 * len(path))
        self.move("lift", path[:split], 0., carrying=True)
        if self.cube.xpos[2] - start[2] < cfg["min_lift_height"]:
            raise MotionError("Insufficient lift")
        if lift_only:
            return
        self.move("transfer_and_lower", path[split:], 0., carrying=True)
        self.pause("settle_place", cfg["settle_steps"], 0., carrying=True)
        self.begin("release")
        self.action[7] = 1.
        for _ in range(30):
            self.tick()
            if self.first_success_step is not None:
                # Same right hold, left joints and open gripper. Use the normal
                # observation/action recorder for each new physics step.
                for _ in range(self.post_success_steps):
                    self.tick()
                return
        raise MotionError("Released without native placement success")

    def plan_carry(self, seed, grasp_rot, reference, lift_only):
        candidates = []
        if reference is not None and not lift_only:
            candidates.append(("expert", self.planner.fk(reference).rotation_m()))
        if not candidates or self.cfg["allow_rotation_fallback"]:
            candidates.append(("grasp", grasp_rot))
            if not lift_only:
                options = []
                for yaw in np.deg2rad(self.cfg["place_yaw_fallback_deg"]):
                    c, s = np.cos(yaw), np.sin(yaw)
                    options.append(np.array([[c, s, 0.], [s, -c, 0.], [0., 0., -1.]]))
                options.sort(key=lambda r: -np.trace(grasp_rot.T @ r))
                candidates.extend(("yaw", r) for r in options)
        errors = []
        for source, rot in candidates:
            try:
                path = self.planner.carry(seed, self.cube.xpos.copy(), self.site.xpos.copy(),
                                          rot, lift_only=lift_only)
                self.screen(path, carrying=True)
                tilt = np.degrees(np.arccos(np.clip(-rot[2, 2], -1., 1.)))
                print(f"[carry] rotation={source} tilt={tilt:.1f} deg")
                return path
            except MotionError as exc:
                print(f"[carry] rejected {source}: {exc}")
                errors.append(str(exc))
        raise MotionError(f"No clear placement path: {errors}")
