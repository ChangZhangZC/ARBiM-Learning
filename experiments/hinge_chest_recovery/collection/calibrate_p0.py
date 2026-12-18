"""Choose a fixed world-frame left TCP pose in DuoBench, without a policy.

Use --staging RUN/staging --stats-only first. Only load trusted local NPY files.
Focus the RGB window. W/S X, A/D Y, Q/E Z, Z/C yaw, R candidate, Enter save,
Esc quit. Each key moves 1 cm or 5 degrees. No episode data is recorded.
"""
import argparse
from pathlib import Path

import numpy as np
import yaml

from .oracle import Oracle, RecoveryFailure, pose_error

STATE = "observation.state"
WINDOW = "P0 Head | Left wrist"


def samples(source):
    files = [source] if source.is_file() else sorted(source.glob("episode_*.npy"))
    if not files:
        files = [source / "stage.npy"]
    for path in files:
        stage = np.load(path, allow_pickle=True).item()
        if stage.get("format_version") != 1 or stage.get("task") != "hinge_chest":
            raise ValueError(f"Expected Hinge Chest V1 data in {path}")
        for ep in stage["episodes"]:
            meta = ep["metadata"]
            if not meta["recovery_success"]:
                continue
            xyz = np.asarray(meta["object_pose_start"][0], float)
            rot = np.asarray(meta["selected_grasp"]["rotation"], float)
            if (xyz.shape != (3,) or rot.shape != (3, 3)
                    or not np.isfinite(xyz).all() or not np.isfinite(rot).all()
                    or not np.allclose(rot[:, 2], [0, 0, -1], atol=1e-4)
                    or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4)
                    or np.linalg.det(rot) < 0):
                raise ValueError(f"Invalid object position or grasp orientation in {path}")
            yield xyz.copy(), np.arctan2(rot[1, 0], rot[0, 0])


def candidate(rows, height, yaw_deg=None):
    if not rows:
        raise ValueError("No successful recoveries in staging")
    points, angles = map(np.asarray, zip(*rows))
    center = np.median(points, axis=0)
    # Use an actual heading from the closest sample, never average flipped jaws.
    nearest = np.argmin(np.linalg.norm(points[:, :2] - center[:2], axis=1))
    yaw = angles[nearest] if yaw_deg is None else np.deg2rad(yaw_deg)
    return points, center + [0, 0, height], yaw


def plot(points, xyz, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(7, 6))
    ax = fig.subplots()
    ax.scatter(*points[:, :2].T, alpha=.55, label="Object at OOD (successful subset)")
    ax.scatter(*xyz[:2], marker="x", s=100, color="red", label="P0 candidate")
    ax.set(xlabel="World X (m)", ylabel="World Y (m)", aspect="equal")
    ax.legend()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def downward(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, s, 0.], [s, -c, 0.], [0., 0., -1.]])


def verified_pose(arm, goal):
    tcp = arm.scene.tcp()
    distance, angle = pose_error(tcp, goal)
    q = arm.check_q(arm.q())
    error = np.max(np.abs(q - arm.target[:7]))
    if (not np.isfinite([distance, angle, error]).all()
            or distance > arm.motion["ik_position_tol"]
            or angle > np.deg2rad(arm.motion["ik_rotation_tol_deg"])
            or error > arm.val["return_joint_tol"] or arm.obs[STATE][7] != 1):
        raise ValueError(f"Not settled/open: xyz={distance:.5f}m "
                         f"rotation={np.rad2deg(angle):.2f}deg joint={error:.4f}rad")
    return {"p0": {"task": "hinge_chest", "arm": "left", "frame": "world",
                   "joints_rad": q.tolist(), "gripper": 1.0,
                   "tcp_xyz_m": tcp.translation().tolist(),
                   "tcp_rotation": tcp.rotation_m().tolist()}}


class NoRecording:
    def append(self, *args):
        pass


def interact(arm, xyz, yaw, output):
    import cv2
    from rcs._core.common import Pose

    initial = xyz.copy(), yaw
    keys = "wsadqezc"
    goal = None
    key = "r"
    while True:
        if key in keys or key == "r":
            if key == "r":
                target, heading = initial
            else:
                delta = np.zeros(4)
                i = keys.index(key)
                delta[i // 2] = 1 if i % 2 == 0 else -1
                target = xyz + .01 * delta[:3]
                heading = yaw + np.deg2rad(5) * delta[3]
            proposed = Pose(translation=target, rotation=downward(heading))
            arm.steps = 0  # Per-key motion budget, including settling.
            try:
                arm.move(proposed, 1.)
            except RecoveryFailure as exc:
                if arm.steps:
                    raise  # Runtime failure after motion started. Do not continue.
                print("Rejected path:", exc, flush=True)
            else:
                arm.hold(1., arm.grasp["settle_steps"])
                xyz, yaw, goal = target, heading, proposed
        elif key in ("\r", "\n") and goal is not None:
            arm.steps = 0
            try:
                for _ in range(3):
                    arm.hold(1., 1)
                    data = verified_pose(arm, goal)
            except ValueError as exc:
                print(exc, flush=True)
            else:
                output.parent.mkdir(parents=True, exist_ok=True)
                with output.open("x") as f:
                    yaml.safe_dump(data, f, sort_keys=False)
                print("Saved", output, data)
                return
        tcp = arm.scene.tcp()
        print("TCP world", np.round(tcp.translation(), 4), "target", np.round(xyz, 4),
              "yaw deg", round(np.rad2deg(yaw), 2), "q", np.round(arm.q(), 4), flush=True)
        frames = [arm.obs["observation.images." + name] for name in ("head", "left_wrist")]
        image = cv2.cvtColor(np.hstack(frames), cv2.COLOR_RGB2BGR)
        cv2.putText(image, "W/S X  A/D Y  Q/E Z  Z/C yaw  R reset  Enter save  Esc exit",
                    (10, 28), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 255, 255), 2)
        cv2.imshow(WINDOW, image)
        while True:
            code = cv2.waitKey(50)
            if code == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                return
            if code >= 0:
                key = chr(code & 255).lower()
                break


def simulate(cfg, args, xyz, yaw):
    import cv2
    from arbim.envs.duobench import DuoBenchAdapter, RCS_NAMES, create_duobench_env
    from .privileged import Scene

    ec, recovery = cfg["env"], cfg["recovery"]
    recovery["validation"]["collision_check"] = True
    cameras = ec["camera_map"]
    spec = dict(state_key=STATE, state_dim=16, action_dim=16, state_shape=(16,),
                action_shape=(16,), state_names=RCS_NAMES, action_names=RCS_NAMES,
                camera_keys=list(cameras), camera_shapes={k: (3, 360, 640) for k in cameras})
    env = create_duobench_env(ec)
    try:
        adapter = DuoBenchAdapter(env, spec, cameras, binarize_state_gripper=True,
                                  gripper_threshold=ec.get("gripper_threshold", .9))
        obs, _ = adapter.reset(seed=args.seed)
        scene = Scene(adapter, recovery)
        arm = Oracle(adapter, scene, recovery, obs, obs[STATE], NoRecording())
        arm.hold(1., recovery["grasp"]["open_hold_steps"])
        if xyz is None:
            xyz = scene.object_pose()[0] + [0, 0, args.height]
        interact(arm, xyz, yaw, args.output)
    finally:
        env.close()
        cv2.destroyAllWindows()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    p.add_argument("--staging", type=Path, help="Trusted staging directory or V1 NPY")
    p.add_argument("--height", type=float, default=.15, help="Metres above object body origin")
    p.add_argument("--yaw-deg", type=float, help="TCP X heading from world +X about world +Z")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stats-only", action="store_true")
    p.add_argument("--plot", type=Path, help="Optional XY scatter PNG")
    p.add_argument("--output", type=Path, default=Path("outputs/recovery/hinge_chest/p0.yaml"))
    args = p.parse_args()
    if not np.isfinite(args.height) or args.height <= 0 or not np.isfinite(args.yaw_deg or 0):
        p.error("Expected positive height and finite heading")
    if (args.stats_only or args.plot) and not args.staging:
        p.error("--stats-only and --plot need --staging")
    xyz, yaw = None, np.deg2rad(args.yaw_deg or 0.)
    if args.staging:
        points, xyz, yaw = candidate(list(samples(args.staging)), args.height, args.yaw_deg)
        print("Successful samples:", len(points), "world XYZ min/median/max (m):",
              np.percentile(points, [0, 50, 100], axis=0), "candidate:", xyz,
              "world yaw (deg):", np.rad2deg(yaw), flush=True)
        if args.plot:
            plot(points, xyz, args.plot)
        if args.stats_only:
            return
    if args.output.exists():
        p.error(f"{args.output} exists, choose another --output")
    simulate(yaml.safe_load(args.config.read_text()), args, xyz, yaw)


if __name__ == "__main__":
    main()
