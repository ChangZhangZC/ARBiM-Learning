"""Interactive terminal entry point. No policy, checkpoint, or detector required."""
import argparse
import json
import shlex
from pathlib import Path
import numpy as np
import yaml
from .controller import Controller, SIDES, vector
from .recording import Recorder
from .scenes.hinge_chest import create_scene

HELP = """arm left|right
pose | joints | fk | ik
move x|y|z METERS
rotate roll|pitch|yaw DEGREES
goto X Y Z ROLL PITCH YAW   (world TCP, meters/degrees)
joint Q1 Q2 Q3 Q4 Q5 Q6 Q7 (radians)
gripper open|close
hold [STEPS]
save NAME | load NAME | list
record start|stop
reset [SEED] | status | help | quit
Commands execute immediately in simulation; no collision-aware planning."""


def load_waypoints(path):
    if path.exists():
        return json.loads(path.read_text())
    return {}


def run_shell(c, cfg):
    side = "left"
    path = Path(cfg["waypoint_file"])
    waypoints = load_waypoints(path)
    print(HELP)
    while True:
        try:
            args = shlex.split(input(f"[{side}]> "))
            if not args:
                continue
            cmd, a = args[0], args[1:]
            if cmd == "quit" and not a:
                return
            if cmd == "help" and not a:
                print(HELP)
            elif cmd == "arm" and len(a) == 1 and a[0] in SIDES:
                side = a[0]
            elif cmd == "pose" and not a:
                p = c.world_pose(side).xyzrpy()
                print("world TCP xyz [m], rpy [deg]:", np.r_[p[:3], np.rad2deg(p[3:])])
            elif cmd == "joints" and not a:
                sl, _ = c.arm_slice(side)
                print(c.actual_state()[sl])
            elif cmd == "fk" and not a:
                p = c.fk(side)
                print("world TCP xyzrpy [m, rad]:", p.xyzrpy())
                print("position/angle residual [m, rad]:", c.pose_error(p, c.world_pose(side)))
            elif cmd == "ik" and not a:
                print("IK of current TCP [rad]:", c.ik(side, c.world_pose(side)))
            elif cmd == "move" and len(a) == 2:
                c.translate(side, a[0], float(a[1]))
            elif cmd == "rotate" and len(a) == 2:
                c.rotate(side, a[0], float(a[1]))
            elif cmd == "goto" and len(a) == 6:
                from rcs._core.common import Pose
                v = vector([float(x) for x in a], 6)
                c.goto_pose(side, Pose(translation=v[:3], rpy_vector=np.deg2rad(v[3:])))
            elif cmd == "joint" and len(a) == 7:
                c.joints(side, [float(x) for x in a])
            elif cmd == "gripper" and a in (["open"], ["close"]):
                c.gripper(side, a[0] == "open")
            elif cmd == "hold" and len(a) <= 1:
                c.hold(int(a[0]) if a else 1)
            elif cmd == "save" and len(a) == 1:
                if a[0] in waypoints:
                    raise ValueError("Waypoint already exists; choose a new name")
                measured = c.actual_state()
                measured[[7, 15]] = c.target[[7, 15]]
                waypoints[a[0]] = {
                    "joint_action": measured.tolist(),
                    "world_tcp_xyzrpy": {s: c.world_pose(s).xyzrpy().tolist() for s in SIDES},
                }
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(waypoints, indent=2))
            elif cmd == "load" and len(a) == 1:
                c.goto_joints(waypoints[a[0]]["joint_action"])
            elif cmd == "list" and not a:
                print(list(waypoints))
            elif cmd == "record" and a == ["start"]:
                c._require_ready()
                print(c.recorder.start(scene=cfg["env"]["task"], frequency=cfg["env"]["frequency"],
                                       seed=c.seed, step=c.step_index))
            elif cmd == "record" and a == ["stop"]:
                print(c.recorder.stop())
            elif cmd == "reset" and len(a) <= 1:
                c.reset(int(a[0]) if a else cfg.get("seed"))
            elif cmd == "status" and not a:
                print(f"step={c.step_index}, done={c.done}, stage={c.info.get('stage')}, "
                      f"success={c.info.get('success')}, recording={c.recorder.active}")
            else:
                print("Invalid command. Type help.")
        except (ValueError, KeyError) as exc:
            print(f"[Command rejected] {exc}")
        except (EOFError, KeyboardInterrupt):
            return
        if c.done:
            print("[Scene ended] Stop recording if active, then reset to move again.")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=Path(__file__).with_name("config.yaml"))
    p.add_argument("--headless", action="store_true")
    p.add_argument("--smoke", action="store_true", help="Check both FK/IK and execute one hold step")
    args = p.parse_args(argv)
    cfg = yaml.safe_load(args.config.read_text())
    if args.headless:
        cfg["env"]["headless"] = True
    adapter, robots = create_scene(cfg["env"], cfg["recording"]["image_size"])
    recorder = Recorder(cfg["recording"]["root"])
    try:
        c = Controller(adapter, robots, recorder=recorder, **cfg["motion"])
        c.reset(cfg.get("seed"))
        print(f"[Scene ready] {cfg['env']['task']} seed={c.seed}")
        if args.smoke:
            for side in SIDES:
                pos, rot = c.pose_error(c.fk(side), c.world_pose(side))
                if pos > c.ik_position_tol or rot > c.ik_rotation_tol:
                    raise RuntimeError(f"{side}: FK/TCP contract mismatch")
                c.ik(side, c.world_pose(side))
                print(f"{side} FK/IK OK: {pos:.6f} m, {np.rad2deg(rot):.4f} deg")
            c.hold()
            print("[Smoke] one native environment step completed")
        else:
            run_shell(c, cfg)
    finally:
        try:
            recorder.stop()
        finally:
            adapter.close()


if __name__ == "__main__":
    main()
