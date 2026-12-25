"""Inspect expert kinematics and optionally test right-only replay in the sandbox."""
import argparse
from pathlib import Path

import numpy as np

from .motion import MotionError
from .preview import DEFAULT, make_env, read_config, reset
from .right_replay import Experts


def summarize(actions, state, planner, hz):
    def first(mask, start=0):
        indices = np.flatnonzero(mask[start:])
        return int(indices[0] + start) if len(indices) else None

    xyz = np.array([planner.fk(q.astype(float)).translation() for q in state[:, :7]])
    speed = np.linalg.norm(np.diff(xyz, axis=0), axis=1) * hz
    close = first(actions[:, 7] < .5)
    release = None if close is None else first(actions[:, 7] >= .5, close + 1)
    out = {"duration_s": len(actions) / hz,
           "left_tcp_p95_m_s": np.percentile(speed, 95),
           "left_joint_peak_rad_s": np.abs(np.diff(state[:, :7], axis=0)).max() * hz}
    for side, start in (("left", 0), ("right", 8)):
        q = state[:, start:start+7]
        out[f"{side}_start"] = first(np.abs(q - q[0]).max(axis=1) > .01)
    out.update(left_close=close, left_release=release)
    if close is not None:
        out["left_close_z_m"] = xyz[close, 2]
        out["left_lift_m"] = xyz[close:release, 2].max() - xyz[close, 2]
    if release is not None:
        out["left_release_z_m"] = xyz[release, 2]
        out["left_closed_s"] = (release - close) / hz
    return {k: round(float(v), 4) if v is not None else None for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--episodes", nargs="+", type=int, help="Default: all episodes")
    parser.add_argument("--verify-right", action="store_true", help="Also test opening plus 3 s hold")
    args = parser.parse_args()
    cfg = read_config(args)
    experts = Experts(cfg)
    env = make_env(cfg, True)
    passed, rows = {}, []
    try:
        probe = reset(env, cfg)
        for ep in args.episodes or experts.episodes():
            try:
                actions, state = experts.read(ep, state=True)
                row = summarize(actions, state, probe.planner, cfg["frequency"])
                print(f"[episode {ep}] {row}", flush=True)
                rows.append(row)
                if args.verify_right:
                    stop = cfg["right"]["stop_frame"]
                    right = actions[:, 8:] if stop is None else experts.read(ep, stop)
                    run = reset(env, cfg)
                    passed[ep] = run.open_lid(right, verify_steps=3 * cfg["frequency"])
                    print(f"[hold {ep}] open_frame={run.open_frame} hold_frame={passed[ep]}")
            except (MotionError, ValueError) as exc:
                print(f"[rejected {ep}] {exc}", flush=True)
        if not rows:
            raise SystemExit("No readable episodes")
        for key in sorted(set().union(*rows)):
            values = [row[key] for row in rows if row.get(key) is not None]
            if values:
                print(f"{key} n={len(values)} p10/50/90={np.percentile(values, [10,50,90]).round(4)}")
        if args.verify_right:
            print(f"[stable right] episode -> inclusive hold frame: {passed}")
            if not passed:
                raise SystemExit("No stable right replay")
    finally:
        env.close()


if __name__ == "__main__":
    main()
