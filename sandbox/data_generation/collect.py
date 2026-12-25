"""Collect successful V2 Hinge Chest demonstrations into a fresh directory."""
import argparse
from pathlib import Path
import random

from .motion import MotionError
from .preview import DEFAULT, expert_inputs, make_env, read_config, reset
from .right_replay import Experts
from .stage import Episode, IMAGE_SHAPE


def attempt(env, cfg, actions, reference, root, index):
    run = reset(env, cfg)
    episode = Episode(cfg)
    run.on_frame = episode.append
    try:
        run.open_lid(actions)
        run.run_left(reference=reference)
    except MotionError:
        return False
    if not (run.done and run.phase == "release" and run.steps == len(episode.frames)):
        raise RuntimeError("Incomplete trajectory returned without a motion error")
    path = episode.save(root, index)
    print(f"[saved] {path} seed={cfg['seed']} frames={run.steps}", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--dataset-root", type=Path, help="Source expert LeRobot dataset")
    parser.add_argument("--output", type=Path, required=True, help="New directory, never appended to")
    parser.add_argument("--episodes", type=int, default=50, help="Target successful episodes")
    parser.add_argument("--max-attempts", type=int, help="Default: five attempts per requested success")
    parser.add_argument("--seed", type=int, help="First scene seed, incremented on every attempt")
    parser.add_argument("--expert-episodes", type=int, nargs="+", help="Sample from these expert IDs")
    args = parser.parse_args()
    limit = args.max_attempts if args.max_attempts is not None else 5 * args.episodes
    if args.episodes < 1 or limit < args.episodes:
        parser.error("Require max-attempts >= episodes >= 1")
    cfg = read_config(args)
    seed = cfg["seed"]
    if seed < 0 or type(cfg["frequency"]) is not int or cfg["frequency"] != 30:
        parser.error("Use a nonnegative seed and 30 Hz")
    ids = args.expert_episodes or [cfg["right"]["episode_index"]]
    experts = Experts(cfg)
    rng = random.Random(seed)
    root = args.output.expanduser()
    if root.exists():
        parser.error(f"Choose a new output directory: {root}")
    collection = cfg.get("collection", {})
    resolution = collection.get("camera_resolution", [1280, 720])
    if collection.get("storage_resolution", [224, 224]) != list(IMAGE_SHAPE[:2]):
        parser.error("The expert format requires 224x224 RGB storage")
    print(f"[collection] render={resolution} resize=224x224 fps=30")
    env = make_env(cfg, True, camera_resolution=resolution)
    saved = 0
    try:
        root.mkdir(parents=True, exist_ok=False)
        cache = {}
        for i in range(limit):
            cfg["seed"] = seed + i
            ep = cfg["right"]["episode_index"] = rng.choice(ids)
            if ep not in cache:
                cache[ep] = expert_inputs(experts, cfg, True)
            if attempt(env, cfg, *cache[ep], root, saved):
                saved += 1
                if saved == args.episodes:
                    break
    finally:
        env.close()
    if saved != args.episodes:
        raise SystemExit(f"Attempt limit reached. Saved {saved}/{args.episodes} to {root}")
    print(f"[complete] {saved} episodes in {root}")


if __name__ == "__main__":
    main()
