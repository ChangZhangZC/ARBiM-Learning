"""Collect successful V2 Hinge Chest demonstrations into a fresh directory."""
import argparse
from contextlib import nullcontext, redirect_stdout
import os
from pathlib import Path
import random
import sys
from time import monotonic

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
    print(f"[saved] {path} seed={cfg['seed']} expert={cfg['right']['episode_index']} frames={run.steps}", flush=True)
    return True


def duration(seconds):
    hours, rest = divmod(int(seconds), 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def progress(saved, goal, attempts, started, single_line):
    elapsed = monotonic() - started
    eta = duration(elapsed * (goal - saved) / saved) if saved else "--:--:--"
    line = (f"Episode {saved}/{goal} | elapsed {duration(elapsed)} | ETA {eta}"
            f" | attempts {attempts}")
    print(line, file=sys.stderr, end="\r" if single_line else "\n", flush=True)


def expert_ids(tokens, available):
    """Expand half-open ranges and individual IDs in the supplied order."""
    ids = []
    for token in tokens:
        if ":" in token:
            start, stop = map(int, token.split(":"))
            if not 0 <= start < stop or stop - start > len(available):
                raise ValueError(f"Invalid expert range: {token}")
            ids.extend(range(start, stop))
        else:
            ids.append(int(token))
    missing = set(ids).difference(available)
    if missing:
        raise ValueError(f"Unknown expert IDs: {sorted(missing)}")
    return ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT)
    parser.add_argument("--dataset-root", type=Path, help="Source expert LeRobot dataset")
    parser.add_argument("--output", type=Path, required=True, help="New directory, never appended to")
    parser.add_argument("--episodes", type=int, default=50, help="Target successful episodes")
    parser.add_argument("--max-attempts", type=int, help="Default: five attempts per requested success")
    parser.add_argument("--seed", type=int, help="First scene seed, incremented on every attempt")
    parser.add_argument("--expert-episodes", nargs="+", help="IDs or half-open ranges, e.g. 0:50")
    parser.add_argument("--expert-order", choices=("cycle", "random"), default="cycle",
                        help="Advance on every attempt, including discarded attempts")
    parser.add_argument("--right-offset-mm", type=float, help="Uniform +/- lateral TCP offset before lid contact (mm)")
    parser.add_argument("--verbose", action="store_true", help="Keep per-phase motion logs")
    args = parser.parse_args()
    limit = args.max_attempts if args.max_attempts is not None else 5 * args.episodes
    if args.episodes < 1 or limit < args.episodes:
        parser.error("Require max-attempts >= episodes >= 1")
    cfg = read_config(args)
    seed = cfg["seed"]
    if seed < 0 or type(cfg["frequency"]) is not int or cfg["frequency"] != 30:
        parser.error("Use a nonnegative seed and 30 Hz")
    experts = Experts(cfg)
    try:
        ids = expert_ids(args.expert_episodes or [str(cfg["right"]["episode_index"])], experts.episodes())
    except ValueError as exc:
        parser.error(str(exc))
    print(f"[collection] experts={ids} order={args.expert_order} right_offset_mm={cfg['right']['offset_mm']}")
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
        started = monotonic()
        single_line = sys.stderr.isatty() and not args.verbose
        progress(0, args.episodes, 0, started, single_line)
        try:
            with nullcontext() if args.verbose else open(os.devnull, "w") as sink:
                for i in range(limit):
                    cfg["seed"] = seed + i
                    ep = ids[i % len(ids)] if args.expert_order == "cycle" else rng.choice(ids)
                    cfg["right"]["episode_index"] = ep
                    # Keep warnings, exceptions and progress visible on stderr.
                    with nullcontext() if args.verbose else redirect_stdout(sink):
                        if ep not in cache:
                            cache[ep] = expert_inputs(experts, cfg, True)
                        success = attempt(env, cfg, *cache[ep], root, saved)
                    if success:
                        saved += 1
                    progress(saved, args.episodes, i + 1, started, single_line)
                    if saved == args.episodes:
                        break
        finally:
            if single_line:
                print(file=sys.stderr, flush=True)
    finally:
        env.close()
    if saved != args.episodes:
        raise SystemExit(f"Attempt limit reached. Saved {saved}/{args.episodes} to {root}")
    print(f"[complete] {saved} episodes in {root}")


if __name__ == "__main__":
    main()
