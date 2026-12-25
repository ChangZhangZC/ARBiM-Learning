"""Inspect a frozen DuoBench scene with a single lighting preset."""
import time
from pathlib import Path

from .lighting import DEFAULT_CONFIG, load_config
from .scene import build_scene, options, output_dir, render, setup_gl, snapshot


def main():
    parser = options(__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Lighting preset (default: front.yaml)")
    parser.add_argument("--headless", action="store_true", help="Only save the three RGB frames")
    args = parser.parse_args()
    headless = setup_gl(args.headless)
    preset = load_config(args.config)
    composer, qpos = snapshot(args.seed, args.pose)
    model, data = build_scene(composer, qpos, preset)
    frames = render(model, data)
    folder = output_dir(args, qpos, {args.config.stem: preset})
    for camera, frame in frames.items():
        frame.save(folder / f"{camera}.png")
    print(f"Saved {args.config.stem} ({args.pose}) to {folder}", flush=True)
    if headless:
        return

    import mujoco.viewer
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            viewer.sync()
            time.sleep(1 / 30)


if __name__ == "__main__":
    main()
