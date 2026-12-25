"""Render lighting presets from exactly the same Hinge Chest configuration."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .lighting import CONFIG, load_config
from .scene import CAMERAS, build_scene, options, output_dir, render, setup_gl, snapshot

DEFAULTS = ("original", "no_shadow", "angled", "studio", "custom", "front")


def grid(rows, cameras, width):
    height = width * 9 // 16
    gap, header = 6, 34
    canvas = Image.new("RGB", ((width + gap) * len(cameras) - gap,
                              (height + header) * len(rows)), "#101820")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    for i, (name, frames) in enumerate(rows.items()):
        for j, camera in enumerate(cameras):
            x, y = j * (width + gap), i * (height + header)
            draw.text((x + 10, y + 6), f"{name}  /  {camera}", font=font, fill="white")
            frame = frames[camera].resize((width, height), Image.Resampling.LANCZOS)
            canvas.paste(frame, (x, y + header))
    return canvas


def main():
    parser = options(__doc__)
    parser.add_argument("--configs", type=Path, nargs="+",
                        default=[CONFIG / f"{name}.yaml" for name in DEFAULTS])
    args = parser.parse_args()
    if len(set(p.stem for p in args.configs)) != len(args.configs):
        parser.error("Config filenames must have unique stems")
    presets = {p.stem: load_config(p) for p in args.configs}
    setup_gl(True)
    composer, qpos = snapshot(args.seed, args.pose)
    rows = {}
    for name, cfg in presets.items():
        print(f"Rendering {name} ...", flush=True)
        rows[name] = render(*build_scene(composer, qpos, cfg))
    folder = output_dir(args, qpos, presets)
    for camera in CAMERAS:
        grid(rows, [camera], 1280).save(folder / f"{camera}_comparison.png")
    grid(rows, CAMERAS, 512).save(folder / "all_cameras.png")
    print(f"Saved comparison to {folder}")


if __name__ == "__main__":
    main()
