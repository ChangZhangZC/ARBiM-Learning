"""Per-episode atomic checkpoints; final stage.npy retains the V1 schema."""
import argparse
import json
from pathlib import Path

import numpy as np

from .recorder import save_stage


class EpisodeStore:
    def __init__(self, stage_path, fps):
        self.stage_path = Path(stage_path)
        self.parts = self.stage_path.parent / ("." + self.stage_path.name + ".parts")
        self.fps = fps
        self.entries = []
        self._known = {}

    def append(self, episode):
        index = int(episode["metadata"]["episode_index"])
        self.parts.mkdir(parents=True, exist_ok=True)
        path = self.parts / f"episode_{index:06d}.npy"
        if path.exists():
            raise FileExistsError(path)
        # save_stage writes a temporary file, fsyncs and atomically replaces.
        # A committed part is a complete V1 stage with exactly one episode.
        save_stage(path, [episode], self.fps)
        entry = {"metadata": {"recovery_success": episode["metadata"]["recovery_success"]}}
        self._known[path] = entry
        self.entries.append(entry)
        print(f"[SAVE] episode={index} path={path}", flush=True)

    def _load(self, path):
        stage = np.load(path, allow_pickle=True).item()
        if (stage["format_version"] != 1 or stage["task"] != "hinge_chest"
                or stage["fps"] != self.fps or len(stage["episodes"]) != 1):
            raise ValueError(f"Incompatible episode checkpoint: {path}")
        episode = stage["episodes"][0]
        index = int(episode["metadata"]["episode_index"])
        if path.name != f"episode_{index:06d}.npy":
            raise ValueError(f"Episode index mismatch: {path}")
        return episode

    def paths(self):
        return sorted(self.parts.glob("episode_*.npy"))

    def refresh(self):
        # Recover any part committed just before Ctrl+C interrupted append().
        # Only load metadata from previously unknown parts, one at a time.
        paths = self.paths()
        for path in paths:
            if path not in self._known:
                episode = self._load(path)
                self._known[path] = {"metadata": {
                    "recovery_success": episode["metadata"]["recovery_success"]}}
                del episode
        self.entries[:] = [self._known[path] for path in paths]

    def finalize(self):
        # Existing pickle-backed stage format requires materializing the
        # aggregate. Until this succeeds, every committed part is retained.
        episodes = [self._load(path) for path in self.paths()]
        save_stage(self.stage_path, episodes, self.fps)

    def cleanup(self):
        # Call only after a successful atomic final save. Never delete the
        # committed parts when aggregation failed or was interrupted.
        for path in self.paths():
            path.unlink()
        if self.parts.exists() and not any(self.parts.iterdir()):
            self.parts.rmdir()


def write_summary(path, summary):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2))
    temporary.replace(path)


def main():
    """Recover a final stage from a stopped run; never overwrite an existing one."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="Existing interrupted collection run directory")
    args = p.parse_args()
    import yaml
    run = Path(args.run)
    cfg = yaml.safe_load((run / "config_resolved.yaml").read_text())
    store = EpisodeStore(run / cfg["recovery"]["dataset"]["filename"], cfg["env"]["frequency"])
    if store.stage_path.exists():
        p.error("Final stage already exists; refusing to overwrite it")
    if not store.paths():
        p.error("No committed episode checkpoints found")
    store.refresh()
    store.finalize()
    print(f"[RECOVERED] {len(store.entries)} episodes -> {store.stage_path}", flush=True)
    # Keep original checkpoints on manual recovery for user verification.


if __name__ == "__main__":
    main()
