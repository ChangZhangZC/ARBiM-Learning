"""Persist each accepted recovery as an independent V1 stage NPY."""
import json
from pathlib import Path

import numpy as np

from .recorder import save_stage


class EpisodeStore:
    def __init__(self, directory, fps):
        self.directory = Path(directory)
        self.fps = fps
        self.entries = []
        self._known = {}

    def append(self, episode):
        index = int(episode["metadata"]["episode_index"])
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"episode_{index:06d}.npy"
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
        return sorted(self.directory.glob("episode_*.npy"))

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

def write_summary(path, summary):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2))
    temporary.replace(path)

