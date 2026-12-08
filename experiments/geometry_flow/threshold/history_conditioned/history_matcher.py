"""Episode-balanced retrieval in the same normalized joint history as the Flow."""
import math
import numpy as np


class HistoryMatcher:
    def __init__(self, histories, scores, episode_ids, env_steps):
        self.histories = np.asarray(histories, dtype=np.float32)
        self.scores = np.asarray(scores, dtype=np.float64)
        self.episode_ids = np.asarray(episode_ids)
        self.env_steps = np.asarray(env_steps)
        n = len(self.histories)
        if (self.histories.ndim != 3 or not n or min(self.histories.shape[1:]) < 1
                or self.scores.shape != (n, 2)
                or self.episode_ids.shape != (n,) or self.env_steps.shape != (n,)
                or not np.isfinite(self.histories).all() or not np.isfinite(self.scores).all()
                or self.episode_ids.dtype.kind not in "iu" or self.env_steps.dtype.kind not in "iu"
                or np.any(self.episode_ids < 0) or np.any(self.env_steps < 0)
                or len(set(zip(self.episode_ids.tolist(), self.env_steps.tolist()))) != n):
            raise ValueError("Invalid history bank arrays")
        self.episodes = {int(ep): np.flatnonzero(self.episode_ids == ep)
                         for ep in np.unique(self.episode_ids)}

    def nearest(self, query, exclude_episode=None):
        """One closest history per episode; keep exact distance ties for maxima."""
        q = np.asarray(query, dtype=np.float32)
        if q.shape != self.histories.shape[1:] or not np.isfinite(q).all():
            raise ValueError("Invalid normalized query history")
        delta = self.histories.astype(np.float64) - q
        distances = np.sqrt(np.mean(delta * delta, axis=(1, 2)))
        neighbors = []
        for ep, indices in self.episodes.items():
            if ep == exclude_episode:
                continue
            d = float(distances[indices].min())
            tied = indices[distances[indices] == d]
            neighbors.append((d, ep, tied))
        return sorted(neighbors, key=lambda item: (item[0], item[1]))

    def calibrate_radius(self, min_neighbors=2):
        """Max kth-nearest other-episode distance. Empirical support, not coverage."""
        if type(min_neighbors) is not int or min_neighbors < 1:
            raise ValueError("min_neighbors must be a positive integer")
        if len(self.episodes) <= min_neighbors:
            raise ValueError("Need more bank episodes than min_neighbors to fit radius")
        return max(self.nearest(q, int(ep))[min_neighbors - 1][0]
                   for q, ep in zip(self.histories, self.episode_ids))

    def match(self, query, radius, min_neighbors=2, exclude_episode=None):
        if not math.isfinite(radius) or radius < 0:
            raise ValueError("Radius must be finite and nonnegative")
        if type(min_neighbors) is not int or min_neighbors < 1:
            raise ValueError("min_neighbors must be a positive integer")
        nearest = self.nearest(query, exclude_episode)
        selected = [item for item in nearest if item[0] <= radius]
        records = [{"episode_id": ep, "distance": d,
                    "env_steps": self.env_steps[idx].tolist()}
                   for d, ep, idx in selected]
        upper = None
        if len(selected) >= min_neighbors:
            indices = np.concatenate([idx for _, _, idx in selected])
            upper = self.scores[indices].max(axis=0).tolist()
        return {"upper": upper, "neighbor_count": len(selected),
                "nearest_distance": nearest[0][0] if nearest else None,
                "neighbors": records}

    def without_episode(self, ep):
        keep = self.episode_ids != ep
        return HistoryMatcher(self.histories[keep], self.scores[keep],
                              self.episode_ids[keep], self.env_steps[keep])
