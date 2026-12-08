"""In-memory expert windows. No cross-episode sampling."""
import re
import numpy as np
from torch.utils.data import Dataset

def resolve_episode_ids(selection, total_episodes):
    if type(total_episodes) is not int or total_episodes < 1:
        raise ValueError("Expected a positive dataset episode count")
    if selection == "all":
        return list(range(total_episodes))
    if isinstance(selection, str):
        match = re.fullmatch(r"([0-9]+):([0-9]+)", selection)
        if not match:
            raise ValueError('episode_ids must be a list, "start:stop", or all')
        start, stop = map(int, match.groups())
        if not 0 <= start < stop <= total_episodes:
            raise ValueError("Episode range outside dataset or empty")
        return list(range(start, stop))
    if not isinstance(selection, list) or not selection:
        raise ValueError("Explicit nonempty successful episode_ids required")
    if any(type(i) is not int or not 0 <= i < total_episodes for i in selection):
        raise ValueError("Episode ID must be an integer within dataset")
    if len(set(selection)) != len(selection):
        raise ValueError("Duplicate episode IDs")
    return list(selection)

def split_episodes(ids, ratio, seed):
    if (type(ratio) not in (int, float) or not np.isfinite(ratio)
            or not 0 <= ratio < 1):
        raise ValueError("val_ratio must be in [0, 1)")
    if not ids:
        raise ValueError("At least one episode required")
    if ratio == 0:
        return sorted(ids), []
    if len(ids) < 2:
        raise ValueError("At least two episodes required for validation")
    rng = np.random.default_rng(seed)
    n = min(len(ids)-1, max(1, round(len(ids)*ratio)))
    val = sorted(int(i) for i in rng.choice(ids,n,replace=False))
    return sorted(set(ids)-set(val)), val


def expert_stride(temporal, expert_fps):
    t,k,w = (temporal[key] for key in ("window_size","sampling_stride","window_stride"))
    if any(type(v) is not int or v < 1 for v in (t,k,w)):
        raise ValueError("Window size and strides must be positive integers")
    freq = float(temporal["rollout_frequency"])
    if not np.isfinite(freq) or freq <= 0:
        raise ValueError("Invalid rollout frequency")
    stride = k*expert_fps/freq
    if stride < 1 or not np.isclose(stride,round(stride),atol=1e-6,rtol=0):
        raise ValueError("Expert FPS cannot represent rollout interval exactly")
    return int(round(stride))

def window_indices(length,t,stride,window_stride):
    span = (t-1)*stride
    return [np.arange(end-span,end+1,stride) for end in range(span,length,window_stride)]


class GeometryDataset(Dataset):
    def __init__(self, episodes, meta, params, temporal, split):
        if split not in ("train", "val"):
            raise ValueError("split must be train or val")
        self.meta, self.params = meta, params
        self.stride = expert_stride(temporal, meta["expert"]["fps"])
        self.t = temporal["window_size"]
        self.episodes = {}
        self.samples = []
        for ep in meta[f"{split}_ids"]:
            f = episodes[ep]
            left, right, q = f["left"], f["right"], f["joint"]
            n = len(q)
            if left.shape != (n, meta["feature_dim"]) or right.shape != left.shape or q.shape != (n, meta["state_dim"]):
                raise ValueError("Feature/state shape mismatch")
            self.episodes[ep] = left, right, q
            for end in range((self.t-1)*self.stride, n, temporal["window_stride"]):
                self.samples.append((ep, end))
        if not self.samples:
            raise ValueError(f"No complete {split} windows")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ep, end = self.samples[i]
        idx = np.arange(end-(self.t-1)*self.stride, end+1, self.stride)
        l, r, q = self.episodes[ep]
        return {"left": np.asarray(l[idx], dtype=np.float32),
                "right": np.asarray(r[idx], dtype=np.float32),
                "joint": ((q[idx]-self.params["joint_mean"])/self.params["joint_std"]).astype(np.float32)}
