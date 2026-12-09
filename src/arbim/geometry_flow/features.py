"""Train-only PCA and fixed feature/state standardization."""
import numpy as np
from sklearn.decomposition import PCA

def stats(x):
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x.std(axis=0, dtype=np.float64).astype(np.float32)
    return mean, np.where(std > 1e-6,std,1.0).astype(np.float32)

def project(x, params, side):
    y = (x-params[f"{side}_pca_mean"]) @ params[f"{side}_components"].T
    return ((y-params[f"{side}_mean"])/params[f"{side}_std"]).astype(np.float32)


def fit_features(episodes, train_ids, feature_dim, seed):
    params = {}
    for side in ("left", "right"):
        print(f"[PCA] {side}: fitting on training episodes", flush=True)
        x = np.concatenate([episodes[ep][side] for ep in train_ids])
        pca = PCA(n_components=feature_dim, svd_solver="randomized", random_state=seed)
        pca.fit(x)
        params[f"{side}_pca_mean"] = pca.mean_.astype(np.float32)
        params[f"{side}_components"] = pca.components_.astype(np.float32)
        y = (x-params[f"{side}_pca_mean"]) @ params[f"{side}_components"].T
        params[f"{side}_mean"], params[f"{side}_std"] = stats(y)
        for frames in episodes.values():
            frames[side] = project(frames[side], params, side)
        del x, y, pca
        print(f"[PCA] {side}: complete", flush=True)
    q = np.concatenate([episodes[ep]["joint"] for ep in train_ids])
    params["joint_mean"], params["joint_std"] = stats(q)
    return params
