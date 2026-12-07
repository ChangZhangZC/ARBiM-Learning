"""Independent history-conditioned evaluation and leave-one-episode-out diagnostics."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from ..fit_threshold import read_curve
from ..evaluate import read_labels
from .threshold import HistoryThreshold, SIDES


def assess(band, steps, histories, scores):
    if len(steps) != len(histories) or len(steps) != len(scores):
        raise ValueError("Mismatched query arrays")
    rows = []
    for step, q, values in zip(steps, histories, scores):
        score = {"ready": True, "left_nll": float(values[0]), "right_nll": float(values[1])}
        decision = band.decide(int(step), score, q)
        rows.append({"env_step": int(step), "left_nll": score["left_nll"],
                     "right_nll": score["right_nll"], **decision})
    supported = [r for r in rows if r["left_status"] != "out_of_support"]
    alarms = {s: [r["env_step"] for r in rows if s in r["ood_arms"]] for s in SIDES}
    first = min((t for values in alarms.values() for t in values), default=None)
    stats = {"samples": len(rows), "supported_samples": len(supported),
             "out_of_support_samples": len(rows)-len(supported),
             "support_fraction": len(supported)/len(rows) if rows else None,
             "first_alarm_step": first,
             "first_alarm_by_arm": {s: min(alarms[s], default=None) for s in SIDES},
             "first_alarm_arms": [s for s in SIDES if first is not None and first in alarms[s]],
             "violations_by_arm": {s: len(alarms[s]) for s in SIDES},
             "supported_coverage_by_arm": {s: not alarms[s] if supported else None for s in SIDES},
             "fully_supported_and_covered_by_arm": {
                 s: bool(rows) and len(rows) == len(supported) and not alarms[s] for s in SIDES}}
    return rows, stats


def save_episode(folder, ep, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder.mkdir(parents=True, exist_ok=True)
    if rows:
        with (folder / f"episode_{ep:06d}.csv").open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            for row in rows:
                writer.writerow({**row, "neighbors": json.dumps(row["neighbors"]),
                                 "ood_arms": ",".join(row["ood_arms"])})
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    steps = [r["env_step"] for r in rows]
    for side, ax in zip(SIDES, axes):
        ax.plot(steps, [r[f"{side}_nll"] for r in rows], label="Observed NLL")
        ax.plot(steps, [np.nan if r[f"{side}_threshold"] is None else r[f"{side}_threshold"]
                        for r in rows], label="History-conditioned maximum", color="tab:red")
        unknown = [r for r in rows if r[f"{side}_status"] == "out_of_support"]
        if unknown:
            ax.scatter([r["env_step"] for r in unknown], [r[f"{side}_nll"] for r in unknown],
                       marker="x", color="gray", label="Unknown")
        ax.set_ylabel(f"{side} NLL")
        ax.legend()
        ax.grid(alpha=.2)
    axes[-1].set_xlabel("Query episode env step (display only)")
    fig.suptitle(f"{folder.name} episode {ep}")
    fig.tight_layout()
    fig.savefig(folder / f"episode_{ep:06d}.png", dpi=150)
    plt.close(fig)


def read_rollout_histories(root, ep, curve, band):
    """Prefer new runtime history cache; otherwise use original recorded raw joints."""
    steps = np.asarray(sorted(curve), dtype=np.int64)
    t, d = band.temporal["window_size"], band.artifact["state_dim"]
    path = root / f"history_{ep:06d}.npz"
    if not len(steps):
        return steps, np.empty((0, t, d), dtype=np.float32), np.empty((0, 2))
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            if not np.array_equal(data["env_steps"], steps):
                raise ValueError("Rollout history and NLL step mismatch")
            histories = data["histories"]
    else:
        folder = root / f"episode_{ep:06d}"
        clock = np.load(folder / "env_steps.npy", allow_pickle=False)
        q = np.load(folder / "joint_state.npy", allow_pickle=False)
        stride = band.temporal["sampling_stride"]
        if (not np.array_equal(clock, np.arange(0, steps[-1]+1, stride))
                or q.shape != (len(clock), d) or not np.isfinite(q).all()):
            raise ValueError("Recorded rollout joints and NLL clock mismatch")
        q = ((q-band.joint_mean)/band.joint_std).astype(np.float32)
        histories = np.stack([q[int(s)//stride-t+1:int(s)//stride+1] for s in steps])
    if histories.shape != (len(steps), t, d) or not np.isfinite(histories).all():
        raise ValueError("Invalid rollout histories")
    scores = np.asarray([[curve[s][side] for side in SIDES] for s in steps])
    return steps, histories, scores


def evaluate(bank_path, output, rollout_dir=None, annotations=None, allow_unverified=False):
    band = HistoryThreshold.load(bank_path)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    result = {"radius": band.radius, "min_neighbors": band.min_neighbors,
              "in_sample": {}, "leave_one_episode_out": {}, "rollouts": {},
              "note": "Unknown samples are not normal. In-sample self matches are not generalization. LOO refits auto radius without the query episode."}
    for ep, idx in band.matcher.episodes.items():
        steps = band.matcher.env_steps[idx]
        q, scores = band.matcher.histories[idx], band.matcher.scores[idx]
        order = np.argsort(steps)
        for label, detector in (("in_sample", band), ("leave_one_episode_out", band.leave_out(ep))):
            rows, stats = assess(detector, steps[order], q[order], scores[order])
            stats["radius"] = detector.radius
            result[label][str(ep)] = stats
            save_episode(out / label, ep, rows)
    for label in ("in_sample", "leave_one_episode_out"):
        values = list(result[label].values())
        n = sum(r["samples"] for r in values)
        result[label+"_summary"] = {
            "episodes": len(values),
            "supported_fraction": sum(r["supported_samples"] for r in values)/n,
            "fully_supported_and_covered_episodes_by_arm": {
                s: sum(r["fully_supported_and_covered_by_arm"][s] for r in values) for s in SIDES}}
    if annotations and not rollout_dir:
        raise ValueError("Annotations require rollout logs")
    if rollout_dir:
        root = Path(rollout_dir)
        config = json.loads((root / "run_config.json").read_text())
        if (config["model_contract"]["temporal"] != band.temporal or
                config["flow_checkpoint"] != band.artifact["checkpoint_mode"]):
            raise ValueError("Rollout contract mismatch")
        hashes = config.get("checkpoint_sha256")
        if hashes is None and not allow_unverified:
            raise ValueError("Legacy rollout has no checkpoint hashes; verify manually then use --allow-unverified-rollout")
        if hashes is not None and hashes != band.artifact["checkpoint_sha256"]:
            raise ValueError("Rollout checkpoint hashes mismatch")
        result["rollout_provenance"] = "verified_hashes" if hashes is not None else "legacy_unverified_hashes"
        labels = read_labels(annotations)
        for line in (root / "episodes.jsonl").read_text().splitlines():
            ep_info = json.loads(line)
            ep = ep_info["episode_index"]
            if str(ep) in result["rollouts"]:
                raise ValueError("Duplicate rollout ID")
            curve = ({} if ep_info.get("inference_count") == 0 else
                     read_curve(root / f"episode_{ep:06d}.csv", band.temporal))
            steps, q, scores = read_rollout_histories(root, ep, curve, band)
            rows, stats = assess(band, steps, q, scores)
            stats["task_success"] = ep_info["success"]
            stats["censored_by_ood"] = ep_info.get("stop_reason") == "ood"
            if ep in labels:
                onset, arm = labels[ep]
                relevant = SIDES if arm == "both" else (arm,)
                first = min((r["env_step"] for r in rows if r["env_step"] >= onset
                             and any(s in r["ood_arms"] for s in relevant)), default=None)
                stats.update(failure_step=onset, failure_arm=arm,
                             pre_onset_alarm=any(r["env_step"] < onset and r["ood_arms"] for r in rows),
                             first_matching_alarm_at_or_after_onset=first,
                             detection_delay_steps=None if first is None else first-onset,
                             detection_delay_s=None if first is None else
                             (first-onset)/band.temporal["rollout_frequency"])
            result["rollouts"][str(ep)] = stats
            save_episode(out / "rollouts", ep, rows)
        if not set(map(str, labels)).issubset(result["rollouts"]):
            raise ValueError("Annotation episode missing")
    with (out / "summary.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Saved {out}; LOO: {result['leave_one_episode_out_summary']}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bank", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rollout-dir")
    p.add_argument("--annotations")
    p.add_argument("--allow-unverified-rollout", action="store_true")
    a = p.parse_args()
    evaluate(a.bank, a.output, a.rollout_dir, a.annotations, a.allow_unverified_rollout)


if __name__ == "__main__":
    main()
