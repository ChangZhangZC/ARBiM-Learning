"""Plot calibrated bands and evaluate independent shadow rollout NLL logs."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from .decision import ThresholdBand
from .fit_threshold import SIDES, read_curve, read_extraction


def assess(curve, band):
    alarms = {s: [] for s in SIDES}
    supported = unknown = 0
    rows = []
    for step, scores in sorted(curve.items()):
        result = band.decide(step, {"ready": True, **{f"{s}_nll": scores[s] for s in SIDES}})
        if result["left_status"] == "out_of_support":
            unknown += 1
        else:
            supported += 1
        for s in result["ood_arms"]:
            alarms[s].append(step)
        rows.append({"env_step": step, **{f"{s}_nll": scores[s] for s in SIDES},
                     **{k: v for k, v in result.items() if k != "ood_arms"},
                     "ood_arms": ",".join(result["ood_arms"])})
    first = min((t for times in alarms.values() for t in times), default=None)
    return rows, {"supported_samples": supported, "out_of_support_samples": unknown,
                  "first_alarm_step": first,
                  "first_alarm_arms": [s for s in SIDES if first is not None and first in alarms[s]],
                  "first_alarm_by_arm": {s: min(alarms[s], default=None) for s in SIDES},
                  "violations_by_arm": {s: len(alarms[s]) for s in SIDES},
                  "supported_coverage_by_arm": {s: not alarms[s] if supported else None for s in SIDES}}


def plot_curves(path, band, groups, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    steps = sorted(band.points)
    for side, ax in zip(SIDES, axes):
        for name, curves in groups.items():
            color = {"reference": "tab:blue", "calibration": "tab:green",
                     "rollout": "tab:purple"}.get(name, "tab:gray")
            for i, (ep, curve) in enumerate(curves.items()):
                times = sorted(curve)
                ax.plot(times, [curve[t][side] for t in times], color=color, alpha=.35,
                        linewidth=1, label=name if i == 0 else None)
        ax.plot(steps, [band.points[t][side] for t in steps], color="tab:red",
                linewidth=2, label=("Maximum envelope" if band.artifact["method"] == "independent_maximum_envelope"
                                    else "FCP upper bound"))
        ax.axvspan(steps[0], steps[-1], color="tab:gray", alpha=.06)
        ax.set_ylabel(f"{side} NLL")
        ax.legend()
        ax.grid(alpha=.2)
    axes[-1].set_xlabel("Environment step (chunk boundary)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def read_labels(path):
    if path is None:
        return {}
    result = {}
    with Path(path).open(newline="") as f:
        for row in csv.DictReader(f):
            ep, onset = int(row["episode_id"]), int(row["failure_step"])
            arm = row["failure_arm"]
            if ep in result or onset < 0 or arm not in ("left", "right", "both"):
                raise ValueError("One nonnegative first local failure label per episode; arm left/right/both")
            result[ep] = (onset, arm)
    return result


def evaluate(threshold, nll_dir, output, rollout_dir=None, annotations=None):
    band = ThresholdBand.load(threshold)
    manifest, curves = read_extraction(nll_dir)
    actual = hashlib.sha256((Path(nll_dir) / "summary.json").read_bytes()).hexdigest()
    if actual != band.artifact["source_manifest_sha256"]:
        raise ValueError("Threshold and extraction manifest mismatch")
    labels = read_labels(annotations)
    if annotations is not None and rollout_dir is None:
        raise ValueError("Annotations require a rollout directory")
    rollout_curves, episodes = {}, {}
    provenance = None
    if rollout_dir is not None:
        root = Path(rollout_dir)
        config = json.loads((root / "run_config.json").read_text())
        if (config["model_contract"]["temporal"] != band.temporal or
                config["flow_checkpoint"] != band.artifact["checkpoint_mode"]):
            raise ValueError("Rollout timing or checkpoint mode mismatch")
        hashes = config.get("checkpoint_sha256")
        if hashes is not None and hashes != band.artifact["checkpoint_sha256"]:
            raise ValueError("Rollout checkpoint hashes mismatch")
        provenance = "verified_hashes" if hashes is not None else "legacy_unverified_hashes"
        for line in (root / "episodes.jsonl").read_text().splitlines():
            ep = json.loads(line)
            i = ep["episode_index"]
            if i in episodes or type(ep["success"]) is not bool:
                raise ValueError("Invalid episode log")
            episodes[i] = ep
            if ep.get("inference_count") == 0:
                rollout_curves[i] = {}
            else:
                rollout_curves[i] = read_curve(root / f"episode_{i:06d}.csv", band.temporal)
        if not episodes or not set(labels).issubset(episodes):
            raise ValueError("Empty rollout or annotation ID not found")
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    plot_curves(out / "reference_calibration.png", band, curves, "Expert reference and calibration")
    result = {"calibration": {}, "rollouts": {}, "rollout_provenance": provenance,
              "note": "Coverage is only supported ready samples; unlabeled final success is not local normality. OOD-stopped rollouts are censored; use shadow runs for detection evaluation."}
    for role, group in curves.items():
        result[role] = {str(ep): assess(curve, band)[1] for ep, curve in group.items()}
    if rollout_curves:
        (out / "rollouts").mkdir()
        plot_curves(out / "rollout_overlay.png", band, {"rollout": rollout_curves}, "Rollout NLL and thresholds")
        for ep, curve in rollout_curves.items():
            rows, stats = assess(curve, band)
            stats["task_success"] = episodes[ep]["success"]
            stats["censored_by_ood"] = episodes[ep].get("stop_reason") == "ood"
            if ep in labels:
                onset, arm = labels[ep]
                relevant = SIDES if arm == "both" else (arm,)
                # First same-arm alarm at/after labeled onset; keep pre-onset separately.
                candidates = [r["env_step"] for r in rows if r["env_step"] >= onset
                              and any(r[f"{s}_status"] == "ood" for s in relevant)]
                first = min(candidates, default=None)
                stats.update(failure_step=onset, failure_arm=arm,
                             pre_onset_alarm=any(r["env_step"] < onset and r["ood_arms"] for r in rows),
                             first_matching_alarm_at_or_after_onset=first,
                             detection_delay_steps=None if first is None else first - onset,
                             detection_delay_s=None if first is None else
                             (first - onset) / band.temporal["rollout_frequency"])
            result["rollouts"][str(ep)] = stats
            if rows:
                with (out / "rollouts" / f"episode_{ep:06d}.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            plot_curves(out / "rollouts" / f"episode_{ep:06d}.png", band,
                        {"rollout": {ep: curve}}, f"Rollout {ep}")
        # Descriptive episode metrics only; no claim that final success means local normality.
        eligible = [r for r in result["rollouts"].values() if r["supported_samples"] and not r["censored_by_ood"]]
        result["shadow_summary"] = {
            "eligible_episodes": len(eligible),
            "unscored_or_censored_episodes": len(episodes) - len(eligible),
            "by_final_success": {str(success): {
                "episodes": sum(r["task_success"] == success for r in eligible),
                "episodes_with_any_alarm": sum(r["task_success"] == success and r["first_alarm_step"] is not None
                                               for r in eligible)} for success in (True, False)}}
    with (out / "summary.json").open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(f"Saved {out}", flush=True)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--threshold", required=True)
    p.add_argument("--nll-dir", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rollout-dir")
    p.add_argument("--annotations", help="CSV episode_id,failure_step,failure_arm; first local failure")
    a = p.parse_args()
    evaluate(a.threshold, a.nll_dir, a.output, a.rollout_dir, a.annotations)


if __name__ == "__main__":
    main()
