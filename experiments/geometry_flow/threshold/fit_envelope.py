"""Fit the tightest empirical per-step upper envelope of successful calibration NLLs."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from .fit_threshold import SIDES, read_extraction


METHOD = "independent_maximum_envelope"


def fit_envelope(calibration, temporal):
    """Cover every observed ready sample, with no statistics or extra margin.

    Support includes any sampled step with at least one calibration episode.
    Counts are reported explicitly, including sparse tails. No extrapolation.
    """
    stride, window = temporal["sampling_stride"], temporal["window_size"]
    if type(stride) is not int or type(window) is not int or min(stride, window) < 1:
        raise ValueError("Invalid temporal contract")
    if not calibration:
        raise ValueError("Nonempty calibration set required")
    start = (window - 1) * stride
    points = {}
    for ep, curve in calibration.items():
        steps = sorted(curve)
        if not steps or steps != list(range(start, steps[-1] + 1, stride)):
            raise ValueError(f"Invalid ready chunk grid: episode {ep}")
        for step in steps:
            scores = {s: float(curve[step][s]) for s in SIDES}
            if not all(math.isfinite(v) for v in scores.values()):
                raise ValueError(f"Nonfinite score: episode {ep} step {step}")
            point = points.setdefault(step, {"env_step": step, "calibration_count": 0})
            point["calibration_count"] += 1
            for side in SIDES:
                if side not in point or scores[side] > point[side]["upper"]:
                    point[side] = {"upper": scores[side], "max_episode_id": ep}
    diagnostics = []
    for ep, curve in calibration.items():
        row = {"episode_id": ep, "supported_samples": len(curve),
               "out_of_support_samples": 0}
        for side in SIDES:
            row[f"{side}_covered"] = all(
                curve[t][side] <= points[t][side]["upper"] for t in curve)
        diagnostics.append(row)
    coverage = {s: sum(d[f"{s}_covered"] for d in diagnostics) / len(diagnostics)
                for s in SIDES}
    return {"schema_version": 1, "method": METHOD, "temporal": temporal,
            "n_calibration": len(calibration),
            "support": {"first_env_step": min(points), "last_env_step": max(points),
                        "scope": "observed_calibration_ready_samples_only"},
            "points": [points[t] for t in sorted(points)],
            "calibration": diagnostics,
            "empirical_supported_coverage": coverage,
            "coverage_note": "In-sample empirical coverage only; no new-episode confidence guarantee."}


def fit_from_dir(root, output):
    manifest, curves = read_extraction(root)
    artifact = fit_envelope(curves["calibration"], manifest["temporal"])
    for key in ("checkpoint_mode", "checkpoint_sha256", "reference_ids",
                "calibration_ids", "reference_dataset_root", "calibration_dataset_root"):
        artifact[key] = manifest[key]
    artifact["source_manifest_sha256"] = hashlib.sha256(
        (Path(root) / "summary.json").read_bytes()).hexdigest()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(artifact, f, indent=2, allow_nan=False)
        f.write("\n")
    return artifact


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nll-dir", required=True)
    p.add_argument("--output", required=True, help="New envelope threshold JSON file")
    a = p.parse_args()
    result = fit_from_dir(a.nll_dir, a.output)
    print("support:", result["support"],
          "empirical calibration coverage:", result["empirical_supported_coverage"], flush=True)


if __name__ == "__main__":
    main()
