"""Independent one-sided split-conformal bands on the runtime env-step grid."""
import argparse
import csv
from decimal import Decimal, ROUND_CEILING
import hashlib
import json
from pathlib import Path

import numpy as np

SIDES = ("left", "right")


def read_curve(path, temporal):
    """Read either Task 1 CSV or a native Geometry Flow rollout CSV."""
    stride, window = temporal["sampling_stride"], temporal["window_size"]
    if type(stride) is not int or type(window) is not int or min(stride, window) < 1:
        raise ValueError("Invalid temporal contract")
    result = {}
    count = 0
    with Path(path).open(newline="") as f:
        for i, row in enumerate(csv.DictReader(f)):
            step = int(row["env_step"])
            if int(row["chunk_index"]) != i or step != i * stride:
                raise ValueError(f"Noncontiguous chunk grid: {path}")
            ready = row["ready"]
            if ready not in ("True", "False") or (ready == "True") != (i >= window - 1):
                raise ValueError(f"Invalid warmup flag: {path}")
            count += 1
            if ready == "False":
                if any(row[f"{side}_nll"] for side in SIDES):
                    raise ValueError("Warmup NLL must be empty")
                continue
            scores = {s: float(row[f"{s}_nll"]) for s in SIDES}
            if not all(np.isfinite(v) for v in scores.values()):
                raise ValueError(f"Nonfinite score: {path}")
            result[step] = scores
    if not count:
        raise ValueError(f"Empty chunk log: {path}")
    return result


def read_extraction(root):
    root = Path(root)
    manifest = json.loads((root / "summary.json").read_text())
    if manifest["schema_version"] != 1:
        raise ValueError("Unsupported extraction schema")
    curves = {"reference": {}, "calibration": {}}
    for ep in manifest["episodes"]:
        role, idx = ep["role"], ep["episode_id"]
        expected = f"{role}/episode_{idx:06d}.csv"
        if role not in curves or ep["file"] != expected or idx in curves[role]:
            raise ValueError("Invalid or duplicate extraction entry")
        curve = read_curve(root / expected, manifest["temporal"])
        if not curve or len(curve) != ep["ready_samples"] or max(curve) != ep["last_env_step"]:
            raise ValueError(f"Incomplete extraction: {expected}")
        curves[role][idx] = curve
    for role, group in curves.items():
        ids = manifest[f"{role}_ids"]
        if not group or len(ids) != len(group) or set(ids) != set(group):
            raise ValueError(f"Inconsistent {role} IDs")
    return manifest, curves


def conformal_rank(n, alpha):
    if not 0 < alpha < 1 or n < 1:
        raise ValueError("Expected n>=1 and 0<alpha<1")
    rank = int((Decimal(n + 1) * (1 - Decimal(str(alpha)))).to_integral_value(
        rounding=ROUND_CEILING))
    if rank > n:
        raise ValueError(f"{n} calibration episodes cannot support finite {(1-alpha):.1%} band")
    return rank


def fit_bands(reference, calibration, temporal, alpha=.1, min_reference=2, scale_floor=1e-6):
    """Fit reference moments first; calibrate episode maxima on fixed support.

    No calibration-dependent time support, no pooling across arms/frames,
    no smoothing, interpolation or padding. Coverage is only on this support.
    """
    if type(min_reference) is not int or min_reference < 2:
        raise ValueError("min_reference must be an integer >=2")
    if not np.isfinite(scale_floor) or scale_floor <= 0:
        raise ValueError("scale_floor must be positive and finite")
    rank = conformal_rank(len(calibration), alpha)
    stride = temporal["sampling_stride"]
    start = (temporal["window_size"] - 1) * stride
    points = {}
    for step in sorted({t for curve in reference.values() for t in curve}):
        samples = [curve[step] for curve in reference.values() if step in curve]
        if step != start + len(points) * stride or len(samples) < min_reference:
            break
        point = {"reference_count": len(samples)}
        for side in SIDES:
            values = np.asarray([row[side] for row in samples], dtype=float)
            mean = float(values.mean())
            std = float(values.std(ddof=1))
            if not np.isfinite([mean, std]).all():
                raise ValueError("Nonfinite reference statistics")
            point[side] = {"mean": mean, "std": std, "scale": max(std, scale_floor)}
        points[step] = point
    if not points:
        raise ValueError("No reference-supported time steps")
    maxima, diagnostics = {side: [] for side in SIDES}, []
    for ep, curve in calibration.items():
        steps = sorted(set(curve) & set(points))
        if not steps:
            raise ValueError(f"Calibration episode {ep} has no supported ready samples")
        row = {"episode_id": ep, "supported_samples": len(steps),
               "out_of_support_samples": len(curve) - len(steps)}
        for side in SIDES:
            residuals = [(curve[t][side] - points[t][side]["mean"]) / points[t][side]["scale"]
                         for t in steps]
            value = float(max(residuals))
            if not np.isfinite(value):
                raise ValueError("Nonfinite calibration residual")
            maxima[side].append(value)
            row[f"{side}_max_residual"] = value
        diagnostics.append(row)
    q = {side: sorted(maxima[side])[rank - 1] for side in SIDES}
    for point_step, point in points.items():
        for side in SIDES:
            stats = point[side]
            upper = stats["mean"] + q[side] * stats["scale"]
            if not np.isfinite(upper):
                raise ValueError("Nonfinite upper bound")
            # Round outward at observed calibration boundaries to avoid a
            # floating-point equality becoming a false strict exceedance.
            for curve in calibration.values():
                if point_step in curve:
                    value = curve[point_step][side]
                    residual = (value - stats["mean"]) / stats["scale"]
                    if residual <= q[side]:
                        upper = max(upper, value)
            stats["upper"] = upper
    for row in diagnostics:
        curve = calibration[row["episode_id"]]
        for side in SIDES:
            row[f"{side}_covered"] = all(curve[t][side] <= points[t][side]["upper"]
                                         for t in curve if t in points)
    return {"schema_version": 1, "method": "independent_one_sided_functional_split_conformal",
            "temporal": temporal, "alpha": alpha, "rank": rank, "n_calibration": len(calibration),
            "rank_coverage_lower_bound": rank / (len(calibration) + 1),
            "min_reference": min_reference, "scale_floor": scale_floor, "q": q,
            "support": {"first_env_step": min(points), "last_env_step": max(points),
                        "scope": "supported_ready_samples_only"},
            "points": [{"env_step": t, **p} for t, p in points.items()],
            "calibration": diagnostics,
            "empirical_supported_coverage": {
                side: sum(r[f"{side}_covered"] for r in diagnostics) / len(diagnostics)
                for side in SIDES}}


def fit_from_dir(root, output, alpha=.1, min_reference=2, scale_floor=1e-6):
    manifest, curves = read_extraction(root)
    artifact = fit_bands(curves["reference"], curves["calibration"], manifest["temporal"],
                         alpha, min_reference, scale_floor)
    artifact["checkpoint_mode"] = manifest["checkpoint_mode"]
    artifact["checkpoint_sha256"] = manifest["checkpoint_sha256"]
    artifact["source_manifest_sha256"] = hashlib.sha256(
        (Path(root) / "summary.json").read_bytes()).hexdigest()
    artifact["reference_ids"] = manifest["reference_ids"]
    artifact["calibration_ids"] = manifest["calibration_ids"]
    artifact["reference_dataset_root"] = manifest["reference_dataset_root"]
    artifact["calibration_dataset_root"] = manifest["calibration_dataset_root"]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as f:
        json.dump(artifact, f, indent=2, allow_nan=False)
        f.write("\n")
    return artifact


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nll-dir", required=True)
    p.add_argument("--output", required=True, help="New thresholds.json file")
    p.add_argument("--alpha", type=float, default=.1)
    p.add_argument("--min-reference", type=int, default=2)
    p.add_argument("--scale-floor", type=float, default=1e-6)
    a = p.parse_args()
    result = fit_from_dir(a.nll_dir, a.output, a.alpha, a.min_reference, a.scale_floor)
    print("q:", result["q"], "support:", result["support"],
          "coverage:", result["empirical_supported_coverage"], flush=True)


if __name__ == "__main__":
    main()
