# Raw moving environment probes

This isolated experiment uses raw cached DA3 relative depth, with no
anchors, no fixed pixel coordinates, no scale/shift correction and no
Flow inference. It tests whether previous fixed-pixel discontinuities
may be explained by changing visible surfaces.

## 1. Label one or two environment points

Choose identifiable physical surface points (e.g. an object corner).
Use the same identities in each episode for a given wrist. Do not
substitute a different visible surface when a point is occluded.
Select on RGB only to avoid choosing points based on depth values.

```bash
python -m experiments.geometry_flow.raw_probe_tracking.test_raw_probes select \
    --config experiments/geometry_flow/config_used.yaml \
    --episode 0 --side right --points p1 p2 \
    --step-seconds 0.5 --patch-size 5 \
    --output outputs/experiments/geometry_flow/raw_probe_tracking/annotations/ep000000_right.json
```

Repeat with --episode 1, 2, etc. and distinct output paths; use
--side left for the other wrist. --points p1 selects one point.
Names can also describe the physical landmarks, e.g. object_corner.
Default step 0.5 seconds; use a smaller step for faster movements
or every frame by choosing a step below the frame period.
The nearest actual frames, including first and last, are used.

1/2 selects the point; click RGB to label the active point (automatically
advances to the second point if present). X explicitly marks the active
point invisible. U clears the active point. J/K moves backward/forward;
the slider also navigates. S saves and exits, Q cancels. Each frame has
its own coordinates; no previous position is copied. Unmarked points
remain missing, distinct from explicitly invisible points. No automatic
tracking or interpolation. S can save a partial annotation; use a new
file for another pass. Default 5x5 median at native depth resolution,
with --patch-size 1 for a single depth pixel. Mapping uses the existing
full-frame RGB/depth coordinate correspondence; no crop or calibration.

## 2. Plot existing labels

```bash
python -m experiments.geometry_flow.raw_probe_tracking.test_raw_probes plot \
    --annotations outputs/experiments/geometry_flow/raw_probe_tracking/annotations/*_right.json \
    --output outputs/experiments/geometry_flow/raw_probe_tracking/right_results
```

Outputs: intra_episode/ (raw point traces per episode, optional p2-p1
difference), inter_episode/ (one overlay per point and optional spatial
difference), samples.csv (frame, elapsed time, coordinates, visibility
and raw relative depth). Plots use actual elapsed seconds from episode
start, not task-stage alignment. Missing samples remain gaps. Input
annotation files contain the raw sampled values; plotting does not need
config, RGB, cached depth, DA3, or GPU. Existing output paths are not
overwritten. For clarity, begin with 3–5 episodes.

Two point differences are optional diagnostics, not a normalization.
Changes in raw depth can reflect real camera/object motion, occlusion,
annotation errors, or DA3 prediction drift; without matched geometry or
GT this experiment cannot uniquely separate these causes. Manual labels
are sparse observations, not evidence of full-frame temporal stability.
No original Geometry Flow scripts or pipeline are modified.

## Tests

```bash
python -m pytest experiments/geometry_flow/raw_probe_tracking/test_raw_probe_tracking.py -v
```
