# Probe-first result visualization

This independent post-processing script reads only the existing
`summary.json`, `point_depth.csv` and `anchor_validity/frames.csv`.
It does not modify any existing result, access RGB/depth caches, run
DA3, or change normalization/training/inference.

From the repository root:

```bash
python -m experiments.geometry_flow.normalization.visualize_results \
    --results outputs/experiments/geometry_flow/depth_normalization/pair_01_results \
    --episodes "10:15"
```

The default selection is all saved episodes and both wrists. Use a
small episode subset first to avoid generating hundreds of figures.
Ranges are half-open; explicit comma-separated IDs are supported.
Default series: each environment probe individually, each probe
minus a1, and every environment probe-probe pair. Probe-probe deltas
are computed from the saved point samples, since the previous
pairs.csv does not include all of these pairs. No anchor-only
or fixed-check-only plots by default. Use --include-checks to add
checks, or --point c1 / --pair c1 c2 for targeted diagnostics.

```bash
python -m experiments.geometry_flow.normalization.visualize_results \
    --results outputs/experiments/geometry_flow/depth_normalization/pair_01_results \
    --episodes 20 --side left --pair p1 p2 \
    --output outputs/experiments/geometry_flow/depth_normalization/pair_01_probe_delta
```

--pair FROM TO plots TO minus FROM. --point p1 selects a single
environment point. --side left/right/both selects the camera.

## Output

By default, a new `detailed_visualization/` under the result directory:

- episode_000020/left/point_p1.png: raw depth, normalized depth
  (separate units), temporal delta comparison (full and zoom).
- episode_000020/left/delta_p1_p2.png: spatial delta comparison
  (full and zoom).
- episode_000020/left/delta_p1_p2_diagnostic.png: signed gap,
  signed scale (symmetric log axis), and the same delta on a shared time axis.
- cross_episode/: paginated per-episode panels; full and zoom plots,
  with shared x/y limits within each page. Default 9 episodes/page.
  Point grids show temporal deltas, pair grids show spatial deltas.
- index.json: source, episodes, selected series and figure paths.

The raw spatial delta is divided by the stored fixed positive
reference gap for comparison in anchor units. Temporal deltas
use the first frame valid in both representations as their common
baseline; if there is none, temporal delta is undefined. Raw depth
and normalized absolute depth are not directly compared numerically.

Orange: raw; faint orange includes all frames, stronger orange shows
the matched valid subset. Teal: normalized. Gray background indicates
invalid frames. Negative gaps remain in unrestricted-mode data and
are marked in the diagnostic plot, since they reverse depth ordering.
The zoom is a display-only 1st–99th percentile range (with padding).
It reports the number of samples outside the displayed range.
Full plots are always retained; values are never clipped or replaced.
Axes shared within each grid page, not necessarily across pages.
No independent ground-truth geometry or automatic tracking is implied:
a probe is a fixed image patch, which can observe different surfaces
as the robot moves.

Output directories must be new; use --output for another experiment.
No extra dependencies beyond existing NumPy and Matplotlib.

## Tests

```bash
python -m pytest experiments/geometry_flow/normalization/test_visualize_results.py -v
```

Synthetic CSV tests include noncontiguous IDs, default probe selection,
environment-to-environment delta, negative and tiny gaps, missing
normalized values, matched temporal baseline, display zoom and figures.
