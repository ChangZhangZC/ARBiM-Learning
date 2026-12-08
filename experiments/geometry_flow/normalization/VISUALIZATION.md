# Probe-first result visualization

Run this independent CSV postprocessor after analyze_dual_anchor. No DA3,
depth NPY, LeRobot decoding, normalization recomputation or training needed.

```bash
python -m experiments.geometry_flow.normalization.visualize_results \
  --results outputs/experiments/geometry_flow/depth_normalization/pair_01_results \
  --episodes "0:5"
```

Default: both wrists, probe points only, probe-to-each-anchor differences
and all probe-to-probe differences. These latter pairs are computed from
existing point CSV values, even when absent from spatial_delta/pairs.csv.
Checks are optional via --include-checks. Select --side left or right,
--point p1, or --pair p1 p2 (TO minus FROM), including any named points.
Episode syntax supports half-open ranges and comma-separated IDs.
Omit --episodes for all available episodes; start with a few to limit plots.
--page-size defaults to 9. --output selects a new output directory;
by default detailed_visualization/ under results; existing outputs are never overwritten.

Each episode has separate point absolute-depth plots (different units),
temporal deltas vs frame zero, and pairwise spatial deltas. Comparable raw
deltas use the fixed reference gap from summary.json. Each delta figure
includes full range, pooled 1–99 percentile zoom (axis only, outside-view
count indicated), and signed anchor gap with invalid and negative markers.
Cross-episode grids show one episode per panel and common y-axis within
each page; no cross-episode time or physical-point alignment is assumed.
Invalid normalized frames remain missing. If frame zero is invalid,
normalized temporal deltas remain undefined. Environment probes are fixed
pixels, not tracked physical surfaces. Reduced variation alone does not
demonstrate better geometry: verify against scene motion or GT later.
No new RGB/depth frame exports in this version; existing probe_comparison
previews remain available. Existing scripts are untouched.

Tests:
```bash
python -m pytest experiments/geometry_flow/normalization/test_visualize_results.py -v
```
