# Fixed-pixel raw environment probes

No anchor, check point, tracking, normalization, delta, interpolation or
smoothing. Each wrist may have any number of probes (including zero for
one wrist, provided at least one probe exists overall). A probe is a
fixed full-image pixel location, not a tracked physical point.

## 1. Select once

```bash
python -m experiments.geometry_flow.fixed_probe_raw.select_fixed_probes \
    --config experiments/geometry_flow/config_used.yaml \
    --episode 0 \
    --output outputs/experiments/geometry_flow/fixed_probe_raw/probes.yaml
```

Click RGB or depth to add p1, p2, etc. Press 1/2 for left/right, U to undo,
J/K or slider to inspect other frames, S to save and Q to cancel.
Coordinates remain fixed when browsing frames. No point count limit.
The depth preview colors are per-frame display only. Default sampling is
a 5x5 median patch on the original cached depth map; use --patch-size 1
for a single pixel. --existing can import probes from an earlier YAML
(anchors and checks are ignored); save to a new path.

## 2. Analyze

```bash
python -m experiments.geometry_flow.fixed_probe_raw.analyze_fixed_probes \
    --config experiments/geometry_flow/config_used.yaml \
    --episodes "0:5" \
    --references outputs/experiments/geometry_flow/fixed_probe_raw/probes.yaml \
    --output outputs/experiments/geometry_flow/fixed_probe_raw/results
```

--episodes accepts half-open ranges, a YAML list such as "[0,2,5]", or
all; default config data.episode_ids. Reuses existing raw depth NPYs.
No RGB decoding is needed for analysis. Each selected point gets one
individual curve per episode in intra_episode/ and one overlay across
selected episodes in inter_episode/. Both axes use actual elapsed task
seconds and raw DA3 relative depth. Nonfinite patches remain gaps.
point_depth.csv, reference_points.yaml and summary.json preserve the
data and settings. No existing files are overwritten.

Example: for 3 left probes, 2 right probes and 5 episodes, output 25
intra-episode plots plus 5 cross-episode plots. Elapsed time is not
task-stage alignment. Fixed pixels may see different physical surfaces
during the task, so these traces do not isolate DA3 prediction drift.

```bash
python -m pytest experiments/geometry_flow/fixed_probe_raw/test_fixed_probe_raw.py -v
```


## 3. Compare normalized task time

Reuse a completed fixed-probe analysis, without reading depth caches:

```bash
python -m experiments.geometry_flow.fixed_probe_raw.plot_normalized_time \
    --results outputs/experiments/geometry_flow/fixed_probe_raw/results
```

This reads point_depth.csv and generates one additional overlay per probe
in inter_episode_normalized_time/. Only the x-axis changes to
100 * elapsed seconds / last elapsed timestamp, independently per episode.
Depth values, sample count and missing-value gaps are unchanged; no resampling.
Single-frame episodes appear at 0%. This is duration normalization,
not task-stage alignment. Use --output for another new output directory.
Existing analysis outputs are not overwritten.

```bash
python -m pytest experiments/geometry_flow/fixed_probe_raw/test_normalized_time.py -v
```
