# Dual-Anchor Relative Depth (offline experiment)

All code added here is isolated from the existing Geometry Flow training,
depth generation, feature extraction and rollout paths. Read-only imports
reuse the existing reference-point and analysis utilities. No original
script/configuration is edited. This package is based on the existing
depth-consistency feature version.

## 1. Manually choose exactly one pair per wrist

Run from the repo root with the existing ARBiM environment on a local
graphical desktop (OpenCV GUI). Reuse the same config and raw depth cache
as the completed raw analysis. Matplotlib is needed for plots.

```bash
python -m experiments.geometry_flow.normalization.select_anchors \
  --episode 20 \
  --output outputs/geometry_flow/normalization/pair_01.yaml
```

1/2 switches wrists; A selects a1 (physically nearer) then a2 (farther).
C adds independent check patches; P adds scene probes. U undoes, J/K
or slider browses frames, S saves, Q cancels. Exactly two anchors per
wrist, at least one check and one probe; recommend two checks and
2–3 probes. Default 5x5 native depth pixel patch median. All patches
must be nonoverlapping. No pair ranking, no automatic reordering and
no extra candidate anchors. Choose a different pair in a new YAML for
each experiment. Inspect full episodes to verify rigidity and visibility.
A small physical depth baseline or changing finger surface can make
this approach fail; this is a test, not a guaranteed correction.
The same named check/probe coordinates across pair experiments make
comparisons more informative. Use --existing with a valid pair YAML
to review/edit and save a new file.

## 2. Analyze one manually chosen pair per wrist

```bash
python -m experiments.geometry_flow.normalization.analyze_dual_anchor \
  --episodes "0:40" \
  --references outputs/geometry_flow/normalization/pair_01.yaml \
  --output outputs/geometry_flow/normalization/pair_01_results
```

R = (D - a1) / (a2 - a1) per frame in full-image depth coordinates.
a1 maps to 0, a2 to 1. Negative and >1 values are preserved. No clipping,
temporal smoothing, interpolation or previous-frame fallback. The mapping
commutes with a positive affine transform of patch medians; complete
normalized depth maps are generated on demand for the visual previews,
not saved as a duplicate NPY cache. ROI, training and inference remain
unchanged.

For validity only, compute a fixed signed gap reference: median of the
per-episode median a2-a1 gaps. The actual normalization never uses that
reference gap. A frame is invalid when the current gap is nonpositive
or <= max(1e-8, 0.3 * reference gap). Adjust with --min-gap-ratio if
doing a sensitivity study; record it and keep it fixed across comparisons.
A nonpositive/near-zero median reference gap rejects the pair; check the
physical near/far order and visibility, do not silently swap. Default
reference IDs equal the analysis IDs (descriptive, not independent).
Use e.g. --gap-reference-episodes "0:5" --episodes "5:40" for a disjoint
guard reference. All IDs are examples; select actual successful episodes.
No GT, DA3 re-inference, PCA fitting or Flow training.

### Optional unrestricted pair experiment

Append `--allow-unstable-pair` to the analyzer command to bypass the
signed reference-gap rejection and the per-frame minimum gap and
positive-sign checks. The same manually selected a1/a2 and signed formula
are used: all finite nonzero gaps are accepted unless normalization
overflows. Exactly zero gaps remain undefined (NaN); no epsilon, clipping,
automatic point swapping, interpolation or fallback is applied to the
normalized depth. A negative gap reverses near/far ordering. A tiny gap
can produce extreme values. This is an exploratory diagnostic only.

In this mode the reference gap is a positive display-only scale (median
of per-episode medians of nonzero absolute gaps, or 1 if all are zero);
it never gates normalization. The minimum-gap ratio is ignored.
The summary records the mode and negative/zero gap counts per arm and
episode. The gap plot shows zero rather than a minimum-gap threshold.
Existing strict behavior is the default. Existing point YAMLs and raw
depth caches can be reused. Use a new output directory for each run.

## 3. Read outputs

- intra_episode/: A1 raw and normalized point traces, temporal and spatial deltas.
- inter_episode/: A2 across-episode overlays, one figure per anchor/check.
- spatial_delta/: pairwise point differences and temporal changes.
- probe_comparison/: A3 probe traces and matched elapsed-time RGB/raw/normalized
  full-map previews. By default first 3 analysis episodes at start/mid/end.
  --preview-episodes and --probe-times select other comparisons;
  --no-previews skips RGB decoding/montages. Same pixel/time does not guarantee
  the same physical scene point.
- anchor_validity/: signed gap, threshold, applied scale and shift, per-frame
  CSV with invalid reasons, and gaps in invalid normalized curves.
- point_depth.csv, spatial_delta/pairs.csv: numerical raw and normalized values.
- summary.json: selected pair, reference gap, overlap, per-arm/per-episode
  invalid rate and longest consecutive invalid run.

Raw absolute depths and normalized absolute depths have different units.
Delta plots compare raw differences divided by a fixed reference gap with
normalized differences in anchor units on shared axes. Absolute plots use
separate scales. Raw curves include invalid frames; normalized curves omit
them, so apparent stability with low valid coverage is not evidence of
success. Frame-zero temporal deltas remain undefined if frame zero is invalid.
The previews use fixed color limits across compared episodes separately
for raw and normalized values; colors across representations are not
numerically equivalent. Fitting anchors are 0 and 1 by construction:
evaluate independent check points and probe behavior, plus invalid rates.
Select a different pair if gaps reverse/collapse frequently. No invalid
frame imputation or production integration in this version.

## 4. Tests

```bash
python -m pytest experiments/geometry_flow/normalization/test_dual_anchor.py -v
```

Synthetic tests cover positive affine invariance, negative/>1 preservation,
invalid gaps, episode-balanced guard reference, manual pair and patch
validation, and plot generation. Actual cached data and GUI still require
local validation.
