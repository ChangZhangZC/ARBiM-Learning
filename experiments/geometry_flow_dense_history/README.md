# Frame-sampled Geometry Flow (isolated from V1)

Base: feature/geometry-flow-v1 at 793e580014d182cf9e96016336e67a9f14698d33. V1 sources and policy inference are not modified. Both arms still use the complete measured bimanual joint state as context; this is not commanded action history.

## Configuration

```yaml
temporal:
  window_size: 8
  sampling_stride: 1
  use_geometry_history: true
  window_stride: 1
  rollout_frequency: 30
```

The default samples steps 0,1,...,7; first score at step 7, spanning 7/30 s. For stride k and T frames the first score is at (T-1)*k, and both modalities share the same indices. Training uses the V1 sliding anchors and exact expert FPS conversion. If expert FPS differs from rollout FPS, stride 1 means one rollout interval, not necessarily one raw expert frame; unsupported fractional intervals are rejected. No padding or cross-episode history.

- true: original joint density of T geometry feature vectors conditioned on T joint states, independently for each wrist.
- false: only current geometry feature is the Flow target; still condition on T joint states. Earlier geometry samples are not inputs to the density. Geometry itself cannot be disabled without redefining this detector.
- DA3, ROI, frozen ResNet18, PCA, standardizers, nflows, optimizer and independent arm training/validation semantics are reused. Existing all-frame feature/depth caches are read-only; no regeneration is needed if preprocessing/split matches.

## Run

Copy config.yaml to a separate run config if desired; set data.feature_root, data.val_ratio and encoder.roi to match the existing feature cache. Change training.output for each run (non-overwriting).

```bash
python -m pytest tests/test_geometry_flow_dense_history.py
python -m experiments.geometry_flow_dense_history.train --config experiments/geometry_flow_dense_history/config.yaml
python -m experiments.geometry_flow_dense_history.eval --model-dir outputs/geometry_flow_dense_history/models --output outputs/geometry_flow_dense_history/eval_01 --episodes 1
```

Use --live-view or --record-video as with V1. The monitor receives reset and every environment observation via on_frame, including terminal observations. Only steps divisible by sampling_stride are encoded/scored. The policy retains its configured execute_steps (default 16), original observations and action history. No recovery or intervention. Telemetry uses sample_index instead of chunk_index. Recording is frame-aligned; when stride > 1, scores and depth are held until the next monitor sample.

The dense model contract records the history flag and stride and rejects V1 checkpoints. Retrain for every changed window_size/stride/history flag; recalibrate thresholds separately. Existing calibration script can read the episode CSV (ready, left_nll, right_nll) if desired, but do not reuse V1 thresholds. For stride=1, DA3 runs at every environment observation, about 16x the original chunk-based cadence; simulated execution can be slower, and dense raw depth/video can require significant storage. This experiment does not promise real-time throughput.

To compare history variants, hold the expert cache/split, policy checkpoint, seeds and rollout settings fixed. Use failure labels and detection metrics rather than comparing raw NLL across different target dimensions.
