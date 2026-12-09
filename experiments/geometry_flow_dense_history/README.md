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
inference:
  inference_stride: 16
```

The default history spans 7/30 s. At deployment, the first complete scheduled detection is step 16 with history 9..16. With history stride k, T frames and detection interval d, the first score is at ceil((T-1)*k/d)*d. Both modalities share the same history indices. The inference interval does not change the training windows or checkpoint shape. Training uses the V1 sliding anchors and exact expert FPS conversion. If expert FPS differs from rollout FPS, stride 1 means one rollout interval, not necessarily one raw expert frame; unsupported fractional intervals are rejected. No padding or cross-episode history.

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

Use --live-view or --record-video as with V1. The monitor receives reset and every environment observation via on_frame, including terminal observations. Every environment step caches joint state and (when needed) wrist RGB. Only a complete window at steps divisible by inference_stride triggers DA3 + encoder + PCA + Flow. Overlapping historical features are reused; no DA3 or Flow runs during warm-up or between detection ticks. With geometry history disabled, only the current wrist RGB is processed at each detection. With history enabled, all required missing historical frames are processed individually using the existing single-image DA3 path. Any positive inference_stride is supported, even if it is not a multiple of sampling_stride. The policy retains its configured execute_steps (default 16), original observations and action history. No recovery or intervention. Telemetry uses sample_index instead of chunk_index. Recording is frame-aligned; the initial frames show no monitor sample. After each detection the current depth and scores are held until the next detection; CSV and NPY monitor samples include only complete detections with consecutive sample indices.

The dense model contract records the history flag and stride and rejects V1 checkpoints. Retrain for every changed window_size/stride/history flag; recalibrate thresholds separately. Existing calibration script can read the episode CSV (ready, left_nll, right_nll) if desired, but do not reuse V1 thresholds. Changing inference_stride does not require retraining; adjust inference.inference_stride in --config (default config.yaml in this experiment), or pass --inference-stride 8 as a runtime override. Temporal/model settings are read from contract.json, not the eval YAML. Older YAML files without an inference section default to 16. With T=8, k=1, d=16 and geometry history enabled, a complete detection processes eight images per wrist (16 single-image DA3 calls); when disabled, one per wrist (two calls). Smaller detection intervals can lead to overlapping windows; cached features avoid repeated processing. Recalibrate for the chosen detection cadence, since episode-max statistics depend on the number of detection ticks. This experiment does not promise real-time throughput.

To compare history variants, hold the expert cache/split, policy checkpoint, seeds and rollout settings fixed. Use failure labels and detection metrics rather than comparing raw NLL across different target dimensions.
