# Threshold Task 1 — offline NLL extraction

From repository root in the existing arbim environment. Use a completed
Geometry Flow checkpoint directory containing contract.json, preprocess.npz
and a complete best or last checkpoint pair. Best takes precedence, exactly
as in the runtime monitor.

1. Keep the original training feature cache. Do NOT rerun extract_features
   on the calibration set: that would fit a new PCA and standardizer.
2. In a separate copy of the original geometry_flow YAML, select only
   manually verified successful held-out expert episodes in data.episode_ids.
   Keep the DA3 model, camera keys and state convention unchanged. Reuse
   cached raw depths or generate missing episodes with:

       python -m experiments.geometry_flow.generate_depth --config /path/to/calibration.yaml --skip-existing

3. Extract both reference and calibration NLL curves:

       python -m experiments.geometry_flow.threshold.extract_nll \
         --model-dir /path/to/trained/models \
         --feature-root /path/to/original/features \
         --depth-root /path/to/calibration/raw_depth \
         --calibration-ids "100:110" \
         --output outputs/geometry_flow/threshold/nll_run_01 \
         --device cuda:0

   IDs and paths are examples; use your actual ten held-out episode IDs.
   Explicit YAML list syntax, e.g. "[100,102,104]", is also supported.
   All reference episodes are the checkpoint's train_ids; validation IDs
   are excluded from reference and prohibited in calibration when the
   dataset root matches. A copied/renamed dataset cannot be identified as
   overlapping from episode IDs alone: the caller must verify independence.

Output: reference/episode_XXXXXX.csv, calibration/episode_XXXXXX.csv,
summary.json (checkpoint hashes, mode, data roots, IDs, temporal contract,
per-episode sample counts). CSV contains chunk_index, env_step, expert_frame,
time_s, ready, left_nll, right_nll. Warmup NLL fields are empty. No padding,
interpolation, smoothing, threshold fitting or action intervention.

Reference features must match the checkpoint metadata and saved preprocessing
arrays exactly. Calibration uses raw DA3 depths at sampled frames, existing
frozen DepthEncoder and checkpoint PCA/standardization. No DA3 inference in
this command. The existing WindowHistory is reused; training window_stride
does not define the extraction cadence. At 30 Hz / stride 16 / window 8,
the first ready score is step 112. Expert FPS conversion must be exact;
each episode begins at step zero. Expert recording end semantics can differ
from rollout termination; the last sampled expert frame is retained if on
the chunk grid. Too-short episodes are rejected rather than silently dropped.
Use a fresh output directory; failures clean temporary output.

Reference features were originally encoded in batches; calibration is
encoded one frame at a time to match the live monitor. Small floating-point
differences are possible. Expert-to-policy distribution shift remains a
separate validation question. No coverage or failure-detection guarantee
is made by this extraction task.

Tests:

    python -m pytest tests/test_geometry_flow_threshold_extraction.py -v

Synthetic tests do not substitute for a real checkpoint/cache GPU run.
