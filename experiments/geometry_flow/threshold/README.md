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

## Task 2 — fit independent FCP thresholds

    python -m experiments.geometry_flow.threshold.fit_threshold \
      --nll-dir outputs/geometry_flow/threshold/nll_run_01 \
      --output outputs/geometry_flow/threshold/thresholds_01.json

Defaults: alpha=.1, min_reference=2, scale_floor=1e-6. Reference statistics
are computed independently for each arm at each actual env_step. The
supported domain is the contiguous prefix with >= min_reference reference
episodes, selected using only reference data. Each calibration episode
contributes its maximum standardized NLL excess within that domain.
The finite-sample rank is ceil((n+1)*(1-alpha)); reject an unavailable rank
instead of silently clipping it. With ten episodes and alpha=.1 this is the
maximum residual (per-arm marginal coverage at least 10/11 under exchangeability,
on supported ready samples only). No smoothing, padding, interpolation, or
failure labels in fitting. If calibration has unsupported steps, the artifact
reports them explicitly. Coverage of whole future rollout is NOT established,
especially across expert-to-policy distribution shift or outside support.
Independent arms do not provide the same joint coverage guarantee.
Choose min_reference/scale_floor before calibration; avoid tuning these on
the same ten episodes. More independent success episodes are preferable.

Output JSON includes per-step mean, sample std, scale, threshold, reference
sample count, q per arm, calibration scores, empirical supported coverage,
support and checkpoint SHA256 fingerprints. Use a new output filename.

## Task 3 — offline visualization and evaluation

    python -m experiments.geometry_flow.threshold.evaluate \
      --nll-dir outputs/geometry_flow/threshold/nll_run_01 \
      --threshold outputs/geometry_flow/threshold/thresholds_01.json \
      --output outputs/geometry_flow/threshold/plots_01

Optionally append --rollout-dir /path/to/existing/shadow_run to assess
independent rollout logs. Existing Geometry Flow eval logs are supported,
but older logs lack checkpoint hashes; they are marked unverified, and
the caller must confirm the same model was used. The new entry point below
records hashes. Optional --annotations /path/to/labels.csv accepts columns
episode_id,failure_step,failure_arm (left/right/both), one first local
failure label per episode. Delay is measured from that onset to the first
same-arm (either annotated arm for both) supported alarm at or after onset;
pre-onset alarms are reported separately. No annotation is not a negative
label. Final task success is not proof of local normality. A stop-on-OOD
rollout is censored and excluded from the descriptive shadow summary.
No unsupported or unobserved episode is counted as covered.

Outputs: reference_calibration.png, summary.json, and optional rollout_overlay.png
and per-episode plots/decision CSVs. Plots use raw NLL and actual env steps.

## Task 4 — independent runtime entry point

    python -m experiments.geometry_flow.threshold.rollout_eval \
      --rollout-config experiments/da3/hinge_chest_da3.yaml \
      --model-dir /path/to/trained/models \
      --threshold outputs/geometry_flow/threshold/thresholds_01.json \
      --output outputs/geometry_flow/threshold/stop_run_01 \
      --episodes 10

Use --checkpoint to override the IL checkpoint and --device if necessary.
The existing model contract, complete best/last selection, SHA256 hashes,
camera mapping, state order and timing are checked before executing.
The new rollout loop is a minimal experimental copy of the pinned
experiments.da3.rollout_da3 loop (base 6f89d6a); only the callback return and
OOD stop metadata differ. The old rollout and evaluation entry points remain
unchanged. The detector runs at the existing chunk callback, after native
policy prediction but before the first action of the proposed chunk.
Either arm's strict NLL > threshold triggers global episode stop. Equality
does not trigger. Warmup and out_of_support do not trigger; unknown is NOT
normal. No debounce or persistence. This is an experimental simulation
episode termination, not a physical robot safety stop.

Use --shadow to collect uncensored test trajectories with the same threshold
and without intervention. Use distinct output paths and matching seeds for
shadow/stop comparisons. --live-view and --record-video reuse existing viewer
and recording transport (including existing GUI/EGL requirements). Live text
shows current NLL, per-arm threshold and status; synchronized videos retain
the original NLL panel, and thresholds/decisions are saved in chunk CSVs.
The episode summary logs stop_reason=ood, ood_stopped, ood_step and ood_arms.
Native success and terminated/truncated retain their existing meanings;
an OOD stop after first success during grace steps may still have success=true.

## Feature integration tests

    python -m pytest tests/test_geometry_flow_threshold_extraction.py \
      experiments/geometry_flow/threshold/test_fit_threshold.py \
      experiments/geometry_flow/threshold/test_decision.py \
      experiments/geometry_flow/threshold/test_rollout_stop.py -v

Then run the four commands in order with actual data and checkpoint paths.
Review supported-time coverage and independent successful/failed shadow
rollouts before interpreting results. Actual DA3, Flow, GPU, simulator,
viewer and video execution require the installed ARBiM environment.

## Maximum Envelope — preferred empirical threshold experiment

Use the existing Task 1 NLL output; no re-extraction or retraining is needed.

    python -m experiments.geometry_flow.threshold.fit_envelope \
      --nll-dir outputs/experiments/geometry_flow/threshold/nll_run_01 \
      --output outputs/experiments/geometry_flow/threshold/thresholds_envelope.json

For each arm and env_step, the threshold is the maximum NLL of the successful
calibration episodes that actually have a ready score at that step.
Reference curves are not used to fit the envelope. No mean, std, conformal
quantile, margin, smoothing, interpolation or padding. Each supported step
records calibration_count and the per-arm max_episode_id. The support ends
at the longest calibration trajectory's final ready sample. Even a tail
supported by only one trajectory is retained and explicitly counted.
A new episode beyond this support is out_of_support, not normal and not OOD.

Empirical coverage of the input calibration curves is 100% per arm by
construction. This is not a confidence interval or a guaranteed coverage
rate for independent future successes. Sparse tails and clock misalignment
can cause false alarms. Use independent success and failure shadow rollouts
to evaluate detection. Keep the FCP artifact as a separate baseline.

The same evaluate and rollout_eval commands work with this JSON by passing
--threshold outputs/experiments/geometry_flow/threshold/thresholds_envelope.json
and a fresh --output directory. Stop mode still uses strict NLL > threshold,
at the first crossing on either arm. Use --shadow for full trajectories.

    python -m pytest experiments/geometry_flow/threshold/test_fit_envelope.py -v

## Manual NLL limits in the original Geometry Flow eval

No calibration JSON or history bank is needed. Use the existing eval entry point:

    python -m experiments.geometry_flow.eval \
      --rollout-config experiments/da3/hinge_chest_da3.yaml \
      --model-dir /path/to/flow/models \
      --checkpoint /path/to/policy/last.ckpt \
      --output /path/to/new_manual_run \
      --left-nll-limit 800 --right-nll-limit 750 \
      --nll-consecutive 2 --live-view --record-video

The limits above are examples, not calibrated recommendations. Either limit
can be omitted to disable that arm. Both omitted preserves the original
shadow eval behavior, CSV fields and native DA3 rollout. With either limit
enabled, the existing threshold rollout stops the episode before executing
the newly proposed chunk when the same arm exceeds its limit for the specified
number of consecutive ready NLL samples (default 1). Equality or falling
below the limit resets that arm's count; the other arm is independent.
Warmup and episode reset clear counts. Counts measure chunk samples, not
individual environment steps. No FCP, KNN, smoothing or new model training.

With manual limits enabled, the CSV records thresholds, counts, statuses and
triggering arms; run_config.json records settings. Live view reports limit
and status. A manual OOD stop has stop_reason=ood, success=false, even if
it occurs in post-success grace steps; native_success preserves the native
environment outcome. The normal no-limit route is not changed.

    python -m pytest experiments/geometry_flow/threshold/test_manual_stop.py \
      experiments/geometry_flow/threshold/test_rollout_stop.py -v
