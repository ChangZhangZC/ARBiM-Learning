# History-Conditioned Maximum Envelope

Independent experiment. Original Geometry Flow, time envelope, FCP,
training and policy/rollout source files are unchanged. The current
normalized full bimanual joint history is exactly the Flow condition.
Environment step only identifies the window and orders plots; it is not
a distance feature or a threshold lookup key.

## 1. Build calibration bank (CPU, no new model inference)

Use the existing Task 1 NLL CSVs and the same raw calibration joint cache.
The model directory must contain the exact checkpoint used for extraction.

    python -m experiments.geometry_flow.threshold.history_conditioned.build_history_bank \
      --nll-dir outputs/experiments/geometry_flow/threshold/nll_run_01 \
      --model-dir outputs/experiments/geometry_flow/models \
      --depth-root outputs/experiments/geometry_flow/expert_depth_10bags_threshold \
      --output outputs/experiments/geometry_flow/threshold/history_bank_01.npz

Adjust paths to your real model and NLL extraction. A changed Flow requires
a new NLL extraction and new bank. The builder verifies model fingerprints,
episode metadata, exact expert FPS conversion and CSV frame/step alignment,
reconstructs [N,T,state_dim] histories using the saved joint normalization,
and stores NLL pairs, episode IDs, steps, radius, and provenance. It records
source CSV/state hashes at build time. Older extraction manifests do not
contain original joint-cache hashes, so the caller must ensure those
source arrays have not changed since scoring.

## 2. Retrieval and support

RMS Euclidean distance on the normalized full joint history. Find the
nearest window independently in each successful episode (retain exact
distance ties). Include all those neighbors within the radius. Require
at least two distinct episodes by default; use the per-arm maximum NLL
over that shared neighbor set. No mean/std of NLL, margin, smoothing,
time alignment or failure labels. Joint normalization is unchanged from
Flow preprocessing; it is not an NLL statistical model.

Default radius is the largest second-nearest other-episode distance over
all bank windows, making it an empirical support radius. --min-neighbors
changes the required number of distinct episodes; --radius sets a fixed
normalized RMS distance instead. At least min_neighbors+2 bank episodes
are required for the auto-radius leave-one-out protocol. A broad radius
may select dissimilar windows; a narrow one may increase unknowns.
The automatic radius is not an optimized hyperparameter or confidence
guarantee. With auto radius, self-inclusive bank evaluation covers all
bank windows by construction, including exact ties. This is not evidence
of generalization.

## 3. Evaluate (CPU)

    python -m experiments.geometry_flow.threshold.history_conditioned.evaluate \
      --bank outputs/experiments/geometry_flow/threshold/history_bank_01.npz \
      --output outputs/experiments/geometry_flow/threshold/history_eval_01

Each calibration episode is evaluated both against the full bank and
against a bank with the entire query episode removed. Automatic radius
is refit on the remaining episodes in each fold. Outputs: separate
in_sample/ and leave_one_episode_out/ per-episode PNGs, CSVs with matched
episode IDs, steps, distances, per-arm thresholds/status, and summary.json
with support fraction, first alarm, per-arm violations, and fully
supported/covered episode counts. Unknown is not counted as covered.

Optionally add --rollout-dir /path/to/shadow_run. New rollout logs contain
normalized history NPZs; original recording outputs can be reused if
episode directories contain env_steps.npy and joint_state.npy, matching
the chunk NLL CSV. Old runs without model hashes require explicit
--allow-unverified-rollout after confirming the checkpoint manually.
Optional --annotations labels.csv (episode_id,failure_step,failure_arm)
measures matching alarms at/after first labeled failure. OOD-stopped runs
are censored; use shadow mode for detector performance evaluation.

## 4. Runtime (GPU / DuoBench)

    python -m experiments.geometry_flow.threshold.history_conditioned.rollout_eval \
      --rollout-config experiments/da3/hinge_chest_da3.yaml \
      --model-dir outputs/experiments/geometry_flow/models \
      --bank outputs/experiments/geometry_flow/threshold/history_bank_01.npz \
      --output outputs/experiments/geometry_flow/threshold/history_shadow_01 \
      --episodes 10 --shadow

Remove --shadow and use a fresh output path for stop mode. Any single
strict crossing on either arm stops before executing the next chunk.
Warmup or too few neighbors means unknown/no OOD stop. Unlike time-based
envelope, late steps can still be supported if their history is similar.
The actual online threshold is recomputed from current joint history.
The existing monitor, action scheduling, viewer and recording remain
unchanged. Optional --live-view and --record-video are supported.
Chunk CSV and per-episode history_*.npz are saved even without video.

## 5. Tests

    python -m pytest experiments/geometry_flow/threshold/history_conditioned/test_history_conditioned.py -v

Check LOO support and alarms before tuning; if the same ten episodes are
used to tune radius or model, obtain independent test episodes. Expert
to policy shift, temporal speed within each window, state ambiguity
and failure localization remain empirical research questions. This is
simulation episode termination, not a physical robot safety controller.

## Manual fixed NLL limits (no history bank required)

The same experimental rollout entry point also supports manually selected
independent limits:

    python -m experiments.geometry_flow.threshold.history_conditioned.rollout_eval \
      --rollout-config experiments/da3/hinge_chest_da3.yaml \
      --model-dir /path/to/flow/models \
      --checkpoint /path/to/policy/last.ckpt \
      --output /path/to/new_manual_run \
      --left-nll-limit 800 --right-nll-limit 750 \
      --nll-consecutive 2 --live-view --record-video

Do not pass --bank in manual mode. Either limit may be omitted to disable
that arm. The example limits are not calibrated recommendations.
The default consecutive count is 1; counts are independent per arm and
reset on NLL <= limit, warmup, or a new episode. Each point is a chunk-level
NLL, not an environment step. On reaching the required count, the existing
stop hook terminates the whole episode before executing the new chunk.
With --shadow the decisions are logged without stopping.

Manual mode records limits, consecutive counts, status and OOD arms in
the chunk CSV, settings and model fingerprints in run_config.json, and
retains history NPZs for offline evaluation. A manual OOD stop is recorded
as success=false; native_success preserves the environment's original result.
No history bank or threshold fitting is performed. The existing --bank mode
and mature geometry_flow.eval entry point remain unchanged.

    python -m pytest experiments/geometry_flow/threshold/history_conditioned/test_manual_stop.py -v
