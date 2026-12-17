# Geometry Flow integration — local test guide

This is the formal CPU-memory training and monitored rollout path. Historical
experiments remain under experiments/ and use their original disk caches.
The new entry points do not import those experiments.

## Setup

Use the existing ARBiM Python 3.12 / GPU / DuoBench environment. From repo root:

```bash
git fetch origin
git switch feature/geometry-flow-integration
git pull --ff-only
git submodule update --init third_party/rl100 third_party/lerobot third_party/da3 third_party/duobench
python -m pip install -e .
export PYTHONPATH="$PWD/src:$PWD/third_party/rl100/RL-100:$PWD/third_party/lerobot/src:$PWD/third_party/da3/src:$PWD/third_party/duobench/src${PYTHONPATH:+:$PYTHONPATH}"
python -m pip install nflows==0.14 scikit-learn matplotlib
```

Keep your installed PyTorch, DA3, RCS, MuJoCo and video dependencies. Do not
recursively initialize RL-100 submodules. Run from repository root.

## 1. DA3 and ROI inspection

Set dataset_root, episode, camera, frames and a fresh output in
configs/da3/inference.yaml. Then:

```bash
python scripts/da3/inspect_lerobot.py --config configs/da3/inference.yaml
```

Copy configs/geometry_flow/train.yaml to a local run config; set data.dataset_root,
successful episode_ids, devices and output. Inspect a known successful TRAINING
episode from a graphical Ubuntu terminal:

```bash
python scripts/geometry_flow/select_roi.py --config configs/geometry_flow/train.yaml --episode 20 --frame 200 --stride 16
python scripts/geometry_flow/inspect_depth.py --config configs/geometry_flow/train.yaml --episode 20 --output outputs/geometry_flow/inspect_20 --stride 16
```

Episode/frame numbers are examples. The local ROI selector supports 1/2 for
left/right, A/D to browse, mouse drag, R reset, S print YAML, Q/Esc cancel.
Paste only the printed normalized ROI into encoder.roi. The inspection tool
writes preview videos, montage and statistics (not raw depth arrays); it computes
depth in memory. Preview stride is independent of training history.

## 2. Train Flow

```bash
python -m arbim.training.train_geometry_flow --config configs/geometry_flow/train.yaml
```

Set training.output to a NEW directory. Default history: T=8, sampling_stride=16,
window_stride=1, use_geometry_history=true, rollout_frequency=30. Select only
verified successful episodes. Episode split precedes PCA; PCA and standardizers
are fitted only on train episodes. DA3 and frozen encoder run once per training
launch; depth batches are released and projected features remain in CPU RAM.
No depth/feature cache files are persisted. Each training restart recomputes
features. To change history or ROI for repeated experiments, the original
experiments remain available.

training.epochs accepts a scalar or {left: 100, right: 200}. Each side stops
forward, backward, validation and optimizer updates at its own epoch budget.
Best saves the lowest validation NLL per side; last saves each side at its own
final epoch. val_ratio=0 requires save_checkpoint=last. Terminal shows data,
DA3/encoder progress, PCA, window count, per-arm epochs/NLL and checkpoint events.
Output: contract.json, preprocess.npz, best_left/right.pt or last_left/right.pt,
metrics.jsonl and best_val_nll.json when validation is enabled.

## 3. Plot expert NLL for manual threshold selection

```bash
python scripts/geometry_flow/plot_expert_nll.py --model-dir outputs/geometry_flow/models --calibration-ids "100:110" --inference-stride 16 --output outputs/geometry_flow/expert_nll_01.png
```

Use actual independent successful IDs; exclude checkpoint train/validation IDs.
The model contract determines reference IDs, preprocessing and temporal settings.
Optional --dataset-root must identify the same dataset, even if relocated.
Only a two-panel PNG is saved (blue reference, green held-out); no learned threshold.
The detector runs on exact sample/detection times. No interpolation/smoothing.
Do not interpret expert curves as guaranteed policy-rollout coverage.

## 4. Evaluate

Set policy.checkpoint_path and geometry_flow.model_dir in
configs/rollout/hinge_chest_flow.yaml (or override via CLI). Set manual
inference.left_nll_threshold/right_nll_threshold (null disables that side),
nll_consecutive and stop_on_ood. Thresholds are strict >, independent per side.
Keep environment frequency equal to checkpoint rollout_frequency. Set all normal
run options in YAML, including rollout.num_episodes and the output section:

```yaml
output:
  directory: outputs/eval/geometry_flow/eval_02
  live_view: true
  record_video: true
```

```bash
python -m arbim.rollout.eval_geometry_flow --config configs/rollout/hinge_chest_flow.yaml
# Optional CLI overrides for a quick shadow smoke test:
python -m arbim.rollout.eval_geometry_flow --config configs/rollout/hinge_chest_flow.yaml --output outputs/eval/geometry_flow/smoke_01 --episodes 1 --shadow --no-live-view --no-record-video
```

Explicit CLI values override YAML. Both positive and negative live/video flags
are supported. Older configs without output remain usable with --output; absent
live/video settings default to false. --shadow disables stopping even if
inference.stop_on_ood is true. Each output path must be new. Live view and
recording are independent.
Set env.headless=false for live view. Without recording, only left/right NLL PNG
are saved per episode; with recording there are exactly six files (head_rgb.mp4,
left_rgb.mp4, right_rgb.mp4, synchronized.mp4, left_nll.png, right_nll.png).
No persistent CSV, NPY, JSON, or free camera render. Live GUI uses the existing
temporary IPC packet. Linux recording selects EGL before importing simulator.
The composite shows centered head RGB and the original left/right wrist,
DA3+ROI, cropped ROI, NLL rows. Green running, amber OOD pending/shadow, red stop
with arm name. The final pending frame is flushed after the stop callback.

Temporal contract comes from checkpoint. --inference-stride overrides the
runtime cadence only; window size/history flag/sampling stride require a compatible
trained model. Defaults: policy executes 16 actions, Flow scores every 16
environment steps, first complete score at step 112. NLL events are latched at
detection and stop the next chunk before its first action, not mid-chunk.
Native success is reported separately; actual OOD stop counts as unsuccessful.
If native termination happens before the next chunk, report detection without
claiming an OOD stop. No recovery implemented. No thresholds are set by default.

## 5. Local smoke tests

```bash
python -m pytest tests/geometry_flow tests/rollout_monitoring -v
```

Test old V1 and dense-history checkpoints, independent epochs (e.g. left=1,
right=2 with last), current-only and full history, stride 8 vs execute_steps 16,
normal/shadow/low-threshold forced OOD, and all four combinations of live/video
flags. Confirm no new intermediates, six files only, last red stop frame and
matching environment step. Compare NLL and timings to original experiments
with same model, data and cadence. GPU/GUI/simulator validation is user-side;
these commands are not evidence of tests already run.

## Cross-arm context weighting (ablation)

The two conditional flows already use separate wrist geometry. Previously both
conditioned on the full standardized joint history. Set
`flow.cross_arm_weight` in a copy of the existing training YAML to 1.0
(baseline), 0.5, 0.2 or 0.0 (local-only). The opposite arm's eight standardized
state channels (seven joints and gripper) are multiplied by sqrt(weight) at
every window timestep. Local channels, visual features, flow dimensions, loss,
and checkpoint format remain unchanged. Both temporal modes share the same
transform. Non-default values require exact named RCS 16D state ordering.

Train a fresh model per weight with the same episode split, seed, temporal
settings, ROI, epochs and separate output directories. The weight is saved
in contract.json under flow and restored for all existing inference/evaluation
entry points. Old contracts without the key use 1.0. Do not edit the weight in
a trained checkpoint contract: this would change its input distribution.

Run the existing expert NLL plotting command on identical held-out successful
episodes for each model; independently recalibrate left/right thresholds with
the same protocol (e.g. a matched held-out normal false-alarm target). Run the
same seeded shadow rollouts with stopping disabled before comparing actual
stop behavior. Compare per-arm NLL, cross-arm false positives on manually
identified single-arm failures, and recall on true coupled failures. NLL
values from differently trained models need not share a scale.

Nonzero context scaling is a soft input attenuation, not a guaranteed
sensitivity constraint: the flow can learn to compensate via its weights.
Zero is an exact opposite-arm joint-context ablation, not proof of independence
from opposite-arm effects visible in the local wrist image.
