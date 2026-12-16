# Collection: successful trajectory target

From the repository root:

    python -m experiments.hinge_chest_recovery.collection.collect --config experiments/hinge_chest_recovery/collection/config_use.yaml --episodes 300 --target-success 50

`--episodes` is the maximum number of environment episodes, not the number
of collected trajectories. `--target-success` is optional and overrides
`recovery.dataset.target_success` (positive integer or null). A missing key
or null preserves the previous fixed-attempt mode.

The collector stops at the first of the successful saved-trajectory target
or environment episode budget. Normal task successes, skipped recoveries,
and failed recoveries never count toward the target; failed data can still
be stored using save_failed. The target requires save_successful: true
and is incompatible with approach_only. Every run starts a fresh count;
there is no automatic resume from earlier runs. Seeds still
advance by attempted episode index.

Progress and summary.json report attempted episodes, left OOD episodes,
recovery outcomes, saved successful/failed data, target status and stop
reason. Each accepted recovery is immediately written atomically as a
permanent one-episode V1 stage file in the run's staging/ directory.
Progress counts committed files and summary.json is updated after each
completed attempt. Only the active recovery's RGB frames and small progress
metadata are retained during collection.

Normal exit or Ctrl+C leaves all completed NPY files in staging/; there
is no aggregate stage.npy, no final merge and no deletion of committed data.
A recovery interrupted before its file is committed is not accepted.
Existing YAML dataset.filename is accepted for backward compatibility but
does not control the per-episode filenames.

The original training exporter accepts multiple V1 stage files directly.
For a completed or stopped run, pass the shell-expanded file list:

    python -m experiments.hinge_chest_recovery.training.dataset --stage outputs/recovery/hinge_chest/run_.../staging/episode_*.npy --output outputs/recovery/hinge_chest/lerobot_left

The exporter filters unsuccessful recovery episodes and validates FPS,
camera shapes and action/state contracts. Older aggregate stage.npy files
remain supported by the same exporter; do not pass overlapping sources.
Use only trusted local NPY files (pickle-backed). If an old synchronous
run and a fixed-rate run have the same nominal FPS, that alone does not
establish compatible physical time intervals.

    python -m pytest experiments/hinge_chest_recovery/collection/tests/test_budget.py -q

## Control-mode parity with Geometry Flow Eval

Use `env.async_control: true` and the same frequency, camera settings,
checkpoint, model directory, seed, action chunk length and NLL settings as
the original Eval. The collector no longer forces synchronous control;
explicit false is honored but warned about. RCS synchronous mode can emit
`Max convergence steps reached!` from its simulation convergence loop.
Both base and recovery use the selected environment control mode; there is
no hidden mode switch at OOD. Immediate left-inclusive takeover still
stops submitting base actions before the next environment step.

Startup logs show [CONTROL], [FLOW], [OOD] and [BASE]. Every complete
Geometry Flow detection window emits [DETECT], including normal NLLs.
To compare with Eval, use matching configurations and retain stdout (tee).
The intentional differences remain: right-only OOD is ignored during
left collection, and takeover is immediate rather than chunk-boundary.
Async execution may change recovery tracking, grasp settling and return
errors compared with earlier synchronous demos. Revalidate those before
large-scale collection; do not mix timing regimes without accounting for
physical time per step. No IK tolerances or recovery paths are changed.
