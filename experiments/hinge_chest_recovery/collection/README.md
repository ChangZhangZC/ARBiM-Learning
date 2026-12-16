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
there is no automatic resume from earlier stage.npy files. Seeds still
advance by attempted episode index.

Progress and summary.json report attempted episodes, left OOD episodes,
recovery outcomes, saved successful/failed data, target status and stop
reason. The existing stage.npy format, video, and recovery controller are
unchanged. Data stays in memory until final save; large runs can exhaust RAM
or disk, especially if failed episodes and videos are enabled. Ctrl+C
uses the existing final-save path; forced process termination is not safe.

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
