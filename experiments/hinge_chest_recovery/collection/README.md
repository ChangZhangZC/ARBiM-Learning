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
