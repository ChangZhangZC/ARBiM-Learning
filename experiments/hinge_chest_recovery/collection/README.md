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
unchanged. Each accepted recovery is immediately atomically written to a
single-episode V1 NPY checkpoint inside the hidden .stage.npy.parts directory
(default filename). Progress counts committed checkpoints, and summary.json
is updated after each completed attempt. Only the active recovery's RGB
frames and small progress metadata are retained during collection.

Normal exit or Ctrl+C aggregates the committed checkpoints into the original
single stage.npy and then removes the temporary parts. An interrupted or failed
aggregate leaves the committed parts intact. A recovery interrupted before
its checkpoint completes is not accepted. The aggregate still requires RAM
for all selected trajectories and enough disk for both the parts and final
file temporarily. If interrupted before the final stage exists, reconstruct
from the stopped run directory:

    python -m experiments.hinge_chest_recovery.collection.storage --run outputs/recovery/hinge_chest/run_...

Manual recovery preserves the parts and refuses to overwrite an existing
stage.npy. Alternatively, the individual parts are valid V1 stage files
and can be passed directly to the existing training exporter (do not include
both the aggregate and its parts, which would duplicate data).

    python -m pytest experiments/hinge_chest_recovery/collection/tests/test_budget.py -q
