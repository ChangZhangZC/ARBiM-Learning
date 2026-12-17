# Native Base rollout / single-takeover diagnostic

The Base stage calls the unchanged `arbim.rollout.monitored.run_single_episode_monitored`.
The experiment wrapper forwards every Base action as received and captures its
last observation, command and actual stop step. The first OOD is latched and
the native runner stops at the chunk boundary. Detection step and stop step
are reported separately. If the native runner finishes normally (including
a terminal/success frame with a pending alarm), no recovery is attempted.

Set `routing.resume_base_policy: false` (required for this diagnostic; true
fails explicitly rather than resetting the scene). At a native OOD stop, pause
for `routing.ood_pause_seconds` wall-clock seconds without advancing the env,
then reset only the selected policy histories and execute the configured
route. Right hold retains the last clipped Base command. The existing
completion gate and total/per-recovery budgets apply. No simulator reset or
interpolation reset is added. To resume Base later, a separately validated
non-reset continuation interface is needed.

The success field for Base-only runs follows the mature runner verbatim;
`base` contains its full result, including native_success, ood_step and stop_step.
Recovery gate completion is not task success and is not proof of grasp.

Each episode writes trace.json with absolute steps, measured state, commands
sent to the adapter, unnormalized predicted recovery chunks, composed chunks,
and optional read-only oracle snapshots during recovery. The first recovery
joint delta is also printed. Existing mature overlay and videos remain optional.

For A/B shadow tests use the same actual YAML and set
`routing.enabled: false`, `inference.stop_on_ood: false`, and
`routing.resume_base_policy: false`. Match mature CLI overrides and GPU/seed
settings. The native boundary may differ from the immediate-stop collector
when detection and action chunk ticks do not align; record both steps.

Tests: `python -m pytest experiments/hinge_chest_recovery/evaluation/tests -q`.
Real simulator, checkpoints and camera rendering require local verification.
