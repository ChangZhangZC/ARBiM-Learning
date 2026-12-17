# Hinge-Chest recovery experiments

One isolated feature branch, three stages. No edits to mature ARBiM,
DuoBench, RCS, RL-100, LeRobot or other experiment directories.

## Layout

- collection/: Geometry Flow-triggered oracle recovery and stage.npy recorder
- training/: stage-to-LeRobot exporter, native DP-2D training launcher/config
- evaluation/: checkpoint-backed left/right routing and closed-loop evaluation

Run all commands from repository root with the usual ARBiM PYTHONPATH.
All commands are simulation-only; never run this code on hardware.

## 1. Collection (test first)

Edit collection/config.yaml: set the base policy checkpoint, Flow model
directory and validated NLL thresholds. Default thresholds are null and
collection refuses to start without the left threshold.

    python -m pytest experiments/hinge_chest_recovery/collection/tests -q
    python -m experiments.hinge_chest_recovery.collection.collect --episodes 1

The base policy stops immediately after a scheduled detector event. Only
events containing left OOD enter recovery; no base-policy resumption.
The oracle holds the last right command and uses read-only object pose,
RCS FK/IK, discrete waypoint collision screening on scratch MjData,
and live contact/hold checks. No live qpos writes or reset at takeover.
Synchronous control is required for the entire collection run (recorded in
resolved config); this can change timing relative to original eval.
Native GUI via env.headless; no Flow feature overlay. Set
`recovery.output.record_video: true` to save one three-camera MP4 per episode
under `videos/episode_XXXXXX.mp4`, including normal execution, OOD and recovery.
Video frames are streamed at env.frequency, with phase, step, stage and last
NLL sample annotated. Failed attempts are recorded even if save_failed is false.
No changes to the stage.npy contract; video is diagnostic and disabled by default.

Output: one stage.npy per run with T+1 HWC uint8 observations (three cameras,
16D state) and T 16D commands, metadata and transition labels.
Only completed attempts saved, including failures by default. No duplicate
next-frame storage. All episodes buffered in RAM: run small batches.
Ctrl+C saves completed episodes; forced kill cannot.
Only load trusted local NPY files (pickle-backed dictionaries).

Calibrate object-relative TCP orientation/offset, joint naming, collision
tolerances and grasp/return thresholds before batch collection.
Collision screening is discrete, not swept-volume planning; scratch
gripper/right configurations are approximations. Already-grasped OOD is
recorded as already_grasped, not a positive example.

## 2. Train left recovery model

After verifying several successful collection episodes:

    python -m pytest experiments/hinge_chest_recovery/training/tests -q
    python -m experiments.hinge_chest_recovery.training.dataset --stage outputs/recovery/hinge_chest/run_*/stage.npy

Use explicit paths if the wildcard includes unwanted runs. Output dataset:
outputs/recovery/hinge_chest/lerobot_left. Export uses only successful
recovery episodes with sufficient actions, validates anchor/state alignment,
right hold, FPS and RGB shapes. It stores all three RGB streams once as
LeRobot videos (or --images for debugging); the original stage is untouched.
It exports exactly T aligned state/action rows; the terminal observation
remains in stage.npy, not an artificial extra supervised action.
Left action is 7 absolute joint targets (radians) + gripper, not Cartesian pose.
The exporter produces one dataset with four interchangeable numeric fields:

    observation.state_left           8D
    observation.state_both          16D
    observation.state_left_anchor   15D
    observation.state_both_anchor   23D

Anchor is the measured left 7D joint position at takeover, repeated as
conditioning, not simulator privileged information. Default state is
left_anchor; default cameras head + left_wrist. Include/exclude right
state and any RGB camera independently. Use the same dataset and episode
split seed for ablation. Avoid overlapping collection seeds across train/test
runs; the native holdout splits episodes, not seed groups.

Edit training/config.yaml or use flags:

    python -m experiments.hinge_chest_recovery.training.train --stop-after 2
    python -m experiments.hinge_chest_recovery.training.train
    python -m experiments.hinge_chest_recovery.training.train --state observation.state_left --cameras observation.images.left_wrist
    python -m experiments.hinge_chest_recovery.training.train --state observation.state_both_anchor --cameras observation.images.head observation.images.left_wrist observation.images.right_wrist

At least two successful episodes needed for default validation; for a
one-episode smoke set dataset.val_ratio: 0. The small DP-2D preset uses
UNet [128,256,512], diffusion embed 128, native ResNet18, observation
window 2, horizon 5, predicted action window 4. Native builder, trainer,
loss, optimizer, scheduler, EMA, normalizer, checkpoints remain untouched.
Recon/VIB retained and configurable using the existing YAML switches.
The actual parameter count depends on camera count and encoder options;
no measured runtime/parameter count yet. Resume with --resume RUN_DIR
or --resume RUN_DIR/checkpoints/last.ckpt (input changes not allowed).
Use a raw best.ckpt or raw/EMA last.ckpt in evaluation. Output is under
outputs/recovery/hinge_chest/train.

## 3. Learned routing evaluation

Set evaluation/config.yaml base checkpoint, validated Flow thresholds,
and routing.policies.recovery_left.checkpoint_path, or pass:

    python -m pytest experiments/hinge_chest_recovery/evaluation/tests -q
    python -m experiments.hinge_chest_recovery.evaluation.evaluate --episodes 1 --left-checkpoint /path/to/best.ckpt

Normal: the unchanged mature monitored rollout runs the native base 16D
policy. On OOD it stops at the native chunk boundary; detection and stop steps
are recorded separately. After a five-second wall-clock pause (no simulation
steps), left OOD routes to recovery_left 8D + right hold (last command, not
zero). Both OOD uses the same route by default; right-only OOD aborts.
Each route declares left/right source: hold, base, or matching named 8D
recovery checkpoint. Right routing is disabled by default; right training is
not provided. Input dimensions/cameras/normalizer come from the checkpoint.
No privileged object pose as model input or switching criterion.

The completion gate requires departure from the anchor, return within
tolerance, closed-gripper observation, and consecutive stable steps.
This is a proxy, not proof of grasp. Alternative: fixed_steps.
This diagnostic evaluates one takeover and then ends; set
resume_base_policy: false (true is rejected). max_env_steps includes
recovery; max_recovery_steps is per attempt. The optional read-only
oracle_metrics records grasp contact, object position and door angle;
these labels do not drive control. Summary distinguishes native Base
result, gate completion, oracle grasp held and native task success.
Evaluation reuses the mature Flow overlay and video recorder when enabled
and writes a per-episode trace.json even on an interrupted Python rollout.
See evaluation/README.md for the A/B shadow configuration and trace details.

## Test status

Mock tests cover immediate stop, T+1/T recording, state projections,
dataset validation, 8D command routing, departure/return gate, and
native-boundary takeover/hold and shadow success accounting. They must be executed in the local ARBiM checkout.
No simulator/training run was performed in the remote editing environment.
Check RCS API/calibration, LeRobot video export, GPU training and learned
rollout sequentially before claiming success. No merge to dev.
