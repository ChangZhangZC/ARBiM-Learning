# Hinge-Chest recovery collection V1

Experimental only. No changes to existing ARBiM or upstream modules.
Set a validated left NLL threshold in config.yaml and update model paths.
Run from the repository root with the existing ARBiM PYTHONPATH.

    python -m experiments.hinge_chest_recovery.collect --episodes 1
    python -m pytest experiments/hinge_chest_recovery/tests -q

The base policy stops immediately after a scheduled detector event. Only
events containing left OOD enter recovery; no base-policy resumption.
The oracle holds the last right command and uses read-only object pose,
RCS FK/IK, discrete waypoint collision screening on scratch MjData,
and live contact/hold checks. No live qpos writes or reset at takeover.
Control is explicitly synchronous for the entire collection run;
the resolved config records this override. This may change timing relative
to original eval. Native GUI is controlled by env.headless; Geometry Flow
overlay and video are not implemented here. Original eval YAML is copied.

Output: one stage.npy containing a list of episodes with T+1 HWC uint8
observations and T 16D actions, plus metadata and transition labels.
Only completed attempts are saved (including failed ones by default).
No duplicate next-frame storage. All episodes are buffered in RAM; run
small batches. Ctrl+C saves completed episodes; forced kill cannot.
Load only trusted local files with np.load(path, allow_pickle=True).item().

Calibration required: object-relative TCP rotation/offset, joint naming,
collision tolerance and grasp/return thresholds. Collision screening is
discrete, not swept-volume planning; scratch gripper/right configurations
are approximations. Existing held-object cases are labeled already_grasped,
not positive examples. No guaranteed grasp success or runtime validation.
Simulation only, never hardware. No LeRobot conversion, training or routing.
