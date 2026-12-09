# Motion Control Sandbox (V1)

Independent simulation experiment. First scene: DuoBench Hinge-Chest.
No policy, checkpoint, detector, online RL, or external planner is required.
The existing ARBiM DuoBench joint-space adapter is reused unchanged.

## Start

From repository root in the existing ARBiM environment (with RCS and DuoBench installed):

```bash
python -m experiments.motion_control.sandbox --headless --smoke
python -m experiments.motion_control.sandbox
```

The first command checks actual RCS FK/TCP agreement, inverse kinematics on
the current TCP, and one native environment step. It is not a manipulation
benchmark. The second opens the native GUI and a terminal command prompt.
Simulation advances during commands, not continuously while input is idle.
Use the existing project's EGL/GUI environment setup as required.

```text
arm left
pose
joints
fk
ik
move z 0.01
rotate yaw 2
gripper open
hold 5
save point_a
record start
move x 0.005
record stop
load point_a
status
quit
```

World-frame TCP position in meters, rotation commands in degrees (world axes);
joint input in radians. `goto x y z roll pitch yaw` accepts absolute world TCP
pose. `joint q1 ... q7` accepts absolute joint targets. `ik` checks the current
TCP without commanding a motion. Every movement sends joint targets to the
existing 16D absolute-action interface (left 7 joints + gripper, then right).
The untouched arm receives its last commanded joint/gripper target. It may
still move under physical interactions; holding a joint target is not a force
or contact guarantee. `hold` advances simulation using both last commands.
Commands stop on native termination/truncation. Reset only when requested.

RCS provides FK/IK with its configured TCP offset and transforms between
robot and world frames. Cartesian paths interpolate poses and pre-solve each
waypoint using the previous joint solution as seed. Joint limits, residuals
and per-waypoint joint jumps are checked before execution. Joint-space
motions use bounded interpolation. A rejected Cartesian command sends no
actions. V1 is **not collision-aware**, not a time-optimal planner, and does
not verify tracking at every intermediate pose. Use small increments; do not
use on physical hardware. OMPL/cuRobo are deliberately not dependencies.

`save NAME` stores measured joint positions, last gripper commands, and
world TCP poses for both arms in the configured JSON file; `load NAME`
executes a joint-interpolated path to that configuration. These are absolute
scene waypoints, not object-relative skills or simulator snapshots.
Existing names are protected from overwrite. Reset does not delete waypoints.

`record start` creates a new timestamped directory. Every subsequent executed
step saves one compressed NPZ with copied pre-action observation, exact
16D command sent to the adapter, post-action observation, reward, stage,
success, termination/truncation, and environment step index. Both observations
include three synchronized RGB cameras and 16D state; images are HWC uint8 at
the configured dataset resolution. Gripper state is binarized through the
existing adapter; action is a command, not a measured state. Recording
is synchronous (compression may reduce effective wall-clock frequency).
No idle-time samples are written. `record stop` writes a count summary;
reset is blocked while recording. These files are sandbox transitions,
not directly a LeRobot dataset. No policy data converter is added in V1.

## Local validation

```bash
python -m pytest tests/test_motion_control_sandbox.py -q
python -m experiments.motion_control.sandbox --headless --smoke
```

Then open GUI, test both arms independently with small world-axis moves,
check measured poses, test gripper hold, waypoint playback and record a
short segment. Inspect NPZ shapes and action alignment. The mock tests do not
prove simulator motion or collision safety. RCS v0.7.4 interfaces were used
as source reference; verify the installed version on the workstation.
