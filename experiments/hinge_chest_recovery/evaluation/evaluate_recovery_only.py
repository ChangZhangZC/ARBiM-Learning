"""Reset DuoBench, approach the taught P0 and evaluate only the left grasp-return policy."""
import argparse
from contextlib import nullcontext
from datetime import datetime
import json
from pathlib import Path

import numpy as np
import yaml

from .evaluate import TakeoverAdapter
from .evaluate_closed_loop import resolve_checkpoint
from .policies import PolicyRunner
from .router import Completion, compose
from ..collection.oracle import RecoveryFailure
from ..collection.p0 import P0Motion, resolve_p0
from ..collection.privileged import Scene
from ..collection.video import EpisodeVideo
from ..training.dataset import STATE, CAMERAS, NAMES


def policy_settings(settings):
    """Allow a checkpoint-only policy block and retain explicit overrides."""
    return {"device": "cuda:0", "weights": "raw", "deterministic": True,
            "n_action_steps": None, "num_inference_steps": None, **settings}


def adapter_spec(spec, frequency):
    """The simulator emits three cameras and both arms. PolicyRunner selects two and one."""
    if (spec["state_key"] != "observation.state_left" or spec["state_dim"] != 8
            or sorted(spec["camera_keys"]) != sorted(CAMERAS[:2])):
        raise ValueError("Expected left 8D state and head + left wrist RGB")
    if spec.get("fps") is not None and spec["fps"] != frequency:
        raise ValueError("Recovery model and simulation FPS differ")
    shapes = {k: spec["camera_shapes"][k] for k in CAMERAS[:2]}
    shapes[CAMERAS[2]] = shapes[CAMERAS[1]]
    return dict(state_key=STATE, state_shape=(16,), action_shape=(16,), state_dim=16,
                action_dim=16, state_names=NAMES, action_names=NAMES, camera_keys=CAMERAS,
                camera_shapes=shapes, fps=spec.get("fps"))


def episode(adapter, model, cfg, seed, video, trace):
    env = TakeoverAdapter(adapter, STATE)
    obs, info = env.reset(seed=seed)
    hold = np.array(obs[STATE], dtype=np.float32, copy=True)
    rec, rc = cfg["recovery"], cfg["rollout"]
    scene = Scene(env, rec)
    trace["steps"] = env.trace
    result = dict(seed=seed, reached_p0=False, success=False, policy_steps=0)

    def frame(phase):
        env.trace[-1]["phase"] = phase
        if video:
            video.frame(env.last_raw_observation, env.step_count, env.info.get("stage", "?"), phase)

    frame("RESET")
    motion = P0Motion(env, scene, rec, obs, hold, None,
                      on_step=lambda k, info: frame(motion.phase))
    try:
        obs = motion.approach()
    except RecoveryFailure as exc:
        return dict(result, reason="approach_failed", phase=motion.phase,
                    failure=str(exc), approach_steps=env.step_count)
    result.update(reached_p0=True, approach_steps=env.step_count)
    model.reset(obs)
    pose = rec["anchor"]["resolved"]
    gate = Completion({"left": np.asarray(pose["joints_rad"])},
                      dict(rc["completion"], mode="anchor"))
    route = {"left": "recovery_left", "right": "hold"}
    start_z = scene.object_pose()[0][2]
    reason = "timeout"
    while gate.steps < rc["max_policy_steps"]:
        n = min(rc["execute_steps"], rc["max_policy_steps"] - gate.steps)
        actions = compose(route, hold, {"recovery_left": model.chunk()}, n)
        for command in actions:
            obs, _, terminal, truncated, _ = env.step(command, phase="RECOVERY")
            frame("RECOVERY")
            model.observe(obs)
            done = gate.update(obs[STATE])
            if done or terminal or truncated:
                reason = "returned" if done else "native_terminal"
                break
        if reason != "timeout":
            break
    # Read privileged labels after policy execution only. They never terminate a chunk.
    obj = scene.object_pose()[0]
    distance = float(np.linalg.norm(obj - pose["tcp_xyz_m"]))
    near = distance <= rc["final_object_radius_m"]
    return dict(result, reason=reason, policy_steps=gate.steps,
                returned=bool(done), object_near_p0=near, object_distance_m=distance,
                lift_m=float(obj[2] - start_z), grasp_contact=bool(scene.grasped()),
                success=bool(done and near))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("recovery_only.yaml"))
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    if not isinstance(cfg.get("policy"), dict) or not cfg["policy"].get("checkpoint_path"):
        parser.error(f"Set policy.checkpoint_path in {args.config}")
    cfg["policy"] = policy_settings(cfg["policy"])
    print(f"[CONFIG] {args.config.resolve()} device={cfg['policy']['device']}", flush=True)
    env_cfg, policy, rc, output = (cfg[k] for k in ("env", "policy", "rollout", "output"))
    if args.episodes is not None:
        rc["num_episodes"] = args.episodes
    gate = rc["completion"]
    if (min(rc["num_episodes"], rc["execute_steps"], rc["max_policy_steps"],
            gate["stable_steps"], gate["min_steps"]) < 1
            or not 0 < gate["return_joint_tol"] < gate["departure_joint_tol"]
            or not 0 < rc["final_object_radius_m"] < float("inf")):
        parser.error("Invalid episode, step or return settings")
    resolve_checkpoint({"routing": {"policies": {"recovery_left": policy}}}, parser)
    if resolve_p0(cfg) is None:
        parser.error("A calibrated fixed P0 is required")
    from arbim.envs.duobench import DuoBenchAdapter, create_duobench_env
    from arbim.policy.inference_rl100_dp2d import load_inference_policy, seed_inference
    network, spec, _ = load_inference_policy(
        policy["checkpoint_path"], device=policy["device"], weights=policy["weights"],
        n_action_steps=policy["n_action_steps"], num_inference_steps=policy["num_inference_steps"])
    full = adapter_spec(spec, env_cfg["frequency"])
    model = PolicyRunner(network, spec, arm="left", base_spec=full,
                         deterministic=policy["deterministic"])
    seed_inference(rc["seed"])
    out = args.output or Path(output["directory"]) / datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    (out / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"[OUTPUT] {out}", flush=True)
    results = []
    env = create_duobench_env(env_cfg)
    try:
        adapter = DuoBenchAdapter(env, full, env_cfg["camera_map"],
            binarize_state_gripper=env_cfg["binarize_state_gripper"],
            gripper_threshold=env_cfg["gripper_threshold"])
        for i in range(rc["num_episodes"]):
            folder = out / f"episode_{i:06d}"
            folder.mkdir()
            context = (EpisodeVideo(folder / "recovery.mp4", env_cfg["frequency"], direct=True)
                       if output["record_video"] else nullcontext())
            trace = {}
            with context as video:
                item = episode(adapter, model, cfg, rc["seed"] + i, video, trace)
                if video:
                    video.finish("SUCCESS" if item["success"] else item["reason"])
            (folder / "trace.json").write_text(json.dumps(trace))
            results.append(item)
            ready = sum(x["reached_p0"] for x in results)
            successes = sum(x["success"] for x in results)
            summary = dict(episodes=results, completed=len(results), reached_p0=ready,
                           returned=sum(x.get("returned", False) for x in results),
                           successes=successes, success_rate=successes / len(results),
                           success_rate_from_p0=successes / ready if ready else None)
            (out / "summary.json").write_text(json.dumps(summary, indent=2))
            print(f"[EPISODE {i}] {item} successes={successes}/{len(results)}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
