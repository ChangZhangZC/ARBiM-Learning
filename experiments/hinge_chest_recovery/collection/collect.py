"""Collect recovery-only demonstrations; no training or learned routing."""
import argparse
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import time
import yaml
import numpy as np

from .recorder import Episode
from .p0 import P0Motion, resolve_p0
from .storage import EpisodeStore, write_summary
from .rollout import run
from .budget import resolve_target, collection_stats, stop_for_budget, progress_line


def reset_spec(cfg):
    """Match eval RGB shapes without constructing a policy or reading tensor data."""
    size = cfg["recovery"]["dataset"].get("rgb_size", "auto")
    if size == "auto":
        import torch
        path = cfg["policy"]["checkpoint_path"]
        payload = torch.load(path, map_location="meta", weights_only=True)
        return payload["contract"]["dataset_spec"]
    if not isinstance(size, list) or len(size) != 2 or any(type(v) is not int or v < 1 for v in size):
        raise ValueError("dataset.rgb_size must be auto or [width, height]")
    from arbim.envs.duobench import RCS_NAMES
    cameras = cfg["env"]["camera_map"]
    width, height = size
    return dict(state_key="observation.state", state_dim=16, action_dim=16,
                state_shape=(16,), action_shape=(16,), state_names=RCS_NAMES,
                action_names=RCS_NAMES, camera_keys=list(cameras),
                camera_shapes={k: (3, height, width) for k in cameras})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="experiments/hinge_chest_recovery/collection/config.yaml")
    p.add_argument("--episodes", type=int, help="Maximum environment episodes")
    p.add_argument("--target-success", type=int, help="Stop after saving this many successful recoveries; overrides YAML")
    p.add_argument("--output")
    p.add_argument("--replay-right", action="store_true", help="Enable recovery.right_arm.expert_replay")
    p.add_argument("--speed", type=float, help="P0 preview speed, 0.5 for half speed, 1 for native")
    p.add_argument("--pause-seconds", type=float, help="Wall pause at grasp, lift, return or failure")
    p.add_argument("--grasp-z-mm", type=float,
                   help="TCP world Z above object body origin in mm, overrides tcp_height_offset")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    ec, rc, recovery = cfg["env"], cfg["rollout"], cfg["recovery"]
    if args.grasp_z_mm is not None:
        recovery["grasp"]["tcp_height_offset"] = args.grasp_z_mm / 1000.
    offset = recovery["grasp"]["tcp_height_offset"]
    if type(offset) not in (int, float) or not np.isfinite(offset):
        p.error("Grasp Z offset must be finite")
    print(f"[GRASP] TCP Z = object Z + {offset * 1000:g} mm", flush=True)
    direct = recovery["trigger"] == {"mode": "reset"}
    preview = recovery["output"]
    speed = args.speed if args.speed is not None else preview.get("speed", 1.)
    pause = args.pause_seconds if args.pause_seconds is not None else preview.get("pause_seconds", 0.)
    if not 0 < speed <= 1 or not np.isfinite(pause) or pause < 0:
        p.error("Require 0 < speed <= 1 and finite pause-seconds >= 0")
    preview.update(speed=speed, pause_seconds=pause)
    if not direct:
        pc, fc, ic = cfg["policy"], cfg["geometry_flow"], cfg["inference"]
        if ic["left_nll_threshold"] is None or not ic["stop_on_ood"]:
            p.error("Set a validated left_nll_threshold and stop_on_ood: true")
    n = rc["num_episodes"] if args.episodes is None else args.episodes
    if n < 1:
        p.error("episodes must be positive")
    rc["num_episodes"] = n
    try:
        target = resolve_target(args.target_success, recovery["dataset"], recovery["grasp"])
    except ValueError as exc:
        p.error(str(exc))
    recovery["dataset"]["target_success"] = target
    if target is not None and target > n:
        print(f"[COLLECTION] Warning: target {target} exceeds the maximum {n} episodes; target cannot be reached in this run", flush=True)
    if recovery["resume_base_policy"] or recovery["max_attempts"] != 1:
        p.error("V1 supports one attempt and no resumption")
    if not direct and recovery["trigger"] != {"arm": "left", "stop_mode": "immediate", "include_both_arms_ood": True}:
        p.error("V1 requires immediate left-inclusive OOD trigger")
    p0 = resolve_p0(cfg)
    if direct and (not p0 or not recovery.get("return_to_p0")):
        p.error("Reset collection requires fixed_p0 and return_to_p0: true")
    if (not p0 and recovery["anchor"] != {"mode": "current_joint_position", "keep_gripper_closed": True}) or recovery["right_arm"]["mode"] != "hold_last_action":
        p.error("Unsupported anchor or right-arm mode")
    if recovery["dataset"]["format"] != "npy":
        p.error("V1 only supports NPY recovery stages")
    replay = recovery["right_arm"].get("expert_replay") or {}
    right_actions = None
    if args.replay_right or replay.get("enabled", False):
        if not direct or not replay or not ec.get("async_control", True):
            p.error("Right replay requires reset P0, expert_replay config and async_control")
        from .right_replay import load_right_actions, replay_right
        right_actions = load_right_actions(replay, ec["frequency"])
        replay.update(enabled=True, stop_frame=len(right_actions) - 1)
        print(f"[RIGHT] episode={replay['episode_index']} frames=0..{replay['stop_frame']} "
              f"then hold {right_actions[-1].tolist()}", flush=True)
    record_video = recovery["output"].get("record_video", False)
    if type(record_video) is not bool:
        p.error("recovery.output.record_video must be boolean")
    # Preserve the same fixed-rate simulator control as Geometry Flow Eval
    # by default. Immediate takeover is already enforced by rollout.run:
    # no more base actions are submitted after the left-inclusive OOD event.
    ec.setdefault("async_control", True)
    if type(ec["async_control"]) is not bool:
        p.error("env.async_control must be boolean")
    print(f"[CONTROL] async_control={ec['async_control']} realtime={ec.get('realtime', False)} "
          f"frequency={ec['frequency']}Hz", flush=True)
    if not ec["async_control"]:
        print("[CONTROL] Warning: synchronous control waits for convergence; "
              "physical time per action may vary from the fixed-rate Eval", flush=True)
    from arbim.envs.duobench import DuoBenchAdapter, create_duobench_env
    from .privileged import Scene
    from .oracle import Oracle
    from .video import EpisodeVideo
    if direct:
        spec = reset_spec(cfg)
        print(f"[RESET] Direct P0 collection, RGB CHW={spec['camera_shapes']}", flush=True)
    else:
        from arbim.rollout.eval_geometry_flow import configure_recording_gl
        configure_recording_gl(False)
        # Keep the native simulator GUI/backend unchanged. Encoding uses existing RGB frames.
        cfg["output"]["live_view"] = False
        cfg["output"]["record_video"] = False
        from arbim.policy.inference_rl100_dp2d import (
            load_inference_policy, seed_inference, prepare_observation, predict)
        from arbim.geometry_flow.detector import GeometryMonitor
        from arbim.geometry_flow.decision import ManualNLLStop, OODEvent
        from arbim.rollout.monitoring.observation import monitor_observation, validate_monitor
        # Match the original Eval initialization order.
        decision = ManualNLLStop(ic["left_nll_threshold"], ic["right_nll_threshold"],
                                 ic.get("nll_consecutive", 1))
        monitor = GeometryMonitor(fc["model_dir"], fc["device"], cfg["da3"]["device"],
            capture=False, inference_stride=ic["inference_stride"])
        policy, spec, _ = load_inference_policy(pc["checkpoint_path"], device=pc["device"],
            weights=pc.get("weights", "raw"), n_action_steps=pc.get("n_action_steps"),
            num_inference_steps=pc.get("num_inference_steps"))
        validate_monitor(monitor, spec, ec)
        print(f"[FLOW] checkpoint={monitor.checkpoint_mode} temporal={monitor.contract['temporal']} "
              f"inference_stride={monitor.history.inference_stride}", flush=True)
        print(f"[OOD] limits={decision.limits} consecutive={decision.consecutive} "
              "stop_on_ood=True left-inclusive immediate takeover", flush=True)
        print(f"[BASE] checkpoint={pc['checkpoint_path']} model_dir={fc['model_dir']} "
              f"seed={rc.get('seed')} execute_steps={rc['execute_steps']} "
              f"deterministic={pc.get('deterministic', True)}", flush=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = Path(args.output or (Path(recovery["output"]["directory"]) /
                              recovery["output"]["run_name"].replace("{timestep}", timestamp)))
    out.mkdir(parents=True, exist_ok=False)
    (out/"config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    # Each committed NPY is a permanent, directly exportable stage.
    # The old dataset.filename setting is accepted for YAML compatibility,
    # but no aggregate file is produced.
    store = EpisodeStore(out / "staging", ec["frequency"])
    episodes, results = store.entries, []

    def persist_summary(reason):
        stats = collection_stats(results, episodes, n, target)
        write_summary(out / "summary.json", {"attempts": results, **stats,
                      "stop_reason": reason,
                      "storage_format": "per_episode_npy",
                      "staging_directory": str(store.directory.relative_to(out))})

    persist_summary("running")
    stop_reason = "max_env_episodes_reached"
    print(progress_line(collection_stats(results, episodes, n, target), direct=direct), flush=True)
    if not direct:
        seed_inference(rc.get("seed"))
    env = create_duobench_env(ec)
    adapter = None
    try:
        adapter = DuoBenchAdapter(env, spec, ec["camera_map"],
            binarize_state_gripper=ec.get("binarize_state_gripper", True),
            gripper_threshold=ec.get("gripper_threshold", .9))
        latest_score = None

        def detect(obs, step, info):
            nonlocal latest_score
            if not monitor.needs_observation(step):
                return None
            started = time.perf_counter()
            score = monitor.observe(monitor_observation(adapter.last_raw_observation,
                                    spec, ec["camera_map"]), step)
            ms = (time.perf_counter() - started) * 1000
            if score is None:
                return None
            latest_score = (step, score.get("left_nll"), score.get("right_nll"))
            arms = tuple(decision.update(score)["ood_arms"])
            # Same detection-tick log as the original Eval, including normal NLLs.
            print(f"[DETECT] ep={ep} step={step} L={score['left_nll']:.3f} "
                  f"R={score['right_nll']:.3f} arms={arms} {ms:.1f}ms", flush=True)
            if arms:
                print(f"[OOD] step={step} arms={arms} L={score['left_nll']:.3f} R={score['right_nll']:.3f}", flush=True)
                if "left" not in arms:
                    print("[OOD] right-only ignored by left recovery collector", flush=True)
                    return None
                return OODEvent(step, arms, score["left_nll"], score["right_nll"])
            return None

        def predict_chunk(window):
            prepared = prepare_observation(window, spec, policy.n_obs_steps,
                                           device=next(policy.parameters()).device)
            return predict(policy, prepared, deterministic=pc.get("deterministic", True)
                           )["action"][0].detach().cpu().numpy()

        for ep in range(n):
            seed = None if rc.get("seed") is None else rc["seed"]+ep
            if not direct:
                monitor.reset()
                decision.reset()
            latest_score = None
            path = out / "videos" / f"episode_{ep:06d}.mp4"
            with (EpisodeVideo(path, ec["frequency"], direct=direct) if record_video else nullcontext()) as video:
                def base_frame(step, info, event):
                    phase = "OOD STOP: " + ",".join(event.arms) if event is not None else "BASE POLICY"
                    video.frame(adapter.last_raw_observation, step, info.get("stage", "?"), phase, latest_score)

                if direct:
                    obs, info = adapter.reset(seed=seed)
                    last = np.asarray(obs[spec["state_key"]], np.float32).copy()
                    ctx = {"reason": "reset", "step": 0, "observation": obs, "last_action": last}
                    if video:
                        video.frame(adapter.last_raw_observation, 0, info.get("stage", "?"), "RESET")
                    if right_actions is not None:
                        replay_right(adapter, ctx, right_actions, video)
                else:
                    ctx = run(adapter, policy, spec, cfg, seed, detect, predict_chunk,
                              on_frame=base_frame if video else None)
                status = {"episode_index": ep, "reason": ctx["reason"], "step": ctx["step"], "saved": False}
                if ctx["reason"] == "ood":
                    status["ood_arms"] = list(ctx["event"].arms)
                if right_actions is not None:
                    status["expert_replay"] = dict(replay)
                if ctx["reason"] == "reset" or ("left" in status.get("ood_arms", ()) and ctx["last_action"] is not None):
                    obs, last = ctx["observation"], ctx["last_action"]
                    scene = Scene(adapter, recovery)
                    metadata = {"episode_index": ep, "seed": seed, "trigger": ctx["reason"],
                                "anchor_left_joints": obs[spec["state_key"]][:7].copy(),
                                "right_hold_action": last[8:].copy(), "object_pose_start": scene.object_pose()}
                    if right_actions is not None:
                        status["expert_replay"]["door_angle_rad"] = scene.door_angle()
                        metadata["expert_replay"] = status["expert_replay"]
                    if not direct:
                        event = ctx["event"]
                        metadata.update(detection_step=event.env_step, stop_step=ctx["step"],
                                        ood_arms=list(event.arms), left_nll=float(event.left_nll),
                                        right_nll=float(event.right_nll))
                    motion = P0Motion if p0 else Oracle
                    record = None if p0 else Episode(obs, metadata)
                    # Pace the preview only. Never insert repeated training frames.
                    period = 1. / (ec["frequency"] * speed) if p0 and speed < 1 else 0.
                    previous = time.monotonic()

                    def on_motion_step(k, info):
                        nonlocal previous
                        if video:
                            video.frame(adapter.last_raw_observation, ctx["step"] + k,
                                        info.get("stage", "?"), "RECOVERY_LEFT " + oracle.phase, latest_score)
                        if period:
                            delay = previous + period - time.monotonic()
                            if delay > 0:
                                time.sleep(delay)
                            previous = time.monotonic()

                    oracle = motion(adapter, scene, recovery, obs, last, record,
                                    on_step=on_motion_step if video or period else None)
                    result = oracle.collect(metadata) if p0 else oracle.recover()
                    if p0:
                        record = oracle.record
                        status["handover_steps"] = oracle.steps if record is None else record.metadata["handover_steps"]
                    status.update(recovery_success=result["recovery_success"],
                                  failure_reason=result["failure_reason"], recovery_steps=oracle.steps - status.get("handover_steps", 0),
                                  failure_phase=result["failure_phase"],
                                  planning_attempts=result["planning_attempts"],
                                  selected_grasp=result["selected_grasp"])
                    if p0:
                        status["checkpoints"] = result["checkpoints"]
                    save = recovery["dataset"]["save_successful" if result["recovery_success"] else "save_failed"]
                    if save and not oracle.diagnostic_only and (not p0 or result["recovery_success"]):
                        store.append(record.finish(result))
                        status["saved"] = True
                    # Release full RGB frame buffers; only counts stay in memory.
                    del oracle, record
                if video:
                    status["video"] = str(video.path.relative_to(out))
                    video.finish(status.get("failure_reason") or
                                 ("RECOVERY SUCCESS" if status.get("recovery_success") else status["reason"]))
                results.append(status)
                print(f"[RECOVERY] {status}", flush=True)
            stats = collection_stats(results, episodes, n, target)
            print(progress_line(stats, direct=direct), flush=True)
            persist_summary("running")
            reason = stop_for_budget(stats)
            if reason is not None:
                stop_reason = reason
                break
    except KeyboardInterrupt:
        stop_reason = "interrupted"
        print("Interrupted; saving completed episodes", flush=True)
    except Exception:
        stop_reason = "error"
        raise
    finally:
        try:
            # Preserve committed episodes even if interrupted between the
            # part rename and the in-memory progress update.
            store.refresh()
            persist_summary(stop_reason)
            print(f"[SAVE] episodes={len(episodes)} directory={store.directory}", flush=True)
            stats = collection_stats(results, episodes, n, target)
            print(f"[COLLECTION END] reason={stop_reason}", flush=True)
            print(progress_line(stats, direct=direct), flush=True)
        finally:
            env.close()
    print(f"[OUTPUT] {out}", flush=True)


if __name__ == "__main__":
    main()
