"""Collect recovery-only demonstrations; no training or learned routing."""
import argparse
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
import yaml
import numpy as np

from .recorder import Episode
from .storage import EpisodeStore, write_summary
from .rollout import run
from .budget import resolve_target, collection_stats, stop_for_budget, progress_line


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="experiments/hinge_chest_recovery/collection/config.yaml")
    p.add_argument("--episodes", type=int, help="Maximum environment episodes")
    p.add_argument("--target-success", type=int, help="Stop after saving this many successful recoveries; overrides YAML")
    p.add_argument("--output")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    ec, pc, rc, fc, ic, recovery = (cfg[k] for k in
        ("env", "policy", "rollout", "geometry_flow", "inference", "recovery"))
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
    if recovery["trigger"] != {"arm": "left", "stop_mode": "immediate", "include_both_arms_ood": True}:
        p.error("V1 requires immediate left-inclusive OOD trigger")
    if recovery["anchor"] != {"mode": "current_joint_position", "keep_gripper_closed": True} or recovery["right_arm"]["mode"] != "hold_last_action":
        p.error("Unsupported anchor or right-arm mode")
    if recovery["dataset"]["format"] != "npy":
        p.error("V1 only supports stage.npy")
    record_video = recovery["output"].get("record_video", False)
    if type(record_video) is not bool:
        p.error("recovery.output.record_video must be boolean")
    # Synchronous control is intentionally required for deterministic takeover.
    # Keep the copied YAML unchanged; record the actual override.
    ec["async_control"] = False
    from arbim.rollout.eval_geometry_flow import configure_recording_gl
    configure_recording_gl(False)
    # Keep the native simulator GUI/backend unchanged. Encoding uses existing RGB frames.
    cfg["output"]["live_view"] = False
    cfg["output"]["record_video"] = False
    from arbim.envs.duobench import DuoBenchAdapter, create_duobench_env
    from arbim.policy.inference_rl100_dp2d import (
        load_inference_policy, seed_inference, prepare_observation, predict)
    from arbim.geometry_flow.detector import GeometryMonitor
    from arbim.geometry_flow.decision import ManualNLLStop, OODEvent
    from arbim.rollout.monitoring.observation import monitor_observation, validate_monitor
    from .privileged import Scene
    from .oracle import Oracle
    from .video import EpisodeVideo
    policy, spec, _ = load_inference_policy(pc["checkpoint_path"], device=pc["device"],
        weights=pc.get("weights", "raw"), n_action_steps=pc.get("n_action_steps"),
        num_inference_steps=pc.get("num_inference_steps"))
    monitor = GeometryMonitor(fc["model_dir"], fc["device"], cfg["da3"]["device"],
        capture=False, inference_stride=ic["inference_stride"])
    validate_monitor(monitor, spec, ec)
    decision = ManualNLLStop(ic["left_nll_threshold"], ic["right_nll_threshold"],
                             ic.get("nll_consecutive", 1))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = Path(args.output or (Path(recovery["output"]["directory"]) /
                              recovery["output"]["run_name"].replace("{timestep}", timestamp)))
    out.mkdir(parents=True, exist_ok=False)
    (out/"config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    store = EpisodeStore(out / recovery["dataset"]["filename"], ec["frequency"])
    episodes, results = store.entries, []
    stage_finalized = False

    def persist_summary(reason):
        stats = collection_stats(results, episodes, n, target)
        write_summary(out / "summary.json", {"attempts": results, **stats,
                      "stop_reason": reason, "stage_finalized": stage_finalized,
                      "checkpoint_directory": str(store.parts.relative_to(out))})

    persist_summary("running")
    stop_reason = "max_env_episodes_reached"
    print(progress_line(collection_stats(results, episodes, n, target)), flush=True)
    env = create_duobench_env(ec)
    adapter = None
    try:
        adapter = DuoBenchAdapter(env, spec, ec["camera_map"],
            binarize_state_gripper=ec.get("binarize_state_gripper", True),
            gripper_threshold=ec.get("gripper_threshold", .9))
        seed_inference(rc.get("seed"))
        latest_score = None

        def detect(obs, step, info):
            nonlocal latest_score
            if not monitor.needs_observation(step):
                return None
            score = monitor.observe(monitor_observation(adapter.last_raw_observation,
                                    spec, ec["camera_map"]), step)
            if score is None:
                return None
            latest_score = (step, score.get("left_nll"), score.get("right_nll"))
            arms = tuple(decision.update(score)["ood_arms"])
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
            monitor.reset()
            decision.reset()
            latest_score = None
            path = out / "videos" / f"episode_{ep:06d}.mp4"
            with (EpisodeVideo(path, ec["frequency"]) if record_video else nullcontext()) as video:
                def base_frame(step, info, event):
                    phase = "OOD STOP: " + ",".join(event.arms) if event is not None else "BASE POLICY"
                    video.frame(adapter.last_raw_observation, step, info.get("stage", "?"), phase, latest_score)

                ctx = run(adapter, policy, spec, cfg, seed, detect, predict_chunk,
                          on_frame=base_frame if video else None)
                status = {"episode_index": ep, "reason": ctx["reason"], "step": ctx["step"], "saved": False}
                if ctx["reason"] == "ood":
                    status["ood_arms"] = list(ctx["event"].arms)
                if ctx["reason"] == "ood" and "left" in ctx["event"].arms and ctx["last_action"] is not None:
                    event = ctx["event"]
                    print(f"[RECOVERY] takeover step={ctx['step']} arms={event.arms}", flush=True)
                    status["ood_arms"] = list(event.arms)
                    obs, last = ctx["observation"], ctx["last_action"]
                    scene = Scene(adapter, recovery)
                    record = Episode(obs, {"episode_index": ep, "seed": seed,
                        "detection_step": event.env_step, "stop_step": ctx["step"],
                        "ood_arms": list(event.arms), "left_nll": float(event.left_nll),
                        "right_nll": float(event.right_nll), "anchor_left_joints": obs[spec["state_key"]][:7].copy(),
                        "right_hold_action": last[8:].copy(), "object_pose_start": scene.object_pose()})
                    oracle = Oracle(adapter, scene, recovery, obs, last, record,
                        on_step=(lambda k, info: video.frame(adapter.last_raw_observation,
                            ctx["step"] + k, info.get("stage", "?"), "RECOVERY_LEFT " + oracle.phase, latest_score)) if video else None)
                    result = oracle.recover()
                    status.update(recovery_success=result["recovery_success"],
                                  failure_reason=result["failure_reason"], recovery_steps=oracle.steps,
                                  failure_phase=result["failure_phase"],
                                  planning_attempts=result["planning_attempts"],
                                  selected_grasp=result["selected_grasp"])
                    if not oracle.diagnostic_only and recovery["dataset"]["save_successful" if result["recovery_success"] else "save_failed"]:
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
            print(progress_line(stats), flush=True)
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
            try:
                print(f"[FINALIZE] episodes={len(episodes)} path={store.stage_path}", flush=True)
                store.finalize()
                stage_finalized = True
            finally:
                persist_summary(stop_reason)
                if not stage_finalized:
                    print(f"[SAVE] Finalization incomplete; committed checkpoints retained at {store.parts}", flush=True)
            try:
                store.cleanup()
            except OSError as exc:
                print(f"[SAVE] Final stage saved; checkpoint cleanup incomplete: {exc}", flush=True)
            stats = collection_stats(results, episodes, n, target)
            print(f"[COLLECTION END] reason={stop_reason}", flush=True)
            print(progress_line(stats), flush=True)
        finally:
            env.close()
    print(f"[OUTPUT] {out}", flush=True)


if __name__ == "__main__":
    main()
