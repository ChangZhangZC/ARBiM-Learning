"""Collect recovery-only demonstrations; no training or learned routing."""
import argparse
from datetime import datetime
from pathlib import Path
import json
import yaml
import numpy as np

from .recorder import Episode, save_stage
from .rollout import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="experiments/hinge_chest_recovery/collection/config.yaml")
    p.add_argument("--episodes", type=int)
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
    if recovery["resume_base_policy"] or recovery["max_attempts"] != 1:
        p.error("V1 supports one attempt and no resumption")
    if recovery["trigger"] != {"arm": "left", "stop_mode": "immediate", "include_both_arms_ood": True}:
        p.error("V1 requires immediate left-inclusive OOD trigger")
    if recovery["anchor"] != {"mode": "current_joint_position", "keep_gripper_closed": True} or recovery["right_arm"]["mode"] != "hold_last_action":
        p.error("Unsupported anchor or right-arm mode")
    if recovery["dataset"]["format"] != "npy":
        p.error("V1 only supports stage.npy")
    if recovery["output"]["record_video"]:
        p.error("Recovery video is not supported; use live_view/native GUI")
    # Synchronous control is intentionally required for deterministic takeover.
    # Keep the copied YAML unchanged; record the actual override.
    ec["async_control"] = False
    from arbim.rollout.eval_geometry_flow import configure_recording_gl
    configure_recording_gl(False)
    # Native simulator GUI only; the copied eval overlay is not used.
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
    episodes, results = [], []
    env = create_duobench_env(ec)
    adapter = None
    try:
        adapter = DuoBenchAdapter(env, spec, ec["camera_map"],
            binarize_state_gripper=ec.get("binarize_state_gripper", True),
            gripper_threshold=ec.get("gripper_threshold", .9))
        seed_inference(rc.get("seed"))
        def detect(obs, step, info):
            if not monitor.needs_observation(step):
                return None
            score = monitor.observe(monitor_observation(adapter.last_raw_observation,
                                    spec, ec["camera_map"]), step)
            if score is None:
                return None
            arms = tuple(decision.update(score)["ood_arms"])
            if arms:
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
            ctx = run(adapter, policy, spec, cfg, seed, detect, predict_chunk)
            status = {"episode_index": ep, "reason": ctx["reason"], "step": ctx["step"]}
            if ctx["reason"] == "ood" and "left" in ctx["event"].arms and ctx["last_action"] is not None:
                event = ctx["event"]
                obs, last = ctx["observation"], ctx["last_action"]
                scene = Scene(adapter, recovery)
                record = Episode(obs, {"episode_index": ep, "seed": seed,
                    "detection_step": event.env_step, "stop_step": ctx["step"],
                    "ood_arms": list(event.arms), "left_nll": float(event.left_nll),
                    "right_nll": float(event.right_nll), "anchor_left_joints": obs[spec["state_key"]][:7].copy(),
                    "right_hold_action": last[8:].copy(), "object_pose_start": scene.object_pose()})
                oracle = Oracle(adapter, scene, recovery, obs, last, record)
                result = oracle.recover()
                status.update(recovery_success=result["recovery_success"],
                              failure_reason=result["failure_reason"], recovery_steps=oracle.steps)
                if recovery["dataset"]["save_successful" if result["recovery_success"] else "save_failed"]:
                    episodes.append(record.finish(result))
            results.append(status)
            print(f"[RECOVERY] {status}", flush=True)
    except KeyboardInterrupt:
        print("Interrupted; saving completed episodes", flush=True)
    finally:
        try:
            save_stage(out/recovery["dataset"]["filename"], episodes, ec["frequency"])
            (out/"summary.json").write_text(json.dumps({"attempts": results,
                "saved_episodes": len(episodes)}, indent=2))
        finally:
            env.close()
    print(f"[OUTPUT] {out}", flush=True)


if __name__ == "__main__":
    main()
