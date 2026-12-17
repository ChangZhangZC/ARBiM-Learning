"""Closed-loop base/recovery/base evaluation; no privileged control."""
import argparse
from datetime import datetime
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import yaml
from .router import route_for, compose, Completion, SLICES
from .policies import load
from .metrics import snapshot


def evaluate_episode(adapter, base, learned, monitor, decision, cfg, seed, *, display=None):
    rc, ic, routing = cfg["rollout"], cfg["inference"], cfg["routing"]
    obs, info = adapter.reset(seed=seed)
    base.reset(obs)
    monitor.reset()
    decision.reset()
    step = 0
    monitor_start = 0
    last = None
    events, attempts = [], []
    active = None
    result = "max_env_steps"
    total_reward = 0.
    state_key = base.spec["state_key"]
    success_step = 0 if info.get("success", False) else None
    if display is not None:
        display.frame(adapter.last_raw_observation, step, info.get("stage"))
        display.status("WARMUP", step)

    def summary():
        return {"success": bool(info.get("success", False)), "reason": result,
                "steps": step, "return": total_reward, "events": events,
                "recoveries": attempts, "final_stage": info.get("stage")}

    def score():
        from arbim.rollout.monitoring.observation import monitor_observation
        local = step - monitor_start
        if not monitor.needs_observation(local):
            return ()
        started = time.perf_counter()
        value = monitor.observe(monitor_observation(adapter.last_raw_observation,
                        base.spec, cfg["env"]["camera_map"]), local)
        ms = (time.perf_counter() - started) * 1000
        if display is not None:
            sample = monitor.last_sample
            if sample is not None and sample["step"] != local:
                sample = None
            if value is not None or sample is not None:
                display.sample(step, value if value is not None else sample["score"],
                               sample, info.get("stage"), ms)
        if value is None:
            return ()
        arms = tuple(decision.update(value)["ood_arms"])
        if display is not None:
            if arms:
                display.status("OOD STOP" if ic.get("stop_on_ood", True) else "OOD SHADOW",
                               step, arms)
            elif value["ready"]:
                display.status("RUNNING", step)
        print(f"[DETECT] step={step} L={value['left_nll']:.3f} R={value['right_nll']:.3f} arms={arms}", flush=True)
        if arms:
            events.append({"step": step, "arms": list(arms),
                           "left_nll": float(value["left_nll"]), "right_nll": float(value["right_nll"])})
        return arms if ic.get("stop_on_ood", True) else ()

    def activate(arms):
        nonlocal active, result
        # Pause wall-clock only: no adapter.step, new observations, or predictions.
        # Publish the stopped frame before waiting; hold the exact takeover state.
        seconds = routing.get("ood_pause_seconds", 5.0)
        if display is not None:
            display.status("OOD STOP", step, arms)
        print(f"[OOD PAUSE] step={step} arms={arms} seconds={seconds:g}", flush=True)
        if seconds > 0:
            time.sleep(seconds)
        route = route_for(arms, routing)
        if route is None or last is None:
            result = "ood_unrouted"
            return False
        if len(attempts) >= routing["max_attempts"]:
            result = "recovery_attempt_limit"
            return False
        selected = {side: source for side, source in route.items()
                    if source not in ("hold", "base")}
        anchors = {side: np.asarray(obs[state_key])[SLICES[side]][:7].copy()
                   for side in selected}
        for source in selected.values():
            learned[source].reset(obs)
        base.reset(obs)
        attempt = {"start_step": step, "arms": list(arms), "route": route,
                   "anchor": {k: v.tolist() for k, v in anchors.items()},
                   "completion": None, "end_step": None}
        if routing["oracle_metrics"]:
            attempt["oracle_start"] = snapshot(adapter.env, routing)
        attempts.append(attempt)
        active = {"route": route, "hold": last.copy(),
                  "gate": Completion(anchors, routing["completion"]),
                  "attempt": attempt, "sources": set(selected.values())}
        print(f"[ROUTE] step={step} {route}", flush=True)
        return True

    def close_attempt(reason):
        nonlocal active
        attempt = active["attempt"]
        attempt.update(completion=reason, end_step=step,
                       recovery_steps=active["gate"].steps)
        attempt["anchor_error"] = {s: float(np.max(np.abs(
            np.asarray(obs[state_key])[SLICES[s]][:7]-a)))
            for s, a in active["gate"].anchors.items()}
        if routing["oracle_metrics"]:
            attempt["oracle_end"] = snapshot(adapter.env, routing)
            attempt["oracle_grasp_held"] = all(attempt["oracle_end"][s+"_grasped"]
                                               for s in active["gate"].anchors)
        print(f"[RECOVERY END] {attempt}", flush=True)
        active = None

    arms = score()
    if arms and not activate(arms):
        return {"success": False, "reason": result, "steps": step, "events": events, "recoveries": attempts}
    while step < rc["max_env_steps"]:
        if active is None:
            if success_step is not None and step - success_step >= rc.get("post_success_steps", 0):
                result = "success"
                break
            commands = base.chunk()[:rc["execute_steps"]]
        else:
            route = active["route"]
            sources = active["sources"]
            chunks = {s: learned[s].chunk() for s in sources}
            if "base" in route.values():
                chunks["base"] = base.chunk()
            commands = compose(route, active["hold"], chunks, routing["execute_steps"])
        for command in commands:
            if step >= rc["max_env_steps"]:
                break
            last = np.asarray(command, np.float32).copy()
            if last.shape != (16,) or not np.isfinite(last).all():
                raise ValueError("Invalid combined action")
            last[[7,15]] = np.clip(last[[7,15]], 0, 1)
            obs, reward, terminated, truncated, info = adapter.step(last)
            step += 1
            total_reward += float(reward)
            if display is not None:
                display.frame(adapter.last_raw_observation, step, info.get("stage"))
                if active is not None:
                    display.status("RECOVERY", step, active["attempt"]["arms"])
            base.observe(obs)
            if info.get("success") and success_step is None:
                success_step = step
            if active is not None:
                for source in active["sources"]:
                    learned[source].observe(obs)
                done = active["gate"].update(obs[state_key])
                if truncated or terminated:
                    close_attempt("native_terminal")
                    result = "success" if info.get("success") else "native_terminal"
                    return summary()
                if done:
                    close_attempt("gate_complete")
                    if not routing["resume_base_policy"]:
                        result = "recovery_only"
                        return summary()
                    # Never reuse stale actions or histories. Fresh Flow warmup at local 0.
                    base.reset(obs)
                    monitor.reset()
                    decision.reset()
                    monitor_start = step
                    if display is not None:
                        display.restart(step)
                    arms = score()
                    if arms and not activate(arms):
                        return summary()
                    break
                if active["gate"].steps >= routing["max_recovery_steps"]:
                    close_attempt("timeout")
                    result = "recovery_timeout"
                    return summary()
            else:
                if truncated or (terminated and not info.get("success")):
                    result = "native_terminal"
                    return summary()
                if success_step is not None and step-success_step >= rc.get("post_success_steps",0):
                    result = "success"
                    return summary()
                arms = score()
                if arms:
                    if not activate(arms):
                        return summary()
                    break # discard remaining base chunk immediately
    if active is not None:
        close_attempt("episode_budget")
    return summary()


def resolve_control_mode(env_cfg):
    """Keep explicit YAML settings; default to the collector's fixed-rate mode."""
    env_cfg.setdefault("async_control", True)
    if type(env_cfg["async_control"]) is not bool:
        raise ValueError("env.async_control must be boolean")
    print(f"[CONTROL] async_control={env_cfg['async_control']} "
          f"realtime={env_cfg.get('realtime', False)} frequency={env_cfg['frequency']}Hz", flush=True)
    if not env_cfg["async_control"]:
        print("[CONTROL] Warning: synchronous control waits for convergence; "
              "physical time per action may differ from fixed-rate collection", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="experiments/hinge_chest_recovery/evaluation/config.yaml")
    p.add_argument("--episodes", type=int)
    p.add_argument("--output")
    p.add_argument("--left-checkpoint")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    ec, rc, ic, routing = (cfg[k] for k in ("env","rollout","inference","routing"))
    if args.left_checkpoint:
        routing["policies"]["recovery_left"]["checkpoint_path"] = args.left_checkpoint
    if args.episodes is not None:
        rc["num_episodes"] = args.episodes
    if rc["num_episodes"] < 1 or routing["max_attempts"] < 1 or routing["max_recovery_steps"] < 1 or routing["execute_steps"] < 1:
        p.error("Positive episode/recovery budgets required")
    if routing["enabled"] and (ic["left_nll_threshold"] is None or not ic["stop_on_ood"]):
        p.error("Set validated left NLL threshold and stop_on_ood")
    completion = routing["completion"]
    if completion["mode"] not in ("anchor", "fixed_steps") or any(
        completion[k] < 1 for k in ("min_steps","stable_steps","fixed_steps")
    ) or not 0 < completion["return_joint_tol"] < completion["departure_joint_tol"]:
        p.error("Invalid recovery completion settings")
    seconds = routing.setdefault("ood_pause_seconds", 5.0)
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        p.error("routing.ood_pause_seconds must be a finite nonnegative number")
    live_view = routing["output"].get("live_view", False)
    record_video = routing["output"].get("record_video", False)
    if type(live_view) is not bool or type(record_video) is not bool:
        p.error("routing.output.live_view and record_video must be booleans")
    from arbim.rollout.eval_geometry_flow import configure_recording_gl
    configure_recording_gl(record_video)
    active_routes = [route_for(arms, routing) for arms in (("left",),("right",),("left","right"))]
    required = {name for route in active_routes if route for name in route.values()
                if name not in ("hold","base")}
    # Honor the same fixed-rate control setting as collection.
    resolve_control_mode(ec)
    cfg["output"]["live_view"] = cfg["output"]["record_video"] = False
    from arbim.envs.duobench import DuoBenchAdapter, create_duobench_env, validate_dataset_spec
    from arbim.geometry_flow.detector import GeometryMonitor
    from arbim.geometry_flow.decision import ManualNLLStop
    from arbim.rollout.monitoring.observation import validate_monitor
    from arbim.rollout.monitoring.viewer import live_overlay
    from arbim.rollout.monitoring.recording import EpisodeRecording
    from .display import EvaluationDisplay
    from arbim.policy.inference_rl100_dp2d import seed_inference
    base = load(cfg["policy"])
    validate_dataset_spec(base.spec, ec["camera_map"])
    if not 1 <= rc["execute_steps"] <= base.policy.n_action_steps:
        p.error("Invalid base execute_steps")
    learned = {name: load(routing["policies"][name], routing["policies"][name]["arm"], base.spec)
               for name in required}
    monitor = GeometryMonitor(cfg["geometry_flow"]["model_dir"], cfg["geometry_flow"]["device"],
                              cfg["da3"]["device"], capture=live_view or record_video,
                              inference_stride=ic["inference_stride"])
    validate_monitor(monitor, base.spec, ec)
    decision = ManualNLLStop(ic.get("left_nll_threshold"), ic.get("right_nll_threshold"),
                             ic.get("nll_consecutive",1))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = Path(args.output or Path(routing["output"]["directory"])/routing["output"]["run_name"].replace("{timestep}",timestamp))
    out.mkdir(parents=True, exist_ok=False)
    (out/"config_resolved.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    results = []
    seed_inference(rc.get("seed"))
    with live_overlay(live_view, ec) as overlay:
        env = create_duobench_env(ec)
        try:
            adapter = DuoBenchAdapter(env, base.spec, ec["camera_map"],
                binarize_state_gripper=ec.get("binarize_state_gripper", True),
                gripper_threshold=ec.get("gripper_threshold", .9))
            for ep in range(rc["num_episodes"]):
                seed = None if rc.get("seed") is None else rc["seed"] + ep
                recording_context = (EpisodeRecording(out / f"episode_{ep:06d}", ec["frequency"],
                                          monitor.meta["roi"], decision.limits,
                                          record_video=record_video, live_view=live_view)
                                     if live_view or record_video else nullcontext(None))
                with recording_context as recording:
                    display = EvaluationDisplay(recording, overlay, ep) if recording is not None else None
                    item = evaluate_episode(adapter, base, learned, monitor, decision, cfg, seed,
                                            display=display)
                results.append({"episode":ep,"seed":seed,**item})
                print(f"[EPISODE] {ep} {item['reason']} success={item['success']}",flush=True)
        finally:
            env.close()
            attempts = [r for item in results for r in item["recoveries"]]
            (out/"summary.json").write_text(json.dumps({"episodes":results,
                "completed_episodes":len(results),
                "task_successes":sum(x["success"] for x in results),
                "recovery_attempts":len(attempts),
                "gate_completions":sum(x["completion"]=="gate_complete" for x in attempts),
                "oracle_grasp_held":sum(x.get("oracle_grasp_held",False) for x in attempts)},indent=2))
    print(f"[OUTPUT] {out}",flush=True)


if __name__ == "__main__":
    main()
