"""Native monitored Base rollout followed by one learned recovery, without scene reset."""
import argparse
from datetime import datetime
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path
import numpy as np
import yaml
from .router import route_for, compose, Completion, LiftCompletion, SLICES
from ..collection.p0 import P0Motion, resolve_p0
from ..collection.oracle import RecoveryFailure
from ..collection.privileged import Scene
from .policies import load
from .metrics import snapshot


class TakeoverAdapter:
    """Capture the native rollout boundary without changing actions or observations."""

    def __init__(self, adapter, state_key):
        self.adapter = adapter
        self.state_key = state_key
        self.step_count = 0
        self.last_action = None
        self.observation = None
        self.info = None
        self.trace = []

    def __getattr__(self, name):
        return getattr(self.adapter, name)

    def reset(self, **kwargs):
        obs, info = self.adapter.reset(**kwargs)
        self.step_count = 0
        self.last_action = None
        self.observation, self.info = obs, info
        self.trace.clear()
        self.trace.append({"step": 0, "phase": "base", "state": np.asarray(obs[self.state_key]).tolist()})
        return obs, info

    def step(self, action, *, phase="base"):
        # Forward the original action unchanged: the native adapter owns clipping.
        sent = np.asarray(action, np.float32).copy()
        obs, reward, terminated, truncated, info = self.adapter.step(action)
        self.last_reward = float(reward)
        self.last_action = sent
        self.observation, self.info = obs, info
        self.step_count += 1
        effective = sent.copy()
        effective[[7, 15]] = np.clip(effective[[7, 15]], 0., 1.)
        self.trace.append({"step": self.step_count, "phase": phase,
                           "action": sent.tolist(), "effective_action": effective.tolist(),
                           "state": np.asarray(obs[self.state_key]).tolist(),
                           "success": bool(info.get("success", False))})
        return obs, reward, terminated, truncated, info


def evaluate_episode(adapter, base, learned, monitor, decision, cfg, seed, *, display=None, trace=None):
    from arbim.geometry_flow.decision import OODEvent
    from arbim.rollout.monitored import run_single_episode_monitored
    from arbim.rollout.monitoring.observation import monitor_observation

    rc, ic, routing = cfg["rollout"], cfg["inference"], cfg["routing"]
    if routing.get("resume_base_policy", False):
        raise ValueError("Single-takeover diagnostic requires routing.resume_base_policy: false")
    state_key = base.spec["state_key"]
    boundary = TakeoverAdapter(adapter, state_key)
    monitor.reset()
    decision.reset()
    pending = None
    events = []
    attempts = []
    chunks_log = []
    if trace is not None:
        trace.update(steps=boundary.trace, recovery_chunks=chunks_log)
    stop = ic.get("stop_on_ood", True)

    def on_frame(obs, step, chunk):
        nonlocal pending
        info = boundary.info
        if display is not None:
            display.frame(boundary.last_raw_observation, step, info.get("stage"))
            if step == 0:
                display.status("WARMUP", step)
        if not monitor.needs_observation(step):
            return None
        started = time.perf_counter()
        score = monitor.observe(monitor_observation(boundary.last_raw_observation,
                                base.spec, cfg["env"]["camera_map"]), step)
        ms = (time.perf_counter() - started) * 1000
        sample = monitor.last_sample if display is not None else None
        if sample is not None and sample["step"] != step:
            sample = None
        if score is None:
            if sample is not None:
                display.sample(step, sample["score"], sample, info.get("stage"), ms, chunk=chunk)
            return None
        if trace is not None:
            trace.setdefault("flow_scores", []).append(dict(step=step, **score))
        arms = tuple(decision.update(score)["ood_arms"])
        if arms:
            events.append({"step": step, "arms": list(arms),
                           "left_nll": float(score["left_nll"]),
                           "right_nll": float(score["right_nll"])})
            if stop and pending is None:
                pending = OODEvent(step, arms, score["left_nll"], score["right_nll"])
        if display is not None:
            if pending is not None:
                display.status("OOD PENDING", step, pending.arms)
            elif arms:
                display.status("OOD SHADOW", step, arms)
            else:
                display.status("RUNNING", step)
            display.sample(step, score, sample, info.get("stage"), ms, chunk=chunk)
        print(f"[DETECT] step={step} L={score['left_nll']:.3f} R={score['right_nll']:.3f} arms={arms} {ms:.1f}ms", flush=True)
        return pending if pending is not None and pending.env_step == step else None

    def on_stop(event, step):
        if display is not None:
            display.status("OOD STOP", step, event.arms)
        print(f"[STOP] OOD step={event.env_step} stop_step={step} arms={event.arms}", flush=True)

    native = run_single_episode_monitored(
        boundary, base.policy, base.spec,
        execute_steps=rc["execute_steps"], max_env_steps=rc["max_env_steps"],
        post_success_steps=rc.get("post_success_steps", 0), seed=seed,
        deterministic=base.deterministic, on_frame_with_chunk=on_frame, on_stop=on_stop)
    step = boundary.step_count
    if step != native["episode_steps"]:
        raise RuntimeError("Native rollout boundary step mismatch")
    total_reward = float(native["episode_return"])
    success = bool(native["success"])
    native_success = bool(native["native_success"])
    result = native["stop_reason"]

    def summary():
        stage = boundary.info.get("stage")
        if isinstance(stage, np.generic):
            stage = stage.item()
        return {"success": success, "native_success": native_success,
                "reason": result, "steps": step, "return": total_reward,
                "events": events, "recoveries": attempts,
                "final_stage": stage, "base": native}

    # A pending event at a successful/terminal frame is not a native OOD stop.
    if not native["ood_stopped"] or not routing["enabled"]:
        return summary()
    if pending is None:
        raise RuntimeError("Native OOD stop is missing its captured event")
    route = route_for(pending.arms, routing)
    seconds = routing.get("ood_pause_seconds", 5.0)
    print(f"[OOD PAUSE] step={step} arms={pending.arms} seconds={seconds:g}", flush=True)
    if seconds > 0:
        time.sleep(seconds)
    if route is None or boundary.last_action is None:
        result = "ood_unrouted"
        return summary()

    # Native simulator advances only through step(). No reset or synthetic
    # action is issued here; the last returned observation is the stop frame.
    obs = boundary.observation
    hold = boundary.last_action.copy()
    hold[[7, 15]] = np.clip(hold[[7, 15]], 0., 1.)
    selected = {side: name for side, name in route.items() if name not in ("hold", "base")}
    attempt = {"ood_step": pending.env_step, "start_step": step, "arms": list(pending.arms),
               "route": route, "stop_state": np.asarray(obs[state_key]).tolist(),
               "last_base_action": hold.tolist(), "completion": None, "end_step": None}
    attempts.append(attempt)
    fixed = cfg.get("recovery", {}).get("anchor", {}).get("mode") == "fixed_p0"
    returning = fixed and cfg["recovery"].get("return_to_p0", False)
    if fixed:
        recovery = cfg["recovery"]
        scene = Scene(boundary, recovery)
        remaining = rc["max_env_steps"] - step
        limits = dict(recovery, max_recovery_steps=min(remaining, recovery["max_recovery_steps"]))

        def on_handover(k, info):
            nonlocal step, total_reward, native_success, success
            step = boundary.step_count
            boundary.trace[-1]["phase"] = motion.phase
            total_reward += boundary.last_reward
            native_success |= bool(info.get("success", False))
            success = native_success
            if display is not None:
                display.p0_frame(boundary.last_raw_observation, step, info.get("stage"),
                                 motion.phase, pending.arms)

        motion = P0Motion(boundary, scene, limits, obs, hold, None, on_step=on_handover)
        try:
            obs = motion.approach()
        except RecoveryFailure as exc:
            result = "handover_failed"
            if str(exc) == "native_terminal":
                result = "success" if native_success else "native_terminal"
            elif str(exc) == "recovery_step_limit" and remaining <= recovery["max_recovery_steps"]:
                result = "episode_budget"
            attempt.update(completion=result, failure_reason=str(exc), failure_phase=motion.phase,
                           end_step=step, handover_steps=motion.steps, recovery_steps=0)
            print(f"[P0 STOP] {attempt}", flush=True)
            return summary()
        attempt.update(handover_steps=motion.steps, policy_start_step=step,
                       p0_state=np.asarray(obs[state_key]).tolist())
        if step >= rc["max_env_steps"]:
            result = "episode_budget"
            attempt.update(completion=result, end_step=step, recovery_steps=0)
            return summary()

    anchors = {side: np.asarray(obs[state_key])[SLICES[side]][:7].copy() for side in selected}
    if returning:
        anchors["left"] = np.asarray(recovery["anchor"]["resolved"]["joints_rad"], float)
    attempt["anchor"] = {k: v.tolist() for k, v in anchors.items()}
    sources = tuple(dict.fromkeys(selected.values()))
    for name in sources:
        learned[name].reset(obs)
    if "base" in route.values():
        base.reset(obs)
    gate = (LiftCompletion(routing["completion"], scene) if fixed and not returning
            else Completion(anchors, routing["completion"]))
    if routing["oracle_metrics"]:
        attempt["oracle_start"] = snapshot(boundary.env, routing)
    print(f"[ROUTE] step={step} {route}", flush=True)
    if display is not None:
        display.status("RECOVERY", step, pending.arms)

    completion = "episode_budget"
    # Keep the existing total-episode limit; additionally honor recovery budget.
    while step < rc["max_env_steps"] and gate.steps < routing["max_recovery_steps"]:
        chunks = {name: learned[name].chunk() for name in sources}
        if "base" in route.values():
            chunks["base"] = base.chunk()
        commands = compose(route, hold, chunks, routing["execute_steps"])
        chunks_log.append({"step": step, "state": np.asarray(obs[state_key]).tolist(),
                           "predicted_chunks": {k: np.asarray(v).tolist() for k, v in chunks.items()},
                           "composed_chunk": commands.tolist()})
        if gate.steps == 0:
            delta = {side: (commands[0, SLICES[side]][:7] -
                            np.asarray(obs[state_key])[SLICES[side]][:7]).tolist() for side in selected}
            attempt["first_joint_delta"] = delta
            print(f"[FIRST RECOVERY] step={step} joint_delta={delta}", flush=True)
        for command in commands:
            if step >= rc["max_env_steps"] or gate.steps >= routing["max_recovery_steps"]:
                break
            obs, reward, terminated, truncated, info = boundary.step(command, phase="recovery")
            step = boundary.step_count
            total_reward += float(reward)
            native_success = native_success or bool(info.get("success", False))
            success = native_success
            if display is not None:
                if fixed:
                    display.p0_frame(boundary.last_raw_observation, step, info.get("stage"),
                                     "RECOVERY", pending.arms)
                else:
                    display.frame(boundary.last_raw_observation, step, info.get("stage"))
                    display.status("RECOVERY", step, pending.arms)
            for name in sources:
                learned[name].observe(obs)
            if "base" in route.values():
                base.observe(obs)
            done = gate.update(obs[state_key])
            if routing["oracle_metrics"]:
                boundary.trace[-1]["oracle"] = snapshot(boundary.env, routing)
            if truncated or terminated:
                completion = "native_terminal"
                break
            if done:
                completion = "gate_complete"
                break
        if completion in ("native_terminal", "gate_complete"):
            break
    if completion == "episode_budget" and gate.steps >= routing["max_recovery_steps"]:
        completion = "timeout"
    attempt.update(completion=completion, end_step=step, recovery_steps=gate.steps,
                   anchor_error={s: float(np.max(np.abs(np.asarray(obs[state_key])[SLICES[s]][:7]-a)))
                                 for s, a in anchors.items()})
    if routing["oracle_metrics"]:
        attempt["oracle_end"] = snapshot(boundary.env, routing)
        attempt["oracle_grasp_held"] = all(attempt["oracle_end"][s+"_grasped"] for s in anchors)
        if fixed:
            dz = attempt["oracle_end"]["object_position"][2] - attempt["oracle_start"]["object_position"][2]
            attempt["object_lift_m"] = dz
            attempt["verified_lift"] = (attempt["oracle_grasp_held"]
                                        and dz >= recovery["grasp"]["min_lift_height"])
            if returning:
                attempt["verified_return"] = completion == "gate_complete" and attempt["verified_lift"]
    result = {"gate_complete": "recovery_only", "timeout": "recovery_timeout",
              "episode_budget": "episode_budget", "native_terminal": "native_terminal"}[completion]
    if native_success and completion == "native_terminal":
        result = "success"
    print(f"[RECOVERY END] {attempt}", flush=True)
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


def main(*, closed_loop=None):
    p = argparse.ArgumentParser(description=closed_loop.__doc__ if closed_loop else __doc__)
    default = "closed_loop.yaml" if closed_loop else "config.yaml"
    p.add_argument("--config", default=str(Path(__file__).with_name(default)))
    p.add_argument("--episodes", type=int)
    p.add_argument("--output")
    p.add_argument("--left-checkpoint")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    rc, routing = cfg["rollout"], cfg["routing"]
    if args.left_checkpoint:
        routing["policies"]["recovery_left"]["checkpoint_path"] = args.left_checkpoint
    if args.episodes is not None:
        rc["num_episodes"] = args.episodes
    cfg["output"]["live_view"] = cfg["output"]["record_video"] = False
    return run(cfg, p, closed_loop=closed_loop, output=args.output)


def run(cfg, p, *, closed_loop=None, output=None, save_plots=False):
    """Run a resolved evaluation configuration using the shared rollout and video path."""
    ec, rc, ic, routing = (cfg[k] for k in ("env","rollout","inference","routing"))
    if rc["num_episodes"] < 1 or routing["max_attempts"] < 1 or routing["max_recovery_steps"] < 1 or routing["execute_steps"] < 1:
        p.error("Positive episode/recovery budgets required")
    if routing["enabled"] and (ic["left_nll_threshold"] is None or not ic["stop_on_ood"]):
        p.error("Set validated left NLL threshold and stop_on_ood")
    if closed_loop:
        closed_loop.validate(cfg, p)
        closed_loop.resolve_checkpoint(cfg, p)
    elif routing.get("resume_base_policy", False) is not False:
        p.error("Single-takeover diagnostic requires routing.resume_base_policy: false")
    runner = closed_loop.evaluate_episode if closed_loop else evaluate_episode
    completion = routing["completion"]
    p0 = resolve_p0(cfg)
    if p0:
        if cfg["recovery"].get("return_to_p0", False):
            if (completion["mode"] != "anchor"
                    or not 0 < completion["return_joint_tol"] < completion["departure_joint_tol"]):
                p.error("P0 return requires anchor completion and valid joint tolerances")
        elif (completion["mode"] != "lift"
              or not 0 < completion["lift_m"] <= cfg["recovery"]["grasp"]["lift_height"]):
            p.error("Lift-only P0 requires lift completion")
        if (routing["right_enabled"]
                or routing["routes"]["right_ood"] != "abort"
                or any(routing["routes"][k] != {"left": "recovery_left", "right": "hold"}
                       for k in ("left_ood", "both_ood"))
                or not 0 <= completion["closed_gripper_max"] < 1
                or min(completion["min_steps"], completion["stable_steps"]) < 1):
            p.error("Fixed P0 requires left-only recovery, right hold and valid completion settings")
        if routing["enabled"] and not routing["policies"]["recovery_left"]["checkpoint_path"]:
            p.error("Supply the newly trained P0 model with --left-checkpoint")
    elif completion["mode"] not in ("anchor", "fixed_steps") or any(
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
    from arbim.envs.duobench import DuoBenchAdapter, create_duobench_env, validate_dataset_spec
    context = cfg["geometry_flow"].get("context", "bimanual")
    if context == "arm_local":
        from ..arm_flow.local import LocalMonitor as GeometryMonitor
    elif context == "bimanual":
        from arbim.geometry_flow.detector import GeometryMonitor
    else:
        p.error("geometry_flow.context must be bimanual or arm_local")
    from arbim.geometry_flow.decision import ManualNLLStop
    from arbim.rollout.monitoring.observation import validate_monitor
    from arbim.rollout.monitoring.viewer import live_overlay
    from arbim.rollout.monitoring.recording import EpisodeRecording
    from .display import EvaluationDisplay
    from arbim.policy.inference_rl100_dp2d import seed_inference
    # Match mature Geometry Flow initialization order, then load recovery models.
    decision = ManualNLLStop(ic.get("left_nll_threshold"), ic.get("right_nll_threshold"),
                             ic.get("nll_consecutive",1))
    monitor = GeometryMonitor(cfg["geometry_flow"]["model_dir"], cfg["geometry_flow"]["device"],
                              cfg["da3"]["device"], capture=live_view or record_video,
                              inference_stride=ic["inference_stride"])
    base = load(cfg["policy"])
    validate_dataset_spec(base.spec, ec["camera_map"])
    validate_monitor(monitor, base.spec, ec)
    if not 1 <= rc["execute_steps"] <= base.policy.n_action_steps:
        p.error("Invalid base execute_steps")
    learned = {name: load(routing["policies"][name], routing["policies"][name]["arm"], base.spec)
               for name in sorted(required)}
    print(f"[FLOW] checkpoint={monitor.checkpoint_mode} temporal={monitor.contract['temporal']} inference_stride={monitor.history.inference_stride}", flush=True)
    print(f"[OOD] limits={decision.limits} consecutive={decision.consecutive} stop_on_ood={ic.get('stop_on_ood', True)}", flush=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = Path(output or Path(routing["output"]["directory"])/routing["output"]["run_name"].replace("{timestep}",timestamp))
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
                                     if live_view or record_video or save_plots else nullcontext(None))
                trace = {}
                trace_dir = out / f"episode_{ep:06d}"
                try:
                    with recording_context as recording:
                        display = EvaluationDisplay(recording, overlay, ep) if recording is not None else None
                        item = runner(adapter, base, learned, monitor, decision, cfg, seed,
                                                display=display, trace=trace)
                finally:
                    trace_dir.mkdir(exist_ok=True)
                    (trace_dir / "trace.json").write_text(json.dumps(trace, indent=2))
                results.append({"episode":ep,"seed":seed,**item})
                print(f"[EPISODE] {ep} {item['reason']} success={item['success']}",flush=True)
        finally:
            env.close()
            attempts = [r for item in results for r in item["recoveries"]]
            extra = {}
            if closed_loop:
                extra["base_resumptions"] = sum(x.get("resumed", False) for x in attempts)
                extra["rechecks"] = sum("nll_after_recovery" in x for x in attempts)
            if p0:
                extra["p0_handover_completions"] = sum("policy_start_step" in x for x in attempts)
                if routing["oracle_metrics"]:
                    if cfg["recovery"].get("return_to_p0", False):
                        extra["verified_returns"] = sum(x.get("verified_return", False) for x in attempts)
                    extra["verified_lifts"] = sum(x.get("verified_lift", False) for x in attempts)
            (out/"summary.json").write_text(json.dumps({"episodes":results, **extra,
                "completed_episodes":len(results),
                "task_successes":sum(x["success"] for x in results),
                "recovery_attempts":len(attempts),
                "gate_completions":sum(x["completion"]=="gate_complete" for x in attempts),
                "oracle_grasp_held":sum(x.get("oracle_grasp_held",False) for x in attempts)},indent=2))
    print(f"[OUTPUT] {out}",flush=True)


if __name__ == "__main__":
    main()
