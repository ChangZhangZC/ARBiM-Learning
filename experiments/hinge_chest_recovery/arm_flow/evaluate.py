"""Run the native Base rollout with arm-local Flow monitoring and no takeover."""
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import yaml

from arbim.geometry_flow.decision import ManualNLLStop, OODEvent
from arbim.rollout.eval_geometry_flow import configure_recording_gl, parse_args, resolve_output_options
from arbim.rollout.monitoring.observation import monitor_observation, validate_monitor


def settings(argv):
    # Keep native CLI flags, replacing only the default YAML.
    args = parse_args(["--config", str(Path(__file__).with_name("eval.yaml")), *argv])
    cfg = yaml.safe_load(Path(args.config).expanduser().read_text())
    output, live, video = resolve_output_options(args, cfg)
    cfg["output"] = dict(directory=output.replace("{timestep}", datetime.now().strftime("%Y%m%d_%H%M%S_%f")),
                         live_view=live, record_video=video)
    flow, policy, rollout, inf = (cfg[k] for k in ("geometry_flow", "policy", "rollout", "inference"))
    if flow.get("context", "arm_local") != "arm_local":
        raise ValueError("This entry point requires geometry_flow.context: arm_local")
    flow["context"] = "arm_local"
    for section, key, value in ((flow, "model_dir", args.model_dir), (policy, "checkpoint_path", args.checkpoint),
                                (flow, "device", args.device), (policy, "device", args.device),
                                (inf, "inference_stride", args.inference_stride),
                                (rollout, "num_episodes", args.episodes)):
        if value is not None:
            section[key] = value
    if type(rollout["num_episodes"]) is not int or rollout["num_episodes"] < 1:
        raise ValueError("Positive episode count required")
    if type(inf.get("stop_on_ood", False)) is not bool:
        raise ValueError("inference.stop_on_ood must be boolean")
    inf["stop_on_ood"] = inf.get("stop_on_ood", False) and not args.shadow
    return cfg


def episode(adapter, policy, spec, monitor, decision, display, cfg, seed):
    from arbim.rollout.monitored import run_single_episode_monitored

    monitor.reset()
    decision.reset()
    rollout = cfg["rollout"]
    scores = []
    pending = None

    def on_frame(obs, step, chunk):
        nonlocal pending
        raw, stage = adapter.last_raw_observation, adapter.monitor_stage
        display.frame(raw, step, stage)
        if not monitor.needs_observation(step):
            if step == 0:
                display.publish(step)
            return None
        started = time.perf_counter()
        frame = monitor_observation(raw, spec, cfg["env"]["camera_map"])
        score = monitor.observe(frame, step)
        ms = (time.perf_counter() - started) * 1000
        sample = monitor.last_sample
        if sample is not None and sample["step"] != step:
            sample = None
        if score is None:
            if sample is not None:
                display.sample(step, sample["score"], sample, stage, ms, chunk=chunk)
            return None
        judged = decision.update(score)
        arms = judged["ood_arms"]
        scores.append(dict(step=step, chunk=chunk, monitor_ms=ms, **score, **judged))
        if arms and cfg["inference"]["stop_on_ood"] and pending is None:
            pending = OODEvent(step, tuple(arms), score["left_nll"], score["right_nll"])
        if pending is not None:
            display.recording.set_status("OOD PENDING", pending.arms)
        else:
            display.recording.set_status("OOD SHADOW" if arms else "RUNNING", arms)
        display.sample(step, score, sample, stage, ms, chunk=chunk)
        print(f"[DETECT] ep={display.episode} step={step} L={score['left_nll']:.3f} "
              f"R={score['right_nll']:.3f} arms={arms} {ms:.1f}ms", flush=True)
        return pending if pending is not None and pending.env_step == step else None

    def on_stop(event, step):
        display.status("OOD STOP", step, event.arms)
        print(f"[STOP] OOD step={event.env_step} stop_step={step} arms={event.arms}", flush=True)

    result = run_single_episode_monitored(
        adapter, policy, spec, execute_steps=rollout["execute_steps"], max_env_steps=rollout["max_env_steps"],
        post_success_steps=rollout.get("post_success_steps", 0), seed=seed,
        deterministic=cfg["policy"].get("deterministic", True), on_frame_with_chunk=on_frame, on_stop=on_stop)
    # Native ood_detected reflects a requested stop only. Also count shadow alerts.
    result["first_alert_step"] = next((row["step"] for row in scores if row["ood_arms"]), None)
    result["alert_count"] = sum(bool(row["ood_arms"]) for row in scores)
    result["score_count"] = len(scores)
    return result, scores


def main(argv=None):
    cfg = settings(sys.argv[1:] if argv is None else argv)
    output = cfg["output"]
    live, video = output["live_view"], output["record_video"]
    configure_recording_gl(video)
    from arbim.envs.duobench import DuoBenchAdapter, create_duobench_env
    from arbim.policy.inference_rl100_dp2d import load_inference_policy, seed_inference
    from arbim.rollout.monitoring.recording import EpisodeRecording
    from arbim.rollout.monitoring.viewer import live_overlay
    from ..evaluation.display import EvaluationDisplay
    from .local import LocalMonitor

    class StageAdapter(DuoBenchAdapter):
        def reset(self, **kwargs):
            obs, info = super().reset(**kwargs)
            self.monitor_stage = info.get("stage")
            return obs, info

        def step(self, action):
            result = super().step(action)
            self.monitor_stage = result[-1].get("stage")
            return result

    ec, pc, rc, fc, ic = (cfg[k] for k in ("env", "policy", "rollout", "geometry_flow", "inference"))
    decision = ManualNLLStop(ic.get("left_nll_threshold"), ic.get("right_nll_threshold"), ic.get("nll_consecutive", 1))
    if ic["stop_on_ood"] and not decision.enabled:
        raise ValueError("Set at least one NLL threshold to stop on OOD, or use --shadow")
    monitor = LocalMonitor(fc["model_dir"], fc["device"], cfg["da3"]["device"],
                           capture=live or video, inference_stride=ic["inference_stride"])
    policy, spec, _ = load_inference_policy(pc["checkpoint_path"], device=pc["device"],
        weights=pc.get("weights", "raw"), n_action_steps=pc.get("n_action_steps"),
        num_inference_steps=pc.get("num_inference_steps"))
    validate_monitor(monitor, spec, ec)
    out = Path(output["directory"]).expanduser()
    out.mkdir(parents=True, exist_ok=False)
    (out / "config_resolved.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"[FLOW] arm_local {monitor.checkpoint_mode} {monitor.contract['temporal']} {ic}", flush=True)
    print(f"[OUTPUT] {out}", flush=True)
    seed = rc.get("seed")
    seed_inference(seed)
    results = []
    with live_overlay(live, ec) as overlay:
        env = create_duobench_env(ec)
        try:
            adapter = StageAdapter(env, spec, ec["camera_map"],
                binarize_state_gripper=ec.get("binarize_state_gripper", True),
                gripper_threshold=ec.get("gripper_threshold", .9))
            for ep in range(rc["num_episodes"]):
                folder = out / f"episode_{ep:06d}"
                ep_seed = None if seed is None else seed + ep
                with EpisodeRecording(folder, ec["frequency"], monitor.meta["roi"], decision.limits,
                                      record_video=video, live_view=live) as recording:
                    display = EvaluationDisplay(recording, overlay, ep)
                    result, scores = episode(adapter, policy, spec, monitor, decision, display, cfg, ep_seed)
                (folder / "trace.json").write_text(json.dumps({"flow_scores": scores}, indent=2))
                results.append(dict(episode=ep, seed=ep_seed, **result))
                summary = dict(completed_episodes=len(results), task_successes=sum(r["success"] for r in results),
                               ood_stopped=sum(r["ood_stopped"] for r in results), episodes=results)
                (out / "summary.json").write_text(json.dumps(summary, indent=2))
                print(f"[EPISODE {ep+1}/{rc['num_episodes']}] {result}", flush=True)
        finally:
            env.close()
    print(f"[SUMMARY] success={summary['task_successes']}/{len(results)} ood_stopped={summary['ood_stopped']}")


if __name__ == "__main__":
    main()
