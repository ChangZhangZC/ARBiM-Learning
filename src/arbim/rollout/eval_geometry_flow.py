"""Evaluate IL policy with independent Geometry Flow detection and manual limits."""
import argparse
import os
import sys
from pathlib import Path
import time
import yaml

def configure_recording_gl(enabled):
    """Select EGL before importing MuJoCo/RCS on Linux; process-local only."""
    if not enabled or not sys.platform.startswith("linux"):
        return
    mj = sys.modules.get("mujoco")
    if mj is not None and getattr(getattr(mj, "GLContext", None), "__module__", "") != "mujoco.egl":
        raise RuntimeError("MuJoCo was imported before EGL selection; start a fresh eval process")
    platform = sys.modules.get("OpenGL.platform")
    if platform is not None and "egl" not in type(getattr(platform, "PLATFORM", None)).__module__.lower():
        raise RuntimeError("PyOpenGL was imported with a non-EGL backend; start a fresh eval process")
    os.environ["MUJOCO_GL"] = "egl"
    os.environ["PYOPENGL_PLATFORM"] = "egl"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", "--rollout-config", default="configs/rollout/hinge_chest_flow.yaml")
    p.add_argument("--model-dir")
    p.add_argument("--checkpoint")
    p.add_argument("--output", help="Override output.directory")
    p.add_argument("--device")
    p.add_argument("--episodes", type=int)
    p.add_argument("--inference-stride", type=int)
    p.add_argument("--shadow", action="store_true")
    p.add_argument("--live-view", action=argparse.BooleanOptionalAction, default=None,
                   help="Override output.live_view (also --no-live-view)")
    p.add_argument("--record-video", action=argparse.BooleanOptionalAction, default=None,
                   help="Override output.record_video (also --no-record-video)")
    return p.parse_args(argv)


def resolve_output_options(args, cfg):
    """Resolve explicit CLI overrides before importing any simulator modules."""
    if not isinstance(cfg, dict):
        raise ValueError("Rollout config must be a mapping")
    output = cfg.get("output", {})
    if not isinstance(output, dict):
        raise ValueError("output must be a mapping")
    directory = args.output if args.output is not None else output.get("directory")
    if not isinstance(directory, str) or not directory.strip():
        raise ValueError("Set output.directory or --output")
    live_view = args.live_view if args.live_view is not None else output.get("live_view", False)
    record_video = args.record_video if args.record_video is not None else output.get("record_video", False)
    if type(live_view) is not bool or type(record_video) is not bool:
        raise ValueError("output.live_view and output.record_video must be booleans")
    return directory, live_view, record_video

def main():
    a = parse_args()
    cfg = yaml.safe_load(Path(a.config).expanduser().read_text())
    a.output, a.live_view, a.record_video = resolve_output_options(a, cfg)
    configure_recording_gl(a.record_video)
    from arbim.envs.duobench import DuoBenchAdapter, create_duobench_env
    from arbim.policy.inference_rl100_dp2d import load_inference_policy, seed_inference
    from arbim.geometry_flow.detector import GeometryMonitor
    from arbim.geometry_flow.decision import ManualNLLStop, OODEvent
    from arbim.rollout.monitored import run_single_episode_monitored
    from arbim.rollout.monitoring.observation import monitor_observation, validate_monitor
    from arbim.rollout.monitoring.recording import EpisodeRecording
    from arbim.rollout.monitoring.viewer import live_overlay, write_packet

    ec, pc, rc, fc, ic = (cfg[k] for k in ("env","policy","rollout","geometry_flow","inference"))
    n = rc["num_episodes"] if a.episodes is None else a.episodes
    if type(n) is not int or n < 1:
        raise ValueError("Positive episode count required")
    device = a.device or fc["device"]
    stop = ic.get("stop_on_ood", True) and not a.shadow
    decision = ManualNLLStop(ic.get("left_nll_threshold"),ic.get("right_nll_threshold"),ic.get("nll_consecutive",1))
    monitor = GeometryMonitor(a.model_dir or fc["model_dir"], device, cfg["da3"]["device"],
                              capture=a.live_view or a.record_video,
                              inference_stride=a.inference_stride if a.inference_stride is not None else ic["inference_stride"])
    policy, spec, _ = load_inference_policy(a.checkpoint or pc["checkpoint_path"],
        device=a.device or pc["device"], weights=pc.get("weights","raw"),
        n_action_steps=pc.get("n_action_steps"),num_inference_steps=pc.get("num_inference_steps"))
    validate_monitor(monitor, spec, ec)
    print(f"[FLOW] checkpoint={monitor.checkpoint_mode} temporal={monitor.contract['temporal']} inference_stride={monitor.history.inference_stride}",flush=True)
    print(f"[OOD] limits={decision.limits} consecutive={decision.consecutive} stop_on_ood={stop}",flush=True)
    out = Path(a.output).expanduser()
    out.mkdir(parents=True,exist_ok=False)
    print(f"[OUTPUT] directory={out} live_view={a.live_view} record_video={a.record_video}",flush=True)
    seed = rc.get("seed")
    seed_inference(seed)
    results = []
    class StageAdapter(DuoBenchAdapter):
        def reset(self, **kwargs):
            obs,info=super().reset(**kwargs)
            self.monitor_stage=info.get("stage")
            return obs,info
        def step(self,action):
            result=super().step(action)
            self.monitor_stage=result[-1].get("stage")
            return result

    with live_overlay(a.live_view,ec) as overlay:
        env=create_duobench_env(ec)
        try:
            adapter=StageAdapter(env,spec,ec["camera_map"],binarize_state_gripper=ec.get("binarize_state_gripper",True),
                                 gripper_threshold=ec.get("gripper_threshold",.9))
            for ep in range(n):
                monitor.reset()
                decision.reset()
                pending=None
                with EpisodeRecording(out/f"episode_{ep:06d}",ec["frequency"],monitor.meta["roi"],decision.limits,
                                      record_video=a.record_video,live_view=a.live_view) as recording:
                    def publish(step):
                        if overlay:
                            latest=recording.sample
                            label="N/A" if latest is None else str(latest["step"])
                            values=[]
                            for side in ("left","right"):
                                hist=recording.history[side]
                                last="N/A" if not hist else f"{hist[-1][1]:.2f}"
                                values.append(f"{last} / {decision.limits[side]}")
                            write_packet(overlay.path,recording.display_panel(step),
                                ("Geometry Flow status\nEpisode / step / monitor\nLeft NLL / limit\nRight NLL / limit\nOOD arms",
                                 f"{recording.status}\n{ep} / {step} / {label}\n{values[0]}\n{values[1]}\n{','.join(recording.arms) or '-'}"))
                    def on_frame(obs,step,chunk):
                        nonlocal pending
                        raw=adapter.last_raw_observation
                        recording.on_frame(raw,step,adapter.monitor_stage)
                        if not monitor.needs_observation(step):
                            if step==0:
                                publish(step)
                            return None
                        started=time.perf_counter()
                        score=monitor.observe(monitor_observation(raw,spec,ec["camera_map"]),step)
                        ms=(time.perf_counter()-started)*1000
                        sample=monitor.last_sample if monitor.last_sample is not None and monitor.last_sample["step"]==step else None
                        if score is None:
                            if sample is not None:
                                recording.on_sample(step,sample["score"],sample,adapter.monitor_stage,ms,chunk=chunk)
                                publish(step)
                            elif step==0:
                                publish(step)
                            return None
                        judged=decision.update(score)
                        arms=tuple(judged["ood_arms"])
                        if arms and stop and pending is None:
                            pending=OODEvent(step,arms,score["left_nll"],score["right_nll"])
                        if pending is not None:
                            recording.set_status("OOD PENDING",pending.arms)
                        elif arms:
                            recording.set_status("OOD SHADOW",arms)
                        else:
                            recording.set_status("RUNNING")
                        recording.on_sample(step,score,sample,adapter.monitor_stage,ms,chunk=chunk)
                        publish(step)
                        print(f"[DETECT] ep={ep} step={step} L={score['left_nll']:.3f} R={score['right_nll']:.3f} arms={arms} {ms:.1f}ms",flush=True)
                        return pending if pending is not None and pending.env_step==step else None
                    def on_stop(event,step):
                        recording.set_status("OOD STOP",event.arms)
                        publish(step)
                        print(f"[STOP] OOD step={event.env_step} stop_step={step} arms={event.arms}",flush=True)
                    result=run_single_episode_monitored(adapter,policy,spec,
                        execute_steps=rc["execute_steps"],max_env_steps=rc["max_env_steps"],
                        post_success_steps=rc.get("post_success_steps",0),seed=None if seed is None else seed+ep,
                        deterministic=pc.get("deterministic",True),on_frame_with_chunk=on_frame,on_stop=on_stop)
                results.append(result)
                print(f"[EPISODE {ep+1}/{n}] {result}",flush=True)
        finally:
            env.close()
    print(f"[SUMMARY] success={sum(x['success'] for x in results)}/{n} ood_stopped={sum(x['ood_stopped'] for x in results)}",flush=True)

if __name__ == "__main__":
    main()
