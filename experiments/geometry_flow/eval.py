"""Hinge-Chest shadow evaluation with optional manual per-arm NLL stop."""
import argparse
from contextlib import nullcontext
import csv
import json
import os
import sys
from pathlib import Path
import time

def monitor_observation(raw, spec, camera_map):
    """Match raw expert state; never change the policy's gripper convention."""
    from arbim.envs.duobench import to_dataset_observation
    return to_dataset_observation(raw, spec, camera_map, binarize_state_gripper=False)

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


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollout-config",default="experiments/da3/hinge_chest_da3.yaml")
    p.add_argument("--model-dir",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--episodes",type=int)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--live-view",action="store_true",help="Overlay chunk-aligned NLL and DA3 depth in native MuJoCo GUI")
    p.add_argument("--record-video",action="store_true",help="Save synchronized environment-step MP4s and chunk telemetry (independent of live view)")
    p.add_argument("--left-nll-limit",type=float,help="Optional fixed left NLL upper limit")
    p.add_argument("--right-nll-limit",type=float,help="Optional fixed right NLL upper limit")
    p.add_argument("--nll-consecutive",type=int,default=1,help="Consecutive exceeding chunks on the same arm (default: 1)")
    args=p.parse_args()
    from .threshold.manual_stop import ManualNLLStop
    try:
        nll_stop=ManualNLLStop(args.left_nll_limit,args.right_nll_limit,args.nll_consecutive)
    except ValueError as exc:
        p.error(str(exc))
    configure_recording_gl(args.record_video)
    # Keep all model/simulator imports after GL backend selection.
    from .common import load_config, write_json
    from .detector import GeometryMonitor
    from .viewer import live_overlay
    from .recording import EpisodeRecording, SceneRenderer
    from arbim.envs.duobench import DuoBenchAdapter,create_duobench_env
    from arbim.policy.inference_rl100_dp2d import load_inference_policy,seed_inference
    from experiments.da3.rollout_da3 import run_single_episode_da3
    run_episode=run_single_episode_da3
    if nll_stop.enabled:
        from .threshold.rollout import run_single_episode_threshold
        run_episode=run_single_episode_threshold
    if args.record_video and sys.platform.startswith("linux"):
        print("[RECORD] MUJOCO_GL=egl PYOPENGL_PLATFORM=egl",flush=True)
    cfg=load_config(args.rollout_config)
    ec,pc,rc=(cfg[k] for k in ("env","policy","rollout"))
    monitor=GeometryMonitor(args.model_dir,args.device,cfg["da3"]["device"],capture=args.live_view or args.record_video)
    print(f"[FLOW] checkpoint={monitor.checkpoint_mode}",flush=True)
    tc=monitor.contract["temporal"]
    if rc["execute_steps"]!=tc["sampling_stride"] or ec["frequency"]!=tc["rollout_frequency"]:
        raise ValueError("Rollout timing differs from trained Flow contract")
    policy,spec,_=load_inference_policy(args.checkpoint or pc["checkpoint_path"],
                                        device=args.device,weights=pc.get("weights","raw"),
                                        n_action_steps=pc.get("n_action_steps"),
                                        num_inference_steps=pc.get("num_inference_steps"))
    expert=monitor.expert
    if expert["state_key"]!=spec["state_key"] or monitor.meta["state_dim"]!=spec["state_dim"]:
        raise ValueError("Expert/checkpoint state mismatch")
    names=expert["state_names"]
    if isinstance(names,dict):
        names=names.get("state_names")
    if names and tuple(names)!=tuple(spec.get("state_names",())):
        raise ValueError("Expert/checkpoint joint order mismatch")
    for side in ("left","right"):
        key=expert["camera_keys"][side]
        if ec["camera_map"].get(key)!=f"{side}_wrist":
            raise ValueError("Expert/rollout wrist mapping mismatch")
        c,h,w=spec["camera_shapes"][key]
        if [h,w,c]!=expert["rgb_shapes"][side]:
            raise ValueError("Expert/checkpoint RGB resolution mismatch")
    n=args.episodes if args.episodes is not None else rc["num_episodes"]
    if n<1:
        raise ValueError("Positive episode count required")
    out=Path(args.output)
    out.mkdir(parents=True,exist_ok=False)
    write_json(out/"run_config.json",{"rollout":cfg,"model_contract":monitor.contract,
                                      "model_dir":str(Path(args.model_dir).resolve()),
                                      "checkpoint":args.checkpoint or pc["checkpoint_path"],
                                      "flow_checkpoint":monitor.checkpoint_mode,
                                      **({"manual_nll_stop":{"left_limit":args.left_nll_limit,
                                          "right_limit":args.right_nll_limit,
                                          "consecutive":args.nll_consecutive}} if nll_stop.enabled else {}),
                                      "monitor_binarize_state_gripper":False,"live_view":args.live_view,"record_video":args.record_video,
                                      "render_backend_env":{"MUJOCO_GL":os.environ.get("MUJOCO_GL"),
                                                            "PYOPENGL_PLATFORM":os.environ.get("PYOPENGL_PLATFORM")}})
    seed=rc.get("seed")
    seed_inference(seed)
    class StageAdapter(DuoBenchAdapter):
        def reset(self, **kwargs):
            observation,info=super().reset(**kwargs)
            self.monitor_stage=info.get("stage")
            return observation,info
        def step(self, action):
            result=super().step(action)
            self.monitor_stage=result[-1].get("stage")
            return result
    with live_overlay(args.live_view,ec) as overlay:
        env=create_duobench_env(ec)
        scene=None
        try:
            if args.record_video:
                scene=SceneRenderer(env)
            adapter=(StageAdapter if overlay or args.record_video else DuoBenchAdapter)(env,spec,ec["camera_map"],
                                   binarize_state_gripper=ec.get("binarize_state_gripper",True),
                                   gripper_threshold=ec.get("gripper_threshold",.9))
            with (out/"episodes.jsonl").open("w") as log:
                for ep in range(n):
                    monitor.reset()
                    nll_stop.reset()
                    if overlay:
                        overlay.reset()
                    path=out/f"episode_{ep:06d}.csv"
                    record_context=EpisodeRecording(out/f"episode_{ep:06d}",ec["frequency"],
                                                    monitor.meta["roi"],scene) if scene else nullcontext(None)
                    with record_context as recording, path.open("w",newline="") as f:
                        fields=["chunk_index","env_step","ready","left_nll","right_nll","monitor_ms"]
                        if nll_stop.enabled:
                            fields += ["left_threshold","right_threshold","left_consecutive","right_consecutive",
                                       "left_status","right_status","ood_arms"]
                        writer=csv.DictWriter(f,fieldnames=fields)
                        writer.writeheader()
                        def on_chunk(raw,step,chunk):
                            start=time.perf_counter()
                            # Dataset-aligned observation, not native unresized RGB.
                            score=monitor.observe(monitor_observation(raw,spec,ec["camera_map"]),step)
                            decision=nll_stop.update(score) if nll_stop.enabled else None
                            monitor_ms=(time.perf_counter()-start)*1000
                            telemetry={"chunk_index":chunk,"env_step":step,**score,"monitor_ms":monitor_ms}
                            if decision is not None:
                                telemetry.update(decision)
                                telemetry["ood_arms"]=",".join(decision["ood_arms"])
                            writer.writerow(telemetry)
                            f.flush()
                            if recording:
                                recording.on_chunk(monitor.last_sample,chunk,adapter.monitor_stage,monitor_ms)
                            if overlay:
                                if decision is None:
                                    overlay.publish(monitor.last_sample,monitor.meta["roi"],
                                                    ep,chunk,adapter.monitor_stage,monitor_ms)
                                else:
                                    from .threshold.rollout_eval import publish_threshold
                                    publish_threshold(overlay,monitor.last_sample,monitor.meta["roi"],
                                                      ep,chunk,adapter.monitor_stage,monitor_ms,decision)
                            if decision is not None:
                                print(f"[NLL] ep={ep} step={step} "
                                      f"left={score['left_nll']}/{decision['left_threshold']} "
                                      f"({decision['left_consecutive']}/{args.nll_consecutive}) "
                                      f"right={score['right_nll']}/{decision['right_threshold']} "
                                      f"({decision['right_consecutive']}/{args.nll_consecutive}) "
                                      f"ood={decision['ood_arms']}",flush=True)
                                return tuple(decision["ood_arms"])
                        def on_frame(observation,step):
                            recording.on_frame(adapter.last_raw_observation,step,adapter.monitor_stage)
                        result=run_episode(adapter,policy,spec,
                             execute_steps=rc["execute_steps"],max_env_steps=rc["max_env_steps"],
                             post_success_steps=rc.get("post_success_steps",0),
                             seed=None if seed is None else seed+ep,
                             deterministic=pc.get("deterministic",True),on_chunk=on_chunk,
                             on_frame=on_frame if recording else None)
                    if nll_stop.enabled:
                        result["native_success"]=result["success"]
                        if result["stop_reason"]=="ood":
                            result["success"]=False
                    row={"episode_index":ep,**result}
                    log.write(json.dumps(row,allow_nan=False)+"\n")
                    log.flush()
                    print(row,flush=True)
        finally:
            try:
                if scene is not None:
                    scene.close()
            finally:
                env.close()

if __name__=="__main__":
    main()
