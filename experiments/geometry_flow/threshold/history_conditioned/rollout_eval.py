"""History-conditioned Hinge-Chest OOD evaluation; pinned threshold rollout reused."""
import argparse
from contextlib import nullcontext
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np

from ...eval import configure_recording_gl, monitor_observation
from ..rollout_eval import publish_threshold
from .threshold import HistoryThreshold, monitor_history


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollout-config",default="experiments/da3/hinge_chest_da3.yaml")
    p.add_argument("--model-dir",required=True)
    p.add_argument("--bank",required=True,help="History calibration bank .npz")
    p.add_argument("--shadow",action="store_true",help="Log single violations without stopping; for uncensored evaluation")
    p.add_argument("--output",required=True)
    p.add_argument("--checkpoint")
    p.add_argument("--episodes",type=int)
    p.add_argument("--device",default="cuda:0")
    p.add_argument("--live-view",action="store_true",help="Overlay chunk-aligned NLL and DA3 depth in native MuJoCo GUI")
    p.add_argument("--record-video",action="store_true",help="Save synchronized environment-step MP4s and chunk telemetry (independent of live view)")
    args=p.parse_args()
    configure_recording_gl(args.record_video)
    # Keep all model/simulator imports after GL backend selection.
    from ...common import load_config, write_json
    from ...detector import GeometryMonitor, resolve_checkpoint_mode
    from ...viewer import live_overlay
    from ...recording import EpisodeRecording, SceneRenderer
    from ..rollout import run_single_episode_threshold
    from arbim.envs.duobench import DuoBenchAdapter,create_duobench_env
    from arbim.policy.inference_rl100_dp2d import load_inference_policy,seed_inference
    import sys
    if args.record_video and sys.platform.startswith("linux"):
        print("[RECORD] MUJOCO_GL=egl PYOPENGL_PLATFORM=egl",flush=True)
    cfg=load_config(args.rollout_config)
    ec,pc,rc=(cfg[k] for k in ("env","policy","rollout"))
    band = HistoryThreshold.load(args.bank)
    mode = resolve_checkpoint_mode(args.model_dir)
    saved_contract = json.loads((Path(args.model_dir) / "contract.json").read_text())
    band.verify_model(args.model_dir, mode, saved_contract["temporal"])
    monitor=GeometryMonitor(args.model_dir,args.device,cfg["da3"]["device"],capture=args.live_view or args.record_video)
    if monitor.checkpoint_mode != mode or monitor.contract != saved_contract:
        raise ValueError("Model contract changed during initialization")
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
                                      "checkpoint_sha256":band.artifact["checkpoint_sha256"],
                                      "history_bank_path":str(Path(args.bank).resolve()),
                                      "history_bank_sha256":hashlib.sha256(Path(args.bank).read_bytes()).hexdigest(),
                                      "history_radius":band.radius,"min_neighbors":band.min_neighbors,
                                      "shadow":args.shadow,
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
                    if overlay:
                        overlay.reset()
                    path=out/f"episode_{ep:06d}.csv"
                    history_steps, histories = [], []
                    record_context=EpisodeRecording(out/f"episode_{ep:06d}",ec["frequency"],
                                                    monitor.meta["roi"],scene) if scene else nullcontext(None)
                    with record_context as recording, path.open("w",newline="") as f:
                        writer=csv.DictWriter(f,fieldnames=["chunk_index","env_step","ready","left_nll","right_nll","monitor_ms",
                            "left_threshold","right_threshold","left_status","right_status","ood_arms",
                            "neighbor_count","nearest_distance","neighbors"])
                        writer.writeheader()
                        def on_chunk(raw,step,chunk):
                            start=time.perf_counter()
                            # Dataset-aligned observation, not native unresized RGB.
                            score=monitor.observe(monitor_observation(raw,spec,ec["camera_map"]),step)
                            history = monitor_history(monitor, step, score["ready"])
                            decision=band.decide(step,score,history)
                            if history is not None:
                                history_steps.append(step)
                                histories.append(history.copy())
                            monitor_ms=(time.perf_counter()-start)*1000
                            writer.writerow({"chunk_index":chunk,"env_step":step,**score,
                                             "monitor_ms":monitor_ms,**decision,
                                             "ood_arms":",".join(decision["ood_arms"]),
                                             "neighbors":json.dumps(decision["neighbors"])})
                            f.flush()
                            if recording:
                                recording.on_chunk(monitor.last_sample,chunk,adapter.monitor_stage,monitor_ms)
                            if overlay:
                                publish_threshold(overlay,monitor.last_sample,monitor.meta["roi"],
                                                  ep,chunk,adapter.monitor_stage,monitor_ms,decision)
                            print(f"[OOD] ep={ep} step={step} "
                                  f"left={score['left_nll']}/{decision['left_threshold']} ({decision['left_status']}) "
                                  f"right={score['right_nll']}/{decision['right_threshold']} ({decision['right_status']}) "
                                  f"neighbors={decision['neighbor_count']} distance={decision['nearest_distance']}",flush=True)
                            return () if args.shadow else tuple(decision["ood_arms"])
                        def on_frame(observation,step):
                            recording.on_frame(adapter.last_raw_observation,step,adapter.monitor_stage)
                        result=run_single_episode_threshold(adapter,policy,spec,
                             execute_steps=rc["execute_steps"],max_env_steps=rc["max_env_steps"],
                             post_success_steps=rc.get("post_success_steps",0),
                             seed=None if seed is None else seed+ep,
                             deterministic=pc.get("deterministic",True),on_chunk=on_chunk,
                             on_frame=on_frame if recording else None)
                    with (out/f"history_{ep:06d}.npz").open("xb") as f:
                        np.savez_compressed(f, env_steps=np.asarray(history_steps,dtype=np.int64),
                            histories=np.asarray(histories,dtype=np.float32).reshape(
                                -1,tc["window_size"],band.artifact["state_dim"]))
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
