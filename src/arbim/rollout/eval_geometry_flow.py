"""Evaluate IL policy with independent Geometry Flow detection and manual limits."""
import argparse
from pathlib import Path
import time
import yaml

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", "--rollout-config", default="configs/rollout/hinge_chest_flow.yaml")
    p.add_argument("--model-dir")
    p.add_argument("--checkpoint")
    p.add_argument("--output", required=True)
    p.add_argument("--device")
    p.add_argument("--episodes", type=int)
    p.add_argument("--inference-stride", type=int)
    p.add_argument("--shadow", action="store_true")
    return p.parse_args()

def main():
    a = parse_args()
    from arbim.envs.duobench import DuoBenchAdapter, create_duobench_env
    from arbim.policy.inference_rl100_dp2d import load_inference_policy, seed_inference
    from arbim.geometry_flow.detector import GeometryMonitor
    from arbim.geometry_flow.decision import ManualNLLStop, OODEvent
    from arbim.rollout.monitored import run_single_episode_monitored
    from arbim.rollout.monitoring.observation import monitor_observation, validate_monitor

    cfg = yaml.safe_load(Path(a.config).read_text())
    ec, pc, rc, fc, ic = (cfg[k] for k in ("env","policy","rollout","geometry_flow","inference"))
    n = rc["num_episodes"] if a.episodes is None else a.episodes
    if type(n) is not int or n < 1:
        raise ValueError("Positive episode count required")
    device = a.device or fc["device"]
    stop = ic.get("stop_on_ood", True) and not a.shadow
    decision = ManualNLLStop(ic.get("left_nll_threshold"),ic.get("right_nll_threshold"),ic.get("nll_consecutive",1))
    monitor = GeometryMonitor(a.model_dir or fc["model_dir"], device, cfg["da3"]["device"],
                              inference_stride=a.inference_stride if a.inference_stride is not None else ic["inference_stride"])
    policy, spec, _ = load_inference_policy(a.checkpoint or pc["checkpoint_path"],
        device=a.device or pc["device"], weights=pc.get("weights","raw"),
        n_action_steps=pc.get("n_action_steps"),num_inference_steps=pc.get("num_inference_steps"))
    validate_monitor(monitor, spec, ec)
    print(f"[FLOW] checkpoint={monitor.checkpoint_mode} temporal={monitor.contract['temporal']} inference_stride={monitor.history.inference_stride}",flush=True)
    print(f"[OOD] limits={decision.limits} consecutive={decision.consecutive} stop_on_ood={stop}",flush=True)
    out = Path(a.output)
    out.mkdir(parents=True,exist_ok=False)
    seed = rc.get("seed")
    seed_inference(seed)
    env = create_duobench_env(ec)
    results = []
    try:
        adapter = DuoBenchAdapter(env,spec,ec["camera_map"],binarize_state_gripper=ec.get("binarize_state_gripper",True),
                                  gripper_threshold=ec.get("gripper_threshold",.9))
        for ep in range(n):
            monitor.reset()
            decision.reset()
            def on_frame(obs, step):
                if not monitor.needs_observation(step):
                    return None
                started = time.perf_counter()
                score = monitor.observe(monitor_observation(adapter.last_raw_observation,spec,ec["camera_map"]),step)
                if score is None:
                    return None
                judged = decision.update(score)
                ms = (time.perf_counter()-started)*1000
                print(f"[DETECT] ep={ep} step={step} L={score['left_nll']:.3f} R={score['right_nll']:.3f} arms={judged['ood_arms']} {ms:.1f}ms",flush=True)
                if stop and judged["ood_arms"]:
                    return OODEvent(step,tuple(judged["ood_arms"]),score["left_nll"],score["right_nll"])
                return None
            result = run_single_episode_monitored(adapter,policy,spec,
                execute_steps=rc["execute_steps"],max_env_steps=rc["max_env_steps"],
                post_success_steps=rc.get("post_success_steps",0),seed=None if seed is None else seed+ep,
                deterministic=pc.get("deterministic",True),on_frame=on_frame)
            results.append(result)
            print(f"[EPISODE {ep+1}/{n}] {result}",flush=True)
    finally:
        env.close()
    print(f"[SUMMARY] success={sum(x['success'] for x in results)}/{n} ood_stopped={sum(x['ood_stopped'] for x in results)}",flush=True)

if __name__ == "__main__":
    main()
