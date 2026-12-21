"""Closed-loop P0 routing with a paused Base clock and a continuous simulator."""
import glob
from pathlib import Path
import sys
import time
import numpy as np

from . import evaluate
from .history_restore import FrozenHistory
from .reverse_trajectory import reverse
from .router import Completion, compose, route_for
from .metrics import snapshot
from ..collection.p0 import P0Motion
from ..collection.oracle import RecoveryFailure
from ..collection.privileged import Scene


def resolve_checkpoint(cfg, parser):
    """Resolve the recovery model before loading CUDA or saving the run config."""
    policy = cfg["routing"]["policies"]["recovery_left"]
    pattern = policy.get("checkpoint_path")
    if not pattern:
        parser.error("Set routing.policies.recovery_left.checkpoint_path in the evaluation YAML")
    path = Path(pattern).expanduser()
    if "*" in pattern:
        candidates = [p for p in map(Path, glob.iglob(str(path))) if p.is_file()]
        if not candidates:
            parser.error(f"No recovery checkpoint matches {pattern}. Check the YAML path.")
        path = max(candidates, key=lambda p: p.parent.parent.name)
    if not path.is_file():
        parser.error(f"Recovery checkpoint not found: {path}")
    policy["checkpoint_path"] = str(path.resolve())
    print(f"[RECOVERY LEFT] checkpoint={policy['checkpoint_path']}", flush=True)


def validate(cfg, parser):
    r, rc, ic = cfg["routing"], cfg["rollout"], cfg["inference"]
    rev = r["reverse_trajectory"]
    if (not r["enabled"] or r["resume_base_policy"] is not True
            or cfg["recovery"]["anchor"]["mode"] != "fixed_p0"
            or not cfg["recovery"]["return_to_p0"]):
        parser.error("Closed loop requires fixed P0 return and Base resumption")
    if (rc["execute_steps"] < 1 or ic["inference_stride"] < 1
            or ic["inference_stride"] % rc["execute_steps"]):
        parser.error("Use inference_stride divisible by Base execute_steps for exact OOD replay")
    if (type(rev["settle_steps"]) is not int or rev["settle_steps"] < 1
            or not 0 < rev["joint_tolerance"] < float("inf")):
        parser.error("Invalid reverse trajectory settings")


class Episode(evaluate.TakeoverAdapter):
    """Each native rollout starts with fresh policy history. Only the first resets physics."""
    def __init__(self, adapter, key, limit):
        super().__init__(adapter, key)
        self.limit = limit
        self.reward = 0.
        self.success = False

    def reset(self, **kwargs):
        if self.observation is None:
            return super().reset(**kwargs)
        return self.observation, self.info

    def step(self, action, *, phase="base"):
        if self.step_count >= self.limit:
            raise RecoveryFailure("episode_budget")
        result = super().step(action, phase=phase)
        self.reward += self.last_reward
        self.success |= bool(self.info.get("success"))
        return result


def recover(env, model, cfg, hold, original, attempt, chunks, frame):
    routing, rec = cfg["routing"], cfg["recovery"]
    scene = Scene(env, rec)
    outbound = [original.copy()]
    if attempt["number_at_stop"] > 1:
        outbound.append(env.observation[env.state_key][:7].copy())

    def on_step(k, info):
        env.trace[-1]["phase"] = motion.phase
        if motion.phase.startswith("P0_"):
            outbound.append(motion.q())
        frame(motion.phase)

    motion = P0Motion(env, scene, rec, env.observation, hold, None, on_step=on_step)
    obs = motion.approach()
    attempt.update(policy_start_step=env.step_count, outbound_samples=len(outbound))
    model.reset(obs)
    q0 = np.asarray(rec["anchor"]["resolved"]["joints_rad"])
    gate = Completion({"left": q0}, routing["completion"])
    if routing["oracle_metrics"]:
        attempt["oracle_start"] = snapshot(env.env, routing)
    while gate.steps < routing["max_recovery_steps"]:
        pred = model.chunk()
        commands = compose(attempt["route"], hold, {"recovery_left": pred}, routing["execute_steps"])
        chunks.append(dict(step=env.step_count, predicted=pred.tolist(), composed=commands.tolist()))
        for command in commands:
            obs, _, terminal, truncated, _ = env.step(command, phase="RECOVERY")
            frame("RECOVERY")
            model.observe(obs)
            if terminal or truncated:
                raise RecoveryFailure("native_terminal")
            done = gate.update(obs[env.state_key])
            attempt["recovery_steps"] = gate.steps
            if done or gate.steps >= routing["max_recovery_steps"]:
                break
        if done:
            break
    if not done:
        raise RecoveryFailure("recovery_timeout")
    attempt.update(completion="gate_complete", reverse_start_step=env.step_count)
    if routing["oracle_metrics"]:
        end = snapshot(env.env, routing)
        dz = end["object_position"][2] - attempt["oracle_start"]["object_position"][2]
        attempt["verified_return"] = attempt["verified_lift"] = bool(
            end["left_grasped"] and dz >= rec["grasp"]["min_lift_height"])
    # Re-read measured state following model control. Screen from the new scene.
    motion = P0Motion(env, Scene(env, rec), rec, obs, hold, None, on_step=on_step)
    attempt["return_joint_error"] = reverse(motion, outbound, routing["reverse_trajectory"])
    attempt["oracle_grasp_held"] = bool(motion.scene.grasped())
    if routing["oracle_metrics"]:
        attempt["oracle_end"] = snapshot(env.env, routing)


def evaluate_episode(adapter, base, learned, monitor, decision, cfg, seed, *, display=None, trace=None):
    from arbim.geometry_flow.decision import OODEvent
    from arbim.rollout.monitored import run_single_episode_monitored
    from arbim.rollout.monitoring.observation import monitor_observation

    routing, rc = cfg["routing"], cfg["rollout"]
    env = Episode(adapter, base.spec["state_key"], rc["max_env_steps"])
    attempts, events, segments, chunks = [], [], [], []
    if trace is not None:
        trace.update(steps=env.trace, recovery_chunks=chunks, recoveries=attempts, events=events)
    monitor.reset()
    decision.reset()
    clock = 0
    chunk_offset = 0

    def finish(reason):
        success = bool(env.success or (env.info or {}).get("success"))
        return dict(reason="success" if success else reason, success=success, native_success=success,
                    steps=env.step_count, monitor_step=clock, events=events, recoveries=attempts,
                    base_segments=segments, **{"return": env.reward})

    def score_frame(tick, chunk, frozen=None):
        start = time.perf_counter()
        data = monitor_observation(env.last_raw_observation, base.spec, cfg["env"]["camera_map"])
        score = frozen.replace_last(monitor, data) if frozen else monitor.observe(data, tick)
        ms = 1000 * (time.perf_counter() - start)
        arms = ()
        if score is not None:
            if frozen:
                # One immediate threshold test, independent of Base consecutive counters.
                arms = tuple(s for s, threshold in decision.limits.items()
                             if threshold is not None and score[s + "_nll"] > threshold)
            else:
                judged = decision.update(score)
                arms = tuple(judged["ood_arms"])
            if trace is not None:
                trace.setdefault("flow_scores", []).append(dict(
                    step=env.step_count, monitor_step=tick, chunk=chunk, monitor_ms=ms,
                    recheck=frozen is not None, **score,
                    **({"ood_arms": list(arms)} if frozen else judged)))
            print(f"[{'RECHECK' if frozen else 'FLOW'}] env={env.step_count} "
                  f"monitor={tick} score={score} arms={arms}", flush=True)
        if display:
            sample = monitor.last_sample
            if sample is not None and sample["step"] != tick:
                sample = None
            if score is not None or sample is not None:
                display.status("RECHECK" if frozen else ("OOD STOP" if arms else "RUNNING"),
                               env.step_count, arms)
                display.sample(env.step_count, score if score is not None else sample["score"],
                               sample, env.info.get("stage"), ms, chunk=chunk)
        return score, arms

    def base_frame(obs, step, chunk):
        if step == 0 and segments:
            return None  # Already recorded and rescored the handback frame.
        tick = clock + step
        env.trace[-1]["monitor_step"] = tick
        if display:
            display.frame(env.last_raw_observation, env.step_count, env.info.get("stage"))
            if step == 0:
                display.status("WARMUP", 0)
            elif step == 1 and segments:
                display.status("BASE RESUMED", env.step_count)
        if not monitor.needs_observation(tick):
            return None
        score, arms = score_frame(tick, chunk_offset + chunk)
        if arms:
            events.append(dict(step=env.step_count, monitor_step=tick, arms=list(arms), score=score))
            return OODEvent(step, arms, score["left_nll"], score["right_nll"])
        return None

    def frame(phase):
        if display:
            display.p0_frame(env.last_raw_observation, env.step_count, env.info.get("stage"), phase, arms)

    while env.step_count < env.limit:
        native = run_single_episode_monitored(
            env, base.policy, base.spec, execute_steps=rc["execute_steps"],
            max_env_steps=env.limit-env.step_count, post_success_steps=rc.get("post_success_steps", 0),
            seed=seed, deterministic=base.deterministic, on_frame_with_chunk=base_frame)
        segments.append(native)
        clock += native["episode_steps"]
        chunk_offset += native["episode_steps"] // rc["execute_steps"]
        if not native["ood_stopped"] or env.success:
            return finish(native["stop_reason"])
        event = events[-1]
        if event["step"] != env.step_count or event["monitor_step"] != clock:
            raise RuntimeError("OOD and stop frames differ")
        arms, before = tuple(event["arms"]), event["score"]
        if env.last_action is None or not route_for(arms, routing):
            return finish("ood_unrouted")
        frozen = FrozenHistory(monitor, clock)
        original = env.observation[env.state_key][:7].copy()
        hold = env.last_action.copy()
        hold[[7, 15]] = np.clip(hold[[7, 15]], 0., 1.)
        event.update(left_joints=original.tolist(), right_hold=hold[8:].tolist(),
                     history_steps=list(range(clock-monitor.history.span, clock+1, monitor.history.stride)))
        print(f"[OOD STOP] env={env.step_count} monitor={clock} arms={arms}", flush=True)
        time.sleep(routing.get("ood_pause_seconds", 5.))
        for number in range(1, routing["max_attempts"] + 1):
            if len(attempts) >= routing["max_attempts"]:
                return finish("attempt_limit")
            item = dict(ood_step=event["step"], start_step=env.step_count, monitor_step=clock,
                        number_at_stop=number, route=route_for(arms, routing), completion=None,
                        nll_before_recovery=before, resumed=False)
            attempts.append(item)
            try:
                recover(env, learned["recovery_left"], cfg, hold, original, item, chunks, frame)
            except RecoveryFailure as exc:
                item.update(failure_reason=str(exc), end_step=env.step_count,
                            failure_phase=env.trace[-1]["phase"])
                return finish(str(exc))
            decision.reset()
            score, arms = score_frame(clock, chunk_offset, frozen)
            item.update(end_step=env.step_count, nll_after_recovery=score, recheck_arms=list(arms))
            item["delta_nll"] = {s: before[s + "_nll"] - score[s + "_nll"] for s in ("left", "right")}
            env.trace[-1].update(monitor_step=clock, recheck=score)
            if not arms:
                if env.step_count >= env.limit:
                    return finish("episode_budget")
                item["resumed"] = True
                if display:
                    display.p0_active = False
                    display.status("RECHECK ID", env.step_count)
                print(f"[BASE RESUMED] env={env.step_count} monitor={clock}", flush=True)
                break
            if item["oracle_grasp_held"]:
                return finish("recheck_ood_while_holding")
            if not route_for(arms, routing):
                return finish("ood_unrouted")
            if len(attempts) >= routing["max_attempts"]:
                return finish("attempt_limit")
            before = score
    return finish("episode_budget")


if __name__ == "__main__":
    evaluate.main(closed_loop=sys.modules[__name__])
