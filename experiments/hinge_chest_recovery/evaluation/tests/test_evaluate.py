from types import SimpleNamespace
import numpy as np
from experiments.hinge_chest_recovery.evaluation.evaluate import evaluate_episode


def test_takeover_hold_resume(monkeypatch):
    import arbim.rollout.monitoring.observation as observation
    monkeypatch.setattr(observation,"monitor_observation",lambda raw,*args:raw)

    class Env:
        def __init__(self):
            self.commands = []
            self.resets = 0
        def reset(self,seed=None):
            self.resets += 1
            self.last_raw_observation = {"observation.state": np.zeros(16,np.float32)}
            return self.last_raw_observation,{"stage":0,"success":False}
        def step(self,command):
            self.commands.append(command.copy())
            self.last_raw_observation = {"observation.state":command.copy()}
            success = len(self.commands) == 6
            return self.last_raw_observation,0.,success,False,{"stage":3 if success else 0,"success":success}

    class Runner:
        def __init__(self,arm):
            self.arm = arm
            self.spec = {"state_key":"observation.state"}
            self.resets = 0
        def reset(self,obs):
            self.resets += 1
        def observe(self,obs):
            pass
        def chunk(self):
            if self.arm == "left":
                out = np.zeros((3,8),np.float32)
                out[0,0] = .2
                return out
            out = np.full((4,16),.4,np.float32)
            out[:,:8] = 0.
            return out

    class Monitor:
        def __init__(self): self.resets=0
        def reset(self): self.resets+=1
        def needs_observation(self,step): return True
        def observe(self,obs,step):
            return {"left_nll":float(self.resets==1 and step==2),"right_nll":0.}

    class Decision:
        def reset(self): pass
        def update(self,v): return {"ood_arms":["left"] if v["left_nll"] else []}

    cfg = {"env":{"camera_map":{}}, "rollout":{"max_env_steps":20,"execute_steps":4,"post_success_steps":0},
           "inference":{"stop_on_ood":True}, "routing":{"enabled":True,"right_enabled":False,
           "policies":{"l":{"arm":"left"}},"routes":{"left_ood":{"left":"l","right":"hold"}},
           "execute_steps":3,"max_recovery_steps":10,"max_attempts":1,
           "completion":{"mode":"anchor","min_steps":1,"departure_joint_tol":.1,
                         "return_joint_tol":.01,"stable_steps":2,"closed_gripper_max":.1},
           "resume_base_policy":True,"oracle_metrics":False}}
    env,base,left,monitor = Env(),Runner(None),Runner("left"),Monitor()
    pauses = []
    def pause(seconds):
        assert len(env.commands) == 2
        assert left.resets == 0
        pauses.append(seconds)
    monkeypatch.setattr("experiments.hinge_chest_recovery.evaluation.evaluate.time.sleep", pause)
    result = evaluate_episode(env,base,{"l":left},monitor,Decision(),cfg,42)
    assert pauses == [5.0]
    assert result["success"] and result["steps"]==6
    assert env.resets==1 and monitor.resets==2 and left.resets==1
    assert result["recoveries"][0]["start_step"]==2
    assert result["recoveries"][0]["end_step"]==5
    assert result["recoveries"][0]["completion"]=="gate_complete"
    assert env.commands[2][0]==np.float32(.2)
    for a in env.commands[2:5]:
        np.testing.assert_array_equal(a[8:],env.commands[1][8:])
