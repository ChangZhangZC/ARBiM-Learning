import numpy as np
import torch
from arbim.rollout import monitored
from arbim.geometry_flow.decision import OODEvent

class Policy(torch.nn.Module):
    n_action_steps = 4
    n_obs_steps = 2
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))

class Adapter:
    def reset(self, seed=None):
        self.steps = 0
        return {"state":np.zeros(1,np.float32)}, {"success":False}
    def step(self, action):
        self.steps += 1
        return {"state":np.array([self.steps],np.float32)}, 0., False, False, {"success":False}

def test_latch_mid_chunk(monkeypatch):
    monkeypatch.setattr(monitored,"prepare_observation",lambda w,*a,**kw:w)
    monkeypatch.setattr(monitored,"predict",lambda *a,**kw:{"action":torch.zeros((1,4,1))})
    adapter = Adapter()
    result = monitored.run_single_episode_monitored(adapter,Policy(),{"state_key":"state","camera_keys":[],"action_dim":1},
        execute_steps=4,max_env_steps=12,on_frame=lambda obs,step: OODEvent(step,("left",),10.,2.) if step==2 else None)
    assert result["ood_step"]==2 and result["stop_step"]==4
    assert adapter.steps==4 and result["ood_stopped"] and not result["success"]
