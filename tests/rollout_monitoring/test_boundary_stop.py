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


def test_chunk_index_independent_of_detection(monkeypatch):
    monkeypatch.setattr(monitored,"prepare_observation",lambda w,*a,**kw:w)
    monkeypatch.setattr(monitored,"predict",lambda *a,**kw:{"action":torch.zeros((1,4,1))})
    seen=[]
    def observe(obs,step,chunk):
        seen.append((step,chunk))
    monitored.run_single_episode_monitored(Adapter(),Policy(),{"state_key":"state","camera_keys":[],"action_dim":1},
        execute_steps=4,max_env_steps=10,on_frame_with_chunk=observe)
    assert seen==[(0,0),(1,0),(2,0),(3,0),(4,1),(5,1),(6,1),(7,1),(8,2),(9,2),(10,2)]


def test_chunk_index_at_ood_boundary(monkeypatch):
    monkeypatch.setattr(monitored,"prepare_observation",lambda w,*a,**kw:w)
    monkeypatch.setattr(monitored,"predict",lambda *a,**kw:{"action":torch.zeros((1,4,1))})
    seen=[]
    def observe(obs,step,chunk):
        seen.append((step,chunk))
        return OODEvent(step,("left",),10.,2.) if step==2 else None
    result=monitored.run_single_episode_monitored(Adapter(),Policy(),{"state_key":"state","camera_keys":[],"action_dim":1},
        execute_steps=4,max_env_steps=12,on_frame_with_chunk=observe)
    assert seen[-1]==(4,1)
    assert result["ood_step"]==2 and result["stop_step"]==4
