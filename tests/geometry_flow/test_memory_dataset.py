import numpy as np
from arbim.geometry_flow.dataset import GeometryDataset
from arbim.training.train_geometry_flow import resolve_epochs

def test_window_and_independent_epochs():
    frames = {0: {"left":np.arange(12,dtype=np.float32).reshape(6,2),
                  "right":np.zeros((6,2),np.float32),"joint":np.arange(6,dtype=np.float32)[:,None]}}
    meta = {"train_ids":[0],"expert":{"fps":30},"feature_dim":2,"state_dim":1}
    params = {"joint_mean":np.zeros(1),"joint_std":np.ones(1)}
    ds = GeometryDataset(frames,meta,params,{"window_size":3,"sampling_stride":2,"window_stride":1,"rollout_frequency":30},"train")
    assert len(ds)==2
    assert ds[0]["joint"].ravel().tolist()==[0,2,4]
    assert resolve_epochs({"left":1,"right":3})=={"left":1,"right":3}
