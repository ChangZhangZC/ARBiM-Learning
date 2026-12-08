"""CPU tests with stand-ins for DA3, encoder and Flow; no simulation or weights."""
import numpy as np
import pytest
import torch
from experiments.geometry_flow_dense_history.detector import GeometryMonitor, positive_int


def make_monitor(t=8, k=1, d=16, geometry_history=True, capture=True):
    monitor = GeometryMonitor.__new__(GeometryMonitor)
    monitor.window_size, monitor.sampling_stride = t, k
    monitor.inference_stride, monitor.span = d, (t-1)*k
    monitor.geometry_history, monitor.capture = geometry_history, capture
    monitor.device = torch.device("cpu")
    monitor.expert = {"state_key":"q", "camera_keys":{"left":"l","right":"r"},
                      "rgb_shapes":{"left":[2,2,3],"right":[2,2,3]}}
    monitor.meta = {"state_dim":1,"roi":{"left":None,"right":None}}
    monitor.params = {"joint_mean":np.zeros(1,dtype=np.float32),
                      "joint_std":np.ones(1,dtype=np.float32)}
    for side in ("left","right"):
        monitor.params.update({side+"_pca_mean":np.zeros(1,dtype=np.float32),
                               side+"_components":np.ones((1,1),dtype=np.float32),
                               side+"_mean":np.zeros(1,dtype=np.float32),
                               side+"_std":np.ones(1,dtype=np.float32)})
    calls, windows = [], []

    def depth(rgb):
        calls.append(int(rgb[0,0,0]))
        return rgb[:,:,0].astype(np.float32)

    def encoder(d, roi):
        return np.array([[d[0,0]]],dtype=np.float32)

    class Flow:
        def scores(self, left, right, joint):
            windows.append(tuple(x.cpu().numpy().copy() for x in (left,right,joint)))
            return {"left":torch.tensor([1.]),"right":torch.tensor([2.])}

    monitor.depth, monitor.encoder, monitor.model = depth, encoder, Flow()
    monitor.reset()
    return monitor, calls, windows


def observation(step):
    return {"q":np.array([step],dtype=np.float32),
            "l":np.full((2,2,3),step,dtype=np.uint8),
            "r":np.full((2,2,3),step+100,dtype=np.uint8)}


@pytest.mark.parametrize("geometry_history", [True,False])
def test_default_schedule_and_call_count(geometry_history):
    m, calls, windows = make_monitor(geometry_history=geometry_history)
    for step in range(33):
        before = len(calls)
        score = m.observe(observation(step),step)
        if step not in (16,32):
            assert score is None and len(calls)==before
            continue
        assert score == {"ready":True,"left_nll":1.,"right_nll":2.}
        assert len(calls)-before == (16 if geometry_history else 2)
        expected = np.arange(step-7,step+1)
        left,right,q = windows[-1]
        np.testing.assert_array_equal(q[0,:,0],expected)
        np.testing.assert_array_equal(left[0,:,0],expected if geometry_history else np.repeat(step,8))
        np.testing.assert_array_equal(right[0,:,0],left[0,:,0]+100)
        assert m.last_sample["step"]==step
        assert m.last_sample["depth"]["left"][0,0]==step
        assert len(m.frames)<=8
    assert len(windows)==2


def test_overlap_reuses_features():
    m,calls,windows=make_monitor(d=4)
    for step in range(13):
        m.observe(observation(step),step)
    assert len(windows)==2  # at 8,12
    assert len(calls)==24  # 8+4 new frames per wrist
    assert sorted(calls)==list(range(1,13))+list(range(101,113))


def test_non_multiple_history_and_detection_strides():
    m,calls,windows=make_monitor(t=3,k=3,d=4)
    for step in range(13):
        m.observe(observation(step),step)
    np.testing.assert_array_equal(windows[0][2][0,:,0],[2,5,8])
    np.testing.assert_array_equal(windows[1][2][0,:,0],[6,9,12])
    np.testing.assert_array_equal(windows[0][0][0,:,0],[2,5,8])
    assert len(calls)==12
    m.reset()
    assert m.last_sample is None and not m.frames
    assert m.observe(observation(0),0) is None
    with pytest.raises(ValueError,match="consecutive"):
        m.observe(observation(2),2)


def test_single_frame_without_capture():
    m,calls,windows=make_monitor(t=1,d=16,capture=False)
    assert m.observe(observation(0),0)["ready"]
    assert len(calls)==2 and m.last_sample is None


@pytest.mark.parametrize("bad",[0,-1,True,1.5,"16",None])
def test_invalid_inference_stride(bad):
    with pytest.raises(ValueError):
        positive_int(bad,"inference_stride")
