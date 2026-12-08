import numpy as np
from arbim.geometry_flow.history import WindowHistory
from arbim.geometry_flow.decision import ManualNLLStop

def test_independent_strides():
    h = WindowHistory(8,16,8)
    ready=[]
    for step in range(129):
        if h.needs_sample(step):
            h.append(step,np.array([step]))
        if h.due(step):
            q,_=h.window(step)
            assert q.ravel().tolist()==list(range(step-112,step+1,16))
            ready.append(step)
    assert ready==[112,120,128]

def test_non_multiple_strides():
    h=WindowHistory(3,5,7)
    for step in range(43):
        if h.needs_sample(step):
            h.append(step,np.array([step]))
        if h.due(step):
            q,_=h.window(step)
            assert q.ravel().tolist()==[step-10,step-5,step]

def test_manual_and_reset():
    m=ManualNLLStop(5,6,2)
    score={"ready":True,"left_nll":7,"right_nll":6}
    assert m.update(score)["ood_arms"]==[]
    assert m.update(score)["ood_arms"]==["left"]
    m.reset()
    assert m.update(score)["ood_arms"]==[]
