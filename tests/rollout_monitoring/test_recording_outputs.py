import numpy as np
import pytest
from arbim.rollout.monitoring.recording import EpisodeRecording

def test_only_expected_outputs(tmp_path):
    cv2=pytest.importorskip("cv2")
    frame=np.zeros((32,48,3),dtype=np.uint8)
    raw={"frames":{s:{"rgb":{"data":frame}} for s in ("head","left_wrist","right_wrist")}}
    folder=tmp_path/"episode_000000"
    with EpisodeRecording(folder,30,{"left":None,"right":None},{"left":2.,"right":None},record_video=True) as rec:
        rec.on_frame(raw,0,0)
        rec.on_frame(raw,1,1)
        rec.on_sample(1,{"ready":True,"left_nll":3.,"right_nll":1.},None,1,1.)
        rec.set_status("OOD STOP",("left",))
    assert {p.name for p in folder.iterdir()}=={"head_rgb.mp4","left_rgb.mp4","right_rgb.mp4","synchronized.mp4","left_nll.png","right_nll.png"}
    cap=cv2.VideoCapture(str(folder/"synchronized.mp4"))
    try:
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==2
    finally:
        cap.release()
