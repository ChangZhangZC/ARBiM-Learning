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


def test_held_sample_chunk_label(tmp_path, monkeypatch):
    pytest.importorskip("cv2")
    from arbim.rollout.monitoring import recording
    labels=[]
    monkeypatch.setattr(recording,"_label",lambda canvas,text,*args: labels.append(text))
    monkeypatch.setattr(recording,"render_panel",lambda *a: np.zeros((346,1040,3),dtype=np.uint8))
    monkeypatch.setattr(EpisodeRecording,"_write",lambda *a: None)
    frame=np.zeros((32,48,3),dtype=np.uint8)
    raw={"frames":{s:{"rgb":{"data":frame}} for s in ("head","left_wrist","right_wrist")}}
    rec=EpisodeRecording(tmp_path/"episode",30,{"left":None,"right":None},{"left":None,"right":None},record_video=True)
    try:
        rec.on_frame(raw,0,2)
        rec.on_sample(0,{"ready":False},{"step":0,"history_size":1,"history_required":8},2,81.4,chunk=0)
        rec.on_frame(raw,1,2)
        rec._flush()
        assert "Monitor step 0 | chunk 0 | stage 2 | age 1 | history 1/8 | 81.4 ms" in labels
    finally:
        rec.close()
