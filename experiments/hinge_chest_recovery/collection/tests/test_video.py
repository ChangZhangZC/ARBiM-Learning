import numpy as np
import pytest
from experiments.hinge_chest_recovery.collection.video import EpisodeVideo


def test_video_roundtrip(tmp_path):
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / "videos" / "ep.mp4"
    raw = {"frames": {name: {"rgb": {"data": np.zeros((32, 48, 3), np.uint8)}}
                      for name in ("head", "left_wrist", "right_wrist")}}
    with EpisodeVideo(path, 30) as video:
        video.frame(raw, 0, 0, "BASE POLICY")
        video.frame(raw, 1, 0, "OOD STOP: left", (1, 1.0, 2.0))
        video.frame(raw, 2, 0, "RECOVERY_LEFT", (1, 1.0, 2.0))
        video.finish("RECOVERY SUCCESS")
    cap = cv2.VideoCapture(str(path))
    try:
        assert cap.isOpened()
        count = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            assert frame.shape == (544, 960, 3)
            count += 1
        assert count == 3
    finally:
        cap.release()
