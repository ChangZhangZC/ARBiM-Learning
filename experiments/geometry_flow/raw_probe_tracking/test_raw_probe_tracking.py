import json
import numpy as np
import pytest

from experiments.geometry_flow.raw_probe_tracking.test_raw_probes import (
    sample_frames, validate_names, read_annotation, plot,
)


def test_sampling_actual_frames():
    t=np.arange(31)/30
    assert sample_frames(t,.5)==[0,15,30]
    assert sample_frames(t,.4)==[0,12,24,30]
    assert sample_frames(t,.001)==list(range(31))
    assert sample_frames([0],.5)==[0]
    with pytest.raises(ValueError):
        sample_frames(t,0)


def test_names():
    assert validate_names(["object","table"])==["object","table"]
    with pytest.raises(ValueError):
        validate_names(["p1","p1"])
    with pytest.raises(ValueError):
        validate_names(["p1","p2","p3"])


def fixture(path,ep):
    data={"schema_version":1,"episode":ep,"side":"right","point_names":["p1","p2"],
          "step_seconds":.5,"patch_size":5,"dataset_root":"/test/dataset",
          "depth_root":"/test/depth","camera_key":"wrist_right","da3_model":"test",
          "frames":[
              {"frame":0,"time_s":0.,"points":{"p1":{"uv":[.2,.3],"raw_depth":1.2},
                                             "p2":{"uv":[.5,.6],"raw_depth":.9}}},
              {"frame":15,"time_s":.5,"points":{"p1":{"uv":[.4,.3],"raw_depth":.8},
                                               "p2":None}},
              {"frame":30,"time_s":1.,"points":{"p2":{"uv":[.7,.6],"raw_depth":1.1}}}]}
    path.write_text(json.dumps(data))
    return path


def test_moving_point_and_missing_values(tmp_path):
    path=fixture(tmp_path/"ep0.json",0)
    data,t,v=read_annotation(path)
    np.testing.assert_allclose(t,[0,.5,1])
    np.testing.assert_allclose(v,[[1.2,.9],[.8,np.nan],[np.nan,1.1]],equal_nan=True)
    assert data["frames"][0]["points"]["p1"]["uv"] != data["frames"][1]["points"]["p1"]["uv"]
    assert data["frames"][1]["points"]["p2"] is None
    assert "p1" not in data["frames"][2]["points"]


def test_plots_and_status(tmp_path):
    pytest.importorskip("matplotlib")
    paths=[fixture(tmp_path/f"ep{ep}.json",ep) for ep in (0,2)]
    out=tmp_path/"results"
    plot(paths,out)
    assert len(list((out/"intra_episode").glob("*.png")))==4
    assert len(list((out/"inter_episode").glob("*.png")))==3
    csv=(out/"samples.csv").read_text()
    assert ",invisible," in csv and ",unmarked," in csv
    with pytest.raises(FileExistsError):
        plot(paths,out)
