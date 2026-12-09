import numpy as np
import pytest

from experiments.geometry_flow.fixed_probe_raw import analyze_fixed_probes as mod


def config():
    return {"reference_points":{"patch_size":1,
            "left":{"probes":{"p1":[.2,.2],"p2":[.6,.4],"p3":[.7,.8]},
                    "anchors":{"ignored":[.1,.1]}},
            "right":{"probes":{"p1":[.4,.4]}}}}


def test_unlimited_probe_count_and_no_anchors():
    ref=mod.validate_probes(config())
    assert len(ref["left"]["probes"])==3
    assert len(ref["right"]["probes"])==1
    assert "anchors" not in ref["left"]
    with pytest.raises(ValueError):
        mod.validate_probes({"reference_points":{"left":{"anchors":{"a1":[.2,.2]}}}})


def test_raw_fixed_coordinates_and_nan():
    d=np.arange(3*5*5,dtype=np.float32).reshape(3,5,5)
    d[1,1,1]=np.nan
    np.testing.assert_allclose(mod.read_probe_series(d,[.2,.2],1),
                               [6,np.nan,56],equal_nan=True)


def test_output_one_point_per_plot(tmp_path,monkeypatch):
    pytest.importorskip("matplotlib")
    def load(cfg,ep):
        d=np.arange(3*5*5,dtype=np.float32).reshape(3,5,5)+ep
        return {},np.array([0.,.1,.2]),{"left":d,"right":d}
    monkeypatch.setattr(mod,"load_episode",load)
    out=tmp_path/"results"
    mod.analyze({},[0,1],config(),out)
    assert len(list((out/"intra_episode").glob("*.png")))==8
    assert len(list((out/"inter_episode").glob("*.png")))==4
    assert (out/"intra_episode"/"episode_000000_left_p3.png").is_file()
    assert (out/"inter_episode"/"right_p1.png").is_file()
    assert len((out/"point_depth.csv").read_text().splitlines())==25
    with pytest.raises(FileExistsError):
        mod.analyze({},[0,1],config(),out)
