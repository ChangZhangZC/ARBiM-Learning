import csv
import json
import numpy as np
import pytest

from experiments.geometry_flow.normalization.visualize_results import (
    episode_ids, load_results, series, selected_series, robust_limits, outside_count, visualize,
)


def fixture(root):
    root.mkdir()
    (root/"anchor_validity").mkdir()
    (root/"summary.json").write_text(json.dumps({"reference_gap":{"left":2,"right":2}}))
    with (root/"point_depth.csv").open("w",newline="") as p, (root/"anchor_validity"/"frames.csv").open("w",newline="") as d:
        pw,dw=csv.writer(p),csv.writer(d)
        pw.writerow(["episode","side","frame","time_s","role","point","valid","raw","normalized"])
        dw.writerow(["episode","side","frame","time_s","gap","scale"])
        for ep in (0,2):
            for side in ("left","right"):
                for i,gap in enumerate((2.,0.,-2.)):
                    dw.writerow([ep,side,i,i,gap,1/gap if gap else ""])
                    for name,role,value in (("a1","anchors",1),("a2","anchors",1+gap),
                                            ("c1","checks",2),("p1","probes",3+i),("p2","probes",5+i)):
                        pw.writerow([ep,side,i,i,role,name,bool(gap),value,(value-1)/gap if gap else ""])


def test_csv_probe_series(tmp_path):
    root=tmp_path/"results"
    fixture(root)
    summary,data,diag=load_results(root)
    item=data[0,"left"]
    assert ("p1","p2") in selected_series(item,None,None,False)
    assert ("a2","p1") in selected_series(item,None,None,False)
    assert all("c1" not in pair for pair in selected_series(item,None,None,False))
    t,raw,norm=series(item,("p1","p2"),2)
    np.testing.assert_allclose(raw,[1,1,1])
    np.testing.assert_allclose(norm,[1,np.nan,-1],equal_nan=True)
    assert diag[0,"left"][-1,2]==-2
    assert episode_ids("0,2",{0,2})==[0,2]
    with pytest.raises(ValueError):
        episode_ids("0:3",{0,2})


def test_zoom_does_not_change_values():
    a=np.r_[np.zeros(100),10000.]
    limits=robust_limits([a])
    assert outside_count([a],limits)==1
    assert a[-1]==10000.


def test_plot_from_csv(tmp_path):
    pytest.importorskip("matplotlib")
    root=tmp_path/"results"
    fixture(root)
    visualize(root,episodes="0,2",side="left",pair=("p1","p2"),page_size=1)
    out=root/"detailed_visualization"
    assert (out/"episode_000000"/"left"/"delta_p2_minus_p1.png").stat().st_size>1000
    assert len(list((out/"cross_episode").glob("*.png")))==2
    assert (out/"visualization_config.json").is_file()
    with pytest.raises(FileExistsError):
        visualize(root,episodes="0",side="left",point="p1")
