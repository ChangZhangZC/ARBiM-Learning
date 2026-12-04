import csv
import json

import numpy as np
import pytest

from experiments.geometry_flow.normalization.visualize_results import (
    choose_series, read_results, select_ids, series_values, temporal_values,
    visualize, zoom_bounds,
)


def saved_results(tmp_path):
    root=tmp_path/"saved"
    (root/"anchor_validity").mkdir(parents=True)
    ids=[10,20]
    summary={"method":"dual_anchor","episodes":ids,"reference_gap":{"left":2.0},
             "gap_check":"unrestricted",
             "episodes_by_side":{str(ep):{"left":{"frames":4}} for ep in ids}}
    (root/"summary.json").write_text(json.dumps(summary))
    points={"a1":("anchors",[1,1,1,3]),"a2":("anchors",[1,3,1.001,1]),
            "c1":("checks",[2,2,2,2]),
            "p1":("probes",[3,3,3,3]),"p2":("probes",[4,5,5,4])}
    with (root/"point_depth.csv").open("w",newline="") as pf, (root/"anchor_validity"/"frames.csv").open("w",newline="") as af:
        pw,aw=csv.writer(pf),csv.writer(af)
        pw.writerow(["episode","side","frame","time_s","role","point","used_for_fit","valid","raw","normalized","raw_delta_t0","raw_delta_t0_ref_units","normalized_delta_t0"])
        aw.writerow(["episode","side","frame","time_s","a1","a2","gap","reference_gap","valid","reason","scale","shift"])
        for ep in ids:
            for i in range(4):
                a,b=points["a1"][1][i],points["a2"][1][i]
                gap=b-a
                valid=gap!=0
                aw.writerow([ep,"left",i,i*.1,a,b,gap,2,valid,"" if valid else "zero_gap",1/gap if valid else "",-a/gap if valid else ""])
                for name,(role,values) in points.items():
                    raw=values[i]
                    pw.writerow([ep,"left",i,i*.1,role,name,role=="anchors",valid,raw,(raw-a)/gap if valid else "",raw-values[0],(raw-values[0])/2,""])
    return root


def test_select_saved_episode_ids():
    assert select_ids("10,20",[10,20])==[10,20]
    assert select_ids("10:12",[10,11,12])==[10,11]
    assert select_ids(None,[20,10])==[10,20]
    with pytest.raises(ValueError):
        select_ids("10:13",[10,11])
    with pytest.raises(ValueError):
        select_ids("10,10",[10])


def test_probe_first_and_environment_pair(tmp_path):
    root=saved_results(tmp_path)
    ids,data,_=read_results(root,sides=("left",))
    item=data[10,"left"]
    specs=choose_series(item)
    assert ids==[10,20]
    assert ("point","c1") not in specs
    assert ("point","a1") not in specs
    assert ("delta","a1","p1") in specs
    assert ("delta","p1","p2") in specs
    assert ("point","c1") in choose_series(item,include_checks=True)
    raw,norm=series_values(item,("delta","p1","p2"))
    np.testing.assert_allclose(raw,[.5,1,1,.5])
    assert np.isnan(norm[0]) and norm[2]>1000 and norm[3]==-.5
    dr,dn,baseline=temporal_values(item,("point","p2"))
    assert baseline==1 and dr[1]==dn[1]==0 and np.isnan(dn[0])
    assert item["gap"][-1]<0 and item["valid"][-1]


def test_zoom_does_not_modify_samples():
    values=np.r_[np.linspace(-1,1,1000),1e8,np.nan]
    saved=values.copy()
    lo,hi=zoom_bounds(values)
    assert -2<lo<hi<2
    np.testing.assert_array_equal(values,saved)
    assert zoom_bounds(np.array([np.nan])) is None


def test_csv_only_plot_smoke(tmp_path):
    pytest.importorskip("matplotlib")
    root=saved_results(tmp_path)
    out=visualize(root,sides=("left",),pair=("p1","p2"),page_size=1)
    assert (out/"episode_000010"/"left"/"delta_p1_p2.png").stat().st_size>1000
    assert (out/"episode_000010"/"left"/"delta_p1_p2_diagnostic.png").stat().st_size>1000
    assert len(list((out/"cross_episode").glob("*.png")))==4
    meta=json.loads((out/"index.json").read_text())
    assert meta["episodes"]==[10,20]
    with pytest.raises(FileExistsError):
        visualize(root,sides=("left",),pair=("p1","p2"))
    other=visualize(root,episodes="20",sides=("left",),point="p1",output=tmp_path/"point_view")
    assert (other/"episode_000020"/"left"/"point_p1.png").stat().st_size>1000
