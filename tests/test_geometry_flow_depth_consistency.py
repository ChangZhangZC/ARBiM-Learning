import csv
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.geometry_flow.reference_points import (
    aligned_coefficients, patch_bounds, point_depth, validate_reference,
)
from experiments.geometry_flow.analyze_depth_consistency import (
    align_points, analyze, ensure_check_patches, pair_indices,
)


def reference():
    side = {
        "anchors": {"a1": [.2,.2], "a2": [.5,.2], "a3": [.8,.2]},
        "checks": {"c1": [.2,.8]},
        "probes": {"p1": [.8,.8]},
    }
    return {"reference_points": {"patch_size":3, "left":side, "right":side}}


def test_patch_and_reference():
    d = np.arange(100,dtype=np.float32).reshape(10,10)
    assert patch_bounds([.55,.55], d.shape,3) == (4,4,7,7)
    assert point_depth(d,[.55,.55],3) == 55
    with pytest.raises(ValueError):
        patch_bounds([0,0],d.shape,3)
    with pytest.raises(ValueError):
        validate_reference({"reference_points":{"patch_size":2}})
    assert validate_reference(reference())["patch_size"] == 3


@pytest.mark.parametrize("mode,x,y,expected",[
    ("shift",[3],[1],(1,-2)),
    ("scale",[4],[2],(.5,0)),
    ("two",[3,7],[1,3],(.5,-.5)),
    ("affine",[3,5,7],[1,2,3],(.5,-.5)),
])
def test_alignment_coefficients(mode,x,y,expected):
    np.testing.assert_allclose(aligned_coefficients(x,y,mode),expected,atol=1e-9)


@pytest.mark.parametrize("mode,x,y",[
    ("scale",[0.000001],[1]),
    ("scale",[-1],[1]),
    ("two",[2,2],[1,3]),
    ("two",[3,1],[1,3]),
    ("affine",[3,3,3],[1,2,3]),
    ("affine",[1,2],[1,2]),
])
def test_invalid_alignment(mode,x,y):
    with pytest.raises(ValueError):
        aligned_coefficients(x,y,mode)


def test_checks_and_probes_are_not_fitted():
    points = [("anchors","a1",[.2,.2]),("anchors","a2",[.5,.2]),
              ("anchors","a3",[.8,.2]),("checks","c1",[.2,.8]),
              ("probes","p1",[.8,.8])]
    canonical=np.array([1,2,3,4,20.])
    # Physical probe changes from 5 to 6; only nuisance affine distortion is removed.
    original=np.array([[1,2,3,4,5],[1,2,3,4,6.]])
    raw=original*np.array([[2],[3]])+np.array([[1],[4]])
    aligned,coeff,errors,fit=align_points(raw,points,canonical,"affine",1e-3)
    np.testing.assert_allclose(aligned,original,atol=1e-9)
    assert fit == [0,1,2] and errors == ["",""]
    assert (0,4) in pair_indices(points)
    # A bad frame must remain missing; no fallback to the previous alignment.
    raw[1,:3]=5
    aligned,coeff,errors,_=align_points(raw,points,canonical,"affine",1e-3)
    assert errors[1] and np.isnan(aligned[1]).all() and np.isnan(coeff[1]).all()
    ensure_check_patches(points,(20,20),3,fit)
    points[3]=("checks","c1",[.21,.21])
    with pytest.raises(ValueError,match="overlaps"):
        ensure_check_patches(points,(20,20),3,fit)


def make_cached_episode(cfg,ep,ref):
    root=Path(cfg["data"]["depth_root"])/f"episode_{ep:06d}"
    root.mkdir(parents=True)
    n=4
    rgb_shapes={"left":[20,20,3],"right":[20,20,3]}
    meta={"episode_id":ep,"fps":30,"frames":n,"dataset_root":str(Path(cfg["data"]["dataset_root"]).resolve()),
          "camera_keys":cfg["data"]["cameras"],"da3_model":cfg["da3"]["model"],"rgb_shapes":rgb_shapes}
    (root/"meta.json").write_text(json.dumps(meta))
    np.save(root/"timestamp.npy",np.arange(n,dtype=np.float64)/30)
    np.save(root/"frame_index.npy",np.arange(n))
    for side in ("left","right"):
        frames=[]
        for t in range(n):
            d=np.zeros((20,20),dtype=np.float32)
            for j,uv in enumerate(ref["reference_points"][side]["anchors"].values()):
                x,y,X,Y=patch_bounds(uv,d.shape,3)
                d[y:Y,x:X]=j+1
            for role,value in (("checks",4),("probes",5+t)):
                uv=next(iter(ref["reference_points"][side][role].values()))
                x,y,X,Y=patch_bounds(uv,d.shape,3)
                d[y:Y,x:X]=value
            if ep!=0:
                d=d*(2+t)+3
            frames.append(d)
        np.save(root/f"depth_{side}.npy",np.stack(frames))


def test_analysis_from_cache(tmp_path,monkeypatch):
    pytest.importorskip("matplotlib")
    import importlib
    module=importlib.import_module("experiments.geometry_flow.analyze_depth_consistency")
    cfg={"data":{"dataset_root":str(tmp_path/"dataset"),"depth_root":str(tmp_path/"depth"),
                 "cameras":{"left":"left","right":"right"}},"da3":{"model":"test"}}
    refs=reference()
    for ep in (0,1,2):
        make_cached_episode(cfg,ep,refs)
    # Keep most plots lightweight in this contract test; real plots tested below.
    monkeypatch.setattr(module,"plot_intra",lambda *a,**k:None)
    monkeypatch.setattr(module,"plot_inter",lambda *a,**k:None)
    out=tmp_path/"analysis"
    summary=analyze(cfg,[1,2],refs,out,normalization="affine",calibration_ids=[0])
    assert summary["calibration_overlap"]==[]
    assert summary["episodes_by_side"]["1"]["left"]["invalid_alignment_frames"]==0
    with (out/"point_depth.csv").open() as f:
        rows=list(csv.DictReader(f))
    check=[r for r in rows if r["point"]=="c1"]
    assert check and all(r["used_for_fit"]=="False" for r in check)
    np.testing.assert_allclose([float(r["normalized"]) for r in check],4,atol=1e-8)
    probe=[r for r in rows if r["point"]=="p1" and r["episode"]=="1" and r["side"]=="left"]
    np.testing.assert_allclose([float(r["normalized"]) for r in probe],[5,6,7,8],atol=1e-8)
    assert (out/"spatial_delta"/"pairs.csv").is_file()
    assert (out/"affine_drift"/"episode_000001_left.png").is_file()
    assert (out/"summary.json").is_file()
    with pytest.raises(FileExistsError):
        analyze(cfg,[1,2],refs,out)


def test_plot_outputs(tmp_path):
    matplotlib=pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from experiments.geometry_flow.analyze_depth_consistency import plot_intra,plot_inter
    points=[("anchors","a1",[.2,.2]),("checks","c1",[.5,.5]),("probes","p1",[.8,.8])]
    raw=np.array([[1,2,3],[2,3,4],[3,4,5]],dtype=float)
    aligned=np.array([[1,2,3],[1,2,3],[1,2,3]],dtype=float)
    item={"raw":raw,"normalized":aligned,"time":np.arange(3),"points":points}
    plot_intra(tmp_path/"intra.png",1,"left",item,aligned)
    plot_inter(tmp_path/"inter.png","left",{1:{"left":item},2:{"left":item}},"a1",
               lambda x:(x["raw"][:,0],x["normalized"][:,0]),True)
    for name in ("intra.png","inter.png"):
        assert (tmp_path/name).stat().st_size>1000
