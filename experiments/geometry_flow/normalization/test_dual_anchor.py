import numpy as np
import pytest

from experiments.geometry_flow.normalization.dual_anchor import (
    normalize_points, normalize_depth, reference_gap, validate_pair, validate_patches,
)
from experiments.geometry_flow.normalization.analyze_dual_anchor import longest_invalid


def test_dual_anchor_preserves_signed_unbounded_geometry():
    true=np.array([[1.,3.,2.,0.,5.],[1.,3.,2.,-1.,6.]])
    raw=true*np.array([[2.],[4.]])+np.array([[5.],[8.]])
    out,coeff,gap,valid,reasons=normalize_points(raw,6.)
    np.testing.assert_allclose(out,(true-1)/2)
    assert valid.all() and not any(reasons)
    np.testing.assert_allclose(out,raw*coeff[:,:1]+coeff[:,1:])
    assert out.min()<0 and out.max()>1


def test_invalid_gaps_no_fallback():
    raw=[[1.,3.,4.],[1.,1.1,4.],[2.,1.,4.],[2.,2.,4.],[1.,3.,4.]]
    out,coeff,gap,valid,reasons=normalize_points(raw,2.)
    assert valid.tolist()==[True,False,False,False,True]
    assert reasons.tolist()==["","small_gap","zero_or_reversed_gap","zero_or_reversed_gap",""]
    assert np.isnan(out[~valid]).all() and np.isnan(coeff[~valid]).all()
    assert longest_invalid(valid)==3
    assert normalize_depth(np.ones((3,3)),1,1.1,2) is None


def test_full_image_normalization():
    d=np.array([[.5,1,2],[3,4,5]])
    np.testing.assert_allclose(normalize_depth(d,1,3,2),(d-1)/2)


def test_reference_gap_episode_balanced():
    assert reference_gap([np.tile([1.,3.],(100,1)),[[1.,5.]],[[2.,8.]]])==4
    with pytest.raises(ValueError):
        reference_gap([[[3.,1.]]])


def test_manual_pair_and_independent_patches():
    side={"anchors":{"a1":[.2,.2],"a2":[.8,.2]},
          "checks":{"c1":[.2,.8]},"probes":{"p1":[.8,.8]}}
    config={"reference_points":{"patch_size":3,"left":side,"right":side}}
    ref=validate_pair(config)
    validate_patches(ref,"left",(20,20))
    side["anchors"]["a3"]=[.5,.5]
    with pytest.raises(ValueError): validate_pair(config)
    del side["anchors"]["a3"]
    side["checks"]["c1"]=[.21,.21]
    with pytest.raises(ValueError,match="overlapping"): validate_patches(ref,"left",(20,20))


def test_comparison_plots(tmp_path):
    matplotlib=pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from experiments.geometry_flow.normalization.analyze_dual_anchor import plot_intra,plot_inter,plot_validity
    raw=np.array([[1.,3.,2.,5.],[1.,1.1,2.,5.],[2.,6.,4.,8.]])
    norm,coeff,gap,valid,_=normalize_points(raw,2.)
    item={"raw":raw,"normalized":norm,"time":np.arange(3),
          "points":[("anchors","a1",[.2,.2]),("anchors","a2",[.8,.2]),
                    ("checks","c1",[.2,.8]),("probes","p1",[.8,.8])],
          "gap":gap,"valid":valid,"coeff":coeff}
    plot_intra(tmp_path/"a1.png",0,"left",item,2.)
    plot_inter(tmp_path/"a2.png","left",{0:{"left":item},1:{"left":item}},"c1",
               lambda x:(x["raw"][:,2],x["normalized"][:,2]),2.)
    plot_validity(tmp_path/"valid.png",0,"left",item,2.,.3)
    for path in tmp_path.glob("*.png"):
        assert path.stat().st_size>1000
    assert len(list(tmp_path.glob("*.png")))==3


def test_unrestricted_pair_allows_negative_and_small_nonzero_gaps():
    raw=np.array([[3.,1.,5.],[1.,1.000001,3.],[2.,2.,4.],
                  [1.,3.,4.],[1.,np.nan,4.]])
    out,coeff,gap,valid,reasons=normalize_points(raw,-2.,unrestricted=True)
    assert valid.tolist()==[True,True,False,True,False]
    assert reasons.tolist()==["","","zero_gap","","nonfinite"]
    np.testing.assert_allclose(out[valid,:2],[[0,1],[0,1],[0,1]])
    np.testing.assert_allclose(out[0],[0,1,-1])
    assert out[1,2]>1e6
    assert coeff[0,0]<0
    assert np.isnan(out[~valid]).all()
    d=np.array([[1.,2.,3.],[4.,5.,6.]])
    np.testing.assert_allclose(normalize_depth(d,3.,1.,-2.,unrestricted=True),(d-3)/-2)
    assert normalize_depth(d,2.,2.,0.,unrestricted=True) is None


def test_unrestricted_reference_gap_never_rejects_finite_pair():
    assert reference_gap([[[3.,1.]],[[1.,3.]]],unrestricted=True)==2
    assert reference_gap([[[2.,2.]]],unrestricted=True)==1
    assert reference_gap([[[1.,1.000000001]]],unrestricted=True)<1e-8
    with pytest.raises(ValueError):
        reference_gap([[[3.,1.]]])
