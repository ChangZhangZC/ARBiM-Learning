import numpy as np
import pytest

from .fit_threshold import conformal_rank, fit_bands, read_curve


TC = {"sampling_stride": 2, "window_size": 2, "rollout_frequency": 30}


def curve(*values):
    return {2 * (i + 1): {"left": l, "right": r}
            for i, (l, r) in enumerate(values)}


def test_independent_bands_and_support():
    ref = {0: curve((10, 20), (20, 30), (90, 90)),
           1: curve((12, 24), (22, 34))}
    cal = {i: curve((12+i, 24), (22, 34+i*2), (999, 999)) for i in range(10)}
    a = fit_bands(ref, cal, TC)
    assert a["rank"] == 10
    assert a["rank_coverage_lower_bound"] == pytest.approx(10/11)
    assert a["q"]["left"] != a["q"]["right"]
    assert a["points"][0]["left"]["upper"] == pytest.approx(21)
    assert a["points"][1]["right"]["upper"] == pytest.approx(52)
    assert a["support"]["last_env_step"] == 4
    assert all(r["out_of_support_samples"] == 1 for r in a["calibration"])
    assert a["empirical_supported_coverage"] == {"left": 1., "right": 1.}


def test_rank_and_zero_scale():
    assert conformal_rank(10, .1) == 10
    with pytest.raises(ValueError, match="cannot support"):
        conformal_rank(10, .05)
    assert conformal_rank(19, .05) == 19
    ref = {0: curve((2, 3)), 1: curve((2, 3))}
    a = fit_bands(ref, {i: curve((2, 4)) for i in range(10)}, TC)
    assert a["points"][0]["left"]["scale"] == 1e-6
    assert a["points"][0]["right"]["upper"] == pytest.approx(4)
    assert a["empirical_supported_coverage"]["right"] == 1


def test_csv_grid(tmp_path):
    p = tmp_path / "ep.csv"
    p.write_text("chunk_index,env_step,ready,left_nll,right_nll\n0,0,False,,\n1,2,True,1,2\n")
    assert read_curve(p, TC) == {2: {"left": 1., "right": 2.}}
    p.write_text("chunk_index,env_step,ready,left_nll,right_nll\n0,0,False,,\n1,3,True,1,2\n")
    with pytest.raises(ValueError, match="grid"):
        read_curve(p, TC)
