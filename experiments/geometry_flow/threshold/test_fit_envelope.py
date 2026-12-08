import pytest

from .decision import ThresholdBand
from .fit_envelope import fit_envelope


TC = {"sampling_stride": 16, "window_size": 2, "rollout_frequency": 30}


def test_exact_independent_envelopes_and_variable_lengths():
    curves = {
        40: {16: {"left": 500., "right": 700.},
             32: {"left": 1000., "right": 500.}},
        41: {16: {"left": 600., "right": 650.},
             32: {"left": 800., "right": 900.},
             48: {"left": 550., "right": 480.}},
    }
    artifact = fit_envelope(curves, TC)
    assert artifact["method"] == "independent_maximum_envelope"
    assert "q" not in artifact and "alpha" not in artifact
    assert artifact["empirical_supported_coverage"] == {"left": 1., "right": 1.}
    assert [p["calibration_count"] for p in artifact["points"]] == [2, 2, 1]
    assert artifact["points"][0]["left"]["max_episode_id"] == 41
    assert artifact["points"][0]["right"]["max_episode_id"] == 40
    band = ThresholdBand(artifact)
    assert band.points == {16: {"left": 600., "right": 700.},
                           32: {"left": 1000., "right": 900.},
                           48: {"left": 550., "right": 480.}}
    for curve in curves.values():
        for step, score in curve.items():
            decision = band.decide(step, {"ready": True, "left_nll": score["left"],
                                          "right_nll": score["right"]})
            assert not decision["ood_arms"]
    assert band.decide(16, {"ready": True, "left_nll": 601., "right_nll": 700.})["ood_arms"] == ["left"]
    assert band.decide(0, {"ready": False, "left_nll": None, "right_nll": None})["left_status"] == "warmup"
    unknown = band.decide(64, {"ready": True, "left_nll": 1e9, "right_nll": 1e9})
    assert unknown["left_status"] == "out_of_support" and not unknown["ood_arms"]


def test_negative_scores_are_not_clipped():
    a = fit_envelope({40: {16: {"left": -5., "right": -10.}},
                      41: {16: {"left": -6., "right": -8.}}}, TC)
    assert ThresholdBand(a).points[16] == {"left": -5., "right": -8.}


def test_invalid_curves():
    with pytest.raises(ValueError, match="Nonempty"):
        fit_envelope({}, TC)
    with pytest.raises(ValueError, match="grid"):
        fit_envelope({40: {32: {"left": 1., "right": 2.}}}, TC)
    with pytest.raises(ValueError, match="Nonfinite"):
        fit_envelope({40: {16: {"left": float("nan"), "right": 2.}}}, TC)
