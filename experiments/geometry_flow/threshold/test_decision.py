import pytest

from .decision import ThresholdBand
from .evaluate import assess
from .fit_threshold import fit_bands


def make_band():
    tc = {"sampling_stride": 2, "window_size": 2, "rollout_frequency": 30}
    curve = {2: {"left": 10., "right": 20.}, 4: {"left": 11., "right": 21.}}
    return ThresholdBand(fit_bands({0: curve, 1: curve},
                                  {i: curve for i in range(10)}, tc))


def test_strict_boundary_and_unknown():
    b = make_band()
    assert b.decide(0, {"ready": False, "left_nll": None, "right_nll": None})["left_status"] == "warmup"
    s = b.decide(2, {"ready": True, "left_nll": 10., "right_nll": 21.})
    assert s["ood_arms"] == ["right"] and s["left_status"] == "normal"
    s = b.decide(6, {"ready": True, "left_nll": 1e9, "right_nll": 1e9})
    assert not s["ood_arms"] and s["right_status"] == "out_of_support"
    with pytest.raises(ValueError, match="grid"):
        b.decide(3, {"ready": True, "left_nll": 10., "right_nll": 20.})


def test_first_alarm_and_counts():
    b = make_band()
    rows, stats = assess({2: {"left": 11., "right": 20.},
                          4: {"left": 11., "right": 22.},
                          6: {"left": 100., "right": 100.}}, b)
    assert stats["first_alarm_step"] == 2
    assert stats["first_alarm_arms"] == ["left"]
    assert stats["first_alarm_by_arm"] == {"left": 2, "right": 4}
    assert stats["supported_samples"] == 2 and stats["out_of_support_samples"] == 1
    assert rows[-1]["ood_arms"] == ""
    assert assess({}, b)[1]["supported_coverage_by_arm"] == {"left": None, "right": None}
