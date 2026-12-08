import pytest

from .manual_stop import ManualNLLStop


def score(left, right):
    return {"ready": True, "left_nll": left, "right_nll": right}


def test_default_disabled_and_single_crossing():
    stop = ManualNLLStop()
    assert not stop.enabled
    assert stop.update(score(9999, 9999))["ood_arms"] == []
    stop = ManualNLLStop(600, 800)
    assert stop.update(score(600, 800))["ood_arms"] == []
    assert stop.update(score(601, 799))["ood_arms"] == ["left"]
    assert stop.update(score(601, 801))["ood_arms"] == ["left", "right"]


def test_independent_consecutive_and_reset():
    stop = ManualNLLStop(600, 800, 2)
    assert stop.update(score(601, 799))["left_status"] == "exceeding"
    r = stop.update(score(600, 801))
    assert r["left_consecutive"] == 0 and r["right_consecutive"] == 1
    assert r["ood_arms"] == []
    r = stop.update(score(601, 802))
    assert r["ood_arms"] == ["right"] and r["left_consecutive"] == 1
    stop.reset()
    assert stop.update(score(601, 802))["ood_arms"] == []
    r = stop.update({"ready": False, "left_nll": None, "right_nll": None})
    assert r["left_consecutive"] == r["right_consecutive"] == 0


def test_one_arm_only():
    stop = ManualNLLStop(right=700)
    r = stop.update(score(10000, 701))
    assert r["left_status"] == "disabled" and r["ood_arms"] == ["right"]


@pytest.mark.parametrize("args", [(None,None,0), (None,None,1.5), (float("nan"),None,1), (None,float("inf"),1)])
def test_invalid(args):
    with pytest.raises(ValueError):
        ManualNLLStop(*args)
