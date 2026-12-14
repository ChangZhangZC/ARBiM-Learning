import numpy as np
import pytest
from experiments.hinge_chest_recovery.evaluation.router import route_for, compose, Completion


def cfg():
    return {"enabled": True, "right_enabled": False,
            "policies": {"l":{"arm":"left"}, "r":{"arm":"right"}},
            "routes": {"left_ood":{"left":"l","right":"hold"},
                       "both_ood":{"left":"l","right":"hold"}, "right_ood":"abort"}}


def test_routes_and_composition():
    config = cfg()
    route = route_for(("left",), config)
    assert route == route_for(("left","right"), config)
    assert route_for(("right",), config) is None
    hold = np.arange(16, dtype=np.float32)/20
    left = np.full((3,8), .25, np.float32)
    out = compose(route, hold, {"l":left}, 4)
    np.testing.assert_array_equal(out[:,:8],left)
    np.testing.assert_array_equal(out[:,8:],np.tile(hold[8:], (3,1)))
    config["routes"]["left_ood"]["right"] = "r"
    with pytest.raises(ValueError, match="disabled"):
        route_for(("left",), config)
    config["right_enabled"] = True
    route = route_for(("left",), config)
    out = compose(route,hold,{"l":left,"r":np.zeros((2,8),np.float32)},4)
    assert out.shape == (2,16)
    np.testing.assert_array_equal(out[:,8:],0.)


def test_anchor_gate_requires_departure_and_stability():
    gate = Completion({"left":np.zeros(7)}, {"mode":"anchor","min_steps":2,
        "departure_joint_tol":.12,"return_joint_tol":.05,"stable_steps":2,
        "closed_gripper_max":.1})
    s = np.zeros(16)
    assert not gate.update(s)
    assert not gate.update(s)
    s[0] = .2
    assert not gate.update(s)
    s[0] = 0
    assert not gate.update(s)
    assert gate.update(s)
    fixed = Completion({"left":np.zeros(7)},{"mode":"fixed_steps","fixed_steps":2})
    assert not fixed.update(s)
    assert fixed.update(s)
