import numpy as np
from experiments.hinge_chest_recovery.collection.oracle import top_down_rotations


def test_top_down_rotations():
    for object_rotation in (np.eye(3), np.diag([1., -1., -1.]),
                            np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])):
        candidates = top_down_rotations(object_rotation, np.eye(3), [0,90,180,270])
        assert len(candidates) == 4
        for yaw, rotation, angle in candidates:
            np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-10)
            np.testing.assert_allclose(rotation[:,2], [0,0,-1], atol=1e-10)
            assert np.isclose(np.linalg.det(rotation), 1.)
        assert [c[2] for c in candidates] == sorted(c[2] for c in candidates)


def test_nearest_heading_first():
    rotation = np.diag([1., -1., -1.])
    candidates = top_down_rotations(np.eye(3), rotation, [90,180,270,0])
    assert candidates[0][0] == 0
    assert np.isclose(candidates[0][2], 0)
