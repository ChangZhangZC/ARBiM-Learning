import numpy as np
import pytest
import torch
from experiments.geometry_flow.dataset import window_indices, expert_stride
from experiments.geometry_flow.detector import WindowHistory
from experiments.geometry_flow_dense_history.model import make_flow, use_geometry_history


@pytest.mark.parametrize("stride", [1, 3, 16])
@pytest.mark.parametrize("t", [1, 4, 8])
def test_training_and_rollout_history_align(t, stride):
    temporal = dict(window_size=t, sampling_stride=stride, window_stride=1,
                    rollout_frequency=30, use_geometry_history=True)
    assert expert_stride(temporal, 30) == stride
    expected = window_indices((t-1)*stride+1, t, stride, 1)[0]
    history = WindowHistory(t, stride)
    for i, step in enumerate(expected):
        step = int(step)
        x = np.array([step], dtype=np.float32)
        window = history.append(step, x, x, x)
        if i < t-1:
            assert window is None
    for array in window:
        np.testing.assert_array_equal(array[0, :, 0], expected)
    history.reset()
    assert (history.append(0, x, x, x) is not None) == (t == 1)


@pytest.mark.parametrize("enabled", [True, False])
def test_geometry_history_flag(enabled):
    pytest.importorskip("nflows")
    temporal = dict(window_size=4, use_geometry_history=enabled)
    cfg = dict(layers=2, hidden_dim=16, residual_blocks=1)
    model = make_flow(temporal, 4, 2, cfg).eval()
    q = torch.randn(3, 4, 2)
    left = torch.randn(3, 4, 4)
    right = torch.randn(3, 4, 4)
    with torch.no_grad():
        scores = model.scores(left, right, q)
        assert scores["left"].shape == (3,)
        assert torch.isfinite(scores["left"]).all()
        assert model.scores(left, right, q, active_sides=("right",)).keys() == {"right"}
        changed = left.clone()
        changed[:, :-1, :] += 3
        updated = model.scores(changed, right, q)["left"]
        if not enabled:
            torch.testing.assert_close(updated, scores["left"])
        else:
            assert not torch.allclose(updated, scores["left"])
    loss = model.scores(left, right, q)["left"].mean()
    loss.backward()
    assert any(p.grad is not None for p in model.flows["left"].parameters())


@pytest.mark.parametrize("bad", ["false", 0, None])
def test_invalid_flag(bad):
    with pytest.raises(ValueError):
        use_geometry_history({"use_geometry_history": bad})
