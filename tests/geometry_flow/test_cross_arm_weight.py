import pytest
import torch
from torch import nn

from arbim.geometry_flow import model as gm


class ContextProbe(nn.Module):
    """Probe the actual context sent to log_prob without requiring nflows."""
    def log_prob(self, x, context):
        self.last_context = context
        return -context.square().sum(dim=-1)


@pytest.mark.parametrize("cls", [gm.BimanualFlow, gm.CurrentGeometryFlow])
@pytest.mark.parametrize("weight", [1.0, 0.5, 0.2, 0.0])
def test_arm_context_in_scores(monkeypatch, cls, weight):
    monkeypatch.setattr(gm, "build_flow", lambda *args: ContextProbe())
    flow = cls(3, 4, 16, {"cross_arm_weight": weight})
    q = torch.arange(96, dtype=torch.float32).reshape(2, 3, 16)
    x = torch.zeros(2, 3, 4)
    scores = flow.scores(x, x, q)
    for side in ("left", "right"):
        expected = q.clone()
        opposite = slice(8, 16) if side == "left" else slice(0, 8)
        expected[..., opposite] *= weight ** 0.5
        torch.testing.assert_close(flow.flows[side].last_context, expected.flatten(1))
        torch.testing.assert_close(scores[side], expected.flatten(1).square().sum(1))
    if weight == 0:
        changed = q.clone()
        changed[..., :8] += 1000
        right = flow.scores(x, x, changed, active_sides=("right",))
        torch.testing.assert_close(right["right"], scores["right"], rtol=0, atol=0)
        changed = q.clone()
        changed[..., 8:] += 1000
        left = flow.scores(x, x, changed, active_sides=("left",))
        torch.testing.assert_close(left["left"], scores["left"], rtol=0, atol=0)


@pytest.mark.parametrize("cls", [gm.BimanualFlow, gm.CurrentGeometryFlow])
def test_legacy_default(monkeypatch, cls):
    monkeypatch.setattr(gm, "build_flow", lambda *args: ContextProbe())
    flow = cls(2, 4, 6, {})
    q = torch.randn(3, 2, 6)
    x = torch.randn(3, 2, 4)
    scores = flow.scores(x, x, q)
    for side in ("left", "right"):
        torch.testing.assert_close(flow.flows[side].last_context, q.flatten(1), rtol=0, atol=0)
        torch.testing.assert_close(scores[side], q.flatten(1).square().sum(1))


@pytest.mark.parametrize("weight", [-0.1, 1.1, float("nan"), True, "0.2"])
def test_invalid_weight(weight):
    with pytest.raises(ValueError):
        gm.cross_arm_weight({"cross_arm_weight": weight}, 16)


def test_layout_validation():
    from arbim.envs.duobench import RCS_NAMES
    cfg = {"cross_arm_weight": 0.2}
    meta = {"state_dim": 16, "expert": {"state_names": list(RCS_NAMES)}}
    gm.validate_context_layout(cfg, meta)
    with pytest.raises(ValueError):
        gm.validate_context_layout(cfg, {"state_dim": 16, "expert": {}})
    with pytest.raises(ValueError):
        gm.validate_context_layout(cfg, {"state_dim": 16, "expert": {"state_names": list(reversed(RCS_NAMES))}})
    with pytest.raises(ValueError):
        gm.cross_arm_weight(cfg, 18)


@pytest.mark.parametrize("cls", [gm.BimanualFlow, gm.CurrentGeometryFlow])
def test_real_flow_local_only(cls):
    pytest.importorskip("nflows")
    torch.manual_seed(42)
    cfg = dict(layers=2, hidden_dim=16, residual_blocks=1, cross_arm_weight=0)
    flow = cls(2, 4, 16, cfg).eval()
    q = torch.randn(3, 2, 16)
    x = torch.randn(3, 2, 4)
    with torch.no_grad():
        reference = flow.scores(x, x, q)
        changed = q.clone()
        changed[..., :8] += 100
        torch.testing.assert_close(flow.scores(x, x, changed)["right"], reference["right"], rtol=0, atol=0)
        changed = q.clone()
        changed[..., 8:] += 100
        torch.testing.assert_close(flow.scores(x, x, changed)["left"], reference["left"], rtol=0, atol=0)
