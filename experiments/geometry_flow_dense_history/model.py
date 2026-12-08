"""Separate geometry target history from joint context without changing nflows."""
import torch
from torch import nn
from experiments.geometry_flow.conditional_flow import BimanualFlow, build_flow


def use_geometry_history(temporal):
    value = temporal["use_geometry_history"]
    if type(value) is not bool:
        raise ValueError("temporal.use_geometry_history must be true or false")
    return value


class CurrentGeometryFlow(nn.Module):
    """Current geometry density conditioned on the entire joint history."""
    def __init__(self, t, feature_dim, state_dim, cfg):
        super().__init__()
        self.t, self.feature_dim, self.state_dim = t, feature_dim, state_dim
        self.flows = nn.ModuleDict({
            side: build_flow(feature_dim, t * state_dim, cfg)
            for side in ("left", "right")
        })

    def scores(self, left, right, joint, *, active_sides=None):
        if joint.ndim != 3 or joint.shape[1:] != (self.t, self.state_dim):
            raise ValueError("Unexpected joint window shape")
        active_sides = ("left", "right") if active_sides is None else tuple(active_sides)
        if (not active_sides or len(set(active_sides)) != len(active_sides)
                or any(side not in self.flows for side in active_sides)):
            raise ValueError("Invalid active Flow sides")
        result = {}
        context = joint.flatten(1)
        for side, x in (("left", left), ("right", right)):
            if side not in active_sides:
                continue
            if x.shape != (len(joint), self.t, self.feature_dim):
                raise ValueError("Unexpected geometry window shape")
            result[side] = -self.flows[side].log_prob(x[:, -1, :], context=context)
        return result


def make_flow(temporal, feature_dim, state_dim, cfg):
    cls = BimanualFlow if use_geometry_history(temporal) else CurrentGeometryFlow
    return cls(temporal["window_size"], feature_dim, state_dim, cfg)
