"""Conditional RealNVP-style density using unmodified nflows components."""
import torch
from torch import nn

def build_flow(input_dim, condition_dim, cfg):
    from nflows.flows.base import Flow
    from nflows.distributions.normal import StandardNormal
    from nflows.transforms.base import CompositeTransform
    from nflows.transforms.coupling import AffineCouplingTransform
    from nflows.transforms.permutations import RandomPermutation
    from nflows.nn.nets import ResidualNet
    from nflows.utils.torchutils import create_alternating_binary_mask
    if input_dim < 2 or condition_dim < 1 or cfg["layers"] < 1:
        raise ValueError("Invalid flow dimensions")
    transforms = []
    for i in range(cfg["layers"]):
        transforms.append(AffineCouplingTransform(
            mask=create_alternating_binary_mask(input_dim, even=(i%2==0)),
            transform_net_create_fn=lambda a,b: ResidualNet(
                in_features=a, out_features=b, hidden_features=cfg["hidden_dim"],
                context_features=condition_dim, num_blocks=cfg["residual_blocks"],
                dropout_probability=0.0, use_batch_norm=False)))
        transforms.append(RandomPermutation(features=input_dim))
    return Flow(CompositeTransform(transforms),StandardNormal([input_dim]))

class BimanualFlow(nn.Module):
    def __init__(self, t, feature_dim, state_dim, cfg):
        super().__init__()
        self.t,self.feature_dim,self.state_dim=t,feature_dim,state_dim
        self.flows=nn.ModuleDict({s:build_flow(t*feature_dim,t*state_dim,cfg)
                                  for s in ("left","right")})
    def scores(self,left,right,joint, *, active_sides=None):
        if joint.ndim != 3 or joint.shape[1:] != (self.t,self.state_dim):
            raise ValueError("Unexpected joint window shape")
        context=joint.flatten(1)
        result={}
        if active_sides is None:
            active_sides = ("left", "right")
        active_sides = tuple(active_sides)
        if (not active_sides or len(set(active_sides)) != len(active_sides)
                or any(side not in self.flows for side in active_sides)):
            raise ValueError("Invalid active Flow sides")
        for side,x in (("left",left),("right",right)):
            if side not in active_sides:
                continue
            if x.shape != (len(joint),self.t,self.feature_dim):
                raise ValueError("Unexpected geometry window shape")
            result[side]=-self.flows[side].log_prob(x.flatten(1),context=context)
        return result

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
