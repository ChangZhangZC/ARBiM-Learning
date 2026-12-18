"""Pure routing, command composition and nonprivileged completion gate."""
from dataclasses import dataclass
import numpy as np

ARMS = ("left", "right")
SLICES = {"left": slice(0, 8), "right": slice(8, 16)}


def route_for(arms, cfg):
    arms = set(arms)
    if not arms or not arms <= set(ARMS):
        raise ValueError("Invalid OOD arms")
    key = "both_ood" if len(arms) == 2 else next(iter(arms)) + "_ood"
    route = cfg["routes"][key]
    if route == "abort" or not cfg["enabled"]:
        return None
    if not isinstance(route, dict) or set(route) != set(ARMS):
        raise ValueError(f"Invalid route: {key}")
    for side, source in route.items():
        if source in ("hold", "base"):
            continue
        if source not in cfg["policies"] or cfg["policies"][source]["arm"] != side:
            raise ValueError(f"Wrong recovery policy for {side}: {source}")
        if side == "right" and not cfg["right_enabled"]:
            raise ValueError("Right recovery disabled")
    if not cfg["right_enabled"] and route["right"] != "hold":
        raise ValueError("Right arm must hold when right routing is disabled")
    if not any(source not in ("hold", "base") for source in route.values()):
        raise ValueError("Recovery route must contain a learned policy")
    return dict(route)


def compose(route, hold, chunks, execute_steps):
    """Merge unnormalized commands, truncating to the shortest active chunk."""
    hold = np.asarray(hold, np.float32)
    if hold.shape != (16,) or not np.isfinite(hold).all() or execute_steps < 1:
        raise ValueError("Invalid hold action or execute_steps")
    lengths = [execute_steps]
    for side in ARMS:
        source = route[side]
        if source == "hold":
            continue
        c = np.asarray(chunks[source])
        dim = 16 if source == "base" else 8
        if c.ndim != 2 or c.shape[1] != dim or len(c) < 1 or not np.isfinite(c).all():
            raise ValueError(f"Invalid action chunk: {source}")
        lengths.append(len(c))
    n = min(lengths)
    result = np.broadcast_to(hold, (n, 16)).copy()
    for side in ARMS:
        source = route[side]
        sl = SLICES[side]
        if source == "hold":
            continue
        c = chunks[source]
        result[:, sl] = c[:n, sl] if source == "base" else c[:n]
    result[:, [7, 15]] = np.clip(result[:, [7, 15]], 0., 1.)
    return result


@dataclass
class Completion:
    anchors: dict
    config: dict

    def __post_init__(self):
        self.steps = 0
        self.stable = 0
        self.departed = {side: False for side in self.anchors}
        if not self.anchors or self.config["mode"] not in ("anchor", "fixed_steps"):
            raise ValueError("Invalid completion configuration")

    def update(self, state):
        self.steps += 1
        if self.config["mode"] == "fixed_steps":
            return self.steps >= self.config["fixed_steps"]
        good = True
        for side, anchor in self.anchors.items():
            q = np.asarray(state)[SLICES[side]]
            err = float(np.max(np.abs(q[:7]-anchor)))
            self.departed[side] |= err >= self.config["departure_joint_tol"]
            good &= (self.departed[side] and err <= self.config["return_joint_tol"]
                     and q[7] <= self.config["closed_gripper_max"])
        self.stable = self.stable + 1 if good and self.steps >= self.config["min_steps"] else 0
        return self.stable >= self.config["stable_steps"]


@dataclass
class LiftCompletion:
    """Proprioceptive stop only. Object contact/lift are reported separately."""
    config: dict
    scene: object
    steps: int = 0
    stable: int = 0
    low_z: float | None = None

    def update(self, state):
        self.steps += 1
        if not np.asarray(state)[7] <= self.config["closed_gripper_max"]:
            self.low_z, self.stable = None, 0
            return False
        z = float(self.scene.tcp().translation()[2])
        self.low_z = z if self.low_z is None else min(self.low_z, z)
        lifted = z - self.low_z >= self.config["lift_m"]
        self.stable = self.stable + 1 if lifted and self.steps >= self.config["min_steps"] else 0
        return self.stable >= self.config["stable_steps"]
