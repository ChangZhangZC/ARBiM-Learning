"""Validate lighting YAML and edit only an isolated, uncompiled MjSpec."""
from pathlib import Path

import numpy as np
import yaml

CONFIG = Path(__file__).with_name("config")
DEFAULT_CONFIG = CONFIG / "front.yaml"
COLORS = {"ambient", "diffuse", "specular"}
COMMON = COLORS | {"active"}
LIGHT = COMMON | {"name", "type", "position", "direction", "castshadow", "cutoff", "exponent"}


def _check(values, allowed, label):
    if not isinstance(values, dict) or set(values) - allowed:
        raise ValueError(f"Invalid {label} mapping, allowed keys: {sorted(allowed)}")
    for key, value in values.items():
        if key in {"active", "enabled", "replace_scene_lights", "castshadow"}:
            if type(value) is not bool:
                raise ValueError(f"{label}.{key} must be a boolean")
        if key in COLORS | {"direction", "position"}:
            if (not isinstance(value, list) or len(value) != 3
                    or any(type(v) not in (int, float) or not np.isfinite(v) for v in value)):
                raise ValueError(f"{label}.{key} needs three finite numbers")
            if key in COLORS and min(value) < 0:
                raise ValueError(f"{label}.{key} cannot be negative")
            if key == "direction" and np.linalg.norm(value) < 1e-8:
                raise ValueError(f"{label}.direction cannot be zero")


def load_config(path):
    doc = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict) or set(doc) != {"lighting"}:
        raise ValueError(f"{path}: expected a lighting section")
    cfg = doc["lighting"]
    _check(cfg, {"enabled", "replace_scene_lights", "castshadow", "headlight", "lights"}, "lighting")
    if "enabled" not in cfg:
        raise ValueError("Specify lighting.enabled")
    _check(cfg.get("headlight", {}), COMMON, "headlight")
    lights = cfg.get("lights", [])
    if not isinstance(lights, list):
        raise ValueError("lights must be a list")
    names = set()
    for i, light in enumerate(lights):
        _check(light, LIGHT, f"lights[{i}]")
        name = light.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"Missing or duplicate light name at index {i}")
        names.add(name)
        if light.get("type") not in ("directional", "spot"):
            raise ValueError(f"{name}: expected directional or spot")
        for key, limit in (("cutoff", 90), ("exponent", 128)):
            if key in light:
                v = light[key]
                if light["type"] != "spot" or type(v) not in (int, float) or not 0 <= v <= limit:
                    raise ValueError(f"{name}: spot {key} must be in [0, {limit}]")
    return cfg


def apply_lighting(spec, cfg):
    """Apply one preset to a fresh scene copy, preserving omitted properties."""
    import mujoco as mj

    if not cfg["enabled"]:
        return
    if cfg.get("replace_scene_lights", False):
        for light in list(spec.lights):
            spec.delete(light)
    for key, value in cfg.get("headlight", {}).items():
        setattr(spec.visual.headlight, key, value)
    for light in spec.lights:
        if "castshadow" in cfg:
            light.castshadow = cfg["castshadow"]
    for source in cfg.get("lights", []):
        if any(light.name == source["name"] for light in spec.lights):
            raise ValueError(f"Light already exists: {source['name']}")
        light = spec.worldbody.add_light()
        light.name = source["name"]
        light.type = (mj.mjtLightType.mjLIGHT_DIRECTIONAL if source["type"] == "directional"
                      else mj.mjtLightType.mjLIGHT_SPOT)
        light.pos = source.get("position", [0, 0, 2])
        direction = np.asarray(source.get("direction", [0, 0, -1]), dtype=float)
        light.dir = direction / np.linalg.norm(direction)
        light.castshadow = source.get("castshadow", cfg.get("castshadow", True))
        for key in (COMMON | {"cutoff", "exponent"}) & source.keys():
            setattr(light, key, source[key])
