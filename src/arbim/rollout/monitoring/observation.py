"""DuoBench observation boundary for continuous-state geometry monitoring."""
def monitor_observation(raw, spec, camera_map):
    from arbim.envs.duobench import to_dataset_observation
    return to_dataset_observation(raw, spec, camera_map, binarize_state_gripper=False)

def validate_monitor(monitor, spec, env_cfg):
    tc = monitor.contract["temporal"]
    if env_cfg["frequency"] != tc["rollout_frequency"]:
        raise ValueError("Rollout FPS differs from trained Flow contract")
    expert = monitor.expert
    if expert["state_key"] != spec["state_key"] or monitor.meta["state_dim"] != spec["state_dim"]:
        raise ValueError("Expert/checkpoint state mismatch")
    names = expert["state_names"]
    if isinstance(names, dict):
        names = names.get("state_names")
    if names and tuple(names)!=tuple(spec.get("state_names",())):
        raise ValueError("Expert/checkpoint joint order mismatch")
    for side in ("left","right"):
        key = expert["camera_keys"][side]
        if env_cfg["camera_map"].get(key) != f"{side}_wrist":
            raise ValueError("Expert/rollout wrist mapping mismatch")
        c,h,w = spec["camera_shapes"][key]
        if [h,w,c] != expert["rgb_shapes"][side]:
            raise ValueError("Expert/checkpoint RGB resolution mismatch")
