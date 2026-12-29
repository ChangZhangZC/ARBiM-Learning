def scale_cube_xy(env, scale):
    """Scale only this environment's cube sampler, once before the first reset."""
    if type(scale) not in (float, int) or not 0 < scale <= 1:
        raise ValueError("cube_xy_scale must be in (0, 1]")
    if scale == 1:
        return
    from duobench.utils.helper_wrappers import RandomSquareObjsPos

    layer = env
    while layer is not None:
        if isinstance(layer, RandomSquareObjsPos) and layer.obj_joint_names == ["HingeChest_black_box_joint"]:
            layer.x_width *= scale
            layer.y_width *= scale
            return
        layer = getattr(layer, "env", None)
    raise RuntimeError("Hinge Chest cube sampler not found, cannot apply cube_xy_scale")
