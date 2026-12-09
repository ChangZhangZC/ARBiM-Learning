"""Offline dual-anchor experiment. Existing Geometry Flow pipeline is untouched."""
import numpy as np

from ..common import SIDES
from ..reference_points import validate_reference, points_for, patch_bounds


def validate_pair(config):
    ref = validate_reference(config)
    for side in SIDES:
        block = ref[side]
        if list(block["anchors"]) != ["a1", "a2"]:
            raise ValueError(f"{side}: select exactly a1 (near), then a2 (far)")
        if not block.get("checks"):
            raise ValueError(f"{side}: select at least one independent check patch")
        if not block.get("probes"):
            raise ValueError(f"{side}: select at least one scene probe")
    return ref


def validate_patches(ref, side, shape):
    patches = []
    for role, name, uv in points_for(ref,side):
        x,y,X,Y = patch_bounds(uv,shape,ref["patch_size"])
        for other,(a,b,c,d) in patches:
            if x<c and a<X and y<d and b<Y:
                raise ValueError(f"{side}: overlapping patches {other} and {name}")
        patches.append((name,(x,y,X,Y)))


def reference_gap(episodes, *, unrestricted=False):
    """Strict signed median, or positive display-only scale for unrestricted tests."""

    if not episodes:
        raise ValueError("At least one gap-reference episode required")
    medians = []
    for raw in episodes:
        raw = np.asarray(raw,dtype=np.float64)
        if raw.ndim != 2 or raw.shape[1] < 2 or not len(raw):
            raise ValueError("Expected [frames, points] with a1/a2 first")
        gaps = raw[:,1]-raw[:,0]
        if not np.isfinite(gaps).all():
            raise ValueError("Nonfinite reference gap")
        if unrestricted:
            # Ignore exact zeros for display scaling only; never reject the pair.
            magnitudes = np.abs(gaps[gaps != 0])
            if len(magnitudes):
                medians.append(np.median(magnitudes))
        else:
            medians.append(np.median(gaps))
    if unrestricted:
        # All-zero pairs still produce diagnostics; normalized frames are undefined.
        return float(np.median(medians)) if medians else 1.0
    gap = float(np.median(medians))
    if not np.isfinite(gap) or gap <= 1e-8:
        raise ValueError("Reference gap nonpositive/near zero: verify near/far order or select a different pair")
    return gap


def normalize_points(raw, gap_ref, min_gap_ratio=.3, *, unrestricted=False):
    """Per-frame R=(D-a1)/(a2-a1). Invalid rows remain NaN; no fallback/clipping."""
    raw = np.asarray(raw,dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] < 2 or not len(raw):
        raise ValueError("Expected [frames, points] with a1/a2 first")
    if not unrestricted:
        if not np.isfinite(gap_ref) or gap_ref <= 1e-8:
            raise ValueError("Invalid reference gap")
        if not np.isfinite(min_gap_ratio) or not 0 < min_gap_ratio <= 1:
            raise ValueError("min_gap_ratio must be in (0,1]")
    gap = raw[:,1]-raw[:,0]
    reasons = np.full(len(raw),"",dtype=object)
    finite = np.isfinite(raw).all(axis=1) & np.isfinite(gap)
    reasons[~finite] = "nonfinite"
    if unrestricted:
        reasons[finite & (gap == 0)] = "zero_gap"
    else:
        reasons[finite & (gap <= 0)] = "zero_or_reversed_gap"
        threshold = max(1e-8,min_gap_ratio*gap_ref)
        reasons[finite & (gap > 0) & (gap <= threshold)] = "small_gap"
    valid = reasons == ""
    aligned = np.full_like(raw,np.nan)
    coeff = np.full((len(raw),2),np.nan)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        aligned[valid] = (raw[valid]-raw[valid,:1])/gap[valid,None]
        coeff[valid,0] = 1/gap[valid]
        coeff[valid,1] = -raw[valid,0]/gap[valid]
    bad = valid & (~np.isfinite(aligned).all(axis=1) | ~np.isfinite(coeff).all(axis=1))
    reasons[bad] = "nonfinite_normalized"
    aligned[bad] = np.nan
    coeff[bad] = np.nan
    valid = reasons == ""
    return aligned, coeff, gap, valid, reasons


def normalize_depth(depth, anchor_near, anchor_far, gap_ref, min_gap_ratio=.3, *, unrestricted=False):
    """Transform full depth before any ROI. Return None for invalid frames."""
    _,_,gap,valid,_ = normalize_points([[anchor_near,anchor_far]],gap_ref,min_gap_ratio,unrestricted=unrestricted)
    if not valid[0]:
        return None
    image = np.asarray(depth,dtype=np.float64)
    if not np.isfinite(image).all():
        return None
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        aligned = (image-anchor_near)/gap[0]
    return aligned if np.isfinite(aligned).all() else None
