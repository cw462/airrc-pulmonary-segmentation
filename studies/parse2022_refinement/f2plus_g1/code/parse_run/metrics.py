"""Original-grid binary PARSE metrics for F2+ and G1, in z,y,x order.

Use score_with_site(..., case, site) on val16 only. The site adapter supplies
either its original evaluator or its ORIGINAL GT-skeleton branch-ID maps.
There is no connected-component or predicted-branch fallback for BDR80.
The loader must verify physical orientation/origin before passing NumPy arrays.
Core metric units: percentages (0..100), HD95 in mm, FP/FN in mL.
"""
from collections.abc import Mapping
import math

import numpy as np


PERCENT = ("dice", "cldice", "nsd", "tsens", "tprec", "bdr80")
REQUIRED = PERCENT + ("hd95", "fp_ml", "fn_ml")
OPTIONAL = ("longest_gap_mm", "missed_length_mm", "gaps_ge3mm")


def _binary(a):
    a = np.asarray(a)
    if a.ndim != 3 or min(a.shape) < 1 or a.dtype.kind not in "buif":
        raise ValueError("Need a nonempty, single-channel 3D mask")
    if a.dtype.kind != "b":
        for start in range(0, len(a), 16):
            slab = a[start:start+16]
            if not np.all((slab == 0) | (slab == 1)):
                raise ValueError("Masks must contain 0 and 1 only, not probabilities or ignore labels")
    return a.astype(bool, copy=False)


def _inputs(pred, gt, spacing_zyx):
    p, g = _binary(pred), _binary(gt)
    spacing = np.asarray(spacing_zyx, dtype=np.float64)
    if p.shape != g.shape:
        raise ValueError("Prediction and GT must share the original grid")
    if spacing.shape != (3,) or not np.isfinite(spacing).all() or spacing.min() <= 0:
        raise ValueError("Expected positive, finite spacing in z,y,x order")
    n, m = int(np.count_nonzero(p)), int(np.count_nonzero(g))
    if not n or not m:
        raise ValueError("Empty prediction or GT would give a non-finite HD95; inspect rather than skip")
    tp = int(np.count_nonzero(p & g))
    ml = float(np.prod(spacing))/1000.
    volume = dict(dice=200.*tp/(n+m), fp_ml=(n-tp)*ml, fn_ml=(m-tp)*ml)
    return p, g, tuple(map(float, spacing)), volume


def _branch80(p, ids):
    ids = np.asarray(ids)
    if ids.shape != p.shape or ids.dtype.kind not in "iu" or ids.min() < 0:
        raise ValueError("GT branch IDs must be nonnegative integers on the native grid")
    mask = ids > 0
    if not mask.any():
        raise ValueError("No reference branches; cannot compute BDR80")
    # Sparse and nonconsecutive positive IDs, one vote per GT branch.
    _, inverse, total = np.unique(ids[mask], return_inverse=True, return_counts=True)
    hits = np.bincount(inverse, weights=p[mask], minlength=len(total)).astype(np.int64)
    return 100.*float(np.mean(5*hits >= 4*total))


def _checked(values, dice):
    if not isinstance(values, Mapping) or not all(m in values for m in REQUIRED):
        raise ValueError("score_case must supply all metrics: " + ", ".join(REQUIRED))
    result = {}
    for m in (*REQUIRED, *OPTIONAL):
        if m not in values:
            continue
        value = np.asarray(values[m])
        if value.ndim != 0 or value.dtype.kind not in "iuf":
            raise ValueError(f"Expected a numeric scalar for {m}")
        x = float(value)
        if not math.isfinite(x) or x < 0 or (m in PERCENT and x > 100):
            raise ValueError(f"Invalid {m}; percentages must be in [0,100], distances and volumes finite")
        if m == "gaps_ge3mm" and not x.is_integer():
            raise ValueError("gaps_ge3mm must be an integer count")
        result[m] = x
    if not math.isclose(result["dice"], dice, rel_tol=0., abs_tol=1.e-6):
        raise ValueError("Dice mismatch. Supply unrounded 0..100 percentages from the same hard masks")
    return result


def _reference(p, g, spacing, volume, ids):
    """Match the site's reference_metrics.py. No substitution of another HD95."""
    from skimage.morphology import skeletonize
    from surface_distance import metrics as surf

    bdr80 = _branch80(p, ids)
    union = p | g
    box = []
    for i, n in enumerate(p.shape):
        used = np.flatnonzero(union.any(axis=tuple(j for j in range(3) if j != i)))
        box.append(slice(max(0, int(used[0])-1), min(n, int(used[-1])+2)))
    del union
    p, g = p[tuple(box)], g[tuple(box)]
    sp = np.asarray(skeletonize(np.ascontiguousarray(p), method="lee"), bool)
    sg = np.asarray(skeletonize(np.ascontiguousarray(g), method="lee"), bool)
    ns, ng = np.count_nonzero(sp), np.count_nonzero(sg)
    if not ns or not ng:
        raise ValueError("Lee returned an empty skeleton; Tprec or Tsens would be undefined")
    precision = np.count_nonzero(sp & g)/ns
    recall = np.count_nonzero(sg & p)/ng
    cl = 2.*precision*recall/(precision+recall) if precision+recall else 0.
    del sp, sg
    dist = surf.compute_surface_distances(g, p, spacing)
    values = dict(**volume, bdr80=bdr80, tprec=100.*precision, tsens=100.*recall, cldice=100.*cl,
                  nsd=100.*surf.compute_surface_dice_at_tolerance(dist, 1.),
                  hd95=float(surf.compute_robust_hausdorff(dist, 95)))
    return _checked(values, volume["dice"])


def score_case(pred, gt, spacing_zyx, branch_ids):
    """Reference scoring with the site's original GT branch IDs, not paths rebuilt on predictions."""
    p, g, spacing, volume = _inputs(pred, gt, spacing_zyx)
    return _reference(p, g, spacing, volume, branch_ids)


def score_with_site(pred, gt, spacing_zyx, case, site):
    """Prefer the original evaluator. Never catch its failure and silently change metrics."""
    scorer = getattr(site, "score_case", None)
    ids_for_case = getattr(site, "branch_ids", None)
    if not callable(scorer) and not callable(ids_for_case):
        raise RuntimeError("Provide the local val16 evaluator site.score_case(pred,gt,spacing_zyx,case) "
                           "or site.branch_ids(case) for the original GT branch-ID map")
    p, g, spacing, volume = _inputs(pred, gt, spacing_zyx)
    if callable(scorer):
        return _checked(scorer(p, g, spacing, case), volume["dice"])
    return _reference(p, g, spacing, volume, ids_for_case(case))
