"""Enforce the original F23 native-grid scoring interface, no alternative measures."""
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


def score_with_site(pred,gt,spacing_zyx,case,site):
    p,g,sp,vol=_inputs(pred,gt,spacing_zyx)
    raw=site.score_case(p,g,sp,case)
    result=_checked(raw,vol['dice'])
    if not all(k in result for k in OPTIONAL):
        raise ValueError('Use the original 12 metric F23 implementation including gap metrics')
    for k in ('fp_ml','fn_ml'):
        if abs(vol[k]-result[k])>1e-5:
            raise ValueError('Check native spacing, unrounded mL, and FP/FN convention')
    fw,bw=directional_p95(p,g,sp,site)
    if not math.isfinite(fw+bw) or abs(max(fw,bw)-result['hd95'])>1.e-6:
        raise ValueError('Directional HD95 mismatch')
    result.update(hd_gt_to_pred=fw,hd_pred_to_gt=bw)
    return result


def directional_p95(p,g,sp,site):
    from scipy.spatial import cKDTree
    union=g|p
    slices=[]
    for axis in range(3):
        ij=np.flatnonzero(union.any(axis=tuple(k for k in range(3) if k!=axis)))
        slices.append(slice(ij[0],ij[-1]+1))
    a,b=(site.surface_points(m[tuple(slices)],np.asarray(sp)) for m in (g,p))
    return [float(np.percentile(cKDTree(y).query(x,workers=2)[0],95)) for x,y in ((a,b),(b,a))]
