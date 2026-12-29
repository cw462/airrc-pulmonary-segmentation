"""Native-grid, within-patient comparisons of block edits against frozen V90k."""
import numpy as np
from scipy.spatial import cKDTree

from evaluation.branch_metrics import branch_coverages, extract_reference_branches
from evaluation.skeleton_metrics import score_skeletons, skeleton_coordinates


def apply(v, c, take):
    """Apply accepted disjoint edits to a new Boolean mask in native ZYX order."""
    out = np.array(v, dtype=bool, order="C", copy=True)
    out.ravel()[c["idx"][np.asarray(take, dtype=bool)[c["group"]]]] ^= True
    return out


def _surface(mask, sp):
    """Six-neighbour erosion boundary, with the exterior treated as background."""
    flat = np.flatnonzero(mask)
    if not flat.size:
        raise ValueError("HD95 requires nonempty masks")
    coords = np.column_stack(np.unravel_index(flat, mask.shape))
    boundary = np.any((coords == 0) | (coords == np.asarray(mask.shape) - 1), axis=1)
    interior = flat[~boundary]
    fg = mask.ravel()
    exposed = np.zeros(interior.size, dtype=bool)
    for stride in (1, mask.shape[2], mask.shape[1] * mask.shape[2]):
        exposed |= ~fg[interior - stride] | ~fg[interior + stride]
    boundary[~boundary] = exposed
    return coords[boundary] * sp, flat


def score(y, v, sp, direction, c, policies, full=False):
    """Return V90k and policy rows. Percent scores, distances in mm and volumes in mL.

    n_add and n_drop count accepted blocks. gained and lost use the same eligible
    reference branches for every prediction, with coverage crossing 80%.
    """
    y = np.ascontiguousarray(y, dtype=bool)
    v = np.ascontiguousarray(v, dtype=bool)
    sp = np.asarray(sp, dtype=float)
    if y.shape != v.shape or y.ndim != 3:
        raise ValueError("Expected aligned native 3D masks")
    idx, group, add = c["idx"], c["group"], c["add"]
    adding = add[group]
    if np.any(adding == v.ravel()[idx]):
        raise ValueError("Candidate direction disagrees with V90k")
    labels = y.ravel()[idx]
    ml = float(np.prod(sp[::-1])) / 1000.
    graph = extract_reference_branches(skeleton_coordinates(y), sp[::-1], direction)
    ref, vox = _surface(y, sp)
    ref_tree = cKDTree(ref)
    ny = len(vox)
    del vox

    def measure(pred):
        pts, fg = _surface(pred, sp)
        tp = int(np.count_nonzero(y.ravel()[fg]))
        hd_pred_gt = float(np.percentile(ref_tree.query(pts)[0], 95))
        hd_gt_pred = float(np.percentile(cKDTree(pts).query(ref)[0], 95))
        b, branches = branch_coverages(graph, pred)
        hits = np.array([r["detected80"] for r in branches if not r["exclusion_reason"]], bool)
        if not len(hits):
            raise ValueError("No eligible reference branches for BDR80")
        row = dict(dice=200. * tp / (ny + len(fg)), bdr80=100. * b["branch_detection_rate_80"],
                   hd95=max(hd_pred_gt, hd_gt_pred), hd_pred_gt=hd_pred_gt, hd_gt_pred=hd_gt_pred,
                   fp_ml=(len(fg) - tp) * ml, fn_ml=(ny - tp) * ml)
        if full:
            from surface1 import nsd
            sk, _ = score_skeletons(y, pred, graph["coords_zyx"])
            row.update(cldice=100. * sk["cldice_recomputed"], nsd=100. * nsd(y, pred, sp),
                       tsens=100. * sk["skeleton_recall"], tprec=100. * sk["skeleton_precision"])
            if not np.isfinite(list(row.values())).all():
                raise ValueError("Nonfinite full-volume metric")
        return row, hits

    # Risk gates can leave two policies with exactly the same accepted blocks.
    base = np.zeros(len(add), dtype=bool)
    scores, old = measure(v)
    measured = {base.tobytes(): (scores, old)}
    rows = []
    for method, take in [("V90k", base), *policies.items()]:
        take = np.asarray(take, dtype=bool)
        if take.shape != add.shape:
            raise ValueError("Expected one decision per candidate block")
        key = take.tobytes()
        if key not in measured:
            measured[key] = measure(apply(v, c, take))
        metrics, hits = measured[key]
        accepted = take[group]
        pos, neg = accepted & adding, accepted & ~adding
        rows.append(dict(method=method, **metrics,
                         gained=int((hits & ~old).sum()), lost=int((old & ~hits).sum()),
                         fix_fn=int((pos & labels).sum()), new_fp=int((pos & ~labels).sum()),
                         fix_fp=int((neg & ~labels).sum()), new_fn=int((neg & labels).sum()),
                         actions=int(take.sum()), n_add=int((take & add).sum()),
                         n_drop=int((take & ~add).sum()), added_vox=int(pos.sum()),
                         deleted_vox=int(neg.sum())))
    return rows
