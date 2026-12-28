"""F23 native-grid PARSE2022 validation. Reference branches use physical length."""
import numpy as np
import SimpleITK as sitk
from scipy.spatial import cKDTree

from plan22 import DATA, SHARED, SPLIT
from evaluate_airrc import surface_points
from evaluation.branch_metrics import branch_coverages, extract_reference_branches
from evaluation.skeleton_metrics import skeleton_coordinates, score_skeletons
from surface1 import nsd


LABELS = SHARED / "raw" / DATA.name / "labelsVa"
VAL = tuple(SPLIT["val"])
_graphs = {}


def _reference(case, gt, spacing):
    if case not in VAL:
        raise ValueError("Scoring is restricted to the validation split")
    if case not in _graphs:
        header = sitk.ImageFileReader()
        header.SetFileName(str(LABELS / (case + ".nii.gz")))
        header.ReadImageInformation()
        if tuple(header.GetSize()[::-1]) != gt.shape or not np.allclose(
            header.GetSpacing()[::-1], spacing, rtol=0, atol=1e-6
        ):
            raise ValueError("Native label geometry mismatch")
        _graphs[case] = extract_reference_branches(
            skeleton_coordinates(gt), header.GetSpacing(), header.GetDirection()
        )
    return _graphs[case]


def _hd95(gt, pred, spacing):
    # evaluate_airrc.score_class measures distances between eroded-mask surface voxels.
    union = gt | pred
    bounds = []
    for axis in range(3):
        occupied = np.flatnonzero(union.any(axis=tuple(d for d in range(3) if d != axis)))
        bounds.append(slice(occupied[0], occupied[-1] + 1))
    ref = surface_points(gt[tuple(bounds)], spacing)
    out = surface_points(pred[tuple(bounds)], spacing)
    return max(np.percentile(cKDTree(b).query(a, workers=2)[0], 95)
               for a, b in ((ref, out), (out, ref)))


def _gaps(graph, pred):
    # score_v2.missing_components gives each missed endpoint half its edge length.
    covered = pred[tuple(graph["coords_zyx"].T)]
    for branch in graph["branches"]:
        if branch["exclusion_reason"]:
            continue
        neighbors, weight = {}, {}
        for (a, b), length in zip(branch["edges"], branch["edge_lengths_mm"]):
            for i, j in ((a, b), (b, a)):
                if covered[i]:
                    continue
                weight[i] = weight.get(i, 0.) + length / 2.
                neighbors.setdefault(i, [])
                if not covered[j]:
                    neighbors[i].append(j)
        while neighbors:
            stack = [next(iter(neighbors))]
            total = 0.
            while stack:
                i = stack.pop()
                if i in neighbors:
                    total += weight[i]
                    stack.extend(neighbors.pop(i))
            yield float(total)


def score_case(pred, gt, spacing_zyx, case):
    """Score the same aligned Boolean masks used by parse_run.metrics.score_with_site."""
    spacing = np.asarray(spacing_zyx, dtype=float)
    graph = _reference(case, gt, spacing)
    skeleton, _ = score_skeletons(gt, pred, graph["coords_zyx"])
    branches, _ = branch_coverages(graph, pred)
    gaps = list(_gaps(graph, pred))
    tp = np.count_nonzero(gt & pred)
    a, b = np.count_nonzero(gt), np.count_nonzero(pred)
    ml = np.prod(spacing[::-1]) / 1000.
    return dict(
        dice=100. * (2 * tp / (a + b)),
        cldice=100. * skeleton["cldice_recomputed"],
        tsens=100. * skeleton["skeleton_recall"],
        tprec=100. * skeleton["skeleton_precision"],
        bdr80=100. * branches["branch_detection_rate_80"],
        hd95=_hd95(gt, pred, spacing),
        nsd=100. * nsd(gt, pred, spacing),
        fp_ml=(b - tp) * ml,
        fn_ml=(a - tp) * ml,
        longest_gap_mm=max(gaps, default=0.),
        missed_length_mm=sum(gaps),
        gaps_ge3mm=sum(x >= 3. for x in gaps),
    )
