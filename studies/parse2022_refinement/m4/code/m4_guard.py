"""Prediction-only edit scoring and local 26-connectivity for M4."""
import numpy as np
from scipy.ndimage import label


_NEIGHBOURS = np.ones((3, 3, 3), dtype=bool)


def decision(base, prob, mode):
    """Score edits on the q scale. Calibrate drop and add cutoffs separately.

    At Dice 0.88 the single-edit gains are 2q-1.12 and 2q-0.88. M4-B
    retains M3-A2's risk weights on the half-gain scale. Removing a likely
    centerline point incurs the larger penalty (0.21), while distant surface
    damage penalizes either edit (0.12). A score of -1 vetoes an action.
    """
    base = np.asarray(base, dtype=bool)
    drop, add, line, risk = np.asarray(prob, dtype=np.float32).T
    score = np.where(base, drop, add)
    if mode == 'B':
        score -= .21 * base * line + .12 * risk
        score[(base & (line >= .50)) | (risk >= .65)] = -1.
    return score


def apply(b, idx, proposal):
    """Flip selected native-grid points in C order, removing before adding.

    Candidates have already passed the geometric domain and score gates.
    Requiring one foreground component in the 26-neighbour ring prevents
    splitting an existing path or joining locally disconnected branches.
    """
    chosen = np.sort(np.asarray(idx)[np.asarray(proposal, dtype=bool)])
    if not len(chosen):
        return b.copy(order='C')
    present = b.ravel()[chosen]
    out = np.pad(b, 1)
    labels = np.empty((3, 3, 3), dtype=np.uint8)
    for z, y, x in zip(*np.unravel_index(chosen[present], b.shape)):
        patch = out[z:z+3, y:y+3, x:x+3]
        patch[1, 1, 1] = False
        if label(patch, _NEIGHBOURS, output=labels) != 1:
            patch[1, 1, 1] = True

    # Freeze face contact before adding, so no point can grow from another
    # new point alone. Test connectivity on the evolving mask.
    z, y, x = (v + 1 for v in np.unravel_index(chosen[~present], b.shape))
    attached = (out[z-1, y, x] | out[z+1, y, x] | out[z, y-1, x] |
                out[z, y+1, x] | out[z, y, x-1] | out[z, y, x+1])
    for i, j, k in zip(z[attached], y[attached], x[attached]):
        patch = out[i-1:i+2, j-1:j+2, k-1:k+2]
        if label(patch, _NEIGHBOURS, output=labels) == 1:
            patch[1, 1, 1] = True
    return out[1:-1, 1:-1, 1:-1].copy(order='C')
