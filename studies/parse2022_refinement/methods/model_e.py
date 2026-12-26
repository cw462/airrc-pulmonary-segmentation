"""Reachable-margin loss for the PARSE2022 dual-scale head."""
import numpy as np
import torch
import torch.nn.functional as F
from . import model_d as D

NAMES = {"E_D3": "D3", "E_D4": "D4", "E1": "D4"}
ETA = 0.90

def Variant(core, arm):
    # D3 and D4 instantiate the identical module tree, including the discarded head.
    return D.Variant(core, NAMES[arm])

def config_for(arm):
    return dict(**D.config_for(NAMES[arm]), parent=NAMES[arm],
                margin_mode={"E_D3":"off", "E_D4":"fixed", "E1":"reachable"}[arm],
                eta=ETA if arm=="E1" else None, max_margin=.25,
                margin_weight=0. if arm=="E_D3" else .05,
                normalization="original per-side error count, floor=32")

@torch.no_grad()
def error_sets(z, aux, label, ordered):
    teacher = z.detach().float() - aux["delta"].detach().float()
    valid = torch.as_tensor(np.stack([o[3] for o in ordered]),
                            dtype=torch.bool, device=z.device)[:, None]
    assert teacher.shape == valid.shape == label.shape
    y = label == 1
    fn = valid & y & (teacher >= -2.) & (teacher < 0.)
    fp = valid & ~y & (teacher >= 0.) & (teacher <= 2.)
    down = 1.5 * aux["uncertainty"].detach().float()
    up = down + 3.5 * aux["bridge"].detach().float()
    return teacher, fn, fp, up, down

def reachable_margin(z, aux, label, ordered):
    z = z.float()
    z0, fn, fp, up, down = error_sets(z, aux, label, ordered)
    def side(mask, sign, capacity):
        # Outside the budget, drop only this hinge. Other supervision stays active.
        room = ETA * capacity - z0.abs()
        active = mask & (room > 0.)
        margin = room.clamp(min=0., max=.25)
        num = (F.relu(margin - sign*z) * active).sum()
        # Match D4 denominators, including the inactive original errors.
        return num / mask.sum().clamp_min(32)
    return .5 * (side(fn, +1, up) + side(fp, -1, down))

def refine_loss(outputs, aux, labels, ordered, step, arm):
    if arm != "E1":
        return D.refine_loss(outputs, aux, labels, ordered, step, NAMES[arm])
    # D3 already includes center protection and the 0.03 branch term.
    base, extra = D.refine_loss(outputs, aux, labels, ordered, step, "D3")
    z = outputs[0][:,1:2].float() - outputs[0][:,:1].float()
    warm = min((step + 1) / 1000., 1.)
    return base, extra + .05 * warm * reachable_margin(z, aux, labels[0], ordered)

@torch.no_grad()
def count_errors(outputs, aux, labels, ordered):
    """Training-patch audit only. Fractions must use the indicated denominators."""
    z = outputs[0][:,1:2].float() - outputs[0][:,:1].float()
    z0, fn, fp, up, down = error_sets(z, aux, labels[0], ordered)
    delta = aux["delta"].detach().float()
    r = delta / torch.where(delta > 0, up, down).clamp_min(1e-8)
    vals = {}
    for name, mask, sign, cap in (("FN", fn, 1, up), ("FP", fp, -1, down)):
        d = z0.abs()
        sel = mask & (ETA*cap > d)
        fixed_impossible = mask & (cap <= d+.25)
        for key, mm in (("all",mask), ("zero_unreachable",mask & (cap <= d)),
                        ("fixed_unreachable",fixed_impossible),
                        ("selected",sel), ("clipped",sel & (ETA*cap < d+.25)),
                        ("corrected_selected",sel & (sign*z > 0)),
                        ("saturated",mask & (r.abs() > .95)),
                        ("saturated_unreachable",fixed_impossible & (r.abs() > .95))):
            vals[name+"_"+key] = mm.sum()
    return dict(zip(vals, torch.stack(tuple(vals.values())).cpu().tolist()))
