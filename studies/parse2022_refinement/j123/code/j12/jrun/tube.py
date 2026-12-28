"""J2: competing transverse evidence for a signed local vessel correction.

All geometry assumes 0.8 mm isotropic CT and a stride-two auxiliary grid.
Teacher and labels are used only by tube_loss. Only one native signed update
is emitted. No hand-crafted connectivity postprocessing, skeleton or reference
mask is needed during prediction.
"""
from itertools import product
import math

import torch
from torch import nn
from torch.nn import functional as F


_AXES = tuple(a for a in product((-1, 0, 1), repeat=3) if a > (0, 0, 0))
_REDUCE = (1, 2, 3, 4)


def _ray_bank(radius):
    """Trilinear samples at a constant physical radius for all 13 axes.

    d is a unit vector, not a voxel offset. Thus a face diagonal is not
    sqrt(2) times longer than a cardinal chord. Exterior support is zero.
    Output channel order is all negative endpoints then all positive ones.
    """
    bank = torch.zeros(26, 1, *([2 * radius + 1] * 3))
    for side, sign in enumerate((-1, 1)):
        for j, axis in enumerate(_AXES):
            norm = math.sqrt(sum(v*v for v in axis))
            grid = [radius + sign * v * radius / norm for v in axis]
            for corner in product((0, 1), repeat=3):
                index = tuple(math.floor(a) + k for a, k in zip(grid, corner))
                weight = math.prod(max(0., 1. - abs(a-b)) for a, b in zip(grid, index))
                if weight:
                    bank[(side*13+j, 0, *index)] = weight
    return bank


def _transverse():
    a = torch.tensor(_AXES, dtype=torch.float32)
    # Each undirected axis has at least one exactly orthogonal discrete axis.
    m = ((a @ a.T) == 0).float()
    return (m / m.sum(1, keepdim=True))[:, :, None, None, None]


def _resize(x, spatial):
    return F.interpolate(x.float(), size=spatial, mode='trilinear', align_corners=False)


def _projection(ci, co):
    return nn.Sequential(nn.Conv3d(ci, co, 1, bias=False),
                         nn.GroupNorm(4, co), nn.SiLU())


def _signed_update(raw, q, support):
    """Use different slopes for adding and removing, with no dead ReLU at 0.

    The nonzero floor preserves a correction path for endpoints/bifurcations.
    This only controls the new head. The trainable base may change separately.
    """
    pos = .1 + .9 * q * (.2 + .8 * support)
    neg = .1 + .9 * (1. - q)
    gain = torch.where(raw > 0., pos,
                       torch.where(raw < 0., neg, .5 * (pos + neg)))
    return raw * gain


class Tube(nn.Module):
    """Half/full are pre-gate decoder features. z0 is the student PA margin."""

    def __init__(self, half_channels, full_channels, contrast=True):
        super().__init__()
        self.contrast = bool(contrast)
        self.register_buffer('near', _ray_bank(1), persistent=False)
        self.register_buffer('far', _ray_bank(2), persistent=False)
        self.register_buffer('transverse', _transverse(), persistent=False)
        self.prepare = _projection(half_channels+2, 12)
        self.local = nn.Sequential(nn.Conv3d(12, 12, 3, padding=1, groups=12,
                                             bias=False), nn.GroupNorm(4, 12), nn.SiLU())
        self.evidence = nn.Conv3d(12, 1, 1)
        self.orientation = nn.Conv3d(12, 13, 1)
        self.aggregate = _projection(12+3, 12)
        self.verify = nn.Conv3d(12, 1, 1)
        self.compact = nn.Conv3d(12, 4, 1, bias=False)
        self.native = _projection(full_channels, 4)
        self.write = nn.Conv3d(4+4+2, 1, 1, bias=False)
        nn.init.zeros_(self.write.weight)

    def path_support(self, evidence, direction):
        """Two-step bilateral propagation and its transverse competitor."""
        if evidence.ndim != 5 or evidence.size(1) != 1 or tuple(direction.shape) != (
                evidence.size(0), 13, *evidence.shape[2:]):
            raise ValueError("Expected one evidence value and 13 direction weights per cell")
        # No circular shifts, no replication of the missing side of a ray.
        near = F.conv3d(evidence, self.near.to(evidence.dtype), padding=1)
        far = F.conv3d(evidence, self.far.to(evidence.dtype), padding=2)
        m_neg, m_pos = (near * (.5 + .5*far)).chunk(2, 1)
        bilateral = torch.minimum(m_neg, m_pos)
        if self.contrast:
            lateral = F.conv3d(.5*(m_neg + m_pos),
                               self.transverse.to(m_neg.dtype)).clamp(0., 1.)
        else:
            lateral = torch.zeros_like(bilateral)
        weights = F.softmax(direction.float() + 4.*(bilateral.float()-lateral.float()), 1)
        b = (weights*bilateral).sum(1, keepdim=True)
        p = (weights*lateral).sum(1, keepdim=True)
        r = (weights*bilateral*(1.-lateral)).sum(1, keepdim=True).clamp(0., 1.)
        return b, p, r

    def forward(self, half, full, x, z0):
        if x.ndim!=5 or x.size(1)!=1 or z0.shape!=x.shape or full.ndim!=5 or half.ndim!=5:
            raise ValueError('J2 expects native B1ZYX CT and PA logit plus two decoder grids')
        shape = x.shape[2:]
        if (any(n%2 for n in shape) or full.shape[2:]!=shape or
                half.shape[2:]!=tuple(n//2 for n in shape) or
                x.size(0)!=full.size(0) or x.size(0)!=half.size(0)):
            raise ValueError('Misaligned native/half grids')
        ct = x.float()
        prior = (z0.detach().float()*.5).tanh()
        small = F.avg_pool3d(torch.cat((ct, prior), 1), 2, 2)
        h = self.prepare(torch.cat((half,small.to(half.dtype)),1))
        h = h + self.local(h)
        b,p,r = self.path_support(self.evidence(h).sigmoid(),self.orientation(h))
        g = self.aggregate(torch.cat((h,b.to(h.dtype),p.to(h.dtype),r.to(h.dtype)),1))
        verify = self.verify(g).float()
        native = self.native(full)
        low = _resize(self.compact(g),shape).to(native.dtype)
        highpass = ct-F.avg_pool3d(ct,3,stride=1,padding=1,count_include_pad=False)
        raw = self.write(torch.cat((native,low,highpass.to(native.dtype),prior.to(native.dtype)),1)).float()
        q = _resize(verify.sigmoid(),shape)
        support = _resize(r,shape)
        return _signed_update(raw,q,support),dict(tube_verify=verify,tube_support=r)


def tube_loss(details, y, valid, center, t):
    """Balanced tube verifier BCE, default outer weight 0.02, 1000-step ramp.

    Positive cells contain true center points; mixed positive/background wall
    cells without a center remain unlabeled. Pure background candidates are
    challenging to the teacher (at least one t >= -2) or misclassified by Q.
    Neither the label nor teacher is in the inference graph. Only fully valid
    cells count. Missing classes contribute neither a value nor a divisor.
    """
    if y.ndim!=5 or y.size(1)!=1 or any(m.shape!=y.shape for m in (valid,center,t)):
        raise ValueError("J2 supervision requires aligned B1ZYX masks and teacher logits")
    z = details['tube_verify'].float()
    if tuple(z.shape[:2])!=tuple(y.shape[:2]) or tuple(2*n for n in z.shape[2:])!=y.shape[2:]:
        raise ValueError('J2 verifier has incorrect resolution')
    with torch.no_grad():
        def any_cell(v):
            return F.max_pool3d(v.float(),2,2)>0
        fg = y.bool()
        inside = ~any_cell(~valid.bool())
        pos = inside & any_cell(center.bool() & fg)
        hard = any_cell(t.detach()>=-2.) | (z.detach()>0.)
        neg = inside & ~any_cell(fg) & hard
    np_,nn_ = pos.sum(_REDUCE),neg.sum(_REDUCE)
    ce_pos = (F.softplus(-z)*pos).sum(_REDUCE)/np_.clamp_min(1)
    ce_neg = (F.softplus(z)*neg).sum(_REDUCE)/nn_.clamp_min(1)
    count = (np_>0).float()+(nn_>0).float()
    loss = ((ce_pos+ce_neg)/count.clamp_min(1)).sum()/(count>0).float().sum().clamp_min(1)
    return loss, dict(tube_bce=loss.detach(),tube_pos_cells=np_.float().sum().detach(),
                      tube_neg_cells=nn_.float().sum().detach(),
                      tube_support_mean=details['tube_support'].detach().float().mean())
