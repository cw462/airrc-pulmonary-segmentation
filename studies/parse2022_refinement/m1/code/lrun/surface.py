"""M1: native V signed distance, frozen decoder pyramid and point interpolation."""
import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
import torch.nn.functional as F
from . import wall


def signed_native(a, coords, spacing):
    """Truncated signed distance to opposite voxel centres. Positive inside V."""
    s=np.asarray(spacing,np.float64)
    v=a[tuple(coords.T)]
    inner=a & ~ndi.binary_erosion(a,border_value=1)
    out=np.empty(len(coords),np.float32)
    out[~v]=-wall._distance(coords[~v],np.argwhere(inner),s)
    del inner
    outer=~a & ndi.binary_dilation(a,border_value=0)
    out[v]=wall._distance(coords[v],np.argwhere(outer),s)
    if not np.isfinite(out).all() or not (out!=0).all():
        raise ValueError('Invalid signed native distance')
    return out


def block(cin,cout):
    return nn.Sequential(nn.Conv3d(cin,cout,1,bias=False),nn.GroupNorm(4,cout),nn.SiLU())


def expand(x,like):
    return F.interpolate(x,size=like.shape[2:],mode='trilinear',align_corners=False)


class DetailPyramid(nn.Module):
    """Extract what finer V decoder levels add to coarse reconstructions."""
    def __init__(self,c4,c2,c1):
        super().__init__()
        self.coarse=block(c4,8)
        self.middle=block(c2,8)
        self.fine=block(c1,8)
        self.band=nn.Sequential(block(16,8),nn.Conv3d(8,8,3,padding=1,groups=8),block(8,8))
        self.out=nn.Sequential(block(8+8+3,12),nn.Conv3d(12,12,3,padding=1,groups=12),
                               nn.GroupNorm(4,12),nn.SiLU(),nn.Conv3d(12,6,1))

    def forward(self,x,base,features):
        f4,f2,f1=features
        m=self.middle(f2)
        low=expand(self.coarse(f4),m)
        mid=self.band(torch.cat((m-low,low),1))
        f=self.fine(f1)
        signal=x.float()
        hp=signal-F.avg_pool3d(signal,3,1,1,count_include_pad=False)
        gap=((base[:,1:2].float()-base[:,:1].float())/6).clamp(-1,1)
        z=torch.cat([f-expand(m,f),expand(mid,f),signal.to(f.dtype),hp.to(f.dtype),gap.to(f.dtype)],1)
        return 2.*torch.tanh(self.out(z)*.5)


def interpolate(dense,zyx):
    b,m,_=zyx.shape
    scale=zyx.new_tensor(dense.shape[-3:])
    grid=(2.*(zyx+.5)/scale-1.).flip(-1).reshape(b,m,1,1,3)
    out=F.grid_sample(dense.float(),grid.float(),mode='bilinear',padding_mode='border',align_corners=False)
    return out[...,0,0].transpose(1,2).contiguous()


