"""Optional CPU check using the user's original VesMamba_3d file.
Only in this test, replace the CUDA sequence module with an identity.
No CT or GPU needed. This test is never imported by the training program.
"""
import numpy as np
import torch
from torch import nn
from h23run.model import Candidate,optimizer_for
from h23run.loss import refine_loss


class StubSGM(nn.Module):
    def __init__(self,*args,**kwargs):
        super().__init__()
    def forward(self,x):
        return x


def check(arm):
    import VesMamba_3d as v
    torch.manual_seed(2026)
    core=v.VesMamba3D(1,2,n_conv_per_stage=[1]*6,n_conv_per_stage_decoder=[2]*5,
        kernel_sizes=[(3,3,3)]*6,strides=[(1,1,1)]+[(2,2,2)]*5,
        norm_op=nn.InstanceNorm3d,norm_op_kwargs=dict(eps=1e-5,affine=True),
        nonlin=nn.LeakyReLU,nonlin_kwargs=dict(negative_slope=.01,inplace=True),
        sgm_module_cls=StubSGM).eval()
    net=Candidate(core,arm)
    opt=optimizer_for(net)
    print(arm,[(g['name'],sum(p.numel() for p in g['params'])) for g in opt.param_groups],flush=True)
    shape=(32,32,64)
    x=torch.randn(1,1,*shape)
    y=torch.zeros_like(x)
    y[:,:,15:18,15:18,4:61]=1
    pts=np.array([[16,16,k] for k in range(4,61)],dtype=np.int32)
    path=np.c_[pts,np.zeros((len(pts),1),np.int32)]
    meta=[(pts,path,[.8]*3,np.ones(shape,bool))]
    v0=core(x)
    for k in range(2):
        opt.zero_grad(set_to_none=True)
        out,aux=net(x,True)
        if k==0:
            assert len(out)==len(v0)==5
            for a,b in zip(out,v0):
                torch.testing.assert_close(a,b,atol=1e-6,rtol=0.)
        torch.testing.assert_close(aux['teacher'],v0[0][:,1:2]-v0[0][:,:1])
        b,g,_=refine_loss(out,aux,y,meta,1000+k,arm)
        (b+g).backward()
        assert any(p.grad is not None and p.grad.abs().max()>0 for p in net.branch.parameters())
        assert all(p.grad is None for p in core.parameters())
        opt.step()
    net.eval()
    net.decoder.deep_supervision=False
    with torch.no_grad():
        pred=net(x)
        assert pred.shape==v0[0].shape and torch.isfinite(pred).all()
        assert not torch.equal(pred,v0[0])
        torch.testing.assert_close(core(x),v0[0],atol=0.,rtol=0.)
    print(arm,'passed original CPU interfaces with SGM stub.',flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    for arm in ('H2','H3'):check(arm)
