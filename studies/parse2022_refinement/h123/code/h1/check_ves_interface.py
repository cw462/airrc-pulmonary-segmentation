"""Optional CPU integration check. Replace ONLY CUDA SGM with identity INSIDE THIS TEST.
Use the real local VesMamba_3d module, no real patient/weights and no training metrics.
"""
import torch
from torch import nn
import VesMamba_3d as v
from h1run.model import H1,optimizer_for


class StubSGM(nn.Module):
    def __init__(self,*args,**kwargs):
        super().__init__()
    def forward(self,x):
        return x


def test():
    torch.set_num_threads(2)
    torch.manual_seed(11)
    core=v.VesMamba3D(1,2,n_conv_per_stage=[1]*6,n_conv_per_stage_decoder=[2]*5,
        kernel_sizes=[(3,3,3)]*6,strides=[(1,1,1)]+[(2,2,2)]*5,
        norm_op=nn.InstanceNorm3d,norm_op_kwargs=dict(eps=1e-5,affine=True),
        nonlin=nn.LeakyReLU,nonlin_kwargs=dict(negative_slope=.01,inplace=True),
        sgm_module_cls=StubSGM).eval()
    net=H1(core)
    opt=optimizer_for(net)
    print("Trainable",[(g['name'],sum(p.numel() for p in g['params'])) for g in opt.param_groups],flush=True)
    x=torch.randn(1,1,32,32,64)
    v0=core(x)
    for k in range(2):
        opt.zero_grad(set_to_none=True)
        out,aux=net(x,True)
        if k==0:
            for a,b in zip(out,v0):
                torch.testing.assert_close(a,b,atol=1e-6,rtol=0.)
        assert aux['center_logits'].shape==(1,1,16,16,32)
        (out[0].square().mean()+.01*aux['center_logits'].square().mean()).backward()
        assert net.ax16.proj[0].weight.grad.abs().max()>0
        assert all(p.grad is None for p in core.parameters())
        opt.step()
    net.eval()
    net.decoder.deep_supervision=False
    with torch.no_grad():
        assert net(x).shape==v0[0].shape
        torch.testing.assert_close(core(x),v0[0],atol=0.,rtol=0.)
    print("VesMamba CPU interfaces OK. CUDA SGM substituted only in the test.")

if __name__=='__main__': test()
