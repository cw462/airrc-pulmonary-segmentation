"""Synthetic CPU stress test of the two real grid sizes. No site dependency."""
import argparse
import torch
from jrun.backbone import DualRangeSSM
from torch.utils.checkpoint import checkpoint


def check(channels,stride):
    torch.manual_seed(2026)
    grid=128//stride
    x=torch.randn(2,channels,grid,grid,grid)
    net=DualRangeSSM(channels,stride)
    with torch.no_grad():
        assert torch.equal(net(x),x)
        # Stimulate an active readout only in this fixture.
        net.write.weight.normal_(0.,.015)
    x=x.requires_grad_()
    y=checkpoint(net,x,use_reentrant=False)
    relative=(y-x).detach().norm()/x.detach().norm()
    assert 0.<float(relative)<=.1501
    y.square().mean().backward()
    assert torch.isfinite(x.grad).all()
    for name,p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max()>0,name
    print('CPU synthetic stage only',tuple(x.shape),'parameters',sum(p.numel() for p in net.parameters()),
          'RMS ratio after random probe',round(float(relative),6))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--channels',type=int,nargs=2,default=[128,256])
    a=p.parse_args()
    torch.set_num_threads(2)
    for c,s in zip(a.channels,(4,8)): check(c,s)
