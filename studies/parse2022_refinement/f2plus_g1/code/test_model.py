import torch, numpy as np
from parse_run.model import Variant, optimizer_for, set_lr
from parse_run.toy_ves import ToyVes
from parse_run.loss import refine_loss


def check(arm,bridge=None):
    torch.manual_seed(2026)
    channels=(8,16,24,32,32,32)
    v=ToyVes(channels).eval()
    if bridge is not None:
        v.decoder=bridge.MCDecoder(channels[:-1],channels[-1],2,n_conv_per_stage=[1]*5,
                                    norm_op=None).eval()
    x=torch.randn(2,1,32,32,32)
    y=(x>.5).long()
    pts=np.array([[16,16,i] for i in range(5,22)],dtype=np.int32)
    y[:,:,16,16,5:22]=1
    meta=[(pts,np.c_[pts,np.zeros(len(pts),np.int32)],np.full(3,.8),np.ones((32,)*3,bool))]*2
    net=Variant(v,arm)
    opt=optimizer_for(net)
    target=v(x)
    assert len(target)==5
    set_lr(opt,249)
    assert [g['lr'] for g in opt.param_groups]==([3e-4,2e-6] if arm=='F2plus' else [5e-6,1e-5])
    for k in range(2):
        set_lr(opt,249+k)
        opt.zero_grad(set_to_none=True)
        outputs,aux=net(x,True)
        if not k: assert all(torch.equal(a,b) for a,b in zip(target,outputs))
        assert torch.equal(aux["teacher"],target[0][:,1:2]-target[0][:,:1])
        loss=sum(refine_loss(outputs,aux,y,meta,999,arm))
        loss.backward()
        assert all(p.grad is None for p in v.parameters())
        assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)
        if arm=="G1":
            for op in [*net.extra_up,net.half_block,net.half_mask,net.student_block,net.student_mask]:
                assert sum(float(p.grad.norm()) for p in op.parameters())>0
        else:
            assert all(a.flow[-1].weight.grad.norm()>0 for a in net.adapters)
        opt.step()
    net.eval()
    net.deep_supervision=False
    with torch.no_grad():
        trained=net(x)
        assert not torch.equal(trained,target[0])
        fresh=Variant(v,arm).eval()
        fresh.restore(net.compact())
        assert torch.equal(fresh(x),trained)
    print("PASS",arm,"five-scale identity, frozen reference, gradients and reload")


if __name__=="__main__":
    torch.set_num_threads(2)
    for a in ("F2plus","G1"):check(a)
