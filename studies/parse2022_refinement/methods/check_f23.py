"""Run python check_f23.py from this directory. Only synthetic data."""
import copy
import torch
import numpy as np
if __package__:
    from . import model_f23 as M
    from .toy_ves import ToyVes
    from .loss_f23 import refine_loss, path_floor
else:
    import model_f23 as M
    from toy_ves import ToyVes
    from loss_f23 import refine_loss, path_floor


def test_sample():
    src=torch.arange(7.).view(1,1,1,1,7).expand(2,1,4,5,7)
    ref=torch.zeros(2,1,7,8,11)
    grid=M.base_grid(ref)
    assert torch.allclose(M.sample(src,grid),M.resize(src,ref),atol=1.e-5)
    for k,n in enumerate((7,5,4)):
        dims=[1,1,1,1,1]
        dims[4-k]=n
        plane=torch.arange(float(n)).reshape(dims).expand_as(src)
        d=torch.zeros(2,3,*ref.shape[2:])
        d[:,k]=.4
        delta=M.sample(plane,M.shifted_grid(grid,d,plane))-M.sample(plane,grid)
        assert torch.allclose(delta[:,:,2:-2,2:-2,2:-2],torch.tensor(.4),atol=1.e-5)
    assert torch.allclose(M.sample(src*0.+3.,M.shifted_grid(grid,d,src)),ref+3.)
    print("PASS F2: unequal sizes, trilinear center grid, xyz offsets and constant field")


def test_prototype():
    torch.manual_seed(13)
    op=M.PrototypeContrast(8).eval()
    # Test the fallback even after the final layer has moved away from zero.
    torch.nn.init.normal_(op.mix[-1].weight)
    feat=torch.randn(3,8,6,6,6)
    p=torch.zeros(3,1,6,6,6)
    p[1].fill_(1.)
    p[2,:,:,2:4,2:4]=1.
    y,stat=op(feat,p,feat*p)
    assert torch.equal(y[:2],(feat*p)[:2])
    assert torch.isfinite(y).all() and (y[2]-feat[2]*p[2]).abs().max()>0
    assert abs(stat[0].item()-1./3.)<1.e-6
    single=op(feat[2:],p[2:],feat[2:]*p[2:])[0]
    assert torch.allclose(y[2:],single,atol=1.e-5)
    print("PASS F3: one-class fallback and independent per-crop regional tokens")


def test_path():
    path=np.array([[0,0,i,0 if i<2 else 1] for i in range(5)])
    valid=np.ones((1,1,5),bool)
    valid[0,0,4]=False
    z=torch.tensor([-2.,-2.,0.,0.,1.],requires_grad=True)
    t=torch.zeros(5,requires_grad=False)
    loss=path_floor(z.view(1,1,5),t.view(1,1,5),path,[1.,1.,.8],valid)
    assert torch.allclose(loss,(.5-torch.sigmoid(torch.tensor(-2.)))/2.)
    loss.backward()
    assert (z.grad[:2]<0).all() and not z.grad[2:].any()
    print("PASS loss: path segments, invalid points, derivative")


def batch(n=32,b=2):
    x=torch.randn(b,1,n,n,n)
    y=(x>.5).long()
    pts=np.array([[n//2,n//2,i] for i in range(1,n-1)],np.int64)
    path=np.c_[pts,np.zeros(len(pts),np.int64)]
    y[:,:,n//2,n//2,1:-1]=1
    meta=[(pts,path,np.array([1.1,.8,.8]),np.ones((n,n,n),bool)) for _ in range(b)]
    return x,y,meta


def make_core(channels):
    core=ToyVes(channels).eval()
    # Give both banks enough confident voxels in the random toy decoder.
    with torch.no_grad():
        for head in core.decoder.mask_heads[-3:-1]:
            head.weight.mul_(12.)
            head.bias.zero_()
    return core


def exercise(arm,channels,n):
    torch.manual_seed(2026)
    x,y,meta=batch(n)
    v=make_core(channels)
    with torch.no_grad():
        teacher=v(x)
    net=M.Variant(v,arm,use_checkpoint=True).train()
    opt=M.optimizer_for(net)
    groups=opt.param_groups
    assert {id(p) for g in groups for p in g["params"]}=={id(p) for p in net.parameters() if p.requires_grad}
    assert not v.training and not net.student_block.training
    M.set_lr(opt,9999)
    assert abs(groups[0]['lr']-3.e-5)<1.e-12 and abs(groups[1]['lr']-1.e-6)<1.e-12
    for k in range(2):
        M.set_lr(opt,249+k)
        opt.zero_grad(set_to_none=True)
        outputs,aux=net(x,return_aux=True)
        assert torch.equal(aux["teacher"],teacher[0][:,1:2]-teacher[0][:,:1])
        assert not aux["teacher"].requires_grad
        assert len(outputs)==len(teacher)
        if not k:
            assert all(torch.equal(a,b) for a,b in zip(outputs,teacher))
            if arm=="F2":
                assert not aux["stats"].any()
            else:
                assert (aux["stats"][:,0]>0).all(),aux["stats"]
        base,extra=refine_loss(outputs,aux,[y],meta,999,arm)
        if not k:
            assert extra.item()==0.
        loss=base+extra
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is None for p in v.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all()
                   for p in net.parameters() if p.requires_grad)
        assert net.student_mask.weight.grad.norm()>0
        for a in net.adapters:
            if arm=="F2":
                assert a.flow[-1].weight.grad.norm()>0
                if k:
                    assert a.low[0].weight.grad.norm()>0 and a.lift.weight.grad.norm()>0
            else:
                assert a.mix[-1].weight.grad.norm()>0
                if k:
                    assert a.embed[0].weight.grad.norm()>0
        opt.step()
    invalid=[(a,b,c,np.zeros_like(d)) for a,b,c,d in meta]
    assert sum(refine_loss(outputs,aux,y,invalid,999,arm)).item()==0.
    net.eval()
    with torch.no_grad():
        pred=net(x)[0]
        assert not torch.equal(pred,teacher[0])
        net.deep_supervision=False
        calls=[]
        hook=v.decoder.mask_heads[-1].register_forward_hook(lambda *a:calls.append(1))
        single=net(x)
        hook.remove()
        assert not calls and torch.equal(single,pred)
        before=copy.deepcopy(net.state_dict())
        fresh=M.Variant(ToyVes(channels),arm)
        fresh.load_state_dict(before,strict=True)
        fresh.deep_supervision=False
        assert torch.equal(pred,fresh.eval()(x))
        with torch.autocast("cpu",dtype=torch.bfloat16):
            assert torch.isfinite(net(x)).all()
    print("PASS",arm,channels,"zero start, 2 updates, checkpoint, frozen V, teacher-free inference, reload, CPU BF16")


if __name__=="__main__":
    torch.set_num_threads(3)
    test_sample()
    test_prototype()
    test_path()
    for arm in ("F2","F3"):
        exercise(arm,(8,16,32,64),21)
        exercise(arm,(32,64,128,256,320,320),32)
