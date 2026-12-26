"""Integration helpers. The site's PARSE2022 loader, augmentation and evaluator stay unchanged."""
import torch
if __package__:
    from . import model_f23 as M
    from .loss_f23 import refine_loss
else:
    import model_f23 as M
    from loss_f23 import refine_loss


def build(core_v90k,arm,device,**kwargs):
    """A fresh, strictly loaded V90k is required per process."""
    net=M.Variant(core_v90k,arm,**kwargs).to(device)
    opt=M.optimizer_for(net)
    counts=[sum(p.numel() for p in g["params"]) for g in opt.param_groups]
    print(arm,"adapter, student tail parameters:",*counts)
    return net,opt


@torch.no_grad()
def verify_identity(net,image,rtol=1e-5,atol=1e-6):
    """Run on a real, preprocessed training patch BEFORE the first optimizer update.
    Invoke in the same precision scope for V and the wrapped model.
    """
    mode,deep=net.training,net.deep_supervision
    net.eval()
    try:
        net.deep_supervision=True
        original=net.core(image)
        if not isinstance(original,(list,tuple)):
            raise RuntimeError("Expected V deep supervision; check the local decoder flag")
        wrapped,aux=net(image,return_aux=True)
        if len(wrapped)!=len(original):
            raise RuntimeError("V output scale count mismatch")
        for a,b in zip(wrapped,original):
            torch.testing.assert_close(a.float(),b.float(),rtol=rtol,atol=atol)
        t=original[0][:,1:2].float()-original[0][:,:1].float()
        torch.testing.assert_close(t,aux["teacher"],rtol=rtol,atol=atol)
        net.deep_supervision=False
        ref=net.core(image)
        pred=net(image)
        torch.testing.assert_close(pred.float(),ref.float(),rtol=rtol,atol=atol)
        if not torch.equal(pred.argmax(1),ref.argmax(1)):
            raise RuntimeError("Zero-step hard labels differ from the baseline")
        return (ref.float()-pred.float()).abs().amax().item()
    finally:
        net.deep_supervision=deep
        net.train(mode)


def training_loss(model, image, labels, ordered, step):
    """Call inside existing AMP scope. Supports an unwrapped model or DistributedDataParallel."""
    net=getattr(model,"module",model)
    outputs,aux=model(image,return_aux=True)
    base,guard=refine_loss(outputs,aux,labels,ordered,step,net.arm)
    return base+guard,dict(base=base.detach(),guard=guard.detach(),stats=aux["stats"])


def update_lr(optimizer,step):
    M.set_lr(optimizer,step)
