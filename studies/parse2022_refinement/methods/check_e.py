"""Synthetic CPU checks for the PARSE2022 B, C, D and E1 refinements."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


if not __package__:
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "methods"

from . import loss_b, model_b, model_c
from . import model_d as D
from . import model_e as E
from .loss_b import _branch_loss

def meta(n):
    return [(np.empty((0,3),np.int32), np.empty((0,4),np.int32),
             np.ones(3),np.ones((1,1,n),bool))]

def row(xs):
    return torch.tensor(xs,dtype=torch.float32).reshape(1,1,1,1,-1)

def example():
    z0 = row([-2.,-2.,-.5,.5,2.,-.98,.98,0.,.3,-.3,1.,-1.,3.,-3.])
    label = row([1,1,1,0,0,1,0,0,1,0,0,1,0,1])
    p = z0.sigmoid()
    u = 4*p*(1-p)
    bridge = (1-p) * row([0,1,0,0,1,0,0,0,0,0,0,0,1,1])
    ordered = meta(z0.numel())
    ordered[0][-1][0,0,10:12]=False
    a = torch.zeros_like(p, requires_grad=True)
    delta = 1.5*u*a.tanh()+3.5*bridge*F.relu(a.tanh())
    z = z0+delta
    aux = dict(delta=delta, uncertainty=u, bridge=bridge)
    assert torch.allclose(torch.autograd.grad(z.sum(),a,retain_graph=True)[0],1.5*u)
    old = D.margin_loss(z, delta, label, ordered)
    new = E.reachable_margin(z,aux,label,ordered)
    gold = torch.autograd.grad(old,z,retain_graph=True)[0].flatten()
    gnew = torch.autograd.grad(new,z,retain_graph=True)[0].flatten()
    assert torch.allclose(gold*64,torch.tensor([-1,-1,-1,1,1,-1,1,1,0,0,0,0,0,0.]))
    assert torch.allclose(gnew*64,torch.tensor([0,-1,-1,1,0,-1,1,1,0,0,0,0,0,0.]))
    m98 = .9 * 1.5 * (1/np.cosh(.98/2))**2-.98
    assert 0 < m98 < .25
    assert abs(new.item() - (2.25+.75+.75+2*(.98+m98)+.25)/64)<1.e-6
    assert 0 < new.item() < old.item()
    outputs=[torch.cat([torch.zeros_like(z),z],1)]
    stats = E.count_errors(outputs,aux,[label],ordered)
    assert stats["FN_selected"]==stats["FP_selected"]==3
    print("PASS: D4 and E1 signed gradients, masks, clipped margins, denominators, bridge at zero.")
    for arm in E.NAMES:
        base,extra=E.refine_loss(outputs,aux,[label],ordered,999,arm)
        assert torch.isfinite(base+extra)
        check = sum(D.refine_loss(outputs,aux,[label],ordered,999,"D3"))
        check = check + .05*{"E_D3":0,"E_D4":old,"E1":new}[arm]
        assert torch.allclose(base+extra,check)
    ordered[0][-1][:]=False
    assert E.reachable_margin(z,aux,label,ordered).item()==0
    assert sum(E.refine_loss(outputs,aux,[label],ordered,999,"E1")).item()==0

def path():
    z = row([0.,0.,0.,5.,5.]).requires_grad_()
    coords = np.array([[0,0,i] for i in range(5)],dtype=np.int32)
    ordered = [(coords,np.c_[coords,[0,0,0,1,1]],np.ones(3),np.ones((1,1,5),bool))]
    branch = _branch_loss(z,ordered)
    assert abs(branch.item()-.5*(1-.5/.85)*np.log(2))<1.e-6
    grad = torch.autograd.grad(branch,z)[0]
    assert torch.allclose(grad,row([.25,.50,.25,0,0])*(-.5)*(1-.5/.85)/2)
    z0=row([0.,.5,2.,3.,-.2])
    delta=row([-.2,.2,-.2,-.2,-.2]).requires_grad_()
    retain = D.retain_center(z0+delta,delta,ordered)
    grad = torch.autograd.grad(retain,delta)[0].flatten()
    assert (grad[[0,2]]<0).all() and (grad[[1,3,4]]==0).all()
    print('PASS: path-length integration, detached coverage, cutoff and center protection.')

class ToyGateCore(nn.Module):
    """Minimal encoder and decoder interfaces for testing trainable gates."""
    def __init__(self):
        super().__init__()
        self.encoder_features_per_stage = (4, 4, 4, 4)
        self.encoder = nn.Module()
        self.encoder.stages = nn.ModuleList([nn.Conv3d(1, 4, 1), *[nn.AvgPool3d(2) for _ in range(3)]])
        self.bottleneck = nn.Identity()
        d = self.decoder = nn.Module()
        d.deep_supervision = True
        d.bottleneck_mask = nn.Conv3d(4, 2, 1)
        d.up_projections = nn.ModuleList([nn.Identity() for _ in range(3)])
        d.decoder_blocks = nn.ModuleList([nn.Conv3d(8, 4, 1) for _ in range(3)])
        d.mask_heads = nn.ModuleList([nn.Conv3d(5, 2, 1) for _ in range(3)])
        d._foreground_gate_from_logits = lambda z: z.softmax(1)[:, 1:2]
        d._feature_gate = lambda x, z: x * d._foreground_gate_from_logits(z)

    def bsf(self, features):
        return features[:-1]

    def msag(self, bottle, skips):
        return bottle


def gates():
    image = torch.randn(1, 1, 8, 8, 8)
    labels = (image > 0).float()
    points = np.array([[4, 4, i] for i in range(1, 7)], dtype=np.int32)
    ordered = [(points, np.c_[points, np.zeros(6, dtype=np.int32)],
                np.ones(3), np.ones((8, 8, 8), bool))]
    for arm in ("B1", "B2", "B3", "B4", "C1"):
        torch.manual_seed(2026)
        net = model_b.Variant(ToyGateCore(), "B1" if arm == "C1" else arm)
        outputs, center = net(image, return_aux=True)
        assert len(outputs) == 3 and center.shape == (1, 1, 4, 4, 4)
        if arm == "B1":
            initial = outputs[0].detach()
        assert torch.equal(outputs[0], initial)
        z = outputs[0][:, 1:2] - outputs[0][:, :1]
        if arm == "C1":
            extra = model_c.branch_loss(outputs, center, ordered, 999)
            fp = loss_b._false_positive_loss(z, labels, torch.ones_like(labels, dtype=torch.bool))
            assert torch.allclose(extra + .01*fp, b2)
        else:
            extra = loss_b.extra_loss(z, center, ordered, 999, arm, labels)
            if arm == "B2":
                b2 = extra.detach()
        loss = F.binary_cross_entropy_with_logits(z, labels) + extra
        loss.backward()
        assert torch.isfinite(loss) and net.core.encoder.stages[0].weight.grad.norm() > 0
        assert net.gate.center[-1].weight.grad.norm() > 0 and net.gate.mix[-1].weight.grad.norm() > 0
        if arm in ("B3", "B4"):
            assert net.direction.out.weight.grad.norm() > 0
        with torch.no_grad():
            net.eval()
            net.decoder.deep_supervision = False
            assert torch.equal(net(image), initial)
    print("PASS B1–B4 and C1 · gate initialization, gradients, C1 ablation and inference.")


class ToyCore(nn.Module):
    def __init__(self):
        super().__init__()
        self.deep_supervision = True
        self.decoder=nn.Module()
        self.decoder.mask_heads=nn.ModuleList([nn.Conv3d(65,2,1),nn.Conv3d(33,2,1)])
    def forward(self,x):
        c=self.decoder.mask_heads[0](F.avg_pool3d(x,2).expand(-1,65,-1,-1,-1))
        h=self.decoder.mask_heads[1](torch.cat([x.expand(-1,32,-1,-1,-1),
                            F.interpolate(c[:,1:2],scale_factor=2).sigmoid()],1))
        return [h,c,c,c,c] if self.deep_supervision else h


def model():
    inp = torch.randn(2, 1, 8, 8, 8)
    targets = [(inp > 0).float()]
    ordered = [(np.empty((0, 3), np.int32), np.empty((0, 4), np.int32),
                np.ones(3), np.ones((8, 8, 8), bool)) for _ in range(2)]
    initial = {}
    for arm in ("C2", "D1", "D2", "D3", "D4", "E1"):
        torch.manual_seed(2026)
        mod = {"C2": model_c, "E1": E}.get(arm, D)
        args = () if arm == "C2" else (arm,)
        net = mod.Variant(ToyCore(), *args).train()
        n_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        dual = arm in ("D3", "D4", "E1")
        assert n_params == (2301 if dual else 1773)
        assert not net.core.training
        if dual not in initial:
            initial[dual] = {k: v.clone() for k, v in net.state_dict().items()}
        assert all(torch.equal(initial[dual][k], v) for k, v in net.state_dict().items())
        opt = torch.optim.AdamW(net.head.parameters(), lr=5e-4)
        for step in range(2):
            opt.zero_grad(set_to_none=True)
            outputs, aux = net(inp, return_aux=True)
            if step == 0:
                assert len(outputs) == 5
                assert all(torch.equal(a, b) for a, b in zip(outputs, net.core(inp)))
            loss = sum(mod.refine_loss(outputs, aux, targets, ordered, step, *args))
            loss.backward()
            assert torch.isfinite(loss) and all(p.grad is None for p in net.core.parameters())
            assert net.head.predict[-1].weight.grad.abs().sum() > 0
            assert bool(net.head.project[0].weight.grad.abs().sum() > 0) == bool(step)
            if dual:
                assert bool(net.head.context[0].weight.grad.abs().sum() > 0) == bool(step)
            opt.step()

        with torch.no_grad():
            net.eval()
            native = net(inp)[0]
            net.core.deep_supervision = False
            assert torch.equal(native, net(inp))
        print(f"PASS {arm} · {n_params} trainable parameters, frozen core, zero initial correction, two updates and inference.")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    example()
    path()
    gates()
    model()
