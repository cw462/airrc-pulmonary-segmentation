import tempfile,unittest,zipfile
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from lrun import m1, data, snapshot, report, worker
from lrun.common import table
from lrun.demo import Project
from lrun.model import Study,optimizer_for
from lrun.metrics import directional_p95
from lrun.regions import attribution
from test_report import fixture

class TestM1(unittest.TestCase):
    def test_live_gradients_and_label_firewall(self):
        worker.seed()
        with tempfile.TemporaryDirectory() as tmp:
            original=torch.get_num_threads()
            torch.set_num_threads(1)
            self.addCleanup(torch.set_num_threads,original)
            project=Project(NS(out=tmp,arm='M1'))
            net=Study(project.core,'M1')
            b=next(project.loader(0))
            worker.verify(net,project,b)
            self.assertTrue(net.training and not net.core.training)
            frozen={k:t.clone() for k,t in net.core.state_dict().items()}
            opt=optimizer_for(net)
            bas,guard,logs=m1.objective(net,b,project.device)
            loss=bas+guard
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(all(p.grad is None for p in net.core.parameters()))
            for n in ['context.out.4','joint','pathway.score','wall.2','extend.2','drop.2','risk','offset']:
                grad=dict(net.branch.named_parameters())[n+'.weight'].grad
                self.assertTrue(grad.isfinite().all() and grad.abs().max()>0,n)
            opt.step()
            self.assertTrue(all(torch.equal(t,frozen[k]) for k,t in net.core.state_dict().items()))
            with torch.no_grad():
                dense=net(torch.as_tensor(b['data']))
                a,_=m1.forward_points(net,dense,b)
                b['points'][:,:,50:55]=float('nan')
                b['points'][:,:,57]=float('nan')
                for g in b['graphs']:g['labels'][:]=float('nan')
                c,_=m1.forward_points(net,dense,b)
                self.assertTrue(all(torch.equal(a[k],c[k]) for k in a))
            copy=Study(Project(NS(out=tmp,arm='M1')).core,'M1')
            copy.restore(net.compact())
            self.assertTrue(all(torch.equal(t,copy.compact()[k]) for k,t in net.compact().items()))

    def test_head_selection_and_safety(self):
        v=torch.tensor([0,0,1,1,1],dtype=torch.bool)
        axis=torch.tensor([0,0,0,1,1],dtype=torch.bool)
        tip=torch.tensor([0.,1.,0.,0.,0.])
        logits=10.*torch.tensor([[1.,-1.,-1.],[-1.,1.,-1.],[-1.,-1.,1.],[-1.,-1.,1.],[-1.,-1.,1.]])
        ctx={k:torch.full((5,),-10.) for k in ['trust','far','break80','strand']}
        ctx['trust'][3]=10.
        res=m1.decide(v,axis,tip,torch.tensor([-.8,-2.,1.,1.,1.]),logits,
                      torch.full((5,4),-10.),ctx,torch.arange(5))
        self.assertEqual(res['extension'].tolist(),[False,True,False,False,False])
        self.assertEqual(res['allow'].tolist(),[True,True,True,False,True])
        self.assertTrue((res['utility']>0).all())

    def test_posthoc_and_distance_directions(self):
        gt=np.array([1,1,0,1,0,0,0,0],bool).reshape(2,2,2)
        v=np.array([1,0,0,1,1,0,0,0],bool).reshape(gt.shape)
        u=np.array([1,1,1,0,0,0,0,0],bool).reshape(gt.shape)
        out=attribution(gt,v,u,np.array([1]))
        self.assertEqual((out['extension_right'],out['wall_wrong'],out['delete_right'],out['delete_wrong']),(1,1,1,1))
        self.assertEqual(out['correct_only_GT'],100)
        self.assertAlmostEqual(out['measured'],200./3.)
        with self.assertRaises(ValueError):attribution(gt,v,u,np.array([4]))
        m=np.zeros((1,1,5),bool)
        m[:,:,0]=True
        extra=m.copy()
        extra[:,:,4]=True
        fw,rv=directional_p95(extra,m,(1.,1.,2.),NS(surface_points=lambda mask,sp:np.argwhere(mask)*sp))
        self.assertEqual(fw,0.)
        self.assertAlmostEqual(rv,7.6)

    def test_stage_exports_only_finalized_statistics(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/'M1'
            fixture(root,'M1')
            for step in report.STEPS[1:]:(root/f'val_{step:05d}.csv').unlink()
            report.generate(root)
            table(root/'experts_02000.csv',[dict(case=c,step=2000,wall_right=1,extension_wrong=2,
                                                 measured=85.) for c in report.IDS])
            (root/'private_mask.nii.gz').write_bytes(b'private')
            snapshot.stage(root,2000)
            with zipfile.ZipFile(root/'PARSE2022_M1_progress.zip') as z:
                self.assertIsNone(z.testzip())
                self.assertIn('experts.csv',z.namelist())
                self.assertNotIn('private_mask.nii.gz',z.namelist())
                self.assertNotIn('experts_04000.csv',z.namelist())
                self.assertIn(b'incomplete',z.read('selection.csv'))
