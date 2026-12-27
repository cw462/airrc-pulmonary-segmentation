import sys, tempfile, json, torch
from pathlib import Path
from types import SimpleNamespace
from parse_run.engine import run,restore_selected,seed
from parse_run.demo import Project

def test():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)
        args=SimpleNamespace(demo=True,no_direction=False,out=p/'one',interrupt=True)
        try:
            run(args,'G1')
        except InterruptedError:
            pass
        else:
            raise AssertionError('Recovery test did not interrupt')
        args.interrupt=False
        run(args,'G1')
        args.out=p/'two'
        run(args,'G1')
        args.out=p/'baseline'
        args.no_direction=True
        run(args,'G1')
        def weights(folder):
            return torch.load(p/folder/'G1'/'student_00002.pt',weights_only=True)['student']
        left,right,base=map(weights,['one','two','baseline'])
        assert all(torch.equal(left[k],right[k]) for k in right)
        assert all(torch.equal(base[k],right[k]) for k in base)
        seed()
        src=Project(args)
        for name in ['G1','G1D']:
            m=restore_selected(src.core,p/'two',name,src.vsha)
            with torch.no_grad():
                assert m(src.x).shape==(2,2,24,24,24)
        print('PASS resume, G1 weight isolation from G1D and selected-model restore')

if __name__=='__main__':
    test()
