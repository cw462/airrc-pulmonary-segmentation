"""No external data. Includes isolated components, cycles, and path gradients."""
import unittest
import numpy as np
import torch

from lrun import graph, pathway


def fixture():
    # A long path, a diamond-shaped cycle, and a disconnected singleton.
    q = np.arange(16)
    x = np.zeros((16,graph.DIM),np.float32)
    x[:,pathway.RAD]=.1
    x[[0,10],pathway.RAD]=.8
    x[12,pathway.HU]=1.
    edges = [(i,i+1) for i in range(9)]+[(10,11),(10,12),(11,13),(12,13),(11,12),(13,14)]
    edge = np.array(edges,dtype=np.int64).T
    return dict(x=x,edge=np.hstack([edge,edge[::-1]]),mass=np.ones_like(q,dtype=np.float32))


class Paths(unittest.TestCase):
    def test_chain_cycles_and_singleton(self):
        g=fixture()
        out=pathway.enrich(g)
        self.assertEqual(out['orient'].shape,(16,16))
        self.assertEqual(out['path'].dtype,np.int64)
        self.assertEqual(out['orient'].dtype,np.float32)
        p=out['path']
        np.testing.assert_array_equal(p[9,0],[8,7,5,1])
        np.testing.assert_array_equal(p[0,1],[1,2,4,8])
        np.testing.assert_array_equal(p[13,0],[11,10,-1,-1])
        np.testing.assert_array_equal(p[10,1],[11,13,-1,-1])
        self.assertTrue((p[15]==-1).all())
        self.assertGreater(out['orient'][11,8],0.) # lateral edge
        self.assertEqual(set(g),{'x','mass','edge'})
        g['edge']=g['edge'][:,::-1].copy()
        for k in pathway.EXTRA:
            np.testing.assert_array_equal(out[k],pathway.enrich(g)[k])

    def test_real_graph_empty_edges(self):
        a=np.ones((1,1,1),bool)
        g=graph.build(a*300,a,a,np.argwhere(a),(.8,.8,.8))
        g.update(pathway.enrich(g))
        self.assertTrue((g['path']==-1).all())
        self.assertTrue(np.isfinite(g['orient']).all())
        h=pathway.Pathway()(g,'cpu')
        self.assertEqual(h['hidden'].shape,(1,48))
        self.assertTrue(all(torch.isfinite(t).all() for t in h.values()))

    def test_ties_and_invalid(self):
        g=fixture()
        g['x'][3,pathway.RAD]=.8
        g['mass'][3]=3.
        self.assertEqual(pathway.enrich(g)['path'][3,0,0],-1)
        g['edge'][0,0]=16
        with self.assertRaises(ValueError):
            pathway.enrich(g)

    def test_gradients_and_no_target_access(self):
        g=fixture()
        g.update(pathway.enrich(g))
        g['orient'].setflags(write=False)
        net=pathway.Pathway()
        for dev in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
            net.to(dev).zero_grad(set_to_none=True)
            pred=net(g,dev)
            alt=net(dict(g,labels=object(),stats=object(),node=object()),dev)
            for k,v in pred.items():
                self.assertTrue(torch.equal(v,alt[k]))
                self.assertEqual(v.shape,(16,48) if k=='hidden' else (16,))
            (pred['trust'].mean()+pred['far'].square().mean()).backward()
            for p in net.parameters():
                self.assertIsNotNone(p.grad)
                self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(net.position.grad.abs().sum().item(),0.)
            # Disconnected singleton cannot change the long path.
            g['x'][15,0]+=4.
            self.assertTrue(torch.equal(pred['hidden'][:10],net(g,dev)['hidden'][:10]))


if __name__=='__main__':
    unittest.main()
