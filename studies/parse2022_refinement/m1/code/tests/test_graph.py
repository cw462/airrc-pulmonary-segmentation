"""CPU checks of the physical L3 graph. No data or CUDA dependencies."""
import unittest

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from lrun import graph


class NativeGraph(unittest.TestCase):
    def check_standard(self,out,n,count):
        x,edge,node,mass = (out[k] for k in ('x','edge','node','mass'))
        self.assertEqual(x.shape,(len(mass),graph.DIM))
        self.assertEqual(graph.DIM,20)
        self.assertEqual(node.shape,(n,))
        self.assertEqual(edge.shape[0],2)
        for v,t in ((x,np.float32),(mass,np.float32),(edge,np.int64),(node,np.int32)):
            self.assertEqual(v.dtype,t)
            self.assertTrue(v.flags.c_contiguous)
            self.assertTrue(np.isfinite(v).all())
        self.assertTrue((mass>0).all())
        self.assertEqual(mass.sum(),count)
        self.assertTrue(((node>=0)&(node<len(mass))).all())
        self.assertTrue(((edge>=0)&(edge<len(mass))).all())
        self.assertFalse((edge[0]==edge[1]).any())
        self.assertEqual(len(set(map(tuple,edge.T))),edge.shape[1])
        self.assertEqual(set(map(tuple,edge.T)),set(map(tuple,edge[::-1].T)))

    def test_singleton_no_shell_and_invalid_data(self):
        a = np.ones((1,1,1),bool)
        q = np.argwhere(a)
        sp = (.8,.8,.8)
        out = graph.build(a*300,a,a,q,sp)
        self.check_standard(out,1,1)
        self.assertEqual(out['edge'].shape,(2,0))
        self.assertAlmostEqual(out['x'][0,12],.6)
        self.assertEqual(out['x'][0,19],0)
        self.assertEqual(out['x'][0,3],1)
        self.assertAlmostEqual(out['x'][0,10],1.)
        with self.assertRaises(ValueError):
            graph.build(a*np.nan,a,a,q,sp)
        with self.assertRaises(ValueError):
            graph.build(a*300,a,a,q,(1,-1,2))
        with self.assertRaises(ValueError):
            graph.build(a*300,a,a,q+1,sp)

    def test_split_and_physical_shell_ownership(self):
        a = np.zeros((4,4,7),bool)
        a[1,1,3]=a[2,1,0]=True
        # A 1-voxel step in z costs 1.6 mm. Three in x cost only 1.2 mm.
        q = np.array([[1,1,3],[2,1,0],[2,1,3]])
        ct = np.full(a.shape,-200.)
        ct[1,1,3],ct[2,1,0] = 150.,350.
        out = graph.build(ct,a,a,q,(1.6,.8,.4))
        self.check_standard(out,3,2)
        self.assertEqual(len(out['mass']),2)
        self.assertEqual(out['edge'].shape[1],0)
        u,v,w = out['node']
        self.assertEqual(v,w)
        self.assertNotEqual(u,v)
        self.assertAlmostEqual(out['x'][v,18],1.1)
        self.assertEqual(out['x'][u,19],0.)
        self.assertEqual(out['x'][v,19],1.)
        with self.assertRaises(ValueError):
            graph.build(ct,a,a,q[[0,0,2]],(1.6,.8,.4))
        with self.assertRaises(ValueError):
            graph.build(ct,a,a,q[[1,2]],(1.6,.8,.4))

    def test_adjacent_diagonals_and_boundary(self):
        a = np.zeros((4,4,20),bool)
        a[1,1,:8] = True
        a[2,2,8:17] = True
        q = np.argwhere(a)
        out = graph.build(a*300,a,a,q,(1.1,.6,.8000000119))
        self.check_standard(out,17,17)
        np.testing.assert_equal(out['mass'],[8,8,1])
        self.assertEqual(set(map(tuple,out['edge'].T)),{(0,1),(1,0),(1,2),(2,1)})
        self.assertEqual(len(set(out['x'][:,1])),1)

    def test_no_raster_wrap_and_translation(self):
        a = np.zeros((5,5,7),bool)
        a[2,2,6] = a[2,3,0] = True
        q = np.argwhere(a)
        sp = (1.,1.,1.)
        out = graph.build(a*100,a,a,q,sp)
        self.check_standard(out,2,2)
        self.assertEqual(len(out['mass']),2)
        self.assertEqual(out['edge'].shape[1],0)
        # Translation and caller's point ordering do not change the graph.
        b = np.pad(a,((5,0),(3,0),(4,0)))
        moved = graph.build(b*100,b,b,q[::-1]+[5,3,4],sp)
        for k in ('x','edge','mass'):
            np.testing.assert_array_equal(moved[k],out[k])
        np.testing.assert_array_equal(moved['node'],out['node'][::-1])

    def test_nontrivial_physical_cells_against_independent_oracle(self):
        rng = np.random.default_rng(2026)
        a = rng.random((18,20,22))<.14
        a[1:-1,3,3] = True
        a[10,3:19,3] = True
        a[10,18,3:21] = True
        axis = a & (rng.random(a.shape)<.35)
        sp = np.array([1.4,.8,.65])
        q = np.argwhere(ndi.distance_transform_edt(~a,sampling=sp)<=1.600001)
        ct = rng.normal(100.,250.,size=a.shape)
        out = graph.build(ct,a,axis,q,sp)
        g = len(out['mass'])
        self.check_standard(out,len(q),a.sum())
        self.assertGreater(g,20)
        # Dense ndimage labels are affordable only on this tiny fixture.
        inside = a[tuple(q.T)]
        pts = q[inside]
        ids = out['node'][inside]
        cell = np.floor(((pts-pts.min(0))*sp+1.e-6)/6.4).astype(int)
        seen = set()
        expected = []
        for key in np.unique(cell,axis=0):
            sel = np.all(cell==key,axis=1)
            local = np.zeros(a.shape,bool)
            local[tuple(pts[sel].T)] = True
            ref,num = ndi.label(local,np.ones((3,)*3,bool))
            labels = ref[tuple(pts[sel].T)]
            for n in range(1,num+1):
                owners = np.unique(ids[sel][labels==n])
                self.assertEqual(len(owners),1)
                self.assertNotIn(owners[0],seen)
                seen.add(owners[0])
                expected.append((owners[0],np.count_nonzero(labels==n)))
        self.assertEqual(len(seen),g)
        np.testing.assert_equal(out['mass'],[v for _,v in sorted(expected)])
        ref,num = ndi.label(a,np.ones((3,)*3,bool))
        row,col = out['edge']
        graph_count,comp = connected_components(csr_matrix((np.ones(len(row)),(row,col)),shape=(g,g)),directed=False)
        self.assertEqual(graph_count,num)
        comps = np.column_stack((comp[ids],ref[tuple(pts.T)]))
        self.assertEqual(len(np.unique(comps,axis=0)),num)
        # The total exposed V surface is independent of node partitioning.
        surface = 0.
        for i in range(3):
            surface += np.abs(np.diff(np.pad(a.astype(int),1), axis=i)).sum()*np.prod(sp)/sp[i]
        out_surface = np.sum(out['mass']*out['x'][:,10])*2*np.prod(sp)*(1/sp).sum()
        self.assertAlmostEqual(float(surface/out_surface),1.,places=5)
        perm = rng.permutation(len(q))
        alt = graph.build(ct,a,axis,q[perm],sp)
        np.testing.assert_array_equal(alt['edge'],out['edge'])
        np.testing.assert_array_equal(alt['node'],out['node'][perm])
        np.testing.assert_allclose(alt['x'],out['x'],atol=1.e-6,rtol=1.e-5)


if __name__ == '__main__':
    unittest.main()
