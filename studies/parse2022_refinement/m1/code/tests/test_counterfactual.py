"""Independent tiny-volume checks for M1 training targets and sampling."""
import math
import unittest
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.distance import cdist

from lrun import data, proposals, targets


def face_surface(m):
    padded=np.pad(m,1)
    q=np.argwhere(m)
    interior=np.ones(len(q),bool)
    for d in np.r_[np.eye(3,dtype=int),-np.eye(3,dtype=int)]:
        interior &= padded[tuple((q+1+d).T)]
    return q[~interior]


class CounterfactualTests(unittest.TestCase):
    def test_bdr80_inclusive_and_edge_weights(self):
        # A three-voxel cut on a fifteen-edge chain leaves exactly 80%.
        # Deleting four internal vertices crosses the cutoff. An excluded
        # branch must not introduce additional risk.
        v=np.ones((1,1,16),bool)
        sk=np.argwhere(v)
        owners=np.array([2]+[0]*3+[1]*4+[2]*8,np.int32)
        w=np.full(15,.8)
        edges=np.column_stack([np.arange(15),np.arange(1,16)])
        common=dict(edges=edges,edge_lengths_mm=w,length_mm=math.fsum(w),exclusion_reason='')
        ignored=dict(common,edges=edges[1:3],length_mm=1.6,edge_lengths_mm=w[:2],exclusion_reason='short_branch')
        graph={'branches':[common,ignored]}
        def reference(k):
            t=(owners!=k).astype(float)
            return math.fsum(.5*w*t[edges].sum(1))/common['length_mm']
        self.assertGreaterEqual(reference(0),.8)
        self.assertLess(reference(1),.8)
        actual=targets._branches(graph,sk,v,targets._owner(sk,owners,v.shape),3)
        np.testing.assert_array_equal(actual,[reference(k)<.8 for k in range(3)])

    def test_existing_missed_branch_is_not_new_loss(self):
        # Nonuniform lengths and a missed interior vertex.
        gt=np.ones((1,1,6),bool)
        sk=np.argwhere(gt)
        v=gt.copy()
        v[0,0,1]=False
        w=np.array([.5,3.,2.,1.,.5])
        e=np.column_stack([np.arange(5),np.arange(1,6)])
        branch=dict(edges=e,edge_lengths_mm=w,length_mm=math.fsum(w),exclusion_reason='')
        ids=np.array([0,0,1,1,1],np.int32)
        owner=targets._owner(np.argwhere(v),ids,v.shape)
        risk=targets._branches(dict(branches=[branch]),sk,v,owner,2)
        np.testing.assert_array_equal(risk,[0.,0.])

    def test_deletion_rebuilds_exposed_surface(self):
        # Outer face of a solid box belongs to a second node. Removing this
        # node exposes a new wall that was previously interior to the V mask.
        v=np.zeros((11,12,13),bool)
        v[1:10,1:11,1:12]=True
        gt=v.copy()
        gt[1:4,1:11,1:12]=False
        sp=np.array([1.2,.82,.63])
        pts=np.argwhere(v)
        ids=(pts[:,0]<4).astype(np.int32)
        owner=targets._owner(pts,ids,v.shape)
        pool=np.argwhere(ndi.binary_dilation(v))
        outside,target,limit=targets.surface_targets(gt,v,sp,owner,2,pool)
        ref,initial=face_surface(gt),face_surface(v)
        dist=cdist(ref*sp,initial*sp)
        expected=max(np.percentile(dist.min(0),95),np.percentile(dist.min(1),95))
        self.assertAlmostEqual(limit,expected,places=7)
        np.testing.assert_array_equal(outside,(~gt[tuple(pool.T)])&
            (cdist(pool*sp,ref*sp).min(1)>limit+1e-6))
        nearest=dist.argmin(1)
        # Nearest-distance ties may differ by owner. Select reference points
        # with a unique nearest node; verify each owner assignment is unique.
        old_ids=owner(initial)
        tied=np.isclose(dist,dist.min(1)[:,None],rtol=0,atol=1.e-9)
        equiv=old_ids[None,:]==old_ids[nearest,None]
        for k in (0,1):
            cut=v.copy()
            cut[tuple(pts[ids==k].T)]=False
            remaining=cdist(ref*sp,face_surface(cut)*sp).min(1)
            near=(dist.min(1)<=limit+1e-6)
            self.assertFalse(np.any((tied & ~equiv)[near]))
            group=near&(old_ids[nearest]==k)
            expected=float(np.mean(remaining[group]>limit+1e-6)) if group.any() else 0.
            self.assertAlmostEqual(target[k],expected,places=6)
        self.assertEqual(target[1],0.)
        self.assertGreater(target[0],0.)

    def test_extension_in_physical_units(self):
        a=np.zeros((11,11,27),bool)
        a[5,5,9:18]=True
        sp=np.array([1.5,.6,np.float32(.8)])
        flat,strength=proposals.tip_votes(a,sp)
        q=np.column_stack(np.unravel_index(flat,a.shape))
        self.assertTrue(np.all(q[:,0]==5))
        self.assertTrue(np.all(np.abs(q[:,1]-5)<=2))
        self.assertEqual(set(q[:,2]),{5,6,7,8,18,19,20,21})
        self.assertTrue((strength[q[:,1]==5]==1.).all())
        a[:]=False
        a[0,0,0]=True
        self.assertEqual(len(proposals.tip_votes(a,sp)[0]),0)

    def test_overlapping_strata_and_fallback(self):
        pool=np.arange(13)
        flags=np.column_stack([pool<3,pool==4,pool<0,pool<6])
        # Empty third stratum transfers all its draws to the uniform group.
        rng=np.random.default_rng(2026)
        s,w=data.draw(pool,flags,rng,2000)
        prob=.45/13.+.20*flags[s,0]/3.+.20*flags[s,1]+.15*flags[s,3]/6.
        np.testing.assert_allclose(w,1./(13*prob),rtol=1e-6)
        _,w=data.draw(pool,np.zeros_like(flags),rng,10)
        np.testing.assert_array_equal(w,np.ones(10))
