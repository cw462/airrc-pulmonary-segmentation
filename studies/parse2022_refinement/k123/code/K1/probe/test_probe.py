import unittest
import numpy as np
from probe import extract, train_targets, fit_predict, actions, apply, folds
from train64 import train_ids, evaluate, summarize


class Dummy:
    def branch_coverages(self, graph, m):
        hits = m[tuple(graph.T)]
        return {'branch_detection_rate_80':hits.mean()},[
            dict(branch_id=k,detected80=x,exclusion_reason='') for k,x in enumerate(hits)]
    def _hd95(self, y, m, spacing):
        return 0.


class Tests(unittest.TestCase):
    def setUp(self):
        self.rng=np.random.default_rng(55)
        self.shape=(25,23,21)
        self.ct=self.rng.normal(0,200,self.shape)
        self.v=self.rng.random(self.shape)<.30
        self.h=self.v & (self.rng.random(self.shape)>.22)
        self.j=self.v | (self.rng.random(self.shape)<.08)
        self.y=(self.ct>100)
        self.s=np.array([1.8,.6,.6])
        self.center=np.flatnonzero(self.y)[::8]
        self.c=extract(self.ct,self.v,self.h,self.j,self.s)
        self.t=train_targets(self.c,self.v,self.y,self.s,self.center)

    def test_actions(self):
        v=self.v
        c=self.c
        r=actions(c,self.t,23)
        self.assertTrue(np.array_equal(apply(v,c,r['all_edits']), (v & self.h) | (self.j & ~v)))
        self.assertTrue(np.array_equal(apply(v,c,r['V90k']),v))
        self.assertTrue(np.all(apply(v,c,r['add_only'])[v]))
        self.assertTrue(np.all(~apply(v,c,r['drop_only'])[~v]))
        for sign in (True,False):
            def sizes(key):return sorted(c.size[r[key] & (c.add==sign)])
            self.assertEqual(sizes('matched'),sizes('protected'))
        centers=self.center[v.ravel()[self.center]]
        self.assertTrue(apply(v,c,r['protected']).ravel()[centers].all())

    def test_dice_identity(self):
        v,y,c=self.v,self.y,self.c
        dice=lambda z:2*(z&y).sum()/(y.sum()+z.sum())
        for take in actions(c,self.t,23).values():
            z=apply(v,c,take)
            delta=(self.t[take,0]*c.size[take]).sum()/(z.sum()+y.sum())
            self.assertAlmostEqual(dice(z)-dice(v),delta,places=11)

    def test_empty_and_one_way(self):
        for h,j in ((self.v,self.v),(self.h,self.v),(self.v,self.j)):
            c=extract(self.ct,self.v,h,j,self.s)
            t=train_targets(c,self.v,self.y,self.s,self.center)
            self.assertEqual(t.shape,(len(c.size),2))
            out=fit_predict([(self.c,self.t)],[c],steps=2)
            self.assertTrue(np.isfinite(out[0]).all())
            np.testing.assert_array_equal(apply(self.v,c,actions(c,out[0],0)['all_edits']),
                                          (self.v & h) | (j & ~self.v))

    def test_folds(self):
        parts=folds(64)
        self.assertEqual(sorted(np.concatenate(parts)),list(range(64)))
        self.assertTrue(all(len(p)==16 for p in parts))
        split={k:[str(i) for i in r] for k,r in (
            ('train',range(64)),('val',range(64,80)),('test',range(80,100)))}
        self.assertEqual(len(train_ids(split)),64)
        split['test'][0]='1'
        with self.assertRaises(ValueError):train_ids(split)

    def test_smoke(self):
        pred=fit_predict([(self.c,self.t)],[self.c],steps=3)[0]
        graph=np.array(np.unravel_index(self.center,self.shape)).T
        rows=evaluate(Dummy(),graph,self.v,self.y,self.s,self.c,pred,0,1)
        summary=summarize([dict(r,patient=f'T{i:02d}') for r in rows for i in range(1,65)])
        self.assertEqual(len(summary),7)
        self.assertEqual(next(r for r in summary if r['policy']=='add_only')['lost'],0)


if __name__=='__main__':unittest.main()
