import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from i1run.sliding import dual_validation, wide_tile


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = SimpleNamespace(deep_supervision=True)
        self.calls = []

    @property
    def deep_supervision(self):
        return self.decoder.deep_supervision

    @deep_supervision.setter
    def deep_supervision(self, value):
        self.decoder.deep_supervision = value

    def forward(self, x, wide):
        self.calls.append((x.clone(),wide.clone()))
        return torch.cat((x,wide),dim=1)


class Predictor:
    tile_step_size = .5
    use_mirroring = False
    reverse = False
    retry = False

    def __init__(self, n):
        self.network = n

    @torch.inference_mode()
    def _internal_predict_sliding_window_return_logits(self,data,slicers,do_on_device=True):
        # Nonuniform synthetic blend, including overlap, verifies that the
        # original aggregation survives the adapter.
        out = data.new_zeros((2,*data.shape[1:]))
        weight = data.new_zeros(data.shape[1:])
        for j,sl in enumerate(slicers[::-1] if self.reverse else slicers):
            pred = self.network(data[sl].clone()[None])[0]
            if self.retry and do_on_device and j == 0:
                raise RuntimeError('simulated device retry')
            out[sl] += (j+1)*pred
            weight[sl[1:]] += j+1
        return out / weight.clamp_min(1.)


def volume(offset=0.):
    return (offset+torch.arange(12*14*16).float()).reshape(1,12,14,16)


def slicers():
    return [(slice(None),slice(i,i+8),slice(0,8),slice(0,8)) for i in (0,4)]


class SlidingTest(unittest.TestCase):
    def test_true_outer_signal(self):
        x = volume().zero_()
        x[0,0,0,0] = 8.
        self.assertEqual(x[:,4:12,4:12,4:12].sum(),0.)
        self.assertEqual(wide_tile(x,(4,4,4),(8,8,8))[0,0,0,0],1.)

    def test_centered_odd_starts_and_borders(self):
        x = volume()
        for starts in [(0,0,0),(1,3,1),(4,8,6)]:
            shape = (8,6,10)
            w = wide_tile(x, starts,shape)
            ref = F.pad(x,(5,5,3,3,4,4))
            ref = ref[(slice(None),*[slice(s,s+2*p) for s,p in zip(starts,shape)])]
            target = ref.reshape(1,8,2,6,2,10,2).mean((2,4,6))
            torch.testing.assert_close(w,target,rtol=0,atol=0)
        with self.assertRaises(ValueError):
            wide_tile(x,(0,0,0),(8,9,8))

    def test_two_cases_retry_and_restore(self):
        v = SimpleNamespace(predictor_for=Predictor)
        net = Tiny()
        with dual_validation(v,net) as model:
            p = v.predictor_for(model)
            self.assertFalse(model.decoder.deep_supervision)
            self.assertFalse(net.training)
            for i in (0.,100.):
                data = volume(i)
                p.retry = True
                with self.assertRaisesRegex(RuntimeError,'retry'):
                    p._internal_predict_sliding_window_return_logits(data,slicers())
                result = p._internal_predict_sliding_window_return_logits(data,slicers(),False)
                a,b = [wide_tile(data,(s,0,0),(8,)*3) for s in (0,4)]
                torch.testing.assert_close(result[1,4:8,:8,:8],((a[:,4:]+2*b[:,:4])/3)[0])
            self.assertEqual(model.completed_cases,2)
        self.assertTrue(net.training)
        self.assertTrue(net.deep_supervision)
        self.assertIs(v.predictor_for,Predictor)
        self.assertNotIn('_internal_predict_sliding_window_return_logits',vars(p))

    def test_i1_real_adapter_on_toy_trunk(self):
        from i1run.model import I1
        from i1run.toy_ves import ToyVes
        from i1run.data import crop
        initial_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads,initial_threads)
        torch.set_num_threads(1)
        v = SimpleNamespace(predictor_for=Predictor)
        net = I1(ToyVes())
        data = torch.randn(1,21,23,25)
        start = (1,7,5)
        sl = (slice(None),*[slice(s,s+16) for s in start])
        # Training and inference must extract exactly the same centered field.
        volume32 = crop(data[0].numpy(),[s-8 for s in start],32)
        train_field = F.avg_pool3d(torch.from_numpy(volume32)[None,None],2,2)[0]
        torch.testing.assert_close(wide_tile(data,start,(16,)*3),train_field,rtol=0,atol=0)
        with dual_validation(v,net) as model:
            p = v.predictor_for(model)
            result = p._internal_predict_sliding_window_return_logits(data,[sl])
            with torch.inference_mode():
                expected = net.core(data[sl][None].contiguous())[0][0]
            torch.testing.assert_close(result[sl],expected,rtol=0,atol=0)
        self.assertTrue(net.training)
        self.assertTrue(net.deep_supervision)

    def test_reject_and_restore(self):
        v = SimpleNamespace(predictor_for=Predictor)
        net = Tiny().eval()
        with self.assertRaisesRegex(ValueError,'order'):
            with dual_validation(v,net) as model:
                p = v.predictor_for(model)
                p.reverse = True
                p._internal_predict_sliding_window_return_logits(volume(),slicers())
        self.assertFalse(net.training)
        self.assertTrue(net.deep_supervision)
        self.assertIs(v.predictor_for,Predictor)
        self.assertNotIn('_internal_predict_sliding_window_return_logits',vars(p))
        with self.assertRaisesRegex(ValueError,'No I1 image'):
            with dual_validation(v,net):
                pass


if __name__ == '__main__':
    unittest.main()
