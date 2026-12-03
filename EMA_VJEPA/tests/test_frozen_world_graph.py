"""CUDA integration contracts: exact values, causal context and output lifetime."""
import unittest
import torch
from types import SimpleNamespace
from robotwin_adapt.frozen_world_graph import FrozenWorldGraph
from robotwin_adapt.world_model import world_states_from_pixels


class TinyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.25), requires_grad=False)
        self.config = SimpleNamespace(tubelet_size=2)

    def get_vision_features(self, *, pixel_values_videos):
        # Every prefix depends on all its available frames. Full-clip slicing
        # therefore cannot accidentally pass this causal-context comparison.
        x = pixel_values_videos.flatten(2).mean(-1)
        x = x.reshape(x.shape[0], -1, 2).mean(-1)
        return (x + x.mean(1, keepdim=True)).unsqueeze(-1)*self.scale


@unittest.skipUnless(torch.cuda.is_available(), 'CUDA integration test')
class FrozenWorldGraphTest(unittest.TestCase):
    def test_exact_causal_values_lifetime_and_trainable_gradients(self):
        encoder=TinyEncoder().cuda().eval()
        pixels=torch.arange(3*8*3*4*4,device='cuda',dtype=torch.float32).reshape(3,8,3,4,4)/97
        expected=world_states_from_pixels(encoder,pixels,1,3,'causal_prefix')
        graph=FrozenWorldGraph(encoder,pixels,batch=1,views=3,context_mode='causal_prefix')
        actual=graph(pixels,batch=1,views=3,context_mode='causal_prefix')
        for a,b in zip(actual,expected):self.assertTrue(torch.equal(a,b))
        saved=[x.clone() for x in actual]
        second=graph(pixels+11,batch=1,views=3,context_mode='causal_prefix')
        second_expected=world_states_from_pixels(encoder,pixels+11,1,3,'causal_prefix')
        for a,b in zip(second,second_expected):self.assertTrue(torch.equal(a,b))
        for a,b in zip(actual,saved):self.assertTrue(torch.equal(a,b))
        weight=torch.ones(actual[0].shape[-1],device='cuda',requires_grad=True)
        loss=(actual[0]*weight).sum();loss.backward()
        self.assertTrue(torch.equal(weight.grad,expected[0].sum((0,1))))
        with self.assertRaises(ValueError):graph(pixels[:1],batch=1,views=1,context_mode='causal_prefix')
        encoder.train()
        with self.assertRaises(ValueError):graph(pixels,batch=1,views=3,context_mode='causal_prefix')


if __name__=='__main__':unittest.main()
