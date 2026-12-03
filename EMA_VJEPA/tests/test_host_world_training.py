"""Contracts for shared preprocessing and a differentiable causal context branch."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from robotwin_adapt.world_model import encode_world_states, prepare_world_pixels, world_states_from_pixels


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 4)
        self.config = SimpleNamespace(tubelet_size=2)
        self.device = torch.device('cpu')
        self.calls = []

    def get_vision_features(self, pixel_values_videos):
        self.calls.append((pixel_values_videos.shape[1], torch.is_grad_enabled()))
        return self.proj(pixel_values_videos[:, 1::2].mean((-2, -1)))


class OnlineEncoderTest(unittest.TestCase):
    def test_position_cache_preserves_backward_after_inference_and_grid_changes(self):
        from starVLA.model.modules.world_model.vj2_modules import ACRoPEAttention
        attention = ACRoPEAttention(dim=96, num_heads=2, grid_size=4).eval()
        def run(x, h, w, cache, mask=None):
            attention.cache_rotary_positions = cache
            return attention(x, mask=mask, T=2, H=h, W=w, action_tokens=2 if mask is None else 0)
        with torch.inference_mode():
            run(torch.randn(1, 12, 96), 2, 2, True)
        for h,w in ((2,2),(1,4)):
            x = torch.randn(2, 12, 96, requires_grad=True)
            a = run(x,h,w,False)
            ga = torch.autograd.grad(a.square().sum(), (x,attention.qkv.weight))
            b = run(x,h,w,True)
            gb = torch.autograd.grad(b.square().sum(), (x,attention.qkv.weight))
            for left,right in zip((a,*ga),(b,*gb)):
                torch.testing.assert_close(left,right,rtol=0,atol=0)
        self.assertEqual(len(attention._rotary_tables), 4)
        x = torch.randn(1, 4, 96)
        mask = torch.tensor([[0,1,4,5]])
        torch.testing.assert_close(run(x,2,2,True,mask),run(x,2,2,False,mask),rtol=0,atol=0)

    def test_context_receives_grad_and_target_stops_grad_under_autocast(self):
        encoder = Encoder()
        pixels = torch.randn(3, 8, 3, 4, 4, requires_grad=True)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            ctx, target = world_states_from_pixels(encoder, pixels, 1, 3, 'causal_prefix', train_context=True)
        self.assertFalse(target.requires_grad)
        self.assertEqual(encoder.calls, [(8,False),(2,True),(4,True),(6,True)])
        ctx.float().sum().backward()
        self.assertGreater(encoder.proj.weight.grad.abs().sum().item(), 0)
        self.assertEqual(pixels.grad[:,6:].count_nonzero().item(), 0)

    def test_inline_and_prepared_pixels_agree_for_multiple_views_and_batches(self):
        encoder = Encoder()
        videos = np.random.default_rng(5).integers(0, 256, (2,3,8,3,4,4), dtype=np.uint8)
        def processor(videos, return_tensors):
            return {'pixel_values_videos': torch.as_tensor(videos).float().unsqueeze(0) / 255}
        pixels = prepare_world_pixels(processor, videos)
        actual = encode_world_states(encoder, None, None, 3, 'causal_prefix', prepared_pixels=pixels)
        expected = encode_world_states(encoder, processor, videos, 3, 'causal_prefix')
        for a,b in zip(actual,expected):
            torch.testing.assert_close(a,b,rtol=0,atol=0)
            self.assertFalse(a.requires_grad)
