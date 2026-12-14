"""Numerical checks of the CPU-compatible parts of the December fast path."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch

from robotwin_adapt.fast_inputs import BatchPreparation
from branch_snapshot.variants import install
from starVLA.model.modules.world_model.vj2_modules import ACRoPEAttention


class AccelerationTests(unittest.TestCase):
    def test_cached_attention_matches_outputs_gradients_and_keys(self):
        torch.manual_seed(42)
        eager = ACRoPEAttention(dim=48, num_heads=2)
        cached = copy.deepcopy(eager)
        model = SimpleNamespace(vj_predictor=SimpleNamespace(
            predictor_blocks=[SimpleNamespace(attn=cached)]))
        install(model, 'positions')
        for _ in range(2):
            x = torch.randn(2, 3*(2*2+8), 48, requires_grad=True)
            a, b = [m(x, T=3, H=2, W=2, action_tokens=8) for m in (eager, cached)]
            self.assertTrue(torch.equal(a, b))
            gradients = [torch.autograd.grad(y.sum(), [x, *m.parameters()])
                         for m, y in ((eager, a), (cached, b))]
            self.assertTrue(all(torch.equal(l, r) for l, r in zip(*gradients)))
        self.assertEqual(len(cached._rotary_tables), 4)
        self.assertEqual(eager.state_dict().keys(), cached.state_dict().keys())

    def test_background_batches_keep_order_and_last_batch(self):
        import numpy as np
        class Text:
            def apply_chat_template(self, messages, **kwargs):
                ids = [int(msg[0]['content'][-1]['text'].split()[0]) for msg in messages]
                return {'input_ids': torch.tensor([[i, 11, 12] for i in ids])}
        def video(videos, return_tensors):
            return {'pixel_values_videos': torch.tensor(np.stack(videos))}
        model = SimpleNamespace(vj_processor=video, qwen_vl_interface=SimpleNamespace(processor=Text()),
            config=SimpleNamespace(datasets=SimpleNamespace(vla_data={'CoT_prompt':'{instruction} {actions} {e_actions}'})),
            replace_prompt='x', embodied_replace_prompt='y', action_token_ids=[11], embodied_action_token_id=12)
        batches = [[dict(video=np.full((3,8,2,2,3), i), image=[None]*3, lang=str(i))
                    for i in pair] for pair in ((1,2), (3,4))]
        with patch.object(torch.Tensor, 'pin_memory', lambda x: x):
            results = list(BatchPreparation(model).batches(batches, torch.device('cpu')))
        self.assertEqual(len(results), 2)
        for examples, prepared in results:
            ids = [int(row['lang']) for row in examples]
            self.assertEqual(prepared['prepared_qwen']['input_ids'][:, 0].tolist(), ids)
            self.assertEqual(prepared['prepared_world_pixels'][:,0,0,0,0].tolist(), [i for i in ids for _ in range(3)])
            self.assertEqual(prepared['prepared_positions'][1][1].tolist(), [2,2])
