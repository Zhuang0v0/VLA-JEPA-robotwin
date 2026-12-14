"""Offline test with a tiny causal backbone and the original flow head at reduced width."""
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
from PIL import Image
import torch
from torch import nn

from robotwin_adapt.checkpoint import transfer_state
from robotwin_adapt.fast_inputs import BatchPreparation
from robotwin_adapt.runtime import ROOT, make_model_config, build_model
from robotwin_adapt.training_options import validate_execution_recipe, learning_rate_groups
from starVLA.model.modules.action_model import GR00T_ActionHeader as head
from starVLA.model.modules.vlm import QWen3
from starVLA.model.framework.vla_only import action_positions


class Processor:
    def __init__(self):
        self.vocab = {'image': 0}

    @property
    def tokenizer(self):
        return self

    def get_vocab(self):
        return self.vocab

    def add_tokens(self, tokens, special_tokens):
        assert special_tokens
        for t in tokens:
            self.vocab[t] = len(self)
        return len(tokens)

    def convert_tokens_to_ids(self, token):
        return self.vocab[token]

    def __len__(self):
        return len(self.vocab)

    def apply_chat_template(self, messages, **kwargs):
        rows = []
        for msg in messages:
            content = msg[0]['content']
            assert len(content) == 4
            text = content[-1]['text']
            assert text.startswith('Your task is move. Infer the temporal dynamics from frames ')
            rows.append([0] * 3 + [self.vocab[t] for t in re.findall(r'<[|].*?[|]>', text)])
        return QWen3.BatchFeature({'input_ids': torch.tensor(rows)})


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=16, text_config=SimpleNamespace(hidden_size=16))
        self.embedding = nn.Embedding(30, 16)
        self.device = torch.device('cpu')

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(hidden_states=[self.embedding(input_ids).cumsum(dim=1) / 10])


def tiny_policy(cfg=None, factory=build_model):
    if cfg is None:
        cfg = make_model_config(OmegaConf.load(ROOT / 'configs/vla_only.yaml'))
    action = cfg.framework.action_model
    action.hidden_size = 32
    action.diffusion_model_cfg.output_dim = 32
    action.diffusion_model_cfg.num_layers = 2
    dims = dict(input_embedding_dim=32, attention_head_dim=8, num_attention_heads=4)
    with patch.dict(head.DiTConfig, {'DiT-B': dims}), \
         patch.object(QWen3.Qwen3VLForConditionalGeneration, 'from_pretrained', return_value=TinyBackbone()), \
         patch.object(QWen3.AutoProcessor, 'from_pretrained', return_value=Processor()):
        return factory(cfg)


def examples():
    return [dict(image=[Image.new('RGB', (8, 8))] * 3, lang='move',
                 state=np.zeros((1, 16), np.float32), action=np.full((50, 16), i, np.float32))
            for i in range(2)]


class ActionOnlyTests(unittest.TestCase):
    def test_full_h50_head_layout(self):
        from accelerate import init_empty_weights
        cfg = make_model_config(OmegaConf.load(ROOT / 'configs/vla_only.yaml'))
        with init_empty_weights():
            action = head.get_action_model(cfg)
        tensors = action.state_dict()
        self.assertEqual(len(tensors), 248)
        self.assertEqual(sum(t.numel() for t in tensors.values()), 155206672)

    def test_recipe(self):
        s = OmegaConf.load(ROOT / 'configs/vla_only.yaml')
        self.assertEqual(validate_execution_recipe(s)['observation_frames_per_view'], 1)
        self.assertEqual((s.seed, s.batch_size, s.expected_world_size, s.expected_effective_batch,
                          s.max_steps, s.execute_steps), (42, 16, 8, 128, 60000, 32))
        self.assertEqual(make_model_config(s).trainer.repeated_diffusion_steps, 4)
        s.wm_loss_weight = 0
        with self.assertRaises(ValueError):
            validate_execution_recipe(s)

    def test_training_and_inference(self):
        m, batch = tiny_policy(), examples()
        self.assertEqual(set(dict(m.named_children())), {'qwen_vl_interface', 'action_model'})
        self.assertEqual(m.action_token_ids, list(range(1, 29)))
        self.assertEqual(m.embodied_action_token_id, 29)
        self.assertEqual(m.replace_prompt, ''.join(f'<|action_{i}|>' * 8 for i in range(3)))
        self.assertEqual(m.embodied_replace_prompt, '<|embodied_action|>' * 32)
        with patch.object(torch.Tensor, 'pin_memory', lambda x: x):
            rows, kw = next(BatchPreparation(m).batches([batch], torch.device('cpu')))
        self.assertEqual(kw['prepared_qwen']['input_ids'][0].tolist(),
                         [0]*3 + [1]*8 + [2]*8 + [3]*8 + [29]*32)
        torch.manual_seed(12)
        direct = m(batch)
        self.assertEqual(set(direct), {'action_loss'})
        torch.manual_seed(12)
        fast = m(rows, **kw)
        torch.testing.assert_close(direct['action_loss'], fast['action_loss'], rtol=0, atol=0)
        self.assertTrue(torch.isfinite(fast['action_loss']))
        fast['action_loss'].backward()
        for p in (m.action_model.action_decoder.layer2.weight,
                  m.qwen_vl_interface.model.embedding.weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0)
        pred = m.eval().predict_action([e['image'] for e in batch], ['move']*2,
                                       np.stack([e['state'] for e in batch]))
        self.assertEqual(pred['normalized_actions'].shape, (2, 50, 16))
        self.assertTrue(np.isfinite(pred['normalized_actions']).all())
        self.assertEqual(pred['embodied_action_tokens'].shape, (2, 32, 16))
        with self.assertRaises(ValueError):
            m([{'video': None}])
        with self.assertRaises(ValueError):
            action_positions(torch.tensor([[1, 1], [0, 0]]), 1, 1)

    def test_pretrain_skips_only_world_and_resets_legacy_interfaces(self):
        m = tiny_policy()
        state = dict(m.state_dict())
        key = 'action_model.action_encoder.layer1.weight'
        before = state[key].clone()
        state[key] = torch.zeros(1)
        state['vj_encoder.test'] = state['vj_predictor.test'] = torch.zeros(1)
        report = transfer_state(m, state)
        self.assertEqual(report['skipped_world_keys'], ['vj_encoder.test', 'vj_predictor.test'])
        self.assertIn(key, report['reset'])
        torch.testing.assert_close(m.state_dict()[key], before)
        loaded, overrides = learning_rate_groups(report, dict(m.named_parameters()),
                                                ['action_model.position_embedding.'])
        self.assertEqual(overrides, ['action_model.position_embedding.weight'])
        self.assertNotIn(overrides[0], loaded)
        shared = 'qwen_vl_interface.model.embedding.weight'
        self.assertIn(shared, loaded)
        with self.assertRaises(ValueError):
            transfer_state(m, dict(state, unexpected=torch.zeros(1)))
        state[shared] = torch.zeros(1)
        with self.assertRaises(ValueError):
            transfer_state(m, state)
        del state[shared]
        with self.assertRaises(ValueError):
            transfer_state(m, state)
