"""CPU tensor tests of the actual framework/action-head paths with tiny stand-ins.

No Qwen/V-JEPA weights are loaded. The transformer attention implementation is
replaced by a small linear module; the real action encoder, decoder, flow loss,
sampling loop and framework horizon checks execute on CPU.
"""
import ast
import copy
from contextlib import nullcontext
from pathlib import Path
from types import MethodType, SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Config(dict):
    def __getattr__(self, key):
        return self[key]


def actual_nodes(path, names, namespace, methods_of=None):
    tree = ast.parse(Path(path).read_text(encoding='utf-8'))
    nodes = tree.body
    if methods_of:
        nodes = next(node for node in nodes if isinstance(node, ast.ClassDef) and node.name == methods_of).body
    selected = [copy.deepcopy(node) for node in nodes
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[future] + selected, type_ignores=[])),
                 str(path), 'exec'), namespace)
    return namespace


@unittest.skipIf(torch is None, 'CPU PyTorch environment required for tensor-flow checks')
class HorizonTensorFlowTests(unittest.TestCase):
    def framework(self):
        class Qwen:
            def build_qwenvl_inputs(self, images, **kwargs):
                return {'input_ids': torch.tensor([[10, 11]] * len(images))}
            def __call__(self, input_ids, **kwargs):
                return SimpleNamespace(hidden_states=(torch.ones(*input_ids.shape, 8, requires_grad=True),))
        class Head(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))
            def forward(self, embeddings, actions, state):
                self.received_actions = actions.detach().clone()
                return (actions * self.scale).square().mean()
            def predict_action(self, embeddings, state):
                return torch.ones(len(embeddings), 50, 16) * self.scale
        namespace = dict(torch=torch, np=np, F=torch.nn.functional,
                         resize_images=lambda images, target_size: images)
        methods = actual_nodes(ROOT / 'starVLA/model/framework/VLA_JEPA.py',
                               {'_human_inputs', 'forward', 'predict_action'}, namespace, methods_of='VLA_JEPA')
        model = SimpleNamespace(config=Config(framework=Config(
            human_condition=Config(mode='none'), action_model=Config(action_dim=16),
            vj2_model=Config(num_views=3, context_mode='causal_prefix', loss_weight=.1)),
            datasets=Config(vla_data=Config(image_size=224)), trainer=Config(repeated_diffusion_steps=1)),
            qwen_vl_interface=Qwen(), replace_prompt='world tokens', embodied_replace_prompt='action tokens',
            action_token_ids=[10], embodied_action_token_id=11, future_action_window_size=49,
            vj_encoder=SimpleNamespace(eval=lambda: None), vj_processor=None,
            vj_predictor=lambda states, tokens: states, action_model=Head())
        model._human_inputs = MethodType(methods['_human_inputs'], model)
        return model, methods

    def test_framework_supervises_all_fifty_actions_and_backpropagates(self):
        model, methods = self.framework()
        labels = np.arange(50 * 16, dtype=np.float32).reshape(50, 16) / 1000
        sample = dict(image=[None] * 3, video=np.zeros((3, 8, 2, 2, 3), dtype=np.uint8),
                      lang='fixed instruction', state=np.zeros((1, 16), dtype=np.float32), action=labels)
        with patch.object(torch, 'autocast', side_effect=lambda *a, **k: nullcontext()), \
             patch('robotwin_adapt.world_model.encode_world_states',
                   return_value=(torch.zeros(1, 3, 8), torch.zeros(1, 3, 8))):
            result = methods['forward'](model, [sample])
        self.assertEqual(tuple(model.action_model.received_actions.shape), (1, 50, 16))
        torch.testing.assert_close(model.action_model.received_actions[0], torch.from_numpy(labels))
        result['action_loss'].backward()
        self.assertTrue(torch.isfinite(model.action_model.scale.grad))

    def test_framework_rejects_seven_labels_for_fifty_action_recipe(self):
        model, methods = self.framework()
        sample = dict(image=[None] * 3, video=np.zeros((3, 8, 2, 2, 3), dtype=np.uint8),
                      lang='fixed instruction', state=np.zeros((1, 16)), action=np.zeros((7, 16)))
        with patch.object(torch, 'autocast', side_effect=lambda *a, **k: nullcontext()), \
             patch('robotwin_adapt.world_model.encode_world_states',
                   return_value=(torch.zeros(1, 3, 8), torch.zeros(1, 3, 8))):
            with self.assertRaisesRegex(ValueError, 'supervision'):
                methods['forward'](model, [sample])

    def test_framework_returns_fifty_predictions(self):
        model, methods = self.framework()
        with patch.object(torch, 'autocast', side_effect=lambda *a, **k: nullcontext()):
            result = methods['predict_action'](model, [[None] * 3], ['fixed instruction'],
                                               state=np.zeros((1, 1, 16), dtype=np.float32))
        self.assertEqual(result['normalized_actions'].shape, (1, 50, 16))

    def test_real_flow_head_supports_fifty_action_loss_and_sampling(self):
        class TinyDiT(torch.nn.Module):
            def __init__(self, **kwargs):
                super().__init__()
                self.projection = torch.nn.Linear(8, 8)
            def forward(self, hidden_states, **kwargs):
                return self.projection(hidden_states)
        namespace = dict(torch=torch, nn=torch.nn, F=torch.nn.functional, DiT=TinyDiT,
                         Beta=torch.distributions.Beta, DiTConfig={'tiny': {'input_embedding_dim': 8}})
        actual_nodes(ROOT / 'starVLA/model/modules/action_model/flow_matching_head/action_encoder.py',
                     {'swish', 'SinusoidalPositionalEncoding'}, namespace)
        actual_nodes(ROOT / 'starVLA/model/modules/action_model/GR00T_ActionHeader.py',
                     {'MLP', 'ActionEncoder', 'FlowmatchingActionHead'}, namespace)
        config = Config(hidden_size=8, action_model_type='tiny', diffusion_model_cfg={}, action_dim=16,
                        state_dim=16, action_horizon=50, future_action_window_size=49,
                        num_inference_timesteps=4, num_target_vision_tokens=2, add_pos_embed=True,
                        max_seq_len=1024, noise_beta_alpha=1.5, noise_beta_beta=1., noise_s=.999,
                        num_timestep_buckets=1000)
        head = namespace['FlowmatchingActionHead'](SimpleNamespace(framework=SimpleNamespace(action_model=config)))
        embeddings, actions, state = torch.randn(2, 3, 8), torch.randn(2, 50, 16), torch.randn(2, 1, 16)
        loss = head(embeddings, actions, state)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(head.action_decoder.layer2.weight.grad).all())
        result = head.predict_action(embeddings, state)
        self.assertEqual(tuple(result.shape), (2, 50, 16))
        self.assertTrue(torch.isfinite(result).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
