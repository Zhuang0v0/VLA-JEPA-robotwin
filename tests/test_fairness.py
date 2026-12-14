"""Counterfactual tests against the frozen legacy robot forward, without downloads."""
import math
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn

import legacy_reference as legacy
from test_action_only import tiny_policy, examples
import test_tail_padding_data as synthetic
from robotwin_adapt.checkpoint import transfer_state, REMOVED
from robotwin_adapt.fast_inputs import BatchPreparation
from robotwin_adapt.runtime import ROOT, make_model_config
from robotwin_adapt.train import build_optimizer, set_learning_rates
from robotwin_adapt.training_options import learning_rate_groups


class Encoder(nn.Module):
    config = SimpleNamespace(tubelet_size=2, image_size=2, hidden_size=1)
    device = torch.device('cpu')

    def get_vision_features(self, pixel_values_videos):
        return pixel_values_videos.reshape(-1, 4, 2 * 3 * 2 * 2).mean(-1, keepdim=True)


class Predictor(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.proj = nn.Linear(kwargs['action_embed_dim'], kwargs['embed_dim'])

    def forward(self, states, queries):
        return states + self.proj(queries.reshape(len(states), 3, 8, -1).mean(2))


def make_legacy(cfg):
    with patch.object(legacy, 'AutoModel', SimpleNamespace(from_pretrained=lambda _: Encoder())), \
         patch.object(legacy, 'AutoVideoProcessor', SimpleNamespace(from_pretrained=lambda _: None)), \
         patch.object(legacy, 'VisionTransformerPredictorAC', Predictor):
        return tiny_policy(cfg, legacy.VLA_JEPA)


class FairnessTests(unittest.TestCase):
    def setUp(self):
        self.ref = OmegaConf.load(Path(__file__).with_name('legacy_60k.yaml'))
        self.settings = OmegaConf.load(ROOT / 'configs/vla_only.yaml')

    def test_all_shared_settings(self):
        before = OmegaConf.to_container(self.ref.settings, resolve=True)
        after = OmegaConf.to_container(self.settings, resolve=True)
        for key in ('manifest', 'pretrained_checkpoint', 'qwen_path'):
            self.assertTrue(Path(after.pop(key)).as_posix().endswith('/' + before.pop(key)))
        self.assertFalse(Path(after.pop('output')).as_posix().endswith(before.pop('output')))
        for key in ('world_context', 'wm_loss_weight', 'world_action_token_count', 'vjepa_path'):
            before.pop(key)
        self.assertEqual(after.pop('objective'), 'action_only')
        self.assertEqual(before, after)
        a, b = self.ref.model, make_model_config(self.settings)
        self.assertEqual(a.datasets, b.datasets)
        self.assertEqual(a.framework.action_model, b.framework.action_model)
        self.assertEqual(a.framework.qwenvl.attn_implementation, b.framework.qwenvl.attn_implementation)
        self.assertEqual(a.trainer.get('repeated_diffusion_steps', 4), b.trainer.repeated_diffusion_steps)

    def test_current_views_and_all_targets_against_original_getitem(self):
        fixture = synthetic.TailPaddingTests()
        fixture.setUp()
        self.addCleanup(fixture.tearDown)
        fixture.episode(53)
        dataset = fixture.dataset()
        from robotwin_adapt.data import CAMERAS
        self.assertEqual(CAMERAS, ('cam_high', 'cam_left_wrist', 'cam_right_wrist'))
        dataset[0]
        for offset, camera in enumerate(CAMERAS):
            dataset.cached_data[camera] += 60 * offset
        dataset.video_size = 2
        for index in (0, 3, 4, 47, 52):
            old, new = legacy.legacy_sample(dataset, index), dataset[index]
            self.assertEqual(set(old) - set(new), {'video', 'video_padding_mask'})
            self.assertEqual(old['lang'], new['lang'])
            for k in ('action', 'state', 'action_padding_mask'):
                np.testing.assert_array_equal(old[k], new[k])
            np.testing.assert_array_equal(np.stack(old['image']), np.stack(new['image']))

    def test_independent_init_transfer_gradients_update_and_inference(self):
        torch.manual_seed(42)
        old = make_legacy(self.ref.model)
        torch.manual_seed(42)
        new = tiny_policy()
        self.assertEqual(old.replace_prompt, new.replace_prompt)
        self.assertEqual(old.embodied_replace_prompt, new.embodied_replace_prompt)
        self.assertEqual(old.action_token_ids, new.action_token_ids)
        self.assertEqual(old.embodied_action_token_id, new.embodied_action_token_id)
        shared = {k for k in old.state_dict() if not k.startswith(REMOVED)}
        self.assertEqual(shared, set(new.state_dict()))

        def same_weights():
            for k, v in new.state_dict().items():
                self.assertTrue(torch.equal(old.state_dict()[k], v), k)
        same_weights()
        source = {k: torch.randn_like(t) * 0.1 for k, t in old.state_dict().items()}
        report_a, report_b = legacy.transfer_state(old, source), transfer_state(new, source)
        same_weights()
        for key in ('loaded', 'reset'):
            self.assertEqual(set(report_a[key]) & shared, set(report_b[key]))
        overrides = self.settings.learning_rate_new_prefixes
        loaded_a, _ = learning_rate_groups(report_a, dict(old.named_parameters()), overrides)
        loaded_b, _ = learning_rate_groups(report_b, dict(new.named_parameters()), overrides)
        self.assertEqual(loaded_a & shared, loaded_b)
        self.assertEqual(loaded_b, (set(report_b['loaded']) - {'action_model.position_embedding.weight'}))

        # Seed again after construction. A real removed predictor consumes random numbers.
        rows = examples()
        pixels = torch.arange(6*8*3*2*2).reshape(6, 8, 3, 2, 2).float() / 100
        torch.manual_seed(84)
        control = old(rows, prepared_world_pixels=pixels)
        with patch.object(torch.Tensor, 'pin_memory', lambda x: x):
            batch, kwargs = next(BatchPreparation(new).batches([rows], torch.device('cpu')))
        torch.manual_seed(84)
        treatment = new(batch, **kwargs)
        self.assertEqual(set(treatment), {'action_loss'})
        self.assertTrue(torch.equal(control['action_loss'], treatment['action_loss']))
        # Positive control: the test predictor actually sends a gradient to the VLA.
        embedding = old.qwen_vl_interface.model.embedding.weight
        extra, = torch.autograd.grad(control['wm_loss'], embedding, retain_graph=True)
        self.assertGreater(extra.norm().item(), 0)
        control['action_loss'].backward()
        treatment['action_loss'].backward()
        for k, p in new.named_parameters():
            ref = old.get_parameter(k)
            self.assertIsNot(p, ref)
            self.assertIsNotNone(p.grad, k)
            self.assertTrue(torch.equal(ref.grad, p.grad), k)

        # Original AdamW and schedule versus the functions actually called by train.py.
        params = dict(old.named_parameters())
        optimizer_a = torch.optim.AdamW([
            {'params': [p for k, p in params.items() if (k in loaded_a) == loaded]}
            for loaded in (True, False)], betas=(0.9, 0.95), weight_decay=0.01)
        optimizer_b = build_optimizer(new, loaded_b, self.settings)
        for step in (0, 499, 500, 999, 30000, 59999, 1234):
            set_learning_rates(optimizer_b, self.settings, step, 60000)
            factor = min((step+1)/1000, 1) * (0.1 + 0.45*(1+math.cos(math.pi*step/60000)))
            for ga, gb, base in zip(optimizer_a.param_groups, optimizer_b.param_groups,
                                    (0 if step < 500 else 1e-5, 1e-4)):
                ga['lr'] = base * factor
                self.assertEqual(ga['lr'], gb['lr'])
                for field in ('betas', 'weight_decay', 'eps'):
                    self.assertEqual(ga[field], gb[field])
        for model, opt in ((old, optimizer_a), (new, optimizer_b)):
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.settings.max_grad_norm)
            opt.step()
            model.eval()
        same_weights()
        args = ([r['image'] for r in rows], ['move']*2, np.stack([r['state'] for r in rows]))
        torch.manual_seed(13)
        left = old.predict_action(*args)
        torch.manual_seed(13)
        right = new.predict_action(*args)
        for k in ('normalized_actions', 'embodied_action_tokens'):
            np.testing.assert_array_equal(left[k], right[k])
