import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from torch import nn
from robotwin_adapt.checkpoint import transfer_state
from robotwin_adapt.world_model import merge_views, world_states_from_pixels

class ToyModel(nn.Module):
    def __init__(self, views=3, actions=16):
        super().__init__()
        self.qwen_vl_interface = nn.Linear(4, 4)
        self.vj_encoder = nn.Linear(4, 4)
        self.vj_predictor = nn.Module()
        self.vj_predictor.predictor_embed = nn.Linear(views*4, 4)
        self.vj_predictor.predictor_proj = nn.Linear(4, views*4)
        self.vj_predictor.predictor_blocks = nn.Linear(4, 4)
        self.action_model = nn.Module()
        self.action_model.action_encoder = nn.Linear(actions, 4)
        self.action_model.action_decoder = nn.Linear(4, actions)
        self.action_model.state_encoder = nn.Linear(actions, 4)
        self.action_model.model = nn.Linear(4, 4)

class TransferTests(unittest.TestCase):
    def test_unindexed_accelerate_cuda_device_selects_current_gpu(self):
        from robotwin_adapt.runtime import select_cuda_device
        with patch.object(torch.cuda, 'current_device', return_value=1) as current, \
             patch.object(torch.cuda, 'set_device') as select:
            self.assertEqual(select_cuda_device(torch.device('cuda')), torch.device('cuda:1'))
            select.assert_called_once_with(1)
            current.assert_called_once()
        with patch.object(torch.cuda, 'current_device') as current, \
             patch.object(torch.cuda, 'set_device') as select:
            self.assertEqual(select_cuda_device('cuda:2'), torch.device('cuda:2'))
            select.assert_called_once_with(2)
            current.assert_not_called()

    def test_resize_nested_images_accepts_integer_and_tuple(self):
        from PIL import Image
        from starVLA.training.trainer_utils.trainer_tools import resize_images
        images = [[Image.new('RGB', (64, 32)) for _ in range(3)]]
        self.assertEqual(resize_images(images, 224)[0][2].size, (224, 224))
        self.assertEqual(resize_images(images, (48, 24))[0][0].size, (48, 24))

    def test_adapted_model_module_imports(self):
        from starVLA.model.framework.VLA_JEPA import VLA_JEPA
        self.assertTrue(callable(VLA_JEPA))

    def test_partial_transfers_body_but_resets_interfaces(self):
        source, target = ToyModel(2, 7), ToyModel()
        before = target.action_model.action_encoder.weight.detach().clone()
        report = transfer_state(target, source.state_dict())
        torch.testing.assert_close(target.qwen_vl_interface.weight, source.qwen_vl_interface.weight)
        torch.testing.assert_close(target.vj_predictor.predictor_blocks.weight, source.vj_predictor.predictor_blocks.weight)
        torch.testing.assert_close(target.action_model.action_encoder.weight, before)
        self.assertIn('action_model.action_encoder.weight', report['reset'])

    def test_same_shape_semantic_interface_still_reset(self):
        source, target = ToyModel(), ToyModel()
        before = target.action_model.state_encoder.weight.detach().clone()
        transfer_state(target, source.state_dict())
        torch.testing.assert_close(target.action_model.state_encoder.weight, before)

    def test_reset_heads_excludes_all_head_weights(self):
        source, target = ToyModel(), ToyModel()
        before = target.action_model.model.weight.detach().clone()
        transfer_state(target, source.state_dict(), 'reset_heads')
        torch.testing.assert_close(target.action_model.model.weight, before)

    def test_unexpected_backbone_shape_fails_closed(self):
        state = ToyModel().state_dict()
        state['qwen_vl_interface.weight'] = torch.zeros(5, 4)
        with self.assertRaises(ValueError):
            transfer_state(ToyModel(), state)

    def test_missing_backbone_fails_closed(self):
        state = ToyModel().state_dict()
        del state['vj_encoder.weight']
        with self.assertRaises(ValueError):
            transfer_state(ToyModel(), state)

    def test_unknown_policy_rejected(self):
        with self.assertRaises(ValueError):
            transfer_state(ToyModel(), {}, 'automatic')

class LeakyEncoder:
    config = SimpleNamespace(tubelet_size=2)
    def get_vision_features(self, pixel_values_videos):
        pixels = pixel_values_videos
        features = pixels.mean(dim=(2, 3, 4)).reshape(len(pixels), -1, 2).mean(dim=-1, keepdim=True)
        return features + features.mean(dim=1, keepdim=True)

class WorldTests(unittest.TestCase):
    def test_context_ablation_shares_full_clip_shifted_targets(self):
        encoder = LeakyEncoder()
        pixels = torch.arange(2 * 3 * 8).float().reshape(6, 8, 1, 1, 1)
        full = merge_views(encoder.get_vision_features(pixels), 2, 3, 4)
        for mode, lengths in [('legacy', [8]), ('causal_prefix', [8, 2, 4, 6])]:
            with self.subTest(mode=mode), patch.object(
                encoder, 'get_vision_features', wraps=encoder.get_vision_features
            ) as encode:
                context, target = world_states_from_pixels(encoder, pixels, 2, 3, mode)
                self.assertEqual([c.kwargs['pixel_values_videos'].shape[1] for c in encode.call_args_list], lengths)
                torch.testing.assert_close(target, full[:, 1:])
                if mode == 'legacy':
                    torch.testing.assert_close(context, full[:, :-1])

    def test_merge_keeps_batch_and_view_identity(self):
        encoded = torch.stack([torch.full((4, 2), 10*batch + view) for batch in range(2) for view in range(3)])
        merged = merge_views(encoded, 2, 3, 2)
        torch.testing.assert_close(merged[1, 0], torch.tensor([10, 10, 11, 11, 12, 12]))

    def test_causal_future_blind_and_past_sensitive(self):
        pixels = torch.arange(8).float().reshape(1, 8, 1, 1, 1).repeat(6, 1, 3, 2, 2)
        changed = pixels.clone()
        changed[:, -2:] += 100
        encoder = LeakyEncoder()
        original, _ = world_states_from_pixels(encoder, pixels, 2, 3, 'causal_prefix')
        causal, _ = world_states_from_pixels(encoder, changed, 2, 3, 'causal_prefix')
        torch.testing.assert_close(original, causal, rtol=0, atol=0)
        legacy, _ = world_states_from_pixels(encoder, pixels, 2, 3, 'legacy')
        legacy_changed, _ = world_states_from_pixels(encoder, changed, 2, 3, 'legacy')
        self.assertGreater((legacy - legacy_changed).abs().max().item(), 0)
        changed = pixels.clone()
        changed[:, :2] += 50
        past_changed, _ = world_states_from_pixels(encoder, changed, 2, 3, 'causal_prefix')
        self.assertGreater((original - past_changed).abs().max().item(), 0)

    def test_incomplete_tubelet_rejected(self):
        with self.assertRaises(ValueError):
            world_states_from_pixels(LeakyEncoder(), torch.zeros(1, 7, 3, 2, 2), 1, 1, 'causal_prefix')

    def test_real_tiny_vjepa_prefix_invariance(self):
        from transformers import VJEPA2Config, VJEPA2Model
        config = VJEPA2Config(crop_size=32, patch_size=16, frames_per_clip=8,
            tubelet_size=2, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
            mlp_ratio=2, pred_hidden_size=32, pred_num_attention_heads=2,
            pred_num_hidden_layers=1, pred_num_heads=2, pred_mlp_ratio=2)
        encoder = VJEPA2Model(config).eval()
        torch.manual_seed(3)
        pixels = torch.rand(1, 8, 3, 32, 32)
        changed = pixels.clone()
        changed[:, -2:] = torch.rand_like(changed[:, -2:])
        context, _ = world_states_from_pixels(encoder, pixels, 1, 1, 'causal_prefix')
        context_changed, _ = world_states_from_pixels(encoder, changed, 1, 1, 'causal_prefix')
        torch.testing.assert_close(context, context_changed, rtol=0, atol=0)
        legacy, _ = world_states_from_pixels(encoder, pixels, 1, 1, 'legacy')
        legacy_changed, _ = world_states_from_pixels(encoder, changed, 1, 1, 'legacy')
        self.assertGreater((legacy - legacy_changed).abs().max().item(), 1e-8)

if __name__ == '__main__':
    unittest.main()
