"""EMA routing, strict checkpoint migration, and a tiny real V-JEPA2 training step."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from robotwin_adapt.human_train import file_sha256, strict_model_load, validate_settings
from robotwin_adapt.checkpoint import save_model_snapshot
from robotwin_adapt.world_model import EMAVisionTarget, encode_world_states, world_prediction_loss


class WorldEMATests(unittest.TestCase):
    def test_experiment_uses_full_clip_with_optional_prefixes(self):
        configs = Path(__file__).resolve().parents[1] / 'configs'
        baseline = json.loads((configs / 'human_native_12fps_joint_30k.json').read_text())
        ema = json.loads((configs / 'human_native_12fps_joint_ema_30k.json').read_text())
        self.assertEqual(validate_settings(ema)['world_context'], 'full_clip')
        prefix = json.loads((configs / 'human_native_12fps_joint_ema_prefix_30k.json').read_text())
        self.assertEqual(validate_settings(prefix)['world_context'], 'causal_prefix')
        self.assertNotEqual(prefix['output'], ema['output'])
        self.assertEqual({k for k in ema.keys() | prefix.keys() if ema.get(k) != prefix.get(k)},
                         {'world_context', 'experiment_root', 'output'})
        from omegaconf import OmegaConf
        from robotwin_adapt.runtime import make_model_config
        cfg = make_model_config(OmegaConf.create(ema))
        self.assertEqual(cfg.framework.vj2_model.context_mode, 'full_clip')
        self.assertEqual(cfg.framework.vj2_model.ema_momentum, ema['world_ema_momentum'])
        changed = {k for k in baseline.keys() | ema.keys() if baseline.get(k) != ema.get(k)}
        self.assertEqual(changed, {'world_context', 'world_ema_momentum', 'experiment_root', 'output'})
        self.assertEqual(ema['world_ema_momentum'], 0.999)
        for invalid in (True, -0.1, 1, float('nan')):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, 'world_ema_momentum'):
                validate_settings(dict(ema, world_ema_momentum=invalid))
        with self.assertRaisesRegex(ValueError, 'requires train_world_encoder_context'):
            validate_settings(dict(ema, train_world_encoder_context=False))

    def test_legacy_initialization_and_ema_checkpoint_roundtrip(self):
        def build(with_teacher):
            model = nn.Module()
            model.vj_encoder = nn.Module()
            model.vj_encoder.encoder = nn.Linear(2, 2)
            if with_teacher:
                model.world_ema_target = EMAVisionTarget(model.vj_encoder.encoder)
            return model

        with tempfile.TemporaryDirectory() as directory:
            old_path = Path(save_model_snapshot(build(False).state_dict(), directory, 1)['path'])
            model = build(True)
            report = strict_model_load(model, old_path, file_sha256(old_path))
            self.assertEqual(report['world_ema_initialized_from'], 'checkpoint_online_encoder')
            online = model.vj_encoder.encoder
            teacher = model.world_ema_target.encoder
            torch.testing.assert_close(online.weight, teacher.weight, rtol=0, atol=0)
            self.assertNotEqual(online.weight.data_ptr(), teacher.weight.data_ptr())
            with torch.no_grad():
                online.weight.add_(1)
            path = Path(save_model_snapshot(model.state_dict(), directory, 2)['path'])
            restored = build(True)
            report = strict_model_load(restored, path, file_sha256(path))
            self.assertEqual(report['world_ema_initialized_from'], 'checkpoint_teacher')
            for key, value in model.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[key], value, rtol=0, atol=0)
            incomplete = model.state_dict()
            del incomplete['world_ema_target.encoder.bias']
            bad = Path(save_model_snapshot(incomplete, directory, 3)['path'])
            with self.assertRaisesRegex(ValueError, 'Strict model keys differ'):
                strict_model_load(restored, bad, file_sha256(bad))

    def test_real_visual_trunk_routing_backward_and_momentum(self):
        from transformers import VJEPA2Config, VJEPA2Model

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.manual_seed(7)
        cfg = VJEPA2Config(crop_size=32, patch_size=16, frames_per_clip=8, hidden_size=96,
                           num_attention_heads=2, num_hidden_layers=1, pred_hidden_size=96,
                           pred_num_attention_heads=2, pred_num_hidden_layers=1, mlp_ratio=2)
        online = VJEPA2Model(cfg).to(device)
        teacher = EMAVisionTarget(online.encoder)
        nn.ModuleList([online, teacher]).train()
        self.assertFalse(any(m.training for m in teacher.modules()))
        self.assertTrue(all(not p.requires_grad for p in teacher.parameters()))
        optimizer = torch.optim.AdamW(online.encoder.parameters(), lr=0.01)
        pixels = torch.randn(3, 8, 3, 32, 32, device=device, requires_grad=True)

        def states(target):
            return encode_world_states(online, None, None, 3, 'causal_prefix', train_context=True,
                                       prepared_pixels=pixels, target_encoder=target)

        calls = []
        def record_call(module, args, kwargs):
            calls.append((module is teacher.encoder, kwargs['pixel_values_videos'].shape[1],
                          torch.is_grad_enabled()))

        with torch.no_grad():
            _, expected = states(None)
        with online.encoder.register_forward_pre_hook(record_call, with_kwargs=True), \
             teacher.encoder.register_forward_pre_hook(record_call, with_kwargs=True):
            context, target = states(teacher)
        self.assertEqual(calls, [(True, 8, False), (False, 2, True), (False, 4, True), (False, 6, True)])
        torch.testing.assert_close(target, expected)
        self.assertFalse(target.requires_grad)
        before = {k: v.clone() for k, v in teacher.encoder.named_parameters()}
        world_prediction_loss(context, target).backward()
        self.assertGreater(pixels.grad[:, :6].abs().sum().item(), 0)
        self.assertEqual(pixels.grad[:, 6:].count_nonzero().item(), 0)
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        optimizer.step()
        with torch.no_grad():
            _, still_old = states(teacher)
        torch.testing.assert_close(still_old, target, rtol=0, atol=0)
        teacher.update(online.encoder, 0.999)
        online_params = dict(online.encoder.named_parameters())
        for name, value in teacher.encoder.named_parameters():
            torch.testing.assert_close(value, before[name].lerp(online_params[name].detach(), 0.001),
                                       rtol=0, atol=0)
        with torch.no_grad():
            _, after = states(teacher)
        self.assertFalse(torch.equal(after, target))

    def test_full_clip_uses_online_abc_and_separate_teacher_bcd(self):
        from transformers import VJEPA2Config, VJEPA2Model

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch.manual_seed(17)
        cfg = VJEPA2Config(crop_size=32, patch_size=16, frames_per_clip=8, hidden_size=96,
                           num_attention_heads=2, num_hidden_layers=1, pred_hidden_size=96,
                           pred_num_attention_heads=2, pred_num_hidden_layers=1)
        online = VJEPA2Model(cfg).to(device).eval()
        teacher = EMAVisionTarget(online.encoder)
        # Distinct teacher outputs catch accidental reuse of either set of weights.
        with torch.no_grad():
            teacher.encoder.layernorm.bias.add_(1.0)
        pixels = torch.randn(3, 8, 3, 32, 32, device=device, requires_grad=True)
        def reference(tokens):
            # Three camera features concatenated per patch, four two-frame groups.
            return torch.cat(tokens.chunk(3, dim=0), dim=-1).reshape(1, 4, -1, 3 * cfg.hidden_size)
        with torch.no_grad():
            abc = reference(online.get_vision_features(pixel_values_videos=pixels))[:, :3].flatten(1, 2)
            bcd = reference(teacher(pixels))[:, 1:].flatten(1, 2)
        calls = []
        def record(module, args, kwargs):
            calls.append((module is teacher.encoder, kwargs['pixel_values_videos'].shape[1], torch.is_grad_enabled()))
        with online.encoder.register_forward_pre_hook(record, with_kwargs=True), \
             teacher.encoder.register_forward_pre_hook(record, with_kwargs=True):
            context, target = encode_world_states(online, None, None, 3, 'full_clip',
                prepared_pixels=pixels, train_context=True, target_encoder=teacher)
        self.assertEqual(calls, [(True, 8, False), (False, 8, True)])
        torch.testing.assert_close(context, abc)
        torch.testing.assert_close(target, bcd)
        self.assertFalse(target.requires_grad)
        world_prediction_loss(context, target).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in online.encoder.parameters()))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(), 'The joint training loop requires CUDA')
    def test_trainer_updates_teacher_once_per_completed_step(self):
        from accelerate.optimizer import AcceleratedOptimizer
        from robotwin_adapt import human_train

        class TinyPolicy(nn.Module):
            def __init__(self, teacher=False):
                super().__init__()
                self.vj_encoder = nn.Module()
                self.vj_encoder.encoder = nn.Linear(1, 1, bias=False)
                self.world_ema_target = EMAVisionTarget(self.vj_encoder.encoder) if teacher else None
                self.qwen_vl_interface = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace()))

            def forward(self, examples):
                loss = self.vj_encoder.encoder.weight.sum()
                return {'action_loss': 0 * loss, 'wm_loss': loss}

        # Inject one skipped synchronized update between two successful ones.
        step = AcceleratedOptimizer.step
        sync_attempts = []
        teacher_at_forward = []
        def sometimes_skip(opt, *args, **kwargs):
            if opt.gradient_state.sync_gradients:
                sync_attempts.append(True)
                opt._is_overflow = len(sync_attempts) == 2
                if opt._is_overflow:
                    return
            return step(opt, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source'
            source.mkdir()
            model = TinyPolicy()
            initial = model.vj_encoder.encoder.weight.detach().clone()
            checkpoint = Path(save_model_snapshot(model.state_dict(), source, 1)['path'])
            online_model = TinyPolicy(teacher=True)
            online_model.register_forward_pre_hook(lambda m, args: teacher_at_forward.append(
                m.world_ema_target.encoder.weight.detach().cpu().clone()))
            output = root / 'experiment' / 'run'
            cfg_path = Path(__file__).resolve().parents[1] / 'configs/human_native_12fps_joint_ema_30k.json'
            settings = json.loads(cfg_path.read_text())
            settings.update(source_run=str(source), source_checkpoint=str(checkpoint),
                source_checkpoint_sha256=file_sha256(checkpoint), experiment_root=str(output.parent),
                output=str(output), batch_size=1, gradient_accumulation_steps=2, fixed_gradient_accumulation_steps=2,
                expected_world_size=1, expected_effective_batch=2, max_steps=2, save_every=1,
                keep_recent_checkpoints=2, num_workers=0, human_preprocess_in_workers=False,
                optimize_training_host=False, task_sampling='window_uniform', gradient_checkpointing=False,
                world_activation_checkpointing=False, warmup_steps=0, learning_rate=0.05)
            with patch('robotwin_adapt.runtime.build_model', return_value=online_model), \
                 patch('robotwin_adapt.data.EpisodeDataset', return_value=[{'sample': 0}] * 6), \
                 patch('robotwin_adapt.training_options.window_coverage', return_value={}), \
                 patch.object(human_train, 'record_human_input_audit'), \
                 patch.object(AcceleratedOptimizer, 'step', sometimes_skip):
                human_train.train(settings, {'statistics': {}}, {}, None,
                                  {'human_pairs_sha256': 'test', 'human_sampling_version': 'test'})
            self.assertEqual(len(sync_attempts), 3)
            self.assertEqual(len(teacher_at_forward), 6)
            expected = initial
            for n in (1, 2):
                state = torch.load(output / f'step-{n}.pt', map_location='cpu', weights_only=True)
                expected = expected.lerp(state['vj_encoder.encoder.weight'], 0.001)
                teacher = state['world_ema_target.encoder.weight']
                torch.testing.assert_close(teacher, expected)
                if n == 1:
                    for observed in teacher_at_forward[2:]:
                        torch.testing.assert_close(observed, teacher, rtol=0, atol=0)
            for observed in teacher_at_forward[:2]:
                torch.testing.assert_close(observed, initial, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
