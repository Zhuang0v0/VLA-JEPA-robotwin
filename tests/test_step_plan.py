"""Exercise the real optimizer loop on CPU with synthetic episodes and small stand-ins."""
import contextlib
import io
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf
import torch
from torch import nn

import test_tail_padding_data as synthetic
from robotwin_adapt import train
from robotwin_adapt.runtime import ROOT, make_model_config
from robotwin_adapt.step_plan import resolve_settings
from h50_policy_runtime import H50Policy


def plan(*overrides):
    output = io.StringIO()
    with patch('sys.argv', ['train', '--print-plan', *overrides]), \
            patch.dict(os.environ, {'CAUSAL_FAST_INPUTS': '1'}), \
            patch.object(train, 'Accelerator', side_effect=AssertionError), \
            contextlib.redirect_stdout(output):
        train.main()
    return json.loads(output.getvalue())


class PlanTests(unittest.TestCase):
    def test_default_and_custom_steps_keep_the_model(self):
        default = plan()
        self.assertTrue(default['fast_inputs'])
        baseline = default['settings']
        self.assertEqual((baseline['max_steps'], baseline['schedule_total_steps']), (60000, 60000))
        self.assertEqual((baseline['batch_size'], baseline['expected_effective_batch']), (16, 128))
        self.assertEqual((baseline['world_context'], baseline['wm_loss_weight']), ('legacy', 0.1))
        self.assertEqual((baseline['action_horizon'], baseline['execute_steps']), (50, 32))
        self.assertEqual(plan('--max-steps', '60000'), default)
        for n in (1, 29999, 90001, 120000):
            result = plan('--max-steps', str(n))
            settings = result['settings']
            self.assertEqual(settings['max_steps'], n)
            self.assertEqual(settings['schedule_total_steps'], n)
            self.assertTrue(result['final_snapshot'].endswith(f'step-{n}.pt'))
            self.assertNotEqual(settings['output'], baseline['output'])
            self.assertEqual(make_model_config(OmegaConf.create(settings)),
                             make_model_config(OmegaConf.create(baseline)))
            self.assertEqual(settings, dict(baseline, output=settings['output'],
                                            max_steps=n, schedule_total_steps=n))

    def test_yaml_only_and_archived_config(self):
        cfg = OmegaConf.load(ROOT / 'configs/legacy.yaml')
        cfg.max_steps = 70001
        self.assertEqual(cfg.schedule_total_steps, 70001)
        cfg.schedule_total_steps = 60000
        args = SimpleNamespace(max_steps=90000, schedule_total_steps=None, output=None,
                               benchmark_updates=0, preflight_only=False)
        self.assertEqual(resolve_settings(cfg, args).schedule_total_steps, 90000)
        cfg.max_steps = True
        args.max_steps = None
        with self.assertRaises(ValueError):
            resolve_settings(cfg, args)

    def test_invalid_steps_and_isolated_outputs(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for args in [('--max-steps', '0'), ('--max-steps', '-1'), ('--max-steps', '1.5'),
                         ('--max-steps', '100', '--schedule-total-steps', '99')]:
                with self.assertRaises(SystemExit):
                    plan(*args)
        for args, suffix in [(('--preflight-only',), '-preflight'), (('--benchmark-updates','5'), '-benchmark')]:
            result = plan(*args, '--output', 'trial')
            self.assertEqual(result['settings']['output'], 'trial' + suffix)
            self.assertIsNone(result['final_snapshot'])


class Tiny(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.qwen_vl_interface = nn.Module()
        self.qwen_vl_interface.model = nn.Linear(1, 1)
        self.qwen_vl_interface.model.config = SimpleNamespace(use_cache=True)
        self.action_model = nn.Module()
        self.action_model.position_embedding = nn.Embedding(2, 1)
        self.vj_encoder = nn.Linear(1, 1)
        self.vj_predictor = nn.Linear(1, 1)

    def forward(self, examples):
        x = self.qwen_vl_interface.model(torch.ones(1, 1))
        target = float(examples[0]['action'][0, 0])
        return {'action_loss': (x + self.action_model.position_embedding.weight - target).square().mean(),
                'wm_loss': self.vj_predictor(x).abs().mean() * 0.1}


class LoopTests(unittest.TestCase):
    def test_final_snapshot_at_non_interval_and_strict_eval_reload(self):
        f = synthetic.TailPaddingTests()
        f.setUp()
        self.addCleanup(f.tearDown)
        f.episode(4)
        cfg = OmegaConf.load(ROOT / 'configs/legacy.yaml')
        cfg.manifest = str(f.manifest)
        cfg.expected_train_tasks = cfg.expected_world_size = cfg.batch_size = cfg.expected_effective_batch = 1
        cfg.num_workers = 0
        cfg.gradient_checkpointing = False
        cfg.save_every = 3
        cfg.pretrained_checkpoint = str(f.folder/'init.pt')
        torch.save(Tiny(make_model_config(cfg)).state_dict(), cfg.pretrained_checkpoint)
        config = f.folder/'test.yaml'
        OmegaConf.save(cfg, config)
        accel = SimpleNamespace(device=torch.device('cuda:0'), is_main_process=True, num_processes=1,
            process_index=0, local_process_index=0, wait_for_everyone=lambda: None,
            prepare=lambda *args: args, accumulate=lambda m: contextlib.nullcontext(),
            backward=lambda t: t.backward(), sync_gradients=True, optimizer_step_was_skipped=False,
            clip_grad_norm_=torch.nn.utils.clip_grad_norm_, reduce=lambda x, reduction: x,
            get_state_dict=lambda m: m.state_dict())
        def run(name, n, *extra):
            out = f.folder/name
            argv = ['train', '--config', str(config), '--max-steps', str(n), '--output', str(out), *extra]
            with patch('sys.argv', argv), patch.dict(os.environ, {'CAUSAL_FAST_INPUTS':'0'}), \
                    patch.object(train, 'Accelerator', return_value=accel), \
                    patch.object(train, 'select_cuda_device'), patch.object(train, 'build_model', Tiny), \
                    patch.object(torch.cuda, 'current_device', return_value=0), \
                    patch.object(torch.cuda, 'get_device_properties', return_value=SimpleNamespace(uuid='test')), \
                    contextlib.redirect_stdout(io.StringIO()):
                train.main()
            metrics = [json.loads(row) for row in (out/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual([m['step'] for m in metrics], list(range(1, n+1)))
            self.assertEqual(OmegaConf.load(out/'settings.yaml').max_steps, n)
            return out, metrics

        out, metrics = run('custom', 5)
        self.assertEqual({p.name for p in out.glob('*.pt')}, {'step-3.pt', 'step-5.pt'})
        for step, row in enumerate(metrics):
            factor = (step+1)/1000 * (0.1 + 0.45*(1+math.cos(math.pi*(step/5))))
            self.assertEqual(row['lr_new'], 1e-4 * factor)
            self.assertEqual(row['lr_loaded'], 0)
        prefix, early = run('prefix', 3, '--schedule-total-steps', '5')
        self.assertEqual([r['lr_new'] for r in early], [r['lr_new'] for r in metrics[:3]])
        for folder in (out, prefix):
            with patch('robotwin_adapt.runtime.build_model', Tiny), patch.object(torch.cuda, 'set_device'):
                loaded = H50Policy(folder, folder/'step-3.pt', device='cpu')
                self.assertTrue(loaded.load_receipt['strict_load'])
                self.assertTrue(loaded.load_receipt['saved_floating_dtypes_preserved'])
                self.assertFalse(loaded.model.training)
        for key, tensor in torch.load(prefix/'step-3.pt', weights_only=True).items():
            self.assertTrue(torch.equal(tensor, torch.load(out/'step-3.pt', weights_only=True)[key]), key)
        with patch('robotwin_adapt.runtime.build_model', Tiny), patch.object(torch.cuda, 'set_device'):
            final = H50Policy(out, out/'step-5.pt', device='cpu')
        self.assertEqual(final.load_receipt['predicted_horizon'], 50)
        self.assertEqual(final.model.config, loaded.model.config)
        with self.assertRaises(FileExistsError):
            run('custom', 5)
