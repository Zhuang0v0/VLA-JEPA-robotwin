"""CPU contracts for the independent human-conditioned training entry point."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robotwin_adapt.human_train import (check_source_config, experiment_paths,
    compact_human_input_audit, file_sha256, human_condition_config, prepare_inputs,
    record_human_input_audit, strict_model_load, validate_settings)

try:
    import torch
except ImportError:
    torch = None


def settings_for(folder):
    folder = Path(folder)
    source = folder / 'robot_baseline'
    return dict(human_mode='native_video', human_fps=12, action_horizon=50,
        execute_steps=32, video_frames=8, world_action_token_count=28,
        world_context='causal_prefix', wm_loss_weight=0.1, tail_padding='repeat_last',
        padding_supervision='repeat_last_hold_target', trainable_parameter_dtype='float32',
        manifest=str(folder / 'manifest.json'), human_pairs=str(folder / 'pairs.jsonl'),
        human_root=str(folder / 'humans'), source_run=str(source),
        source_checkpoint=str(source / 'step-45000.pt'), source_checkpoint_sha256='0' * 64,
        experiment_root=str(folder / 'human_experiments'),
        output=str(folder / 'human_experiments' / 'trial'), qwen_path='qwen', vjepa_path='vjepa',
        human_max_input_tokens=32768, human_cache_size=2, batch_size=1,
        gradient_accumulation_steps=1, max_steps=2, save_every=1, expected_train_tasks=1,
        learning_rate=1e-5, max_grad_norm=1.0)


def source_config():
    return dict(framework=dict(action_model=dict(action_horizon=50, action_dim=16, state_dim=16),
        vj2_model=dict(num_frames=8, num_views=3, context_mode='causal_prefix', loss_weight=0.1)))


class HumanTrainingContractTests(unittest.TestCase):
    def test_fixed_baseline_and_budget_are_explicit(self):
        settings = settings_for('unused')
        recipe = validate_settings(settings)
        self.assertEqual((recipe['predicted_action_horizon'], recipe['execute_steps']), (50, 32))
        human = human_condition_config(settings)
        self.assertEqual((human['mode'], human['fps'], human['max_input_tokens']), ('native_video', 12, 32768))
        self.assertIsNone(human['max_frames'])

    def test_rejects_partial_transfer_frame_truncation_and_changed_baseline(self):
        for key, value in [('initialization', 'partial'), ('warmstart_model', '/old/model.pt'),
                           ('pretrained_checkpoint', '/pretrain.pt'), ('human_fps', 8),
                           ('human_fps', True), ('human_max_frames', 16),
                           ('execute_steps', 16), ('video_frames', 16), ('wm_loss_weight', 1.0),
                           ('trainable_parameter_dtype', 'model'), ('schedule_step_offset', 45000),
                           ('human_max_input_tokens', 0), ('source_checkpoint_sha256', 'unbound'),
                           ('learning_rate', float('nan'))]:
            with self.subTest(key=key, value=value):
                settings = settings_for('unused')
                settings[key] = value
                with self.assertRaises(ValueError):
                    validate_settings(settings)

    def test_output_must_be_new_and_independent(self):
        with tempfile.TemporaryDirectory() as name:
            settings = settings_for(name)
            experiment_paths(settings)
            settings['output'] = settings['experiment_root']
            with self.assertRaisesRegex(ValueError, 'child'):
                experiment_paths(settings)
            settings = settings_for(name)
            settings['experiment_root'] = str(Path(name))
            with self.assertRaisesRegex(ValueError, 'overlap'):
                experiment_paths(settings)
            settings = settings_for(name)
            Path(settings['output']).mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                experiment_paths(settings)

    def test_source_recipe_must_match_and_be_robot_only(self):
        check_source_config(source_config())
        config = source_config()
        config['framework']['action_model']['action_horizon'] = 7
        with self.assertRaisesRegex(ValueError, 'action_horizon'):
            check_source_config(config)
        config = source_config()
        config['framework']['human_condition'] = {'mode': 'native_video'}
        with self.assertRaisesRegex(ValueError, 'robot-only'):
            check_source_config(config)

    def test_cpu_preflight_binds_existing_statistics_pairs_and_checkpoint(self):
        import builtins
        import numpy as np
        from robotwin_adapt.data import CAMERAS, fit_statistics
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            settings = settings_for(folder)
            source = Path(settings['source_run'])
            source.mkdir()
            state = np.zeros((3, 16), np.float32)
            state[:, 6] = state[:, 14] = 1
            np.savez(folder / 'episode.npz', state=state, action=state,
                timestamp=np.arange(3) / 50,
                **{camera: np.zeros((3, 2, 2, 3), np.uint8) for camera in CAMERAS})
            manifest = dict(contract=dict(state='eef_absolute_xyzw_16', action='eef_absolute_xyzw_16',
                alignment='obs_t_before_action_t', alignment_verified=True, color='RGB', fps=50),
                episodes=[dict(task='click_bell', episode_id=0, path='episode.npz', instruction='click')])
            Path(settings['manifest']).write_text(json.dumps(manifest))
            stats = fit_statistics(settings['manifest'], 8, 50, 1, tail_padding='repeat_last')
            (source / 'statistics.json').write_text(json.dumps(stats))
            (source / 'model_config.json').write_text(json.dumps(source_config()))
            Path(settings['source_checkpoint']).write_bytes(b'fixed baseline model bytes')
            settings['source_checkpoint_sha256'] = file_sha256(settings['source_checkpoint'])
            Path(settings['human_pairs']).write_text('{"paired": true}\n')
            report_path = folder / 'robot_preflight.json'
            report_path.write_text(json.dumps(dict(manifest_sha256=file_sha256(settings['manifest']),
                windows=3, statistics=stats, episodes=[dict(task='click_bell', episode_id=0, rows=3)])))
            class FakeStore:
                sampling_version = 'test_full_video_12fps'
                def __init__(self, manifest, root, fps, cache_size):
                    self.fps = fps
                def validate_coverage(self, episodes):
                    if len(episodes) != 1 or episodes[0]['task'] != 'click_bell':
                        raise ValueError('bad join')
                    return dict(episodes=1, pairs=1, unique_human_videos=1, sampling_fps=self.fps)
            fake = ModuleType('robotwin_adapt.human_demo')
            fake.HumanDemoStore = FakeStore
            original_import = builtins.__import__
            def cpu_import(name, *args, **kwargs):
                if name.split('.')[0] in ('torch', 'accelerate'):
                    raise AssertionError('CPU preflight imported GPU training libraries')
                return original_import(name, *args, **kwargs)
            with patch.dict(sys.modules, {'robotwin_adapt.human_demo': fake}), patch('builtins.__import__', cpu_import):
                cached, lengths, store, report = prepare_inputs(settings, report_path)
            self.assertEqual(cached['statistics'], stats)
            self.assertEqual(lengths, {('click_bell', 0): 3})
            self.assertEqual(report['pair_coverage']['pairs'], 1)
            self.assertFalse(report['model_loaded'])
            self.assertFalse(report['video_decoding_checked'])
            self.assertFalse(report['input_token_budget_checked'])
            self.assertFalse(Path(settings['output']).exists())
            (source / 'statistics.json').write_text('{}')
            with patch.dict(sys.modules, {'robotwin_adapt.human_demo': fake}):
                with self.assertRaisesRegex(ValueError, 'normalization'):
                    prepare_inputs(settings, report_path)


class HumanMicrobatchAuditTests(unittest.TestCase):
    def inputs(self):
        import numpy as np
        demo = dict(human_id='human-reference', sampling_version='pts-12hz-v1',
                    frames=np.zeros((3, 32, 32, 3), dtype=np.uint8),
                    source_frame_count=8, source_fps=30.0, sampling_fps=12.0,
                    timestamps=np.array([0.0, 0.1, 0.2]))
        row = dict(human_id=demo['human_id'], source_frame_count=8, source_fps=30.0,
                   sampling_fps=12.0, sampled_frames=3, processor_frames=4,
                   temporal_padding_frames=1, input_tokens=117, video_visual_tokens=32,
                   robot_image_visual_tokens=48, timestamps=demo['timestamps'],
                   frame_indices=np.array([0, 3, 6]), qwen_time_token_seconds=np.array([0.05, 0.2]))
        return dict(schema_version=1, examples=[row], padded_input_tokens=117,
                    max_input_tokens=32768), [dict(human_demo=demo)]

    def test_compact_audit_is_json_serializable_and_omits_large_arrays(self):
        import numpy as np
        audit, examples = self.inputs()
        audit['examples'][0]['sampled_frames'] = np.int64(3)
        summary = compact_human_input_audit(audit, examples)
        encoded = json.dumps(summary, allow_nan=False)
        self.assertNotIn('timestamps', encoded)
        self.assertNotIn('frame_indices', encoded)
        self.assertNotIn('qwen_time_token_seconds', encoded)
        self.assertNotIn('"frames"', encoded)
        self.assertEqual(summary['examples'][0]['sampling_version'], 'pts-12hz-v1')
        self.assertEqual(summary['examples'][0]['processor_frames'], 4)
        self.assertEqual(summary['examples'][0]['input_tokens'], 117)

    def test_each_microbatch_appends_an_independent_record_with_accumulation_position(self):
        audit, examples = self.inputs()
        with tempfile.TemporaryDirectory() as name:
            for index in (1, 2):
                record_human_input_audit(name, audit, examples, rank=2, epoch=0,
                    target_update_step=1, microbatch_index=index, microbatch_in_update=index)
            records = [json.loads(line) for line in (Path(name) / 'human-inputs-rank2.jsonl').read_text().splitlines()]
        self.assertEqual([row['microbatch_index'] for row in records], [1, 2])
        self.assertEqual([row['microbatch_in_update'] for row in records], [1, 2])
        self.assertEqual([row['target_update_step'] for row in records], [1, 1])
        self.assertTrue(all(row['human_input']['batch_size'] == 1 for row in records))

    def test_missing_stale_identity_and_inconsistent_counts_are_rejected(self):
        audit, examples = self.inputs()
        for mutation in ('missing', 'cardinality', 'identity', 'frames', 'padding', 'budget', 'tokens', 'fps', 'version'):
            with self.subTest(mutation=mutation):
                changed = copy.deepcopy(audit)
                changed_examples = copy.deepcopy(examples)
                if mutation == 'missing':
                    changed = None
                elif mutation == 'cardinality':
                    changed['examples'] = []
                elif mutation == 'identity':
                    changed['examples'][0]['human_id'] = 'previous-microbatch-reference'
                elif mutation == 'frames':
                    changed['examples'][0]['sampled_frames'] = 2
                elif mutation == 'padding':
                    changed['examples'][0]['temporal_padding_frames'] = 2
                elif mutation == 'budget':
                    changed['max_input_tokens'] = 116
                elif mutation == 'tokens':
                    changed['examples'][0]['input_tokens'] = 118
                elif mutation == 'fps':
                    changed['examples'][0]['sampling_fps'] = float('nan')
                else:
                    changed_examples[0]['human_demo'].pop('sampling_version')
                with self.assertRaises(ValueError):
                    compact_human_input_audit(changed, changed_examples)

    def test_invalid_audit_does_not_append_a_partial_or_misleading_record(self):
        audit, examples = self.inputs()
        with tempfile.TemporaryDirectory() as name:
            record_human_input_audit(name, audit, examples, rank=0, epoch=0,
                target_update_step=1, microbatch_index=1, microbatch_in_update=1)
            path = Path(name) / 'human-inputs-rank0.jsonl'
            before = path.read_text()
            with self.assertRaises(ValueError):
                record_human_input_audit(name, None, examples, rank=0, epoch=0,
                    target_update_step=1, microbatch_index=2, microbatch_in_update=2)
            self.assertEqual(path.read_text(), before)


@unittest.skipIf(torch is None, 'CPU PyTorch is required for real strict checkpoint tests')
class StrictHumanInitializationTests(unittest.TestCase):
    def model(self):
        model = torch.nn.Module()
        model.action_model = torch.nn.Linear(2, 2)
        model.vj_predictor = torch.nn.Linear(2, 2)
        model.vj_encoder = torch.nn.Linear(2, 2).requires_grad_(False)
        return model

    def test_every_head_and_frozen_encoder_load_and_optimizer_starts_fresh(self):
        from robotwin_adapt.precision import prepare_training_precision
        with tempfile.TemporaryDirectory() as name:
            source = self.model()
            path = Path(name) / 'model.pt'
            torch.save(source.state_dict(), path)
            target = self.model().bfloat16()
            # Frozen teacher retains its source storage dtype; trainables are promoted before load.
            target.vj_encoder.float()
            prepare_training_precision(target, 'float32')
            report = strict_model_load(target, path, file_sha256(path))
            for key, value in target.state_dict().items():
                self.assertTrue(torch.equal(value, source.state_dict()[key]), key)
            self.assertEqual(report['loaded_keys'], len(source.state_dict()))
            self.assertEqual(report['reset_keys'], [])
            self.assertFalse(report['optimizer_restored'])
            self.assertFalse(report['full_resume'])
            optimizer = torch.optim.AdamW([p for p in target.parameters() if p.requires_grad], lr=1e-5)
            self.assertEqual(len(optimizer.state), 0)

    def test_missing_unexpected_shape_dtype_and_nonfinite_are_rejected_before_mutation(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'model.pt'
            for kind in ('missing', 'unexpected', 'shape', 'dtype', 'nan'):
                with self.subTest(kind=kind):
                    target = self.model()
                    before = copy.deepcopy(target.state_dict())
                    state = copy.deepcopy(before)
                    key = 'action_model.weight'
                    if kind == 'missing':
                        del state[key]
                    elif kind == 'unexpected':
                        state['not_a_model_key'] = torch.zeros(1)
                    elif kind == 'shape':
                        state[key] = torch.zeros(3, 3)
                    elif kind == 'dtype':
                        state[key] = state[key].bfloat16()
                    else:
                        state[key][0, 0] = float('nan')
                    torch.save(state, path)
                    with self.assertRaises(ValueError):
                        strict_model_load(target, path, file_sha256(path))
                    for name, value in target.state_dict().items():
                        self.assertTrue(torch.equal(value, before[name]), name)

    def test_checkpoint_hash_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / 'model.pt'
            torch.save(self.model().state_dict(), path)
            with self.assertRaisesRegex(ValueError, 'SHA256'):
                strict_model_load(self.model(), path, '0' * 64)


if __name__ == '__main__':
    unittest.main()
