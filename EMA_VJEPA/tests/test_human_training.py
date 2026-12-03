"""CPU contracts for the independent human-conditioned training entry point."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robotwin_adapt.human_train import (check_source_config, experiment_paths,
    compact_human_input_audit, file_sha256, human_condition_config, prepare_inputs,
    make_validation_selection, measure_fixed_validation, prepare_validation,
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
    def test_qwen_checkpoint_scope(self):
        settings = settings_for('unused')
        for scope in ('all', 'vision'):
            validate_settings(dict(settings, qwen_checkpoint_scope=scope))
        with self.assertRaisesRegex(ValueError, 'qwen_checkpoint_scope'):
            validate_settings(dict(settings, qwen_checkpoint_scope='visual_only'))

    def test_ddp_bucket_view_requires_a_boolean(self):
        settings = settings_for('unused')
        for value in (False, True):
            validate_settings(dict(settings, ddp_gradient_as_bucket_view=value))
        for value in (0, None, 'false'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'ddp_gradient_as_bucket_view'):
                validate_settings(dict(settings, ddp_gradient_as_bucket_view=value))

    def test_fixed_baseline_and_budget_are_explicit(self):
        settings = settings_for('unused')
        recipe = validate_settings(settings)
        self.assertEqual((recipe['predicted_action_horizon'], recipe['execute_steps']), (50, 32))
        human = human_condition_config(settings)
        self.assertEqual((human['mode'], human['fps'], human['max_input_tokens']), ('native_video', 12, 32768))
        self.assertIsNone(human['max_frames'])

    def test_video_pixel_budget_is_optional_and_survives_saved_model_config(self):
        settings = settings_for('unused')
        original = human_condition_config(settings)
        self.assertNotIn('video_max_pixels', original)
        self.assertNotIn('video_min_pixels', original)
        settings.update(human_video_max_pixels=6291456, human_video_min_pixels=4096)
        validate_settings(settings)
        config = {'framework': {'human_condition': human_condition_config(settings)}}
        restored = json.loads(json.dumps(config))['framework']['human_condition']
        self.assertEqual(restored['video_max_pixels'], 6291456)
        self.assertEqual(restored['video_min_pixels'], 4096)
        self.assertEqual(restored['fps'], 12)
        self.assertIsNone(restored['max_frames'])

    def test_invalid_video_pixel_budget_is_rejected(self):
        for change in (dict(human_video_max_pixels=0), dict(human_video_min_pixels=-1),
                       dict(human_video_max_pixels=True), dict(human_video_min_pixels=4096.0),
                       dict(human_video_max_pixels=6291456),
                       dict(human_video_min_pixels=8192, human_video_max_pixels=4096)):
            with self.subTest(change=change):
                settings = dict(settings_for('unused'), **change)
                with self.assertRaises(ValueError):
                    validate_settings(settings)
                with self.assertRaises(ValueError):
                    human_condition_config(settings)

    def test_fixed_accumulation_contract_rejects_five_instead_of_ten(self):
        settings = settings_for('unused')
        # Historical configurations remain free to declare another count.
        settings['gradient_accumulation_steps'] = 5
        validate_settings(settings)
        settings['fixed_gradient_accumulation_steps'] = 10
        with self.assertRaisesRegex(ValueError, 'must equal fixed_gradient_accumulation_steps'):
            validate_settings(settings)
        settings['gradient_accumulation_steps'] = 10
        validate_settings(settings)
        for value in (0, -1, True, 10.0):
            with self.subTest(value=value):
                changed = dict(settings, fixed_gradient_accumulation_steps=value)
                with self.assertRaisesRegex(ValueError, 'positive integer'):
                    validate_settings(changed)

    def test_runtime_factory_preserves_video_budget_for_saved_inference_config(self):
        import ast
        from types import SimpleNamespace
        # Execute the real factory with a tiny configuration tree instead of
        # importing model dependencies or downloading OmegaConf/model assets.
        node = next(node for node in ast.parse((ROOT / 'robotwin_adapt/runtime.py').read_text(encoding='utf-8')).body
                    if isinstance(node, ast.FunctionDef) and node.name == 'make_model_config')
        for use_pixels in (False, True):
            config = SimpleNamespace(framework=SimpleNamespace(qwenvl=SimpleNamespace(),
                vj2_model=SimpleNamespace(), action_model=SimpleNamespace()),
                trainer=SimpleNamespace(), datasets=SimpleNamespace(vla_data=SimpleNamespace()))
            namespace = {'ROOT': ROOT, 'OmegaConf': SimpleNamespace(load=lambda path: config)}
            exec(compile(ast.Module(body=[node], type_ignores=[]), 'runtime.py', 'exec'), namespace)
            values = settings_for('unused')
            if use_pixels:
                values.update(human_video_max_pixels=6291456, human_video_min_pixels=4096)
            result = namespace['make_model_config'](SimpleNamespace(**values))
            saved = json.loads(json.dumps(result.framework.human_condition))
            expected = human_condition_config(values)
            for field in ('video_max_pixels', 'video_min_pixels'):
                self.assertEqual(saved.get(field), expected.get(field))

    def test_validation_settings_require_a_separate_explicit_split(self):
        settings = settings_for('unused')
        settings['validation_every'] = 500
        with self.assertRaisesRegex(ValueError, 'validation_manifest'):
            validate_settings(settings)
        settings['validation_manifest'] = '/fixed/validation.json'
        validate_settings(settings)
        for key, value in (('validation_every', 0), ('validation_batch_size', True), ('validation_seed', -1)):
            bad = dict(settings, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_settings(bad)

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

    def pixel_audit(self, maximum=6291456):
        audit, examples = self.inputs()
        audit.update(video_max_pixels=maximum, video_min_pixels=4096,
                     video_resize_budget=dict(mode='explicit', min_pixels=4096, max_pixels=maximum,
                                              patch_size=14, merge_size=2, temporal_patch_size=2))
        audit['examples'][0].update(video_grid_thw=[2, 8, 8], video_pixel_volume=50176,
                                     budget_reference_pixels=37632)
        return audit, examples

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

    def test_configured_video_pixel_budget_is_checked_and_saved_in_microbatch_audit(self):
        audit, examples = self.pixel_audit()
        condition = dict(video_max_pixels=6291456, video_min_pixels=4096)
        with tempfile.TemporaryDirectory() as name:
            record_human_input_audit(name, audit, examples, rank=0, epoch=0,
                target_update_step=1, microbatch_index=1, microbatch_in_update=1,
                expected_human_condition=condition)
            summary = json.loads((Path(name) / 'human-inputs-rank0.jsonl').read_text())['human_input']
        self.assertEqual(summary['video_max_pixels'], 6291456)
        self.assertEqual(summary['video_min_pixels'], 4096)
        self.assertEqual(summary['examples'][0]['sampled_frames'], 3)
        self.assertEqual(summary['video_resize_budget']['mode'], 'explicit')
        self.assertEqual(summary['examples'][0]['video_grid_thw'], [2, 8, 8])
        self.assertEqual(summary['examples'][0]['video_pixel_volume'], 50176)
        self.assertEqual(summary['examples'][0]['budget_reference_pixels'], 37632)

    def test_odd_temporal_padding_can_exceed_nominal_video_cap_but_reference_cannot(self):
        audit, examples = self.pixel_audit(maximum=40000)
        expected = dict(video_max_pixels=40000, video_min_pixels=4096)
        summary = compact_human_input_audit(audit, examples, expected_human_condition=expected)
        self.assertGreater(summary['examples'][0]['video_pixel_volume'], expected['video_max_pixels'])
        self.assertLessEqual(summary['examples'][0]['budget_reference_pixels'], expected['video_max_pixels'])
        audit['video_max_pixels'] = audit['video_resize_budget']['max_pixels'] = 37000
        expected['video_max_pixels'] = 37000
        with self.assertRaisesRegex(ValueError, 'exceeds its video resize budget'):
            compact_human_input_audit(audit, examples, expected_human_condition=expected)

    def test_configured_video_grid_and_pixel_statistics_cannot_be_missing_or_inconsistent(self):
        expected = dict(video_max_pixels=6291456, video_min_pixels=4096)
        for mutation in ('missing_grid', 'missing_volume', 'wrong_reference', 'default_mode', 'nested_mismatch'):
            with self.subTest(mutation=mutation):
                audit, examples = self.pixel_audit()
                if mutation == 'missing_grid':
                    audit['examples'][0].pop('video_grid_thw')
                elif mutation == 'missing_volume':
                    audit['examples'][0].pop('video_pixel_volume')
                elif mutation == 'wrong_reference':
                    audit['examples'][0]['budget_reference_pixels'] += 1
                elif mutation == 'default_mode':
                    audit['video_resize_budget']['mode'] = 'processor_default'
                else:
                    audit['video_resize_budget']['max_pixels'] = 25165824
                with self.assertRaises(ValueError):
                    compact_human_input_audit(audit, examples, expected_human_condition=expected)

    def test_new_video_budget_cannot_use_missing_or_stale_worker_audit(self):
        audit, examples = self.inputs()
        expected = dict(video_max_pixels=6291456, video_min_pixels=4096)
        # Missing pixel fields remain legal for an unconfigured historical run.
        compact_human_input_audit(audit, examples)
        for actual in ({}, dict(video_max_pixels=25165824, video_min_pixels=4096),
                       dict(video_max_pixels=6291456),
                       dict(video_max_pixels=6291456, video_min_pixels=8192)):
            with self.subTest(actual=actual):
                changed = dict(audit, **actual)
                with self.assertRaisesRegex(ValueError, 'video budget'):
                    compact_human_input_audit(changed, examples, expected_human_condition=expected)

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


class FixedValidationSplitTests(unittest.TestCase):
    def build_split(self, folder):
        import numpy as np
        from robotwin_adapt.data import CAMERAS, EpisodeDataset, fit_statistics
        settings = settings_for(folder)
        settings['validation_manifest'] = str(folder / 'validation.json')
        Path(settings['source_run']).mkdir()
        contract = dict(state='eef_absolute_xyzw_16', action='eef_absolute_xyzw_16',
            alignment='obs_t_before_action_t', alignment_verified=True, color='RGB', fps=50)
        for episode_id, length, filename in ((0, 3, 'manifest.json'), (1, 4, 'validation.json')):
            state = np.zeros((length, 16), np.float32)
            state[:, 6] = state[:, 14] = 1
            video = np.zeros((length, 2, 2, 3), np.uint8)
            np.savez(folder / f'episode-{episode_id}.npz', state=state, action=state,
                     timestamp=np.arange(length) / 50, **{camera: video for camera in CAMERAS})
            (folder / filename).write_text(json.dumps(dict(contract=contract, episodes=[dict(
                task='click_bell', episode_id=episode_id, path=f'episode-{episode_id}.npz', instruction='click')])))
        statistics = fit_statistics(settings['manifest'], 8, 50, 1, tail_padding='repeat_last')
        val_statistics = copy.deepcopy(statistics)
        val_statistics.pop('padding_counts')
        dataset = EpisodeDataset(settings['validation_manifest'], val_statistics, 8, 50, 1, tail_padding='repeat_last')
        source = Path(settings['source_run']) / 'validation_selection.json'
        source.write_text(json.dumps(make_validation_selection(dataset)))
        class Store:
            def validate_coverage(self, episodes):
                return {'pairs': len(episodes)}
        return settings, statistics, Store(), source

    def test_reuses_train_statistics_and_exact_disjoint_baseline_anchors(self):
        with tempfile.TemporaryDirectory() as name:
            settings, statistics, store, source = self.build_split(Path(name))
            original = copy.deepcopy(statistics)
            dataset, selection, report = prepare_validation(settings, statistics, store)
            self.assertEqual(selection, json.loads(source.read_text()))
            self.assertEqual([row['start'] for row in selection], [0, 1, 3])
            self.assertEqual(report['selected_windows'], 3)
            self.assertEqual(report['pair_coverage'], {'pairs': 1})
            self.assertTrue(report['robot_train_split_disjoint'])
            self.assertEqual(dataset.statistics['action'], statistics['action'])
            self.assertEqual(statistics, original)

    def test_training_overlap_and_changed_frozen_selection_fail(self):
        with tempfile.TemporaryDirectory() as name:
            settings, statistics, store, source = self.build_split(Path(name))
            overlap = dict(settings, validation_manifest=settings['manifest'])
            with self.assertRaisesRegex(ValueError, 'overlap'):
                prepare_validation(overlap, statistics, store)
            changed = json.loads(source.read_text())
            changed[0]['start'] = 1
            source.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, 'frozen baseline'):
                prepare_validation(settings, statistics, store)


@unittest.skipUnless(torch is not None and importlib.util.find_spec('accelerate'), 'CPU PyTorch and Accelerate are required')
class CrossEpochAccumulationTests(unittest.TestCase):
    def test_partial_loader_epochs_do_not_shorten_optimizer_updates(self):
        script = '''
import torch
from accelerate import Accelerator
from robotwin_adapt.human_train import accumulation_plugin
accelerator = Accelerator(cpu=True, gradient_accumulation_plugin=accumulation_plugin({'gradient_accumulation_steps': 4}))
model = torch.nn.Linear(1, 1, bias=False)
with torch.no_grad(): model.weight.fill_(1)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
loader = torch.utils.data.DataLoader(torch.tensor([[1.], [2.], [3.]]), batch_size=1)
model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
updates = []
micro = 0
for epoch in range(3):
    for batch in loader:
        micro += 1
        with accelerator.accumulate(model):
            accelerator.backward(model(batch).sum())
            optimizer.step()
            optimizer.zero_grad()
        if accelerator.sync_gradients:
            updates.append(micro)
        if micro == 8: break
    if micro == 8: break
assert updates == [4, 8], updates
assert abs(accelerator.unwrap_model(model).weight.item() - 0.625) < 1e-6
'''
        result = subprocess.run([sys.executable, '-c', script], cwd=ROOT, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipIf(torch is None, 'CPU PyTorch is required for fixed validation RNG tests')
class FixedValidationMeasurementTests(unittest.TestCase):
    def model(self, fail=False):
        import random
        import numpy as np
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.child = torch.nn.Linear(1, 1)
                self.train()
                self.child.eval()
            def forward(self, examples):
                value = torch.rand(()) + random.random() + float(np.random.random())
                if fail:
                    raise RuntimeError('deliberate validation failure')
                return {'action_loss': value, 'wm_loss': value * 0.1}
        return Model()

    def test_fixed_losses_restore_rng_modes_and_forward_paired_humans(self):
        import random
        import numpy as np
        model = self.model()
        dataset = [{'human_demo': {'human_id': 'validation-human'}}] * 3
        selection = [{'dataset_index': index} for index in range(3)]
        random.seed(91); np.random.seed(92); torch.manual_seed(93)
        python_state, numpy_state, cpu_state = random.getstate(), np.random.get_state(), torch.get_rng_state().clone()
        def probe(actual, dataset, selection, statistics, seed, batch_size):
            self.assertIs(actual, model)
            self.assertFalse(actual.training)
            random.random(); np.random.random(); torch.rand(())
            return {'baseline_physical_probe': True, 'seed': seed}
        with patch('robotwin_adapt.stage_metrics.offline_action_probe', probe):
            first = measure_fixed_validation(model, dataset, selection, {}, seed=7362)
            second = measure_fixed_validation(model, dataset, selection, {}, seed=7362)
        self.assertEqual(first, second)
        self.assertEqual(first['windows'], 3)
        self.assertAlmostEqual(first['total_loss'], first['action_loss'] + first['weighted_wm_loss'])
        self.assertTrue(model.training)
        self.assertFalse(model.child.training)
        self.assertEqual(random.getstate(), python_state)
        after_numpy = np.random.get_state()
        self.assertEqual(after_numpy[0], numpy_state[0])
        self.assertTrue(np.array_equal(after_numpy[1], numpy_state[1]))
        self.assertEqual(after_numpy[2:], numpy_state[2:])
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu_state))

    def test_validation_exception_restores_modes_rng_and_is_not_skipped(self):
        model = self.model(fail=True)
        cpu_state = torch.get_rng_state().clone()
        with self.assertRaisesRegex(RuntimeError, 'deliberate validation'):
            measure_fixed_validation(model, [{'human_demo': {}}], [{'dataset_index': 0}], {})
        self.assertTrue(torch.equal(torch.get_rng_state(), cpu_state))
        self.assertTrue(model.training)
        self.assertFalse(model.child.training)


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
