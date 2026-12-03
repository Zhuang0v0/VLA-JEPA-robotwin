import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
import yaml

import numpy as np

from robotwin_adapt.data import CAMERAS, EpisodeDataset, fit_statistics, read_preflight
from robotwin_adapt.training_options import loader_options, validate_execution_recipe, window_coverage, learning_rate_groups, nominal_sequence_timing


class Settings(SimpleNamespace):
    def get(self, key, default=None):
        return getattr(self, key, default)


class LongWindowTests(unittest.TestCase):
    def make_manifest(self, folder):
        state = np.zeros((55, 16), dtype=np.float32)
        state[:, 6] = state[:, 14] = 1
        state[:, 7] = state[:, 15] = .5
        state[:, 0] = np.arange(55) * .001
        action = np.concatenate((state[1:], state[-1:]))
        np.savez(folder / 'episode.npz', state=state, action=action,
                 timestamp=np.arange(55) / 50,
                 **{camera: np.zeros((55, 2, 2, 3), np.uint8) for camera in CAMERAS})
        manifest = folder / 'manifest.json'
        manifest.write_text(json.dumps(dict(contract=dict(state='eef_absolute_xyzw_16',
            action='eef_absolute_xyzw_16', alignment='obs_t_before_action_t',
            alignment_verified=True, color='RGB', fps=50), episodes=[dict(
            task='click_bell', episode_id=0, path='episode.npz', instruction='click the bell')])))
        return manifest

    def test_fifty_future_labels_share_one_anchor_and_have_fresh_statistics(self):
        with tempfile.TemporaryDirectory() as name:
            manifest = self.make_manifest(Path(name))
            stats = fit_statistics(manifest, frames=8, horizon=50, expected_tasks=1)
            dataset = EpisodeDataset(manifest, stats, video_frames=8, action_horizon=50,
                                     expected_tasks=1, image_size=2, video_size=2)
            self.assertEqual(len(dataset), 6)
            self.assertEqual(stats['state']['count'], 6)
            self.assertEqual(stats['action']['count'], 300)
            self.assertEqual(window_coverage(dataset)['windows_per_task'], {'click_bell': 6})
            first = dataset[0]
            self.assertEqual(first['action'].shape, (50, 16))
            self.assertEqual(first['video'].shape, (3, 8, 2, 2, 3))
            decoded_x = first['action'][:, 0] * stats['action']['std'][0] + stats['action']['mean'][0]
            np.testing.assert_allclose(decoded_x, np.arange(1, 51) * .001, atol=1e-7)

    def test_seven_step_preflight_is_rejected_for_fifty_step_training(self):
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            manifest = self.make_manifest(folder)
            stats = fit_statistics(manifest, frames=8, horizon=7, expected_tasks=1)
            import hashlib
            report = folder / 'preflight.json'
            report.write_text(json.dumps(dict(manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                statistics=stats, windows=48, episodes=[dict(task='click_bell', episode_id=0, rows=55)])))
            with self.assertRaisesRegex(ValueError, 'recipe'):
                read_preflight(report, manifest, frames=8, horizon=50, expected_tasks=1)

    def test_no_complete_windows_for_one_task_cannot_silently_drop_the_task(self):
        dataset = SimpleNamespace(manifest={'episodes': [dict(task='one'), dict(task='two')]},
            index=[(dict(task='one'), 0)], episode_lengths={('one', 0): 60, ('two', 0): 12},
            frames=8, horizon=50)
        with self.assertRaisesRegex(ValueError, 'two'):
            window_coverage(dataset)

    def test_cuda_worker_options_use_spawn_and_bounded_prefetch(self):
        self.assertEqual(loader_options(Settings(num_workers=2)), dict(num_workers=2,
            pin_memory=False, multiprocessing_context='spawn', persistent_workers=True, prefetch_factor=1))
        self.assertEqual(loader_options(Settings(num_workers=0)), dict(num_workers=0, pin_memory=False))
        with self.assertRaises(ValueError):
            loader_options(Settings(num_workers=2, multiprocessing_context='fork'))

    def test_execution_recipe_requires_valid_prefix_and_separate_horizon_migration(self):
        recipe = validate_execution_recipe(Settings(action_horizon=50, execute_steps=32, video_frames=8))
        self.assertFalse(recipe['world_model_covers_full_action_horizon'])
        with self.assertRaises(ValueError):
            validate_execution_recipe(Settings(action_horizon=7, execute_steps=32, video_frames=8))
        with self.assertRaises(ValueError):
            validate_execution_recipe(Settings(action_horizon=50, execute_steps=32, video_frames=8,
                                               warmstart_model='/old/seven.pt'))

    def test_real_h50_template_records_the_requested_execution_prefix(self):
        path = Path(__file__).resolve().parents[1] / 'configs/robotwin_h50_exec32.yaml'
        config = Settings(**yaml.safe_load(path.read_text(encoding='utf-8')))
        recipe = validate_execution_recipe(config)
        self.assertEqual((recipe['predicted_action_horizon'], recipe['execute_steps']), (50, 32))
        with self.assertRaisesRegex(ValueError, 'explicitly'):
            validate_execution_recipe(Settings(action_horizon=50, video_frames=8))

    def test_position_table_can_keep_weights_but_use_adaptation_learning_rate(self):
        position = 'action_model.position_embedding.weight'
        report = dict(loaded=['backbone.weight', position])
        loaded, overrides = learning_rate_groups(report, ['backbone.weight', position],
                                                 ['action_model.position_embedding.'])
        self.assertEqual(loaded, {'backbone.weight'})
        self.assertEqual(overrides, [position])
        self.assertIn(position, report['loaded'])
        with self.assertRaisesRegex(ValueError, 'matches no'):
            learning_rate_groups(report, ['backbone.weight', position], ['typo.'])

    def test_nominal_durations_do_not_claim_fixed_simulator_control_period(self):
        timing = nominal_sequence_timing(dict(fps=50, alignment_verified=True), 50, 32)
        self.assertEqual(timing['dataset_index_dt_seconds'], .02)
        self.assertEqual(timing['prediction_nominal_endpoint_seconds'], 1.)
        self.assertEqual(timing['execution_nominal_endpoint_seconds'], .64)
        self.assertFalse(timing['physical_control_period_verified'])


if __name__ == '__main__':
    unittest.main()
