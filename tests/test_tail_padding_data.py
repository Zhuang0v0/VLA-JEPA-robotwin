"""Repeat terminal absolute targets explicitly, with the same statistics weighting."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from robotwin_adapt.actions import decode_relative, denormalize, encode_relative
from robotwin_adapt.data import (CAMERAS, EpisodeDataset, fit_statistics, load_episode, read_preflight,
                                valid_starts, window_indices)


class TailPaddingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.manifest = self.folder/'manifest.json'
        self.document = dict(contract=dict(state='eef_absolute_xyzw_16', action='eef_absolute_xyzw_16',
            alignment='obs_t_before_action_t', alignment_verified=True, fps=20, color='RGB'), episodes=[])

    def tearDown(self):
        self.temp.cleanup()

    def episode(self, length, episode_id=0, offset=0):
        state = np.zeros((length, 16), np.float32)
        action = np.zeros_like(state)
        for start in (0, 8):
            state[:, start] = offset + np.arange(length)
            state[:, start+3:start+7] = Rotation.from_euler('z', np.arange(length)*3+30, degrees=True).as_quat()
            action[:, start] = offset + np.arange(length)+.25
            action[:, start+3:start+7] = Rotation.from_euler('z', np.arange(length)*4+60, degrees=True).as_quat()
            state[:, start+7] = .2
            action[:, start+7] = np.linspace(.3, .8, length)
        images = {camera: np.stack([np.full((2, 2, 3), offset+index, np.uint8)
                                  for index in range(length)]) for camera in CAMERAS}
        name = f'episode-{episode_id}.npz'
        np.savez(self.folder/name, state=state, action=action, timestamp=np.arange(length)/20, **images)
        self.document['episodes'].append(dict(task='training_task', episode_id=episode_id,
                                             instruction='move', path=name))
        self.manifest.write_text(json.dumps(self.document), encoding='utf8')
        return state, action

    def identity_statistics(self):
        return dict(state=dict(mean=[0]*16, std=[1]*16), action=dict(mean=[0]*16, std=[1]*16),
                    tail_padding='repeat_last', padded_action_supervision='terminal_absolute_hold')

    def dataset(self, stats=None):
        return EpisodeDataset(self.manifest, self.identity_statistics() if stats is None else stats,
                              video_frames=8, action_horizon=50, expected_tasks=1,
                              image_size=2, tail_padding='repeat_last')

    def test_preflight_cli_does_not_claim_training_directory(self):
        from unittest.mock import patch
        from omegaconf import OmegaConf
        from robotwin_adapt import train
        from robotwin_adapt.runtime import ROOT
        self.episode(5)
        settings = OmegaConf.load(ROOT / 'configs/vla_only.yaml')
        settings.output = str(self.folder / 'run')
        settings.manifest = str(self.manifest)
        settings.expected_train_tasks = 1
        path = self.folder / 'test.yaml'
        OmegaConf.save(settings, path)
        with patch('sys.argv', ['train', '--config', str(path), '--preflight-only']):
            train.main()
        self.assertFalse(Path(settings.output).exists())
        report, _ = read_preflight(self.folder / 'run-preflight/preflight.json',
                                   self.manifest, 8, 50, 1, 'repeat_last')
        self.assertEqual(report['windows'], 5)
        self.assertEqual(report['execution_recipe']['objective'], 'action_only')

    def test_one_row_keeps_real_target_and_repeats_absolute_pose_and_gripper(self):
        state, action = self.episode(1, offset=10)
        data = self.dataset()
        self.assertEqual(len(data), 1)
        sample = data[0]
        self.assertEqual(sample['action'].shape, (50, 16))
        self.assertEqual(len(sample['image']), 3)
        self.assertNotIn('video', sample)
        self.assertNotIn('video_padding_mask', sample)
        np.testing.assert_array_equal(sample['action_padding_mask'], [False]+[True]*49)
        absolute = decode_relative(sample['action'], state[0])
        np.testing.assert_allclose(absolute, np.repeat(action, 50, axis=0), atol=1e-6)
        self.assertGreater(abs(sample['action'][1, 0]), .1)
        np.testing.assert_allclose(sample['action'][:, [7, 15]], .3)

    def test_short_episode_and_h50_tail_use_only_terminal_indices(self):
        self.episode(65)
        data = self.dataset()
        self.assertEqual(len(data), 65)
        sample = data[60]
        np.testing.assert_array_equal(sample['action_padding_mask'], [False]*5+[True]*45)
        self.assertEqual(np.asarray(sample['image'][0])[0, 0, 0], 60)
        for length in (1, 2, 7, 49, 50, 51):
            self.assertEqual(list(valid_starts(length, 8, 50, 'repeat_last')), list(range(length)))

    def test_padding_never_reads_adjacent_episode(self):
        state, action = self.episode(3, offset=10)
        self.episode(2, episode_id=1, offset=100)
        data = self.dataset()
        self.assertEqual(len(data), 5)
        last_first = data[2]
        absolute = decode_relative(last_first['action'], state[-1])
        np.testing.assert_allclose(absolute, np.repeat(action[-1:], 50, axis=0), atol=1e-6)
        self.assertTrue(all(np.all(np.asarray(im) == 12) for im in last_first['image']))
        self.assertEqual(np.asarray(data[3]['image'][0])[0, 0, 0], 100)

    def test_statistics_and_dataset_include_exactly_the_same_hold_targets(self):
        state, action = self.episode(9)
        stats = fit_statistics(self.manifest, frames=8, horizon=50, expected_tasks=1, tail_padding='repeat_last')
        data = self.dataset(stats)
        expected = np.concatenate([encode_relative(action[np.minimum(np.arange(start, start+50), 8)], state[start])
                                   for start in range(9)]).astype(np.float64)
        self.assertEqual(stats['state']['count'], 9)
        self.assertEqual(stats['action']['count'], 450)
        np.testing.assert_allclose(stats['action']['mean'], expected.mean(axis=0), atol=1e-10)
        expected_std = expected.std(axis=0)
        np.testing.assert_allclose(stats['action']['std'], np.where(expected_std < 1e-6, 1, expected_std), atol=1e-10)
        actual = np.concatenate([denormalize(data[index]['action'], stats['action']) for index in range(len(data))])
        np.testing.assert_allclose(actual, expected, atol=1e-6)
        counts = stats['padding_counts']
        self.assertEqual(counts['windows'], len(data))
        self.assertEqual(counts['action_padded_samples'], sum(int(data[i]['action_padding_mask'].sum()) for i in range(9)))
        self.assertEqual(stats['padded_action_supervision'], 'terminal_absolute_hold')

    def test_preflight_binds_tail_policy_counts_and_legacy_drop_stays_readable(self):
        self.episode(65)
        stats = fit_statistics(self.manifest, frames=8, horizon=50, expected_tasks=1, tail_padding='repeat_last')
        path = self.folder/'report.json'
        report = dict(manifest_sha256=hashlib.sha256(self.manifest.read_bytes()).hexdigest(), windows=65,
                      statistics=stats, episodes=[dict(task='training_task', episode_id=0, rows=65)])
        path.write_text(json.dumps(report), encoding='utf8')
        read_preflight(path, self.manifest, frames=8, horizon=50, expected_tasks=1, tail_padding='repeat_last')
        with self.assertRaisesRegex(ValueError, 'recipe'):
            read_preflight(path, self.manifest, frames=8, horizon=50, expected_tasks=1)
        report['statistics']['padding_counts']['action_padded_samples'] += 1
        path.write_text(json.dumps(report), encoding='utf8')
        with self.assertRaisesRegex(ValueError, 'padding counts'):
            read_preflight(path, self.manifest, frames=8, horizon=50, expected_tasks=1, tail_padding='repeat_last')
        old = fit_statistics(self.manifest, frames=8, horizon=50, expected_tasks=1)
        for key in ('tail_padding', 'padding_counts', 'padded_action_supervision'):
            old.pop(key)
        report.update(statistics=old, windows=16)
        path.write_text(json.dumps(report), encoding='utf8')
        read_preflight(path, self.manifest, frames=8, horizon=50, expected_tasks=1)
        with self.assertRaisesRegex(ValueError, 'recipe'):
            read_preflight(path, self.manifest, frames=8, horizon=50, expected_tasks=1, tail_padding='repeat_last')

    def test_dataset_rejects_statistics_for_another_tail_policy(self):
        self.episode(65)
        drop = fit_statistics(self.manifest, frames=8, horizon=50, expected_tasks=1)
        with self.assertRaisesRegex(ValueError, 'tail_padding'):
            self.dataset(drop)

    def test_h7_drop_windows_and_labels_remain_unchanged(self):
        state, action = self.episode(10)
        stats = fit_statistics(self.manifest, expected_tasks=1)
        data = EpisodeDataset(self.manifest, stats, expected_tasks=1, image_size=2)
        self.assertEqual(list(valid_starts(10, 8, 7)), [0, 1, 2])
        self.assertEqual(list(valid_starts(7, 8, 7)), [])
        self.assertEqual(len(data), 3)
        self.assertEqual(stats['action']['count'], 21)
        expected = encode_relative(action[2:9], state[2])
        np.testing.assert_allclose(denormalize(data[2]['action'], stats['action']), expected, atol=1e-6)
        self.assertFalse(data[2]['action_padding_mask'].any())

    def test_empty_repeat_episode_and_unknown_policy_fail(self):
        with self.assertRaises(ValueError):
            valid_starts(0, 8, 50, 'repeat_last')
        with self.assertRaises(ValueError):
            valid_starts(5, 8, 50, 'zero')
        indices, mask = window_indices(2, 1, 50, 'repeat_last')
        self.assertTrue(np.all(indices == 1))
        self.assertEqual(mask.dtype, np.bool_)

    def test_loader_rejects_empty_episode_and_accepts_single_row(self):
        path = self.folder/'empty.npz'
        np.savez(path, state=np.zeros((0, 16), np.float32), action=np.zeros((0, 16), np.float32),
                 timestamp=np.zeros(0), **{camera: np.zeros((0, 2, 2, 3), np.uint8) for camera in CAMERAS})
        with self.assertRaisesRegex(ValueError, 'at least one real row'):
            load_episode(path)
        self.episode(1)
        self.assertEqual(len(load_episode(self.folder/'episode-0.npz')['state']), 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
