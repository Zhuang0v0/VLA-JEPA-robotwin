import json
import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from robotwin_adapt.actions import encode_relative, decode_relative, reorder_quaternions
from robotwin_adapt.data import HELD_OUT, CAMERAS, EpisodeDataset, fit_statistics, read_manifest, read_preflight, valid_starts
from robotwin_adapt.summarize import summarize

def pose(count=1):
    result = np.zeros((count, 16), dtype=np.float32)
    result[:, 6] = result[:, 14] = 1
    result[:, 7] = result[:, 15] = 0.5
    return result

class ActionTests(unittest.TestCase):
    def test_native_quaternion_boundary(self):
        native = pose(2)
        native[:, 3:7] = native[:, 11:15] = [1, 0, 0, 0]
        internal = reorder_quaternions(native, 'wxyz', 'xyzw')
        np.testing.assert_array_equal(internal[:, 3:7], [[0,0,0,1], [0,0,0,1]])
        np.testing.assert_array_equal(reorder_quaternions(internal, 'xyzw', 'wxyz'), native)

    def test_round_trip_both_arms(self):
        rng = np.random.default_rng(5)
        anchor, targets = pose()[0], pose(7)
        for start in (0, 8):
            anchor[start:start+3] = rng.normal(size=3)
            anchor[start+3:start+7] = Rotation.random(random_state=rng).as_quat()
            targets[:, start:start+3] = rng.normal(size=(7, 3))
            targets[:, start+3:start+7] = Rotation.random(7, random_state=rng).as_quat()
        restored = decode_relative(encode_relative(targets, anchor), anchor)
        for start in (0, 8):
            np.testing.assert_allclose(restored[:, start:start+3], targets[:, start:start+3], atol=1e-6)
            a = Rotation.from_quat(restored[:, start+3:start+7]).as_matrix()
            b = Rotation.from_quat(targets[:, start+3:start+7]).as_matrix()
            np.testing.assert_allclose(a, b, atol=1e-6)
        np.testing.assert_allclose(restored[:, [7, 15]], targets[:, [7, 15]])

    def test_zero_quaternion_rejected(self):
        with self.assertRaises(ValueError):
            encode_relative(np.zeros((1, 16)), pose()[0])

    def test_translation_is_world_axes(self):
        anchor, target = pose()[0], pose()
        anchor[3:7] = Rotation.from_euler('z', 90, degrees=True).as_quat()
        target[0, 0] = 1
        np.testing.assert_allclose(encode_relative(target, anchor)[0, :3], [1, 0, 0])

class DataTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        arrays = {camera: np.stack([np.full((8, 8, 3), frame, dtype=np.uint8) for frame in range(10)]) for camera in CAMERAS}
        state, action = pose(10), pose(10)
        state[:, 0] = np.arange(10)
        action[:, 0] = np.arange(10) + 0.25
        np.savez(self.root / 'ep.npz', state=state, action=action, timestamp=np.arange(10)/20, **arrays)
        self.document = {'contract': {'state': 'eef_absolute_xyzw_16', 'action': 'eef_absolute_xyzw_16',
            'alignment': 'obs_t_before_action_t', 'alignment_verified': True, 'fps': 20, 'color': 'RGB'},
            'episodes': [{'task': 'training_task', 'episode_id': 0, 'path': 'ep.npz', 'instruction': 'move'}]}
        self.path = self.root / 'manifest.json'
        self.write()

    def tearDown(self):
        self.temp.cleanup()

    def write(self):
        self.path.write_text(json.dumps(self.document))

    def test_complete_windows_only(self):
        self.assertEqual(list(valid_starts(10, 8, 7)), [0, 1, 2])
        self.assertEqual(list(valid_starts(7, 8, 7)), [])

    def test_mmap_episode_directory(self):
        from robotwin_adapt.data import load_episode
        folder = self.root / 'mmap-episode'
        folder.mkdir()
        with np.load(self.root / 'ep.npz') as source:
            for key in source.files:
                np.save(folder/(key+'.npy'), source[key])
        data = load_episode(folder)
        self.assertIsInstance(data['cam_high'], np.memmap)
        self.assertEqual(data['action'].shape, (10, 16))

    def test_future_images_not_policy_inputs_and_anchor_time(self):
        stats = {key: {'mean': [0]*16, 'std': [1]*16} for key in ('state', 'action')}
        dataset = EpisodeDataset(self.path, stats, expected_tasks=1)
        example = dataset[2]
        self.assertEqual(len(example['image']), 3)
        self.assertEqual(np.asarray(example['image'][0])[0, 0, 0], 2)
        self.assertEqual(example['video'][0, -1, 0, 0, 0], 9)
        np.testing.assert_allclose(example['action'][:, 0], np.arange(7) + .25)
        self.assertEqual(example['state'][0, 0], 2)

    def test_heldout_rejected_before_fit(self):
        self.document['episodes'][0]['task'] = 'open_microwave'
        self.write()
        with self.assertRaises(ValueError):
            fit_statistics(self.path, expected_tasks=1)

    def test_exact_task_count_required(self):
        with self.assertRaises(ValueError):
            read_manifest(self.path)

    def test_variant_task_name_rejected(self):
        self.document['episodes'][0]['task'] = 'open_microwave-variant'
        self.write()
        with self.assertRaises(ValueError):
            read_manifest(self.path, expected_tasks=1)

    def test_alignment_must_be_verified(self):
        self.document['contract']['alignment_verified'] = False
        self.write()
        with self.assertRaises(ValueError):
            read_manifest(self.path, expected_tasks=1)

    def test_statistics_match_complete_window_targets(self):
        stats = fit_statistics(self.path, expected_tasks=1)
        self.assertEqual(stats['action']['count'], 21)
        self.assertAlmostEqual(stats['action']['mean'][0], 3.25)
        self.assertAlmostEqual(stats['state']['mean'][0], 1.0)

    def preflight_report(self):
        stats = fit_statistics(self.path, expected_tasks=1)
        report = {'manifest_sha256': hashlib.sha256(self.path.read_bytes()).hexdigest(),
            'windows': 3, 'statistics': stats,
            'episodes': [{'task': 'training_task', 'episode_id': 0, 'rows': 10}]}
        path = self.root/'preflight.json'
        path.write_text(json.dumps(report))
        return path

    def test_cached_preflight_preserves_examples(self):
        report, lengths = read_preflight(self.preflight_report(), self.path, expected_tasks=1)
        cached = EpisodeDataset(self.path, report['statistics'], expected_tasks=1, episode_lengths=lengths)
        fresh = EpisodeDataset(self.path, report['statistics'], expected_tasks=1)
        self.assertEqual(len(cached), len(fresh))
        for index in range(len(fresh)):
            for key in ('action', 'state', 'video'):
                np.testing.assert_array_equal(cached[index][key], fresh[index][key])

    def test_cached_preflight_rejects_changed_manifest(self):
        path = self.preflight_report()
        self.document['episodes'][0]['instruction'] = 'changed instruction'
        self.write()
        with self.assertRaisesRegex(ValueError, 'manifest hash'):
            read_preflight(path, self.path, expected_tasks=1)

    def test_cached_preflight_rejects_wrong_window_recipe(self):
        with self.assertRaisesRegex(ValueError, 'recipe'):
            read_preflight(self.preflight_report(), self.path, frames=4, expected_tasks=1)

    def test_cached_preflight_rejects_wrong_counts(self):
        path = self.preflight_report()
        document = json.loads(path.read_text())
        document['windows'] = 4
        path.write_text(json.dumps(document))
        with self.assertRaisesRegex(ValueError, 'sample counts'):
            read_preflight(path, self.path, expected_tasks=1)

    def test_cached_dataset_still_checks_loaded_episode(self):
        report, lengths = read_preflight(self.preflight_report(), self.path, expected_tasks=1)
        with np.load(self.root/'ep.npz') as source:
            data = {key: source[key] for key in source.files}
        data['timestamp'] *= 2
        np.savez(self.root/'ep.npz', **data)
        dataset = EpisodeDataset(self.path, report['statistics'], expected_tasks=1, episode_lengths=lengths)
        with self.assertRaisesRegex(ValueError, 'timestamps'):
            dataset[0]

    def test_manifest_parent_cache_preserves_symlink_resolution(self):
        target = self.root/'actual'/'container'
        target.mkdir(parents=True)
        try:
            (self.root/'alias').symlink_to(target, target_is_directory=True)
            (self.root/'ep-link.npz').symlink_to(self.root/'ep.npz')
        except OSError as error:
            self.skipTest(f'Symlink creation unavailable: {error}')
        self.document['episodes'][0]['path'] = 'alias/../ep.npz'
        other = dict(self.document['episodes'][0], episode_id=1, path='ep-link.npz')
        self.document['episodes'].append(other)
        self.write()
        result = read_manifest(self.path, expected_tasks=1)
        self.assertEqual(result['episodes'][0]['path'], str(self.root/'actual'/'ep.npz'))
        self.assertEqual(result['episodes'][1]['path'], str(self.root/'ep.npz'))

    def test_batched_statistics_match_scalar_reference_across_batch_boundary(self):
        rng = np.random.default_rng(63)
        state, action = pose(1031), pose(1031)
        for start in (0, 8):
            state[:, start:start+3] = rng.normal(size=(len(state), 3))
            action[:, start:start+3] = rng.normal(size=(len(action), 3))
            state[:, start+3:start+7] = Rotation.random(len(state), random_state=rng).as_quat()
            action[:, start+3:start+7] = Rotation.random(len(action), random_state=rng).as_quat()
        images = {camera: np.zeros((len(state), 2, 2, 3), np.uint8) for camera in CAMERAS}
        np.savez(self.root/'ep.npz', state=state, action=action,
                 timestamp=np.arange(len(state))/20, **images)
        for frames, horizon in ((8, 7), (4, 9), (1031, 1)):
            with self.subTest(frames=frames, horizon=horizon):
                starts = list(valid_starts(len(state), frames, horizon))
                reference = {'state': state[starts].astype(np.float64),
                    'action': np.concatenate([encode_relative(action[i:i+horizon], state[i]) for i in starts]).astype(np.float64)}
                result = fit_statistics(self.path, frames, horizon, expected_tasks=1)
                for key, values in reference.items():
                    expected_std = values.std(axis=0)
                    expected_std = np.where(expected_std < 1e-6, 1, expected_std)
                    self.assertEqual(result[key]['count'], len(values))
                    np.testing.assert_allclose(result[key]['mean'], values.mean(axis=0), atol=1e-10)
                    np.testing.assert_allclose(result[key]['std'], expected_std, atol=1e-10)

class ScoreTests(unittest.TestCase):
    def fixtures(self):
        bank = {str(seed): {task: [100*seed, 100*seed+1] for task in HELD_OUT} for seed in range(3)}
        rows = [{'task': task, 'seed': seed, 'episode_seed': episode, 'success': seed != 0}
                for seed in range(3) for task in HELD_OUT for episode in bank[str(seed)][task]]
        return rows, bank

    def test_macro_seed_mean(self):
        rows, bank = self.fixtures()
        result = summarize(rows, bank, trials=2)
        self.assertAlmostEqual(result['macro_mean'], 2/3)
        self.assertEqual(result['total'], 42)

    def test_duplicate_slot_rejected(self):
        rows, bank = self.fixtures()
        with self.assertRaises(ValueError):
            summarize(rows + rows[:1], bank, trials=2)

    def test_missing_episode_rejected(self):
        rows, bank = self.fixtures()
        with self.assertRaises(ValueError):
            summarize(rows[:-1], bank, trials=2)

    def test_different_seeds_rejected(self):
        rows, bank = self.fixtures()
        rows[0]['episode_seed'] = 98765
        with self.assertRaises(ValueError):
            summarize(rows, bank, trials=2)

if __name__ == '__main__':
    unittest.main()
