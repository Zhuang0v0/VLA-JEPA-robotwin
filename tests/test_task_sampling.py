"""Distribution, replay and sole-sharding contracts for task balancing."""
from collections import Counter
import importlib.util
import itertools
import random
import unittest

from robotwin_adapt.task_sampling import TaskBalancedWindowSampler, make_task_sampler


class Windows:
    def __init__(self, sizes):
        self.index = []
        self.manifest = {'episodes': []}
        for task, count in sizes.items():
            episode = {'task': task, 'episode_id': 0}
            self.manifest['episodes'].append(episode)
            self.index.extend((episode, start) for start in range(count))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, index):
        return index


class TaskSamplingTests(unittest.TestCase):
    def test_balances_tasks_despite_a_hundredfold_window_imbalance(self):
        dataset = Windows({'short': 10, 'long': 1000})
        sampler = TaskBalancedWindowSampler(dataset, epoch_samples=20000, seed=42)
        counts = Counter(dataset.index[index][0]['task'] for index in sampler)
        self.assertEqual(set(counts), {'short', 'long'})
        self.assertLess(abs(counts['short'] / 20000 - .5), .02)
        self.assertLess(abs(counts['long'] / 20000 - .5), .02)

    def test_is_uniform_within_task_and_keeps_every_valid_window(self):
        dataset = Windows({'first': 4, 'second': 4})
        counts = Counter(TaskBalancedWindowSampler(dataset, epoch_samples=40000))
        self.assertEqual(set(counts), set(range(8)))
        self.assertTrue(all(abs(count / 40000 - 1 / 8) < .01 for count in counts.values()))

    def test_same_seed_epoch_replays_and_epoch_changes_stream(self):
        dataset = Windows({'first': 3, 'second': 7})
        first = TaskBalancedWindowSampler(dataset, epoch_samples=200, seed=13)
        other = TaskBalancedWindowSampler(dataset, epoch_samples=200, seed=13)
        initial = list(first)
        self.assertEqual(initial, list(first))
        self.assertEqual(initial, list(other))
        first.set_epoch(1)
        self.assertNotEqual(initial, list(first))
        other.set_epoch(1)
        self.assertEqual(list(first), list(other))
        first.set_epoch(0)
        self.assertEqual(initial, list(first))

    def test_sampler_does_not_consume_or_depend_on_global_python_rng(self):
        dataset = Windows({'first': 3, 'second': 7})
        sampler = TaskBalancedWindowSampler(dataset, epoch_samples=50)
        state = random.getstate()
        original = list(sampler)
        self.assertEqual(state, random.getstate())
        random.seed(901)
        random.random()
        self.assertEqual(original, list(sampler))
        random.setstate(state)

    def test_epoch_rounds_to_full_global_updates(self):
        dataset = Windows({'first': 17, 'second': 67})
        settings = dict(task_sampling='balanced', seed=42, expected_world_size=8,
                        batch_size=1, gradient_accumulation_steps=10, expected_effective_batch=80)
        sampler = make_task_sampler(dataset, settings)
        self.assertEqual(len(sampler), 160)
        self.assertEqual(sampler.report()['full_global_updates_per_epoch'], 2)
        self.assertEqual(sampler.report()['rank_sharding'], 'accelerate_only')
        self.assertEqual(sampler.report()['task_probabilities'], {'first': .5, 'second': .5})
        self.assertAlmostEqual(sampler.report()['previous_uniform_window_task_probabilities']['first'], 17 / 84)

    def test_default_preserves_window_shuffle_and_invalid_mode_fails(self):
        dataset = Windows({'first': 1})
        self.assertIsNone(make_task_sampler(dataset, {}))
        self.assertIsNone(make_task_sampler(dataset, {'task_sampling': 'window_uniform'}))
        with self.assertRaises(ValueError):
            make_task_sampler(dataset, {'task_sampling': 'almost_balanced'})

    def test_wrong_effective_batch_or_task_count_fails(self):
        dataset = Windows({'first': 1, 'second': 1})
        with self.assertRaisesRegex(ValueError, 'effective batch'):
            make_task_sampler(dataset, dict(task_sampling='balanced', expected_world_size=8,
                batch_size=1, gradient_accumulation_steps=10, expected_effective_batch=8))
        with self.assertRaisesRegex(ValueError, 'all expected training tasks'):
            TaskBalancedWindowSampler(dataset, expected_tasks=43)

    def test_empty_missing_and_malformed_window_indexes_fail(self):
        with self.assertRaises(ValueError):
            TaskBalancedWindowSampler(Windows({}))
        invalid = Windows({'first': 1})
        invalid.manifest['episodes'].append({'task': 'missing', 'episode_id': 1})
        with self.assertRaisesRegex(ValueError, 'no valid sampling windows'):
            TaskBalancedWindowSampler(invalid)
        invalid = Windows({'first': 1})
        invalid.index[0] = ({'task': '../bad'}, 0)
        with self.assertRaises(ValueError):
            TaskBalancedWindowSampler(invalid)
        invalid.index[0] = ({'task': 'first'}, -1)
        with self.assertRaises(ValueError):
            TaskBalancedWindowSampler(invalid)

    def test_strict_integer_and_epoch_validation(self):
        dataset = Windows({'first': 1})
        for value in (-1, True, 1.5):
            with self.subTest(seed=value), self.assertRaises(ValueError):
                TaskBalancedWindowSampler(dataset, seed=value)
            with self.subTest(epoch=value), self.assertRaises(ValueError):
                TaskBalancedWindowSampler(dataset).set_epoch(value)
        for value in (0, -1, True, 1.5):
            with self.subTest(epoch_samples=value), self.assertRaises(ValueError):
                TaskBalancedWindowSampler(dataset, epoch_samples=value)

    def test_global_rank_slots_reconstruct_one_stream_without_double_sharding(self):
        dataset = Windows({'first': 11, 'second': 91})
        original = list(TaskBalancedWindowSampler(dataset, epoch_samples=800))
        ranks = [original[rank::8] for rank in range(8)]
        self.assertTrue(all(len(rank) == 100 for rank in ranks))
        self.assertEqual(list(itertools.chain.from_iterable(zip(*ranks))), original)
        self.assertNotEqual(ranks[0], ranks[1])
        # Values can repeat across ranks because replacement is intentional;
        # it is stream positions, not window identities, that are partitioned.
        self.assertTrue(set(ranks[0]) & set(ranks[1]))


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('accelerate'),
                     'CPU PyTorch and Accelerate are needed for the real sole-sharding check')
class AccelerateTaskSamplingTests(unittest.TestCase):
    def test_accelerate_prepared_loaders_partition_global_batches_exactly_once(self):
        from accelerate.data_loader import prepare_data_loader
        from torch.utils.data import DataLoader
        dataset = Windows({'first': 5, 'second': 37})
        for batch_size in (1, 2):
            with self.subTest(batch_size=batch_size):
                expected = list(TaskBalancedWindowSampler(dataset, epoch_samples=160, seed=42))
                rank_batches = []
                for rank in range(8):
                    sampler = TaskBalancedWindowSampler(dataset, epoch_samples=160, seed=42)
                    loader = DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                                        drop_last=True, num_workers=0)
                    prepared = prepare_data_loader(loader, num_processes=8, process_index=rank,
                                                   put_on_device=False)
                    batches = [batch.tolist() for batch in prepared]
                    self.assertEqual(len(batches), 160 // (8 * batch_size))
                    rank_batches.append(batches)
                reconstructed = [value for batch_group in zip(*rank_batches)
                                 for batch in batch_group for value in batch]
                self.assertEqual(reconstructed, expected)


if __name__ == '__main__':
    unittest.main()
