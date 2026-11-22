"""Explicit evaluation groups retain the existing held-out default protocol."""
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from robotwin_adapt import eval_robotwin


class EvaluationTaskSelectionTests(unittest.TestCase):
    def test_protocol_default_compatibility_and_explicit_task_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'sim'
            zero = Path(directory) / 'zero'
            (root / 'envs').mkdir(parents=True)
            (root / 'task_config').mkdir()
            (zero / 'evaluation/robotwin/envs').mkdir(parents=True)
            (root / 'SOURCE_PROVENANCE.json').write_text(json.dumps({'commit': '2eeec322-test'}))
            (root / 'task_config/demo_clean.yml').write_text('render_freq: 0\n')
            for task in ('held_task', 'seen_task', 'stamp_seal', 'move_stapler_pad'):
                (root / 'envs' / f'{task}.py').write_text(task)
            for task in ('stamp_seal', 'move_stapler_pad'):
                (zero / 'evaluation/robotwin/envs' / f'{task}.py').write_text(task)
            with patch.object(eval_robotwin, 'HELD_OUT', {'held_task'}):
                default = eval_robotwin.protocol(root, zero)
                self.assertEqual(set(default), {'robotwin_revision', 'files_sha256',
                                               'task_config', 'expert_seed_filter'})
                self.assertEqual({Path(path).as_posix() for path in default['files_sha256']},
                                 {'envs/held_task.py', 'task_config/demo_clean.yml'})
                explicit = eval_robotwin.protocol(root, zero, ['seen_task'])
                self.assertEqual(explicit['evaluation_tasks'], ['seen_task'])
                self.assertEqual({Path(path).as_posix() for path in explicit['files_sha256']},
                                 {'envs/held_task.py', 'envs/seen_task.py',
                                  'task_config/demo_clean.yml'})
                (root / 'envs/stamp_seal.py').write_text('changed condition')
                with self.assertRaisesRegex(ValueError, 'success condition'):
                    eval_robotwin.protocol(root, zero, ['seen_task'])

    def bank(self, tasks=None, seed_start=None):
        descriptions = ModuleType('description.utils.generate_episode_instructions')
        descriptions.generate_episode_descriptions = lambda *args: [{'seen': ['move']}]
        actors = ModuleType('envs.utils.create_actor')
        actors.UnStableError = type('UnStableError', (Exception,), {})
        calls = []
        class Environment:
            plan_success = True
            def setup_demo(self, **kwargs):
                calls.append((kwargs['task_name'], kwargs['seed']))
            def play_once(self):
                return {'info': {}}
            def check_success(self):
                return True
            def close_env(self):
                pass
        with tempfile.TemporaryDirectory() as directory:
            options = SimpleNamespace(seeds=[0, 1], trials=1, bank=str(Path(directory) / 'bank.json'))
            if tasks is not None:
                options.tasks = tasks
            if seed_start is not None:
                options.seed_start = seed_start
            with patch.dict(sys.modules, {'description.utils.generate_episode_instructions': descriptions,
                                          'envs.utils.create_actor': actors}), \
                    patch.object(eval_robotwin, 'HELD_OUT', {'held_task'}), \
                    patch.object(eval_robotwin, 'make_env', side_effect=lambda _: Environment()), \
                    patch.object(eval_robotwin, 'guard_expert_planning'):
                eval_robotwin.prepare_bank(options, {}, {})
            return json.loads(Path(options.bank).read_text()), calls

    def test_default_bank_uses_current_held_out_and_original_seed_ranges(self):
        bank, calls = self.bank()
        self.assertNotIn('seed_start', bank)
        self.assertEqual(calls, [('held_task', 100000), ('held_task', 200000)])

    def test_default_bank_schema_has_no_incremental_progress(self):
        bank, _ = self.bank()
        self.assertEqual(set(bank), {'protocol', 'accepted_seeds', 'instructions', 'rejected'})
        self.assertNotIn('next_candidates', bank)

    def test_incremental_bank_resumes_after_pause_without_repeating_accepted_scene(self):
        class Pause(RuntimeError):
            pass
        descriptions = ModuleType('description.utils.generate_episode_instructions')
        descriptions.generate_episode_descriptions = lambda *args: [{'seen': ['move']}]
        actors = ModuleType('envs.utils.create_actor')
        actors.UnStableError = type('UnStableError', (Exception,), {})
        calls = []
        pause_once = [True]
        class Environment:
            plan_success = True
            def setup_demo(self, **kwargs):
                self.seed = kwargs['seed']
                calls.append(self.seed)
                if self.seed == 900002 and pause_once[0]:
                    pause_once[0] = False
                    raise Pause('temporary handoff')
            def play_once(self):
                return {'info': {}}
            def check_success(self):
                return self.seed != 900000
            def close_env(self):
                pass
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'fragment.preparing.json'
            options = SimpleNamespace(seeds=[0], trials=2, bank=str(path), tasks=['seen_task'],
                                      seed_start=900000, incremental_bank=True)
            with patch.dict(sys.modules, {'description.utils.generate_episode_instructions': descriptions,
                                          'envs.utils.create_actor': actors}), \
                    patch.object(eval_robotwin, 'make_env', side_effect=lambda _: Environment()), \
                    patch.object(eval_robotwin, 'guard_expert_planning'):
                with self.assertRaises(Pause):
                    eval_robotwin.prepare_bank(options, {}, {'suite': 'seen'})
                partial = json.loads(path.read_text())
                self.assertEqual(partial['accepted_seeds']['0']['seen_task'], [900001])
                self.assertEqual(partial['next_candidates']['0']['seen_task'], 900002)
                self.assertEqual(len(partial['rejected']), 1)
                self.assertEqual(partial['seed_start'], 900000)
                eval_robotwin.prepare_bank(options, {}, {'suite': 'seen'})
            result = json.loads(path.read_text())
            self.assertEqual(calls, [900000, 900001, 900002, 900002])
            self.assertEqual(result['accepted_seeds']['0']['seen_task'], [900001, 900002])
            self.assertEqual(result['next_candidates']['0']['seen_task'], 900003)
            self.assertEqual(len(result['rejected']), 1)
            self.assertEqual(result['instructions']['0']['seen_task'],
                             {'900001': 'move', '900002': 'move'})

    def test_explicit_tasks_use_requested_seed_start_and_group_offset(self):
        bank, calls = self.bank(['seen_task'], 900000)
        self.assertEqual(bank['seed_start'], 900000)
        self.assertEqual(set(bank['accepted_seeds']['0']), {'seen_task'})
        self.assertEqual(calls, [('seen_task', 900000), ('seen_task', 1000000)])

    def test_task_names_reject_paths_and_duplicates(self):
        for tasks in (['../escape'], ['a/b'], ['A_task'], ['seen_task', 'seen_task'], []):
            with self.assertRaises(ValueError):
                eval_robotwin.evaluation_tasks(tasks)

    def test_rollout_rejects_a_different_explicit_task_group_before_loading_model(self):
        policy = ModuleType('robotwin_adapt.policy')
        policy.RobotwinPolicy = Mock()
        policy.execute_prediction = Mock()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bank.json'
            path.write_text(json.dumps({'protocol': {}, 'accepted_seeds': {'0': {'other_task': [900000]}}}))
            options = SimpleNamespace(bank=str(path), tasks=['seen_task'])
            with patch.dict(sys.modules, {'robotwin_adapt.policy': policy}):
                with self.assertRaisesRegex(ValueError, 'selected evaluation tasks'):
                    eval_robotwin.run_bank(options, {}, {})
            policy.RobotwinPolicy.assert_not_called()


if __name__ == '__main__':
    unittest.main()
