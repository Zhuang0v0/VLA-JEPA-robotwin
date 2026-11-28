"""No-simulator checks of explicit human-reference rollout/probe plumbing."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robotwin_adapt.human_eval import HumanEvalCondition, file_sha256

try:
    import torch
except ImportError:
    torch = None


class Policy:
    def __init__(self, *args):
        self.events = []
        self.human_demo = None
    def clear_demo(self):
        self.events.append('clear')
        self.human_demo = None
    def set_demo(self, *, demo):
        self.events.append(('set', demo['human_id']))
        self.human_demo = demo
        return demo['human_id']


class HumanEvaluationTests(unittest.TestCase):
    def make_map(self, folder):
        folder = Path(folder)
        for name in ('click.mp4', 'stamp.mp4'):
            (folder / name).write_bytes(name.encode())
        mapping = folder / 'demo_map.json'
        mapping.write_text(json.dumps(dict(click_bell={'video_path': 'click.mp4', 'human_id': 'click-reference'},
            stamp_seal={'video_path': 'stamp.mp4', 'human_id': 'heldout-stamp-reference'})))
        return mapping

    def test_native_requires_map_and_selected_task_coverage(self):
        with self.assertRaisesRegex(ValueError, 'requires'):
            HumanEvalCondition('native_video', None, ['click_bell'])
        with tempfile.TemporaryDirectory() as name:
            mapping = self.make_map(name)
            with self.assertRaisesRegex(ValueError, 'Missing evaluation'):
                HumanEvalCondition('native_video', mapping, ['missing_task'])

    def test_none_baseline_has_no_decode_reset_or_demo_path(self):
        policy = Policy()
        condition = HumanEvalCondition('none', tasks=['click_bell'], video_loader=Mock())
        self.assertEqual(condition.bind_episode(policy, 'click_bell'), {'condition': 'language_only'})
        self.assertEqual(policy.events, [])
        self.assertEqual(condition.provenance(), {'condition': 'language_only'})
        with self.assertRaisesRegex(ValueError, 'robot-only'):
            HumanEvalCondition('none', 'unneeded.json', ['click_bell'])

    def test_every_episode_clears_and_rebinds_and_task_switch_reloads(self):
        with tempfile.TemporaryDirectory() as name:
            mapping = self.make_map(name)
            loader = Mock(side_effect=lambda path, human_id, fps: dict(human_id=human_id, sampling_version='test-v1'))
            condition = HumanEvalCondition('native_video', mapping, ['click_bell', 'stamp_seal'], video_loader=loader)
            policy = Policy()
            first = condition.bind_episode(policy, 'click_bell')
            condition.bind_episode(policy, 'click_bell')
            third = condition.bind_episode(policy, 'stamp_seal')
            self.assertEqual(policy.events, ['clear', ('set', 'click-reference'), 'clear', ('set', 'click-reference'),
                                             'clear', ('set', 'heldout-stamp-reference')])
            self.assertEqual(loader.call_count, 2)
            self.assertEqual(first['human_video_sha256'], file_sha256(Path(name) / 'click.mp4'))
            self.assertEqual(first['human_demo_map_sha256'], file_sha256(mapping))
            self.assertEqual(third['human_id'], 'heldout-stamp-reference')
            self.assertEqual(first['human_sampling_version'], 'test-v1')
            json.dumps(condition.provenance(), allow_nan=False)
            json.dumps(first, allow_nan=False)

    def test_changed_video_clears_stale_goal_and_fails(self):
        with tempfile.TemporaryDirectory() as name:
            mapping = self.make_map(name)
            condition = HumanEvalCondition('native_video', mapping, ['click_bell'],
                video_loader=lambda path, human_id, fps: dict(human_id=human_id))
            policy = Policy()
            condition.bind_episode(policy, 'click_bell')
            (Path(name) / 'click.mp4').write_bytes(b'changed media')
            with self.assertRaisesRegex(ValueError, 'changed'):
                condition.bind_episode(policy, 'click_bell')
            self.assertIsNone(policy.human_demo)

    def test_duplicate_tasks_missing_media_and_empty_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as name:
            mapping = self.make_map(name)
            for content in ('{"click_bell":"click.mp4","click_bell":"stamp.mp4"}',
                            '{"click_bell":{"video_path":"click.mp4","human_id":""}}'):
                mapping.write_text(content)
                with self.assertRaises(ValueError):
                    HumanEvalCondition('native_video', mapping, ['click_bell'])
            mapping.write_text('{"click_bell":"missing.mp4"}')
            with self.assertRaises(FileNotFoundError):
                HumanEvalCondition('native_video', mapping, ['click_bell'])

    def test_fixed_template_and_generated_h50_reject_human_map_or_checkpoint(self):
        template = ROOT / 'cluster/hanhai/h50_exec32_eval_template/common.py'
        spec = importlib.util.spec_from_file_location('human_eval_template_common', template)
        common = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(common)
        with self.assertRaisesRegex(ValueError, 'human-demo-map'):
            common.validate_config({'human_demo_map': 'mapping.json'})
        with tempfile.TemporaryDirectory() as name:
            run = Path(name) / 'run'
            (run / 'full').mkdir(parents=True)
            (run / 'full/model_config.json').write_text(json.dumps({'framework': {'human_condition': {'mode': 'native_video'}}}))
            with self.assertRaisesRegex(ValueError, 'native-video'):
                common.freeze_inputs(name, {'run': str(run), 'checkpoint': str(run / 'model.pt')})
            spec = importlib.util.spec_from_file_location('human_eval_preparer', ROOT / 'cluster/hanhai/prepare_h50_exec32_eval.py')
            preparer = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(preparer)
            generated = preparer.generated_common(template.read_text(encoding='utf-8'), Path(name), run, Path(name) / 'out', [])
            namespace = {}
            exec(compile(generated, 'generated_common.py', 'exec'), namespace)
            with self.assertRaisesRegex(ValueError, 'human-demo-map'):
                namespace['freeze_inputs'](name, {'human_demo_map': 'mapping.json'})
            with self.assertRaisesRegex(ValueError, 'native-video'):
                namespace['freeze_inputs'](name, {'run': str(run), 'checkpoint': str(run / 'model.pt')})


@unittest.skipIf(torch is None, 'CPU PyTorch environment required for importing the existing evaluation/probe modules')
class HumanEvaluationPlumbingTests(unittest.TestCase):
    make_map = HumanEvaluationTests.make_map
    def test_rollout_binds_each_episode_and_records_real_condition(self):
        from robotwin_adapt import eval_robotwin
        with tempfile.TemporaryDirectory() as name:
            folder = Path(name)
            mapping = self.make_map(folder)
            (folder / 'model_config.json').write_text(json.dumps({'framework': {
                'action_model': {'action_horizon': 50}, 'human_condition': {'mode': 'native_video'}}}))
            (folder / 'statistics.json').write_text('{}')
            (folder / 'checkpoint.pt').write_bytes(b'model')
            bank = folder / 'bank.json'
            bank.write_text(json.dumps(dict(protocol={}, accepted_seeds={'0': {'click_bell': [1, 2]}},
                instructions={'0': {'click_bell': {'1': 'click', '2': 'click'}}})))
            options = SimpleNamespace(bank=str(bank), tasks=['click_bell'], run=str(folder),
                checkpoint=str(folder / 'checkpoint.pt'), device='cpu', records=str(folder / 'records.jsonl'),
                execute_steps=32, human_demo_map=str(mapping))
            policy = Policy()
            fake_policy = ModuleType('robotwin_adapt.policy')
            fake_policy.RobotwinPolicy = Mock(return_value=policy)
            def execute(env, actual_policy, instruction, steps):
                self.assertIs(actual_policy, policy)
                self.assertEqual(actual_policy.human_demo['human_id'], 'click-reference')
                env.take_action_cnt += 1
                return True
            fake_policy.execute_prediction = execute
            class Environment:
                step_lim = 1
                def setup_demo(self, **kwargs): self.take_action_cnt = 0
                def set_instruction(self, **kwargs): pass
                def close_env(self): pass
            constructor = HumanEvalCondition
            def conditions(mode, demo_map, tasks):
                return constructor(mode, demo_map, tasks,
                    video_loader=lambda path, human_id, fps: dict(human_id=human_id, sampling_version='test-v1'))
            with patch.dict(sys.modules, {'robotwin_adapt.policy': fake_policy}), \
                    patch('robotwin_adapt.human_eval.HumanEvalCondition', side_effect=conditions), \
                    patch.object(eval_robotwin, 'make_env', side_effect=lambda task: Environment()):
                eval_robotwin.run_bank(options, {}, {})
            rows = [json.loads(line) for line in Path(options.records).read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(policy.events, ['clear', ('set', 'click-reference'), 'clear', ('set', 'click-reference')])
            self.assertTrue(all(row['condition'] == 'human_video' and row['human_id'] == 'click-reference' for row in rows))
            provenance = json.loads(Path(options.records).with_suffix('.provenance.json').read_text())
            self.assertEqual(provenance['condition'], 'human_video')
            options.execute_steps = 1
            with patch.dict(sys.modules, {'robotwin_adapt.policy': fake_policy}):
                fake_policy.RobotwinPolicy.reset_mock()
                with self.assertRaisesRegex(ValueError, 'execute-steps 32'):
                    eval_robotwin.run_bank(options, {}, {})
                fake_policy.RobotwinPolicy.assert_not_called()
            options.execute_steps = 32
            # Missing map fails before model construction or record creation.
            options.human_demo_map = None
            options.records = str(folder / 'missing-demo.jsonl')
            with patch.dict(sys.modules, {'robotwin_adapt.policy': fake_policy}):
                fake_policy.RobotwinPolicy.reset_mock()
                with self.assertRaisesRegex(ValueError, 'requires'):
                    eval_robotwin.run_bank(options, {}, {})
                fake_policy.RobotwinPolicy.assert_not_called()
                self.assertFalse(Path(options.records).exists())

    def test_offline_probe_forwards_native_demo_and_rejects_missing_demo(self):
        import numpy as np
        from robotwin_adapt import stage_metrics
        class Model(torch.nn.Module):
            def __init__(self, mode):
                super().__init__()
                self.config = {'framework': {'human_condition': {'mode': mode}}}
                self.arguments = []
            def predict_action(self, **kwargs):
                self.arguments.append(kwargs)
                return {'normalized_actions': np.zeros((1, 50, 16))}
        demo = {'human_id': 'reference'}
        example = dict(image=[], lang='click', state=np.zeros((1, 16)), human_demo=demo)
        selected = [dict(dataset_index=0, task='click_bell')]
        native = Model('native_video')
        with patch.object(torch.cuda, 'is_available', return_value=False), \
                patch.object(stage_metrics, 'action_prediction_metrics', return_value={'rows': [{'selection': selected[0]}]}), \
                patch.object(stage_metrics, '_physical_summaries', return_value={}):
            stage_metrics.offline_action_probe(native, [example], selected, {})
            self.assertIs(native.arguments[0]['human_demos'][0], demo)
            missing = dict(example)
            missing.pop('human_demo')
            with self.assertRaisesRegex(ValueError, 'every dataset sample'):
                stage_metrics.offline_action_probe(native, [missing], selected, {})
            baseline = Model('none')
            stage_metrics.offline_action_probe(baseline, [missing], selected, {})
            self.assertNotIn('human_demos', baseline.arguments[0])


if __name__ == '__main__':
    unittest.main()
