"""Isolated-stage contracts and scored-protocol separation for H50/K32 preparation."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


PROJECT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, PROJECT / 'cluster/hanhai' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


training = load_script('h50_exec32_training')
evaluation = load_script('prepare_h50_exec32_eval')


class LauncherTests(unittest.TestCase):
    def test_real_recipe_keeps_effective_batch_and_dedicated_horizon(self):
        value = training.recipe(PROJECT / 'configs/robotwin_h50_exec32.yaml', Path('/root'), Path('/root/run/full'))
        self.assertEqual((value['action_horizon'], value['execute_steps'], value['video_frames'],
                          value['world_action_token_count']), (50, 32, 8, 28))
        self.assertEqual(value['batch_size'] * value['gradient_accumulation_steps'] * value['expected_world_size'], 80)
        self.assertEqual(value['learning_rate_new_prefixes'], ['action_model.position_embedding.'])
        self.assertEqual((value['num_workers'], value['multiprocessing_context'],
                          value['persistent_workers'], value['prefetch_factor']), (2, 'spawn', True, 1))
        with self.assertRaises(ValueError):
            training.recipe(PROJECT / 'configs/robotwin_h50_exec32.yaml', Path('/root'), Path('/root/run'), 20, 5)

    def test_preparation_never_overwrites_and_all_stages_use_new_statistics(self):
        with tempfile.TemporaryDirectory(dir=PROJECT.parent) as temporary:
            base = Path(temporary)
            source = base / 'source'
            (source / 'configs').mkdir(parents=True)
            (source / 'module.py').write_text('VALUE = 1\n')
            (source / 'configs/robotwin_h50_exec32.yaml').write_bytes((PROJECT / 'configs/robotwin_h50_exec32.yaml').read_bytes())
            work = base / 'experiment'
            prepared = training.prepare(work, base / 'workspace', source)
            self.assertIs(prepared['launched'], False)
            self.assertIs(prepared['memory_configuration_measured'], False)
            self.assertFalse((work / 'full').exists())
            for stage in ('benchmark-single', 'benchmark', 'smoke', 'train'):
                command = training.stage_command(work, stage, '/python')
                self.assertEqual(command[command.index('--preflight-report') + 1], str(work / 'preflight/preflight.json'))
            self.assertIn('--nproc_per_node=4', training.stage_command(work, 'train', '/python'))
            self.assertNotIn('torch.distributed.run', training.stage_command(work, 'benchmark-single', '/python'))
            with self.assertRaises(FileExistsError):
                training.prepare(work, base / 'workspace', source)
            (work / 'train.yaml').write_text('action_horizon: 7\n')
            with self.assertRaises(ValueError):
                training.validate_preparation(work)

    def test_generated_eval_scope_rejects_h7_records_and_unselected_gpus(self):
        template = PROJECT / 'cluster/hanhai/h50_exec32_eval_template/common.py'
        slots = [dict(job='1234', node='gnode1', uuid='GPU-' + f'{i:08x}-0000-0000-0000-000000000000') for i in range(4)]
        evaluation.validate_slots(slots)
        code = evaluation.generated_common(template.read_text(encoding='utf-8'), Path('/workspace'),
                                            Path('/workspace/train'), Path('/workspace/eval'), slots)
        namespace = {}
        exec(compile(ast.parse(code), 'generated_common.py', 'exec'), namespace)
        config = dict(equivalent_step=30000, new_run_step=30000, run='/workspace/train',
                      code_path='/workspace/eval/code', renderer_mode='rt', seeds=[0], trials_per_task=10,
                      predicted_horizon=50, execute_steps=32, slots=slots,
                      checkpoint_sha256='a'*64, model_config_sha256='b'*64, statistics_sha256='c'*64)
        namespace['validate_config'](config)
        for change in [dict(execute_steps=7), dict(predicted_horizon=7), dict(new_run_step=15000), dict(slots=slots[:3])]:
            with self.assertRaises(ValueError):
                namespace['validate_config'](dict(config, **change))
        bank = dict(accepted_seeds={'0': {'task': [1]}})
        good = dict(task='task', seed=0, episode_seed=1, success=True, predicted_horizon=50, execute_steps=32)
        self.assertEqual(namespace['summarize']([good], [bank])['successes'], 1)
        with self.assertRaises(ValueError):
            namespace['summarize']([dict(good, predicted_horizon=7, execute_steps=7)], [bank])

    def test_generated_srun_count_matches_explicit_one_or_two_node_slots(self):
        template = (PROJECT / 'cluster/hanhai/h50_exec32_eval_template/controller.py').read_text(encoding='utf-8')
        code = evaluation.change_once(template, "'--gres=gpu:a100:2'", "'--gres=gpu:a100:' + str(sum(s['job'] == slot['job'] for s in config['slots']))")
        function = next(node for node in ast.parse(code).body if isinstance(node, ast.FunctionDef) and node.name == 'command')
        namespace = dict(OUT=Path('/evaluation'))
        exec(compile(ast.Module(body=[function], type_ignores=[]), 'controller_command.py', 'exec'), namespace)
        slots = [dict(job='1234', node='gnode1', uuid=f'GPU-{i}') for i in range(4)]
        self.assertIn('--gres=gpu:a100:4', namespace['command'](dict(slots=slots), 0, 'seen', 'task', 'attempt'))
        slots[2]['job'] = slots[3]['job'] = '5678'
        self.assertIn('--gres=gpu:a100:2', namespace['command'](dict(slots=slots), 0, 'seen', 'task', 'attempt'))

    def test_full_harness_preparation_binds_real_h50_training_metadata_without_starting(self):
        template = PROJECT / 'cluster/hanhai/h50_exec32_eval_template'
        with tempfile.TemporaryDirectory(dir=PROJECT.parent) as temporary:
            base = Path(temporary)
            run = base / 'training'
            (run / 'full').mkdir(parents=True)
            checkpoint = run / 'full/step-30000.pt'
            checkpoint.write_bytes(b'fixture-model-only-payload')
            (run / 'full/model_config.json').write_text(json.dumps({'framework': {'action_model': {
                'action_horizon': 50, 'future_action_window_size': 49}}}))
            (run / 'full/statistics.json').write_text(json.dumps({'action_horizon': 50, 'video_frames': 8,
                'tail_padding': 'repeat_last', 'padded_action_supervision': 'terminal_absolute_hold'}))
            (run / 'full/runtime-rank0.json').write_text(json.dumps({'execution_recipe': {
                'predicted_action_horizon': 50, 'execute_steps': 32}}))
            (run / 'full/checkpoints.jsonl').write_text(json.dumps({'step': 30000,
                'path': str(checkpoint), 'bytes': checkpoint.stat().st_size}) + '\n')
            slots = [dict(job='1234', node='gnode1', uuid='GPU-' + f'{i:08x}-0000-0000-0000-000000000000') for i in range(4)]
            out = base / 'evaluation'
            result = evaluation.prepare(base, run, checkpoint, out, template, slots)
            self.assertEqual(result['state'], 'PREPARED_NOT_LAUNCHED')
            self.assertFalse((out / 'records').exists())
            self.assertFalse((out / 'launch_receipt.json').exists())
            protocol = json.loads((out / 'protocol.json').read_text())
            self.assertEqual((protocol['predicted_horizon'], protocol['execute_steps']), (50, 32))
            self.assertEqual(protocol['checkpoint_sha256'], evaluation.sha256(checkpoint))
            controller = (out / 'controller.py').read_text()
            self.assertIn('vlj-h50k32-', controller)
            self.assertNotIn('vlj-30k7-', controller)
            self.assertIn('already has another compute process', (out / 'eval_worker.py').read_text())
            for path in out.glob('*.py'):
                ast.parse(path.read_text())
            with self.assertRaises(FileExistsError):
                evaluation.prepare(base, run, checkpoint, out, template, slots)
            with self.assertRaises(ValueError):
                evaluation.prepare(base, run, base / 'old-H7/step-30000.pt', base / 'bad', template, slots)


if __name__ == '__main__':
    unittest.main(verbosity=2)
