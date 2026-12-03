"""Fixed-purpose gate contracts, using no network, Slurm, or GPU."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock


FILE = Path(__file__).resolve().parents[1] / 'cluster/hanhai/start_human_after_eval.py'
SPEC = importlib.util.spec_from_file_location('human_launch_gate', FILE)
gate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gate)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf-8')


def complete_evaluation(root, *, with_pinned_scenes=False):
    groups = dict(seen=[f'seen_task_{i}' for i in range(43)], unseen=[f'unseen_task_{i}' for i in range(7)])
    if with_pinned_scenes:
        groups['seen'][0] = 'place_fan'
        groups['unseen'][0] = 'move_stapler_pad'
    write(root / 'task_split.json', dict(tasks=groups))
    write(root / 'protocol.json', dict(equivalent_step=60000, checkpoint_sha256=gate.CHECKPOINT_SHA,
                                     predicted_horizon=50, execute_steps=32))
    write(root / 'inputs.binding.json', dict(identity='fixture-inputs'))
    write(root / 'completion.json', dict(state='COMPLETE', expected_records=500, completed_records=500))
    write(root / 'audit/after_training_state.json', dict(state='COMPLETE', checkpoint_sha256=gate.CHECKPOINT_SHA,
          expected_video_tasks=50, missing_task_videos=[]))
    for group, tasks in groups.items():
        for task in tasks:
            folder = root / 'tasks' / group / task
            bank_path = folder / 'seed_bank.json'
            seeds = list(range(10))
            if with_pinned_scenes and task == 'place_fan':
                seeds = list(range(900000, 900010))
            if with_pinned_scenes and task == 'move_stapler_pad':
                seeds = list(range(100000, 100010))
            instructions = {str(seed): f'Original instruction {task} {seed}' for seed in seeds}
            write(bank_path, dict(accepted_seeds={'0': {task: seeds}}, instructions={'0': {task: instructions}}))
            digest = gate.sha256(bank_path)
            write(folder / 'binding.json', dict(task=task, group=group, checkpoint_sha256=gate.CHECKPOINT_SHA,
                seed_bank_sha256=digest, input_binding_sha256=gate.sha256(root / 'inputs.binding.json'),
                predicted_horizon=50, execute_steps=32, renderer={'official_rt_protocol': True}))
            for seed in seeds:
                write(folder / 'records' / f'{seed}.json', dict(task=task, seed=0, episode_seed=seed,
                    checkpoint_sha256=gate.CHECKPOINT_SHA, seed_bank_sha256=digest,
                    instruction=instructions[str(seed)], predicted_horizon=50, execute_steps=32,
                    renderer_mode='rt', diagnostic_only=False, success=bool(seed % 2)))


def finished_with_two_gaps(root):
    complete_evaluation(root, with_pinned_scenes=True)
    for row in gate.PINNED_MISSING_SCENES:
        (root / 'tasks' / row['group'] / row['task'] / 'records' / f"{row['episode_seed']}.json").unlink()
    write(root / 'completion.json', dict(state='INCOMPLETE', expected_records=500, completed_records=498))
    write(root / 'audit/after_training_state.json', dict(state='INCOMPLETE', controller_returncode=0,
          checkpoint_sha256=gate.CHECKPOINT_SHA, expected_video_tasks=50, missing_task_videos=[]))


class EvaluationGateTests(unittest.TestCase):
    def test_controller_exit_is_not_enough_during_scene_recovery(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write(root / 'audit/after_training_state.json', dict(state='RECOVERING'))
            write(root / 'completion.json', dict(state='INCOMPLETE', completed_records=489))
            ready, details = gate.evaluation_ready(root)
            self.assertFalse(ready)
            self.assertEqual(details['completed_records'], 489)

    def test_terminal_incomplete_never_becomes_a_training_permission(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            write(root / 'audit/after_training_state.json', dict(state='INCOMPLETE', controller_returncode=0))
            write(root / 'completion.json', dict(state='INCOMPLETE', expected_records=500, completed_records=498))
            with self.assertRaisesRegex(gate.GateBlocked, 'did not complete'):
                gate.evaluation_ready(root)

    def test_complete_fifty_tasks_and_five_hundred_original_records_pass(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            complete_evaluation(root)
            self.assertTrue(gate.evaluation_ready(root)[0])
            self.assertEqual(gate.verify_records(root)['valid_records'], 500)

    def test_user_authorized_two_gaps_preserve_498_records_and_report_missing_tuples(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            finished_with_two_gaps(root)
            before = {str(path): gate.sha256(path) for path in root.rglob('*.json')}
            self.assertTrue(gate.evaluation_ready(root, policy=gate.GAP_POLICY)[0])
            report = gate.verify_records(root, policy=gate.GAP_POLICY,
                                         allowed_missing_scenes=gate.PINNED_MISSING_SCENES)
            self.assertEqual(report['valid_records'], 498)
            self.assertEqual(report['expected_records'], 500)
            self.assertFalse(report['formal_full_suite_score_available'])
            self.assertEqual(report['missing_scenes'], gate.canonical_scenes(gate.PINNED_MISSING_SCENES))
            self.assertEqual(before, {str(path): gate.sha256(path) for path in root.rglob('*.json')})
            supervisor = gate.read(root / 'audit/after_training_state.json')
            write(root / 'audit/after_training_state.json', dict(supervisor, controller_returncode=1))
            with self.assertRaisesRegex(gate.GateBlocked, 'exit cleanly'):
                gate.evaluation_ready(root, policy=gate.GAP_POLICY)

    def test_gap_policy_does_not_allow_an_extra_missing_or_a_corrupt_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            finished_with_two_gaps(root)
            path = root / 'tasks/seen/seen_task_1/records/0.json'
            original = gate.read(path)
            write(path, dict(original, success='failure'))
            with self.assertRaisesRegex(gate.GateBlocked, 'Invalid formal evaluation record'):
                gate.verify_records(root, policy=gate.GAP_POLICY, allowed_missing_scenes=gate.PINNED_MISSING_SCENES)
            path.unlink()
            with self.assertRaisesRegex(gate.GateBlocked, 'Actual missing scenes differ'):
                gate.verify_records(root, policy=gate.GAP_POLICY, allowed_missing_scenes=gate.PINNED_MISSING_SCENES)

    def test_record_hash_instruction_and_duplicate_scene_mismatches_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            complete_evaluation(root)
            path = root / 'tasks/seen/seen_task_0/records/0.json'
            original = gate.read(path)
            for key, value in [('checkpoint_sha256', '0'*64), ('instruction', 'New target'),
                               ('episode_seed', 1), ('success', 0), ('diagnostic_only', True)]:
                with self.subTest(key=key):
                    write(path, dict(original, **{key: value}))
                    with self.assertRaises(gate.GateBlocked):
                        gate.verify_records(root)
            write(path, original)
            write(path.with_name('extra.json'), original)
            with self.assertRaisesRegex(gate.GateBlocked, 'Missing or extra'):
                gate.verify_records(root)

    def test_completion_claim_does_not_hide_missing_record(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            complete_evaluation(root)
            (root / 'tasks/unseen/unseen_task_0/records/0.json').unlink()
            with self.assertRaises(FileNotFoundError):
                gate.verify_records(root)

    def test_pause_and_stop_markers_are_explicit_and_read_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            experiment, evaluation = root / 'experiment', root / 'evaluation'
            path = evaluation / 'pause_requested.json'
            write(path, {'reason': 'User pause'})
            with self.assertRaises(gate.GateStopped):
                gate.check_stop(experiment, evaluation)
            self.assertTrue(path.exists())


class BindingAndResourceTests(unittest.TestCase):
    def fixture_binding(self, root):
        code = root / 'code'
        config = code / 'configs/human_native_12fps_formal.yaml'
        for name in gate.REQUIRED_CODE:
            path = code / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('# reviewed code\n', encoding='utf-8')
        write(config, dict(source_checkpoint_sha256=gate.CHECKPOINT_SHA,
              human_mode='native_video', human_fps=12, expected_world_size=8,
              batch_size=1, gradient_accumulation_steps=10, fixed_gradient_accumulation_steps=10,
              expected_effective_batch=80, human_video_max_pixels=6291456,
              human_video_min_pixels=4096, num_workers=4,
              output=str(root / 'runs/formal'), max_steps=30000))
        binding = root / 'audit/formal_launch_binding.json'
        write(binding, dict(schema='human_formal_launch_v1', completion_policy='full_500',
              config_sha256=gate.sha256(config), code_files={n: gate.sha256(code/n) for n in gate.REQUIRED_CODE}))
        return code, config, binding

    def test_exact_config_and_code_hashes_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            code, config, binding = self.fixture_binding(root)
            with mock.patch.object(gate, 'EXPERIMENT', root):
                result = gate.verify_binding(code, config, binding)
                self.assertEqual(result['code_files'], len(gate.REQUIRED_CODE))
                (code / 'robotwin_adapt/human_train.py').write_text('# changed\n')
                with self.assertRaisesRegex(gate.GateBlocked, 'Code SHA256 changed'):
                    gate.verify_binding(code, config, binding)

    def test_config_tamper_path_traversal_and_unknown_completion_policy_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            code, config, binding = self.fixture_binding(root)
            original = gate.read(binding)
            with mock.patch.object(gate, 'EXPERIMENT', root):
                config.write_text(config.read_text() + '\n# changed')
                with self.assertRaisesRegex(gate.GateBlocked, 'configuration SHA256 changed'):
                    gate.verify_binding(code, config, binding)
                original['config_sha256'] = gate.sha256(config)
                write(binding, dict(original, completion_policy='allow_anything'))
                with self.assertRaisesRegex(gate.GateBlocked, 'Unknown evaluation completion policy'):
                    gate.verify_binding(code, config, binding)
                original['code_files']['../outside.py'] = '0'*64
                write(binding, original)
                with self.assertRaisesRegex(gate.GateBlocked, 'relative'):
                    gate.verify_binding(code, config, binding)

    def test_gap_binding_requires_new_user_authorization_and_exact_pinned_tuples(self):
        value = dict(completion_policy=gate.GAP_POLICY,
                     allowed_missing_scenes=gate.PINNED_MISSING_SCENES)
        with self.assertRaisesRegex(gate.GateBlocked, 'explicit new user authorization'):
            gate.completion_policy(value)
        value['user_authorized_infrastructure_gaps'] = True
        self.assertEqual(gate.completion_policy(value)['completion_policy'], gate.GAP_POLICY)
        value['allowed_missing_scenes'] = [dict(row) for row in gate.PINNED_MISSING_SCENES]
        value['allowed_missing_scenes'][0]['episode_seed'] = 900008
        with self.assertRaisesRegex(gate.GateBlocked, 'two specifically authorized'):
            gate.completion_policy(value)

    def test_existing_output_prevents_another_start(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            code, config, binding = self.fixture_binding(root)
            (root / 'runs/formal').mkdir(parents=True)
            with mock.patch.object(gate, 'EXPERIMENT', root), self.assertRaisesRegex(gate.GateBlocked, 'already exists'):
                gate.verify_binding(code, config, binding)

    def test_busy_gpu_wrong_uuid_or_compute_process_refuses_launch(self):
        value = dict(host=gate.NODE, gpus='\n'.join(uuid + ', 1' for uuid in gate.UUIDS), processes='')
        self.assertEqual(gate.validate_gpu_probe(value), value)
        for invalid in [dict(value, host='gnode19'), dict(value, processes='123, GPU-example'),
                        dict(value, gpus=value['gpus'].replace(', 1', ', 257', 1)),
                        dict(value, gpus=value['gpus'].replace(gate.UUIDS[0], 'GPU-wrong'))]:
            with self.subTest(invalid=invalid), self.assertRaises(gate.GateBlocked):
                gate.validate_gpu_probe(invalid)

    def test_only_batch_and_extern_steps_are_idle(self):
        self.assertEqual(gate.idle_step_names('batch\nextern\n'), [])
        self.assertEqual(gate.idle_step_names('batch\nh50k32-60k50-3\n'), ['h50k32-60k50-3'])
        self.assertEqual(gate.idle_step_names('unknown-other-step\n'), ['unknown-other-step'])

    def test_fixed_command_reuses_allocation_and_exact_eight_gpu_torchrun(self):
        command = gate.training_command()
        self.assertEqual(command[0], 'srun')
        self.assertIn('--jobid=1355803', command)
        self.assertIn('--nodelist=gnode05', command)
        self.assertIn('--nproc_per_node=8', command)
        self.assertIn('CUDA_VISIBLE_DEVICES=' + ','.join(gate.UUIDS), command)
        self.assertIn(str(gate.CONFIG), command)
        self.assertIn(str(gate.PREFLIGHT), command)
        self.assertNotIn('sbatch', command)
        self.assertNotIn('scancel', command)


class LaunchLifecycleTests(unittest.TestCase):
    def test_running_requires_a_completed_model_update(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.assertIsNone(gate.latest_training_update(root))
            path = root / 'metrics.jsonl'
            path.write_text(json.dumps({'new_run_step': 0}) + '\n')
            self.assertIsNone(gate.latest_training_update(root))
            with path.open('a') as stream:
                stream.write(json.dumps({'new_run_step': 1, 'total_loss': 1.25, 'world_size': 8}) + '\n')
                stream.write('{"new_run_step":')
            row = gate.latest_training_update(root)
            self.assertEqual(row['new_run_step'], 1)
            self.assertEqual(row['world_size'], 8)

    def test_check_only_does_not_claim_or_start_when_waiting(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 'audit').mkdir()
            with mock.patch.object(gate, 'EXPERIMENT', root), \
                 mock.patch.object(gate, 'require_scope'), mock.patch.object(gate, 'exclusive_lock'), \
                 mock.patch.object(gate, 'verify_binding', return_value={'output': str(root/'run')}), \
                 mock.patch.object(gate, 'check_stop'), mock.patch.object(gate, 'allocation_ready'), \
                 mock.patch.object(gate, 'evaluation_ready', return_value=(False, {'supervisor_state': 'RECOVERING'})), \
                 mock.patch.object(gate, 'state') as report, mock.patch.object(gate.subprocess, 'Popen') as launch:
                self.assertEqual(gate.run(check_only=True), 2)
                self.assertEqual(report.call_args.args[0], 'CHECKED_WAITING')
                launch.assert_not_called()
                self.assertFalse((root / 'audit/formal_training_claim.json').exists())

    def test_one_claim_one_fixed_launch_and_completed_endpoint(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'audit').mkdir(); (root/'logs').mkdir()
            config = root / 'config.yaml'
            write(config, dict(max_steps=30000))
            output = root / 'run'
            write(output / 'training_complete.json', dict(new_run_steps=30000))
            child = SimpleNamespace(pid=123, poll=lambda: 0, wait=lambda: 0)
            with mock.patch.object(gate, 'EXPERIMENT', root), mock.patch.object(gate, 'CONFIG', config), \
                 mock.patch.object(gate, 'require_scope'), mock.patch.object(gate, 'exclusive_lock'), \
                 mock.patch.object(gate, 'verify_binding', return_value={'output': str(output), 'expected_new_run_steps': 30000}), \
                 mock.patch.object(gate, 'check_stop'), mock.patch.object(gate, 'allocation_ready'), \
                 mock.patch.object(gate, 'evaluation_ready', return_value=(True, {'completed_records': 500})), \
                 mock.patch.object(gate, 'steps_idle', return_value=(True, [])), \
                 mock.patch.object(gate, 'verify_records', return_value={'valid_records': 500}), \
                 mock.patch.object(gate, 'gpu_idle_probe', return_value={}), \
                 mock.patch.object(gate, 'process_identity', return_value='reviewed-start'), \
                 mock.patch.object(gate, 'state') as report, \
                 mock.patch.object(gate.subprocess, 'Popen', return_value=child) as launch:
                self.assertEqual(gate.run(), 0)
                launch.assert_called_once()
                self.assertEqual(launch.call_args.args[0], gate.training_command())
                self.assertEqual(report.call_args.args[0], 'TRAINING_COMPLETE')
                self.assertTrue((root/'audit/formal_training_claim.json').exists())
                with self.assertRaisesRegex(gate.GateBlocked, 'claim already exists'):
                    gate.run()
                launch.assert_called_once()


if __name__ == '__main__':
    unittest.main()
