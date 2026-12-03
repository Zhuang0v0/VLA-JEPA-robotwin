"""Profiler isolation/counting contracts; no torch or CUDA installation needed."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from robotwin_adapt.profile_human_training import (DiagnosticComplete, StageRecorder,
    UpdateCounter, diagnostic_settings, install_runtime_wrappers, nccl_summary,
    resolve_qwen_modules, summarize_spans)


class Event:
    created = 0
    def __init__(self, *, enable_timing):
        assert enable_timing
        Event.created += 1
        self.index = Event.created
    def record(self): pass
    def elapsed_time(self, end): return float(end.index - self.index)


def fake_torch():
    return SimpleNamespace(cuda=SimpleNamespace(Event=Event, reset_peak_memory_stats=lambda: None))


class ProfileContractTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.settings = dict(output=str(self.root/'experiment'/'runs'/'formal'),
            experiment_root=str(self.root/'experiment'), source_run=str(self.root/'source'),
            max_steps=15000, save_every=1000, batch_size=1, gradient_accumulation_steps=10,
            expected_world_size=8, expected_effective_batch=80, gradient_checkpointing=True)

    def diagnostic(self, **kwargs):
        return diagnostic_settings(self.settings, output=self.root/'experiment'/'diagnostics'/'new',
                                   updates=4, profile_update=3, **kwargs)

    def test_comparison_preserves_global_batch_and_formal_schedule(self):
        result = self.diagnostic(batch_size=2, gradient_accumulation_steps=5, gradient_checkpointing=False)
        self.assertEqual(result['max_steps'], 15000)
        self.assertEqual(result['expected_effective_batch'], 80)
        self.assertFalse(result['gradient_checkpointing'])
        self.assertEqual(self.settings['batch_size'], 1)
        self.assertEqual(result['validation_every'], 0)
        with self.assertRaisesRegex(ValueError, 'effective_batch'):
            self.diagnostic(batch_size=2)

    def test_reject_formal_existing_or_source_outputs(self):
        for output in (self.settings['output'], Path(self.settings['output'])/'child',
                       self.root/'source'/'child', self.root/'experiment'/'runs'/'other'):
            with self.subTest(output=output), self.assertRaises(ValueError):
                diagnostic_settings(self.settings, output=output, updates=4, profile_update=0)
        target = self.root/'experiment'/'diagnostics'/'new'
        target.mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.diagnostic()
        self.settings['max_steps'] = 4
        with self.assertRaisesRegex(ValueError, 'LR schedule'):
            self.diagnostic()

    def test_updates_count_full_accumulation_groups_and_skip(self):
        count = UpdateCounter(10, 4, 3)
        self.assertFalse(count.boundary())
        for update in range(4):
            for micro in range(10):
                count.forward()
                self.assertEqual(count.active, update == 2)
                count.optimizer(micro == 9)
            self.assertEqual(count.boundary(), update == 3)
        self.assertEqual(count.completed, 4)
        skipped = UpdateCounter(1, 1, 0)
        skipped.forward()
        skipped.optimizer(True, skipped=True)
        self.assertFalse(skipped.boundary())
        skipped.forward()
        skipped.optimizer(True)
        self.assertTrue(skipped.boundary())
        self.assertEqual(skipped.skipped_updates, 1)

    def test_profile_off_never_constructs_cuda_events(self):
        counter = UpdateCounter(1, 1, 0)
        recorder = StageRecorder(fake_torch(), counter, self.root, 0)
        Event.created = 0
        counter.forward()
        with recorder.span('disabled'):
            pass
        self.assertEqual(Event.created, 0)
        self.assertEqual(recorder.events, [])

    def test_inclusive_spans_separate_recomputation_from_initial_forward(self):
        count = UpdateCounter(1, 1, 1)
        count.forward()
        recorder = StageRecorder(fake_torch(), count, self.root, 0)
        with recorder.phase_scope('forward'), recorder.span('qwen_total'):
            with recorder.span('qwen_decoder_blocks', layer=0): pass
        with recorder.phase_scope('backward'), recorder.span('backward_total'):
            with recorder.span('qwen_decoder_blocks', layer=0): pass
        recorder.flush()
        report = json.loads((self.root/'profile-rank0-update1.json').read_text())
        self.assertEqual(len(report['spans']), 4)
        groups = {(x['phase'], x['stage']) for x in report['summary_inclusive']}
        self.assertIn(('forward', 'qwen_decoder_blocks'), groups)
        self.assertIn(('backward', 'qwen_decoder_blocks'), groups)
        self.assertTrue(any('RECOMPUTATION' in text for text in report['timing_semantics']))

    def test_nccl_gpu_and_host_times_are_distinct(self):
        events = [SimpleNamespace(name='ncclDevKernel_AllReduce', device_type='DeviceType.CUDA',
                    time_range=SimpleNamespace(elapsed_us=lambda: 4000)),
                  SimpleNamespace(name='nccl:all_reduce', device_type='DeviceType.CUDA',
                    time_range=SimpleNamespace(elapsed_us=lambda: 4000)),
                  SimpleNamespace(name='c10d::allreduce_', device_type='DeviceType.CPU', cpu_time_total=750),
                  SimpleNamespace(name='matmul', device_type='DeviceType.CUDA')]
        report = nccl_summary(events)
        self.assertEqual(report['gpu_kernel_count'], 1)
        self.assertEqual(report['gpu_kernel_duration_sum_ms'], 4)
        self.assertEqual(report['gpu_annotation_count'], 1)
        self.assertEqual(report['gpu_annotation_duration_sum_ms'], 4)
        self.assertEqual(report['gpu_kernels'][0]['name'], 'ncclDevKernel_AllReduce')
        self.assertEqual(report['gpu_annotations'][0]['name'], 'nccl:all_reduce')
        self.assertEqual(report['cpu_enqueue_operators'][0]['cpu_time_us'], 750)

    def test_qwen_layout_resolution_and_unknown_failure(self):
        visual = SimpleNamespace(blocks=[])
        decoder = SimpleNamespace(layers=[])
        old = SimpleNamespace(visual=visual, model=decoder)
        new = SimpleNamespace(model=SimpleNamespace(visual=visual, language_model=decoder))
        self.assertEqual(resolve_qwen_modules(old)[1], ('model', decoder))
        self.assertEqual(resolve_qwen_modules(new)[0], ('model.visual', visual))
        with self.assertRaises(RuntimeError): resolve_qwen_modules(SimpleNamespace())

    def test_real_boundary_wrapper_stops_after_four_updates_and_restores_methods(self):
        # Fake dependencies exercise the real wrappers, including the source-file
        # boundary guard, while proving throughput mode never asks for CUDA events.
        torch = fake_torch()
        class Accelerator:
            def backward(self, *args): pass
            def clip_grad_norm_(self, *args): pass
            def reduce(self, *args): pass
        class Optimizer:
            def __init__(self):
                self.gradient_state = SimpleNamespace(sync_gradients=False)
                self.step_was_skipped = False
            def step(self): pass
        class Model:
            def forward(self): return 'original-output'
        runtime = ModuleType('robotwin_adapt.runtime')
        runtime.build_model = lambda cfg: Model()
        world = ModuleType('robotwin_adapt.world_model')
        world.encode_world_states = lambda *args: None
        checkpoint = ModuleType('robotwin_adapt.checkpoint')
        checkpoint.save_model_snapshot = lambda *args: 'MUST-NOT-RUN'
        accelerate = ModuleType('accelerate')
        accelerate.Accelerator = Accelerator
        optimizer_module = ModuleType('accelerate.optimizer')
        optimizer_module.AcceleratedOptimizer = Optimizer
        modules = {'accelerate': accelerate, 'accelerate.optimizer': optimizer_module,
                   runtime.__name__: runtime, world.__name__: world, checkpoint.__name__: checkpoint}
        counter = UpdateCounter(10, 4, 0)
        recorder = StageRecorder(torch, counter, self.root, 0)
        original_backward, original_reset = Accelerator.backward, torch.cuda.reset_peak_memory_stats
        Event.created = 0
        with patch.dict(sys.modules, modules), ExitStack() as stack:
            install_runtime_wrappers(torch, recorder, stack)
            model, optimizer, accelerator = runtime.build_model(None), Optimizer(), Accelerator()
            calls = []
            namespace = dict(torch=torch, model=model, optimizer=optimizer, accelerator=accelerator, calls=calls)
            exec(compile('def train():\n'
                '    torch.cuda.reset_peak_memory_stats()\n'
                '    for update in range(8):\n'
                '        for micro in range(10):\n'
                '            calls.append(model.forward())\n'
                '            accelerator.backward(None)\n'
                '            optimizer.gradient_state.sync_gradients = micro == 9\n'
                '            optimizer.step()\n'
                '        torch.cuda.reset_peak_memory_stats()\n', 'human_train.py', 'exec'), namespace)
            with self.assertRaises(DiagnosticComplete): namespace['train']()
            with self.assertRaisesRegex(RuntimeError, 'never save'):
                checkpoint.save_model_snapshot({})
            self.assertEqual(calls, ['original-output']*40)
        self.assertEqual(counter.completed, 4)
        self.assertEqual(Event.created, 0)
        self.assertIs(Accelerator.backward, original_backward)
        self.assertIs(torch.cuda.reset_peak_memory_stats, original_reset)
        self.assertEqual(checkpoint.save_model_snapshot(None), 'MUST-NOT-RUN')


if __name__ == '__main__':
    unittest.main()
